// Independent replay of the frozen Bonsai 2.5 27B PTQ1_0 reference on the
// pinned Prism CPU runtime. Reads a case binary produced from reference.json:
//   name[64] | cached_prefix_tokens i32 | n_prompt i32 | prompt_ids i32[n] |
//   n_steps i32 | steps[n_steps] of { token_id i32, greedy_logit f32, runner_up_id i32, runner_up_logit f32 }
// and a raw little-endian f32 reference logit vector (full vocabulary).
//
// Usage: replay <model.gguf> <case.bin> <ref.f32>
//
// Prints, for the prefill position: cosine, top-1 match, margin, max abs diff.
// Then generates n_steps greedy tokens (argmax, lowest ID breaks ties) and
// reports the first step whose token ID differs from the frozen reference.

#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static void batch_set_tokens(llama_batch_ext * batch, const int32_t * tokens, int32_t n_tokens, llama_pos pos_0, int32_t output_idx) {
    llama_batch_ext_clear(batch);
    int32_t last = -1;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (idx < 0) {
            fprintf(stderr, "fatal: llama_batch_ext_add_token returned %d at token %d (batch full or invalid)\n", idx, i);
            exit(3);
        }
        const llama_pos pos = pos_0 + i;
        if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
            fprintf(stderr, "fatal: llama_batch_ext_set_pos failed at index %d\n", idx);
            exit(3);
        }
        last = idx;
    }
    if (output_idx >= 0) {
        if (!llama_batch_ext_set_output_logits(batch, output_idx, true)) {
            fprintf(stderr, "fatal: llama_batch_ext_set_output_logits failed at index %d\n", output_idx);
            exit(3);
        }
    }
    (void) last;
}

struct Top2 { int32_t id0; float v0; int32_t id1; float v1; };

static Top2 top2(const float * logits, int32_t n) {
    Top2 r{-1, -INFINITY, -1, -INFINITY};
    for (int32_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v > r.v0 || (v == r.v0 && i < r.id0)) {
            r.id1 = r.id0; r.v1 = r.v0;
            r.id0 = i; r.v0 = v;
        } else if (v > r.v1 || (v == r.v1 && i < r.id1)) {
            r.id1 = i; r.v1 = v;
        }
    }
    return r;
}

int main(int argc, char ** argv) {
    if (argc < 4 || argc > 5) {
        fprintf(stderr, "usage: %s <model.gguf> <case.bin> <ref.f32> [chunked|single-prefix|no-cache-boundary]\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * case_path = argv[2];
    const char * ref_path = argv[3];
    const char * mode = argc == 5 ? argv[4] : "chunked";

    // read case
    FILE * cf = fopen(case_path, "rb");
    if (!cf) { fprintf(stderr, "cannot open %s\n", case_path); return 2; }
    char name[65] = {0};
    if (fread(name, 1, 64, cf) != 64) return 2;
    int32_t cached_prefix = 0, n_prompt = 0, n_steps = 0;
    if (fread(&cached_prefix, 4, 1, cf) != 1) return 2;
    if (fread(&n_prompt, 4, 1, cf) != 1) return 2;
    std::vector<int32_t> ids(n_prompt);
    if (fread(ids.data(), 4, n_prompt, cf) != (size_t) n_prompt) return 2;
    if (fread(&n_steps, 4, 1, cf) != 1) return 2;
    struct Step { int32_t tok; float glogit; int32_t ru_id; float ru_logit; };
    std::vector<Step> steps(n_steps);
    if (fread(steps.data(), sizeof(Step), n_steps, cf) != (size_t) n_steps) return 2;
    fclose(cf);

    // read reference logits
    FILE * rf = fopen(ref_path, "rb");
    if (!rf) { fprintf(stderr, "cannot open %s\n", ref_path); return 2; }
    fseek(rf, 0, SEEK_END);
    const long ref_bytes = ftell(rf);
    fseek(rf, 0, SEEK_SET);
    const int32_t n_vocab = (int32_t) (ref_bytes / 4);
    std::vector<float> ref(n_vocab);
    if (fread(ref.data(), 4, n_vocab, rf) != (size_t) n_vocab) return 2;
    fclose(rf);

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.use_extra_bufts = false;
    mparams.load_mtp = false;

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "unable to load model\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t vocab_n = llama_vocab_n_tokens(vocab);
    if (vocab_n != n_vocab) {
        fprintf(stderr, "vocab mismatch: model %d vs reference %d\n", vocab_n, n_vocab);
        return 1;
    }

    const char * nb_env = getenv("REPLAY_N_BATCH");
    const char * nub_env = getenv("REPLAY_N_UBATCH");
    const uint32_t n_batch = nb_env ? (uint32_t) atoi(nb_env) : 512;
    const uint32_t n_ubatch = nub_env ? (uint32_t) atoi(nub_env) : 512;
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = n_batch;
    cparams.n_ubatch = n_ubatch;
    cparams.n_seq_max = 1;
    cparams.n_threads = 8;
    cparams.n_threads_batch = 8;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.offload_kqv = false;
    cparams.op_offload = false;
    cparams.no_perf = false;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "unable to create context\n"); return 1; }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    // prefill. Modes:
    //   chunked           - cached prefix in n_batch=512 ubatches, then the suffix (the reference capture method)
    //   single-prefix     - one llama_process call for the whole prefix, then the suffix (negative control)
    //   no-cache-boundary - all n_prompt tokens in n_batch=512 ubatches, no cache boundary (sensitivity check)
    const int32_t split = (cached_prefix > 0 && cached_prefix < n_prompt) ? cached_prefix : n_prompt;
    if (strcmp(mode, "no-cache-boundary") == 0) {
        for (int32_t off = 0; off < n_prompt; off += 512) {
            const int32_t n = (n_prompt - off) < 512 ? (n_prompt - off) : 512;
            const bool last = (off + n == n_prompt);
            batch_set_tokens(batch, ids.data() + off, n, off, last ? n - 1 : -1);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "prefill decode failed at %d\n", off); return 1; }
        }
    } else if (split < n_prompt) {
        if (strcmp(mode, "single-prefix") == 0) {
            batch_set_tokens(batch, ids.data(), split, 0, -1);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "prefix decode failed\n"); return 1; }
        } else {
            for (int32_t off = 0; off < split; off += 512) {
                const int32_t n = (split - off) < 512 ? (split - off) : 512;
                batch_set_tokens(batch, ids.data() + off, n, off, -1);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "prefix decode failed at %d\n", off); return 1; }
            }
        }
        batch_set_tokens(batch, ids.data() + split, n_prompt - split, split, n_prompt - split - 1);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "suffix decode failed\n"); return 1; }
    } else {
        batch_set_tokens(batch, ids.data(), n_prompt, 0, n_prompt - 1);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "prefill decode failed\n"); return 1; }
    }

    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) { fprintf(stderr, "no logits at last position\n"); return 1; }
    if (const char * dump = getenv("REPLAY_DUMP_LOGITS")) {
        FILE * df = fopen(dump, "wb");
        if (!df) { fprintf(stderr, "cannot open %s for writing\n", dump); return 1; }
        fwrite(logits, 4, n_vocab, df);
        fclose(df);
        fprintf(stderr, "dumped %d logits to %s\n", n_vocab, dump);
    }

    // cosine, top-1, margin, max abs diff vs reference
    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        dot += (double) logits[i] * (double) ref[i];
        na += (double) logits[i] * (double) logits[i];
        nb += (double) ref[i] * (double) ref[i];
        const double d = fabs((double) logits[i] - (double) ref[i]);
        if (d > max_abs) max_abs = d;
    }
    const double cosine = dot / (sqrt(na) * sqrt(nb));
    const Top2 t_model = top2(logits, n_vocab);
    const Top2 t_ref = top2(ref.data(), n_vocab);
    const float margin = t_model.v0 - t_model.v1;
    const float ref_margin = t_ref.v0 - t_ref.v1;

    printf("case=%s n_prompt=%d cached_prefix=%d mode=%s n_batch=%u n_ubatch=%u\n", name, n_prompt, cached_prefix, mode, n_batch, n_ubatch);
    printf("prefill cosine=%.6f top1_model=%d top1_ref=%d top1_match=%d\n", cosine, t_model.id0, t_ref.id0, t_model.id0 == t_ref.id0);
    printf("margin_model=%.6f margin_ref=%.6f max_abs_diff=%.6f\n", margin, ref_margin, max_abs);

    // greedy continuation, comparing each step with the frozen reference
    int32_t pos = n_prompt;
    int32_t first_diff = -1;
    int32_t n_match = 0;
    for (int32_t s = 0; s < n_steps; ++s) {
        const Top2 t = top2(logits, n_vocab);
        const int32_t tok = t.id0;
        if (tok != steps[s].tok) {
            if (first_diff < 0) first_diff = s;
        } else {
            ++n_match;
        }
        if (s < 4 || tok != steps[s].tok) {
            printf("step %d: model_tok=%d (logit %.6f) ref_tok=%d (logit %.6f) runner_up=%d (%.6f)%s\n",
                   s, tok, t.v0, steps[s].tok, steps[s].glogit, steps[s].ru_id, steps[s].ru_logit,
                   tok == steps[s].tok ? "" : "  <-- DIFF");
        }
        // feed the model's own token back (free-running greedy)
        const int32_t one = tok;
        batch_set_tokens(batch, &one, 1, pos, 0);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "decode failed at step %d\n", s); return 1; }
        logits = llama_get_logits_ith(ctx, -1);
        pos += 1;
    }
    printf("greedy steps matched: %d/%d first_diff=%d\n", n_match, n_steps, first_diff);

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
