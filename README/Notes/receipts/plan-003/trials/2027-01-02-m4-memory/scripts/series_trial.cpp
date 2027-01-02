// M4 Plan 003 trial: 32K populated prefix with selectable ctx, mmap and KV types.
// Based on the frozen series.cpp runner; same batch/ubatch, flash attention and
// greedy schedule, but prints branch-start logits and accepts CTX/MMAP/KV/OUT env.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using Clock = chrono::steady_clock;
static double ms(Clock::time_point t) { return chrono::duration<double, milli>(Clock::now() - t).count(); }
static void check(bool v, const char *why) { if (!v) throw runtime_error(why); }
static string envs(const char *k, const char *d) {
    const char *v = getenv(k);
    return (v && *v) ? string(v) : string(d);
}
static int envi(const char *k, int d) { return stoi(envs(k, to_string(d).c_str())); }
static vector<llama_token> ids(const char *path, int n, int vocab) {
    ifstream f(path, ios::binary);
    vector<llama_token> v(n);
    check(f.read((char *)v.data(), 4 * n) && f.peek() == EOF, "expected fixed-length raw .u32 file");
    for (auto id : v) check(id >= 0 && id < vocab, "bad token");
    return v;
}
static void save_logits(llama_context *ctx, int nv, const string &path,
                        float &top1, float &top2, llama_token &best) {
    float *x = llama_get_logits_ith(ctx, -1);
    check(x, "no logits");
    best = 0;
    top1 = -INFINITY;
    top2 = -INFINITY;
    for (int i = 0; i < nv; ++i) {
        check(isfinite(x[i]), "nonfinite logit");
        if (x[i] > top1) {
            top2 = top1;
            top1 = x[i];
            best = i;
        } else if (x[i] > top2) {
            top2 = x[i];
        }
    }
    if (!path.empty()) {
        ofstream out(path, ios::binary);
        out.write(reinterpret_cast<const char *>(x), size_t(nv) * 4);
        check(bool(out), "writing logits");
    }
}
int main(int argc, char **argv) try {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    check(argc == 4, "trial model.gguf prompt32000.u32 suffix.u32");
    const int ctx_len = envi("CTX", 49152);
    const bool mmap = envi("MMAP", 1) != 0;
    const bool mlock = envi("MLOCK", 0) != 0;
    const string kv = envs("KV", "f16");
    const string out = envs("OUT", "");
    const int prompt_n = envi("PROMPT_N", 32000);
    auto t0 = Clock::now();
    llama_backend_init();
    auto p = llama_model_default_params();
    p.n_gpu_layers = 999;
    p.use_extra_bufts = false;
    p.load_mode = mlock ? (mmap ? LLAMA_LOAD_MODE_MMAP_MLOCK : LLAMA_LOAD_MODE_MLOCK)
                        : (mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE);
    auto model = llama_model_load_from_file(argv[1], p);
    check(model, "model load");
    int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto prompt = ids(argv[2], prompt_n, nv), suffix = ids(argv[3], 64, nv);
    auto c = llama_context_default_params();
    c.n_ctx = ctx_len;
    c.n_batch = 2048;
    c.n_ubatch = 512;
    c.n_seq_max = 1;
    c.type_k = c.type_v = GGML_TYPE_F16;
    if (kv == "k8") c.type_k = GGML_TYPE_Q8_0;
    else if (kv == "v8") c.type_v = GGML_TYPE_Q8_0;
    else if (kv == "both8") c.type_k = c.type_v = GGML_TYPE_Q8_0;
    else check(kv == "f16", "KV must be f16|k8|v8|both8");
    c.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    c.offload_kqv = true;
    c.no_perf = false;
    auto ctx = llama_init_from_model(model, c);
    check(ctx && llama_n_ctx(ctx) == (uint32_t)ctx_len, "context creation");
    auto batch = llama_batch_ext_init(ctx);
    check(batch, "batch");
    auto mem = llama_get_memory(ctx);
    auto feed = [&](const llama_token *x, int n, int pos) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; i++) {
            int idx = llama_batch_ext_add_token(batch, 0, x[i]);
            llama_pos v = pos + i;
            check(idx == i && llama_batch_ext_set_pos(batch, idx, &v), "bad batch");
        }
        check(llama_batch_ext_set_output_logits(batch, n - 1, true), "logits flag");
        check(!llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch), "decode failed");
        llama_synchronize(ctx);
    };
    // Warm prefill and single-token dispatch. Clear all state before measurement.
    const int warm_n = min(512, prompt_n);
    feed(prompt.data(), warm_n, 0);
    if (prompt_n > warm_n) feed(prompt.data() + warm_n, 1, warm_n);
    else feed(suffix.data(), 1, warm_n);
    llama_memory_clear(mem, true);
    llama_synchronize(ctx);
    check(llama_memory_seq_pos_max(mem, 0) < 0, "nonempty warmup state");
    printf("{\"event\":\"loaded\",\"ctx\":%d,\"batch\":2048,\"ubatch\":512,\"mmap\":%s,\"mlock\":%s,"
           "\"kv\":\"%s\",\"load_warm_ms\":%.4f}\n",
           ctx_len, mmap ? "true" : "false", mlock ? "true" : "false", kv.c_str(), ms(t0));
    double stage = 0;
    int pos = 0;
    while (pos < prompt_n) {
        int n = min(2048, prompt_n - pos);
        auto t = Clock::now();
        feed(prompt.data() + pos, n, pos);
        double dt = ms(t);
        pos += n;
        stage += dt;
        fprintf(stderr, "prefill %d/%d %.1f tok/s\n", pos, prompt_n, 1000 * n / dt);
        printf("{\"event\":\"chunk\",\"pos\":%d,\"n\":%d,\"ms\":%.6f}\n", pos, n, dt);
    }
    auto path = [&](const char *name) { return out.empty() ? string() : out + "/" + name; };
    float top1 = 0, top2 = 0;
    llama_token first = 0;
    auto ts = Clock::now();
    save_logits(ctx, nv, path("prefix.logits.f32"), top1, top2, first);
    double sample = ms(ts);
    check(llama_memory_seq_pos_max(mem, 0) == pos - 1, "incorrect prefill length");
    printf("{\"event\":\"prefill\",\"ctx\":%d,\"start\":0,\"stage_ms\":%.6f,\"cumulative_ms\":%.6f,"
           "\"stage_tps\":%.4f,\"pp_tps\":%.4f,\"first_id\":%d,\"top1\":%.9g,\"top2\":%.9g,"
           "\"margin\":%.9g,\"sample_ms\":%.6f}\n",
           pos, stage, stage, prompt_n * 1e3 / stage, prompt_n * 1e3 / stage, first, top1, top2, top1 - top2, sample);
    int cur = pos;
    auto generate = [&](llama_token id, const char *label, double ttft) {
        llama_token y[64] = {id};
        double step[63];
        auto t = Clock::now();
        for (int i = 1; i < 64; i++) {
            auto tick = Clock::now();
            feed(y + i - 1, 1, cur++);
            save_logits(ctx, nv, "", top1, top2, y[i]);
            step[i - 1] = ms(tick);
        }
        double dt = ms(t);
        printf("{\"event\":\"%s\",\"ctx\":%d,\"prefix\":%d,\"ttft_ms\":%.6f,\"decode_ms\":%.6f,"
               "\"tps\":%.6f,\"ids\":[",
               label, prompt_n, cur - 63, ttft, dt, 63000. / dt);
        for (int i = 0; i < 64; i++) printf("%s%d", i ? "," : "", y[i]);
        printf("],\"step_ms\":[");
        for (int i = 0; i < 63; i++) printf("%s%.6f", i ? "," : "", step[i]);
        printf("]}\n");
        return y[63];
    };
    auto pending = generate(first, "decode", stage + sample);
    vector<llama_token> tail = {pending};
    tail.insert(tail.end(), suffix.begin(), suffix.end());
    auto t = Clock::now();
    feed(tail.data(), 65, cur);
    cur += 65;
    float ct1 = 0, ct2 = 0;
    llama_token next = 0;
    save_logits(ctx, nv, path("cached.logits.f32"), ct1, ct2, next);
    double cfeed_ms = ms(t);
    printf("{\"event\":\"cached_head\",\"ctx\":%d,\"first_id\":%d,\"top1\":%.9g,\"top2\":%.9g,"
           "\"margin\":%.9g,\"feed_ms\":%.6f}\n",
            prompt_n, next, ct1, ct2, ct1 - ct2, cfeed_ms);
    generate(next, "cached", cfeed_ms);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const exception &e) {
    fprintf(stderr, "trial: %s\n", e.what());
    return 1;
}
