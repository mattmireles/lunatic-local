//! Muse Glimmer 1.5 chat rendering against Meta's official GGUF `tokenizer.chat_template`.
//!
//! `fixtures/glimmer_chat_template.json` holds ten conversations rendered directly by Jinja2
//! using the `tokenizer.chat_template` embedded in `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`:
//! no-tools, folded system + effort normalization, flat tools, namespace & deferred tools,
//! multi-turn tool call + reasoning + commentary + tool result, parallel tool calls,
//! special-token/media-tag/attribute escaping, `response_format` `json_schema`, multimodal image
//! + tool, and `developer` role folding/replay.

use serde_json::Value;
use serve::glimmer_chat::{
    parse_glimmer_messages, render_glimmer_string, render_glimmer_tokens_with_hints,
    GlimmerMediaMode, GlimmerRenderOpts, GlimmerToolChoice,
};

fn fixture() -> (String, Vec<Value>) {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/glimmer_chat_template.json"
    );
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let current_date = v["current_date"].as_str().unwrap().to_string();
    let cases = v["cases"].as_array().unwrap().clone();
    assert_eq!(cases.len(), 10);
    (current_date, cases)
}

fn opts_of(req: &Value, current_date: &str) -> GlimmerRenderOpts {
    GlimmerRenderOpts {
        reasoning_effort: req
            .get("reasoning_effort")
            .and_then(Value::as_str)
            .map(str::to_string),
        enable_thinking: None,
        cutoff_date: None,
        current_date: Some(Some(current_date.to_string())),
        deferred_render_mode: None,
        response_format: req.get("response_format").cloned(),
        tool_choice: GlimmerToolChoice::Auto,
        media_mode: GlimmerMediaMode::TemplatePatch,
    }
}

#[test]
fn glimmer_render_string_matches_reference() {
    let (current_date, cases) = fixture();
    let mut failed = Vec::new();
    for c in cases {
        let name = c["name"].as_str().unwrap();
        let req = &c["request"];
        let messages = parse_glimmer_messages(None, &req["messages"]);
        let opts = opts_of(req, &current_date);
        let got = render_glimmer_string(&messages, req.get("tools"), &opts).unwrap();
        let want = c["prompt"].as_str().unwrap();
        if got != want {
            let first_diff = got
                .bytes()
                .zip(want.bytes())
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(want.len()));
            let lo = first_diff.saturating_sub(40);
            let hi_got = (first_diff + 80).min(got.len());
            let hi_want = (first_diff + 80).min(want.len());
            eprintln!(
                "case {name}: diff at byte {first_diff} (len got {} want {})\n  want {:?}\n  got  {:?}",
                got.len(),
                want.len(),
                &want[lo..hi_want],
                &got[lo..hi_got]
            );
            failed.push(name.to_string());
        }
    }
    assert!(
        failed.is_empty(),
        "render_glimmer_string differs from the reference for {failed:?}"
    );
}

#[test]
#[ignore = "needs the real Muse Glimmer 1.5 GGUF in GLIMMER_GGUF (tokenizer only)"]
fn glimmer_render_tokens_match_real_tokenizer() {
    let path = std::env::var("GLIMMER_GGUF")
        .expect("set GLIMMER_GGUF to Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
    let tok = tokenizer::Tokenizer::from_gguf(
        &gguf::Gguf::open(std::path::Path::new(&path)).unwrap(),
    )
    .unwrap();
    let id_bos = tok.special_id("<|begin_of_text|>").unwrap();
    let id_start = tok.special_id("<|start|>").unwrap();
    let id_msg = tok.special_id("<|message|>").unwrap();
    let id_eom = tok.special_id("<|eom|>").unwrap();
    let id_eot = tok.special_id("<|eot|>").unwrap();
    assert_eq!(id_bos, 200000);
    assert_eq!(id_eom, 200007);
    assert_eq!(id_eot, 200008);
    assert_eq!(id_start, 200022);
    assert_eq!(id_msg, 200023);

    let (current_date, cases) = fixture();
    for c in cases {
        let name = c["name"].as_str().unwrap();
        let req = &c["request"];
        let messages = parse_glimmer_messages(None, &req["messages"]);
        let opts = opts_of(req, &current_date);
        let rendered = render_glimmer_tokens_with_hints(&tok, &messages, req.get("tools"), &opts)
            .unwrap();
        let prompt = c["prompt"].as_str().unwrap();
        assert_eq!(rendered.ids[0], id_bos, "{name}: must start with BOS");
        assert_eq!(
            rendered.ids.iter().filter(|&&t| t == id_start).count(),
            prompt.matches("<|start|>").count(),
            "{name}: <|start|> count mismatch"
        );
        assert_eq!(
            rendered.ids.iter().filter(|&&t| t == id_msg).count(),
            prompt.matches("<|message|>").count(),
            "{name}: <|message|> count mismatch"
        );
        assert_eq!(
            rendered.ids.iter().filter(|&&t| t == id_eom).count(),
            prompt.matches("<|eom|>").count(),
            "{name}: <|eom|> count mismatch"
        );
        assert_eq!(
            rendered.ids.iter().filter(|&&t| t == id_eot).count(),
            prompt.matches("<|eot|>").count(),
            "{name}: <|eot|> count mismatch"
        );
        assert!(
            rendered.hints.base_end.is_some(),
            "{name}: expected base_end hint"
        );
        assert!(
            rendered.hints.pre_gen_end.is_some(),
            "{name}: expected pre_gen_end hint"
        );
    }
}
