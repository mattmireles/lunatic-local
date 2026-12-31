//! Qwen3.5/3.6/3.8 native tool protocol renderer shared by the generation surfaces.
//!
//! Qwen3.x uses the `<tools>` declaration block, `<function=...>` / `<parameter=...>` calls and
//! grouped `<tool_response>` results. This module reuses the Qwen4 rich-message types,
//! normalized tool schemas and content-part rendering while keeping the Qwen3.x template
//! differences (merged leading system block, multi-step `<think>` history rule, grouped tool
//! results) in one place. Ordinary tool-free prompts stay on the generic renderer.

use anyhow::Result;
use serde_json::Value;
use tokenizer::Tokenizer;

use crate::qwen4_chat::{
    as_text, render_content_parts, EncodeSegment, Qwen4ContentPart, Qwen4Message, IM_END, IM_START, THINK_C, THINK_O,
    TOOL_CALL_C, TOOL_CALL_O,
};

const TOOL_RESPONSE_O: &str = "<tool_response>";
const TOOL_RESPONSE_C: &str = "</tool_response>";

fn sp(segs: &mut Vec<EncodeSegment>, text: &str) {
    if !text.is_empty() {
        segs.push(EncodeSegment {
            text: text.to_string(),
            allow_special: true,
        });
    }
}

fn dt(segs: &mut Vec<EncodeSegment>, text: &str) {
    if !text.is_empty() {
        segs.push(EncodeSegment {
            text: text.to_string(),
            allow_special: false,
        });
    }
}

/// Cheap structural check for native tool history before the rich parser clones the message
/// history. Mirrors the rich-parser tool-history predicate exactly: a raw `tool` turn, an
/// assistant `tool_calls` array or `tool_use` block, or any `tool_result` block (which
/// `parse_rich_messages` expands into a standalone `tool` turn).
pub(crate) fn raw_messages_have_tool_history(messages: &Value) -> bool {
    let Some(arr) = messages.as_array() else { return false };
    arr.iter().any(|m| {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        if role == "tool" {
            return true;
        }
        let content_blocks = || m.get("content").and_then(|c| c.as_array());
        if content_blocks().is_some_and(|blocks| {
            blocks
                .iter()
                .any(|b| b.get("type").and_then(|t| t.as_str()) == Some("tool_result"))
        }) {
            return true;
        }
        role == "assistant"
            && (m.get("tool_calls").and_then(|t| t.as_array()).is_some_and(|a| !a.is_empty())
                || content_blocks().is_some_and(|blocks| {
                    blocks
                        .iter()
                        .any(|b| b.get("type").and_then(|t| t.as_str()) == Some("tool_use"))
                }))
    })
}

fn schema_safe_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

fn schema_type_name(schema: &Value) -> String {
    if let Some(t) = schema.get("type").and_then(Value::as_str) {
        return t.to_string();
    }
    if let Some(arr) = schema.get("type").and_then(Value::as_array) {
        if let Some(t) = arr.iter().filter_map(Value::as_str).find(|t| *t != "null") {
            return t.to_string();
        }
    }
    if schema.get("properties").is_some() {
        return "object".to_string();
    }
    if schema.get("items").is_some() {
        return "array".to_string();
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(arr) = schema.get(key).and_then(Value::as_array) {
            for c in arr {
                let t = schema_type_name(c);
                if t != "unknown" && t != "null" {
                    return t;
                }
            }
        }
    }
    "unknown".to_string()
}

fn collect_schema_keys(schema: &Value, out: &mut Vec<(String, String)>) {
    if out.len() >= 64 {
        return;
    }
    if let Some(props) = schema.get("properties").and_then(Value::as_object) {
        // Optional properties are intentionally left to the target; only required keys are
        // known continuations in all valid outputs.
        if let Some(req) = schema.get("required").and_then(Value::as_array) {
            for k in req.iter().filter_map(Value::as_str) {
                let Some(v) = props.get(k) else { continue };
                if schema_safe_name(k) && !out.iter().any(|(x, _)| x == k) {
                    out.push((k.to_string(), schema_type_name(v)));
                    if out.len() >= 64 {
                        return;
                    }
                }
                collect_schema_keys(v, out);
            }
        }
    }
    if let Some(items) = schema.get("items") {
        collect_schema_keys(items, out);
    }
    for c in schema
        .get("anyOf")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .chain(schema.get("oneOf").and_then(Value::as_array).into_iter().flatten())
    {
        collect_schema_keys(c, out);
    }
}
fn append_json_key_views(
    tok: &Tokenizer,
    keys: &[(String, String)],
    prompt_ids: &[u32],
    views: &mut Vec<Vec<u32>>,
) -> Result<()> {
    let mut added = 0usize;
    for (ki, (key, ty)) in keys.iter().enumerate() {
        let ty = ty.as_str();
        let (suffix_compact, suffix_pretty) = match ty {
            "string" => ("\":\"", "\": \""),
            "object" => ("\":{", "\": {"),
            "array" => ("\":[", "\": ["),
            "number" | "integer" | "boolean" => ("\":", "\": "),
            _ => continue,
        };
        if ki == 0 {
            let forms = [
                format!("{{\"{key}{suffix_compact}"),
                format!("{{\n  \"{key}{suffix_pretty}"),
            ];
            for text in forms {
                if added >= 64 {
                    return Ok(());
                }
                let v = tok.tokenize_segment(&text, false)?;
                if v.len() >= 3 {
                    views.push(v);
                    added += 1;
                }
                if prompt_ids.len() >= 2 && added < 64 {
                    let mut a = vec![prompt_ids[prompt_ids.len() - 2], prompt_ids[prompt_ids.len() - 1]];
                    a.extend(tok.tokenize_segment(&text, false)?);
                    if a.len() >= 4 {
                        views.push(a);
                        added += 1;
                    }
                }
            }
        } else {
            // Both compact separators (after a string value vs after a numeric/bool/object
            // value) and both pretty separators; the current key's type fixes the trailing
            // colon/quote form so the same 3-gram never carries conflicting continuations.
            let forms = [
                format!("\",\"{key}{suffix_compact}"),
                format!(",\"{key}{suffix_compact}"),
                format!("\",\n  \"{key}{suffix_pretty}"),
                format!(",\n  \"{key}{suffix_pretty}"),
            ];
            for text in forms {
                if added >= 64 {
                    return Ok(());
                }
                let v = tok.tokenize_segment(&text, false)?;
                if v.len() >= 3 {
                    views.push(v);
                    added += 1;
                }
            }
        }
    }
    Ok(())
}
/// Known-key / known-delimiter JSON views for a `response_format: json_schema` object.
/// Values, optional fields and closing delimiters are left to the target.
///
/// These are ordinary `ShadowBurstDrafter` shadow views: they never reserve tokens or use the
/// explicit `prediction_tokens` / `from_prediction` path, and every proposed token is still
/// verified by the target model.
pub(crate) fn json_schema_shadow_views(
    tok: &Tokenizer,
    schema: &Value,
    prompt_ids: &[u32],
) -> Result<Vec<Vec<u32>>> {
    let mut keys = Vec::new();
    collect_schema_keys(schema, &mut keys);
    let mut views = Vec::new();
    append_json_key_views(tok, &keys, prompt_ids, &mut views)?;
    Ok(views)
}

/// Schema-aware draft fragments for Qwen3.5 native tool calls.
///
/// Proposes deterministic template wrappers, required parameter names from the normalized tool
/// schema, and known JSON object keys from nested parameter schemas; optional fields, values and
/// uncertain branches are left to the target. Every proposed token goes through the target
/// verifier and the ordinary speculation cost policy.
pub(crate) fn schema_shadow_views(
    tok: &Tokenizer,
    tools_norm: &[Value],
    prompt_ids: &[u32],
) -> Result<Vec<Vec<u32>>> {
    let Some((_, close_id)) = tok.qwen_tool_call_ids() else {
        return Ok(Vec::new());
    };
    if tools_norm.is_empty() {
        return Ok(Vec::new());
    }
    let safe_name = schema_safe_name;
    let mut parsed: Vec<(String, Vec<String>, Vec<(String, String)>)> = Vec::new();
    for tool in tools_norm {
        let Some(f) = tool.get("function") else { continue };
        let Some(name) = f.get("name").and_then(Value::as_str) else { continue };
        if !safe_name(name) {
            continue;
        }
        let params = f.get("parameters");
        let props = params
            .and_then(|p| p.get("properties"))
            .and_then(Value::as_object);
        let mut required = Vec::new();
        if let Some(req) = params.and_then(|p| p.get("required")).and_then(Value::as_array) {
            for k in req.iter().filter_map(Value::as_str) {
                if safe_name(k) && props.is_none_or(|m| m.contains_key(k)) && !required.iter().any(|x| x == k) {
                    required.push(k.to_string());
                }
            }
        }
        // Known JSON keys from object-valued parameter schemas (nested objects included).
        let mut json_keys: Vec<(String, String)> = Vec::new();
        if let Some(props) = props {
            for key in required.iter().filter_map(|k| props.get(k)) {
                collect_schema_keys(key, &mut json_keys);
            }
        }
        parsed.push((name.to_string(), required, json_keys));
    }
    if parsed.is_empty() {
        return Ok(Vec::new());
    }

    let open_and_newline = tok.tokenize_protocol_segment(&format!("{TOOL_CALL_O}\n"))?;
    let mut views = Vec::new();
    // Per-tool opening views (unanchored; work after any leading assistant text).
    for (name, required, _) in &parsed {
        let mut v = open_and_newline.clone();
        v.extend(tok.tokenize_segment(&format!("<function={name}>\n"), false)?);
        for key in required {
            v.extend(tok.tokenize_segment(&format!("<parameter={key}>\n"), false)?);
        }
        views.push(v);
    }
    // Prompt-tail anchored opening for the first required tool call. When the model selects
    // `<tool_call>` as its first generated token, the target 3-gram matches here and drafts the
    // wrapper without touching non-tool answers. Multiple tools share the deterministic wrapper
    // prefix; target verification rejects a wrong function name and the per-tool view resumes.
    if prompt_ids.len() >= 2 {
        let mut v = vec![prompt_ids[prompt_ids.len() - 2], prompt_ids[prompt_ids.len() - 1]];
        v.extend_from_slice(&open_and_newline);
        let (name, required, _) = &parsed[0];
        v.extend(tok.tokenize_segment(&format!("<function={name}>\n"), false)?);
        for key in required {
            v.extend(tok.tokenize_segment(&format!("<parameter={key}>\n"), false)?);
        }
        views.push(v);
    }
    // Per-tool post-header views draft required `<parameter=...>` markers once the model has
    // emitted the selected function header (safe for multi-tool declarations).
    for (name, required, _) in &parsed {
        let header = tok.tokenize_segment(&format!("<function={name}>"), false)?;
        if header.len() >= 2 && !required.is_empty() {
            let mut v = header[header.len() - 2..].to_vec();
            v.extend(tok.tokenize_segment("\n", false)?);
            for key in required {
                v.extend(tok.tokenize_segment(&format!("<parameter={key}>\n"), false)?);
            }
            views.push(v);
        }
    }
    // Closing wrapper after a value: starts with the delimiter tokens so matching begins once the
    // target itself has emitted the first two tokens of `\n</parameter>` (no value guessing).
    let mut closing = tok.tokenize_segment("\n</parameter>\n</function>\n", false)?;
    closing.push(close_id);
    views.push(closing);
    // Known JSON keys and delimiters for object-valued parameters. Values and optional keys
    // are never proposed.
    for (_, _, keys) in &parsed {
        append_json_key_views(tok, keys, prompt_ids, &mut views)?;
    }
    Ok(views)
}

/// Render message content parts and trim whitespace only at the outer edges of the rendered
/// content run, matching the Qwen3.x template's `{trimmed content}` slots and Qwen4's
/// first/last-segment rule. Interior whitespace between adjacent text/media parts is preserved.
fn render_trimmed_content_parts(segs: &mut Vec<EncodeSegment>, parts: &[Qwen4ContentPart], image_sentinel: bool) {
    let mut content = Vec::new();
    render_content_parts(&mut content, parts, image_sentinel);
    for seg in content.iter_mut() {
        if seg.text.is_empty() {
            continue;
        }
        if seg.allow_special {
            break;
        }
        seg.text = seg.text.trim_start().to_string();
        if !seg.text.is_empty() {
            break;
        }
    }
    for seg in content.iter_mut().rev() {
        if seg.text.is_empty() {
            continue;
        }
        if seg.allow_special {
            break;
        }
        seg.text = seg.text.trim_end().to_string();
        if !seg.text.is_empty() {
            break;
        }
    }
    segs.extend(content.into_iter().filter(|seg| !seg.text.is_empty()));
}

/// The static `<tools>` declaration block. Client schemas are `dt` (data) segments so literal
/// protocol markers inside them can never become control tokens.
fn render_tools_block(segs: &mut Vec<EncodeSegment>, tools_norm: &[Value]) {
    sp(
        segs,
        "# Tools\n\n\
         You have access to the following functions:\n\n\
         <tools>\n",
    );
    for t in tools_norm {
        dt(segs, &serde_json::to_string(t).unwrap_or_default());
        sp(segs, "\n");
    }
    sp(
        segs,
        "</tools>\n\n\
         If you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
         <tool_call>\n\
         <function=example_function_name>\n\
         <parameter=example_parameter_1>\n\
         value_1\n\
         </parameter>\n\
         <parameter=example_parameter_2>\n\
         This is the value for the second parameter\n\
         that can span\n\
         multiple lines\n\
         </parameter>\n\
         </function>\n\
         </tool_call>\n\n\
         <IMPORTANT>\n\
         Reminder:\n\
         - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
         - Required parameters MUST be specified\n\
         - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
         - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
         </IMPORTANT>",
    );
}

#[derive(Default)]
struct Qwen35SegMarks {
    base_end_seg: Option<usize>,
    first_turn_end_seg: Option<usize>,
    last_asst_end_seg: Option<usize>,
    pre_gen_seg: Option<usize>,
    cache_control_segs: Vec<usize>,
}

fn encode_qwen35_segments(
    messages: &[Qwen4Message],
    tools_norm: &[Value],
    reasoning_effort: Option<&str>,
    image_sentinel: bool,
) -> (Vec<EncodeSegment>, Qwen35SegMarks) {
    let mut segs = Vec::with_capacity(messages.len() * 6 + 32);
    let mut marks = Qwen35SegMarks::default();

    // Leading system messages merge into the synthetic tools block (or form the leading system
    // block when tools are absent). An empty leading system message leaves no trace.
    let leading_len = messages.iter().take_while(|m| m.role == "system").count();
    let leading = &messages[..leading_len];
    let mut leading_contents: Vec<Vec<EncodeSegment>> = Vec::new();
    for m in leading {
        let mut content = Vec::new();
        render_trimmed_content_parts(&mut content, &m.content, image_sentinel);
        if !content.is_empty() {
            leading_contents.push(content);
        }
    }
    let has_tools = !tools_norm.is_empty();
    if has_tools || !leading_contents.is_empty() {
        sp(&mut segs, &format!("{IM_START}system\n"));
        if has_tools {
            render_tools_block(&mut segs, tools_norm);
        }
        if !leading_contents.is_empty() {
            if has_tools {
                sp(&mut segs, "\n\n");
            }
            for (i, content) in leading_contents.into_iter().enumerate() {
                if i > 0 {
                    sp(&mut segs, "\n\n");
                }
                segs.extend(content);
            }
        }
        sp(&mut segs, &format!("{IM_END}\n"));
        marks.base_end_seg = Some(segs.len());
        if leading.iter().any(|m| m.cache_control) {
            marks.cache_control_segs.push(segs.len());
        }
    }

    let last_user_idx = messages.iter().rposition(|m| m.role == "user");
    let last_asst_idx = messages.iter().rposition(|m| m.role == "assistant");

    let mut i = leading_len;
    while i < messages.len() {
        if messages[i].role == "tool" {
            let start = i;
            while i < messages.len() && messages[i].role == "tool" {
                i += 1;
            }
            // Consecutive tool results render as one user turn in input order.
            sp(&mut segs, &format!("{IM_START}user\n"));
            for (k, m) in messages[start..i].iter().enumerate() {
                if k > 0 {
                    sp(&mut segs, "\n");
                }
                sp(&mut segs, &format!("{TOOL_RESPONSE_O}\n"));
                render_trimmed_content_parts(&mut segs, &m.content, image_sentinel);
                sp(&mut segs, &format!("\n{TOOL_RESPONSE_C}"));
            }
            sp(&mut segs, &format!("{IM_END}\n"));
            let seg_end = segs.len();
            if marks.first_turn_end_seg.is_none() {
                marks.first_turn_end_seg = Some(seg_end);
            }
            if messages[start..i].iter().any(|m| m.cache_control) {
                marks.cache_control_segs.push(seg_end);
            }
            continue;
        }

        match messages[i].role.as_str() {
            "system" => {
                sp(&mut segs, &format!("{IM_START}system\n"));
                render_trimmed_content_parts(&mut segs, &messages[i].content, image_sentinel);
                sp(&mut segs, &format!("{IM_END}\n"));
            }
            "assistant" => {
                sp(&mut segs, &format!("{IM_START}assistant\n"));
                // Multi-step tool exchange rule: assistant turns after the last real user query
                // (or in a history with no user turn at all) carry their `<think>` block; earlier
                // conversation turns render content only.
                if last_user_idx.is_none_or(|u| i > u) {
                    sp(&mut segs, &format!("{THINK_O}\n"));
                    if let Some(rc) = messages[i].reasoning_content.as_deref() {
                        // The streaming driver captures the trailing `\n` of the generated
                        // `<think>...\n</think>` span into `reasoning_content`; strip the outer
                        // whitespace so replaying it emits exactly one `\n` before `</think>`
                        // (matching the official template and preserving KV prefix reuse).
                        dt(&mut segs, rc.trim());
                    }
                    sp(&mut segs, &format!("\n{THINK_C}\n\n"));
                }
                let mut content_segs = Vec::new();
                render_trimmed_content_parts(&mut content_segs, &messages[i].content, image_sentinel);
                // Only assistant text counts as pre-call content; media scaffolding alone does
                // not insert a blank line before `<tool_call>`.
                let has_content = content_segs.iter().any(|s| !s.allow_special && !s.text.is_empty());
                segs.extend(content_segs);
                for (ci, tc) in messages[i].tool_calls.iter().enumerate() {
                    if ci == 0 {
                        if has_content {
                            sp(&mut segs, "\n\n");
                        }
                    } else {
                        sp(&mut segs, "\n");
                    }
                    sp(&mut segs, &format!("{TOOL_CALL_O}\n"));
                    let mut body = String::new();
                    body.push_str("<function=");
                    body.push_str(&tc.name);
                    body.push_str(">\n");
                    for (k, v) in &tc.arguments {
                        body.push_str("<parameter=");
                        body.push_str(k);
                        body.push_str(">\n");
                        body.push_str(&as_text(v));
                        body.push_str("\n</parameter>\n");
                    }
                    body.push_str("</function>\n");
                    dt(&mut segs, &body);
                    sp(&mut segs, TOOL_CALL_C);
                }
                sp(&mut segs, &format!("{IM_END}\n"));
            }
            _ => {
                sp(&mut segs, &format!("{IM_START}user\n"));
                render_trimmed_content_parts(&mut segs, &messages[i].content, image_sentinel);
                sp(&mut segs, &format!("{IM_END}\n"));
            }
        }
        let seg_end = segs.len();
        if marks.first_turn_end_seg.is_none() {
            marks.first_turn_end_seg = Some(seg_end);
        }
        if Some(i) == last_asst_idx && i + 1 < messages.len() {
            marks.last_asst_end_seg = Some(seg_end);
        }
        if messages[i].cache_control {
            marks.cache_control_segs.push(seg_end);
        }
        i += 1;
    }

    // Generation suffix: the history assistant turns never echo the scaffold, so callers anchor
    // the prefix cache immediately before it.
    sp(&mut segs, &format!("{IM_START}assistant\n"));
    marks.pre_gen_seg = Some(segs.len());
    sp(&mut segs, crate::Engine::chat_effort_scaffold(reasoning_effort));

    (segs, marks)
}

pub(crate) fn render_tokens_with_hints(
    tok: &Tokenizer,
    messages: &[Qwen4Message],
    tools_norm: &[Value],
    reasoning_effort: Option<&str>,
) -> Result<(Vec<u32>, prefix_cache::PromptHints)> {
    let (segs, marks) = encode_qwen35_segments(messages, tools_norm, reasoning_effort, false);
    let mut ids = Vec::new();
    let mut base_end = None;
    let mut pre_gen_end = None;
    let mut first_turn_end = None;
    let mut breakpoints = Vec::new();
    for (si, s) in segs.iter().enumerate() {
        if s.allow_special {
            ids.extend(tok.tokenize_protocol_segment(&s.text)?);
        } else {
            ids.extend(tok.tokenize_segment(&s.text, false)?);
        }
        let seg_after = si + 1;
        if marks.base_end_seg == Some(seg_after) {
            base_end = Some(ids.len());
        }
        if marks.pre_gen_seg == Some(seg_after) {
            pre_gen_end = Some(ids.len());
        }
        if marks.first_turn_end_seg == Some(seg_after) {
            first_turn_end = Some(ids.len());
        }
        if marks.last_asst_end_seg == Some(seg_after) || marks.cache_control_segs.contains(&seg_after) {
            breakpoints.push(ids.len());
        }
    }
    breakpoints.sort_unstable();
    breakpoints.dedup();
    let hints = prefix_cache::PromptHints {
        base_end: base_end.filter(|&b| b >= 64),
        pre_gen_end: pre_gen_end.filter(|&p| p >= prefix_cache::MIN_ANCHOR_LEN && p < ids.len()),
        breakpoints,
        session_key: crate::http::session_key_from_region(
            &ids,
            base_end.unwrap_or(0),
            first_turn_end.or(base_end).unwrap_or(ids.len()),
        ),
    };
    Ok((ids, hints))
}

/// Render the prompt as a string with one `IMAGE_SENTINEL` per image part. Scaffolding stays
/// unguarded (and is tokenized with the protocol-aware tokenizer by the multimodal pipeline);
/// data segments pass through `guard_data_segment` so literal protocol markers, guard markers
/// and sentinel text in user/tool/schema content stay data.
pub(crate) fn render_string_with_images(
    messages: &[Qwen4Message],
    tools_norm: &[Value],
    reasoning_effort: Option<&str>,
) -> String {
    let (segs, _) = encode_qwen35_segments(messages, tools_norm, reasoning_effort, true);
    segs.into_iter()
        .map(|seg| {
            if seg.allow_special {
                seg.text
            } else {
                crate::guard_data_segment(seg.text)
            }
        })
        .collect()
}

