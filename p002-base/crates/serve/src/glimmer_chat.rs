//! Meta Muse Glimmer 1.5 (`muse-glimmer`) native chat & ATEM tool-calling protocol encoder
//! and token-ID-driven incremental streaming parser.
//!
//! Mirrors the official `tokenizer.chat_template` embedded in `Muse-Glimmer-1.5-30B`:
//! - Single opening `<|start|>system<|message|>...<|eot|>` folding leading `system`/`developer`
//!   messages, cutoff/current date, tool declarations (`// Tool metadata` + `// Function schemas`),
//!   optional `response_format` `json_schema`, `Reasoning strength`, and `# Valid recipients`.
//! - Safe segment tokenization (`allow_special: true` for protocol markers, `allow_special: false`
//!   for caller/tool/schema text) combined with the template's `esc` / `esc_header` / `esc_attr`.
//! - Token-ID-driven incremental ATEM streaming parser inspired by Splash 1.9.3's `OutputReader`
//!   (Apache-2.0): frames `<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`, and EOS strictly by
//!   token ID, streams `string`/untyped parameters live as JSON-escaped chunks, and coerces
//!   non-string parameters with schema-aware `convert_value`.

use anyhow::{bail, Result};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use tokenizer::Tokenizer;

use crate::qwen4_chat::EncodeSegment;

pub const BOS_TOK: &str = "<|begin_of_text|>";
pub const EOS_TOK: &str = "<|end_of_text|>";
pub const START_TOK: &str = "<|start|>";
pub const MSG_TOK: &str = "<|message|>";
pub const EOM_TOK: &str = "<|eom|>";
pub const EOT_TOK: &str = "<|eot|>";
pub const PATCH_TOK: &str = "<|patch|>";
pub const VIDEO_TOK: &str = "<|video|>";

pub const DEFAULT_CUTOFF_DATE: &str = "2026-02-28";

/// Reserved Glimmer recipient frame names that tools must not collide with.
pub const RESERVED_RECIPIENTS: &[&str] = &["self", "commentary", "user"];

const MAX_NAME_LENGTH: usize = 256;
const BLOCK_OPEN: &str = "<atem:function_calls>";
const BLOCK_CLOSE: &str = "</atem:function_calls>";
const INVOKE_OPEN: &str = "<atem:invoke name=\"";
const INVOKE_CLOSE: &str = "\">";
const ARGS_CLOSE: &str = "</atem:invoke>";
const PARAM_OPEN: &str = "<atem:parameter name=\"";
const PARAM_CLOSE_ATTR: &str = "\">";
const VALUE_CLOSE: &str = "</atem:parameter>";

const TOOL_DEFS_PREFIX: &str = "\
In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
<atem:function_calls>\n\
<atem:invoke name=\"$FUNCTION_NAME\">\n\
<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n\
...\n\
</atem:invoke>\n\
</atem:function_calls>\n\n\
String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
Here are the functions available in JSONSchema format:\n";

const TOOL_DEFS_SUFFIX: &str = "\n\n\
Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n\
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n\
to=example_tool_name_1.example_function_name_1\n\n\
<atem:function_calls>\n\
<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n\
<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n\
</atem:invoke>\n\
</atem:function_calls>\n\n\
to=example_tool_name_2.example_function_name_2\n\n\
<atem:function_calls>\n\
<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n\
<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n\
that can span\n\
\"multiple\" lines\n\
</atem:parameter>\n\
<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n\
</atem:invoke>\n\
</atem:function_calls>\n\n\
Tool Use Constraints:\n\
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GlimmerToolArgs {
    /// Parsed JSON object preserving insertion order.
    Object(Vec<(String, Value)>),
    /// Malformed or non-object JSON arguments replayed gracefully as text.
    Raw(String),
}

impl Default for GlimmerToolArgs {
    fn default() -> Self {
        Self::Object(Vec::new())
    }
}

#[derive(Debug, Clone, Default)]
pub struct GlimmerToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: GlimmerToolArgs,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GlimmerContentPart {
    Text(String),
    Image,
    Video,
}

#[derive(Debug, Clone, Default)]
pub struct GlimmerMessage {
    pub role: String,
    pub name: Option<String>,
    pub content: Vec<GlimmerContentPart>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<GlimmerToolCall>,
    pub tool_call_id: Option<String>,
    pub recipient: Option<String>,
    pub end_turn: Option<bool>,
    pub timestamp: Option<String>,
    pub cache_control: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum GlimmerToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Named(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GlimmerMediaMode {
    /// Emit `<|patch|>` / `<|video|>` matching the raw Jinja chat template.
    TemplatePatch,
    /// Emit `IMAGE_SENTINEL` (rewritten to `<|image_start|>`/`<|image_end|>` by `split_prompt_with_images_tokens`).
    #[default]
    ImageSentinel,
}

#[derive(Debug, Clone, Default)]
pub struct GlimmerRenderOpts {
    pub reasoning_effort: Option<String>,
    pub enable_thinking: Option<bool>,
    pub cutoff_date: Option<String>,
    /// `None` => use `LUNATIC_GLIMMER_CURRENT_DATE` or UTC `YYYY-MM-DD`.
    /// `Some(Some(d))` => use `d`. `Some(None)` => omit `Current date:`.
    pub current_date: Option<Option<String>>,
    pub deferred_render_mode: Option<String>,
    pub response_format: Option<Value>,
    pub tool_choice: GlimmerToolChoice,
    pub media_mode: GlimmerMediaMode,
}

#[derive(Debug, Clone)]
pub struct GlimmerRenderedPrompt {
    pub ids: Vec<u32>,
    pub hints: prefix_cache::PromptHints,
    /// True when the prompt ends in `<|start|>assistant` (or named-tool prefill) and requires
    /// the Glimmer recipient/ATEM stream parser rather than direct user-text streaming.
    pub recipient_open: bool,
    /// Set when Tier 2 `ToolChoice::Named(name)` + thinking-off prefilled
    /// `<|start|>assistant to=<name><|message|><atem:function_calls>\n<atem:invoke name="...">\n`.
    pub prefilled_tool: Option<String>,
    /// Registry of declared tools + parameter schemas for the stream parser.
    pub tool_registry: GlimmerToolRegistry,
}

#[derive(Debug, Clone)]
pub struct GlimmerRenderedString {
    pub prompt: String,
    pub recipient_open: bool,
    pub prefilled_tool: Option<String>,
    pub tool_registry: GlimmerToolRegistry,
}

/// Bitmask of JSON types a tool parameter accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ParamTypes(pub u8);

impl ParamTypes {
    pub const ANY: Self = Self(0);
    pub const STRING: u8 = 1 << 0;
    pub const INTEGER: u8 = 1 << 1;
    pub const NUMBER: u8 = 1 << 2;
    pub const BOOLEAN: u8 = 1 << 3;
    pub const NULL: u8 = 1 << 4;
    pub const ARRAY: u8 = 1 << 5;
    pub const OBJECT: u8 = 1 << 6;

    pub const fn contains(self, flag: u8) -> bool {
        (self.0 & flag) != 0
    }

    pub const fn is_string_streaming(self) -> bool {
        self.0 == 0 || self.0 == Self::STRING
    }
}

#[derive(Debug, Clone, Default)]
pub struct ToolParamSchema {
    pub properties: HashMap<String, ParamTypes>,
    pub additional: ParamTypes,
}

#[derive(Debug, Clone, Default)]
pub struct GlimmerToolRegistry {
    pub declared: Vec<String>,
    pub declared_set: HashSet<String>,
    pub namespaces: HashSet<String>,
    pub schemas: HashMap<String, ToolParamSchema>,
}

fn validate_tool_name(name: &str) -> Result<()> {
    if name.is_empty() || name.chars().count() > MAX_NAME_LENGTH {
        bail!("invalid tool name {name:?}: must be 1..={MAX_NAME_LENGTH} characters");
    }
    if name != name.trim_matches([' ', '\t', '\n', '\r']) {
        bail!("invalid tool name {name:?}: must not have leading or trailing whitespace");
    }
    if name.contains(['<', '>', '\n', '\r']) {
        bail!("invalid tool name {name:?}: must not contain '<', '>', or line breaks");
    }
    if RESERVED_RECIPIENTS.contains(&name) {
        bail!(
            "tool name {name:?} is reserved by Muse Glimmer recipient framing (self, commentary, user)"
        );
    }
    Ok(())
}

fn letters_only(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

fn type_flag_from_str(s: &str) -> Option<u8> {
    match s.trim().to_ascii_lowercase().as_str() {
        "string" | "str" | "text" => Some(ParamTypes::STRING),
        "integer" | "int" => Some(ParamTypes::INTEGER),
        "number" | "float" => Some(ParamTypes::NUMBER),
        "boolean" | "bool" => Some(ParamTypes::BOOLEAN),
        "null" => Some(ParamTypes::NULL),
        "array" | "list" => Some(ParamTypes::ARRAY),
        "object" | "dict" => Some(ParamTypes::OBJECT),
        _ => None,
    }
}

fn value_type_flag(v: &Value) -> u8 {
    match v {
        Value::Null => ParamTypes::NULL,
        Value::Bool(_) => ParamTypes::BOOLEAN,
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                ParamTypes::INTEGER
            } else {
                ParamTypes::NUMBER
            }
        }
        Value::String(_) => ParamTypes::STRING,
        Value::Array(_) => ParamTypes::ARRAY,
        Value::Object(_) => ParamTypes::OBJECT,
    }
}

fn lookup_local_ref<'a>(root: &'a Value, ref_str: &str) -> Option<&'a Value> {
    let frag = ref_str.strip_prefix('#')?;
    if frag.is_empty() {
        return Some(root);
    }
    let path = frag.strip_prefix('/')?;
    let mut cur = root;
    for raw_part in path.split('/') {
        let part = raw_part.replace("~1", "/").replace("~0", "~");
        match cur {
            Value::Object(m) => cur = m.get(&part)?,
            Value::Array(a) => {
                let idx: usize = part.parse().ok()?;
                cur = a.get(idx)?;
            }
            _ => return None,
        }
    }
    Some(cur)
}

fn narrow_types(a: ParamTypes, b: ParamTypes) -> ParamTypes {
    if a.0 == 0 {
        return b;
    }
    if b.0 == 0 {
        return a;
    }
    let mut both = a.0 & b.0;
    if (a.contains(ParamTypes::NUMBER) && b.contains(ParamTypes::INTEGER))
        || (a.contains(ParamTypes::INTEGER) && b.contains(ParamTypes::NUMBER))
    {
        both |= ParamTypes::INTEGER;
    }
    ParamTypes(both)
}

fn extract_schema_types(node: &Value, root: &Value, visited: &mut HashSet<usize>, depth: usize) -> ParamTypes {
    if depth > 32 {
        return ParamTypes::ANY;
    }
    let Some(obj) = node.as_object() else {
        return ParamTypes::ANY;
    };
    let ptr = node as *const Value as usize;
    if !visited.insert(ptr) {
        return ParamTypes::ANY;
    }
    let mut result = if let Some(t) = obj.get("type") {
        match t {
            Value::String(s) => ParamTypes(type_flag_from_str(s).unwrap_or(0)),
            Value::Array(arr) => {
                let mut mask = 0u8;
                let mut valid = !arr.is_empty();
                for item in arr {
                    if let Some(flag) = item.as_str().and_then(type_flag_from_str) {
                        mask |= flag;
                    } else {
                        valid = false;
                        break;
                    }
                }
                if valid { ParamTypes(mask) } else { ParamTypes::ANY }
            }
            _ => ParamTypes::ANY,
        }
    } else if let Some(c) = obj.get("const") {
        ParamTypes(value_type_flag(c))
    } else if let Some(Value::Array(vals)) = obj.get("enum") {
        let mut mask = 0u8;
        for v in vals {
            mask |= value_type_flag(v);
        }
        ParamTypes(mask)
    } else if let Some(Value::Array(members)) = obj.get("anyOf").or_else(|| obj.get("oneOf")) {
        let mut mask = 0u8;
        let mut any_unconstrained = false;
        for m in members {
            let mt = extract_schema_types(m, root, visited, depth + 1);
            if mt.0 == 0 {
                any_unconstrained = true;
                break;
            }
            mask |= mt.0;
        }
        if any_unconstrained { ParamTypes::ANY } else { ParamTypes(mask) }
    } else {
        ParamTypes::ANY
    };

    if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
        if let Some(target) = lookup_local_ref(root, ref_str) {
            let rt = extract_schema_types(target, root, visited, depth + 1);
            result = narrow_types(result, rt);
        }
    }
    if let Some(Value::Array(all)) = obj.get("allOf") {
        for m in all {
            let mt = extract_schema_types(m, root, visited, depth + 1);
            result = narrow_types(result, mt);
        }
    }
    visited.remove(&ptr);
    result
}

fn build_tool_param_schema(params: Option<&Value>) -> ToolParamSchema {
    let Some(root) = params else {
        return ToolParamSchema::default();
    };
    let resolved = if let Some(ref_str) = root.get("$ref").and_then(Value::as_str) {
        lookup_local_ref(root, ref_str).unwrap_or(root)
    } else {
        root
    };
    let mut schema = ToolParamSchema::default();
    if let Some(props) = resolved.get("properties").and_then(Value::as_object) {
        for (k, v) in props {
            let mut visited = HashSet::new();
            schema.properties.insert(k.clone(), extract_schema_types(v, root, &mut visited, 0));
        }
    }
    if let Some(add) = resolved.get("additionalProperties") {
        if add.is_object() {
            let mut visited = HashSet::new();
            schema.additional = extract_schema_types(add, root, &mut visited, 0);
        }
    }
    schema
}

/// Normalize OpenAI/Anthropic/Responses/Namespace tool definitions while preserving namespaces
/// and `defer_loading` flags for exact Glimmer template rendering.
pub(crate) fn normalize_glimmer_tools(tools: Option<&Value>) -> Vec<Value> {
    let Some(Value::Array(arr)) = tools else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for t in arr {
        let Some(obj) = t.as_object() else {
            continue;
        };
        if obj.get("type").and_then(Value::as_str) == Some("namespace") {
            out.push(t.clone());
        } else if obj.get("type").and_then(Value::as_str) == Some("function")
            && obj.get("function").is_some()
        {
            out.push(t.clone());
        } else if let Some(f) = obj.get("function") {
            out.push(json!({"type": "function", "function": f}));
        } else if let Some(inp) = obj.get("input_schema") {
            // Anthropic tool format -> OpenAI function format
            let mut fn_obj = Map::new();
            if let Some(n) = obj.get("name") {
                fn_obj.insert("name".into(), n.clone());
            }
            if let Some(d) = obj.get("description") {
                fn_obj.insert("description".into(), d.clone());
            }
            fn_obj.insert("parameters".into(), inp.clone());
            if let Some(dl) = obj.get("defer_loading") {
                fn_obj.insert("defer_loading".into(), dl.clone());
            }
            out.push(json!({"type": "function", "function": Value::Object(fn_obj)}));
        } else if obj.get("name").is_some() {
            // Responses flat function tool or bare function object
            let mut fn_obj = Map::new();
            for (k, v) in obj {
                if k != "type" {
                    fn_obj.insert(k.clone(), v.clone());
                }
            }
            out.push(json!({"type": "function", "function": Value::Object(fn_obj)}));
        }
    }
    out
}

impl GlimmerToolRegistry {
    pub fn from_tools(tools: Option<&Value>) -> Result<Self> {
        let norm = normalize_glimmer_tools(tools);
        Self::from_normalized(&norm)
    }

    pub(crate) fn from_normalized(norm: &[Value]) -> Result<Self> {
        let mut reg = Self::default();
        for tool in norm {
            if tool.get("type").and_then(Value::as_str) == Some("namespace") {
                let ns_name = tool.get("name").and_then(Value::as_str).unwrap_or("");
                validate_tool_name(ns_name)?;
                reg.namespaces.insert(ns_name.to_lowercase());
                if let Some(members) = tool.get("tools").and_then(Value::as_array) {
                    for m in members {
                        let mfn = m.get("function").unwrap_or(m);
                        let fname = mfn.get("name").and_then(Value::as_str).unwrap_or("");
                        if fname.is_empty()
                            || fname != fname.trim_matches([' ', '\t', '\n', '\r'])
                            || fname.contains(['<', '>', '\n', '\r'])
                        {
                            bail!("invalid namespace member tool name {fname:?}");
                        }
                        let full = format!("{ns_name}.{fname}");
                        validate_tool_name(&full)?;
                        if reg.declared_set.insert(full.clone()) {
                            reg.declared.push(full.clone());
                        }
                        reg.schemas
                            .insert(full, build_tool_param_schema(mfn.get("parameters")));
                    }
                }
            } else {
                let f = tool.get("function").unwrap_or(tool);
                let name = f.get("name").and_then(Value::as_str).unwrap_or("");
                validate_tool_name(name)?;
                if let Some((ns, _)) = name.split_once('.') {
                    if !ns.is_empty() {
                        reg.namespaces.insert(ns.to_lowercase());
                    }
                }
                if reg.declared_set.insert(name.to_string()) {
                    reg.declared.push(name.to_string());
                }
                reg.schemas
                    .insert(name.to_string(), build_tool_param_schema(f.get("parameters")));
            }
        }
        Ok(reg)
    }

    pub fn has_tools(&self) -> bool {
        !self.declared.is_empty()
    }

    fn matches_case(&self, name: &str) -> Vec<String> {
        if self.declared_set.contains(name) {
            return vec![name.to_string()];
        }
        let lower = name.to_lowercase();
        self.declared
            .iter()
            .filter(|d| d.to_lowercase() == lower)
            .cloned()
            .collect()
    }

    /// Reconcile a written recipient/invoke name against declared tools (mirroring Splash 1.9.3's
    /// `ToolPolicy.declared_name(..., namespaces=True)`).
    pub fn declared_name(&self, name: &str) -> Option<String> {
        let mut matches = self.matches_case(name);
        if matches.is_empty() {
            if let Some((head, tail)) = name.split_once('.') {
                if !self.namespaces.contains(&head.to_lowercase()) {
                    let mut combined = self.matches_case(head);
                    for m in self.matches_case(tail) {
                        if !combined.contains(&m) {
                            combined.push(m);
                        }
                    }
                    let letters = letters_only(name);
                    let suffix_collision = !tail.is_empty()
                        && !letters.is_empty()
                        && self
                            .declared
                            .iter()
                            .filter(|d| !combined.contains(*d))
                            .any(|other| letters_only(other).ends_with(&letters));
                    if suffix_collision {
                        return None;
                    }
                    matches = combined;
                }
            }
        }
        if matches.len() == 1 {
            Some(matches.remove(0))
        } else {
            None
        }
    }

    pub fn param_types(&self, tool_name: &str, param_name: &str) -> ParamTypes {
        let Some(schema) = self.schemas.get(tool_name) else {
            return ParamTypes::ANY;
        };
        schema
            .properties
            .get(param_name)
            .copied()
            .unwrap_or(schema.additional)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlimmerControl {
    Start,
    Message,
    Eom,
    Eot,
    Eos,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GlimmerSpecialIds {
    pub start: Option<u32>,
    pub message: Option<u32>,
    pub eom: Option<u32>,
    pub eot: Option<u32>,
    pub eos: Option<u32>,
}

impl GlimmerSpecialIds {
    pub fn from_tokenizer(tok: &Tokenizer) -> Self {
        Self {
            start: tok.special_id(START_TOK),
            message: tok.special_id(MSG_TOK),
            eom: tok.special_id(EOM_TOK),
            eot: tok.special_id(EOT_TOK),
            eos: Some(tok.eos()),
        }
    }

    pub fn classify(&self, id: u32) -> Option<GlimmerControl> {
        if Some(id) == self.start {
            Some(GlimmerControl::Start)
        } else if Some(id) == self.message {
            Some(GlimmerControl::Message)
        } else if Some(id) == self.eom {
            Some(GlimmerControl::Eom)
        } else if Some(id) == self.eot {
            Some(GlimmerControl::Eot)
        } else if Some(id) == self.eos {
            Some(GlimmerControl::Eos)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GlimmerEvent {
    Reasoning(String),
    Content(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgsDelta {
        index: usize,
        delta: String,
    },
    ToolCallEnd {
        index: usize,
    },
}

/// Official template `esc` macro: neutralise `<|`, `<image>`, `<video>`.
pub fn esc(value: &str) -> String {
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

/// Official template `esc_header` macro.
pub fn esc_header(value: &str) -> String {
    esc(value).replace('\r', " ").replace('\n', " ")
}

/// Official template `esc_attr` macro.
pub fn esc_attr(value: &str) -> String {
    esc_header(value)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Inverse of XML attribute escaping (`&gt;`, `&lt;`, `&#39;`, `&quot;`, `&amp;` in reverse).
pub fn unescape_attr(value: &str) -> String {
    value
        .replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&#39;", "'")
        .replace("&quot;", "\"")
        .replace("&amp;", "&")
}

/// Python `json.dumps` / Jinja `tojson` spacing (`", "`, `": "`), preserving key order and UTF-8.
fn tojson(v: &Value) -> String {
    fn write_str(out: &mut String, s: &str) {
        out.push('"');
        write_json_str_inner(out, s);
        out.push('"');
    }
    fn go(out: &mut String, v: &Value) {
        match v {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) => out.push_str(&n.to_string()),
            Value::String(s) => write_str(out, s),
            Value::Array(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    go(out, x);
                }
                out.push(']');
            }
            Value::Object(m) => {
                out.push('{');
                for (i, (k, x)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_str(out, k);
                    out.push_str(": ");
                    go(out, x);
                }
                out.push('}');
            }
        }
    }
    let mut out = String::new();
    go(&mut out, v);
    out
}

fn write_json_str_inner(out: &mut String, s: &str) {
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
}

fn json_escape_fragment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    write_json_str_inner(&mut out, s);
    out
}

fn json_quote_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    write_json_str_inner(&mut out, s);
    out.push('"');
    out
}

/// Parse OpenAI Chat, OpenAI Responses, or Anthropic `tool_choice` into `GlimmerToolChoice`.
pub fn parse_tool_choice(val: Option<&Value>) -> Result<GlimmerToolChoice> {
    let Some(v) = val else {
        return Ok(GlimmerToolChoice::Auto);
    };
    match v {
        Value::Null => Ok(GlimmerToolChoice::Auto),
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(GlimmerToolChoice::Auto),
            "none" => Ok(GlimmerToolChoice::None),
            "required" | "any" => Ok(GlimmerToolChoice::Required),
            other => bail!("unsupported tool_choice string: {other:?}"),
        },
        Value::Object(o) => {
            let ty = o
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            match ty.as_str() {
                "auto" => Ok(GlimmerToolChoice::Auto),
                "none" => Ok(GlimmerToolChoice::None),
                "required" | "any" => Ok(GlimmerToolChoice::Required),
                "function" => {
                    let name = o
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .or_else(|| o.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if name.is_empty() {
                        bail!("tool_choice of type \"function\" requires a non-empty function name");
                    }
                    Ok(GlimmerToolChoice::Named(name.to_string()))
                }
                "tool" => {
                    let name = o.get("name").and_then(Value::as_str).unwrap_or("");
                    if name.is_empty() {
                        bail!("tool_choice of type \"tool\" requires a non-empty tool name");
                    }
                    Ok(GlimmerToolChoice::Named(name.to_string()))
                }
                other => bail!("unsupported tool_choice object type: {other:?}"),
            }
        }
        other => bail!("unsupported tool_choice value: {other}"),
    }
}

fn parse_glimmer_tool_args(v: Option<&Value>) -> GlimmerToolArgs {
    let Some(v) = v else {
        return GlimmerToolArgs::Object(Vec::new());
    };
    match v {
        Value::Null => GlimmerToolArgs::Object(Vec::new()),
        Value::Object(m) => {
            GlimmerToolArgs::Object(m.iter().map(|(k, val)| (k.clone(), val.clone())).collect())
        }
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return GlimmerToolArgs::Object(Vec::new());
            }
            match serde_json::from_str::<Value>(trimmed) {
                Ok(Value::Object(m)) => GlimmerToolArgs::Object(m.into_iter().collect()),
                _ => GlimmerToolArgs::Raw(s.clone()),
            }
        }
        other => GlimmerToolArgs::Raw(tojson(other)),
    }
}

fn push_tool_result_parts(parts: &mut Vec<GlimmerContentPart>, content: Option<&Value>) {
    match content {
        Some(Value::String(s)) => {
            if !s.is_empty() {
                parts.push(GlimmerContentPart::Text(s.clone()));
            }
        }
        Some(Value::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    parts.push(GlimmerContentPart::Text(s.to_string()));
                    continue;
                }
                let ty = item.get("type").and_then(Value::as_str).unwrap_or("text");
                match ty {
                    "text" | "input_text" | "output_text" => {
                        if let Some(t) = item.get("text").and_then(Value::as_str) {
                            parts.push(GlimmerContentPart::Text(t.to_string()));
                        }
                    }
                    "image" | "image_url" | "input_image" => parts.push(GlimmerContentPart::Image),
                    "video" | "video_url" | "input_video" => parts.push(GlimmerContentPart::Video),
                    "tool_result" => push_tool_result_parts(parts, item.get("content")),
                    _ => {}
                }
            }
        }
        Some(Value::Null) | None => {}
        Some(other) => parts.push(GlimmerContentPart::Text(tojson(other))),
    }
}

/// Parse OpenAI `/v1/chat/completions`, `/v1/responses` (mapped messages), or Anthropic
/// `/v1/messages` JSON messages into `GlimmerMessage`s, preserving `developer` roles,
/// `tool` names, and malformed/non-object `tool_calls` arguments.
pub fn parse_glimmer_messages(system_top: Option<&str>, messages_val: &Value) -> Vec<GlimmerMessage> {
    let mut out = Vec::new();
    if let Some(sys) = system_top {
        if !sys.is_empty() {
            out.push(GlimmerMessage {
                role: "system".to_string(),
                content: vec![GlimmerContentPart::Text(sys.to_string())],
                ..Default::default()
            });
        }
    }
    let Some(arr) = messages_val.as_array() else {
        return out;
    };
    for m in arr {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user").to_string();
        let name = m.get("name").and_then(Value::as_str).map(str::to_string);
        let recipient = m.get("recipient").and_then(Value::as_str).map(str::to_string);
        let end_turn = m.get("end_turn").and_then(Value::as_bool);
        let timestamp = if m.get("render_timestamp").and_then(Value::as_bool).unwrap_or(false) {
            m.get("timestamp").and_then(Value::as_str).map(str::to_string)
        } else {
            None
        };
        let reasoning_content = m
            .get("reasoning_content")
            .or_else(|| m.get("reasoning"))
            .and_then(|r| match r {
                Value::String(s) if !s.is_empty() => Some(s.clone()),
                Value::Array(parts) => {
                    let s: String = parts
                        .iter()
                        .filter_map(|p| {
                            p.as_str()
                                .map(str::to_string)
                                .or_else(|| p.get("text")?.as_str().map(str::to_string))
                        })
                        .collect();
                    (!s.is_empty()).then_some(s)
                }
                _ => None,
            });
        let mut content = Vec::new();
        let mut tool_calls = Vec::new();
        let mut cache_control = m.get("cache_control").is_some_and(|v| !v.is_null());
        let tool_call_id = m.get("tool_call_id").and_then(Value::as_str).map(str::to_string);
        let mut anthropic_thinking = String::new();

        match m.get("content") {
            Some(Value::String(s)) => {
                if !s.is_empty() {
                    content.push(GlimmerContentPart::Text(s.clone()));
                }
            }
            Some(Value::Array(blocks)) => {
                for b in blocks {
                    if let Some(s) = b.as_str() {
                        content.push(GlimmerContentPart::Text(s.to_string()));
                        continue;
                    }
                    let block_cc = b.get("cache_control").is_some_and(|v| !v.is_null());
                    if block_cc {
                        cache_control = true;
                    }
                    let btype = b.get("type").and_then(Value::as_str).unwrap_or("text");
                    match btype {
                        "text" | "input_text" | "output_text" => {
                            if let Some(t) = b.get("text").and_then(Value::as_str) {
                                content.push(GlimmerContentPart::Text(t.to_string()));
                            }
                        }
                        "thinking" => {
                            if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                                anthropic_thinking.push_str(t);
                            }
                        }
                        "tool_use" => {
                            let tc_name = b.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                            let tc_id = b.get("id").and_then(Value::as_str).map(str::to_string);
                            let arguments = parse_glimmer_tool_args(b.get("input"));
                            tool_calls.push(GlimmerToolCall {
                                id: tc_id,
                                name: tc_name,
                                arguments,
                            });
                        }
                        "tool_result" => {
                            let tcid = b.get("tool_use_id").and_then(Value::as_str).map(str::to_string);
                            let tname = b.get("name").and_then(Value::as_str).map(str::to_string);
                            let mut res_parts = Vec::new();
                            push_tool_result_parts(&mut res_parts, b.get("content"));
                            out.push(GlimmerMessage {
                                role: "tool".to_string(),
                                name: tname,
                                content: res_parts,
                                tool_call_id: tcid,
                                cache_control: block_cc,
                                ..Default::default()
                            });
                        }
                        "image" | "image_url" | "input_image" => {
                            content.push(GlimmerContentPart::Image);
                        }
                        "video" | "video_url" | "input_video" => {
                            content.push(GlimmerContentPart::Video);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }

        if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let (tc_name, arguments) = if let Some(f) = tc.get("function") {
                    (
                        f.get("name").and_then(Value::as_str).unwrap_or("").to_string(),
                        parse_glimmer_tool_args(f.get("arguments")),
                    )
                } else {
                    (
                        tc.get("name").and_then(Value::as_str).unwrap_or("").to_string(),
                        parse_glimmer_tool_args(tc.get("arguments")),
                    )
                };
                let tc_id = tc.get("id").and_then(Value::as_str).map(str::to_string);
                tool_calls.push(GlimmerToolCall {
                    id: tc_id,
                    name: tc_name,
                    arguments,
                });
            }
        }

        let final_reasoning = reasoning_content.or_else(|| {
            (!anthropic_thinking.is_empty()).then_some(anthropic_thinking)
        });

        if role == "user" && content.is_empty() && tool_calls.is_empty() {
            if m.get("content")
                .and_then(Value::as_array)
                .is_some_and(|a| {
                    !a.is_empty()
                        && a.iter()
                            .all(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
                })
            {
                continue;
            }
        }

        out.push(GlimmerMessage {
            role,
            name,
            content,
            reasoning_content: final_reasoning,
            tool_calls,
            tool_call_id,
            recipient,
            end_turn,
            timestamp,
            cache_control,
        });
    }
    out
}

/// Schema-aware parameter value conversion mirroring Splash 1.9.3 `convert_value`.
pub fn convert_value(text: &str, types: ParamTypes) -> Value {
    if types.is_string_streaming() {
        return Value::String(text.to_string());
    }
    match serde_json::from_str::<Value>(text) {
        Ok(val) => {
            let kind = value_type_flag(&val);
            if types.contains(ParamTypes::STRING) {
                let declared = types.contains(kind)
                    || (kind == ParamTypes::INTEGER && types.contains(ParamTypes::NUMBER));
                if declared && kind != ParamTypes::STRING {
                    val
                } else {
                    Value::String(text.to_string())
                }
            } else {
                if let Value::Number(ref n) = val {
                    if !n.is_i64() && !n.is_u64() {
                        if let Some(f) = n.as_f64() {
                            if f.is_finite()
                                && f.fract() == 0.0
                                && f.abs() < ((1i64 << 53) as f64)
                            {
                                return Value::Number((f as i64).into());
                            }
                        }
                    }
                }
                val
            }
        }
        Err(_) => {
            let py = match text.trim() {
                "True" => Some((Value::Bool(true), ParamTypes::BOOLEAN)),
                "False" => Some((Value::Bool(false), ParamTypes::BOOLEAN)),
                "None" => Some((Value::Null, ParamTypes::NULL)),
                _ => None,
            };
            if let Some((val, kind)) = py {
                if !types.contains(ParamTypes::STRING) && types.contains(kind) {
                    return val;
                }
            }
            Value::String(text.to_string())
        }
    }
}

fn utc_today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0u64, |d| d.as_secs());
    // Howard Hinnant's civil-from-days algorithm (UTC YYYY-MM-DD).
    let z = (secs / 86_400) as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}")
}

fn resolve_current_date(opt: &Option<Option<String>>) -> Option<String> {
    match opt {
        Some(inner) => inner.clone().filter(|s| !s.is_empty()),
        None => std::env::var("LUNATIC_GLIMMER_CURRENT_DATE")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| Some(utc_today())),
    }
}

fn normalize_effort(enable_thinking: Option<bool>, reasoning_effort: Option<&str>) -> (bool, u32) {
    if enable_thinking == Some(false) {
        return (false, 8);
    }
    match reasoning_effort.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("none" | "off" | "0" | "0.0" | "false") => (false, 8),
        Some("low" | "minimal") => (true, 8),
        Some("medium") => (true, 32),
        Some("high") => (true, 256),
        Some("xhigh" | "max") | None => (true, 512),
        Some(_) => (true, 8),
    }
}

fn normalize_reasoning_effort_text(s: &str) -> String {
    s.replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH")
}

fn fn_line(name: &str, fn_obj: &Value, deferred: bool, deferred_render_mode: &str) -> String {
    let desc = fn_obj
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("");
    let name_json = esc(&tojson(&Value::String(name.to_string())));
    if deferred {
        let full_desc = if deferred_render_mode == "tool_name_only" {
            "[deferred: use tool_search to load full schema]".to_string()
        } else {
            format!("{desc} [deferred: use tool_search to load full schema]")
        };
        let desc_json = esc(&tojson(&Value::String(full_desc)));
        format!("\n{{\"name\": {name_json}, \"description\": {desc_json}, \"defer_loading\": true}}")
    } else {
        let p_str = match fn_obj.get("parameters") {
            None | Some(Value::Null) => {
                r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.to_string()
            }
            Some(Value::Object(m)) if m.is_empty() => {
                r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.to_string()
            }
            Some(Value::Object(m)) if !m.contains_key("additionalProperties") => {
                let mut s = tojson(&Value::Object(m.clone()));
                if s.ends_with('}') {
                    s.pop();
                    s.push_str(r#", "additionalProperties": false}"#);
                }
                s
            }
            Some(other) => tojson(other),
        };
        let desc_json = esc(&tojson(&Value::String(desc.to_string())));
        format!(
            "\n{{\"name\": {name_json}, \"description\": {desc_json}, \"parameters\": {}}}",
            esc(&p_str)
        )
    }
}

fn render_tool_defs_text(tools_norm: &[Value], deferred_render_mode: &str) -> String {
    let mut meta = String::new();
    let mut fns = String::new();
    let mut loose = false;

    for tool in tools_norm {
        if tool.get("type").and_then(Value::as_str) == Some("namespace") {
            let ns_name = tool.get("name").and_then(Value::as_str).unwrap_or("");
            let ns_deferred = tool
                .get("defer_loading")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let mut ns_desc = tool
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let members = tool
                .get("tools")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]);

            let mut flags_t = false;
            let mut flags_f = false;
            for m in members {
                let mfn = m.get("function").unwrap_or(m);
                let is_false = mfn.get("defer_loading") == Some(&Value::Bool(false));
                flags_t |= !is_false;
                flags_f |= is_false;
            }
            if ns_deferred {
                ns_desc = if deferred_render_mode == "tool_name_only" {
                    "[deferred: use tool_search to load descriptions and schemas]".to_string()
                } else if ns_desc.is_empty() {
                    "[deferred: use tool_search to discover functions]".to_string()
                } else {
                    format!("{ns_desc} [deferred: use tool_search to discover functions]")
                };
            }
            meta.push_str("\n{\"name\": ");
            meta.push_str(&esc(&tojson(&Value::String(ns_name.to_string()))));
            meta.push_str(", \"description\": ");
            meta.push_str(&esc(&tojson(&Value::String(ns_desc))));
            if ns_deferred {
                meta.push_str(", \"has_deferred_functions\": true}");
            } else {
                meta.push('}');
            }
            for m in members {
                let mfn = m.get("function").unwrap_or(m);
                let m_name = mfn.get("name").and_then(Value::as_str).unwrap_or("");
                let eager = flags_t
                    && flags_f
                    && mfn.get("defer_loading") == Some(&Value::Bool(false));
                if !ns_deferred || eager || deferred_render_mode == "tool_name_only" {
                    let is_def = if ns_deferred {
                        !eager
                    } else {
                        mfn.get("defer_loading")
                            .and_then(Value::as_bool)
                            .unwrap_or(false)
                    };
                    fns.push_str(&fn_line(
                        &format!("{ns_name}.{m_name}"),
                        mfn,
                        is_def,
                        deferred_render_mode,
                    ));
                }
            }
        } else {
            let fn_obj = tool.get("function").unwrap_or(tool);
            let name = fn_obj.get("name").and_then(Value::as_str).unwrap_or("");
            if !loose {
                meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                loose = true;
            }
            let is_def = fn_obj
                .get("defer_loading")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            fns.push_str(&fn_line(name, fn_obj, is_def, deferred_render_mode));
        }
    }

    format!(
        "{TOOL_DEFS_PREFIX}// Tool metadata{meta}\n// Function schemas{fns}{TOOL_DEFS_SUFFIX}"
    )
}

fn render_valid_recipients_text(
    tools_norm: &[Value],
    thinking_on: bool,
    tool_choice: &GlimmerToolChoice,
    named_resolved: Option<&str>,
) -> String {
    let tools_active = !tools_norm.is_empty() && *tool_choice != GlimmerToolChoice::None;
    let named_with_thinking = thinking_on && named_resolved.is_some();
    let include_self = thinking_on;
    let include_commentary = !named_with_thinking;
    let include_user = match tool_choice {
        GlimmerToolChoice::Required => false,
        GlimmerToolChoice::Named(_) if thinking_on => false,
        _ => true,
    };

    let mut out = String::from("Use the appropriate recipient for each message:\n\n");
    let mut recips: Vec<String> = Vec::new();

    if include_self {
        recips.push("\"self\"".to_string());
        out.push_str("- \"self\": private reasoning and tool planning.\n");
    }
    if include_commentary {
        recips.push("\"commentary\"".to_string());
        out.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    }
    if tools_active {
        if let Some(target) = named_resolved.filter(|_| thinking_on) {
            recips.push(format!("\"{}\"", esc_header(target)));
        } else {
            let mut first_loose: Option<String> = None;
            let mut names: Vec<String> = Vec::new();
            for tool in tools_norm {
                if tool.get("type").and_then(Value::as_str) == Some("namespace") {
                    let ns = tool.get("name").and_then(Value::as_str).unwrap_or("");
                    names.push(format!("{ns}.*"));
                } else if first_loose.is_none() {
                    let f = tool.get("function").unwrap_or(tool);
                    let fname = f.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                    names.push(format!("[func_name] (e.g., {fname})"));
                    first_loose = Some(fname);
                }
            }
            names.sort();
            names.dedup();
            for n in names {
                recips.push(format!("\"{}\"", esc_header(&n)));
            }
        }
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    if include_user {
        recips.push("\"user\"".to_string());
        out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    }
    out.push_str("\n# Valid recipients: ");
    out.push_str(&recips.join(", "));
    out.push('.');
    match tool_choice {
        GlimmerToolChoice::Required if tools_active => {
            out.push_str("\nYou must invoke at least one of the available tools in this turn; do not reply directly to the user without calling a tool.");
        }
        GlimmerToolChoice::Named(_) if named_with_thinking => {
            if let Some(target) = named_resolved {
                out.push_str(&format!(
                    "\nYou must invoke the \"{}\" tool in this turn; do not reply directly to the user or call any other tool.",
                    esc_header(target)
                ));
            }
        }
        _ => {}
    }
    out
}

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

fn push_content_parts(
    segs: &mut Vec<EncodeSegment>,
    parts: &[GlimmerContentPart],
    media_mode: GlimmerMediaMode,
) {
    for p in parts {
        match p {
            GlimmerContentPart::Text(t) => dt(segs, &esc(t)),
            GlimmerContentPart::Image => match media_mode {
                GlimmerMediaMode::TemplatePatch => sp(segs, PATCH_TOK),
                GlimmerMediaMode::ImageSentinel => sp(segs, crate::IMAGE_SENTINEL),
            },
            GlimmerContentPart::Video => sp(segs, VIDEO_TOK),
        }
    }
}

fn content_is_empty(parts: &[GlimmerContentPart]) -> bool {
    parts.iter().all(|p| matches!(p, GlimmerContentPart::Text(t) if t.is_empty()))
}

fn render_content_plain_text(parts: &[GlimmerContentPart], media_mode: GlimmerMediaMode) -> String {
    let mut s = String::new();
    for p in parts {
        match p {
            GlimmerContentPart::Text(t) => s.push_str(&esc(t)),
            GlimmerContentPart::Image => match media_mode {
                GlimmerMediaMode::TemplatePatch => s.push_str(PATCH_TOK),
                GlimmerMediaMode::ImageSentinel => s.push_str(crate::IMAGE_SENTINEL),
            },
            GlimmerContentPart::Video => s.push_str(VIDEO_TOK),
        }
    }
    s
}

#[derive(Default)]
struct GlimmerSegMarks {
    base_end_seg: usize,
    first_turn_end_seg: Option<usize>,
    turn_end_segs: Vec<usize>,
    pre_gen_seg: usize,
}

struct EncodedGlimmer {
    segs: Vec<EncodeSegment>,
    marks: GlimmerSegMarks,
    recipient_open: bool,
    prefilled_tool: Option<String>,
    tool_registry: GlimmerToolRegistry,
}

fn resolve_tool_name_for_result(
    msg: &GlimmerMessage,
    all_messages: &[GlimmerMessage],
) -> String {
    if let Some(n) = msg.name.as_deref().filter(|s| !s.is_empty()) {
        return n.to_string();
    }
    if let Some(tcid) = msg.tool_call_id.as_deref().filter(|s| !s.is_empty()) {
        let mut found: Option<String> = None;
        for m in all_messages {
            for tc in &m.tool_calls {
                if tc.id.as_deref() == Some(tcid) && !tc.name.is_empty() {
                    found = Some(tc.name.clone());
                }
            }
        }
        return found.unwrap_or_else(|| tcid.to_string());
    }
    "tool".to_string()
}

fn encode_glimmer_segments(
    messages: &[GlimmerMessage],
    tools: Option<&Value>,
    opts: &GlimmerRenderOpts,
) -> Result<EncodedGlimmer> {
    let tools_norm = normalize_glimmer_tools(tools);
    let registry = if tools_norm.is_empty() {
        GlimmerToolRegistry::default()
    } else {
        GlimmerToolRegistry::from_normalized(&tools_norm)?
    };

    let named_resolved = match &opts.tool_choice {
        GlimmerToolChoice::Named(target) => {
            if !registry.has_tools() {
                bail!("tool_choice names tool {target:?}, but no tools were provided");
            }
            let Some(resolved) = registry.declared_name(target) else {
                bail!("tool_choice names unknown tool {target:?}");
            };
            Some(resolved)
        }
        GlimmerToolChoice::Required => {
            if !registry.has_tools() {
                bail!("tool_choice \"required\" requires at least one declared tool");
            }
            None
        }
        GlimmerToolChoice::Auto | GlimmerToolChoice::None => None,
    };

    let (thinking_on, strength) = normalize_effort(
        opts.enable_thinking,
        opts.reasoning_effort.as_deref(),
    );
    let tools_active = registry.has_tools() && opts.tool_choice != GlimmerToolChoice::None;
    let has_tool_history = messages
        .iter()
        .any(|m| m.role == "tool" || !m.tool_calls.is_empty());
    let has_resp_schema = opts
        .response_format
        .as_ref()
        .and_then(|rf| {
            (rf.get("type").and_then(Value::as_str) == Some("json_schema"))
                .then(|| rf.get("json_schema")?.get("schema"))
                .flatten()
                .filter(|s| s.is_object())
        })
        .is_some();

    let direct_answer = !thinking_on && !tools_active;
    let recipient_open = !direct_answer;
    let prefilled_tool = if !thinking_on && tools_active {
        named_resolved.clone()
    } else {
        None
    };

    let mut segs = Vec::with_capacity(messages.len() * 8 + 32);
    let mut marks = GlimmerSegMarks::default();

    sp(&mut segs, BOS_TOK);

    // Fold leading system/developer messages into the single opening system block.
    let mut lead_end = 0usize;
    let mut lead_non_empty: Vec<usize> = Vec::new();
    let mut lead_chunks: Vec<String> = Vec::new();
    while lead_end < messages.len()
        && matches!(messages[lead_end].role.as_str(), "system" | "developer")
    {
        let txt = render_content_plain_text(&messages[lead_end].content, opts.media_mode);
        if !txt.is_empty() {
            lead_non_empty.push(lead_end);
            lead_chunks.push(normalize_reasoning_effort_text(&txt));
        }
        lead_end += 1;
    }
    let instructions = if lead_chunks.is_empty() {
        None
    } else {
        Some(lead_chunks.join("\n\n"))
    };
    let rest = &messages[lead_end..];

    let cutoff = opts.cutoff_date.as_deref().unwrap_or(DEFAULT_CUTOFF_DATE);
    let cur_date = resolve_current_date(&opts.current_date);

    sp(&mut segs, &format!("{START_TOK}system{MSG_TOK}"));
    dt(
        &mut segs,
        &format!(
            "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: {cutoff}."
        ),
    );
    if let Some(ref d) = cur_date {
        dt(&mut segs, &format!("\n\nCurrent date: {d}."));
    }
    if !lead_non_empty.is_empty() {
        dt(&mut segs, "\n\n");
        for (idx, &m_idx) in lead_non_empty.iter().enumerate() {
            if idx > 0 {
                dt(&mut segs, "\n\n");
            }
            for p in &messages[m_idx].content {
                match p {
                    GlimmerContentPart::Text(t) => {
                        dt(&mut segs, &normalize_reasoning_effort_text(&esc(t)));
                    }
                    GlimmerContentPart::Image => match opts.media_mode {
                        GlimmerMediaMode::TemplatePatch => sp(&mut segs, PATCH_TOK),
                        GlimmerMediaMode::ImageSentinel => sp(&mut segs, crate::IMAGE_SENTINEL),
                    },
                    GlimmerContentPart::Video => sp(&mut segs, VIDEO_TOK),
                }
            }
        }
    }
    if tools_active {
        let mode = opts
            .deferred_render_mode
            .as_deref()
            .unwrap_or("tool_name_and_description");
        dt(&mut segs, "\n\n");
        dt(&mut segs, render_tool_defs_text(&tools_norm, mode).trim());
    }
    if has_resp_schema {
        if let Some(schema) = opts
            .response_format
            .as_ref()
            .and_then(|rf| rf.get("json_schema")?.get("schema"))
        {
            dt(
                &mut segs,
                &format!(
                    "\n\nIn your final response to the user's latest message the output must adhere to the following json schema: {}",
                    esc(&tojson(schema))
                ),
            );
        }
    }
    let has_reasoning_strength = instructions
        .as_deref()
        .is_some_and(|i| i.to_lowercase().contains("reasoning strength:"));
    if !has_reasoning_strength {
        dt(&mut segs, &format!("\n\nReasoning strength: {strength}."));
    }
    dt(&mut segs, "\n\n");
    if direct_answer && !has_tool_history && !has_resp_schema {
        dt(&mut segs, "# Valid recipients: \"user\".");
    } else if direct_answer {
        dt(&mut segs, "# Valid recipients: \"user\".");
    } else {
        let recips_txt = render_valid_recipients_text(
            &tools_norm,
            thinking_on,
            &opts.tool_choice,
            named_resolved.as_deref(),
        );
        dt(&mut segs, recips_txt.trim());
    }
    sp(&mut segs, EOT_TOK);
    marks.base_end_seg = segs.len();

    for (i, m) in rest.iter().enumerate() {
        let role = m.role.as_str();
        let next_same_role = rest.get(i + 1).is_some_and(|n| n.role == role);
        let end_tok = if next_same_role { EOM_TOK } else { EOT_TOK };
        match role {
            "system" | "developer" => {
                sp(&mut segs, START_TOK);
                dt(&mut segs, role);
                sp(&mut segs, MSG_TOK);
                push_content_parts(&mut segs, &m.content, opts.media_mode);
                sp(&mut segs, EOT_TOK);
            }
            "user" => {
                sp(&mut segs, &format!("{START_TOK}user{MSG_TOK}"));
                if let Some(ref ts) = m.timestamp {
                    dt(&mut segs, &format!("[{}] ", esc_header(ts)));
                }
                push_content_parts(&mut segs, &m.content, opts.media_mode);
                sp(&mut segs, EOT_TOK);
            }
            "tool" => {
                let tname = resolve_tool_name_for_result(m, messages);
                sp(&mut segs, START_TOK);
                dt(&mut segs, &format!("tool {}", esc_header(&tname)));
                sp(&mut segs, MSG_TOK);
                dt(&mut segs, &format!("<tool_output name=\"{}\">\n", esc_attr(&tname)));
                push_content_parts(&mut segs, &m.content, opts.media_mode);
                dt(&mut segs, "\n</tool_output>");
                sp(&mut segs, EOT_TOK);
            }
            "assistant" => {
                let reasoning = m.reasoning_content.as_deref().filter(|s| !s.is_empty());
                if let Some(r) = reasoning {
                    sp(&mut segs, &format!("{START_TOK}assistant to=self{MSG_TOK}"));
                    dt(&mut segs, &esc(r));
                    sp(&mut segs, EOM_TOK);
                }
                let body_empty = content_is_empty(&m.content);
                if !m.tool_calls.is_empty() {
                    if !body_empty {
                        sp(&mut segs, &format!("{START_TOK}assistant to=commentary{MSG_TOK}"));
                        push_content_parts(&mut segs, &m.content, opts.media_mode);
                        sp(&mut segs, EOM_TOK);
                    }
                    for (tc_idx, tc) in m.tool_calls.iter().enumerate() {
                        sp(&mut segs, START_TOK);
                        dt(&mut segs, &format!("assistant to={}", esc_header(&tc.name)));
                        sp(&mut segs, MSG_TOK);
                        match &tc.arguments {
                            GlimmerToolArgs::Object(entries) => {
                                let mut atem = format!(
                                    "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
                                    esc_attr(&tc.name)
                                );
                                for (k, v) in entries {
                                    atem.push_str("<atem:parameter name=\"");
                                    atem.push_str(&esc_attr(k));
                                    atem.push_str("\">");
                                    match v {
                                        Value::Bool(true) => atem.push_str("true"),
                                        Value::Bool(false) => atem.push_str("false"),
                                        Value::Null => atem.push_str("null"),
                                        Value::Object(_) | Value::Array(_) => {
                                            atem.push_str(&esc(&tojson(v)));
                                        }
                                        Value::Number(n) => atem.push_str(&n.to_string()),
                                        Value::String(s) => atem.push_str(&esc(s)),
                                    }
                                    atem.push_str("</atem:parameter>\n");
                                }
                                atem.push_str("</atem:invoke>\n</atem:function_calls>");
                                dt(&mut segs, &atem);
                            }
                            GlimmerToolArgs::Raw(raw) => {
                                // Graceful text fallback for malformed/non-object history arguments.
                                dt(&mut segs, &esc(raw));
                            }
                        }
                        if tc_idx + 1 < m.tool_calls.len() {
                            sp(&mut segs, EOM_TOK);
                        } else {
                            sp(&mut segs, end_tok);
                        }
                    }
                } else if !body_empty || reasoning.is_none() {
                    let recip = m.recipient.as_deref().unwrap_or("user");
                    let end_turn = match recip {
                        "user" => true,
                        "self" | "commentary" => false,
                        _ => m.end_turn.unwrap_or(false),
                    };
                    sp(&mut segs, START_TOK);
                    dt(&mut segs, &format!("assistant to={}", esc_header(recip)));
                    sp(&mut segs, MSG_TOK);
                    push_content_parts(&mut segs, &m.content, opts.media_mode);
                    sp(&mut segs, if end_turn { EOT_TOK } else { EOM_TOK });
                }
            }
            other => {
                sp(&mut segs, START_TOK);
                dt(&mut segs, &esc_header(other));
                sp(&mut segs, MSG_TOK);
                push_content_parts(&mut segs, &m.content, opts.media_mode);
                sp(&mut segs, EOT_TOK);
            }
        }
        if marks.first_turn_end_seg.is_none() {
            marks.first_turn_end_seg = Some(segs.len());
        }
        if segs.last().is_some_and(|s| s.allow_special && s.text == EOT_TOK) {
            marks.turn_end_segs.push(segs.len());
        }
    }

    marks.pre_gen_seg = segs.len();
    if direct_answer {
        sp(&mut segs, &format!("{START_TOK}assistant to=user{MSG_TOK}"));
    } else if let Some(ref target) = prefilled_tool {
        sp(&mut segs, START_TOK);
        dt(&mut segs, &format!("assistant to={}", esc_header(target)));
        sp(&mut segs, MSG_TOK);
        dt(
            &mut segs,
            &format!(
                "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
                esc_attr(target)
            ),
        );
    } else {
        sp(&mut segs, &format!("{START_TOK}assistant"));
    }

    Ok(EncodedGlimmer {
        segs,
        marks,
        recipient_open,
        prefilled_tool,
        tool_registry: if tools_active {
            registry
        } else {
            GlimmerToolRegistry::default()
        },
    })
}

const GLIMMER_MARKERS: [&str; 7] = [
    BOS_TOK,
    START_TOK,
    MSG_TOK,
    EOM_TOK,
    EOT_TOK,
    PATCH_TOK,
    VIDEO_TOK,
];

fn tokenize_glimmer_segments(
    tok: &Tokenizer,
    segs: &[EncodeSegment],
) -> Result<(Vec<u32>, Vec<Option<usize>>)> {
    let mut markers: Vec<(&str, u32)> = Vec::with_capacity(GLIMMER_MARKERS.len());
    for m in GLIMMER_MARKERS {
        if let Some(id) = tok.special_id(m) {
            markers.push((m, id));
        }
    }
    let mut ids = Vec::new();
    let mut run = String::new();
    let mut ends: Vec<(usize, usize, usize)> = Vec::with_capacity(segs.len());
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let flush = |run: &mut String, ids: &mut Vec<u32>, runs: &mut Vec<(usize, usize)>| -> Result<()> {
        let len = run.len();
        if !run.is_empty() {
            ids.extend(tok.encode_ordinary(run)?);
            run.clear();
        }
        runs.push((len, ids.len()));
        Ok(())
    };
    let mut run_start = 0usize;
    for s in segs {
        if s.allow_special {
            let mut rest = s.text.as_str();
            while let Some((pos, m, id)) = markers
                .iter()
                .filter_map(|&(m, id)| rest.find(m).map(|p| (p, m, id)))
                .min_by_key(|&(p, m, _)| (p, std::cmp::Reverse(m.len())))
            {
                run.push_str(&rest[..pos]);
                flush(&mut run, &mut ids, &mut runs)?;
                ids.push(id);
                run_start = ids.len();
                rest = &rest[pos + m.len()..];
            }
            run.push_str(rest);
        } else {
            run.push_str(&s.text);
        }
        ends.push((runs.len(), run.len(), run_start));
    }
    flush(&mut run, &mut ids, &mut runs)?;
    let seg_end = ends
        .into_iter()
        .map(|(k, len, start)| {
            if len == 0 {
                Some(start)
            } else {
                runs.get(k)
                    .filter(|&&(final_len, _)| final_len == len)
                    .map(|&(_, end)| end)
            }
        })
        .collect();
    Ok((ids, seg_end))
}

/// Render a Glimmer conversation to its raw prompt string (exact Jinja template string when
/// `media_mode == TemplatePatch`).
pub fn render_glimmer_string(
    messages: &[GlimmerMessage],
    tools: Option<&Value>,
    opts: &GlimmerRenderOpts,
) -> Result<String> {
    let enc = encode_glimmer_segments(messages, tools, opts)?;
    Ok(enc.segs.into_iter().map(|s| s.text).collect())
}

/// Render a Glimmer conversation to a guarded string containing `IMAGE_SENTINEL` placeholders
/// for `split_prompt_with_images_tokens`.
pub fn render_glimmer_string_with_images(
    messages: &[GlimmerMessage],
    tools: Option<&Value>,
    opts: &GlimmerRenderOpts,
) -> Result<GlimmerRenderedString> {
    let mut img_opts = opts.clone();
    img_opts.media_mode = GlimmerMediaMode::ImageSentinel;
    let enc = encode_glimmer_segments(messages, tools, &img_opts)?;
    let mut prompt = String::new();
    for seg in enc.segs {
        if seg.allow_special {
            prompt.push_str(&seg.text);
        } else {
            prompt.push_str(&crate::guard_data_segment(seg.text));
        }
    }
    Ok(GlimmerRenderedString {
        prompt,
        recipient_open: enc.recipient_open,
        prefilled_tool: enc.prefilled_tool,
        tool_registry: enc.tool_registry,
    })
}

/// Render a Glimmer conversation directly to safe token IDs and `PromptHints`.
pub fn render_glimmer_tokens_with_hints(
    tok: &Tokenizer,
    messages: &[GlimmerMessage],
    tools: Option<&Value>,
    opts: &GlimmerRenderOpts,
) -> Result<GlimmerRenderedPrompt> {
    let enc = encode_glimmer_segments(messages, tools, opts)?;
    let (ids, seg_end) = tokenize_glimmer_segments(tok, &enc.segs)?;
    let at = |n: usize| if n == 0 { Some(0) } else { seg_end[n - 1] };
    let base_end = at(enc.marks.base_end_seg);
    let pre_gen_end = at(enc.marks.pre_gen_seg);
    let mut breakpoints: Vec<usize> = enc
        .marks
        .turn_end_segs
        .into_iter()
        .filter_map(at)
        .filter(|&b| base_end.is_some_and(|e| b > e) && pre_gen_end.is_some_and(|p| b < p))
        .collect();
    breakpoints.sort_unstable();
    breakpoints.dedup();
    let first_turn_end = enc.marks.first_turn_end_seg.and_then(at).unwrap_or(ids.len());
    let hints = prefix_cache::PromptHints {
        base_end: base_end.filter(|&b| b >= 64 && b < ids.len()),
        pre_gen_end: pre_gen_end.filter(|&p| p >= prefix_cache::MIN_ANCHOR_LEN && p < ids.len()),
        breakpoints,
        session_key: crate::http::session_key_from_region(
            &ids,
            base_end.unwrap_or(0),
            first_turn_end,
        ),
    };
    Ok(GlimmerRenderedPrompt {
        ids,
        hints,
        recipient_open: enc.recipient_open,
        prefilled_tool: enc.prefilled_tool,
        tool_registry: enc.tool_registry,
    })
}

/// Render flattened `(role, content)` pairs for `Engine::render_chat_glimmer` /
/// `Engine::render_chat_glimmer_effort`.
pub fn render_simple_glimmer(
    system: Option<&str>,
    messages: &[(String, String)],
    reasoning_effort: Option<&str>,
) -> String {
    let direct_default = matches!(
        reasoning_effort.map(str::trim),
        None | Some("none" | "off" | "0" | "0.0")
    );
    let mut rich = Vec::with_capacity(messages.len() + 1);
    if let Some(sys) = system {
        rich.push(GlimmerMessage {
            role: "system".to_string(),
            content: vec![GlimmerContentPart::Text(sys.to_string())],
            ..Default::default()
        });
    }
    for (role, text) in messages {
        let mapped = match role.as_str() {
            "assistant" | "system" | "developer" => role.clone(),
            _ => "user".to_string(),
        };
        rich.push(GlimmerMessage {
            role: mapped,
            content: vec![GlimmerContentPart::Text(text.clone())],
            ..Default::default()
        });
    }
    let opts = GlimmerRenderOpts {
        reasoning_effort: Some(if direct_default {
            "none".to_string()
        } else {
            reasoning_effort.unwrap_or("low").to_string()
        }),
        enable_thinking: Some(!direct_default),
        cutoff_date: None,
        current_date: if direct_default { Some(None) } else { None },
        deferred_render_mode: None,
        response_format: None,
        tool_choice: GlimmerToolChoice::Auto,
        media_mode: GlimmerMediaMode::TemplatePatch,
    };
    render_glimmer_string(&rich, None, &opts).unwrap_or_default()
}

// ============================================================================
// Token-ID-driven incremental ATEM streaming parser (inspired by Splash 1.9.3)
// ============================================================================

#[derive(Debug, Clone)]
struct ActiveCall {
    index: usize,
    id: String,
    name: String,
    started: bool,
    param_count: usize,
    seen_params: HashSet<String>,
}

#[derive(Debug, Clone)]
enum Phase {
    Header {
        buf: String,
        post_eot: bool,
        saw_start: bool,
    },
    Reasoning,
    Content,
    ToolBlockOpen {
        header_name: String,
        declared: Option<String>,
        raw_buf: String,
    },
    ToolInvoke {
        header_name: String,
        declared: Option<String>,
        pending: String,
    },
    ToolArguments {
        call: ActiveCall,
        pending: String,
    },
    ToolParamName {
        call: ActiveCall,
        pending: String,
    },
    ToolParamValue {
        call: ActiveCall,
        key: Option<String>,
        param_types: ParamTypes,
        streams: bool,
        val_buf: String,
        pending: String,
    },
    ToolClosing,
    ToolMalformed,
}

/// Find the longest suffix of `s` that is a proper prefix of any ASCII marker in `markers`.
/// Returns the safe prefix byte length (`s[..safe]` cannot begin any marker).
fn safe_prefix_before_partial_markers(s: &str, markers: &[&str]) -> usize {
    let bytes = s.as_bytes();
    let max_len = markers.iter().map(|m| m.len().saturating_sub(1)).max().unwrap_or(0);
    let max_check = max_len.min(bytes.len());
    for len in (1..=max_check).rev() {
        let start = bytes.len() - len;
        if !s.is_char_boundary(start) {
            continue;
        }
        let tail = &s[start..];
        if markers.iter().any(|m| m.starts_with(tail) && m.len() > tail.len()) {
            return start;
        }
    }
    s.len()
}

fn find_earliest<'a>(s: &str, tags: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &tag in tags {
        if let Some(pos) = s.find(tag) {
            if best.is_none_or(|(bp, bt)| pos < bp || (pos == bp && tag.len() > bt.len())) {
                best = Some((pos, tag));
            }
        }
    }
    best
}

fn strip_optional_nl(s: &str) -> &str {
    s.strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s)
}

fn should_drop_block_open(header_name: &str, raw_buf: &str) -> bool {
    if header_name.eq_ignore_ascii_case("tool") {
        return true;
    }
    let trimmed = raw_buf.trim_start_matches([' ', '\t', '\r', '\n']);
    !trimmed.is_empty() && BLOCK_OPEN.starts_with(trimmed)
}

/// Token-ID-driven streaming parser for Muse Glimmer 1.5 recipient framing and ATEM tool calls.
pub struct GlimmerStreamParser {
    registry: GlimmerToolRegistry,
    ignore_eos: bool,
    call_id_prefix: String,
    next_call_index: usize,
    completed_valid_calls: usize,
    emitted_visible_msg: bool,
    emitted_in_cur_visible: bool,
    phase: Phase,
    done: bool,
    /// Scratch buffer used ONLY by the string-based `push_chunk` compatibility method.
    chunk_buf: String,
}

impl Default for GlimmerStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl GlimmerStreamParser {
    pub fn new() -> Self {
        Self::with_config(GlimmerToolRegistry::default(), None, false, "glimmer".into())
    }

    pub fn with_ignore_eos(ignore_eos: bool) -> Self {
        Self::with_config(GlimmerToolRegistry::default(), None, ignore_eos, "glimmer".into())
    }

    pub fn with_config(
        registry: GlimmerToolRegistry,
        prefilled_tool: Option<String>,
        ignore_eos: bool,
        call_id_prefix: String,
    ) -> Self {
        let (phase, next_call_index) = if let Some(name) = prefilled_tool {
            let id = format!("call_{call_id_prefix}_0");
            (
                Phase::ToolArguments {
                    call: ActiveCall {
                        index: 0,
                        id,
                        name,
                        started: false,
                        param_count: 0,
                        seen_params: HashSet::new(),
                    },
                    pending: String::new(),
                },
                1,
            )
        } else {
            (
                Phase::Header {
                    buf: String::new(),
                    post_eot: false,
                    saw_start: false,
                },
                0,
            )
        };
        Self {
            registry,
            ignore_eos,
            call_id_prefix,
            next_call_index,
            completed_valid_calls: 0,
            emitted_visible_msg: false,
            emitted_in_cur_visible: false,
            phase,
            done: false,
            chunk_buf: String::new(),
        }
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn is_in_reasoning(&self) -> bool {
        matches!(self.phase, Phase::Reasoning)
    }

    pub fn has_tool_calls(&self) -> bool {
        self.next_call_index > 0
    }

    pub fn completed_valid_calls(&self) -> usize {
        self.completed_valid_calls
    }

    fn alloc_call(&mut self, name: String) -> ActiveCall {
        let index = self.next_call_index;
        self.next_call_index += 1;
        let id = format!("call_{}_{}", self.call_id_prefix, index);
        ActiveCall {
            index,
            id,
            name,
            started: false,
            param_count: 0,
            seen_params: HashSet::new(),
        }
    }

    fn ensure_call_started(call: &mut ActiveCall, out: &mut Vec<GlimmerEvent>) {
        if !call.started {
            call.started = true;
            out.push(GlimmerEvent::ToolCallStart {
                index: call.index,
                id: call.id.clone(),
                name: call.name.clone(),
            });
            out.push(GlimmerEvent::ToolCallArgsDelta {
                index: call.index,
                delta: "{".to_string(),
            });
        }
    }

    fn emit_content(&mut self, seg: &str, out: &mut Vec<GlimmerEvent>) {
        if seg.is_empty() {
            return;
        }
        if self.emitted_visible_msg && !self.emitted_in_cur_visible {
            out.push(GlimmerEvent::Content("\n\n".to_string()));
        }
        self.emitted_in_cur_visible = true;
        out.push(GlimmerEvent::Content(seg.to_string()));
    }

    fn close_current_message(&mut self, ends_turn: bool, out: &mut Vec<GlimmerEvent>) {
        let prev = std::mem::replace(
            &mut self.phase,
            Phase::Header {
                buf: String::new(),
                post_eot: ends_turn,
                saw_start: false,
            },
        );
        match prev {
            Phase::Header { buf, post_eot, saw_start } => {
                if self.ignore_eos && post_eot && !saw_start && !buf.is_empty() {
                    self.emitted_in_cur_visible = false;
                    self.emit_content(&buf, out);
                    if self.emitted_in_cur_visible {
                        self.emitted_visible_msg = true;
                    }
                }
            }
            Phase::Content => {
                if self.emitted_in_cur_visible {
                    self.emitted_visible_msg = true;
                }
                self.emitted_in_cur_visible = false;
            }
            Phase::Reasoning | Phase::ToolClosing | Phase::ToolMalformed => {}
            Phase::ToolBlockOpen { header_name, declared, raw_buf } => {
                // Unknown non-tool recipient ended without opening <atem:function_calls> -> visible content,
                // unless it was `to=tool` or a partial `<atem:function_calls>` prefix.
                if declared.is_none()
                    && !raw_buf.is_empty()
                    && !should_drop_block_open(&header_name, &raw_buf)
                {
                    self.emitted_in_cur_visible = false;
                    self.emit_content(&raw_buf, out);
                    if self.emitted_in_cur_visible {
                        self.emitted_visible_msg = true;
                    }
                }
            }
            Phase::ToolInvoke { .. } => {
                // Never confirmed a call; drop incomplete markup cleanly.
            }
            Phase::ToolArguments { mut call, .. } => {
                // Clean message end after complete parameters (missing </atem:invoke>): close gracefully.
                Self::ensure_call_started(&mut call, out);
                out.push(GlimmerEvent::ToolCallArgsDelta {
                    index: call.index,
                    delta: "}".to_string(),
                });
                out.push(GlimmerEvent::ToolCallEnd { index: call.index });
                self.completed_valid_calls += 1;
            }
            Phase::ToolParamName { mut call, .. } => {
                // Incomplete parameter header at message end: drop incomplete param, close valid object.
                Self::ensure_call_started(&mut call, out);
                out.push(GlimmerEvent::ToolCallArgsDelta {
                    index: call.index,
                    delta: "}".to_string(),
                });
                out.push(GlimmerEvent::ToolCallEnd { index: call.index });
                self.completed_valid_calls += 1;
            }
            Phase::ToolParamValue {
                mut call,
                key,
                param_types,
                streams,
                mut val_buf,
                pending,
            } => {
                Self::ensure_call_started(&mut call, out);
                // If pending is a clean `</atem:parameter>` (plus optional newline) at message end,
                // close the parameter and call cleanly.
                if let Some(after_close) = pending.strip_prefix(VALUE_CLOSE) {
                    if strip_optional_nl(after_close).trim().is_empty() {
                        Self::finish_parameter(&mut call, key, param_types, streams, &val_buf, out);
                        out.push(GlimmerEvent::ToolCallArgsDelta {
                            index: call.index,
                            delta: "}".to_string(),
                        });
                        out.push(GlimmerEvent::ToolCallEnd { index: call.index });
                        self.completed_valid_calls += 1;
                        return;
                    }
                }
                // Check if `</atem:parameter>` sits inside `pending` followed only by optional newline/closing tags.
                if let Some(pos) = pending.find(VALUE_CLOSE) {
                    let after = &pending[pos + VALUE_CLOSE.len()..];
                    let trimmed = after.trim();
                    if trimmed.is_empty() || trimmed == ARGS_CLOSE || trimmed == BLOCK_CLOSE {
                        let before = &pending[..pos];
                        if let Some(ref _k) = key {
                            if streams {
                                if !before.is_empty() {
                                    out.push(GlimmerEvent::ToolCallArgsDelta {
                                        index: call.index,
                                        delta: json_escape_fragment(before),
                                    });
                                }
                            } else {
                                val_buf.push_str(before);
                            }
                        }
                        Self::finish_parameter(&mut call, key, param_types, streams, &val_buf, out);
                        out.push(GlimmerEvent::ToolCallArgsDelta {
                            index: call.index,
                            delta: "}".to_string(),
                        });
                        out.push(GlimmerEvent::ToolCallEnd { index: call.index });
                        self.completed_valid_calls += 1;
                        return;
                    }
                }
                // Unterminated parameter (no </atem:parameter>): emit ToolCallEnd without closing
                // `}` so SSE blocks close cleanly and buffered collectors drop the malformed call.
                out.push(GlimmerEvent::ToolCallEnd { index: call.index });
            }
        }
    }

    fn finish_parameter(
        call: &mut ActiveCall,
        key: Option<String>,
        param_types: ParamTypes,
        streams: bool,
        val_buf: &str,
        out: &mut Vec<GlimmerEvent>,
    ) {
        let Some(k) = key else { return };
        if streams {
            out.push(GlimmerEvent::ToolCallArgsDelta {
                index: call.index,
                delta: "\"".to_string(),
            });
        } else {
            let val = convert_value(val_buf, param_types);
            let sep = if call.param_count > 0 { "," } else { "" };
            call.param_count += 1;
            let val_json = serde_json::to_string(&val).unwrap_or_else(|_| "null".to_string());
            out.push(GlimmerEvent::ToolCallArgsDelta {
                index: call.index,
                delta: format!("{sep}{}:{val_json}", json_quote_str(&k)),
            });
        }
    }

    /// Feed a control token ID (classified via `GlimmerSpecialIds::classify`).
    pub fn push_control(&mut self, ctrl: GlimmerControl) -> Vec<GlimmerEvent> {
        let mut out = Vec::new();
        if self.done {
            return out;
        }
        match ctrl {
            GlimmerControl::Start => {
                match &mut self.phase {
                    Phase::Header { buf, saw_start, .. } => {
                        buf.clear();
                        *saw_start = true;
                    }
                    _ => {
                        self.close_current_message(false, &mut out);
                        if let Phase::Header { saw_start, .. } = &mut self.phase {
                            *saw_start = true;
                        }
                    }
                }
            }
            GlimmerControl::Message => {
                if let Phase::Header { buf, .. } = &mut self.phase {
                    let hdr = std::mem::take(buf);
                    let recip = hdr
                        .find("to=")
                        .map(|idx| hdr[idx + 3..].trim())
                        .unwrap_or("user");
                    self.emitted_in_cur_visible = false;
                    if recip == "self" {
                        self.phase = Phase::Reasoning;
                    } else if recip == "user" || recip == "commentary" || !self.registry.has_tools() {
                        self.phase = Phase::Content;
                    } else {
                        let declared = self.registry.declared_name(recip);
                        self.phase = Phase::ToolBlockOpen {
                            header_name: recip.to_string(),
                            declared,
                            raw_buf: String::new(),
                        };
                    }
                }
            }
            GlimmerControl::Eom => {
                self.close_current_message(false, &mut out);
            }
            GlimmerControl::Eot | GlimmerControl::Eos => {
                self.close_current_message(true, &mut out);
                if !self.ignore_eos {
                    self.done = true;
                }
            }
        }
        out
    }

    /// Feed ordinary decoded text (NEVER interpreted as `<|...|>` control tokens).
    pub fn push_text(&mut self, text: &str) -> Vec<GlimmerEvent> {
        let mut out = Vec::new();
        if self.done || text.is_empty() {
            return out;
        }
        // Handle non-ATEM phases immediately.
        match &mut self.phase {
            Phase::Header { buf, post_eot, saw_start } => {
                if self.ignore_eos && *post_eot && !*saw_start {
                    self.phase = Phase::Content;
                    self.emitted_in_cur_visible = false;
                    self.emit_content(text, &mut out);
                    return out;
                }
                buf.push_str(text);
                return out;
            }
            Phase::Reasoning => {
                out.push(GlimmerEvent::Reasoning(text.to_string()));
                return out;
            }
            Phase::Content => {
                self.emit_content(text, &mut out);
                return out;
            }
            Phase::ToolClosing | Phase::ToolMalformed => {
                return out;
            }
            Phase::ToolBlockOpen { raw_buf, .. } => {
                raw_buf.push_str(text);
            }
            Phase::ToolInvoke { pending, .. } => {
                pending.push_str(text);
            }
            Phase::ToolArguments { call, pending } => {
                Self::ensure_call_started(call, &mut out);
                pending.push_str(text);
            }
            Phase::ToolParamName { pending, .. } => {
                pending.push_str(text);
            }
            Phase::ToolParamValue { pending, .. } => {
                pending.push_str(text);
            }
        }
        self.pump_atem(&mut out);
        out
    }

    fn pump_atem(&mut self, out: &mut Vec<GlimmerEvent>) {
        loop {
            let phase = std::mem::replace(&mut self.phase, Phase::ToolClosing);
            match phase {
                Phase::ToolBlockOpen {
                    header_name,
                    declared,
                    raw_buf,
                } => {
                    let trimmed = raw_buf.trim_start_matches([' ', '\t', '\r', '\n']);
                    if let Some(after) = trimmed.strip_prefix(BLOCK_OPEN) {
                        self.phase = Phase::ToolInvoke {
                            header_name,
                            declared,
                            pending: after.to_string(),
                        };
                        continue;
                    }
                    if declared.is_some() && trimmed.starts_with(PARAM_OPEN) {
                        let mut call = self.alloc_call(declared.unwrap_or(header_name));
                        Self::ensure_call_started(&mut call, out);
                        self.phase = Phase::ToolArguments {
                            call,
                            pending: trimmed.to_string(),
                        };
                        continue;
                    }
                    if declared.is_some()
                        && (trimmed.starts_with(INVOKE_OPEN) || trimmed.starts_with(BLOCK_CLOSE))
                    {
                        self.phase = Phase::ToolInvoke {
                            header_name,
                            declared,
                            pending: trimmed.to_string(),
                        };
                        continue;
                    }
                    let could_match = BLOCK_OPEN.starts_with(trimmed)
                        || (declared.is_some()
                            && (PARAM_OPEN.starts_with(trimmed)
                                || INVOKE_OPEN.starts_with(trimmed)
                                || BLOCK_CLOSE.starts_with(trimmed)));
                    if could_match {
                        self.phase = Phase::ToolBlockOpen {
                            header_name,
                            declared,
                            raw_buf,
                        };
                        break;
                    }
                    if declared.is_none() {
                        // Unknown non-tool recipient without `<atem:function_calls>`: visible content.
                        self.phase = Phase::Content;
                        self.emit_content(&raw_buf, out);
                        break;
                    } else {
                        self.phase = Phase::ToolMalformed;
                        break;
                    }
                }
                Phase::ToolInvoke {
                    header_name,
                    declared,
                    mut pending,
                } => {
                    let trimmed_len = pending.len() - pending.trim_start_matches([' ', '\t', '\r', '\n']).len();
                    if trimmed_len > 0 {
                        pending.drain(..trimmed_len);
                    }
                    if let Some(after_open) = pending.strip_prefix(INVOKE_OPEN) {
                        if let Some(close_pos) = after_open.find(INVOKE_CLOSE) {
                            let raw_inv = &after_open[..close_pos];
                            if raw_inv.contains('<') || raw_inv.len() > MAX_NAME_LENGTH * 6 {
                                self.phase = Phase::ToolMalformed;
                                break;
                            }
                            let inv_name = unescape_attr(raw_inv.trim());
                            let final_name = self
                                .registry
                                .declared_name(&inv_name)
                                .or(declared)
                                .unwrap_or_else(|| {
                                    if !inv_name.is_empty() {
                                        inv_name
                                    } else {
                                        header_name
                                    }
                                });
                            let rest = strip_optional_nl(&after_open[close_pos + INVOKE_CLOSE.len()..]);
                            let mut call = self.alloc_call(final_name);
                            Self::ensure_call_started(&mut call, out);
                            self.phase = Phase::ToolArguments {
                                call,
                                pending: rest.to_string(),
                            };
                            continue;
                        }
                        if after_open.contains('<') || after_open.len() > MAX_NAME_LENGTH * 6 {
                            self.phase = Phase::ToolMalformed;
                            break;
                        }
                        self.phase = Phase::ToolInvoke {
                            header_name,
                            declared,
                            pending,
                        };
                        break;
                    }
                    if pending.starts_with(PARAM_OPEN) {
                        let final_name = declared.unwrap_or(header_name);
                        let mut call = self.alloc_call(final_name);
                        Self::ensure_call_started(&mut call, out);
                        self.phase = Phase::ToolArguments { call, pending };
                        continue;
                    }
                    if pending.starts_with(BLOCK_CLOSE) || pending.starts_with(ARGS_CLOSE) {
                        if let Some(name) = declared {
                            let mut call = self.alloc_call(name);
                            Self::ensure_call_started(&mut call, out);
                            out.push(GlimmerEvent::ToolCallArgsDelta {
                                index: call.index,
                                delta: "}".to_string(),
                            });
                            out.push(GlimmerEvent::ToolCallEnd { index: call.index });
                            self.completed_valid_calls += 1;
                            self.phase = Phase::ToolClosing;
                        } else {
                            self.phase = Phase::ToolMalformed;
                        }
                        break;
                    }
                    let could_match = INVOKE_OPEN.starts_with(&pending)
                        || PARAM_OPEN.starts_with(&pending)
                        || BLOCK_CLOSE.starts_with(&pending)
                        || ARGS_CLOSE.starts_with(&pending);
                    if could_match {
                        self.phase = Phase::ToolInvoke {
                            header_name,
                            declared,
                            pending,
                        };
                        break;
                    }
                    self.phase = Phase::ToolMalformed;
                    break;
                }
                Phase::ToolArguments { mut call, mut pending } => {
                    Self::ensure_call_started(&mut call, out);
                    let tags = [PARAM_OPEN, ARGS_CLOSE, BLOCK_CLOSE];
                    if let Some((pos, tag)) = find_earliest(&pending, &tags) {
                        let rest = pending[pos + tag.len()..].to_string();
                        if tag == PARAM_OPEN {
                            self.phase = Phase::ToolParamName {
                                call,
                                pending: rest,
                            };
                            continue;
                        } else {
                            out.push(GlimmerEvent::ToolCallArgsDelta {
                                index: call.index,
                                delta: "}".to_string(),
                            });
                            out.push(GlimmerEvent::ToolCallEnd { index: call.index });
                            self.completed_valid_calls += 1;
                            self.phase = Phase::ToolClosing;
                            break;
                        }
                    }
                    let safe = safe_prefix_before_partial_markers(&pending, &tags);
                    if safe > 0 {
                        pending.drain(..safe);
                    }
                    self.phase = Phase::ToolArguments { call, pending };
                    break;
                }
                Phase::ToolParamName { mut call, mut pending } => {
                    let tags = [
                        PARAM_CLOSE_ATTR,
                        PARAM_OPEN,
                        VALUE_CLOSE,
                        ARGS_CLOSE,
                        BLOCK_CLOSE,
                    ];
                    if let Some((pos, tag)) = find_earliest(&pending, &tags) {
                        if tag != PARAM_CLOSE_ATTR {
                            pending.drain(..pos);
                            self.phase = Phase::ToolArguments { call, pending };
                            continue;
                        }
                        let raw_key = pending[..pos].to_string();
                        let rest = pending[pos + tag.len()..].to_string();
                        let key = if raw_key.len() <= MAX_NAME_LENGTH * 6 {
                            unescape_attr(raw_key.trim())
                        } else {
                            String::new()
                        };
                        let kept = !key.is_empty() && !call.seen_params.contains(&key);
                        if kept {
                            call.seen_params.insert(key.clone());
                            let param_types = self.registry.param_types(&call.name, &key);
                            let streams = param_types.is_string_streaming();
                            if streams {
                                let sep = if call.param_count > 0 { "," } else { "" };
                                call.param_count += 1;
                                out.push(GlimmerEvent::ToolCallArgsDelta {
                                    index: call.index,
                                    delta: format!("{sep}{}:\"", json_quote_str(&key)),
                                });
                            }
                            self.phase = Phase::ToolParamValue {
                                call,
                                key: Some(key),
                                param_types,
                                streams,
                                val_buf: String::new(),
                                pending: rest,
                            };
                        } else {
                            self.phase = Phase::ToolParamValue {
                                call,
                                key: None,
                                param_types: ParamTypes::ANY,
                                streams: false,
                                val_buf: String::new(),
                                pending: rest,
                            };
                        }
                        continue;
                    }
                    if pending.len() > MAX_NAME_LENGTH * 6 + PARAM_CLOSE_ATTR.len() {
                        let keep = MAX_NAME_LENGTH * 6 + PARAM_CLOSE_ATTR.len();
                        let mut cut = pending.len() - keep;
                        while !pending.is_char_boundary(cut) {
                            cut += 1;
                        }
                        pending.drain(..cut);
                    }
                    self.phase = Phase::ToolParamName { call, pending };
                    break;
                }
                Phase::ToolParamValue {
                    mut call,
                    key,
                    param_types,
                    streams,
                    mut val_buf,
                    mut pending,
                } => {
                    let next_tags = [PARAM_OPEN, ARGS_CLOSE, BLOCK_CLOSE];
                    if let Some(pos) = pending.find(VALUE_CLOSE) {
                        if pos > 0 {
                            let seg = &pending[..pos];
                            if key.is_some() {
                                if streams {
                                    out.push(GlimmerEvent::ToolCallArgsDelta {
                                        index: call.index,
                                        delta: json_escape_fragment(seg),
                                    });
                                } else {
                                    val_buf.push_str(seg);
                                }
                            }
                            pending.drain(..pos);
                        }
                        // `pending` now starts with `VALUE_CLOSE`.
                        let after = &pending[VALUE_CLOSE.len()..];
                        let after_ws = after.trim_start_matches([' ', '\t', '\r', '\n']);
                        if after_ws.is_empty() {
                            // Need more text or message end to decide if this closes the parameter.
                            self.phase = Phase::ToolParamValue {
                                call,
                                key,
                                param_types,
                                streams,
                                val_buf,
                                pending,
                            };
                            break;
                        }
                        if next_tags.iter().any(|t| after_ws.starts_with(t)) {
                            Self::finish_parameter(&mut call, key, param_types, streams, &val_buf, out);
                            let rest = after_ws.to_string();
                            self.phase = Phase::ToolArguments {
                                call,
                                pending: rest,
                            };
                            continue;
                        }
                        if next_tags.iter().any(|t| t.starts_with(after_ws)) {
                            // `after_ws` is a prefix of one of the closing/next-param tags.
                            self.phase = Phase::ToolParamValue {
                                call,
                                key,
                                param_types,
                                streams,
                                val_buf,
                                pending,
                            };
                            break;
                        }
                        // Literal `</atem:parameter>` inside a string value! Emit it and keep scanning.
                        if key.is_some() {
                            if streams {
                                out.push(GlimmerEvent::ToolCallArgsDelta {
                                    index: call.index,
                                    delta: json_escape_fragment(VALUE_CLOSE),
                                });
                            } else {
                                val_buf.push_str(VALUE_CLOSE);
                            }
                        }
                        pending.drain(..VALUE_CLOSE.len());
                        self.phase = Phase::ToolParamValue {
                            call,
                            key,
                            param_types,
                            streams,
                            val_buf,
                            pending,
                        };
                        continue;
                    }
                    let safe = safe_prefix_before_partial_markers(&pending, &[VALUE_CLOSE]);
                    if safe > 0 {
                        let seg = &pending[..safe];
                        if key.is_some() {
                            if streams {
                                out.push(GlimmerEvent::ToolCallArgsDelta {
                                    index: call.index,
                                    delta: json_escape_fragment(seg),
                                });
                            } else {
                                val_buf.push_str(seg);
                            }
                        }
                        pending.drain(..safe);
                    }
                    self.phase = Phase::ToolParamValue {
                        call,
                        key,
                        param_types,
                        streams,
                        val_buf,
                        pending,
                    };
                    break;
                }
                other => {
                    self.phase = other;
                    break;
                }
            }
        }
    }

    /// String-based chunk feeder (for unit tests without token IDs). Scans Glimmer control tags
    /// (`<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`, `<|end_of_text|>`) and dispatches to
    /// `push_text` / `push_control`. Production token streams MUST call `push_control` + `push_text`
    /// directly so spelled tags in text never break framing.
    pub fn push_chunk(&mut self, text: &str) -> Vec<GlimmerEvent> {
        let mut out = Vec::new();
        if self.done || text.is_empty() {
            return out;
        }
        self.chunk_buf.push_str(text);
        self.drain_chunk_buf(&mut out, false);
        out
    }

    fn drain_chunk_buf(&mut self, out: &mut Vec<GlimmerEvent>, flushing: bool) {
        const CTRL_TAGS: [(&str, GlimmerControl); 5] = [
            (START_TOK, GlimmerControl::Start),
            (MSG_TOK, GlimmerControl::Message),
            (EOM_TOK, GlimmerControl::Eom),
            (EOT_TOK, GlimmerControl::Eot),
            (EOS_TOK, GlimmerControl::Eos),
        ];
        const TAG_STRS: [&str; 5] = [START_TOK, MSG_TOK, EOM_TOK, EOT_TOK, EOS_TOK];

        while !self.done && !self.chunk_buf.is_empty() {
            let mut earliest: Option<(usize, &str, GlimmerControl)> = None;
            for &(tag, ctrl) in &CTRL_TAGS {
                if let Some(pos) = self.chunk_buf.find(tag) {
                    if earliest.is_none_or(|(ep, _, _)| pos < ep) {
                        earliest = Some((pos, tag, ctrl));
                    }
                }
            }
            if let Some((pos, tag, ctrl)) = earliest {
                if pos > 0 {
                    let seg = self.chunk_buf[..pos].to_string();
                    self.chunk_buf.drain(..pos);
                    out.extend(self.push_text(&seg));
                }
                self.chunk_buf.drain(..tag.len());
                if !self.done {
                    out.extend(self.push_control(ctrl));
                }
                continue;
            }
            let safe = if flushing {
                self.chunk_buf.len()
            } else {
                safe_prefix_before_partial_markers(&self.chunk_buf, &TAG_STRS)
            };
            if safe == 0 {
                break;
            }
            let seg = self.chunk_buf[..safe].to_string();
            self.chunk_buf.drain(..safe);
            out.extend(self.push_text(&seg));
            if !flushing {
                break;
            }
        }
    }

    /// Clean end-of-stream flush (EOS / channel closed without `max_tokens` truncation).
    pub fn finish(&mut self) -> Vec<GlimmerEvent> {
        let mut out = Vec::new();
        if self.done {
            return out;
        }
        self.drain_chunk_buf(&mut out, true);
        if !self.done {
            self.close_current_message(true, &mut out);
            self.done = true;
        }
        out
    }

    /// Truncated end-of-stream flush (`max_tokens` limit or client stop sequence).
    /// Closes any already-started tool call with `ToolCallEnd` WITHOUT fabricating closing JSON,
    /// so SSE blocks close cleanly while buffered collectors drop the incomplete call.
    pub fn finish_truncated(&mut self) -> Vec<GlimmerEvent> {
        let mut out = Vec::new();
        if self.done {
            return out;
        }
        self.drain_chunk_buf(&mut out, true);
        if self.done {
            return out;
        }
        let prev = std::mem::replace(&mut self.phase, Phase::ToolClosing);
        match prev {
            Phase::Header { buf, post_eot, saw_start } => {
                if self.ignore_eos && post_eot && !saw_start && !buf.is_empty() {
                    self.emitted_in_cur_visible = false;
                    self.emit_content(&buf, &mut out);
                }
            }
            Phase::ToolBlockOpen { header_name, declared, raw_buf } => {
                if declared.is_none()
                    && !raw_buf.is_empty()
                    && !should_drop_block_open(&header_name, &raw_buf)
                {
                    self.emitted_in_cur_visible = false;
                    self.emit_content(&raw_buf, &mut out);
                }
            }
            Phase::ToolArguments { call, .. }
            | Phase::ToolParamName { call, .. }
            | Phase::ToolParamValue { call, .. } => {
                if call.started {
                    out.push(GlimmerEvent::ToolCallEnd { index: call.index });
                }
            }
            Phase::Reasoning
            | Phase::Content
            | Phase::ToolInvoke { .. }
            | Phase::ToolClosing
            | Phase::ToolMalformed => {}
        }
        self.done = true;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn test_tokenizer() -> Tokenizer {
        let dir = tempfile::tempdir().unwrap();
        let mut vocab = Map::new();
        let mut extra_idx = 0u32;
        for b in 0u8..=255u8 {
            let cpt = if (33..=126).contains(&b)
                || (161..=172).contains(&b)
                || (174..=255).contains(&b)
            {
                b as u32
            } else {
                let c = 256 + extra_idx;
                extra_idx += 1;
                c
            };
            vocab.insert(char::from_u32(cpt).unwrap().to_string(), json!(b as u32));
        }
        let added: Vec<Value> = [
            (256u32, BOS_TOK),
            (257, EOS_TOK),
            (258, EOM_TOK),
            (259, EOT_TOK),
            (260, START_TOK),
            (261, MSG_TOK),
            (262, PATCH_TOK),
            (263, VIDEO_TOK),
        ]
        .iter()
        .map(|(id, content)| json!({"id": id, "content": content, "special": true}))
        .collect();
        std::fs::write(
            dir.path().join("tokenizer.json"),
            json!({"model": {"type": "BPE", "vocab": vocab, "merges": []}, "added_tokens": added})
                .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            json!({"model_type": "muse_glimmer"}).to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            json!({"eos_token": EOS_TOK}).to_string(),
        )
        .unwrap();
        Tokenizer::from_hf_dir(dir.path()).unwrap()
    }

    fn weather_tools() -> Value {
        json!([
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch weather.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                            "temp": {"type": "number"},
                            "metric": {"type": "boolean"},
                            "tags": {"type": "array", "items": {"type": "string"}},
                            "meta": {"type": "object"},
                            "note": {"type": ["string", "integer"]},
                            "opt": {"type": ["string", "null"]}
                        },
                        "required": ["city"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "description": "Health check.",
                    "parameters": {}
                }
            }
        ])
    }

    fn collect_events(events: &[GlimmerEvent]) -> (String, String, Vec<(usize, String, String, bool)>) {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls: Vec<(usize, String, String, bool)> = Vec::new();
        for ev in events {
            match ev {
                GlimmerEvent::Reasoning(s) => reasoning.push_str(s),
                GlimmerEvent::Content(s) => content.push_str(s),
                GlimmerEvent::ToolCallStart { index, name, .. } => {
                    calls.push((*index, name.clone(), String::new(), false));
                }
                GlimmerEvent::ToolCallArgsDelta { index, delta } => {
                    let c = calls.iter_mut().find(|c| c.0 == *index).unwrap();
                    c.2.push_str(delta);
                }
                GlimmerEvent::ToolCallEnd { index } => {
                    let c = calls.iter_mut().find(|c| c.0 == *index).unwrap();
                    c.3 = true;
                }
            }
        }
        (reasoning, content, calls)
    }

    #[test]
    fn incremental_string_streaming_and_utf8_json_escaping() {
        let reg = GlimmerToolRegistry::from_tools(Some(&weather_tools())).unwrap();
        let mut p = GlimmerStreamParser::with_config(reg, None, false, "req1".into());
        let mut all = Vec::new();
        all.extend(p.push_text(" to=get_weather"));
        all.extend(p.push_control(GlimmerControl::Message));
        let body = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">  Zürich \"🚀\"\nline\\2  </atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let mut arg_deltas = 0usize;
        for ch in body.chars() {
            let mut buf = [0u8; 4];
            let evs = p.push_text(ch.encode_utf8(&mut buf));
            for e in &evs {
                if matches!(e, GlimmerEvent::ToolCallArgsDelta { .. }) {
                    arg_deltas += 1;
                }
            }
            all.extend(evs);
        }
        all.extend(p.push_control(GlimmerControl::Eot));
        assert!(p.is_done());
        assert!(arg_deltas > 5, "expected incremental deltas, got {arg_deltas}");
        let (_, _, calls) = collect_events(&all);
        assert_eq!(calls.len(), 1);
        assert!(calls[0].3, "ToolCallEnd missing");
        let parsed: Value = serde_json::from_str(&calls[0].2).unwrap();
        assert_eq!(parsed, json!({"city": "  Zürich \"🚀\"\nline\\2  "}));
    }

    #[test]
    fn schema_aware_convert_value_covers_all_types() {
        assert_eq!(convert_value("42", ParamTypes(ParamTypes::STRING)), json!("42"));
        assert_eq!(
            convert_value("  Paris  ", ParamTypes(ParamTypes::STRING)),
            json!("  Paris  ")
        );
        assert_eq!(convert_value("42", ParamTypes(ParamTypes::INTEGER)), json!(42));
        assert_eq!(convert_value("2.0", ParamTypes(ParamTypes::INTEGER)), json!(2));
        assert_eq!(convert_value("2.0", ParamTypes(ParamTypes::NUMBER)), json!(2));
        assert_eq!(convert_value("3.25", ParamTypes(ParamTypes::NUMBER)), json!(3.25));
        assert_eq!(convert_value("true", ParamTypes(ParamTypes::BOOLEAN)), json!(true));
        assert_eq!(convert_value("True", ParamTypes(ParamTypes::BOOLEAN)), json!(true));
        assert_eq!(convert_value("False", ParamTypes(ParamTypes::BOOLEAN)), json!(false));
        assert_eq!(convert_value("None", ParamTypes(ParamTypes::NULL)), Value::Null);
        assert_eq!(
            convert_value("None", ParamTypes(ParamTypes::STRING | ParamTypes::NULL)),
            json!("None")
        );
        assert_eq!(
            convert_value("null", ParamTypes(ParamTypes::STRING | ParamTypes::NULL)),
            Value::Null
        );
        assert_eq!(
            convert_value("42", ParamTypes(ParamTypes::STRING | ParamTypes::INTEGER)),
            json!(42)
        );
        assert_eq!(
            convert_value("hello", ParamTypes(ParamTypes::STRING | ParamTypes::INTEGER)),
            json!("hello")
        );
        assert_eq!(
            convert_value("[1, 2]", ParamTypes(ParamTypes::ARRAY)),
            json!([1, 2])
        );
        assert_eq!(
            convert_value("{\"a\": 1}", ParamTypes(ParamTypes::OBJECT)),
            json!({"a": 1})
        );
    }

    #[test]
    fn parser_non_string_coercion_optional_newlines_embedded_tag_and_duplicates() {
        let reg = GlimmerToolRegistry::from_tools(Some(&weather_tools())).unwrap();
        let mut p = GlimmerStreamParser::with_config(reg, None, false, "req2".into());
        let mut all = Vec::new();
        all.extend(p.push_text(" to=get_weather"));
        all.extend(p.push_control(GlimmerControl::Message));
        let body = "<atem:function_calls><atem:invoke name=\"get_weather\">\
            <atem:parameter name=\"city\">code </atem:parameter>\nprint(1)</atem:parameter>\
            <atem:parameter name=\"city\">IGNORED_DUP</atem:parameter>\
            <atem:parameter name=\"days\">2.0</atem:parameter>\
            <atem:parameter name=\"metric\">True</atem:parameter>\
            <atem:parameter name=\"tags\">[\"eu\", \"fr\"]</atem:parameter>\
            </atem:invoke></atem:function_calls>";
        for chunk in body.as_bytes().chunks(7) {
            all.extend(p.push_text(std::str::from_utf8(chunk).unwrap()));
        }
        all.extend(p.push_control(GlimmerControl::Eot));
        let (_, _, calls) = collect_events(&all);
        assert_eq!(calls.len(), 1);
        let parsed: Value = serde_json::from_str(&calls[0].2).unwrap();
        assert_eq!(
            parsed,
            json!({
                "city": "code </atem:parameter>\nprint(1)",
                "days": 2,
                "metric": true,
                "tags": ["eu", "fr"]
            })
        );
    }

    #[test]
    fn xml_attribute_unescaping_roundtrip() {
        let orig = "a&b \"c\" 'd' <e> &lt;raw";
        assert_eq!(unescape_attr(&esc_attr(orig)), orig);
    }

    #[test]
    fn namespace_reconciliation_and_suffix_guard() {
        let tools = json!([
            {"type": "function", "function": {"name": "get_weather", "parameters": {}}},
            {"type": "namespace", "name": "fs", "tools": [
                {"type": "function", "function": {"name": "read", "parameters": {}}}
            ]},
            {"type": "function", "function": {"name": "alpha_beta", "parameters": {}}}
        ]);
        let reg = GlimmerToolRegistry::from_tools(Some(&tools)).unwrap();
        assert_eq!(reg.declared_name("get_weather").as_deref(), Some("get_weather"));
        assert_eq!(reg.declared_name("GET_WEATHER").as_deref(), Some("get_weather"));
        assert_eq!(reg.declared_name("tools.get_weather").as_deref(), Some("get_weather"));
        assert_eq!(reg.declared_name("fs.read").as_deref(), Some("fs.read"));
        assert_eq!(reg.declared_name("fs.get_weather"), None);
        assert_eq!(reg.declared_name("alpha.beta"), None);
    }

    #[test]
    fn spelled_control_tags_in_text_never_break_framing() {
        let reg = GlimmerToolRegistry::from_tools(Some(&weather_tools())).unwrap();
        let mut p = GlimmerStreamParser::with_config(reg, None, false, "req3".into());
        let mut all = Vec::new();
        all.extend(p.push_text(" to=self"));
        all.extend(p.push_control(GlimmerControl::Message));
        all.extend(p.push_text("Thinking about <|eom|> and <|eot|> tokens."));
        all.extend(p.push_control(GlimmerControl::Eom));
        all.extend(p.push_control(GlimmerControl::Start));
        all.extend(p.push_text("assistant to=user"));
        all.extend(p.push_control(GlimmerControl::Message));
        all.extend(p.push_text("Literal <|eot|> stays content."));
        all.extend(p.push_control(GlimmerControl::Eot));
        let (r, c, calls) = collect_events(&all);
        assert_eq!(r, "Thinking about <|eom|> and <|eot|> tokens.");
        assert_eq!(c, "Literal <|eot|> stays content.");
        assert!(calls.is_empty());
    }

    #[test]
    fn unknown_non_tool_recipient_falls_back_to_content() {
        let reg = GlimmerToolRegistry::from_tools(Some(&weather_tools())).unwrap();
        let mut p = GlimmerStreamParser::with_config(reg, None, false, "req4".into());
        let mut all = Vec::new();
        all.extend(p.push_text(" to=notes"));
        all.extend(p.push_control(GlimmerControl::Message));
        all.extend(p.push_text("Just a note for the user."));
        all.extend(p.push_control(GlimmerControl::Eot));
        let (_, c, calls) = collect_events(&all);
        assert_eq!(c, "Just a note for the user.");
        assert!(calls.is_empty());
    }

    #[test]
    fn reserved_frame_tool_names_rejected() {
        for bad in ["self", "commentary", "user"] {
            let tools = json!([{"type": "function", "function": {"name": bad, "parameters": {}}}]);
            let err = GlimmerToolRegistry::from_tools(Some(&tools))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("reserved"),
                "reserved tool name {bad} error must mention reserved: {err}"
            );
        }
        // Valid tool names must still succeed.
        let ok_tools = json!([{"type": "function", "function": {"name": "user_lookup", "parameters": {}}}]);
        assert!(GlimmerToolRegistry::from_tools(Some(&ok_tools)).is_ok());
    }

    #[test]
    fn malformed_and_truncated_calls_never_leak_markup() {
        let reg = GlimmerToolRegistry::from_tools(Some(&weather_tools())).unwrap();
        let mut p1 = GlimmerStreamParser::with_config(reg.clone(), None, false, "m1".into());
        let mut evs1 = Vec::new();
        evs1.extend(p1.push_text(" to=get_weather"));
        evs1.extend(p1.push_control(GlimmerControl::Message));
        evs1.extend(p1.push_text("not xml at all"));
        evs1.extend(p1.push_control(GlimmerControl::Eot));
        let (_, c1, calls1) = collect_events(&evs1);
        assert!(c1.is_empty());
        assert!(calls1.is_empty());

        let mut p2 = GlimmerStreamParser::with_config(reg, None, false, "m2".into());
        let mut evs2 = Vec::new();
        evs2.extend(p2.push_text(" to=get_weather"));
        evs2.extend(p2.push_control(GlimmerControl::Message));
        evs2.extend(p2.push_text(
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Par",
        ));
        evs2.extend(p2.finish_truncated());
        let (_, _, calls2) = collect_events(&evs2);
        assert_eq!(calls2.len(), 1);
        assert!(calls2[0].3, "truncated started call must emit ToolCallEnd");
        assert!(
            serde_json::from_str::<Value>(&calls2[0].2).is_err(),
            "truncated call must not fabricate closing JSON: {}",
            calls2[0].2
        );
    }

    #[test]
    fn tier2_tool_choice_and_prefill_entry_state() {
        let tok = test_tokenizer();
        let tools = weather_tools();
        let msgs = vec![GlimmerMessage {
            role: "user".into(),
            content: vec![GlimmerContentPart::Text("Check Paris.".into())],
            ..Default::default()
        }];

        let opts_none = GlimmerRenderOpts {
            reasoning_effort: Some("low".into()),
            current_date: Some(Some("2026-12-30".into())),
            tool_choice: GlimmerToolChoice::None,
            ..Default::default()
        };
        let s_none = render_glimmer_string(&msgs, Some(&tools), &opts_none).unwrap();
        assert!(!s_none.contains("// Function schemas"));
        assert!(s_none.contains("# Valid recipients: \"self\", \"commentary\", \"user\"."));

        let opts_req = GlimmerRenderOpts {
            reasoning_effort: Some("low".into()),
            current_date: Some(Some("2026-12-30".into())),
            tool_choice: GlimmerToolChoice::Required,
            ..Default::default()
        };
        let s_req = render_glimmer_string(&msgs, Some(&tools), &opts_req).unwrap();
        assert!(s_req.contains("// Function schemas"));
        assert!(!s_req.contains("\"user\"."), "{s_req}");
        assert!(
            s_req.contains("You must invoke at least one of the available tools in this turn"),
            "{s_req}"
        );

        let opts_named_think = GlimmerRenderOpts {
            reasoning_effort: Some("low".into()),
            current_date: Some(Some("2026-12-30".into())),
            tool_choice: GlimmerToolChoice::Named("get_weather".into()),
            ..Default::default()
        };
        let s_nt = render_glimmer_string(&msgs, Some(&tools), &opts_named_think).unwrap();
        assert!(s_nt.contains("# Valid recipients: \"self\", \"get_weather\"."), "{s_nt}");
        assert!(
            s_nt.contains("You must invoke the \"get_weather\" tool in this turn"),
            "{s_nt}"
        );
        assert!(s_nt.ends_with("<|start|>assistant"));

        let opts_auto_off = GlimmerRenderOpts {
            reasoning_effort: Some("none".into()),
            current_date: Some(Some("2026-12-30".into())),
            tool_choice: GlimmerToolChoice::Auto,
            ..Default::default()
        };
        let opts_named_off = GlimmerRenderOpts {
            reasoning_effort: Some("none".into()),
            current_date: Some(Some("2026-12-30".into())),
            tool_choice: GlimmerToolChoice::Named("get_weather".into()),
            ..Default::default()
        };
        let r_auto_off =
            render_glimmer_tokens_with_hints(&tok, &msgs, Some(&tools), &opts_auto_off).unwrap();
        let r_named_off =
            render_glimmer_tokens_with_hints(&tok, &msgs, Some(&tools), &opts_named_off).unwrap();
        assert!(r_auto_off.recipient_open);
        assert!(r_named_off.recipient_open);
        assert_eq!(r_named_off.prefilled_tool.as_deref(), Some("get_weather"));
        let pge = r_auto_off.hints.pre_gen_end.unwrap();
        assert_eq!(r_named_off.hints.pre_gen_end, Some(pge));
        assert_eq!(r_auto_off.ids[..pge], r_named_off.ids[..pge]);

        let mut p = GlimmerStreamParser::with_config(
            r_named_off.tool_registry,
            r_named_off.prefilled_tool,
            false,
            "prefill".into(),
        );
        let mut evs = Vec::new();
        evs.extend(p.push_text(
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
        ));
        evs.extend(p.push_control(GlimmerControl::Eot));
        let (_, _, calls) = collect_events(&evs);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1, "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].2).unwrap(),
            json!({"city": "Paris"})
        );

        let opts_bad = GlimmerRenderOpts {
            tool_choice: GlimmerToolChoice::Named("nonexistent".into()),
            ..Default::default()
        };
        assert!(render_glimmer_string(&msgs, Some(&tools), &opts_bad).is_err());
    }

    #[test]
    fn effort_none_with_and_without_tools_and_prompt_hints() {
        let tok = test_tokenizer();
        let msgs = vec![
            GlimmerMessage {
                role: "system".into(),
                content: vec![GlimmerContentPart::Text(
                    "System prompt for testing hints.".into(),
                )],
                ..Default::default()
            },
            GlimmerMessage {
                role: "user".into(),
                content: vec![GlimmerContentPart::Text("Hello".into())],
                ..Default::default()
            },
            GlimmerMessage {
                role: "assistant".into(),
                content: vec![GlimmerContentPart::Text("Hi!".into())],
                ..Default::default()
            },
            GlimmerMessage {
                role: "user".into(),
                content: vec![GlimmerContentPart::Text("Follow up".into())],
                ..Default::default()
            },
        ];

        let opts_direct = GlimmerRenderOpts {
            reasoning_effort: Some("none".into()),
            current_date: Some(Some("2026-12-30".into())),
            ..Default::default()
        };
        let r_direct = render_glimmer_tokens_with_hints(&tok, &msgs, None, &opts_direct).unwrap();
        assert!(!r_direct.recipient_open);
        assert!(r_direct.hints.base_end.is_some());
        assert!(r_direct.hints.pre_gen_end.is_some());
        assert!(!r_direct.hints.breakpoints.is_empty());

        let tools = weather_tools();
        let r_tools =
            render_glimmer_tokens_with_hints(&tok, &msgs, Some(&tools), &opts_direct).unwrap();
        assert!(r_tools.recipient_open);
        let s_tools = render_glimmer_string(&msgs, Some(&tools), &opts_direct).unwrap();
        assert!(!s_tools.contains("\"self\""), "{s_tools}");
        assert!(s_tools.ends_with("<|start|>assistant"));
    }

    #[test]
    fn malformed_replayed_history_arguments_graceful_fallback() {
        let raw_msgs = json!([
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "not-json <|eot|>"}
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "ping", "arguments": "[1, 2]"}
                    }
                ]
            },
            {"role": "tool", "tool_call_id": "c1", "content": "err"}
        ]);
        let msgs = parse_glimmer_messages(None, &raw_msgs);
        let opts = GlimmerRenderOpts {
            reasoning_effort: Some("low".into()),
            current_date: Some(Some("2026-12-30".into())),
            ..Default::default()
        };
        let rendered = render_glimmer_string(&msgs, Some(&weather_tools()), &opts).unwrap();
        assert!(rendered.contains("not-json < |eot|>"), "{rendered}");
        assert!(rendered.contains("[1, 2]"), "{rendered}");
    }

    #[test]
    fn multimodal_image_sentinel_rendering() {
        let raw_msgs = json!([
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
                ]
            }
        ]);
        let msgs = parse_glimmer_messages(None, &raw_msgs);
        let opts = GlimmerRenderOpts {
            reasoning_effort: Some("low".into()),
            current_date: Some(Some("2026-12-30".into())),
            media_mode: GlimmerMediaMode::ImageSentinel,
            ..Default::default()
        };
        let res = render_glimmer_string_with_images(&msgs, Some(&weather_tools()), &opts).unwrap();
        assert_eq!(res.prompt.matches(crate::IMAGE_SENTINEL).count(), 1);
        assert!(!res.prompt.contains(PATCH_TOK));
    }

    #[test]
    fn probe_partial_atem_open_on_tool_or_unknown_recipient_never_leaks_xml() {
        let reg = GlimmerToolRegistry::from_tools(Some(&weather_tools())).unwrap();
        // Truncated `to=tool` mid-<atem:function_calls>
        let mut p1 = GlimmerStreamParser::with_config(reg.clone(), None, false, "p1".into());
        let mut evs1 = Vec::new();
        evs1.extend(p1.push_text(" to=tool"));
        evs1.extend(p1.push_control(GlimmerControl::Message));
        evs1.extend(p1.push_text("<atem:funct"));
        evs1.extend(p1.finish_truncated());
        let (_, c1, calls1) = collect_events(&evs1);
        assert!(c1.is_empty(), "truncated to=tool must not leak raw ATEM prefix: {c1:?}");
        assert!(calls1.is_empty());

        // Clean EOT on `to=tool` mid-<atem:function_calls>
        let mut p2 = GlimmerStreamParser::with_config(reg.clone(), None, false, "p2".into());
        let mut evs2 = Vec::new();
        evs2.extend(p2.push_text(" to=tool"));
        evs2.extend(p2.push_control(GlimmerControl::Message));
        evs2.extend(p2.push_text("<atem:function_call"));
        evs2.extend(p2.push_control(GlimmerControl::Eot));
        let (_, c2, calls2) = collect_events(&evs2);
        assert!(c2.is_empty(), "EOT on partial ATEM open must not leak XML: {c2:?}");
        assert!(calls2.is_empty());

        // Unknown non-tool recipient with ordinary text still falls back to content.
        let mut p3 = GlimmerStreamParser::with_config(reg, None, false, "p3".into());
        let mut evs3 = Vec::new();
        evs3.extend(p3.push_text(" to=notes"));
        evs3.extend(p3.push_control(GlimmerControl::Message));
        evs3.extend(p3.push_text("Plain note"));
        evs3.extend(p3.push_control(GlimmerControl::Eot));
        let (_, c3, calls3) = collect_events(&evs3);
        assert_eq!(c3, "Plain note");
        assert!(calls3.is_empty());
    }

    #[test]
    fn probe_whitespace_and_blank_lines_between_atem_parameters() {
        let reg = GlimmerToolRegistry::from_tools(Some(&weather_tools())).unwrap();
        let mut p = GlimmerStreamParser::with_config(reg.clone(), None, false, "ws1".into());
        let mut evs = Vec::new();
        evs.extend(p.push_text(" to=get_weather"));
        evs.extend(p.push_control(GlimmerControl::Message));
        let body = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n  <atem:parameter name=\"city\">Paris</atem:parameter>\n  <atem:parameter name=\"days\">3</atem:parameter>\n\n</atem:invoke>\n</atem:function_calls>";
        for ch in body.chars() {
            let mut b = [0u8; 4];
            evs.extend(p.push_text(ch.encode_utf8(&mut b)));
        }
        evs.extend(p.push_control(GlimmerControl::Eot));
        let (_, _, calls) = collect_events(&evs);
        assert_eq!(calls.len(), 1);
        assert!(calls[0].3);
        let parsed: Value = serde_json::from_str(&calls[0].2)
            .unwrap_or_else(|e| panic!("invalid JSON {:?}: {e}", calls[0].2));
        assert_eq!(parsed, json!({"city": "Paris", "days": 3}));

        // Literal `</atem:parameter>` followed by spaces + non-tag text inside a string still preserves spaces.
        let mut p2 = GlimmerStreamParser::with_config(reg, None, false, "ws2".into());
        let mut evs2 = Vec::new();
        evs2.extend(p2.push_text(" to=get_weather"));
        evs2.extend(p2.push_control(GlimmerControl::Message));
        let body2 = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">a</atem:parameter>   b</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        for ch in body2.chars() {
            let mut b = [0u8; 4];
            evs2.extend(p2.push_text(ch.encode_utf8(&mut b)));
        }
        evs2.extend(p2.push_control(GlimmerControl::Eot));
        let (_, _, calls2) = collect_events(&evs2);
        assert_eq!(calls2.len(), 1);
        let parsed2: Value = serde_json::from_str(&calls2[0].2).unwrap();
        assert_eq!(parsed2, json!({"city": "a</atem:parameter>   b"}));
    }

    #[test]
    fn probe_leading_system_image_preserves_image_sentinel() {
        let raw_msgs = json!([
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "Reference image:"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
                ]
            },
            {"role": "user", "content": "What is it?"}
        ]);
        let msgs = parse_glimmer_messages(None, &raw_msgs);
        let opts = GlimmerRenderOpts {
            reasoning_effort: Some("low".into()),
            current_date: Some(Some("2026-12-30".into())),
            media_mode: GlimmerMediaMode::ImageSentinel,
            ..Default::default()
        };
        let res = render_glimmer_string_with_images(&msgs, Some(&weather_tools()), &opts).unwrap();
        assert_eq!(
            res.prompt.matches(crate::IMAGE_SENTINEL).count(),
            1,
            "leading system image sentinel must not be escaped by guard_data_segment"
        );
    }

    #[test]
    fn probe_namespace_member_name_validated() {
        let empty_member = json!([{
            "type": "namespace",
            "name": "fs",
            "tools": [{"type": "function", "function": {"name": "", "parameters": {}}}]
        }]);
        assert!(
            GlimmerToolRegistry::from_tools(Some(&empty_member)).is_err(),
            "empty namespace member name must be rejected"
        );
        let padded_member = json!([{
            "type": "namespace",
            "name": "fs",
            "tools": [{"type": "function", "function": {"name": " read", "parameters": {}}}]
        }]);
        assert!(
            GlimmerToolRegistry::from_tools(Some(&padded_member)).is_err(),
            "whitespace-padded namespace member name must be rejected"
        );
        // Valid member (including member named `self` under a namespace) still works.
        let ok = json!([{
            "type": "namespace",
            "name": "fs",
            "tools": [{"type": "function", "function": {"name": "self", "parameters": {}}}]
        }]);
        assert!(GlimmerToolRegistry::from_tools(Some(&ok)).is_ok());
    }
}
