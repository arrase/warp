use std::cmp::Ordering as CmpOrdering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

use minijinja::value::Kwargs;
use minijinja::{AutoEscape, Environment, ErrorKind, Value, context};
use serde::{Deserialize, Serialize};

use crate::error::TokenizerError;
use crate::gemma4::tokenizer::{
    PromptSegment, TOKEN_CHANNEL_START, TOKEN_NEWLINE, TOKEN_THOUGHT_WORD,
};

pub const DEFAULT_TEMPLATE_FUEL: u64 = 4_000_000;
pub const DEFAULT_TEMPLATE_RECURSION_LIMIT: usize = 64;

const MAX_TOJSON_INDENT: usize = 16;
const RAISE_EXCEPTION_PREFIX: &str = "__WARP_RAISE_EXCEPTION__:";
const GEMMA4_BOS_TOKEN: &str = "<bos>";
const THOUGHT_OPEN_SUFFIX: &str = "<|channel>thought\n";
const IMAGE_MARKER: &str = "<|image|>";
const AUDIO_MARKER: &str = "<|audio|>";

static NONCE_COUNTER: AtomicU64 = AtomicU64::new(1);

fn default_function_type() -> String {
    "function".to_owned()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageUrlPart {
    pub url: String,
    #[serde(default)]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputAudioPart {
    pub data: String,
    #[serde(default)]
    pub format: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<ImageUrlPart>,
    #[serde(default)]
    pub input_audio: Option<InputAudioPart>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl From<String> for MessageContent {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<&str> for MessageContent {
    fn from(value: &str) -> Self {
        Self::Text(value.to_owned())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatToolFunction {
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatToolCall {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(rename = "type", default = "default_function_type")]
    pub kind: String,
    pub function: ChatToolFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<MessageContent>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ChatToolCall>>,
    #[serde(default)]
    pub reasoning: Option<String>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_owned(),
            content: Some(MessageContent::Text(content.into())),
            name: None,
            tool_call_id: None,
            tool_calls: None,
            reasoning: None,
            reasoning_content: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_owned(),
            content: Some(MessageContent::Text(content.into())),
            name: None,
            tool_call_id: None,
            tool_calls: None,
            reasoning: None,
            reasoning_content: None,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_owned(),
            content: Some(MessageContent::Text(content.into())),
            name: None,
            tool_call_id: None,
            tool_calls: None,
            reasoning: None,
            reasoning_content: None,
        }
    }

    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: "tool".to_owned(),
            content: Some(MessageContent::Text(content.into())),
            name: None,
            tool_call_id: Some(tool_call_id.into()),
            tool_calls: None,
            reasoning: None,
            reasoning_content: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolFunctionDefinition {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolDefinition {
    #[serde(rename = "type", default = "default_function_type")]
    pub kind: String,
    pub function: ToolFunctionDefinition,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RenderOptions {
    pub enable_thinking: bool,
    pub preserve_thinking: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedPrompt {
    pub segments: Vec<PromptSegment>,
    pub prompt_opens_thought: bool,
    pub image_urls: Vec<String>,
    pub audio_inputs: Vec<InputAudioPart>,
}

impl RenderedPrompt {
    pub fn concat_text(&self) -> String {
        let total: usize = self
            .segments
            .iter()
            .map(|seg| match seg {
                PromptSegment::Control(s) | PromptSegment::UserText(s) => s.len(),
                PromptSegment::ImageSlot(_) => IMAGE_MARKER.len(),
                PromptSegment::AudioSlot(_) => AUDIO_MARKER.len(),
            })
            .sum();
        let mut out = String::with_capacity(total);
        for seg in &self.segments {
            match seg {
                PromptSegment::Control(s) | PromptSegment::UserText(s) => out.push_str(s),
                PromptSegment::ImageSlot(_) => out.push_str(IMAGE_MARKER),
                PromptSegment::AudioSlot(_) => out.push_str(AUDIO_MARKER),
            }
        }
        out
    }
}

pub fn prompt_tokens_open_thought(tokens: &[i32]) -> bool {
    tokens.ends_with(&[TOKEN_CHANNEL_START, TOKEN_THOUGHT_WORD, TOKEN_NEWLINE])
}

pub struct Gemma4Template {
    env: Environment<'static>,
    source: String,
}

impl Gemma4Template {
    pub fn new(template_source: &str) -> Result<Self, TokenizerError> {
        Self::with_limits(
            template_source,
            DEFAULT_TEMPLATE_FUEL,
            DEFAULT_TEMPLATE_RECURSION_LIMIT,
        )
    }

    pub fn with_limits(
        template_source: &str,
        fuel: u64,
        recursion_limit: usize,
    ) -> Result<Self, TokenizerError> {
        let mut env = Environment::new();
        env.set_auto_escape_callback(|_| AutoEscape::None);
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.set_fuel(Some(fuel));
        env.set_recursion_limit(recursion_limit);
        env.add_filter("tojson", tojson_filter);
        env.add_function("raise_exception", raise_exception);

        env.add_template_owned("chat", template_source.to_owned())
            .map_err(|err| {
                TokenizerError::TemplateRender(format!("failed to compile chat_template: {err}"))
            })?;

        Ok(Self {
            env,
            source: template_source.to_owned(),
        })
    }

    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        options: RenderOptions,
    ) -> Result<RenderedPrompt, TokenizerError> {
        let normalized_messages = normalize_messages(messages)?;
        let tools_slice = tools.filter(|t| !t.is_empty());

        let prefix = pick_non_colliding_prefix(&self.source, &normalized_messages, tools_slice);
        let mut subst = SentinelTable::new(prefix);
        let mut image_urls = Vec::new();
        let mut audio_inputs = Vec::new();

        let template_messages = build_template_messages(
            &normalized_messages,
            &mut subst,
            &mut image_urls,
            &mut audio_inputs,
        );
        let template_tools = tools_slice
            .map(|t| build_template_tools(t, &mut subst))
            .transpose()?;

        let rendered = self.render_raw(template_messages, template_tools, options)?;
        let raw_segments = split_on_sentinels(&rendered, &subst)?;
        let segments =
            expand_control_media_slots(raw_segments, image_urls.len(), audio_inputs.len())?;
        let prompt_opens_thought = matches!(
            segments.last(),
            Some(PromptSegment::Control(s)) if s.ends_with(THOUGHT_OPEN_SUFFIX)
        );

        Ok(RenderedPrompt {
            segments,
            prompt_opens_thought,
            image_urls,
            audio_inputs,
        })
    }

    pub fn render_unsegmented(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        options: RenderOptions,
    ) -> Result<String, TokenizerError> {
        let normalized_messages = normalize_messages(messages)?;
        let tools_slice = tools.filter(|t| !t.is_empty());
        if let Some(tools) = tools_slice {
            validate_tool_schemas(tools)?;
        }

        let template_messages = normalized_messages
            .iter()
            .map(NormalizedMessage::to_plain_json)
            .collect();
        let template_tools = tools_slice.map(|t| t.iter().map(tool_to_plain_json).collect());

        self.render_raw(template_messages, template_tools, options)
    }

    fn render_raw(
        &self,
        messages: Vec<serde_json::Value>,
        tools: Option<Vec<serde_json::Value>>,
        options: RenderOptions,
    ) -> Result<String, TokenizerError> {
        let template = self
            .env
            .get_template("chat")
            .map_err(|err| TokenizerError::TemplateRender(err.to_string()))?;

        let ctx = context! {
            bos_token => GEMMA4_BOS_TOKEN,
            add_generation_prompt => true,
            enable_thinking => options.enable_thinking,
            preserve_thinking => options.preserve_thinking,
            messages => messages,
            tools => tools,
        };

        template.render(ctx).map_err(map_minijinja_error)
    }
}

fn map_minijinja_error(err: minijinja::Error) -> TokenizerError {
    if err.kind() == ErrorKind::OutOfFuel {
        return TokenizerError::TemplateFuelExceeded;
    }
    if let Some(detail) = err.detail()
        && let Some(msg) = detail.strip_prefix(RAISE_EXCEPTION_PREFIX)
    {
        return TokenizerError::BadRequest(msg.to_owned());
    }
    TokenizerError::TemplateRender(err.to_string())
}

fn raise_exception(msg: String) -> Result<String, minijinja::Error> {
    Err(minijinja::Error::new(
        ErrorKind::InvalidOperation,
        format!("{RAISE_EXCEPTION_PREFIX}{msg}"),
    ))
}

fn tojson_filter(
    value: &Value,
    indent: Option<Value>,
    kwargs: Kwargs,
) -> Result<Value, minijinja::Error> {
    let indent_val = match indent {
        Some(v) => Some(v),
        None => kwargs.get::<Option<Value>>("indent")?,
    };
    let indent_spaces = match indent_val {
        None => None,
        Some(val) if val.is_none() || val.is_undefined() => None,
        Some(val) => match bool::try_from(val.clone()).ok() {
            Some(true) => Some(2),
            Some(false) => None,
            None => {
                let n = usize::try_from(val).map_err(|_| {
                    minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "tojson indent must be a non-negative integer or boolean",
                    )
                })?;
                Some(n.min(MAX_TOJSON_INDENT))
            }
        },
    };
    let sort_keys = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let _ensure_ascii = kwargs.get::<Option<bool>>("ensure_ascii")?;
    kwargs.assert_all_used()?;

    let mut json_val = serde_json::to_value(value).map_err(|err| {
        minijinja::Error::new(ErrorKind::InvalidOperation, "cannot serialize to JSON")
            .with_source(err)
    })?;
    if sort_keys {
        json_val = sort_json_keys(json_val);
    }

    let rendered = match indent_spaces {
        Some(spaces) => {
            let mut out = Vec::new();
            let indentation = " ".repeat(spaces);
            let formatter = serde_json::ser::PrettyFormatter::with_indent(indentation.as_bytes());
            let mut ser = serde_json::Serializer::with_formatter(&mut out, formatter);
            serde::Serialize::serialize(&json_val, &mut ser).map_err(|err| {
                minijinja::Error::new(ErrorKind::InvalidOperation, "cannot serialize to JSON")
                    .with_source(err)
            })?;
            String::from_utf8(out).map_err(|err| {
                minijinja::Error::new(ErrorKind::InvalidOperation, "JSON output is not UTF-8")
                    .with_source(err)
            })?
        }
        None => serde_json::to_string(&json_val).map_err(|err| {
            minijinja::Error::new(ErrorKind::InvalidOperation, "cannot serialize to JSON")
                .with_source(err)
        })?,
    };

    Ok(Value::from(rendered))
}

fn sort_json_keys(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let sorted: BTreeMap<String, serde_json::Value> = map
                .into_iter()
                .map(|(k, v)| (k, sort_json_keys(v)))
                .collect();
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(sort_json_keys).collect())
        }
        other => other,
    }
}

struct NormalizedToolCall {
    id: String,
    kind: String,
    name: String,
    arguments: serde_json::Value,
}

struct NormalizedMessage {
    role: String,
    content: Option<MessageContent>,
    name: Option<String>,
    tool_call_id: Option<String>,
    tool_calls: Option<Vec<NormalizedToolCall>>,
    reasoning: Option<String>,
}

impl NormalizedMessage {
    fn to_plain_json(&self) -> serde_json::Value {
        let mut map = serde_json::Map::new();
        map.insert(
            "role".to_owned(),
            serde_json::Value::String(self.role.clone()),
        );
        if let Some(content) = &self.content {
            map.insert("content".to_owned(), content_to_plain_json(content));
        }
        if let Some(name) = &self.name {
            map.insert("name".to_owned(), serde_json::Value::String(name.clone()));
        }
        if let Some(id) = &self.tool_call_id {
            map.insert(
                "tool_call_id".to_owned(),
                serde_json::Value::String(id.clone()),
            );
        }
        if let Some(reasoning) = &self.reasoning {
            map.insert(
                "reasoning".to_owned(),
                serde_json::Value::String(reasoning.clone()),
            );
        }
        if let Some(tool_calls) = &self.tool_calls {
            let arr = tool_calls
                .iter()
                .map(|tc| {
                    serde_json::json!({
                        "id": tc.id,
                        "type": tc.kind,
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                    })
                })
                .collect();
            map.insert("tool_calls".to_owned(), serde_json::Value::Array(arr));
        }
        serde_json::Value::Object(map)
    }
}

fn content_to_plain_json(content: &MessageContent) -> serde_json::Value {
    match content {
        MessageContent::Text(s) => serde_json::Value::String(s.clone()),
        MessageContent::Parts(parts) => serde_json::Value::Array(
            parts
                .iter()
                .map(|p| {
                    let mut m = serde_json::Map::new();
                    m.insert("type".to_owned(), serde_json::Value::String(p.kind.clone()));
                    if p.kind == "text"
                        && let Some(text) = &p.text
                    {
                        m.insert("text".to_owned(), serde_json::Value::String(text.clone()));
                    }
                    serde_json::Value::Object(m)
                })
                .collect(),
        ),
    }
}

fn tool_to_plain_json(tool: &ToolDefinition) -> serde_json::Value {
    let mut func = serde_json::Map::new();
    func.insert(
        "name".to_owned(),
        serde_json::Value::String(tool.function.name.clone()),
    );
    func.insert(
        "description".to_owned(),
        serde_json::Value::String(tool.function.description.clone().unwrap_or_default()),
    );
    if let Some(params) = &tool.function.parameters {
        func.insert("parameters".to_owned(), params.clone());
    }
    serde_json::json!({
        "type": tool.kind,
        "function": serde_json::Value::Object(func),
    })
}

fn normalize_messages(messages: &[ChatMessage]) -> Result<Vec<NormalizedMessage>, TokenizerError> {
    validate_messages_input(messages)?;

    let mut out: Vec<NormalizedMessage> = Vec::with_capacity(messages.len());
    let mut next_call_idx: usize = 0;

    // 1. Collect and merge consecutive leading system/developer messages.
    let (leading_system, idx) = collect_leading_system_message(messages);
    if let Some(sys_msg) = leading_system {
        out.push(sys_msg);
    }

    // 2. Normalize remaining messages (demote late system/developer -> user, deserialize tool_calls).
    for msg in &messages[idx..] {
        out.push(normalize_single_message(msg, &mut next_call_idx)?);
    }

    // 3. Reorder consecutive `role == "tool"` runs to match the preceding assistant's `tool_calls`.
    reorder_tool_response_runs(&mut out, &mut next_call_idx);

    Ok(out)
}

fn validate_messages_input(messages: &[ChatMessage]) -> Result<(), TokenizerError> {
    for msg in messages {
        validate_role(&msg.role)?;
        if msg.role != "assistant" && msg.tool_calls.as_deref().is_some_and(|tc| !tc.is_empty()) {
            let role = &msg.role;
            return Err(TokenizerError::BadRequest(format!(
                "tool_calls is not supported for role '{role}'"
            )));
        }
        validate_content_parts(&msg.role, msg.content.as_ref())?;
    }
    Ok(())
}

fn validate_content_parts(
    role: &str,
    content: Option<&MessageContent>,
) -> Result<(), TokenizerError> {
    let Some(MessageContent::Parts(parts)) = content else {
        return Ok(());
    };
    for part in parts {
        match part.kind.as_str() {
            "text" => {}
            "image_url" => {
                if role != "user" && role != "tool" {
                    return Err(TokenizerError::BadRequest(format!(
                        "content part type 'image_url' is not supported for role '{role}'"
                    )));
                }
                let valid_url = part
                    .image_url
                    .as_ref()
                    .is_some_and(|img| !img.url.trim().is_empty());
                if !valid_url {
                    return Err(TokenizerError::BadRequest(
                        "content part type 'image_url' requires a non-empty image_url.url".into(),
                    ));
                }
            }
            "input_audio" => {
                if role != "user" && role != "tool" {
                    return Err(TokenizerError::BadRequest(format!(
                        "content part type 'input_audio' is not supported for role '{role}'"
                    )));
                }
                let valid_data = part
                    .input_audio
                    .as_ref()
                    .is_some_and(|audio| !audio.data.trim().is_empty());
                if !valid_data {
                    return Err(TokenizerError::BadRequest(
                        "content part type 'input_audio' requires a non-empty input_audio.data"
                            .into(),
                    ));
                }
            }
            other => {
                return Err(TokenizerError::BadRequest(format!(
                    "unsupported content part type '{other}': only 'text', 'image_url', and 'input_audio' are supported"
                )));
            }
        }
    }
    Ok(())
}

fn collect_leading_system_message(messages: &[ChatMessage]) -> (Option<NormalizedMessage>, usize) {
    let mut idx = 0;
    let mut leading_texts: Vec<String> = Vec::new();
    while idx < messages.len() && is_system_role(&messages[idx].role) {
        let text = extract_message_text(messages[idx].content.as_ref());
        if !text.trim().is_empty() {
            leading_texts.push(text.trim().to_owned());
        }
        idx += 1;
    }

    let leading = match idx {
        0 => None,
        1 => Some(NormalizedMessage {
            role: "system".to_owned(),
            content: messages[0].content.clone(),
            name: messages[0].name.clone(),
            tool_call_id: None,
            tool_calls: None,
            reasoning: None,
        }),
        _ => Some(NormalizedMessage {
            role: "system".to_owned(),
            content: Some(MessageContent::Text(leading_texts.join("\n\n"))),
            name: None,
            tool_call_id: None,
            tool_calls: None,
            reasoning: None,
        }),
    };
    (leading, idx)
}

fn normalize_single_message(
    msg: &ChatMessage,
    next_call_idx: &mut usize,
) -> Result<NormalizedMessage, TokenizerError> {
    let role = if is_system_role(&msg.role) {
        "user".to_owned()
    } else {
        msg.role.clone()
    };

    let reasoning = msg
        .reasoning
        .as_deref()
        .filter(|s| !s.is_empty())
        .or_else(|| msg.reasoning_content.as_deref().filter(|s| !s.is_empty()))
        .map(str::to_owned);

    let tool_calls = match &msg.tool_calls {
        Some(calls) if !calls.is_empty() => Some(normalize_tool_calls(calls, next_call_idx)?),
        _ => None,
    };

    Ok(NormalizedMessage {
        role,
        content: msg.content.clone(),
        name: msg.name.clone(),
        tool_call_id: msg.tool_call_id.clone(),
        tool_calls,
        reasoning,
    })
}

fn normalize_tool_calls(
    calls: &[ChatToolCall],
    next_call_idx: &mut usize,
) -> Result<Vec<NormalizedToolCall>, TokenizerError> {
    let explicit_ids: HashSet<&str> = calls
        .iter()
        .filter_map(|tc| tc.id.as_deref().filter(|id| !id.is_empty()))
        .collect();
    let mut normalized_calls = Vec::with_capacity(calls.len());
    for tc in calls {
        let id = match tc.id.as_deref() {
            Some(id) if !id.is_empty() => id.to_owned(),
            _ => allocate_synthetic_call_id(next_call_idx, &explicit_ids),
        };
        let arguments = deserialize_tool_arguments(&tc.function.arguments)?;
        normalized_calls.push(NormalizedToolCall {
            id,
            kind: tc.kind.clone(),
            name: tc.function.name.clone(),
            arguments,
        });
    }
    Ok(normalized_calls)
}

fn reorder_tool_response_runs(out: &mut [NormalizedMessage], next_call_idx: &mut usize) {
    let mut i = 0;
    while i < out.len() {
        let is_assistant_with_calls = out[i].role == "assistant" && out[i].tool_calls.is_some();
        if !is_assistant_with_calls {
            i += 1;
            continue;
        }
        let run_start = i + 1;
        let mut run_end = run_start;
        while run_end < out.len() && out[run_end].role == "tool" {
            run_end += 1;
        }
        if run_end > run_start {
            let (head, tail) = out.split_at_mut(run_start);
            let calls = head[i]
                .tool_calls
                .as_deref()
                .expect("checked assistant tool_calls");
            assign_and_sort_tool_run(&mut tail[..run_end - run_start], calls, next_call_idx);
        }
        i = run_end;
    }
}

fn assign_and_sort_tool_run(
    run: &mut [NormalizedMessage],
    calls: &[NormalizedToolCall],
    next_call_idx: &mut usize,
) {
    let order: HashMap<&str, usize> = calls
        .iter()
        .enumerate()
        .map(|(pos, tc)| (tc.id.as_str(), pos))
        .collect();
    let mut used_ids: HashSet<String> = calls.iter().map(|tc| tc.id.clone()).collect();
    for tool_msg in run.iter() {
        if let Some(id) = tool_msg.tool_call_id.as_deref().filter(|s| !s.is_empty()) {
            used_ids.insert(id.to_owned());
        }
    }
    for (offset, tool_msg) in run.iter_mut().enumerate() {
        if tool_msg.tool_call_id.as_deref().is_none_or(str::is_empty) {
            let id = calls.get(offset).map_or_else(
                || allocate_unique_call_id(next_call_idx, &mut used_ids),
                |tc| tc.id.clone(),
            );
            tool_msg.tool_call_id = Some(id);
        }
    }
    run.sort_by_key(|m| {
        m.tool_call_id
            .as_deref()
            .and_then(|id| order.get(id).copied())
            .unwrap_or(usize::MAX)
    });
}

fn allocate_unique_call_id(next_call_idx: &mut usize, used_ids: &mut HashSet<String>) -> String {
    loop {
        let candidate = format!("call_{}", *next_call_idx);
        *next_call_idx += 1;
        if used_ids.insert(candidate.clone()) {
            return candidate;
        }
    }
}

fn validate_role(role: &str) -> Result<(), TokenizerError> {
    match role {
        "system" | "developer" | "user" | "assistant" | "tool" => Ok(()),
        _ => Err(TokenizerError::BadRequest(format!(
            "unsupported message role: '{role}'"
        ))),
    }
}

fn allocate_synthetic_call_id(next_call_idx: &mut usize, explicit_ids: &HashSet<&str>) -> String {
    loop {
        let candidate = format!("call_{}", *next_call_idx);
        *next_call_idx += 1;
        if !explicit_ids.contains(candidate.as_str()) {
            return candidate;
        }
    }
}

fn is_system_role(role: &str) -> bool {
    role == "system" || role == "developer"
}

fn extract_message_text(content: Option<&MessageContent>) -> String {
    match content {
        None => String::new(),
        Some(MessageContent::Text(s)) => s.clone(),
        Some(MessageContent::Parts(parts)) => parts
            .iter()
            .filter_map(|p| p.text.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" "),
    }
}

fn deserialize_tool_arguments(
    raw: &serde_json::Value,
) -> Result<serde_json::Value, TokenizerError> {
    match raw {
        serde_json::Value::Object(_) | serde_json::Value::Null => Ok(raw.clone()),
        serde_json::Value::String(s) => {
            let parsed: serde_json::Value = serde_json::from_str(s).map_err(|err| {
                TokenizerError::BadRequest(format!(
                    "tool_calls[].function.arguments is not valid JSON: {err}"
                ))
            })?;
            if !parsed.is_object() {
                return Err(TokenizerError::BadRequest(
                    "tool_calls[].function.arguments must decode to a JSON object".into(),
                ));
            }
            Ok(parsed)
        }
        _ => Err(TokenizerError::BadRequest(
            "tool_calls[].function.arguments must be a JSON object or JSON-encoded object string"
                .into(),
        )),
    }
}

struct SentinelTable {
    prefix: String,
    slots: Vec<String>,
}

impl SentinelTable {
    fn new(prefix: String) -> Self {
        Self {
            prefix,
            slots: Vec::new(),
        }
    }

    fn insert(&mut self, text: String) -> String {
        if text.is_empty() {
            return String::new();
        }
        let idx = self.slots.len();
        self.slots.push(text);
        format!("{}{idx:08}\0", self.prefix)
    }
}

fn pick_non_colliding_prefix(
    template_source: &str,
    messages: &[NormalizedMessage],
    tools: Option<&[ToolDefinition]>,
) -> String {
    loop {
        let raw = NONCE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nonce = splitmix64(raw ^ 0x9E37_79B9_7F4A_7C15);
        let prefix = format!("\0WARP_SEG_{nonce:016X}_");
        if !prefix_appears_anywhere(&prefix, template_source, messages, tools) {
            return prefix;
        }
    }
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn prefix_appears_anywhere(
    prefix: &str,
    template_source: &str,
    messages: &[NormalizedMessage],
    tools: Option<&[ToolDefinition]>,
) -> bool {
    template_source.contains(prefix)
        || messages.iter().any(|m| message_contains_prefix(m, prefix))
        || tools.is_some_and(|ts| ts.iter().any(|t| tool_contains_prefix(t, prefix)))
}

fn message_contains_prefix(msg: &NormalizedMessage, prefix: &str) -> bool {
    msg.role.contains(prefix)
        || msg.name.as_deref().is_some_and(|s| s.contains(prefix))
        || msg
            .tool_call_id
            .as_deref()
            .is_some_and(|s| s.contains(prefix))
        || msg
            .content
            .as_ref()
            .is_some_and(|c| content_contains_prefix(c, prefix))
        || msg.reasoning.as_deref().is_some_and(|s| s.contains(prefix))
        || msg
            .tool_calls
            .as_deref()
            .is_some_and(|calls| calls.iter().any(|tc| tool_call_contains_prefix(tc, prefix)))
}

fn content_contains_prefix(content: &MessageContent, prefix: &str) -> bool {
    match content {
        MessageContent::Text(s) => s.contains(prefix),
        MessageContent::Parts(parts) => parts.iter().any(|p| {
            p.kind.contains(prefix) || p.text.as_deref().is_some_and(|t| t.contains(prefix))
        }),
    }
}

fn tool_call_contains_prefix(tc: &NormalizedToolCall, prefix: &str) -> bool {
    tc.id.contains(prefix)
        || tc.kind.contains(prefix)
        || tc.name.contains(prefix)
        || json_contains_prefix(&tc.arguments, prefix)
}

fn tool_contains_prefix(tool: &ToolDefinition, prefix: &str) -> bool {
    tool.kind.contains(prefix)
        || tool.function.name.contains(prefix)
        || tool
            .function
            .description
            .as_deref()
            .is_some_and(|s| s.contains(prefix))
        || tool
            .function
            .parameters
            .as_ref()
            .is_some_and(|v| json_contains_prefix(v, prefix))
}

fn json_contains_prefix(value: &serde_json::Value, prefix: &str) -> bool {
    match value {
        serde_json::Value::String(s) => s.contains(prefix),
        serde_json::Value::Array(arr) => arr.iter().any(|v| json_contains_prefix(v, prefix)),
        serde_json::Value::Object(map) => map
            .iter()
            .any(|(k, v)| k.contains(prefix) || json_contains_prefix(v, prefix)),
        _ => false,
    }
}

fn strip_thinking(text: &str) -> String {
    let mut out = String::new();
    for part in text.split("<channel|>") {
        if let Some((before, _)) = part.split_once("<|channel>") {
            out.push_str(before);
        } else {
            out.push_str(part);
        }
    }
    out.trim().to_owned()
}

fn build_template_content_part(
    role: &str,
    part: &ContentPart,
    subst: &mut SentinelTable,
    image_urls: &mut Vec<String>,
    audio_inputs: &mut Vec<InputAudioPart>,
) -> serde_json::Value {
    let mut pmap = serde_json::Map::new();
    pmap.insert(
        "type".to_owned(),
        serde_json::Value::String(part.kind.clone()),
    );
    match part.kind.as_str() {
        "image_url" => {
            if let Some(image_url) = &part.image_url {
                image_urls.push(image_url.url.clone());
            }
        }
        "input_audio" => {
            if let Some(input_audio) = &part.input_audio {
                audio_inputs.push(input_audio.clone());
            }
        }
        _ => {
            if let Some(text) = &part.text {
                let prepared = prepare_content_text(role, text);
                pmap.insert(
                    "text".to_owned(),
                    serde_json::Value::String(subst.insert(prepared)),
                );
            }
        }
    }
    serde_json::Value::Object(pmap)
}

fn build_template_messages(
    messages: &[NormalizedMessage],
    subst: &mut SentinelTable,
    image_urls: &mut Vec<String>,
    audio_inputs: &mut Vec<InputAudioPart>,
) -> Vec<serde_json::Value> {
    messages
        .iter()
        .map(|msg| {
            let mut map = serde_json::Map::new();
            map.insert(
                "role".to_owned(),
                serde_json::Value::String(msg.role.clone()),
            );

            if let Some(content) = &msg.content {
                let masked = match content {
                    MessageContent::Text(s) => {
                        let prepared = prepare_content_text(&msg.role, s);
                        serde_json::Value::String(subst.insert(prepared))
                    }
                    MessageContent::Parts(parts) => serde_json::Value::Array(
                        parts
                            .iter()
                            .map(|part| {
                                build_template_content_part(
                                    &msg.role,
                                    part,
                                    subst,
                                    image_urls,
                                    audio_inputs,
                                )
                            })
                            .collect(),
                    ),
                };
                map.insert("content".to_owned(), masked);
            }

            if let Some(name) = &msg.name {
                map.insert(
                    "name".to_owned(),
                    serde_json::Value::String(subst.insert(name.clone())),
                );
            }
            if let Some(id) = &msg.tool_call_id {
                map.insert(
                    "tool_call_id".to_owned(),
                    serde_json::Value::String(id.clone()),
                );
            }
            if let Some(reasoning) = &msg.reasoning {
                map.insert(
                    "reasoning".to_owned(),
                    serde_json::Value::String(subst.insert(reasoning.clone())),
                );
            }
            if let Some(calls) = &msg.tool_calls {
                let arr = calls
                    .iter()
                    .map(|tc| {
                        serde_json::json!({
                            "id": tc.id,
                            "type": tc.kind,
                            "function": {
                                "name": subst.insert(tc.name.clone()),
                                "arguments": mask_json_string_leaves(&tc.arguments, subst),
                            }
                        })
                    })
                    .collect();
                map.insert("tool_calls".to_owned(), serde_json::Value::Array(arr));
            }
            serde_json::Value::Object(map)
        })
        .collect()
}

fn prepare_content_text(role: &str, text: &str) -> String {
    match role {
        "system" | "user" => text.trim().to_owned(),
        "assistant" => strip_thinking(text),
        _ => text.to_owned(),
    }
}

fn dictsort_cmp(a: &str, b: &str) -> CmpOrdering {
    a.to_ascii_lowercase()
        .cmp(&b.to_ascii_lowercase())
        .then_with(|| a.cmp(b))
}

fn mask_json_string_leaves(
    value: &serde_json::Value,
    subst: &mut SentinelTable,
) -> serde_json::Value {
    match value {
        serde_json::Value::String(s) => serde_json::Value::String(subst.insert(s.clone())),
        serde_json::Value::Array(arr) => serde_json::Value::Array(
            arr.iter()
                .map(|item| mask_json_string_leaves(item, subst))
                .collect(),
        ),
        serde_json::Value::Object(map) => {
            let mut entries: Vec<(&String, &serde_json::Value)> = map.iter().collect();
            entries.sort_by(|(a, _), (b, _)| dictsort_cmp(a, b));
            let mut out = serde_json::Map::with_capacity(entries.len());
            for (k, v) in entries {
                let masked_k = subst.insert(k.clone());
                let masked_v = mask_json_string_leaves(v, subst);
                out.insert(masked_k, masked_v);
            }
            serde_json::Value::Object(out)
        }
        other => other.clone(),
    }
}

fn build_template_tools(
    tools: &[ToolDefinition],
    subst: &mut SentinelTable,
) -> Result<Vec<serde_json::Value>, TokenizerError> {
    let mut out = Vec::with_capacity(tools.len());
    for tool in tools {
        let mut func = serde_json::Map::new();
        func.insert(
            "name".to_owned(),
            serde_json::Value::String(subst.insert(tool.function.name.clone())),
        );
        let desc = tool
            .function
            .description
            .as_deref()
            .map(|s| subst.insert(s.to_owned()))
            .unwrap_or_default();
        func.insert("description".to_owned(), serde_json::Value::String(desc));
        if let Some(params) = &tool.function.parameters {
            func.insert(
                "parameters".to_owned(),
                mask_schema_untrusted_strings(params, subst)?,
            );
        }
        out.push(serde_json::json!({
            "type": tool.kind,
            "function": serde_json::Value::Object(func),
        }));
    }
    Ok(out)
}

fn validate_tool_schemas(tools: &[ToolDefinition]) -> Result<(), TokenizerError> {
    for tool in tools {
        if let Some(params) = &tool.function.parameters {
            validate_schema_types_recursive(params)?;
        }
    }
    Ok(())
}

fn validate_schema_types_recursive(value: &serde_json::Value) -> Result<(), TokenizerError> {
    let Some(map) = value.as_object() else {
        return Ok(());
    };
    let is_inline_object_props = is_inline_object_properties_schema(map);
    for (k, v) in map {
        match k.as_str() {
            "type" => validate_schema_type_value(v)?,
            "properties" => {
                if let Some(props) = v.as_object() {
                    for pv in props.values() {
                        validate_schema_types_recursive(pv)?;
                    }
                }
            }
            "items" => validate_schema_types_recursive(v)?,
            "description" | "enum" | "required" | "nullable" => {}
            _ if is_inline_object_props && v.is_object() => {
                validate_schema_types_recursive(v)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn is_inline_object_properties_schema(map: &serde_json::Map<String, serde_json::Value>) -> bool {
    map.get("type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|ty| ty.eq_ignore_ascii_case("object"))
        && !map.contains_key("properties")
}

fn is_valid_schema_type(ty: &str) -> bool {
    const VALID_TYPES: [&str; 7] = [
        "string", "number", "integer", "boolean", "object", "array", "null",
    ];
    VALID_TYPES
        .iter()
        .any(|allowed| ty.eq_ignore_ascii_case(allowed))
}

fn validate_schema_type_value(value: &serde_json::Value) -> Result<(), TokenizerError> {
    match value {
        serde_json::Value::String(ty) if is_valid_schema_type(ty) => Ok(()),
        serde_json::Value::String(ty) => Err(TokenizerError::BadRequest(format!(
            "unsupported JSON Schema type in tool parameters: '{ty}'"
        ))),
        serde_json::Value::Array(items) if !items.is_empty() => {
            for item in items {
                match item.as_str() {
                    Some(ty) if is_valid_schema_type(ty) => {}
                    Some(ty) => {
                        return Err(TokenizerError::BadRequest(format!(
                            "unsupported JSON Schema type in tool parameters: '{ty}'"
                        )));
                    }
                    None => {
                        return Err(TokenizerError::BadRequest(
                            "tool parameter schema 'type' array entries must be strings".into(),
                        ));
                    }
                }
            }
            Ok(())
        }
        _ => Err(TokenizerError::BadRequest(
            "tool parameter schema 'type' must be a JSON Schema type string or non-empty array of type strings".into(),
        )),
    }
}

fn mask_schema_untrusted_strings(
    value: &serde_json::Value,
    subst: &mut SentinelTable,
) -> Result<serde_json::Value, TokenizerError> {
    let Some(map) = value.as_object() else {
        return Ok(mask_json_string_leaves(value, subst));
    };
    let is_inline_object_props = is_inline_object_properties_schema(map);
    let mut entries: Vec<(&String, &serde_json::Value)> = map.iter().collect();
    entries.sort_by(|(a, _), (b, _)| dictsort_cmp(a, b));

    let mut out = serde_json::Map::with_capacity(entries.len());
    for (k, v) in entries {
        match k.as_str() {
            "type" => {
                validate_schema_type_value(v)?;
                out.insert(k.clone(), v.clone());
            }
            "description" => {
                let masked = match v.as_str() {
                    Some(s) => serde_json::Value::String(subst.insert(s.to_owned())),
                    None => mask_json_string_leaves(v, subst),
                };
                out.insert(k.clone(), masked);
            }
            "enum" | "required" => {
                out.insert(k.clone(), mask_json_string_leaves(v, subst));
            }
            "nullable" => {
                let masked = if v.is_boolean() {
                    v.clone()
                } else {
                    mask_json_string_leaves(v, subst)
                };
                out.insert(k.clone(), masked);
            }
            "properties" => {
                let masked = match v.as_object() {
                    Some(props) => {
                        let mut prop_entries: Vec<(&String, &serde_json::Value)> =
                            props.iter().collect();
                        prop_entries.sort_by(|(a, _), (b, _)| dictsort_cmp(a, b));
                        let mut props_out = serde_json::Map::with_capacity(prop_entries.len());
                        for (pk, pv) in prop_entries {
                            let masked_pk = subst.insert(pk.clone());
                            let masked_pv = mask_schema_untrusted_strings(pv, subst)?;
                            props_out.insert(masked_pk, masked_pv);
                        }
                        serde_json::Value::Object(props_out)
                    }
                    None => mask_json_string_leaves(v, subst),
                };
                out.insert(k.clone(), masked);
            }
            "items" => {
                let masked = mask_schema_untrusted_strings(v, subst)?;
                out.insert(k.clone(), masked);
            }
            _ => {
                let masked_k = subst.insert(k.clone());
                let masked_v = if is_inline_object_props && v.is_object() {
                    mask_schema_untrusted_strings(v, subst)?
                } else {
                    mask_json_string_leaves(v, subst)
                };
                out.insert(masked_k, masked_v);
            }
        }
    }
    Ok(serde_json::Value::Object(out))
}

fn split_on_sentinels(
    rendered: &str,
    subst: &SentinelTable,
) -> Result<Vec<PromptSegment>, TokenizerError> {
    let mut segments: Vec<PromptSegment> = Vec::new();
    let mut cursor = 0usize;

    while let Some(rel_pos) = rendered[cursor..].find(&subst.prefix) {
        let start = cursor + rel_pos;
        if start > cursor {
            push_control(&mut segments, &rendered[cursor..start]);
        }

        let after_prefix = start + subst.prefix.len();
        let end_rel = rendered[after_prefix..].find('\0').ok_or_else(|| {
            TokenizerError::TemplateRender("corrupted segment sentinel in rendered prompt".into())
        })?;
        let idx_str = &rendered[after_prefix..after_prefix + end_rel];
        let idx: usize = idx_str.parse().map_err(|_| {
            TokenizerError::TemplateRender(format!("invalid segment sentinel index: {idx_str}"))
        })?;
        let user_text = subst.slots.get(idx).ok_or_else(|| {
            TokenizerError::TemplateRender(format!("out-of-range segment sentinel index: {idx}"))
        })?;
        push_user_text(&mut segments, user_text);

        cursor = after_prefix + end_rel + 1;
    }

    if cursor < rendered.len() {
        push_control(&mut segments, &rendered[cursor..]);
    }

    Ok(segments)
}

#[derive(Clone, Copy)]
enum MediaMarkerKind {
    Image,
    Audio,
}

fn find_next_media_marker(text: &str) -> Option<(usize, MediaMarkerKind)> {
    match (text.find(IMAGE_MARKER), text.find(AUDIO_MARKER)) {
        (Some(img_pos), Some(aud_pos)) => {
            if img_pos <= aud_pos {
                Some((img_pos, MediaMarkerKind::Image))
            } else {
                Some((aud_pos, MediaMarkerKind::Audio))
            }
        }
        (Some(img_pos), None) => Some((img_pos, MediaMarkerKind::Image)),
        (None, Some(aud_pos)) => Some((aud_pos, MediaMarkerKind::Audio)),
        (None, None) => None,
    }
}

fn expand_control_media_slots(
    raw_segments: Vec<PromptSegment>,
    expected_images: usize,
    expected_audios: usize,
) -> Result<Vec<PromptSegment>, TokenizerError> {
    let mut out = Vec::with_capacity(raw_segments.len());
    let mut next_image_idx = 0usize;
    let mut next_audio_idx = 0usize;

    for seg in raw_segments {
        match seg {
            PromptSegment::Control(text) => {
                let mut rest = text.as_str();
                while let Some((pos, kind)) = find_next_media_marker(rest) {
                    if pos > 0 {
                        push_control(&mut out, &rest[..pos]);
                    }
                    match kind {
                        MediaMarkerKind::Image => {
                            if next_image_idx >= expected_images {
                                return Err(TokenizerError::TemplateRender(format!(
                                    "chat template emitted more image markers than structured image_url parts ({expected_images})"
                                )));
                            }
                            out.push(PromptSegment::ImageSlot(next_image_idx));
                            next_image_idx += 1;
                            rest = &rest[pos + IMAGE_MARKER.len()..];
                        }
                        MediaMarkerKind::Audio => {
                            if next_audio_idx >= expected_audios {
                                return Err(TokenizerError::TemplateRender(format!(
                                    "chat template emitted more audio markers than structured input_audio parts ({expected_audios})"
                                )));
                            }
                            out.push(PromptSegment::AudioSlot(next_audio_idx));
                            next_audio_idx += 1;
                            rest = &rest[pos + AUDIO_MARKER.len()..];
                        }
                    }
                }
                if !rest.is_empty() {
                    push_control(&mut out, rest);
                }
            }
            PromptSegment::UserText(text) => push_user_text(&mut out, &text),
            PromptSegment::ImageSlot(idx) => out.push(PromptSegment::ImageSlot(idx)),
            PromptSegment::AudioSlot(idx) => out.push(PromptSegment::AudioSlot(idx)),
        }
    }

    if next_image_idx != expected_images {
        return Err(TokenizerError::BadRequest(format!(
            "structured image_url count ({expected_images}) does not match template image slots ({next_image_idx})"
        )));
    }
    if next_audio_idx != expected_audios {
        return Err(TokenizerError::BadRequest(format!(
            "structured input_audio count ({expected_audios}) does not match template audio slots ({next_audio_idx})"
        )));
    }

    Ok(out)
}

fn push_control(segments: &mut Vec<PromptSegment>, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(PromptSegment::Control(prev)) = segments.last_mut() {
        prev.push_str(text);
    } else {
        segments.push(PromptSegment::Control(text.to_owned()));
    }
}

fn push_user_text(segments: &mut Vec<PromptSegment>, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(PromptSegment::UserText(prev)) = segments.last_mut() {
        prev.push_str(text);
    } else {
        segments.push(PromptSegment::UserText(text.to_owned()));
    }
}
