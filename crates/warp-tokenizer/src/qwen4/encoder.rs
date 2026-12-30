//! Faithful Rust port of Qwen4's Python chat protocol (`encoding_qwen4.py`).
//!
//! Renders OpenAI-compatible [`ChatMessage`]s and optional [`ToolDefinition`]s directly into
//! [`PromptSegment`]s (`Control` vs. `UserText` vs. `ImageSlot`) so user/tool data never injects
//! control tokens, tool results are stably reordered before image extraction, and tool JSON uses
//! exact Python `json.dumps(..., ensure_ascii=False)` separators (`", "` / `": "`).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::chat::{
    ChatMessage, ChatToolCall, ContentPart, MessageContent, PromptSegment, RenderedPrompt,
    ToolDefinition,
};
use crate::error::TokenizerError;
use crate::qwen4::tokenizer::TOKEN_THINK_OPEN;

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

const TOOLS_PROSE_PREFIX: &str = "# Tools\n\n\
You may call one or more functions to assist with the user query.\n\n\
You are provided with function signatures within <tools></tools> XML tags:\n\
<tools>\n";

const TOOLS_PROSE_SUFFIX: &str =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n";

const TOOLS_FORMAT_EXAMPLE: &str = "<function={function-name}>\n\
<parameter={parameter-name}>\n\
{parameter-value}\n\
</parameter>\n\
</function>\n";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Qwen4ReasoningEffort {
    Off,
    Low,
    High,
    Xhigh,
}

impl Qwen4ReasoningEffort {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        }
    }

    pub const fn system_instruction(self) -> &'static str {
        match self {
            Self::Off => "Reasoning effort is set to off.",
            Self::Low => "Reasoning effort is set to low.",
            Self::High => "Reasoning effort is set to high.",
            Self::Xhigh => "Reasoning effort is set to xhigh.",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, TokenizerError> {
        match raw {
            "off" => Ok(Self::Off),
            "low" => Ok(Self::Low),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::Xhigh),
            _ => Err(TokenizerError::BadRequest(format!(
                "unsupported reasoning_effort value: '{raw}', expected one of ('xhigh', 'high', 'low', 'off')"
            ))),
        }
    }
}

impl FromStr for Qwen4ReasoningEffort {
    type Err = TokenizerError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4RenderOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<Qwen4ReasoningEffort>,
    pub preserve_thinking: bool,
}

impl Default for Qwen4RenderOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
        }
    }
}

pub fn prompt_tokens_open_thought(tokens: &[i32]) -> bool {
    tokens.last() == Some(&TOKEN_THINK_OPEN)
}

/// Custom `serde_json` formatter matching Python's default `json.dumps(..., ensure_ascii=False)`
/// separators (`", "` and `": "`) while preserving JSON object key insertion order.
struct PythonJsonFormatter;

impl serde_json::ser::Formatter for PythonJsonFormatter {
    #[inline]
    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    #[inline]
    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    #[inline]
    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }
}

fn to_python_json_string(value: &serde_json::Value) -> Result<String, TokenizerError> {
    let mut buf = Vec::with_capacity(128);
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, PythonJsonFormatter);
    Serialize::serialize(value, &mut ser).map_err(|err| {
        TokenizerError::TemplateRender(format!("failed to serialize JSON value: {err}"))
    })?;
    String::from_utf8(buf).map_err(|err| {
        TokenizerError::TemplateRender(format!("serialized JSON is not valid UTF-8: {err}"))
    })
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Qwen4ChatEncoder;

impl Qwen4ChatEncoder {
    pub const fn new() -> Self {
        Self
    }

    /// Exact port of `Qwen4ChatEncoder.normalize_thinking_controls` (`THINKING_MAPPING`).
    pub fn normalize_thinking_controls(
        enable_thinking: Option<bool>,
        reasoning_effort: Option<Qwen4ReasoningEffort>,
    ) -> Result<Qwen4ReasoningEffort, TokenizerError> {
        match (enable_thinking, reasoning_effort) {
            (None, None) | (Some(true), None) => Ok(Qwen4ReasoningEffort::High),
            (None, Some(effort)) => Ok(effort),
            (Some(false), None | Some(Qwen4ReasoningEffort::Off)) => Ok(Qwen4ReasoningEffort::Off),
            (
                Some(true),
                Some(
                    effort @ (Qwen4ReasoningEffort::Low
                    | Qwen4ReasoningEffort::High
                    | Qwen4ReasoningEffort::Xhigh),
                ),
            ) => Ok(effort),
            (Some(false), Some(effort)) => Err(TokenizerError::BadRequest(format!(
                "conflict thinking settings: enable_thinking=false reasoning_effort='{}'",
                effort.as_str()
            ))),
            (Some(true), Some(Qwen4ReasoningEffort::Off)) => Err(TokenizerError::BadRequest(
                "conflict thinking settings: enable_thinking=true reasoning_effort='off'".into(),
            )),
        }
    }

    /// Exact port of `Qwen4ChatEncoder.normalize_messages`:
    /// - `"developer" -> "system"`, validating role is one of `("system", "user", "assistant", "tool")`.
    /// - `"reasoning" -> "reasoning_content"` when `reasoning_content` is absent.
    /// - When `preserve_thinking == false`, clears `reasoning_content` on assistant messages
    ///   strictly before the last `"user"` turn (if any `"user"` turn exists).
    /// - Stably reorders consecutive `"tool"` message runs by the preceding assistant's
    ///   `tool_calls[].id` 1-based position (leaving an entire run untouched if ANY tool message
    ///   in the run cannot be matched; non-assistant/non-tool turns do not clear `id_index`).
    pub fn normalize_messages(
        messages: &[ChatMessage],
        preserve_thinking: bool,
    ) -> Result<Vec<ChatMessage>, TokenizerError> {
        let mut msgs = Vec::with_capacity(messages.len());
        for raw in messages {
            let mut m = raw.clone();
            if m.role == "developer" {
                m.role = "system".to_owned();
            }
            if !matches!(m.role.as_str(), "system" | "user" | "assistant" | "tool") {
                return Err(TokenizerError::BadRequest(format!(
                    "unsupported message role: '{}', expected ('system', 'user', 'assistant', 'tool')",
                    m.role
                )));
            }
            if m.reasoning_content.is_none() && m.reasoning.is_some() {
                m.reasoning_content = m.reasoning.take();
            }
            msgs.push(m);
        }

        if !preserve_thinking && let Some(last_user) = msgs.iter().rposition(|m| m.role == "user") {
            for msg in msgs.iter_mut().take(last_user) {
                if msg.role == "assistant" {
                    msg.reasoning_content = None;
                }
            }
        }

        Ok(reorder_tool_results(msgs))
    }

    /// Normalizes messages (including `_reorder_tool_results`) and extracts all image URLs in the
    /// exact reading order used by [`Self::render`], matching `processing_qwen4.py:648`.
    pub fn normalize_and_extract_image_urls(
        messages: &[ChatMessage],
        preserve_thinking: bool,
    ) -> Result<(Vec<ChatMessage>, Vec<String>), TokenizerError> {
        let normalized = Self::normalize_messages(messages, preserve_thinking)?;
        let image_urls = extract_image_urls(&normalized)?;
        Ok((normalized, image_urls))
    }

    /// Renders OpenAI-compatible `messages` + optional `tools` into segmented prompt chunks.
    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        options: Qwen4RenderOptions,
    ) -> Result<RenderedPrompt, TokenizerError> {
        let effective_effort =
            Self::normalize_thinking_controls(options.enable_thinking, options.reasoning_effort)?;
        let (mut msgs, image_urls) =
            Self::normalize_and_extract_image_urls(messages, options.preserve_thinking)?;
        let tools_slice = tools.filter(|t| !t.is_empty());

        // Always insert leading system turn at index 0 with reasoning effort instruction, so
        // `# Tools` always attaches to index 0 after "\n\n", leaving caller system turns at >= 1.
        msgs.insert(
            0,
            ChatMessage::system(effective_effort.system_instruction()),
        );

        let tools_target = tools_slice.map(|_| 0usize);
        let mut segments: Vec<PromptSegment> = Vec::with_capacity(msgs.len() * 4 + 4);
        let mut next_image_idx = 0usize;

        for (idx, msg) in msgs.iter().enumerate() {
            match msg.role.as_str() {
                "system" => {
                    let attach_tools = if tools_target == Some(idx) {
                        tools_slice
                    } else {
                        None
                    };
                    render_system(&mut segments, msg, attach_tools, &mut next_image_idx)?;
                }
                "user" => render_user(&mut segments, msg, &mut next_image_idx)?,
                "assistant" => render_assistant(&mut segments, msg, &mut next_image_idx)?,
                "tool" => render_tool(&mut segments, msg, &mut next_image_idx)?,
                other => {
                    return Err(TokenizerError::BadRequest(format!(
                        "unsupported message role: '{other}', expected ('system', 'user', 'assistant', 'tool')"
                    )));
                }
            }
        }

        if options.add_generation_prompt {
            push_control(&mut segments, format!("{IM_START}assistant\n"));
            push_control(&mut segments, THINK_OPEN.to_owned());
            if effective_effort == Qwen4ReasoningEffort::Off {
                push_control(&mut segments, THINK_CLOSE.to_owned());
            }
        }

        debug_assert_eq!(next_image_idx, image_urls.len());
        let prompt_opens_thought =
            options.add_generation_prompt && effective_effort != Qwen4ReasoningEffort::Off;

        Ok(RenderedPrompt {
            segments,
            prompt_opens_thought,
            image_urls,
            audio_inputs: Vec::new(),
        })
    }
}

fn push_control(segments: &mut Vec<PromptSegment>, text: String) {
    if !text.is_empty() {
        segments.push(PromptSegment::Control(text));
    }
}

fn push_data(segments: &mut Vec<PromptSegment>, text: String) {
    if !text.is_empty() {
        segments.push(PromptSegment::UserText(text));
    }
}

fn extract_image_urls(messages: &[ChatMessage]) -> Result<Vec<String>, TokenizerError> {
    let mut urls = Vec::new();
    for msg in messages {
        let Some(MessageContent::Parts(parts)) = &msg.content else {
            continue;
        };
        for part in parts {
            validate_and_collect_part(part, &mut urls)?;
        }
    }
    Ok(urls)
}

fn validate_and_collect_part(
    part: &ContentPart,
    urls: &mut Vec<String>,
) -> Result<(), TokenizerError> {
    match part.kind.as_str() {
        "text" => Ok(()),
        "image_url" | "image" => {
            let url = part
                .image_url
                .as_ref()
                .map(|img| img.url.as_str())
                .filter(|u| !u.trim().is_empty())
                .ok_or_else(|| {
                    TokenizerError::BadRequest(format!(
                        "content part type '{}' requires a non-empty image_url.url",
                        part.kind
                    ))
                })?;
            urls.push(url.to_owned());
            Ok(())
        }
        other => Err(TokenizerError::BadRequest(format!(
            "unsupported content part type: '{other}'"
        ))),
    }
}

fn tool_call_id_index(tool_calls: Option<&[ChatToolCall]>) -> HashMap<String, (usize, String)> {
    let mut index = HashMap::new();
    let Some(calls) = tool_calls else {
        return index;
    };
    for (zero_pos, tc) in calls.iter().enumerate() {
        let Some(call_id) = tc.id.as_deref() else {
            continue;
        };
        index
            .entry(call_id.to_owned())
            .or_insert_with(|| (zero_pos + 1, tc.function.name.clone()));
    }
    index
}

fn reorder_tool_results(messages: Vec<ChatMessage>) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len());
    let mut id_index: HashMap<String, (usize, String)> = HashMap::new();
    let mut iter = messages.into_iter().peekable();

    while let Some(msg) = iter.next() {
        if msg.role == "assistant" {
            id_index = tool_call_id_index(msg.tool_calls.as_deref());
            out.push(msg);
            continue;
        }
        if msg.role != "tool" {
            // Non-assistant / non-tool turns intentionally do NOT clear `id_index`
            // (exact parity with `encoding_qwen4.py::_reorder_tool_results`).
            out.push(msg);
            continue;
        }

        let mut run: Vec<(usize, usize, ChatMessage, Option<String>)> = Vec::new();
        let mut unresolved = false;
        let mut push_tool = |off: usize, tm: ChatMessage| {
            let matched = tm.tool_call_id.as_deref().and_then(|cid| id_index.get(cid));
            if let Some((pos, name)) = matched {
                run.push((*pos, off, tm, Some(name.clone())));
            } else {
                unresolved = true;
                run.push((usize::MAX, off, tm, None));
            }
        };

        push_tool(0, msg);
        let mut off = 1usize;
        while iter.peek().is_some_and(|next| next.role == "tool") {
            let tm = iter.next().expect("peeked tool message");
            push_tool(off, tm);
            off += 1;
        }

        if unresolved {
            out.extend(run.into_iter().map(|(_, _, tm, _)| tm));
        } else {
            run.sort_by_key(|&(pos, orig_off, _, _)| (pos, orig_off));
            for (_, _, mut tm, name) in run {
                if let Some(resolved_name) = name
                    && tm.name.is_some()
                {
                    tm.name = Some(resolved_name);
                }
                out.push(tm);
            }
        }
    }

    out
}

fn render_content(
    segs: &mut Vec<PromptSegment>,
    content: Option<&MessageContent>,
    next_image_idx: &mut usize,
) -> Result<(), TokenizerError> {
    let Some(content) = content else {
        return Ok(());
    };
    match content {
        MessageContent::Text(s) => push_data(segs, s.clone()),
        MessageContent::Parts(parts) => {
            for part in parts {
                match part.kind.as_str() {
                    "text" => {
                        if let Some(text) = &part.text {
                            push_data(segs, text.clone());
                        }
                    }
                    "image_url" | "image" => {
                        segs.push(PromptSegment::ImageSlot(*next_image_idx));
                        *next_image_idx += 1;
                    }
                    other => {
                        return Err(TokenizerError::BadRequest(format!(
                            "unsupported content part type: '{other}'"
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

fn render_system(
    segs: &mut Vec<PromptSegment>,
    msg: &ChatMessage,
    tools: Option<&[ToolDefinition]>,
    next_image_idx: &mut usize,
) -> Result<(), TokenizerError> {
    push_control(segs, format!("{IM_START}system\n"));
    let mut content_segs = Vec::new();
    render_content(&mut content_segs, msg.content.as_ref(), next_image_idx)?;
    let has_content = !content_segs.is_empty();
    segs.extend(content_segs);
    if let Some(tools) = tools {
        if has_content {
            push_control(segs, "\n\n".to_owned());
        }
        render_tools_block(segs, tools)?;
    }
    push_control(segs, format!("{IM_END}\n"));
    Ok(())
}

fn render_user(
    segs: &mut Vec<PromptSegment>,
    msg: &ChatMessage,
    next_image_idx: &mut usize,
) -> Result<(), TokenizerError> {
    push_control(segs, format!("{IM_START}user\n"));
    render_content(segs, msg.content.as_ref(), next_image_idx)?;
    push_control(segs, format!("{IM_END}\n"));
    Ok(())
}

fn render_tool(
    segs: &mut Vec<PromptSegment>,
    msg: &ChatMessage,
    next_image_idx: &mut usize,
) -> Result<(), TokenizerError> {
    push_control(segs, format!("{IM_START}tool\n"));
    render_content(segs, msg.content.as_ref(), next_image_idx)?;
    push_control(segs, format!("\n{IM_END}\n"));
    Ok(())
}

fn render_assistant(
    segs: &mut Vec<PromptSegment>,
    msg: &ChatMessage,
    next_image_idx: &mut usize,
) -> Result<(), TokenizerError> {
    push_control(segs, format!("{IM_START}assistant\n"));

    let mut content_block = Vec::new();
    render_content(&mut content_block, msg.content.as_ref(), next_image_idx)?;

    // Canonicalize only outer data-text boundaries, stopping at the first control/media segment.
    for seg in &mut content_block {
        match seg {
            PromptSegment::UserText(text) => {
                if text.is_empty() {
                    continue;
                }
                let trimmed = text.trim_start();
                if trimmed.len() != text.len() {
                    *text = trimmed.to_owned();
                }
                if !text.is_empty() {
                    break;
                }
            }
            PromptSegment::Control(_)
            | PromptSegment::ImageSlot(_)
            | PromptSegment::AudioSlot(_) => {
                break;
            }
        }
    }
    for seg in content_block.iter_mut().rev() {
        match seg {
            PromptSegment::UserText(text) => {
                if text.is_empty() {
                    continue;
                }
                let trimmed = text.trim_end();
                if trimmed.len() != text.len() {
                    *text = trimmed.to_owned();
                }
                if !text.is_empty() {
                    break;
                }
            }
            PromptSegment::Control(_)
            | PromptSegment::ImageSlot(_)
            | PromptSegment::AudioSlot(_) => {
                break;
            }
        }
    }
    content_block.retain(|seg| !matches!(seg, PromptSegment::UserText(s) if s.is_empty()));

    let reasoning_text = msg.reasoning_content.as_deref().unwrap_or("").trim();
    push_control(segs, THINK_OPEN.to_owned());
    if !reasoning_text.is_empty() {
        push_data(segs, reasoning_text.to_owned());
    }
    push_control(segs, THINK_CLOSE.to_owned());

    segs.extend(content_block);
    if let Some(tool_calls) = &msg.tool_calls {
        for tc in tool_calls {
            render_tool_call(segs, tc)?;
        }
    }

    push_control(segs, IM_END.to_owned());
    push_control(segs, "\n".to_owned());
    Ok(())
}

fn render_tool_call(
    segs: &mut Vec<PromptSegment>,
    tc: &ChatToolCall,
) -> Result<(), TokenizerError> {
    let pairs = normalize_arguments(&tc.function.arguments)?;
    let mut body = String::with_capacity(64 + pairs.len() * 32);
    let _ = writeln!(body, "<function={}>", tc.function.name);
    for (k, v) in pairs {
        let val_text = value_as_text(&v)?;
        let _ = writeln!(body, "<parameter={k}>\n{val_text}\n</parameter>");
    }
    body.push_str("</function>\n");

    push_control(segs, format!("{TOOL_CALL_OPEN}\n"));
    push_data(segs, body);
    push_control(segs, TOOL_CALL_CLOSE.to_owned());
    Ok(())
}

fn normalize_arguments(
    arguments: &serde_json::Value,
) -> Result<Vec<(String, serde_json::Value)>, TokenizerError> {
    match arguments {
        serde_json::Value::Null => Ok(Vec::new()),
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(Vec::new());
            }
            let parsed: serde_json::Value = serde_json::from_str(trimmed).map_err(|err| {
                TokenizerError::BadRequest(format!("tool arguments not valid JSON: {err}"))
            })?;
            normalize_parsed_arguments(&parsed)
        }
        other => normalize_parsed_arguments(other),
    }
}

fn normalize_parsed_arguments(
    value: &serde_json::Value,
) -> Result<Vec<(String, serde_json::Value)>, TokenizerError> {
    match value {
        serde_json::Value::Object(map) => Ok(map
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()),
        serde_json::Value::Array(items) => {
            let mut pairs = Vec::new();
            for item in items {
                let Some(map) = item.as_object() else {
                    return Err(TokenizerError::BadRequest(
                        "list argument element must be a JSON object".into(),
                    ));
                };
                pairs.extend(map.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
            Ok(pairs)
        }
        _ => Err(TokenizerError::BadRequest(
            "unsupported tool arguments type: expected JSON object, array of objects, or JSON string".into(),
        )),
    }
}

fn value_as_text(value: &serde_json::Value) -> Result<String, TokenizerError> {
    match value {
        serde_json::Value::String(s) => Ok(s.clone()),
        other => to_python_json_string(other),
    }
}

fn render_tools_block(
    segs: &mut Vec<PromptSegment>,
    tools: &[ToolDefinition],
) -> Result<(), TokenizerError> {
    push_control(segs, TOOLS_PROSE_PREFIX.to_owned());
    for tool in tools {
        let tool_json = serialize_tool_definition(tool)?;
        push_data(segs, tool_json);
        push_control(segs, "\n".to_owned());
    }
    push_control(segs, TOOLS_PROSE_SUFFIX.to_owned());
    push_control(segs, format!("{TOOL_CALL_OPEN}\n"));
    push_data(segs, TOOLS_FORMAT_EXAMPLE.to_owned());
    push_control(segs, TOOL_CALL_CLOSE.to_owned());
    Ok(())
}

fn serialize_tool_definition(tool: &ToolDefinition) -> Result<String, TokenizerError> {
    let mut func = serde_json::Map::new();
    func.insert(
        "name".to_owned(),
        serde_json::Value::String(tool.function.name.clone()),
    );
    if let Some(desc) = &tool.function.description {
        func.insert(
            "description".to_owned(),
            serde_json::Value::String(desc.clone()),
        );
    }
    if let Some(params) = &tool.function.parameters {
        func.insert("parameters".to_owned(), params.clone());
    }
    let mut root = serde_json::Map::new();
    root.insert(
        "type".to_owned(),
        serde_json::Value::String("function".to_owned()),
    );
    root.insert("function".to_owned(), serde_json::Value::Object(func));
    to_python_json_string(&serde_json::Value::Object(root))
}
