use std::collections::HashMap;

use serde::{Deserialize, Deserializer, Serialize, de};
use warp_ffi::sys;
use warp_security::ApiError;
use warp_tokenizer::qwen35::ClassifyMode;
use warp_tokenizer::{
    ChatMessage, ContentPart, MessageContent, ResponseFormat, ToolChoice, ToolDefinition,
};

pub const MAX_STOP_SEQUENCES: usize = 4;
pub const MAX_TOP_LOGPROBS: i64 = sys::WARP_MAX_TOP_LOGPROBS as i64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoiceDto {
    Auto,
    Required,
    None,
    Named(String),
}

impl ToolChoiceDto {
    #[must_use]
    pub fn to_tokenizer_choice(&self) -> ToolChoice {
        match self {
            Self::Auto => ToolChoice::Auto,
            Self::Required => ToolChoice::Required,
            Self::None => ToolChoice::None,
            Self::Named(name) => ToolChoice::Named(name.clone()),
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawToolChoice {
    Mode(String),
    Object(ToolChoiceObject),
}

#[derive(Deserialize)]
struct ToolChoiceObject {
    #[serde(rename = "type")]
    kind: String,
    function: ToolChoiceFunction,
}

#[derive(Deserialize)]
struct ToolChoiceFunction {
    name: String,
}

impl<'de> Deserialize<'de> for ToolChoiceDto {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        match RawToolChoice::deserialize(deserializer)? {
            RawToolChoice::Mode(mode) => match mode.as_str() {
                "auto" => Ok(Self::Auto),
                "required" => Ok(Self::Required),
                "none" => Ok(Self::None),
                other => Err(de::Error::custom(format!(
                    "unsupported tool_choice '{other}': expected 'auto', 'none', or 'required'"
                ))),
            },
            RawToolChoice::Object(obj) => {
                if obj.kind != "function" {
                    return Err(de::Error::custom(format!(
                        "unsupported tool_choice type '{}': expected 'function'",
                        obj.kind
                    )));
                }
                if obj.function.name.trim().is_empty() {
                    return Err(de::Error::custom(
                        "tool_choice.function.name must not be empty",
                    ));
                }
                Ok(Self::Named(obj.function.name))
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormatDto {
    Text,
    JsonObject,
    JsonSchema { json_schema: JsonSchemaFormatDto },
}

impl ResponseFormatDto {
    #[must_use]
    pub fn is_structured(&self) -> bool {
        matches!(self, Self::JsonObject | Self::JsonSchema { .. })
    }

    #[must_use]
    pub fn to_tokenizer_format(&self) -> ResponseFormat {
        match self {
            Self::Text => ResponseFormat::Text,
            Self::JsonObject => ResponseFormat::JsonObject,
            Self::JsonSchema { json_schema } => ResponseFormat::JsonSchema {
                schema: json_schema.schema.clone(),
            },
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct JsonSchemaFormatDto {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    pub schema: serde_json::Value,
    #[serde(default)]
    pub strict: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopSequences {
    Single(String),
    Multiple(Vec<String>),
}

impl StopSequences {
    #[must_use]
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::Multiple(v) => v,
        }
    }

    fn as_slice_len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Multiple(v) => v.len(),
        }
    }

    fn has_empty(&self) -> bool {
        match self {
            Self::Single(s) => s.is_empty(),
            Self::Multiple(v) => v.iter().any(String::is_empty),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffortDto {
    None,
    Off,
    Low,
    Medium,
    High,
    Xhigh,
}

impl<'de> Deserialize<'de> for ReasoningEffortDto {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        match raw.to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "off" => Ok(Self::Off),
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::Xhigh),
            _ => Err(de::Error::custom(format!(
                "unsupported reasoning_effort '{raw}': expected 'none', 'off', 'low', 'medium', 'high', or 'xhigh'"
            ))),
        }
    }
}

impl ReasoningEffortDto {
    #[must_use]
    pub const fn to_raw(self) -> sys::warp_reasoning_effort_t {
        match self {
            Self::None | Self::Off => sys::WARP_REASONING_EFFORT_NONE,
            Self::Low => sys::WARP_REASONING_EFFORT_LOW,
            Self::Medium => sys::WARP_REASONING_EFFORT_MEDIUM,
            Self::High => sys::WARP_REASONING_EFFORT_HIGH,
            Self::Xhigh => sys::WARP_REASONING_EFFORT_XHIGH,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct StreamOptionsDto {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ChatTemplateKwargsDto {
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub preserve_thinking: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    pub tool_choice: Option<ToolChoiceDto>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub response_format: Option<ResponseFormatDto>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub max_tokens: Option<i64>,
    #[serde(default)]
    pub max_completion_tokens: Option<i64>,
    #[serde(default)]
    pub n: Option<i64>,
    #[serde(default)]
    pub stop: Option<StopSequences>,
    #[serde(default)]
    pub logit_bias: Option<HashMap<String, f32>>,
    #[serde(default)]
    pub logprobs: Option<bool>,
    #[serde(default)]
    pub top_logprobs: Option<i64>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptionsDto>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<ReasoningEffortDto>,
    #[serde(default)]
    pub reasoning_budget_tokens: Option<i32>,
    #[serde(default)]
    pub answer_room: Option<i32>,
    #[serde(default)]
    pub soft_stop_tokens: Option<i32>,
    #[serde(default)]
    pub thinking_loop_tokens: Option<i32>,
    #[serde(default)]
    pub preserve_thinking: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargsDto>,
}

impl ChatCompletionRequest {
    pub fn validate(&self) -> Result<ValidatedRequestParams, ApiError> {
        if self.model.trim().is_empty() {
            return Err(ApiError::bad_request_param(
                "model must not be empty",
                "model",
                "invalid_model",
            ));
        }

        if self.messages.is_empty() {
            return Err(ApiError::bad_request_param(
                "messages must not be empty",
                "messages",
                "empty_messages",
            ));
        }

        validate_messages(&self.messages)?;

        if let Some(n) = self.n
            && n != 1
        {
            return Err(ApiError::bad_request_param(
                "only n=1 is supported",
                "n",
                "unsupported_value",
            ));
        }

        let max_new_tokens = validate_max_tokens(self.max_completion_tokens, self.max_tokens)?;
        validate_sampling(self.temperature, self.top_p, self.top_k, self.min_p)?;
        validate_reasoning_params(
            self.reasoning_budget_tokens,
            self.answer_room,
            self.soft_stop_tokens,
            self.thinking_loop_tokens,
        )?;
        let (include_logprobs, top_logprobs) = validate_logprobs(self.logprobs, self.top_logprobs)?;
        validate_stop(self.stop.as_ref())?;
        let user_logit_biases = parse_logit_bias(self.logit_bias.as_ref())?;
        validate_tools_and_format(
            self.tools.as_deref(),
            self.tool_choice.as_ref(),
            self.response_format.as_ref(),
        )?;

        Ok(ValidatedRequestParams {
            max_new_tokens,
            include_logprobs,
            top_logprobs,
            user_logit_biases,
            enable_thinking: self.explicit_enable_thinking(),
            preserve_thinking: self.explicit_preserve_thinking(),
            parallel_tool_calls: self.parallel_tool_calls.unwrap_or(true),
            stream: self.stream.unwrap_or(false),
            include_usage: self
                .stream_options
                .as_ref()
                .is_some_and(|opts| opts.include_usage),
        })
    }

    #[must_use]
    pub fn explicit_enable_thinking(&self) -> Option<bool> {
        self.enable_thinking.or_else(|| {
            self.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.enable_thinking)
        })
    }

    #[must_use]
    pub fn explicit_preserve_thinking(&self) -> Option<bool> {
        self.preserve_thinking.or_else(|| {
            self.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.preserve_thinking)
        })
    }

    #[must_use]
    pub fn resolved_enable_thinking(&self) -> bool {
        if let Some(explicit) = self.explicit_enable_thinking() {
            return explicit;
        }
        match self.reasoning_effort {
            Some(
                ReasoningEffortDto::Low
                | ReasoningEffortDto::Medium
                | ReasoningEffortDto::High
                | ReasoningEffortDto::Xhigh,
            ) => true,
            Some(ReasoningEffortDto::None | ReasoningEffortDto::Off) => false,
            None => self.reasoning_budget_tokens.is_some_and(|b| b > 0),
        }
    }

    #[must_use]
    pub fn resolved_preserve_thinking(&self) -> bool {
        self.explicit_preserve_thinking().unwrap_or(false)
    }

    #[must_use]
    pub fn needs_grammar_compilation(&self) -> bool {
        if self
            .response_format
            .as_ref()
            .is_some_and(ResponseFormatDto::is_structured)
        {
            return true;
        }
        let has_tools = self.tools.as_ref().is_some_and(|t| !t.is_empty());
        has_tools && !matches!(self.tool_choice, Some(ToolChoiceDto::None))
    }

    #[must_use]
    pub fn count_image_parts(&self) -> usize {
        count_content_parts_of_kind(&self.messages, "image_url")
    }

    #[must_use]
    pub fn count_audio_parts(&self) -> usize {
        count_content_parts_of_kind(&self.messages, "input_audio")
    }

    #[must_use]
    pub fn has_image_parts(&self) -> bool {
        self.count_image_parts() > 0
    }

    #[must_use]
    pub fn has_audio_parts(&self) -> bool {
        self.count_audio_parts() > 0
    }

    #[must_use]
    pub fn approx_input_bytes(&self) -> usize {
        let mut total: usize = self.messages.iter().map(approx_message_bytes).sum();
        if let Some(tools) = &self.tools {
            for tool in tools {
                total += tool.function.name.len() + 64;
                total += tool.function.description.as_ref().map_or(0, String::len);
            }
        }
        total.max(1)
    }
}

fn approx_message_bytes(msg: &ChatMessage) -> usize {
    let content_bytes = match &msg.content {
        Some(MessageContent::Text(s)) => s.len(),
        Some(MessageContent::Parts(parts)) => parts.iter().map(approx_part_bytes).sum(),
        None => 0,
    };
    msg.role.len()
        + content_bytes
        + msg.reasoning.as_ref().map_or(0, String::len)
        + msg.reasoning_content.as_ref().map_or(0, String::len)
}

fn approx_part_bytes(part: &ContentPart) -> usize {
    part.kind.len()
        + part.text.as_ref().map_or(0, String::len)
        + part.image_url.as_ref().map_or(0, |img| img.url.len())
        + part.input_audio.as_ref().map_or(0, |aud| aud.data.len())
}

#[derive(Debug, Clone)]
pub struct ValidatedRequestParams {
    pub max_new_tokens: Option<u32>,
    pub include_logprobs: bool,
    pub top_logprobs: u32,
    pub user_logit_biases: Vec<sys::warp_logit_bias_t>,
    pub enable_thinking: Option<bool>,
    pub preserve_thinking: Option<bool>,
    pub parallel_tool_calls: bool,
    pub stream: bool,
    pub include_usage: bool,
}

fn count_content_parts_of_kind(messages: &[ChatMessage], kind: &str) -> usize {
    messages
        .iter()
        .filter_map(|msg| match &msg.content {
            Some(MessageContent::Parts(parts)) => Some(parts),
            _ => None,
        })
        .flatten()
        .filter(|part| part.kind == kind)
        .count()
}

fn validate_content_part(role: &str, part: &ContentPart) -> Result<(), ApiError> {
    match part.kind.as_str() {
        "text" => {
            if part.text.is_none() {
                return Err(ApiError::bad_request_param(
                    "text content part requires a 'text' string",
                    "messages",
                    "invalid_content_part",
                ));
            }
        }
        "image_url" => {
            if role != "user" && role != "tool" {
                return Err(ApiError::bad_request_param(
                    format!("content part type 'image_url' is not supported for role '{role}'"),
                    "messages",
                    "unsupported_content_part",
                ));
            }
            let has_url = part
                .image_url
                .as_ref()
                .is_some_and(|img| !img.url.trim().is_empty());
            if !has_url {
                return Err(ApiError::bad_request_param(
                    "image_url content part requires a non-empty 'image_url.url' string",
                    "messages",
                    "invalid_content_part",
                ));
            }
        }
        "input_audio" => {
            if role != "user" && role != "tool" {
                return Err(ApiError::bad_request_param(
                    format!("content part type 'input_audio' is not supported for role '{role}'"),
                    "messages",
                    "unsupported_content_part",
                ));
            }
            let has_data = part
                .input_audio
                .as_ref()
                .is_some_and(|audio| !audio.data.trim().is_empty());
            if !has_data {
                return Err(ApiError::bad_request_param(
                    "input_audio content part requires a non-empty 'input_audio.data' string",
                    "messages",
                    "invalid_content_part",
                ));
            }
        }
        other => {
            return Err(ApiError::bad_request_param(
                format!(
                    "unsupported content part type '{other}': only 'text', 'image_url', and 'input_audio' are supported"
                ),
                "messages",
                "unsupported_content_part",
            ));
        }
    }
    Ok(())
}

fn validate_messages(messages: &[ChatMessage]) -> Result<(), ApiError> {
    for msg in messages {
        match msg.role.as_str() {
            "system" | "developer" | "user" | "assistant" | "tool" => {}
            other => {
                return Err(ApiError::bad_request_param(
                    format!("unsupported message role '{other}'"),
                    "messages",
                    "invalid_role",
                ));
            }
        }
        if msg.role != "assistant" && msg.tool_calls.as_deref().is_some_and(|tc| !tc.is_empty()) {
            return Err(ApiError::bad_request_param(
                format!("tool_calls is not supported for role '{}'", msg.role),
                "messages",
                "invalid_tool_calls",
            ));
        }
        if let Some(MessageContent::Parts(parts)) = &msg.content {
            for part in parts {
                validate_content_part(&msg.role, part)?;
            }
        }
    }
    Ok(())
}

fn validate_max_tokens(
    max_completion_tokens: Option<i64>,
    max_tokens: Option<i64>,
) -> Result<Option<u32>, ApiError> {
    if let Some(val) = max_tokens
        && (val <= 0 || val > i64::from(i32::MAX))
    {
        return Err(ApiError::bad_request_param(
            "max_tokens must be a positive 32-bit integer",
            "max_tokens",
            "invalid_value",
        ));
    }
    if let Some(val) = max_completion_tokens
        && (val <= 0 || val > i64::from(i32::MAX))
    {
        return Err(ApiError::bad_request_param(
            "max_completion_tokens must be a positive 32-bit integer",
            "max_completion_tokens",
            "invalid_value",
        ));
    }
    Ok(max_completion_tokens
        .or(max_tokens)
        .map(|val| u32::try_from(val).expect("validated positive i32")))
}

fn validate_sampling(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
) -> Result<(), ApiError> {
    if let Some(t) = temperature
        && (!t.is_finite() || t < 0.0)
    {
        return Err(ApiError::bad_request_param(
            "temperature must be a finite number >= 0.0",
            "temperature",
            "invalid_value",
        ));
    }
    if let Some(p) = top_p
        && (!p.is_finite() || p <= 0.0 || p > 1.0)
    {
        return Err(ApiError::bad_request_param(
            "top_p must be a finite number in (0.0, 1.0]",
            "top_p",
            "invalid_value",
        ));
    }
    if let Some(k) = top_k
        && k < 0
    {
        return Err(ApiError::bad_request_param(
            "top_k must be >= 0",
            "top_k",
            "invalid_value",
        ));
    }
    if let Some(m) = min_p
        && (!m.is_finite() || !(0.0..=1.0).contains(&m))
    {
        return Err(ApiError::bad_request_param(
            "min_p must be a finite number in [0.0, 1.0]",
            "min_p",
            "invalid_value",
        ));
    }
    Ok(())
}

fn validate_reasoning_params(
    reasoning_budget_tokens: Option<i32>,
    answer_room: Option<i32>,
    soft_stop_tokens: Option<i32>,
    thinking_loop_tokens: Option<i32>,
) -> Result<(), ApiError> {
    if let Some(v) = reasoning_budget_tokens
        && v < 0
    {
        return Err(ApiError::bad_request_param(
            "reasoning_budget_tokens must be >= 0",
            "reasoning_budget_tokens",
            "invalid_value",
        ));
    }
    if let Some(v) = answer_room
        && v < 0
    {
        return Err(ApiError::bad_request_param(
            "answer_room must be >= 0",
            "answer_room",
            "invalid_value",
        ));
    }
    if let Some(v) = soft_stop_tokens
        && v < 0
    {
        return Err(ApiError::bad_request_param(
            "soft_stop_tokens must be >= 0",
            "soft_stop_tokens",
            "invalid_value",
        ));
    }
    if let Some(v) = thinking_loop_tokens
        && v < 0
    {
        return Err(ApiError::bad_request_param(
            "thinking_loop_tokens must be >= 0",
            "thinking_loop_tokens",
            "invalid_value",
        ));
    }
    Ok(())
}

fn validate_logprobs(
    logprobs: Option<bool>,
    top_logprobs: Option<i64>,
) -> Result<(bool, u32), ApiError> {
    let include_logprobs = logprobs.unwrap_or(false);
    if let Some(top) = top_logprobs {
        if !include_logprobs {
            return Err(ApiError::bad_request_param(
                "top_logprobs requires logprobs=true",
                "top_logprobs",
                "invalid_value",
            ));
        }
        if !(0..=MAX_TOP_LOGPROBS).contains(&top) {
            return Err(ApiError::bad_request_param(
                format!("top_logprobs must be between 0 and {MAX_TOP_LOGPROBS}"),
                "top_logprobs",
                "invalid_value",
            ));
        }
        return Ok((true, u32::try_from(top).expect("validated 0..=20")));
    }
    Ok((include_logprobs, 0))
}

fn validate_stop(stop: Option<&StopSequences>) -> Result<(), ApiError> {
    let Some(stop) = stop else {
        return Ok(());
    };
    if stop.as_slice_len() > MAX_STOP_SEQUENCES {
        return Err(ApiError::bad_request_param(
            format!("stop supports at most {MAX_STOP_SEQUENCES} sequences"),
            "stop",
            "invalid_value",
        ));
    }
    if stop.has_empty() {
        return Err(ApiError::bad_request_param(
            "stop sequences must not be empty",
            "stop",
            "invalid_value",
        ));
    }
    Ok(())
}

fn parse_logit_bias(
    logit_bias: Option<&HashMap<String, f32>>,
) -> Result<Vec<sys::warp_logit_bias_t>, ApiError> {
    let Some(map) = logit_bias else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(map.len());
    for (raw_id, &bias) in map {
        let token_id = raw_id.parse::<i32>().map_err(|_| {
            ApiError::bad_request_param(
                format!("logit_bias key '{raw_id}' must be a non-negative integer token id"),
                "logit_bias",
                "invalid_value",
            )
        })?;
        if token_id < 0 {
            return Err(ApiError::bad_request_param(
                format!("logit_bias token id {token_id} must be non-negative"),
                "logit_bias",
                "invalid_value",
            ));
        }
        if !bias.is_finite() {
            return Err(ApiError::bad_request_param(
                format!("logit_bias value for token {token_id} must be finite"),
                "logit_bias",
                "invalid_value",
            ));
        }
        out.push(sys::warp_logit_bias_t { token_id, bias });
    }
    Ok(out)
}

fn validate_tools_and_format(
    tools: Option<&[ToolDefinition]>,
    tool_choice: Option<&ToolChoiceDto>,
    response_format: Option<&ResponseFormatDto>,
) -> Result<(), ApiError> {
    let tools_slice = tools.unwrap_or(&[]);
    let has_tools = !tools_slice.is_empty();

    for tool in tools_slice {
        if tool.kind != "function" {
            return Err(ApiError::bad_request_param(
                format!("unsupported tool type '{}': expected 'function'", tool.kind),
                "tools",
                "unsupported_tool_type",
            ));
        }
    }

    if has_tools && response_format.is_some_and(ResponseFormatDto::is_structured) {
        return Err(ApiError::bad_request_param(
            "tools and structured response_format cannot be used simultaneously",
            "response_format",
            "incompatible_constraints",
        ));
    }

    match tool_choice {
        Some(ToolChoiceDto::Required) if !has_tools => {
            return Err(ApiError::bad_request_param(
                "tool_choice='required' requires a non-empty tools list",
                "tool_choice",
                "invalid_tool_choice",
            ));
        }
        Some(ToolChoiceDto::Named(target))
            if !has_tools || !tools_slice.iter().any(|t| t.function.name == *target) =>
        {
            return Err(ApiError::bad_request_param(
                format!("tool_choice references unknown function '{target}'"),
                "tool_choice",
                "invalid_tool_choice",
            ));
        }
        _ => {}
    }

    Ok(())
}

// --- Response & SSE Chunk DTOs ---

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptTokensDetails {
    pub cached_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionTokensDetails {
    pub reasoning_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
}

impl Usage {
    #[must_use]
    pub fn new(
        prompt_tokens: u32,
        completion_tokens: u32,
        cached_tokens: u32,
        reasoning_tokens: u32,
    ) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
            prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
            completion_tokens_details: Some(CompletionTokensDetails { reasoning_tokens }),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopLogprob {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenLogprob {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<TopLogprob>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogprobsContent {
    pub content: Vec<TokenLogprob>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunctionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallDelta {
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<&'static str>,
    pub function: ToolCallFunctionDelta,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResponseMessage {
    pub role: &'static str,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChoice {
    pub index: u32,
    pub message: ResponseMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<LogprobsContent>,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

impl ChunkDelta {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.role.is_none()
            && self.content.is_none()
            && self.reasoning.is_none()
            && self.tool_calls.is_none()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunkChoice {
    pub index: u32,
    pub delta: ChunkDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<LogprobsContent>,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelObject {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelsListResponse {
    pub object: &'static str,
    pub data: Vec<ModelObject>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AnswerNowResponse {
    pub id: String,
    pub status: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct NoulProbabilitiesDto {
    #[serde(rename = "false")]
    pub false_prob: f64,
    #[serde(rename = "true")]
    pub true_prob: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ClassifyResultItemDto {
    Choice {
        choice: String,
        probabilities: serde_json::Map<String, serde_json::Value>,
        confidence: f64,
    },
    Score {
        score: f64,
        probabilities: Vec<f64>,
        legend: Vec<serde_json::Value>,
        confidence: f64,
    },
    Noul {
        noul: f64,
        margin: f64,
        probabilities: NoulProbabilitiesDto,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct ClassifyUsageDto {
    pub prompt_tokens: u32,
    pub questions: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClassifyResponse {
    pub id: String,
    pub model: String,
    pub mode: ClassifyMode,
    pub results: serde_json::Map<String, serde_json::Value>,
    pub usage: ClassifyUsageDto,
}

// --- Embeddings DTOs (/v1/embeddings) ---

#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingRequest {
    pub model: String,
    pub input: serde_json::Value,
    #[serde(default)]
    pub encoding_format: Option<String>,
    #[serde(default)]
    pub dimensions: Option<u32>,
    #[serde(default)]
    pub task_prompt: Option<String>,
    #[serde(default)]
    pub user: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum EmbeddingVectorDto {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingDataDto {
    pub object: &'static str,
    pub index: usize,
    pub embedding: EmbeddingVectorDto,
}

#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingUsageDto {
    pub prompt_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingResponse {
    pub object: &'static str,
    pub data: Vec<EmbeddingDataDto>,
    pub model: String,
    pub usage: EmbeddingUsageDto,
}

// --- Rerank DTOs (/v1/rerank) ---

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum RerankDocumentInput {
    Text(String),
    Object { text: String },
}

impl RerankDocumentInput {
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Text(s) | Self::Object { text: s } => s.as_str(),
        }
    }

    #[must_use]
    pub fn into_text(self) -> String {
        match self {
            Self::Text(s) | Self::Object { text: s } => s,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct RerankRequest {
    pub model: String,
    pub query: String,
    pub documents: Vec<RerankDocumentInput>,
    #[serde(default)]
    pub top_n: Option<usize>,
    #[serde(default)]
    pub return_documents: Option<bool>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub dimensions: Option<u32>,
    #[serde(default)]
    pub pre_filter_k: Option<usize>,
    #[serde(default)]
    pub cross_encoder_model: Option<String>,
    #[serde(default)]
    pub embed_model: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RerankDocumentDto {
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RerankResultDto {
    pub index: usize,
    pub relevance_score: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_margin: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<RerankDocumentDto>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RerankUsageDto {
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct RerankResponse {
    pub id: String,
    pub model: String,
    pub mode: &'static str,
    pub results: Vec<RerankResultDto>,
    pub usage: RerankUsageDto,
}
