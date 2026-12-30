use serde::{Deserialize, Serialize};

use crate::error::TokenizerError;

const DEFAULT_IMAGE_MARKER: &str = "<|image|>";
const DEFAULT_AUDIO_MARKER: &str = "<|audio|>";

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptSegment {
    Control(String),
    UserText(String),
    ImageSlot(usize),
    AudioSlot(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaTokenSpan {
    pub token_offset: u32,
    pub token_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedMultimodalPrompt {
    pub tokens: Vec<i32>,
    pub image_spans: Vec<MediaTokenSpan>,
    pub audio_spans: Vec<MediaTokenSpan>,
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
        self.concat_text_with_markers(DEFAULT_IMAGE_MARKER, DEFAULT_AUDIO_MARKER)
    }

    pub fn concat_text_with_markers(&self, image_marker: &str, audio_marker: &str) -> String {
        let total: usize = self
            .segments
            .iter()
            .map(|seg| match seg {
                PromptSegment::Control(s) | PromptSegment::UserText(s) => s.len(),
                PromptSegment::ImageSlot(_) => image_marker.len(),
                PromptSegment::AudioSlot(_) => audio_marker.len(),
            })
            .sum();
        let mut out = String::with_capacity(total);
        for seg in &self.segments {
            match seg {
                PromptSegment::Control(s) | PromptSegment::UserText(s) => out.push_str(s),
                PromptSegment::ImageSlot(_) => out.push_str(image_marker),
                PromptSegment::AudioSlot(_) => out.push_str(audio_marker),
            }
        }
        out
    }
}

pub fn push_media_slot(
    kind: &str,
    idx: usize,
    counts: &[u32],
    media_tokens: (i32, i32, i32),
    tokens: &mut Vec<i32>,
    spans: &mut Vec<MediaTokenSpan>,
) -> Result<(), TokenizerError> {
    if idx != spans.len() || idx >= counts.len() {
        return Err(TokenizerError::BadRequest(format!(
            "unexpected {kind} slot {idx} for {} {kind} soft token counts (expected slot {})",
            counts.len(),
            spans.len(),
        )));
    }
    let count = counts[idx];
    if count == 0 {
        return Err(TokenizerError::BadRequest(format!(
            "{kind} soft token count must be greater than zero"
        )));
    }
    let (start_id, pad_id, end_id) = media_tokens;
    tokens.push(start_id);
    let token_offset = u32::try_from(tokens.len())
        .map_err(|_| TokenizerError::Tokenize("prompt token count overflows u32".into()))?;
    token_offset
        .checked_add(count)
        .ok_or_else(|| TokenizerError::Tokenize(format!("{kind} token span overflows u32")))?;
    tokens.extend(std::iter::repeat_n(pad_id, count as usize));
    tokens.push(end_id);
    spans.push(MediaTokenSpan {
        token_offset,
        token_count: count,
    });
    Ok(())
}

pub(crate) fn approx_segment_text_bytes(segments: &[PromptSegment]) -> usize {
    segments
        .iter()
        .map(|seg| match seg {
            PromptSegment::Control(s) | PromptSegment::UserText(s) => s.len(),
            PromptSegment::ImageSlot(_) | PromptSegment::AudioSlot(_) => 0,
        })
        .sum()
}

pub(crate) fn encode_text_segments(
    segments: &[PromptSegment],
    audio_slot_err: &str,
    mut encode_control: impl FnMut(&str, &mut Vec<i32>) -> Result<(), TokenizerError>,
    mut encode_user: impl FnMut(&str, &mut Vec<i32>) -> Result<(), TokenizerError>,
) -> Result<Vec<i32>, TokenizerError> {
    let mut out = Vec::with_capacity((approx_segment_text_bytes(segments) / 4).max(16));
    for segment in segments {
        match segment {
            PromptSegment::Control(text) => encode_control(text, &mut out)?,
            PromptSegment::UserText(text) => encode_user(text, &mut out)?,
            PromptSegment::ImageSlot(_) => {
                return Err(TokenizerError::BadRequest(
                    "PromptSegment::ImageSlot requires encode_segments_multimodal".into(),
                ));
            }
            PromptSegment::AudioSlot(_) => {
                return Err(TokenizerError::BadRequest(audio_slot_err.into()));
            }
        }
    }
    Ok(out)
}
