use crate::config::ProviderConfig;
use crate::error::{LiteLLMError, Result};
use crate::http::send_json;
use crate::providers::{merge_extra_body, resolve_api_key};
use crate::types::{
    ChatContentPart, ChatContentPartImageUrl, ChatContentPartText, ChatImageUrl, ChatMessage,
    ChatMessageContent, ChatRequest, ChatResponse, Reasoning, Usage,
};
use base64::{engine::general_purpose, Engine as _};
use mime_guess::MimeGuess;
use reqwest::header::CONTENT_TYPE;
use reqwest::Client;
use serde_json::Value;

const DEFAULT_VERSION: &str = "2023-06-01";
/// Used when the caller and the model registry give no limit. Anthropic rejects
/// a value above the model's limit, so this stays below that of current models.
const FALLBACK_MAX_TOKENS: u32 = 32_000;

pub async fn chat(client: &Client, cfg: &ProviderConfig, req: ChatRequest) -> Result<ChatResponse> {
    let base = cfg
        .base_url
        .clone()
        .ok_or_else(|| LiteLLMError::Config("base_url required".into()))?;
    let url = format!("{}/v1/messages", base.trim_end_matches('/'));
    let key = resolve_api_key(cfg)?;
    let key = key.ok_or_else(|| LiteLLMError::MissingApiKey("ANTHROPIC_API_KEY".into()))?;

    let mut messages = req.messages.clone();
    let system_blocks = extract_system_blocks(client, &mut messages).await?;
    let mut anthropic_messages = Vec::with_capacity(messages.len());
    for message in messages {
        anthropic_messages.push(anthropic_message_from_chat(client, message).await?);
    }

    let body = build_anthropic_body(&req, anthropic_messages, system_blocks, false)?;

    let mut builder = client
        .post(url)
        .header("x-api-key", key)
        .header("anthropic-version", DEFAULT_VERSION)
        .json(&body);
    for (k, v) in &cfg.extra_headers {
        builder = builder.header(k, v);
    }

    let (parsed, _headers) = send_json::<Value>(builder).await?;
    let (content, reasoning) = extract_text_and_reasoning(&parsed);
    let usage = parse_usage(&parsed);
    let stop_reason = parsed.get("stop_reason").and_then(Value::as_str);
    validate_stop_reason(stop_reason, &content, &usage)?;

    let tool_calls = extract_anthropic_tool_calls(&parsed);
    Ok(ChatResponse {
        content,
        reasoning,
        tool_calls,
        usage,
        response_id: parsed
            .get("id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        header_cost: None,
        raw: None,
    })
}

/// Map Anthropic content blocks of type `tool_use` to the OpenAI tool_calls shape.
/// Anthropic returns `{type: "tool_use", id, name, input}` per call; OpenAI uses
/// `{id, type: "function", function: { name, arguments: <json string> }}`.
fn extract_anthropic_tool_calls(parsed: &Value) -> Option<Value> {
    let blocks = parsed.get("content")?.as_array()?;
    let mut calls: Vec<Value> = Vec::new();
    for b in blocks {
        if b.get("type").and_then(|v| v.as_str()) != Some("tool_use") {
            continue;
        }
        let id = b.get("id").cloned().unwrap_or(Value::Null);
        let name = b.get("name").cloned().unwrap_or(Value::Null);
        let input = b
            .get("input")
            .cloned()
            .unwrap_or(Value::Object(Default::default()));
        let arguments = serde_json::to_string(&input).unwrap_or_else(|_| "{}".into());
        calls.push(serde_json::json!({
            "id": id,
            "type": "function",
            "function": { "name": name, "arguments": arguments },
        }));
    }
    if calls.is_empty() {
        None
    } else {
        Some(Value::Array(calls))
    }
}

pub async fn chat_stream(
    client: &Client,
    cfg: &ProviderConfig,
    req: ChatRequest,
) -> Result<crate::stream::ChatStream> {
    let base = cfg
        .base_url
        .clone()
        .ok_or_else(|| LiteLLMError::Config("base_url required".into()))?;
    let url = format!("{}/v1/messages", base.trim_end_matches('/'));
    let key = resolve_api_key(cfg)?;
    let key = key.ok_or_else(|| LiteLLMError::MissingApiKey("ANTHROPIC_API_KEY".into()))?;

    let mut messages = req.messages.clone();
    let system_blocks = extract_system_blocks(client, &mut messages).await?;
    let mut anthropic_messages = Vec::with_capacity(messages.len());
    for message in messages {
        anthropic_messages.push(anthropic_message_from_chat(client, message).await?);
    }

    let body = build_anthropic_body(&req, anthropic_messages, system_blocks, true)?;

    let mut builder = client
        .post(url)
        .header("x-api-key", key)
        .header("anthropic-version", DEFAULT_VERSION)
        .header("accept", "text/event-stream")
        .json(&body);
    for (k, v) in &cfg.extra_headers {
        builder = builder.header(k, v);
    }

    let resp = builder.send().await.map_err(LiteLLMError::from)?;
    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.map_err(LiteLLMError::from)?;
        return Err(LiteLLMError::http(format!(
            "http {}: {}",
            status.as_u16(),
            text
        )));
    }

    Ok(crate::stream::parse_anthropic_sse_stream(
        resp.bytes_stream(),
    ))
}

/// Build the Anthropic request body from a ChatRequest.
fn build_anthropic_body(
    req: &ChatRequest,
    messages: Vec<AnthropicMessage>,
    system_blocks: Vec<AnthropicContentBlock>,
    stream: bool,
) -> Result<Value> {
    let mut body = serde_json::json!({
        "model": req.model,
        "messages": messages,
        "max_tokens": req
            .max_tokens
            .or(req.max_completion_tokens)
            .unwrap_or(FALLBACK_MAX_TOKENS),
    });

    if stream {
        body["stream"] = serde_json::json!(true);
    }

    if !system_blocks.is_empty() {
        body["system"] = serde_json::json!(system_blocks);
    }
    if let Some(temp) = req.temperature {
        body["temperature"] = serde_json::json!(temp);
    }
    if let Some(top_p) = req.top_p {
        body["top_p"] = serde_json::json!(top_p);
    }
    if let Some(stop_sequences) = map_stop_sequences(req.stop.clone()) {
        body["stop_sequences"] = serde_json::json!(stop_sequences);
    }

    let mut output_config =
        map_response_format_to_output_config(&req.model, req.response_format.as_ref())?;
    if let Some(ref effort) = req.reasoning_effort {
        output_config.get_or_insert_with(|| serde_json::json!({}))["effort"] = effort.clone();
    }
    if let Some(output_config) = output_config {
        body["output_config"] = output_config;
    }

    if let Some(ref thinking) = req.thinking {
        body["thinking"] = thinking.clone();
    }

    if let Some(tools_value) = req.tools.as_ref() {
        body["tools"] = anthropic_tools(tools_value)?;
    }
    if let Some(tool_choice_value) = req.tool_choice.as_ref() {
        body["tool_choice"] = anthropic_tool_choice(tool_choice_value)?;
    }
    // Anthropic disables parallel tool use via a flag on `tool_choice`.
    // `false` sets the flag (with the default `{type: "auto"}` choice when no
    // choice was given); `true` needs no change. Anthropic rejects a
    // `tool_choice` without tools, and `none` does not accept the flag.
    if req.parallel_tool_calls == Some(false) && body.get("tools").is_some() {
        let choice = body
            .as_object_mut()
            .unwrap()
            .entry("tool_choice")
            .or_insert_with(|| serde_json::json!({"type": "auto"}));
        if choice["type"] != "none" {
            choice["disable_parallel_tool_use"] = serde_json::json!(true);
        }
    }

    if let Some(ref metadata) = req.metadata {
        body["metadata"] = metadata.clone();
    } else if let Some(ref user) = req.user {
        body["metadata"] = serde_json::json!({ "user_id": user });
    }

    merge_extra_body(
        &mut body,
        req.extra_body.as_ref(),
        &[
            "model",
            "messages",
            "max_tokens",
            "stream",
            "system",
            "temperature",
            "top_p",
            "stop_sequences",
            "output_config",
            "thinking",
            "tools",
            "tool_choice",
            "metadata",
        ],
    )?;

    Ok(body)
}

fn map_stop_sequences(value: Option<Value>) -> Option<Vec<String>> {
    let value = value?;
    if let Some(s) = value.as_str() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return None;
        }
        return Some(vec![trimmed.to_string()]);
    }
    if let Some(arr) = value.as_array() {
        let mut out = Vec::new();
        for item in arr {
            if let Some(s) = item.as_str() {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    out.push(trimmed.to_string());
                }
            }
        }
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    } else {
        None
    }
}

fn map_response_format_to_output_config(
    model: &str,
    value: Option<&Value>,
) -> Result<Option<Value>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(type_value) = value.get("type").and_then(|v| v.as_str()) else {
        return Ok(None);
    };
    if type_value == "text" {
        return Ok(None);
    }
    if !model_supports_output_config(model) {
        return Err(LiteLLMError::Unsupported(format!(
            "anthropic response_format requires a Claude structured-output model; unsupported model `{model}`"
        )));
    }
    let schema = extract_json_schema(value)?;
    Ok(Some(serde_json::json!({
        "format": {
            "type": "json_schema",
            "schema": schema,
        }
    })))
}

fn extract_json_schema(value: &Value) -> Result<Value> {
    match value.get("type").and_then(|v| v.as_str()) {
        Some("json_schema") => value
            .get("json_schema")
            .and_then(|v| v.get("schema"))
            .cloned()
            .ok_or_else(|| {
                LiteLLMError::Config(
                    "anthropic response_format json_schema requires json_schema.schema".into(),
                )
            }),
        Some("json_object") => Ok(serde_json::json!({
            "type": "object",
            "properties": {},
            "additionalProperties": true,
        })),
        Some(other) => Err(LiteLLMError::Config(format!(
            "unsupported anthropic response_format type `{other}`"
        ))),
        None => Err(LiteLLMError::Config(
            "anthropic response_format requires a type".into(),
        )),
    }
}

fn model_supports_output_config(model: &str) -> bool {
    let lower = model.to_lowercase();
    crate::registry::embedded_model_supports_output_config(&lower)
        || [
            "sonnet-4.5",
            "sonnet-4-5",
            "haiku-4.5",
            "haiku-4-5",
            "mythos",
        ]
        .iter()
        .any(|supported| lower.contains(supported))
}

fn extract_text_and_reasoning(resp: &Value) -> (String, Option<Reasoning>) {
    if let Some(content) = resp.get("content").and_then(|v| v.as_array()) {
        let mut out = String::new();
        let mut reasoning_details = Vec::new();
        for part in content {
            if part.get("type").and_then(|v| v.as_str()) == Some("text") {
                if let Some(text) = part.get("text").and_then(|v| v.as_str()) {
                    out.push_str(text);
                }
            } else if part.get("type").and_then(|v| v.as_str()) == Some("thinking") {
                reasoning_details.push(part.clone());
            }
        }
        return (out, Reasoning::from_details(reasoning_details));
    }
    (
        resp.get("completion")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
        None,
    )
}

pub(crate) fn validate_stop_reason(
    stop_reason: Option<&str>,
    text: &str,
    usage: &Usage,
) -> Result<()> {
    match stop_reason {
        Some("refusal") => Err(LiteLLMError::Refusal {
            text: text.to_string(),
            usage: Box::new(usage.clone()),
        }),
        Some("max_tokens" | "model_context_window_exceeded") => Err(LiteLLMError::Truncated {
            text: text.to_string(),
            usage: Box::new(usage.clone()),
        }),
        _ => Ok(()),
    }
}

pub(crate) fn parse_usage(resp: &Value) -> Usage {
    let usage = resp.get("usage").and_then(|v| v.as_object());
    if let Some(u) = usage {
        let input = u.get("input_tokens").and_then(Value::as_u64);
        let cache_read = u.get("cache_read_input_tokens").and_then(Value::as_u64);
        let cache_creation = u.get("cache_creation_input_tokens").and_then(Value::as_u64);
        // Anthropic's input_tokens excludes cached tokens; prompt_tokens is the total.
        let prompt_tokens = [input, cache_read, cache_creation]
            .into_iter()
            .flatten()
            .reduce(|a, b| a + b);
        return Usage {
            prompt_tokens,
            completion_tokens: u.get("output_tokens").and_then(Value::as_u64),
            cache_read_input_tokens: cache_read,
            cache_creation_input_tokens: cache_creation,
            ..Default::default()
        };
    }
    Usage::default()
}

#[derive(Debug, serde::Serialize)]
struct AnthropicMessage {
    role: String,
    content: Vec<AnthropicContentBlock>,
}

#[derive(Debug, serde::Serialize)]
#[serde(tag = "type")]
enum AnthropicContentBlock {
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    #[serde(rename = "tool_result")]
    ToolResult {
        tool_use_id: String,
        content: String,
    },
    #[serde(rename = "text")]
    Text {
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
    },
    #[serde(rename = "image")]
    Image { source: AnthropicImageSource },
}

#[derive(Debug, serde::Serialize)]
#[serde(tag = "type")]
enum AnthropicImageSource {
    #[serde(rename = "base64")]
    Base64 { media_type: String, data: String },
    #[serde(rename = "url")]
    Url { url: String },
}

async fn extract_system_blocks(
    client: &Client,
    messages: &mut Vec<ChatMessage>,
) -> Result<Vec<AnthropicContentBlock>> {
    let mut blocks = Vec::new();
    let mut indices = Vec::new();
    for (idx, msg) in messages.iter().enumerate() {
        if msg.role == "system" {
            let mut msg_blocks = anthropic_blocks_from_content(client, &msg.content).await?;
            if msg_blocks.is_empty() {
                continue;
            }
            blocks.append(&mut msg_blocks);
            indices.push(idx);
        }
    }
    for idx in indices.into_iter().rev() {
        messages.remove(idx);
    }
    Ok(blocks)
}

async fn anthropic_message_from_chat(
    client: &Client,
    message: ChatMessage,
) -> Result<AnthropicMessage> {
    let role = match message.role.as_str() {
        "user" | "assistant" => message.role.clone(),
        "tool" => "user".to_string(),
        other => {
            return Err(LiteLLMError::Config(format!(
                "unsupported anthropic role: {}",
                other
            )))
        }
    };
    let mut content = Vec::new();
    if role == "assistant" {
        anthropic_tool_use_blocks(message.tool_calls.as_ref(), &mut content)?;
    }
    if message.role == "tool" {
        let id = message.tool_call_id.ok_or_else(|| {
            LiteLLMError::Config("anthropic tool message requires tool_call_id".into())
        })?;
        content.push(AnthropicContentBlock::ToolResult {
            tool_use_id: id,
            content: match &message.content {
                ChatMessageContent::Text(text) => text.clone(),
                ChatMessageContent::Parts(parts) => {
                    serde_json::to_string(parts).map_err(|error| {
                        LiteLLMError::Config(format!("cannot serialize tool result: {error}"))
                    })?
                }
            },
        });
    }
    if message.role != "tool" {
        let has_tool_content = !content.is_empty();
        if !matches!(message.content, ChatMessageContent::Text(ref text) if text.is_empty() && has_tool_content)
        {
            content.extend(anthropic_blocks_from_content(client, &message.content).await?);
        }
    }
    Ok(AnthropicMessage { role, content })
}

fn anthropic_tool_use_blocks(
    calls: Option<&Value>,
    content: &mut Vec<AnthropicContentBlock>,
) -> Result<()> {
    let Some(calls) = calls else {
        return Ok(());
    };
    for call in calls.as_array().ok_or_else(|| {
        LiteLLMError::Config("anthropic assistant tool_calls must be an array".into())
    })? {
        if call.get("type").and_then(Value::as_str) != Some("function") {
            return Err(LiteLLMError::Unsupported(
                "anthropic supports only function tool_calls".into(),
            ));
        }
        let string = |key: &str| {
            call.get(key)
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| LiteLLMError::Config(format!("tool_call requires {key}")))
        };
        let function = call
            .get("function")
            .and_then(Value::as_object)
            .ok_or_else(|| LiteLLMError::Config("tool_call requires function".into()))?;
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| LiteLLMError::Config("tool_call requires function.name".into()))?;
        let arguments = function
            .get("arguments")
            .and_then(Value::as_str)
            .unwrap_or("{}");
        content.push(AnthropicContentBlock::ToolUse {
            id: string("id")?,
            name: name.to_string(),
            input: serde_json::from_str(arguments).map_err(|error| {
                LiteLLMError::Config(format!("tool_call arguments must be JSON: {error}"))
            })?,
        });
    }
    Ok(())
}

fn anthropic_tools(tools: &Value) -> Result<Value> {
    let tools = tools
        .as_array()
        .ok_or_else(|| LiteLLMError::Config("anthropic tools must be an array".into()))?;
    tools
        .iter()
        .map(|tool| {
            // OpenAI function-tool shape: translate to Anthropic's native
            // `{name, description, input_schema}`. Any other tool (already
            // native shapes like `{name, input_schema}`, or server tools such
            // as `web_search_*`) passes through unchanged.
            if tool.get("type").and_then(Value::as_str) != Some("function") {
                return Ok(tool.clone());
            }
            let function = tool
                .get("function")
                .and_then(Value::as_object)
                .ok_or_else(|| LiteLLMError::Config("anthropic tool requires function".into()))?;
            let mut native = serde_json::Map::new();
            if let Some(name) = function.get("name") {
                native.insert("name".into(), name.clone());
            } else {
                return Err(LiteLLMError::Config(
                    "anthropic tool requires function.name".into(),
                ));
            }
            if let Some(description) = function.get("description") {
                native.insert("description".into(), description.clone());
            }
            native.insert(
                "input_schema".into(),
                function
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({"type": "object"})),
            );
            Ok(Value::Object(native))
        })
        .collect::<Result<Vec<_>>>()
        .map(Value::Array)
}

fn anthropic_tool_choice(choice: &Value) -> Result<Value> {
    match choice {
        // OpenAI string choices map to Anthropic types.
        Value::String(mode) => match mode.as_str() {
            "auto" | "none" => Ok(serde_json::json!({"type": mode})),
            "required" | "any" => Ok(serde_json::json!({"type": "any"})),
            _ => Err(LiteLLMError::Unsupported(format!(
                "unsupported anthropic tool_choice `{mode}`"
            ))),
        },
        // OpenAI {type: "function"} choice maps to {type: "tool", name}.
        Value::Object(choice) if choice.get("type").and_then(Value::as_str) == Some("function") => {
            let name = choice
                .get("function")
                .and_then(|function| function.get("name"))
                .cloned()
                .ok_or_else(|| {
                    LiteLLMError::Config("anthropic tool_choice requires function.name".into())
                })?;
            Ok(serde_json::json!({"type": "tool", "name": name}))
        }
        // Native Anthropic choices ({type: "auto"|"any"|"tool", ...}) pass
        // through unchanged.
        Value::Object(_) => Ok(choice.clone()),
        _ => Err(LiteLLMError::Unsupported(
            "anthropic tool_choice must be a string or an object".into(),
        )),
    }
}

async fn anthropic_blocks_from_content(
    client: &Client,
    content: &ChatMessageContent,
) -> Result<Vec<AnthropicContentBlock>> {
    match content {
        ChatMessageContent::Text(text) => Ok(vec![AnthropicContentBlock::Text {
            text: text.to_string(),
            cache_control: None,
        }]),
        ChatMessageContent::Parts(parts) => {
            let mut out = Vec::new();
            for part in parts {
                match part {
                    ChatContentPart::Text(ChatContentPartText {
                        text,
                        cache_control,
                        ..
                    }) => {
                        if text.is_empty() {
                            continue;
                        }
                        out.push(AnthropicContentBlock::Text {
                            text: text.clone(),
                            cache_control: cache_control.clone(),
                        });
                    }
                    ChatContentPart::ImageUrl(ChatContentPartImageUrl { image_url, .. }) => {
                        let source = anthropic_image_source(client, image_url).await?;
                        out.push(AnthropicContentBlock::Image { source });
                    }
                    ChatContentPart::InputAudio(_) | ChatContentPart::File(_) => {
                        return Err(LiteLLMError::Config(
                            "anthropic does not support input_audio/file parts".into(),
                        ));
                    }
                    ChatContentPart::Other(value) => {
                        return Err(LiteLLMError::Config(format!(
                            "unsupported anthropic content part: {}",
                            value
                        )));
                    }
                }
            }
            Ok(out)
        }
    }
}

async fn anthropic_image_source(
    client: &Client,
    image_url: &ChatImageUrl,
) -> Result<AnthropicImageSource> {
    let (url, format) = match image_url {
        ChatImageUrl::Url(url) => (url.as_str(), None),
        ChatImageUrl::Object(obj) => (obj.url.as_str(), obj.format.as_deref()),
    };

    if url.starts_with("https://") {
        return Ok(AnthropicImageSource::Url {
            url: url.to_string(),
        });
    }
    if url.starts_with("http://") {
        let resp = client.get(url).send().await.map_err(LiteLLMError::from)?;
        let headers = resp.headers().clone();
        let bytes = resp.bytes().await.map_err(LiteLLMError::from)?;
        let header_mime = headers
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(|v| v.split(';').next().unwrap_or(v).trim().to_string());
        let media_type = format
            .map(|v| v.to_string())
            .or(header_mime)
            .or_else(|| infer_mime_from_url(url))
            .unwrap_or_else(|| "application/octet-stream".to_string());
        let data = general_purpose::STANDARD.encode(bytes);
        return Ok(AnthropicImageSource::Base64 { media_type, data });
    }

    let (media_type, data) = parse_data_url(url, format)?;
    Ok(AnthropicImageSource::Base64 { media_type, data })
}

fn infer_mime_from_url(url: &str) -> Option<String> {
    let path = url.split('?').next().unwrap_or(url);
    MimeGuess::from_path(path)
        .first_raw()
        .map(|m| m.to_string())
}

fn parse_data_url(url: &str, override_format: Option<&str>) -> Result<(String, String)> {
    if url.starts_with("data:") {
        let stripped = url.strip_prefix("data:").unwrap_or(url);
        if let Some((meta, data)) = stripped.split_once(',') {
            let mut media_type = meta.split(';').next().unwrap_or("application/octet-stream");
            if let Some(fmt) = override_format {
                media_type = fmt;
            }
            let data = data.to_string();
            return Ok((media_type.to_string(), data));
        }
    }

    if let Some(fmt) = override_format {
        return Ok((fmt.to_string(), url.to_string()));
    }

    Err(LiteLLMError::Config(
        "expected data URL for anthropic image; provide data:...;base64,... or format".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::{anthropic_tool_choice, model_supports_output_config};
    use serde_json::json;

    #[test]
    fn latest_claude_models_support_structured_outputs() {
        for model in [
            "claude-sonnet-5",
            "claude-opus-4-8",
            "claude-fable-5",
            "claude-mythos-5",
        ] {
            assert!(
                model_supports_output_config(model),
                "expected structured-output support for {model}"
            );
        }
    }

    #[test]
    fn upstream_metadata_exceptions_are_narrow() {
        assert!(model_supports_output_config("claude-sonnet-4-5"));
        assert!(model_supports_output_config("claude-haiku-4-5"));
        assert!(!model_supports_output_config("claude-3-7-sonnet-20250219"));
    }

    #[test]
    fn tool_choice_rejects_values_that_are_not_a_string_or_object() {
        assert!(anthropic_tool_choice(&json!(1)).is_err());
        assert!(anthropic_tool_choice(&json!(["auto"])).is_err());
    }
}
