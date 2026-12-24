use bytes::Bytes;
use futures_util::{StreamExt, TryStreamExt};
use litellm_rust::stream::{
    parse_anthropic_sse_stream, parse_gemini_sse_stream, parse_responses_sse_stream,
    parse_sse_stream, ChatStream,
};
use litellm_rust::{LiteLLMError, Usage};

type Parser = fn(SseBytes) -> ChatStream;
type SseBytes = futures_util::stream::Iter<std::vec::IntoIter<Result<Bytes, reqwest::Error>>>;

/// What a consumer gets from `events` (one JSON payload each): the text, the
/// last usage, and the error that ended the stream.
async fn consume(parser: Parser, events: &[&str]) -> (String, Option<Usage>, Option<LiteLLMError>) {
    let body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    let mut stream = parser(futures_util::stream::iter(vec![Ok(Bytes::from(body))]));
    let (mut text, mut usage) = (String::new(), None);
    while let Some(chunk) = stream.next().await {
        match chunk {
            Ok(chunk) => {
                text.push_str(&chunk.content);
                usage = chunk.usage.or(usage);
            }
            Err(err) => return (text, usage, Some(err)),
        }
    }
    (text, usage, None)
}

const OPENAI_TEXT: &str = r#"{"choices":[{"delta":{"content":"partial"}}]}"#;
const RESPONSES_TEXT: &str = r#"{"type":"response.output_text.delta","delta":"partial"}"#;
const ANTHROPIC_TEXT: &str =
    r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"partial"}}"#;
const GEMINI_TEXT: &str = r#"{"candidates":[{"content":{"parts":[{"text":"partial"}]}}]}"#;

#[tokio::test]
async fn parse_sse_basic() {
    let data = Bytes::from("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n");
    let stream = futures_util::stream::iter(vec![Ok(data)]);
    let mut parsed = parse_sse_stream(stream);
    let chunk = parsed.next().await.unwrap().unwrap();
    assert_eq!(chunk.content, "hi");
    assert!(chunk.reasoning.is_none());
}

#[tokio::test]
async fn parse_sse_uses_reasoning_delta_when_content_is_absent() {
    let data = Bytes::from("data: {\"choices\":[{\"delta\":{\"reasoning\":\"thinking\"}}]}\n\n");
    let stream = futures_util::stream::iter(vec![Ok(data)]);
    let mut parsed = parse_sse_stream(stream);
    let chunk = parsed.next().await.unwrap().unwrap();
    assert_eq!(chunk.content, "");
    assert_eq!(
        chunk.reasoning.and_then(|reasoning| reasoning.text()),
        Some("thinking".to_string())
    );
}

#[tokio::test]
async fn parse_sse_uses_reasoning_content_delta_when_content_is_absent() {
    let data =
        Bytes::from("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hidden\"}}]}\n\n");
    let stream = futures_util::stream::iter(vec![Ok(data)]);
    let mut parsed = parse_sse_stream(stream);
    let chunk = parsed.next().await.unwrap().unwrap();
    assert_eq!(chunk.content, "");
    assert_eq!(
        chunk.reasoning.and_then(|reasoning| reasoning.text()),
        Some("hidden".to_string())
    );
}

#[tokio::test]
async fn parse_sse_preserves_reasoning_details_as_raw_values() {
    let data = Bytes::from(concat!(
        "data: {\"choices\":[{\"delta\":{\"reasoning_details\":[",
        "{\"type\":\"provider.unknown\",\"value\":{\"nested\":true}},",
        "{\"type\":\"reasoning.encrypted\",\"data\":\"[REDACTED]\",\"index\":0}",
        "]}}]}\n\n"
    ));
    let stream = futures_util::stream::iter(vec![Ok(data)]);
    let mut parsed = parse_sse_stream(stream);
    let chunk = parsed.next().await.unwrap().unwrap();
    assert_eq!(chunk.content, "");
    let details = chunk.reasoning.unwrap().details;
    assert_eq!(details[0]["type"], "provider.unknown");
    assert_eq!(details[0]["value"]["nested"], true);
    assert_eq!(details[1]["type"], "reasoning.encrypted");
    assert_eq!(details[1]["data"], "[REDACTED]");
}

#[tokio::test]
async fn parse_sse_preserves_tool_call_reasoning_interleave_raw() {
    let data = Bytes::from(concat!(
        "data: {\"choices\":[{\"delta\":{",
        "\"reasoning_content\":\"thinking\",",
        "\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\"}]",
        "}}]}\n\n"
    ));
    let stream = futures_util::stream::iter(vec![Ok(data)]);
    let mut parsed = parse_sse_stream(stream);
    let chunk = parsed.next().await.unwrap().unwrap();
    assert_eq!(chunk.content, "");
    assert_eq!(
        chunk.reasoning.and_then(|reasoning| reasoning.text()),
        Some("thinking".to_string())
    );
    assert_eq!(
        chunk.raw.unwrap()["choices"][0]["delta"]["tool_calls"][0]["id"],
        "call_1"
    );
}

#[tokio::test]
async fn parse_sse_preserves_final_finish_reason_chunk() {
    let data = Bytes::from(
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
    );
    let stream = futures_util::stream::iter(vec![Ok(data)]);
    let mut parsed = parse_sse_stream(stream);
    let chunk = parsed.next().await.unwrap().unwrap();
    assert_eq!(chunk.content, "");
    assert!(chunk.reasoning.is_none());
    assert_eq!(chunk.raw.unwrap()["choices"][0]["finish_reason"], "stop");
    assert!(parsed.next().await.is_none());
}

#[tokio::test]
async fn parse_anthropic_sse_basic() {
    let payload = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\"}\n\n",
        "event: content_block_delta\n",
        "data: {\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n",
    );
    let stream = futures_util::stream::iter(vec![Ok(Bytes::from(payload))]);
    let mut parsed = parse_anthropic_sse_stream(stream);
    let chunk = parsed.next().await.unwrap().unwrap();
    assert_eq!(chunk.content, "hello");
    assert!(chunk.reasoning.is_none());
}

#[tokio::test]
async fn parse_anthropic_sse_exposes_tool_use_deltas_and_usage() {
    let payload = concat!(
        "event: content_block_start\n",
        "data: {\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"call_1\",\"name\":\"weather\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"city\\\":\\\"Paris\\\"}\"}}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":12}}\n\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n\n"
    );
    let stream = futures_util::stream::iter(vec![Ok(Bytes::from(payload))]);
    let parsed = parse_anthropic_sse_stream(stream);
    let chunks: Vec<_> = parsed.try_collect().await.unwrap();
    assert_eq!(
        chunks[0].raw.as_ref().unwrap()["content_block"]["type"],
        "tool_use"
    );
    assert_eq!(
        chunks[1].raw.as_ref().unwrap()["delta"]["type"],
        "input_json_delta"
    );
    assert_eq!(
        chunks[2].usage.as_ref().unwrap().completion_tokens,
        Some(12),
        "Anthropic stream must expose tool calls and final usage"
    );
}

#[tokio::test]
async fn parse_anthropic_sse_uses_thinking_delta_when_text_is_absent() {
    let payload = concat!(
        "event: content_block_delta\n",
        "data: {\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"think\"}}\n\n",
    );
    let stream = futures_util::stream::iter(vec![Ok(Bytes::from(payload))]);
    let mut parsed = parse_anthropic_sse_stream(stream);
    let chunk = parsed.next().await.unwrap().unwrap();
    assert_eq!(chunk.content, "");
    assert_eq!(
        chunk.reasoning.and_then(|reasoning| reasoning.text()),
        Some("think".to_string())
    );
}

#[tokio::test]
async fn provider_error_in_a_stream_is_an_error() {
    let cases: [(&str, Parser, &str, &str); 3] = [
        (
            "openai",
            parse_sse_stream,
            OPENAI_TEXT,
            r#"{"error":{"code":502,"message":"Overloaded"},"choices":[{"delta":{"content":""},"finish_reason":"error"}]}"#,
        ),
        (
            "anthropic",
            parse_anthropic_sse_stream,
            ANTHROPIC_TEXT,
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
        ),
        (
            "gemini",
            parse_gemini_sse_stream,
            GEMINI_TEXT,
            r#"{"error":{"code":503,"message":"Overloaded","status":"UNAVAILABLE"}}"#,
        ),
    ];
    for (provider, parser, text_event, error_event) in cases {
        let (text, _, err) = consume(parser, &[text_event, error_event]).await;
        assert_eq!(text, "partial", "{provider}");
        assert!(
            matches!(&err, Some(LiteLLMError::Http { message, .. }) if message == "Overloaded"),
            "{provider} stream error must reach the caller, got {err:?}"
        );
    }
}

#[tokio::test]
async fn stream_that_ends_early_is_an_error() {
    let cases: [(&str, Parser, &str, &str); 4] = [
        (
            "openai",
            parse_sse_stream,
            OPENAI_TEXT,
            r#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
        ),
        (
            "responses",
            parse_responses_sse_stream,
            RESPONSES_TEXT,
            r#"{"type":"response.completed","response":{"status":"completed"}}"#,
        ),
        (
            "anthropic",
            parse_anthropic_sse_stream,
            ANTHROPIC_TEXT,
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"}}"#,
        ),
        (
            "gemini",
            parse_gemini_sse_stream,
            GEMINI_TEXT,
            r#"{"candidates":[{"finishReason":"STOP"}]}"#,
        ),
    ];
    for (provider, parser, text_event, final_event) in cases {
        let (_, _, err) = consume(parser, &[text_event, final_event]).await;
        assert!(err.is_none(), "complete {provider} stream, got {err:?}");

        let (text, _, err) = consume(parser, &[text_event]).await;
        assert_eq!(text, "partial", "{provider}");
        assert!(
            matches!(err, Some(LiteLLMError::Http { .. })),
            "{provider} stream without its final event must be an error, got {err:?}"
        );
    }
}

#[tokio::test]
async fn cut_or_refused_stream_ends_with_the_same_error_as_chat() {
    // (case, parser, events, truncated, text in the error)
    let cases: [(&str, Parser, &[&str], bool, &str); 9] = [
        (
            "openai length, usage in a later chunk",
            parse_sse_stream,
            &[
                OPENAI_TEXT,
                r#"{"choices":[{"delta":{},"finish_reason":"length"}]}"#,
                r#"{"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}"#,
                "[DONE]",
            ],
            true,
            "partial",
        ),
        (
            "openai content_filter",
            parse_sse_stream,
            &[
                OPENAI_TEXT,
                r#"{"choices":[{"delta":{},"finish_reason":"content_filter"}],"usage":{"prompt_tokens":7}}"#,
                "[DONE]",
            ],
            false,
            "partial",
        ),
        (
            "openai refusal",
            parse_sse_stream,
            &[
                r#"{"choices":[{"delta":{"refusal":"I can"}}]}"#,
                r#"{"choices":[{"delta":{"refusal":"not"}}]}"#,
                r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":7}}"#,
                "[DONE]",
            ],
            false,
            "I cannot",
        ),
        (
            "anthropic max_tokens",
            parse_anthropic_sse_stream,
            &[
                r#"{"type":"message_start","message":{"usage":{"input_tokens":7}}}"#,
                ANTHROPIC_TEXT,
                r#"{"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":2}}"#,
            ],
            true,
            "partial",
        ),
        (
            "anthropic model_context_window_exceeded",
            parse_anthropic_sse_stream,
            &[
                r#"{"type":"message_start","message":{"usage":{"input_tokens":7}}}"#,
                ANTHROPIC_TEXT,
                r#"{"type":"message_delta","delta":{"stop_reason":"model_context_window_exceeded"},"usage":{"output_tokens":2}}"#,
            ],
            true,
            "partial",
        ),
        (
            "anthropic refusal",
            parse_anthropic_sse_stream,
            &[
                r#"{"type":"message_start","message":{"usage":{"input_tokens":7}}}"#,
                ANTHROPIC_TEXT,
                r#"{"type":"message_delta","delta":{"stop_reason":"refusal"},"usage":{"output_tokens":2}}"#,
            ],
            false,
            "partial",
        ),
        (
            "gemini MAX_TOKENS",
            parse_gemini_sse_stream,
            &[
                GEMINI_TEXT,
                r#"{"candidates":[{"content":{"parts":[{"text":" end"}]},"finishReason":"MAX_TOKENS"}],"usageMetadata":{"promptTokenCount":7}}"#,
            ],
            true,
            "partial end",
        ),
        (
            "gemini SAFETY",
            parse_gemini_sse_stream,
            &[
                GEMINI_TEXT,
                r#"{"candidates":[{"finishReason":"SAFETY"}],"usageMetadata":{"promptTokenCount":7}}"#,
            ],
            false,
            "partial",
        ),
        (
            "gemini blocked prompt",
            parse_gemini_sse_stream,
            &[
                r#"{"promptFeedback":{"blockReason":"SAFETY"},"usageMetadata":{"promptTokenCount":7}}"#,
            ],
            false,
            "prompt blocked by Gemini safety filters (SAFETY)",
        ),
    ];
    for (case, parser, events, truncated, expected_text) in cases {
        let (_, _, err) = consume(parser, events).await;
        let (is_truncated, text, usage) = match err {
            Some(LiteLLMError::Truncated { text, usage }) => (true, text, usage),
            Some(LiteLLMError::Refusal { text, usage }) => (false, text, usage),
            other => panic!("{case} must end with Truncated or Refusal, got {other:?}"),
        };
        assert_eq!(is_truncated, truncated, "{case}");
        assert_eq!(text, expected_text, "{case}");
        assert_eq!(usage.prompt_tokens, Some(7), "{case}");
    }
}

#[tokio::test]
async fn stream_usage_includes_the_prompt_cache() {
    let cases: [(&str, Parser, &[&str]); 4] = [
        (
            "openai",
            parse_sse_stream,
            &[
                r#"{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}"#,
                r#"{"choices":[],"usage":{"prompt_tokens":90510,"completion_tokens":12,"prompt_tokens_details":{"cached_tokens":90000}}}"#,
                "[DONE]",
            ],
        ),
        (
            "responses",
            parse_responses_sse_stream,
            &[
                r#"{"type":"response.completed","response":{"usage":{"input_tokens":90510,"output_tokens":12,"input_tokens_details":{"cached_tokens":90000}}}}"#,
            ],
        ),
        (
            "anthropic",
            parse_anthropic_sse_stream,
            &[
                r#"{"type":"message_start","message":{"usage":{"input_tokens":10,"cache_read_input_tokens":90000,"cache_creation_input_tokens":500,"output_tokens":1}}}"#,
                ANTHROPIC_TEXT,
                r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":12}}"#,
                r#"{"type":"message_stop"}"#,
            ],
        ),
        (
            "gemini",
            parse_gemini_sse_stream,
            &[
                r#"{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":90510,"candidatesTokenCount":12,"cachedContentTokenCount":90000}}"#,
            ],
        ),
    ];
    for (provider, parser, events) in cases {
        let (_, usage, err) = consume(parser, events).await;
        assert!(err.is_none(), "{provider}: {err:?}");
        let usage = usage.unwrap_or_default();
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.cache_read_input_tokens,
                usage.completion_tokens
            ),
            (Some(90_510), Some(90_000), Some(12)),
            "{provider} (prompt, cache read, completion) tokens"
        );
    }
}
