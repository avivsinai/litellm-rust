//! Integration tests for LLM providers with mocked HTTP.
//!
//! These tests verify the complete request/response flow, including:
//! - Request body construction
//! - Response parsing and field extraction
//! - Error handling for various HTTP status codes
//! - Configuration validation

use litellm_rust::config::ProviderConfig;
use litellm_rust::error::LiteLLMError;
use litellm_rust::providers::{anthropic, gemini, openai_compat};
use litellm_rust::types::{
    ChatContentPart, ChatContentPartImageUrl, ChatContentPartText, ChatImageUrl,
    ChatImageUrlObject, ChatMessage, ChatMessageContent, ChatRequest,
};
use reqwest::Client;
use serde_json::{json, Map, Value};
use wiremock::matchers::{body_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn make_client() -> Client {
    Client::new()
}

fn simple_chat_request(model: &str) -> ChatRequest {
    ChatRequest::new(model).message("user", "Hello")
}

fn json_object(value: Value) -> Map<String, Value> {
    value.as_object().expect("expected JSON object").clone()
}

fn chat_message(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_string(),
        content: ChatMessageContent::Text(content.to_string()),
        name: None,
        tool_call_id: None,
        tool_calls: None,
        function_call: None,
        provider_specific_fields: None,
    }
}

// =============================================================================
// OpenAI-Compatible Provider Tests
// =============================================================================

mod openai_compat_tests {
    use super::*;

    /// Verifies that a successful chat completion extracts content and usage correctly.
    #[tokio::test]
    async fn chat_completion_extracts_content_and_usage() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header("authorization", "Bearer test-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-123",
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "Hello! How can I help you?"
                    }
                }],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 8,
                    "total_tokens": 18
                }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("gpt-4");
        let resp = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert_eq!(resp.content, "Hello! How can I help you?");
        assert_eq!(resp.usage.prompt_tokens, Some(10));
        assert_eq!(resp.usage.completion_tokens, Some(8));
        assert_eq!(resp.usage.total_tokens, Some(18));
        assert_eq!(resp.response_id, Some("chatcmpl-123".to_string()));
    }

    /// A transient 503 must not escape while the retry policy has attempts left.
    #[tokio::test]
    async fn chat_completion_retries_transient_503() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(503).set_body_string("temporary"))
            .up_to_n_times(1)
            .mount(&mock_server)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-retry",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(1)
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let response = openai_compat::chat(&make_client(), &cfg, simple_chat_request("gpt-4"))
            .await
            .expect("automatic retry should recover from one 503");
        assert_eq!(response.content, "ok");
    }

    /// A cut, filtered or refused answer must not look like a complete one.
    #[tokio::test]
    async fn chat_completion_errors_on_length_content_filter_and_refusal() {
        let mut outcomes = Vec::new();
        for choice in [
            json!({"finish_reason": "length", "message": {"content": "partial"}}),
            json!({"finish_reason": "content_filter", "message": {"content": "partial"}}),
            json!({"finish_reason": "content_filter", "message": {"content": null}}),
            json!({"finish_reason": "stop", "message": {"content": null, "refusal": "no"}}),
        ] {
            let mock_server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/chat/completions"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "choices": [choice],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
                })))
                .mount(&mock_server)
                .await;
            let cfg = ProviderConfig {
                base_url: Some(mock_server.uri()),
                api_key: Some("test-key".to_string()),
                ..Default::default()
            };
            let result =
                openai_compat::chat(&make_client(), &cfg, simple_chat_request("gpt-4")).await;
            outcomes.push(match result {
                Ok(response) => format!("Ok({:?})", response.content),
                Err(LiteLLMError::Truncated { text, usage }) => {
                    format!("Truncated({text:?}, {:?})", usage.total_tokens)
                }
                Err(LiteLLMError::Refusal { text, usage }) => {
                    format!("Refusal({text:?}, {:?})", usage.total_tokens)
                }
                Err(other) => format!("{other:?}"),
            });
        }
        assert_eq!(
            outcomes,
            [
                r#"Truncated("partial", Some(3))"#,
                r#"Refusal("partial", Some(3))"#,
                r#"Refusal("response blocked by the provider (content_filter)", Some(3))"#,
                r#"Refusal("no", Some(3))"#,
            ]
        );
    }

    /// Cached prompt tokens must remain available for cache-aware accounting.
    #[tokio::test]
    async fn openai_transports_preserve_cached_prompt_token_usage() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-cache",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105,
                    "prompt_tokens_details": {"cached_tokens": 80}
                }
            })))
            .mount(&mock_server)
            .await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "resp-cache",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
                "usage": {
                    "input_tokens": 100, "output_tokens": 5, "total_tokens": 105,
                    "input_tokens_details": {"cached_tokens": 80}
                }
            })))
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let chat = openai_compat::chat(&make_client(), &cfg, simple_chat_request("gpt-4"))
            .await
            .unwrap();
        assert_eq!(
            chat.usage.cache_read_input_tokens,
            Some(80),
            "Chat Completions cached prompt tokens must be preserved"
        );
        let responses = openai_compat::responses_chat(
            &make_client(),
            &cfg,
            simple_chat_request("gpt-4-responses"),
        )
        .await
        .unwrap();
        assert_eq!(
            responses.usage.cache_read_input_tokens,
            Some(80),
            "Responses cached input tokens must be preserved"
        );
    }

    /// Verifies that `tool_calls` on the assistant message is surfaced verbatim
    /// on `ChatResponse` so agent loops can dispatch them.
    #[tokio::test]
    async fn chat_completion_surfaces_tool_calls() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-tool-1",
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_abc123",
                            "type": "function",
                            "function": {
                                "name": "run_task",
                                "arguments": "{\"name\":\"nmap\",\"targets\":[\"example.com\"]}"
                            }
                        }]
                    }
                }],
                "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
            })))
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };
        let resp = openai_compat::chat(&make_client(), &cfg, simple_chat_request("gpt-4"))
            .await
            .unwrap();
        let calls = resp.tool_calls.expect("tool_calls populated");
        let arr = calls.as_array().expect("array");
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["id"], "call_abc123");
        assert_eq!(arr[0]["function"]["name"], "run_task");
        // arguments is a JSON string (OpenAI convention) — parse it.
        let args: serde_json::Value =
            serde_json::from_str(arr[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["name"], "nmap");
        assert_eq!(args["targets"][0], "example.com");
    }

    /// Empty / missing tool_calls stays as None so callers can `if let Some(_)`.
    #[tokio::test]
    async fn chat_completion_omits_tool_calls_when_absent() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-1",
                "choices": [{ "message": { "role": "assistant", "content": "hi" } }],
                "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
            })))
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };
        let resp = openai_compat::chat(&make_client(), &cfg, simple_chat_request("gpt-4"))
            .await
            .unwrap();
        assert!(resp.tool_calls.is_none());
    }

    /// An empty `tool_calls: []` array is also treated as None.
    #[tokio::test]
    async fn chat_completion_treats_empty_tool_calls_as_none() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-2",
                "choices": [{ "message": { "role": "assistant", "content": "hi", "tool_calls": [] } }],
                "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
            })))
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };
        let resp = openai_compat::chat(&make_client(), &cfg, simple_chat_request("gpt-4"))
            .await
            .unwrap();
        assert!(
            resp.tool_calls.is_none(),
            "empty array should be treated as None"
        );
    }

    /// Verifies reasoning_tokens extraction from completion_tokens_details.
    #[tokio::test]
    async fn chat_completion_extracts_reasoning_tokens() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-456",
                "choices": [{
                    "message": { "content": "Reasoning response" }
                }],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 500,
                    "total_tokens": 600,
                    "completion_tokens_details": {
                        "reasoning_tokens": 400
                    }
                }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("o1-preview");
        let resp = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert_eq!(resp.usage.thoughts_tokens, Some(400));
    }

    /// Verifies cost extraction from x-litellm-response-cost header.
    #[tokio::test]
    async fn chat_completion_extracts_header_cost() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-litellm-response-cost", "0.00123")
                    .set_body_json(json!({
                        "id": "chatcmpl-789",
                        "choices": [{ "message": { "content": "Hi" } }],
                        "usage": { "prompt_tokens": 5, "completion_tokens": 2 }
                    })),
            )
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("gpt-4");
        let resp = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert_eq!(resp.header_cost, Some(0.00123));
        assert_eq!(resp.usage.cost_usd, Some(0.00123));
    }

    /// Verifies HTTP 401 error is surfaced correctly.
    #[tokio::test]
    async fn chat_completion_surfaces_401_unauthorized() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(401).set_body_json(json!({
                "error": {
                    "message": "Invalid API key",
                    "type": "invalid_request_error"
                }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("bad-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("gpt-4");
        let err = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap_err();

        let err_str = err.to_string();
        assert!(
            err_str.contains("401"),
            "Expected 401 in error: {}",
            err_str
        );
    }

    /// Verifies HTTP 429 rate limit error is surfaced correctly.
    #[tokio::test]
    async fn chat_completion_surfaces_429_rate_limit() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(429).set_body_json(json!({
                "error": {
                    "message": "Rate limit exceeded",
                    "type": "rate_limit_error"
                }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("gpt-4");
        let err = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap_err();

        let err_str = err.to_string();
        assert!(
            err_str.contains("429"),
            "Expected 429 in error: {}",
            err_str
        );
        assert!(
            err_str.contains("Rate limit"),
            "Expected rate limit message: {}",
            err_str
        );
    }

    /// Verifies HTTP 500 server error is surfaced correctly.
    #[tokio::test]
    async fn chat_completion_surfaces_500_server_error() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(500).set_body_string("Internal Server Error"))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("gpt-4");
        let err = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap_err();

        let err_str = err.to_string();
        assert!(
            err_str.contains("500"),
            "Expected 500 in error: {}",
            err_str
        );
    }

    /// Verifies missing base_url returns config error.
    #[tokio::test]
    async fn chat_completion_requires_base_url() {
        let cfg = ProviderConfig {
            base_url: None,
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("gpt-4");
        let err = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap_err();

        let err_str = err.to_string();
        assert!(
            err_str.contains("base_url"),
            "Expected base_url error: {}",
            err_str
        );
    }

    /// Verifies response with empty choices array returns empty content.
    #[tokio::test]
    async fn chat_completion_handles_empty_choices() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-empty",
                "choices": [],
                "usage": { "prompt_tokens": 5, "completion_tokens": 0 }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("gpt-4");
        let resp = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert_eq!(resp.content, "");
    }

    /// Verifies request includes optional parameters when set.
    #[tokio::test]
    async fn chat_completion_sends_optional_parameters() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-params",
                "choices": [{ "message": { "content": "response" } }],
                "usage": {}
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ChatRequest::new("gpt-4")
            .message("user", "Hello")
            .temperature(0.7)
            .max_tokens(100);

        let resp = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap();
        assert_eq!(resp.content, "response");
    }

    /// Verifies current and future OpenAI-compatible params can be passed without
    /// adding a new Rust field for every upstream LiteLLM parameter.
    #[tokio::test]
    async fn chat_completion_merges_extra_body_without_overriding_core_fields() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_json(json!({
                "model": "gpt-4",
                "messages": [{ "role": "user", "content": "Hello" }],
                "web_search_options": {},
                "service_tier": "flex",
                "cache_prompt": false,
                "top_logprobs": 3,
                "provider_options": { "reasoning": { "enabled": true } },
                "modalities": ["text"]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-extra",
                "choices": [{ "message": { "content": "response" } }],
                "usage": {}
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ChatRequest::new("gpt-4")
            .message("user", "Hello")
            .extra_body(json_object(json!({
                "web_search_options": {},
                "service_tier": "flex",
                "cache_prompt": false,
                "top_logprobs": 3,
                "provider_options": { "reasoning": { "enabled": true } },
                "modalities": ["text"]
            })));

        let resp = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap();
        assert_eq!(resp.content, "response");
    }

    #[tokio::test]
    async fn chat_completion_rejects_extra_body_core_field_override() {
        let cfg = ProviderConfig {
            base_url: Some("http://127.0.0.1:9".to_string()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ChatRequest::new("gpt-4")
            .message("user", "Hello")
            .extra_body(json_object(json!({ "model": "other-model" })));

        let err = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap_err();

        assert!(
            err.to_string().contains("protected request field `model`"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn chat_completion_rejects_extra_body_internal_keys() {
        let cfg = ProviderConfig {
            base_url: Some("http://127.0.0.1:9".to_string()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ChatRequest::new("gpt-4")
            .message("user", "Hello")
            .extra_body(json_object(json!({ "vector_store_ids": ["vs_123"] })));

        let err = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap_err();

        assert!(
            err.to_string().contains("unsupported internal field"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn chat_completion_rejects_extra_body_response_reasoning_keys() {
        let cfg = ProviderConfig {
            base_url: Some("http://127.0.0.1:9".to_string()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ChatRequest::new("deepseek-reasoner")
            .message("user", "Hello")
            .extra_body(json_object(
                json!({ "reasoning_content": "copied response" }),
            ));

        let err = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap_err();

        assert!(
            err.to_string()
                .contains("unsupported internal field `reasoning_content`"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn chat_completion_omits_empty_extra_body() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_json(json!({
                "model": "gpt-4",
                "messages": [{ "role": "user", "content": "Hello" }]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-empty-extra",
                "choices": [{ "message": { "content": "response" } }],
                "usage": {}
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ChatRequest::new("gpt-4")
            .message("user", "Hello")
            .extra_body(json_object(json!({})));

        let resp = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap();
        assert_eq!(resp.content, "response");
    }

    /// Verifies response with null content field is handled gracefully.
    #[tokio::test]
    async fn chat_completion_handles_null_content() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-null",
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null
                    }
                }],
                "usage": { "prompt_tokens": 5, "completion_tokens": 0 }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("gpt-4");
        let resp = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert_eq!(resp.content, "");
    }

    /// Verifies content arrays are flattened into a single text response.
    #[tokio::test]
    async fn chat_completion_extracts_text_from_content_parts() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-parts",
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": [
                            { "type": "text", "text": "Hello " },
                            { "type": "text", "text": { "value": "from array parts" } },
                            { "type": "image_url", "image_url": { "url": "https://example.com/cat.png" } }
                        ]
                    }
                }],
                "usage": { "prompt_tokens": 12, "completion_tokens": 4 }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("openrouter/openai-compatible");
        let resp = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert_eq!(resp.content, "Hello from array parts");
    }

    /// Verifies reasoning is kept separate from answer content.
    #[tokio::test]
    async fn chat_completion_preserves_reasoning_separately() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-reasoning",
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "reasoning": "Reasoning fallback text"
                    }
                }],
                "usage": { "prompt_tokens": 20, "completion_tokens": 7 }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("moonshotai/kimi-k2.6");
        let resp = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert_eq!(resp.content, "");
        let reasoning = resp.reasoning.unwrap();
        assert_eq!(
            reasoning.text(),
            Some("Reasoning fallback text".to_string())
        );
    }

    /// Verifies reasoning_details are preserved raw instead of becoming content.
    #[tokio::test]
    async fn chat_completion_preserves_reasoning_details() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-reasoning-details",
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "reasoning_details": [
                            { "type": "reasoning.text", "text": "Reasoning " },
                            { "type": "reasoning.text", "text": "details fallback" }
                        ]
                    }
                }],
                "usage": { "prompt_tokens": 24, "completion_tokens": 9 }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("openrouter/openai-compatible");
        let resp = openai_compat::chat(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert_eq!(resp.content, "");
        let details = resp.reasoning.unwrap().details;
        assert_eq!(details.len(), 2);
        assert_eq!(details[0]["text"], "Reasoning ");
        assert_eq!(details[1]["text"], "details fallback");
    }

    #[tokio::test]
    async fn chat_completion_round_trip_omits_reasoning_from_next_request() {
        let first_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-reasoning-roundtrip",
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "final answer",
                        "reasoning_content": "hidden chain"
                    }
                }],
                "usage": {}
            })))
            .mount(&first_server)
            .await;

        let first_cfg = ProviderConfig {
            base_url: Some(first_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let resp = openai_compat::chat(
            &make_client(),
            &first_cfg,
            simple_chat_request("deepseek-reasoner"),
        )
        .await
        .unwrap();
        assert_eq!(resp.content, "final answer");
        assert_eq!(
            resp.reasoning.and_then(|reasoning| reasoning.text()),
            Some("hidden chain".to_string())
        );

        let second_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_json(json!({
                "model": "deepseek-reasoner",
                "messages": [
                    { "role": "user", "content": "Hello" },
                    { "role": "assistant", "content": "final answer" },
                    { "role": "user", "content": "continue" }
                ]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-next",
                "choices": [{ "message": { "content": "next" } }],
                "usage": {}
            })))
            .mount(&second_server)
            .await;

        let second_cfg = ProviderConfig {
            base_url: Some(second_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let next_req = ChatRequest::new("deepseek-reasoner")
            .message("user", "Hello")
            .message("assistant", resp.content)
            .message("user", "continue");
        let next_resp = openai_compat::chat(&make_client(), &second_cfg, next_req)
            .await
            .unwrap();
        assert_eq!(next_resp.content, "next");
    }
    #[tokio::test]
    async fn responses_transport_maps_tools_and_parses_function_calls() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(body_json(json!({
                "model": "gpt-6-astra",
                "input": [{"role":"user","content":"weather"}],
                "tools": [{
                    "type":"function", "name":"weather", "description":"Get weather",
                    "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]},
                    "strict":true
                }],
                "tool_choice":{"type":"function","name":"weather"},
                "reasoning":{"effort":"low"}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id":"resp_1",
                "output":[{"type":"function_call","id":"fc_1","call_id":"call_1","name":"weather","arguments":"{\"city\":\"Haifa\"}"}],
                "usage":{"input_tokens":7,"output_tokens":4,"total_tokens":11,"output_tokens_details":{"reasoning_tokens":2}}
            })))
            .mount(&mock_server).await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".into()),
            ..Default::default()
        };
        let mut req = ChatRequest::new("gpt-6-astra").message("user", "weather");
        req.tools = Some(
            json!([{"type":"function","function":{"name":"weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]},"strict":true}}]),
        );
        req.tool_choice = Some(json!({"type":"function","function":{"name":"weather"}}));
        req.reasoning_effort = Some(json!("low"));
        let response = openai_compat::responses_chat(&make_client(), &cfg, req)
            .await
            .unwrap();
        assert_eq!(response.response_id.as_deref(), Some("resp_1"));
        assert_eq!(response.tool_calls.as_ref().unwrap()[0]["id"], "call_1");
        assert_eq!(
            response.tool_calls.as_ref().unwrap()[0]["function"]["name"],
            "weather"
        );
        assert_eq!(response.usage.thoughts_tokens, Some(2));
    }

    #[tokio::test]
    async fn responses_transport_maps_multimodal_chat_parts() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(body_json(json!({
                "model":"gpt-6-astra",
                "input":[{"role":"user","content":[
                    {"type":"input_text","text":"describe"},
                    {"type":"input_image","image_url":"https://example.test/photo.png"}
                ]}]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id":"resp_vision",
                "output":[{"type":"message","content":[{"type":"output_text","text":"a photo"}]}]
            })))
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".into()),
            ..Default::default()
        };
        let req = ChatRequest::new("gpt-6-astra").message_with_content(
            "user",
            ChatMessageContent::Parts(vec![
                ChatContentPart::Text(ChatContentPartText {
                    kind: "text".into(),
                    text: "describe".into(),
                    cache_control: None,
                }),
                ChatContentPart::ImageUrl(ChatContentPartImageUrl {
                    kind: "image_url".into(),
                    image_url: ChatImageUrl::Object(ChatImageUrlObject {
                        url: "https://example.test/photo.png".into(),
                        detail: None,
                        format: None,
                    }),
                }),
            ]),
        );
        let response = openai_compat::responses_chat(&make_client(), &cfg, req)
            .await
            .unwrap();
        assert_eq!(response.content, "a photo");
    }

    #[tokio::test]
    async fn responses_transport_submits_tool_output_and_structured_format() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(body_json(json!({
                "model":"gpt-6-astra",
                "input":[
                    {"role":"user","content":"weather"},
                    {"role":"assistant","content":""},
                    {"type":"function_call","call_id":"call_1","name":"weather","arguments":"{\"city\":\"Haifa\"}"},
                    {"type":"function_call_output","call_id":"call_1","output":"sunny"}
                ],
                "text":{"format":{"type":"json_schema","name":"answer","schema":{"type":"object"},"strict":true}}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id":"resp_2",
                "output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"{\"answer\":\"sunny\"}"}]}]
            })))
            .mount(&mock_server).await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".into()),
            ..Default::default()
        };
        let mut req = ChatRequest::new("gpt-6-astra").message("user", "weather");
        req.messages.push(ChatMessage { role:"assistant".into(), content:ChatMessageContent::Text(String::new()), name:None, tool_call_id:None, tool_calls:Some(json!([{"id":"call_1","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Haifa\"}"}}])), function_call:None, provider_specific_fields:None });
        req.messages.push(ChatMessage {
            role: "tool".into(),
            content: ChatMessageContent::Text("sunny".into()),
            name: None,
            tool_call_id: Some("call_1".into()),
            tool_calls: None,
            function_call: None,
            provider_specific_fields: None,
        });
        req.response_format = Some(
            json!({"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object"},"strict":true}}),
        );
        let response = openai_compat::responses_chat(&make_client(), &cfg, req)
            .await
            .unwrap();
        assert_eq!(response.content, "{\"answer\":\"sunny\"}");
    }

    #[tokio::test]
    async fn responses_transport_omits_astra_sampling_and_normalizes_effort() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(body_json(json!({
                "model": "gpt-6-astra",
                "input": [{"role":"user","content":"hi"}],
                "reasoning": {"effort":"low"}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id":"resp_sampling",
                "output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]
            })))
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".into()),
            ..Default::default()
        };
        let mut req = ChatRequest::new("gpt-6-astra")
            .message("user", "hi")
            .temperature(0.2);
        req.top_p = Some(0.8);
        req.reasoning_effort = Some(json!("minimal"));
        let response = openai_compat::responses_chat(&make_client(), &cfg, req)
            .await
            .unwrap();
        assert_eq!(response.content, "ok");
    }

    #[tokio::test]
    async fn responses_transport_keeps_sampling_for_other_models() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id":"resp_sampling_legacy",
                "output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]
            })))
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".into()),
            ..Default::default()
        };
        let mut req = ChatRequest::new("gpt-5.5")
            .message("user", "hi")
            .temperature(0.2);
        req.top_p = Some(0.8);
        let response = openai_compat::responses_chat(&make_client(), &cfg, req)
            .await
            .unwrap();
        assert_eq!(response.content, "ok");
        let requests = mock_server.received_requests().await.unwrap();
        let body: Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert!((body["temperature"].as_f64().unwrap() - 0.2).abs() < 1e-6);
        assert!((body["top_p"].as_f64().unwrap() - 0.8).abs() < 1e-6);
    }

    #[tokio::test]
    async fn responses_transport_surfaces_failed_and_incomplete_statuses() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id":"resp_failed",
                "status":"failed",
                "error":{"message":"policy blocked"}
            })))
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".into()),
            ..Default::default()
        };
        let err = openai_compat::responses_chat(
            &make_client(),
            &cfg,
            ChatRequest::new("gpt-6-astra").message("user", "hi"),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("policy blocked"));
    }

    #[tokio::test]
    async fn responses_transport_surfaces_refusal_and_incomplete_errors() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id":"resp_refusal",
                "status":"completed",
                "output":[{"type":"message","content":[{"type":"refusal","refusal":"no"}]}],
                "usage":{"input_tokens":2,"output_tokens":1,"total_tokens":3}
            })))
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".into()),
            ..Default::default()
        };
        let err = openai_compat::responses_chat(
            &make_client(),
            &cfg,
            ChatRequest::new("gpt-6-astra").message("user", "hi"),
        )
        .await
        .unwrap_err();
        match err {
            LiteLLMError::Refusal { text, usage } => {
                assert_eq!(text, "no");
                assert_eq!(usage.total_tokens, Some(3));
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
}

// =============================================================================
// Anthropic Provider Tests
// =============================================================================

mod anthropic_tests {
    use super::*;

    #[tokio::test]
    async fn chat_completion_maps_openai_tool_calls_results_and_tools() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"content": []})))
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };
        let mut req = simple_chat_request("claude-sonnet-5");
        req.messages.push(ChatMessage {
            role: "assistant".into(),
            content: ChatMessageContent::Text(String::new()),
            tool_calls: Some(json!([{
                "id": "call_1", "type": "function",
                "function": {"name": "weather", "arguments": "{\"city\":\"Paris\"}"}
            }])),
            tool_call_id: None,
            ..simple_chat_request("claude-sonnet-5").messages.remove(0)
        });
        req.messages.push(ChatMessage {
            role: "tool".into(),
            tool_call_id: Some("call_1".into()),
            content: ChatMessageContent::Text("sunny".into()),
            tool_calls: None,
            ..simple_chat_request("claude-sonnet-5").messages.remove(0)
        });
        req.tools = Some(json!([
            {
                "type": "function",
                "function": {
                    "name": "weather", "description": "Get weather",
                    "parameters": {"type": "object"}
                }
            },
            {
                "name": "web_search",
                "type": "web_search_20250305",
                "max_uses": 3
            }
        ]));
        req.tool_choice = Some(json!("required"));
        req.parallel_tool_calls = Some(false);

        anthropic::chat(&make_client(), &cfg, req).await.unwrap();

        let requests = mock_server.received_requests().await.unwrap();
        let body: Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(
            body["messages"][1]["content"],
            json!([{
                "type": "tool_use", "id": "call_1", "name": "weather",
                "input": {"city": "Paris"}
            }])
        );
        assert_eq!(
            body["messages"][2],
            json!({
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "sunny"}]
            })
        );
        assert_eq!(
            body["tools"],
            json!([
                {
                    "name": "weather", "description": "Get weather",
                    "input_schema": {"type": "object"}
                },
                {
                    "name": "web_search",
                    "type": "web_search_20250305",
                    "max_uses": 3
                }
            ]),
            "OpenAI function tools translate; native/server tools pass through unchanged"
        );
        assert_eq!(
            body["tool_choice"],
            json!({"type": "any", "disable_parallel_tool_use": true}),
            "Anthropic must receive native tools and tool-call history; parallel_tool_calls=false maps to disable_parallel_tool_use"
        );
    }

    /// Anthropic rejects `disable_parallel_tool_use` on `{type: "none"}`, and a
    /// `tool_choice` without tools.
    #[tokio::test]
    async fn parallel_tool_calls_false_adds_no_flag_anthropic_rejects() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"content": []})))
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };
        let mut none = simple_chat_request("claude-sonnet-5");
        none.tools = Some(json!([{"name": "weather", "input_schema": {"type": "object"}}]));
        none.tool_choice = Some(json!("none"));
        none.parallel_tool_calls = Some(false);
        anthropic::chat(&make_client(), &cfg, none).await.unwrap();

        let mut no_tools = simple_chat_request("claude-sonnet-5");
        no_tools.parallel_tool_calls = Some(false);
        anthropic::chat(&make_client(), &cfg, no_tools)
            .await
            .unwrap();

        let requests = mock_server.received_requests().await.unwrap();
        let bodies: Vec<Value> = requests
            .iter()
            .map(|request| serde_json::from_slice(&request.body).unwrap())
            .collect();
        assert_eq!(bodies[0]["tool_choice"], json!({"type": "none"}));
        assert!(bodies[1].get("tool_choice").is_none());
    }

    /// Verifies successful chat completion extracts text from content blocks.
    #[tokio::test]
    async fn chat_completion_extracts_text_from_content_blocks() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", "test-key"))
            .and(header("anthropic-version", "2023-06-01"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_123",
                "content": [
                    { "type": "text", "text": "Hello! " },
                    { "type": "text", "text": "How can I help?" }
                ],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 8
                }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("claude-3-5-sonnet-20241022");
        let resp = anthropic::chat(&make_client(), &cfg, req).await.unwrap();

        // Text from multiple content blocks should be concatenated
        assert_eq!(resp.content, "Hello! How can I help?");
        // Anthropic uses input_tokens/output_tokens, mapped to prompt/completion
        assert_eq!(resp.usage.prompt_tokens, Some(10));
        assert_eq!(resp.usage.completion_tokens, Some(8));
        assert_eq!(resp.response_id, Some("msg_123".to_string()));
    }

    /// Anthropic `tool_use` content blocks map to OpenAI-shape tool_calls so
    /// consumers can use a single dispatch path across providers.
    #[tokio::test]
    async fn chat_completion_maps_anthropic_tool_use_to_openai_tool_calls() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_tool_1",
                "content": [
                    { "type": "text", "text": "I'll scan that for you." },
                    {
                        "type": "tool_use",
                        "id": "toolu_abc",
                        "name": "run_task",
                        "input": { "name": "nmap", "targets": ["example.com"] }
                    }
                ],
                "usage": { "input_tokens": 5, "output_tokens": 5 }
            })))
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };
        let resp = anthropic::chat(&make_client(), &cfg, simple_chat_request("claude"))
            .await
            .unwrap();
        let calls = resp.tool_calls.expect("tool_calls");
        let arr = calls.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["id"], "toolu_abc");
        assert_eq!(arr[0]["type"], "function");
        assert_eq!(arr[0]["function"]["name"], "run_task");
        let args: serde_json::Value =
            serde_json::from_str(arr[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["name"], "nmap");
        assert_eq!(args["targets"][0], "example.com");
    }

    #[tokio::test]
    async fn chat_completion_extracts_anthropic_thinking_blocks_as_reasoning() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_thinking",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "private reasoning",
                        "signature": "sig_123"
                    },
                    { "type": "text", "text": "visible answer" }
                ],
                "usage": {
                    "input_tokens": 11,
                    "output_tokens": 9
                }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("claude-sonnet-4.5");
        let resp = anthropic::chat(&make_client(), &cfg, req).await.unwrap();

        assert_eq!(resp.content, "visible answer");
        let details = resp.reasoning.unwrap().details;
        assert_eq!(details.len(), 1);
        assert_eq!(details[0]["type"], "thinking");
        assert_eq!(details[0]["thinking"], "private reasoning");
        assert_eq!(details[0]["signature"], "sig_123");
    }

    /// Verifies system messages are extracted and sent separately.
    #[tokio::test]
    async fn chat_completion_handles_system_messages() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_sys",
                "content": [{ "type": "text", "text": "I am helpful" }],
                "usage": { "input_tokens": 20, "output_tokens": 5 }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ChatRequest {
            model: "claude-3-5-sonnet-20241022".to_string(),
            messages: vec![
                chat_message("system", "You are a helpful assistant"),
                chat_message("user", "Hello"),
            ],
            temperature: None,
            max_tokens: None,
            response_format: None,
            max_completion_tokens: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            stop: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            seed: None,
            user: None,
            metadata: None,
            reasoning_effort: None,
            thinking: None,
            extra_body: None,
        };

        let resp = anthropic::chat(&make_client(), &cfg, req).await.unwrap();
        assert_eq!(resp.content, "I am helpful");
    }

    /// Verifies missing API key returns appropriate error.
    #[tokio::test]
    async fn chat_completion_requires_api_key() {
        let mock_server = MockServer::start().await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: None,
            api_key_env: None,
            ..Default::default()
        };

        let req = simple_chat_request("claude-3-5-sonnet-20241022");
        let err = anthropic::chat(&make_client(), &cfg, req)
            .await
            .unwrap_err();

        let err_str = err.to_string();
        assert!(
            err_str.contains("ANTHROPIC_API_KEY") || err_str.contains("api key"),
            "Expected API key error: {}",
            err_str
        );
    }

    /// Verifies HTTP 400 bad request is surfaced correctly.
    #[tokio::test]
    async fn chat_completion_surfaces_400_bad_request() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "max_tokens: must be greater than 0"
                }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("claude-3-5-sonnet-20241022");
        let err = anthropic::chat(&make_client(), &cfg, req)
            .await
            .unwrap_err();

        let err_str = err.to_string();
        assert!(
            err_str.contains("400"),
            "Expected 400 in error: {}",
            err_str
        );
    }

    /// Verifies unsupported role returns config error.
    #[tokio::test]
    async fn chat_completion_rejects_unsupported_role() {
        let mock_server = MockServer::start().await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ChatRequest {
            model: "claude-3-5-sonnet-20241022".to_string(),
            messages: vec![chat_message("function", "result")], // Unsupported by Anthropic
            temperature: None,
            max_tokens: None,
            response_format: None,
            max_completion_tokens: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            stop: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            seed: None,
            user: None,
            metadata: None,
            reasoning_effort: None,
            thinking: None,
            extra_body: None,
        };

        let err = anthropic::chat(&make_client(), &cfg, req)
            .await
            .unwrap_err();

        let err_str = err.to_string();
        assert!(
            err_str.contains("unsupported") && err_str.contains("role"),
            "Expected unsupported role error: {}",
            err_str
        );
    }

    /// Verifies response with only non-text content blocks returns empty string.
    #[tokio::test]
    async fn chat_completion_handles_non_text_content() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_tool",
                "content": [
                    { "type": "tool_use", "id": "tool_123", "name": "calculator" }
                ],
                "usage": { "input_tokens": 10, "output_tokens": 5 }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("claude-3-5-sonnet-20241022");
        let resp = anthropic::chat(&make_client(), &cfg, req).await.unwrap();

        // No text blocks, so content should be empty
        assert_eq!(resp.content, "");
    }

    /// Verifies Anthropic response_format uses the current native
    /// output_config.format API shape for structured-output models.
    #[tokio::test]
    async fn chat_completion_maps_response_format_to_native_output_config() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_json(json!({
                "model": "claude-sonnet-4.5",
                "messages": [{ "role": "user", "content": [{ "type": "text", "text": "Return JSON" }] }],
                "max_tokens": 32000,
                "output_config": {
                    "format": {
                        "type": "json_schema",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "answer": { "type": "string" },
                                "count": { "type": "integer" }
                            },
                            "required": ["answer", "count"]
                        }
                    }
                }
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_json",
                "content": [{ "type": "text", "text": "{\"answer\":\"ok\",\"count\":1}" }],
                "usage": { "input_tokens": 10, "output_tokens": 5 }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ChatRequest::new("claude-sonnet-4.5")
            .message("user", "Return JSON")
            .response_format(json!({
                "type": "json_schema",
                "json_schema": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "answer": { "type": "string" },
                            "count": { "type": "integer" }
                        },
                        "required": ["answer", "count"]
                    }
                }
            }));

        let resp = anthropic::chat(&make_client(), &cfg, req).await.unwrap();
        assert_eq!(resp.content, r#"{"answer":"ok","count":1}"#);
    }

    #[tokio::test]
    async fn chat_completion_rejects_response_format_for_unsupported_anthropic_model() {
        let cfg = ProviderConfig {
            base_url: Some("http://127.0.0.1:9".to_string()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ChatRequest::new("claude-3-5-sonnet-20241022")
            .message("user", "Return JSON")
            .response_format(json!({ "type": "json_object" }));

        let err = anthropic::chat(&make_client(), &cfg, req)
            .await
            .unwrap_err();

        assert!(
            err.to_string().contains("structured-output model"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn chat_completion_rejects_malformed_anthropic_json_schema_response_format() {
        let cfg = ProviderConfig {
            base_url: Some("http://127.0.0.1:9".to_string()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ChatRequest::new("claude-sonnet-4.5")
            .message("user", "Return JSON")
            .response_format(json!({ "type": "json_schema", "json_schema": {} }));

        let err = anthropic::chat(&make_client(), &cfg, req)
            .await
            .unwrap_err();

        assert!(
            err.to_string().contains("json_schema.schema"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn chat_completion_returns_refusal_error_for_anthropic_refusal_stop_reason() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_refusal",
                "stop_reason": "refusal",
                "content": [{ "type": "text", "text": "{\"answer\":\"unsafe\"}" }],
                "usage": { "input_tokens": 10, "output_tokens": 5 }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ChatRequest::new("claude-sonnet-4.5")
            .message("user", "Return JSON")
            .response_format(json!({ "type": "json_object" }));
        let err = anthropic::chat(&make_client(), &cfg, req)
            .await
            .unwrap_err();

        match err {
            LiteLLMError::Refusal { text, usage } => {
                assert_eq!(text, r#"{"answer":"unsafe"}"#);
                assert_eq!(usage.prompt_tokens, Some(10));
                assert_eq!(usage.completion_tokens, Some(5));
            }
            other => panic!("unexpected error: {other}"),
        }
    }

    #[tokio::test]
    async fn chat_completion_returns_truncated_error_for_anthropic_max_tokens_stop_reason() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_truncated",
                "stop_reason": "max_tokens",
                "content": [{ "type": "text", "text": "{\"answer\":\"partial" }],
                "usage": { "input_tokens": 10, "output_tokens": 5 }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ChatRequest::new("claude-sonnet-4.5")
            .message("user", "Return JSON")
            .response_format(json!({ "type": "json_object" }));
        let err = anthropic::chat(&make_client(), &cfg, req)
            .await
            .unwrap_err();

        match err {
            LiteLLMError::Truncated { text, usage } => {
                assert_eq!(text, r#"{"answer":"partial"#);
                assert_eq!(usage.prompt_tokens, Some(10));
                assert_eq!(usage.completion_tokens, Some(5));
            }
            other => panic!("unexpected error: {other}"),
        }
    }

    /// Verifies overloaded (503) error is surfaced correctly.
    #[tokio::test]
    async fn chat_completion_surfaces_503_overloaded() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(503).set_body_json(json!({
                "type": "error",
                "error": {
                    "type": "overloaded_error",
                    "message": "Overloaded"
                }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = simple_chat_request("claude-3-5-sonnet-20241022");
        let err = anthropic::chat(&make_client(), &cfg, req)
            .await
            .unwrap_err();

        let err_str = err.to_string();
        assert!(
            err_str.contains("503"),
            "Expected 503 in error: {}",
            err_str
        );
    }

    /// Verifies `thinking` is forwarded verbatim to the Anthropic request body.
    #[tokio::test]
    async fn chat_completion_forwards_thinking_to_request_body() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_json(json!({
                "model": "claude-sonnet-5",
                "messages": [{ "role": "user", "content": [{ "type": "text", "text": "Hello" }] }],
                "max_tokens": 32000,
                "thinking": { "type": "adaptive" }
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_thinking_fwd",
                "content": [{ "type": "text", "text": "ok" }],
                "usage": { "input_tokens": 5, "output_tokens": 2 }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ChatRequest {
            thinking: Some(json!({ "type": "adaptive" })),
            ..ChatRequest::new("claude-sonnet-5").message("user", "Hello")
        };

        let resp = anthropic::chat(&make_client(), &cfg, req).await.unwrap();
        assert_eq!(resp.content, "ok");
    }

    /// Verifies `reasoning_effort` maps to `output_config.effort`, and that it
    /// coexists with the `output_config.format` produced by `response_format`
    /// when both are set on the same request.
    #[tokio::test]
    async fn chat_completion_maps_reasoning_effort_into_output_config_alongside_response_format() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_json(json!({
                "model": "claude-sonnet-5",
                "messages": [{ "role": "user", "content": [{ "type": "text", "text": "Return JSON" }] }],
                "max_tokens": 32000,
                "output_config": {
                    "format": {
                        "type": "json_schema",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "answer": { "type": "string" }
                            },
                            "required": ["answer"]
                        }
                    },
                    "effort": "high"
                }
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_effort",
                "content": [{ "type": "text", "text": "{\"answer\":\"ok\"}" }],
                "usage": { "input_tokens": 10, "output_tokens": 5 }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ChatRequest {
            reasoning_effort: Some(json!("high")),
            ..ChatRequest::new("claude-sonnet-5")
                .message("user", "Return JSON")
                .response_format(json!({
                    "type": "json_schema",
                    "json_schema": {
                        "schema": {
                            "type": "object",
                            "properties": {
                                "answer": { "type": "string" }
                            },
                            "required": ["answer"]
                        }
                    }
                }))
        };

        let resp = anthropic::chat(&make_client(), &cfg, req).await.unwrap();
        assert_eq!(resp.content, r#"{"answer":"ok"}"#);
    }

    /// Verifies `cache_control` on a text content part reaches the outgoing
    /// Anthropic content block, and that cache token counts in the response
    /// usage are reported and included in `prompt_tokens`.
    #[tokio::test]
    async fn chat_completion_forwards_text_part_cache_control() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_json(json!({
                "model": "claude-3-5-sonnet-20241022",
                "messages": [{
                    "role": "user",
                    "content": [{
                        "type": "text",
                        "text": "Long context to cache",
                        "cache_control": { "type": "ephemeral" }
                    }]
                }],
                "max_tokens": 32000
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_cache",
                "content": [{ "type": "text", "text": "ok" }],
                "usage": {
                    "input_tokens": 5,
                    "cache_read_input_tokens": 100,
                    "cache_creation_input_tokens": 20,
                    "output_tokens": 2
                }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let content = ChatMessageContent::Parts(vec![ChatContentPart::Text(ChatContentPartText {
            kind: "text".into(),
            text: "Long context to cache".to_string(),
            cache_control: Some(json!({ "type": "ephemeral" })),
        })]);

        let req =
            ChatRequest::new("claude-3-5-sonnet-20241022").message_with_content("user", content);

        let resp = anthropic::chat(&make_client(), &cfg, req).await.unwrap();
        assert_eq!(resp.content, "ok");
        assert_eq!(resp.usage.cache_read_input_tokens, Some(100));
        assert_eq!(resp.usage.cache_creation_input_tokens, Some(20));
        assert_eq!(resp.usage.prompt_tokens, Some(125));
    }
}

// =============================================================================
// Embedding Tests
// =============================================================================

mod embedding_tests {
    use super::*;
    use litellm_rust::types::EmbeddingRequest;

    /// Verifies embeddings are extracted correctly from response.
    #[tokio::test]
    async fn embeddings_extracts_vectors() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [
                    { "embedding": [0.1, 0.2, 0.3] },
                    { "embedding": [0.4, 0.5, 0.6] }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "total_tokens": 10
                }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = EmbeddingRequest {
            model: "text-embedding-ada-002".to_string(),
            input: json!(["Hello", "World"]),
            extra_body: None,
        };

        let resp = openai_compat::embeddings(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert_eq!(resp.vectors.len(), 2);
        assert_eq!(resp.vectors[0], vec![0.1, 0.2, 0.3]);
        assert_eq!(resp.vectors[1], vec![0.4, 0.5, 0.6]);
        assert_eq!(resp.usage.prompt_tokens, Some(10));
    }

    /// Verifies single string input is accepted.
    #[tokio::test]
    async fn embeddings_accepts_single_string() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{ "embedding": [0.1, 0.2, 0.3] }],
                "usage": { "prompt_tokens": 5 }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = EmbeddingRequest {
            model: "text-embedding-ada-002".to_string(),
            input: json!("Single input text"),
            extra_body: None,
        };

        let resp = openai_compat::embeddings(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert_eq!(resp.vectors.len(), 1);
    }
}

// =============================================================================
// Image Generation Tests
// =============================================================================

mod image_generation_tests {
    use super::*;
    use litellm_rust::types::ImageRequest;

    /// Verifies image generation extracts URLs and revised prompts.
    #[tokio::test]
    async fn image_generation_extracts_images() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/images/generations"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [
                    {
                        "url": "https://example.com/image1.png",
                        "revised_prompt": "A beautiful sunset over mountains"
                    },
                    {
                        "b64_json": "aGVsbG8=",
                        "revised_prompt": "A beautiful sunset"
                    }
                ]
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ImageRequest {
            model: "dall-e-3".to_string(),
            prompt: "A sunset".to_string(),
            n: Some(2),
            size: Some("1024x1024".to_string()),
            quality: None,
            background: None,
            extra_body: None,
        };

        let resp = openai_compat::image_generation(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert_eq!(resp.images.len(), 2);
        assert_eq!(
            resp.images[0].url,
            Some("https://example.com/image1.png".to_string())
        );
        assert_eq!(
            resp.images[0].revised_prompt,
            Some("A beautiful sunset over mountains".to_string())
        );
        assert_eq!(resp.images[1].b64_json, Some("aGVsbG8=".to_string()));
    }

    /// Verifies image generation handles empty data array.
    #[tokio::test]
    async fn image_generation_handles_empty_response() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/images/generations"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": []
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ImageRequest {
            model: "dall-e-3".to_string(),
            prompt: "A sunset".to_string(),
            n: None,
            size: None,
            quality: None,
            background: None,
            extra_body: None,
        };

        let resp = openai_compat::image_generation(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert!(resp.images.is_empty());
    }
}

// =============================================================================
// Gemini Chat (tool calling) Tests
// =============================================================================

mod gemini_chat_tests {
    use super::*;

    #[tokio::test]
    async fn chat_completion_maps_generation_options_and_function_tools() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/models/gemini-3-flash-preview:generateContent"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}}]
            })))
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };
        let mut req = simple_chat_request("gemini-3-flash-preview");
        req.max_completion_tokens = Some(25);
        req.top_p = Some(0.8);
        req.stop = Some(json!(["STOP"]));
        // Full JSON Schema shape (additionalProperties) that Gemini's
        // OpenAPI-subset `responseSchema` field would reject with 400.
        req.response_format = Some(json!({
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                    "additionalProperties": false
                }
            }
        }));
        // Some(true) must pass through — OpenAI-style callers send it by default.
        req.parallel_tool_calls = Some(true);
        req.tools = Some(json!([{
            "type": "function",
            "function": {
                "name": "weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": false
                },
                "strict": true
            }
        }]));

        gemini::chat(&make_client(), &cfg, req).await.unwrap();

        let requests = mock_server.received_requests().await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(
            body,
            json!({
                "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
                "generationConfig": {
                    "maxOutputTokens": 25,
                    "topP": 0.8f32,
                    "stopSequences": ["STOP"],
                    "responseMimeType": "application/json",
                    "responseJsonSchema": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"],
                        "additionalProperties": false
                    }
                },
                "tools": [{"functionDeclarations": [{
                    "name": "weather",
                    "description": "Get weather",
                    "parametersJsonSchema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                        "additionalProperties": false
                    }
                }]}]
            }),
            "Gemini must receive generation options, responseJsonSchema, and \
             parametersJsonSchema function declarations (strict flag dropped)"
        );
    }

    /// Gemini `functionCall` parts map to OpenAI-shape tool_calls so consumers
    /// can use a single dispatch path across providers. Gemini supplies no call
    /// ids, so they are synthesized as `call_<part_idx>` — note the text part at
    /// index 0 means the first (and only) call here is `call_1`, not `call_0`.
    #[tokio::test]
    async fn chat_completion_maps_gemini_function_call_to_openai_tool_calls() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/models/gemini-2.5-flash:generateContent"))
            .and(header("x-goog-api-key", "test-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "parts": [
                            { "text": "I'll scan that for you." },
                            {
                                "functionCall": {
                                    "name": "run_task",
                                    "args": { "name": "nmap", "targets": ["example.com"] }
                                }
                            }
                        ]
                    }
                }],
                "usageMetadata": {
                    "promptTokenCount": 5,
                    "candidatesTokenCount": 5,
                    "totalTokenCount": 10
                }
            })))
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };
        let resp = gemini::chat(
            &make_client(),
            &cfg,
            simple_chat_request("gemini-2.5-flash"),
        )
        .await
        .unwrap();
        let calls = resp.tool_calls.expect("tool_calls populated");
        let arr = calls.as_array().expect("array");
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["type"], "function");
        // Part 0 is text, part 1 is the functionCall -> synthesized id `call_1`.
        assert_eq!(arr[0]["id"], "call_1");
        assert_eq!(arr[0]["function"]["name"], "run_task");
        // arguments is a JSON string (OpenAI convention) — parse it.
        let args: serde_json::Value =
            serde_json::from_str(arr[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["name"], "nmap");
        assert_eq!(args["targets"][0], "example.com");
    }

    /// A Gemini response with no `functionCall` parts leaves `tool_calls` as None.
    #[tokio::test]
    async fn chat_completion_omits_gemini_tool_calls_when_absent() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/models/gemini-2.5-flash:generateContent"))
            .and(header("x-goog-api-key", "test-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": { "parts": [ { "text": "just text, no calls" } ] }
                }],
                "usageMetadata": {
                    "promptTokenCount": 3,
                    "candidatesTokenCount": 3,
                    "totalTokenCount": 6
                }
            })))
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };
        let resp = gemini::chat(
            &make_client(),
            &cfg,
            simple_chat_request("gemini-2.5-flash"),
        )
        .await
        .unwrap();
        assert!(resp.tool_calls.is_none());
    }

    /// A Gemini answer that was cut or blocked part-way must not look complete.
    #[tokio::test]
    async fn chat_completion_errors_on_gemini_partial_answers() {
        let mut outcomes = Vec::new();
        for (finish_reason, thought) in [
            ("MAX_TOKENS", false),
            ("MAX_TOKENS", true),
            ("SAFETY", false),
        ] {
            let mock_server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/models/gemini-2.5-flash:generateContent"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "candidates": [{
                        "content": { "parts": [{ "text": "partial", "thought": thought }] },
                        "finishReason": finish_reason
                    }],
                    "usageMetadata": { "totalTokenCount": 3 }
                })))
                .mount(&mock_server)
                .await;
            let cfg = ProviderConfig {
                base_url: Some(mock_server.uri()),
                api_key: Some("test-key".to_string()),
                ..Default::default()
            };
            let result = gemini::chat(
                &make_client(),
                &cfg,
                simple_chat_request("gemini-2.5-flash"),
            )
            .await;
            outcomes.push(match result {
                Ok(response) => format!("Ok({:?})", response.content),
                Err(LiteLLMError::Truncated { text, usage }) => {
                    format!("Truncated({text:?}, {:?})", usage.total_tokens)
                }
                Err(LiteLLMError::Refusal { text, usage }) => {
                    format!("Refusal({text:?}, {:?})", usage.total_tokens)
                }
                Err(other) => format!("{other:?}"),
            });
        }
        assert_eq!(
            outcomes,
            [
                r#"Truncated("partial", Some(3))"#,
                r#"Truncated("", Some(3))"#,
                r#"Refusal("partial", Some(3))"#,
            ]
        );
    }

    /// Regression: a safety-blocked Gemini chat must surface an error instead of
    /// silently returning empty content. Covers both block shapes: a blocked
    /// prompt (`promptFeedback.blockReason`, no candidates) and a blocked
    /// generation (blocking `finishReason` on a candidate with no text parts).
    #[tokio::test]
    async fn chat_completion_errors_on_gemini_safety_block() {
        for (body, expected_fragment) in [
            (
                json!({
                    "promptFeedback": { "blockReason": "SAFETY" },
                    "usageMetadata": { "promptTokenCount": 8, "totalTokenCount": 8 }
                }),
                "prompt blocked by Gemini safety filters (SAFETY)",
            ),
            (
                json!({
                    "candidates": [{
                        "content": { "role": "model", "parts": [
                            { "text": "(internal reasoning)", "thought": true }
                        ] },
                        "finishReason": "SAFETY"
                    }],
                    "usageMetadata": {
                        "promptTokenCount": 8,
                        "candidatesTokenCount": 0,
                        "totalTokenCount": 8
                    }
                }),
                "response blocked by Gemini safety filters (SAFETY)",
            ),
        ] {
            let mock_server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/models/gemini-2.5-flash:generateContent"))
                .and(header("x-goog-api-key", "test-key"))
                .respond_with(ResponseTemplate::new(200).set_body_json(body))
                .mount(&mock_server)
                .await;
            let cfg = ProviderConfig {
                base_url: Some(mock_server.uri()),
                api_key: Some("test-key".to_string()),
                ..Default::default()
            };
            let err = gemini::chat(
                &make_client(),
                &cfg,
                simple_chat_request("gemini-2.5-flash"),
            )
            .await
            .expect_err("safety block must error, not return empty content");
            match err {
                LiteLLMError::Refusal { text, .. } => {
                    assert!(text.contains(expected_fragment), "got: {text}");
                }
                other => panic!("expected Refusal, got: {other:?}"),
            }
        }
    }
}

// =============================================================================
// Gemini Image Generation Tests
// =============================================================================

mod gemini_image_generation_tests {
    use super::*;
    use litellm_rust::types::ImageRequest;

    /// Verifies Gemini native image generation uses generateContent with response_modalities
    /// and extracts base64 from candidates[].content.parts[].inlineData.data
    #[tokio::test]
    async fn gemini_native_image_generation() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path(
                "/models/gemini-2.0-flash-preview-image-generation:generateContent",
            ))
            .and(header("x-goog-api-key", "test-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": "iVBORw0KGgoAAAANSUhEUg=="
                                }
                            },
                            {
                                "text": "Here is the generated image."
                            }
                        ]
                    }
                }],
                "usageMetadata": {
                    "promptTokenCount": 12,
                    "candidatesTokenCount": 1,
                    "totalTokenCount": 13
                }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ImageRequest {
            model: "gemini-2.0-flash-preview-image-generation".to_string(),
            prompt: "A cartoon banana".to_string(),
            n: Some(1),
            size: None,
            quality: None,
            background: None,
            extra_body: None,
        };

        let resp = gemini::image_generation(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert_eq!(resp.images.len(), 1);
        assert_eq!(
            resp.images[0].b64_json,
            Some("iVBORw0KGgoAAAANSUhEUg==".to_string())
        );
        assert_eq!(resp.images[0].mime_type, Some("image/png".to_string()));
        assert_eq!(resp.usage.prompt_tokens, Some(12));
        assert_eq!(resp.usage.total_tokens, Some(13));
    }

    /// Verifies Imagen model uses predict endpoint and extracts from predictions[].bytesBase64Encoded
    #[tokio::test]
    async fn gemini_imagen_image_generation() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/models/imagen-3.0-generate-002:predict"))
            .and(header("x-goog-api-key", "test-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "predictions": [
                    { "bytesBase64Encoded": "AAAA", "mimeType": "image/png" },
                    { "bytesBase64Encoded": "BBBB", "mimeType": "image/png" }
                ]
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ImageRequest {
            model: "imagen-3.0-generate-002".to_string(),
            prompt: "A sunset".to_string(),
            n: Some(2),
            size: None,
            quality: None,
            background: None,
            extra_body: None,
        };

        let resp = gemini::image_generation(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert_eq!(resp.images.len(), 2);
        assert_eq!(resp.images[0].b64_json, Some("AAAA".to_string()));
        assert_eq!(resp.images[1].b64_json, Some("BBBB".to_string()));
    }
}

// =============================================================================
// Gemini Image Editing Tests
// =============================================================================

mod gemini_image_editing_tests {
    use super::*;
    use litellm_rust::types::{ImageEditRequest, ImageInputData};
    use wiremock::matchers::body_json;

    /// Verifies image editing with base64 input sends correct request body
    /// and extracts output images with mime_type.
    #[tokio::test]
    async fn image_editing_with_b64_input() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path(
                "/models/gemini-2.0-flash-preview-image-generation:generateContent",
            ))
            .and(header("x-goog-api-key", "test-key"))
            .and(body_json(json!({
                "contents": [{
                    "role": "user",
                    "parts": [
                        { "text": "Make the sky purple" },
                        { "inline_data": { "mime_type": "image/png", "data": "aW5wdXQ=" } }
                    ]
                }],
                "generationConfig": {
                    "response_modalities": ["IMAGE", "TEXT"]
                }
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "parts": [{
                            "inlineData": {
                                "mimeType": "image/jpeg",
                                "data": "b3V0cHV0"
                            }
                        }]
                    }
                }],
                "usageMetadata": {
                    "promptTokenCount": 258,
                    "candidatesTokenCount": 1,
                    "totalTokenCount": 259
                }
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ImageEditRequest {
            model: "gemini-2.0-flash-preview-image-generation".to_string(),
            prompt: "Make the sky purple".to_string(),
            images: vec![ImageInputData {
                b64_json: Some("aW5wdXQ=".to_string()),
                url: None,
                mime_type: Some("image/png".to_string()),
            }],
            n: None,
            size: None,
        };

        let resp = gemini::image_editing(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert_eq!(resp.images.len(), 1);
        assert_eq!(resp.images[0].b64_json, Some("b3V0cHV0".to_string()));
        assert_eq!(resp.images[0].mime_type, Some("image/jpeg".to_string()));
        assert_eq!(resp.usage.prompt_tokens, Some(258));
    }

    /// Verifies image editing with URL input uses file_data reference.
    #[tokio::test]
    async fn image_editing_with_url_input() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path(
                "/models/gemini-2.0-flash-preview-image-generation:generateContent",
            ))
            .and(body_json(json!({
                "contents": [{
                    "role": "user",
                    "parts": [
                        { "text": "Add a hat" },
                        {
                            "file_data": {
                                "mime_type": "image/png",
                                "file_uri": "https://example.com/photo.png"
                            }
                        }
                    ]
                }],
                "generationConfig": {
                    "response_modalities": ["IMAGE", "TEXT"]
                }
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "parts": [{
                            "inlineData": {
                                "mimeType": "image/png",
                                "data": "ZWRpdGVk"
                            }
                        }]
                    }
                }],
                "usageMetadata": {}
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ImageEditRequest {
            model: "gemini-2.0-flash-preview-image-generation".to_string(),
            prompt: "Add a hat".to_string(),
            images: vec![ImageInputData {
                b64_json: None,
                url: Some("https://example.com/photo.png".to_string()),
                mime_type: None,
            }],
            n: None,
            size: None,
        };

        let resp = gemini::image_editing(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert_eq!(resp.images.len(), 1);
        assert_eq!(resp.images[0].b64_json, Some("ZWRpdGVk".to_string()));
    }

    /// Verifies image editing with multiple input images.
    #[tokio::test]
    async fn image_editing_with_multiple_images() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path(
                "/models/gemini-2.0-flash-preview-image-generation:generateContent",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "parts": [
                            { "inlineData": { "mimeType": "image/png", "data": "img1" } },
                            { "inlineData": { "mimeType": "image/webp", "data": "img2" } }
                        ]
                    }
                }],
                "usageMetadata": {}
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ImageEditRequest {
            model: "gemini-2.0-flash-preview-image-generation".to_string(),
            prompt: "Combine these images".to_string(),
            images: vec![
                ImageInputData {
                    b64_json: Some("YQ==".to_string()),
                    url: None,
                    mime_type: Some("image/png".to_string()),
                },
                ImageInputData {
                    b64_json: Some("Yg==".to_string()),
                    url: None,
                    mime_type: Some("image/jpeg".to_string()),
                },
            ],
            n: None,
            size: None,
        };

        let resp = gemini::image_editing(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert_eq!(resp.images.len(), 2);
        assert_eq!(resp.images[0].mime_type, Some("image/png".to_string()));
        assert_eq!(resp.images[1].mime_type, Some("image/webp".to_string()));
    }

    /// Verifies image editing with empty response returns empty images vec.
    #[tokio::test]
    async fn image_editing_empty_response() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path(
                "/models/gemini-2.0-flash-preview-image-generation:generateContent",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "parts": [{ "text": "I cannot edit this image." }]
                    }
                }],
                "usageMetadata": {}
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ImageEditRequest {
            model: "gemini-2.0-flash-preview-image-generation".to_string(),
            prompt: "Edit this".to_string(),
            images: vec![ImageInputData {
                b64_json: Some("aW1n".to_string()),
                url: None,
                mime_type: Some("image/png".to_string()),
            }],
            n: None,
            size: None,
        };

        let resp = gemini::image_editing(&make_client(), &cfg, req)
            .await
            .unwrap();

        assert!(resp.images.is_empty());
    }

    /// Verifies missing input data returns config error.
    #[tokio::test]
    async fn image_editing_requires_image_data() {
        let mock_server = MockServer::start().await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = ImageEditRequest {
            model: "gemini-2.0-flash-preview-image-generation".to_string(),
            prompt: "Edit".to_string(),
            images: vec![ImageInputData {
                b64_json: None,
                url: None,
                mime_type: None,
            }],
            n: None,
            size: None,
        };

        let err = gemini::image_editing(&make_client(), &cfg, req)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("b64_json or url"));
    }
}

// =============================================================================
// Video Generation Tests
// =============================================================================

mod video_generation_tests {
    use super::*;
    use litellm_rust::providers::openai_compat::VideoGenerationOptions;
    use litellm_rust::types::VideoRequest;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;

    /// Verifies video generation polls until completion.
    #[tokio::test]
    async fn video_generation_polls_until_complete() {
        let mock_server = MockServer::start().await;
        let poll_count = Arc::new(AtomicU32::new(0));
        let poll_count_clone = poll_count.clone();

        // Initial video creation request
        Mock::given(method("POST"))
            .and(path("/videos"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "vid_123"
            })))
            .mount(&mock_server)
            .await;

        // Status polling - first returns processing, then completed
        Mock::given(method("GET"))
            .and(path("/videos/vid_123"))
            .respond_with(move |_: &wiremock::Request| {
                let count = poll_count_clone.fetch_add(1, Ordering::SeqCst);
                if count < 1 {
                    ResponseTemplate::new(200).set_body_json(json!({
                        "status": "processing"
                    }))
                } else {
                    ResponseTemplate::new(200).set_body_json(json!({
                        "status": "completed"
                    }))
                }
            })
            .mount(&mock_server)
            .await;

        // Content fetch
        Mock::given(method("GET"))
            .and(path("/videos/vid_123/content"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(b"fake video content"))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = VideoRequest {
            model: "sora".to_string(),
            prompt: "A cat".to_string(),
            seconds: Some(5),
            size: None,
        };

        let options = VideoGenerationOptions {
            max_poll_attempts: 10,
            poll_interval_secs: 0, // No delay for tests
        };

        let resp = openai_compat::video_generation_with_options(&make_client(), &cfg, req, options)
            .await
            .unwrap();

        // Should have polled at least twice (processing, then completed)
        assert!(poll_count.load(Ordering::SeqCst) >= 2);
        assert!(resp.video_url.is_some());
        assert!(resp
            .video_url
            .unwrap()
            .starts_with("data:video/mp4;base64,"));
    }

    /// A gateway that needs a custom header needs it on every request of the job.
    #[tokio::test]
    async fn video_generation_sends_extra_headers_on_every_request() {
        let mock_server = MockServer::start().await;
        for (verb, url_path, response) in [
            ("POST", "/videos", json!({"id": "vid_123"})),
            ("GET", "/videos/vid_123", json!({"status": "completed"})),
            ("GET", "/videos/vid_123/content", json!("video")),
        ] {
            Mock::given(method(verb))
                .and(path(url_path))
                .respond_with(ResponseTemplate::new(200).set_body_json(response))
                .mount(&mock_server)
                .await;
        }
        let cfg = ProviderConfig::default()
            .with_base_url(mock_server.uri())
            .with_api_key("test-key")
            .with_header("x-gateway", "team-a");
        let req = VideoRequest {
            model: "sora".to_string(),
            prompt: "A cat".to_string(),
            seconds: None,
            size: None,
        };

        openai_compat::video_generation(&make_client(), &cfg, req)
            .await
            .unwrap();

        let requests = mock_server.received_requests().await.unwrap();
        let sent: Vec<_> = requests
            .iter()
            .map(|r| {
                let header = |name: &str| r.headers.get(name).and_then(|v| v.to_str().ok());
                (r.url.path(), header("x-gateway"), header("authorization"))
            })
            .collect();
        let expected = ["/videos", "/videos/vid_123", "/videos/vid_123/content"]
            .map(|url_path| (url_path, Some("team-a"), Some("Bearer test-key")));
        assert_eq!(sent, expected, "path, extra header and auth per request");
    }

    /// An HTTP error body is not video content.
    #[tokio::test]
    async fn video_generation_rejects_content_download_http_error() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/videos"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": "vid_123"})))
            .mount(&mock_server)
            .await;
        Mock::given(method("GET"))
            .and(path("/videos/vid_123"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "status": "completed"
            })))
            .mount(&mock_server)
            .await;
        Mock::given(method("GET"))
            .and(path("/videos/vid_123/content"))
            .respond_with(ResponseTemplate::new(404).set_body_string("expired"))
            .mount(&mock_server)
            .await;
        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };
        let req = VideoRequest {
            model: "sora".to_string(),
            prompt: "A cat".to_string(),
            seconds: None,
            size: None,
        };
        let options = VideoGenerationOptions {
            max_poll_attempts: 1,
            poll_interval_secs: 0,
        };

        let result =
            openai_compat::video_generation_with_options(&make_client(), &cfg, req, options).await;
        assert!(
            result.is_err(),
            "an HTTP 404 body must not become a successful MP4: {result:?}"
        );
    }

    /// Verifies video generation fails after max poll attempts.
    #[tokio::test]
    async fn video_generation_times_out_after_max_attempts() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/videos"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "vid_timeout"
            })))
            .mount(&mock_server)
            .await;

        // Always return processing
        Mock::given(method("GET"))
            .and(path("/videos/vid_timeout"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "status": "processing"
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = VideoRequest {
            model: "sora".to_string(),
            prompt: "A cat".to_string(),
            seconds: None,
            size: None,
        };

        let options = VideoGenerationOptions {
            max_poll_attempts: 3,
            poll_interval_secs: 0,
        };

        let err = openai_compat::video_generation_with_options(&make_client(), &cfg, req, options)
            .await
            .unwrap_err();

        let err_str = err.to_string();
        assert!(
            err_str.contains("timed out") || err_str.contains("3 attempts"),
            "Expected timeout error: {}",
            err_str
        );
    }

    /// Verifies video generation surfaces failure status.
    #[tokio::test]
    async fn video_generation_surfaces_failure() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/videos"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "vid_fail"
            })))
            .mount(&mock_server)
            .await;

        Mock::given(method("GET"))
            .and(path("/videos/vid_fail"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "status": "failed",
                "error": "Content policy violation"
            })))
            .mount(&mock_server)
            .await;

        let cfg = ProviderConfig {
            base_url: Some(mock_server.uri()),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        };

        let req = VideoRequest {
            model: "sora".to_string(),
            prompt: "Something bad".to_string(),
            seconds: None,
            size: None,
        };

        let options = VideoGenerationOptions {
            max_poll_attempts: 10,
            poll_interval_secs: 0,
        };

        let err = openai_compat::video_generation_with_options(&make_client(), &cfg, req, options)
            .await
            .unwrap_err();

        let err_str = err.to_string();
        assert!(
            err_str.contains("Content policy"),
            "Expected policy error: {}",
            err_str
        );
    }
}

// =============================================================================
// Gemini streaming, embeddings, and thinking tests
// =============================================================================

mod gemini_stream_embedding_thinking_tests {
    use super::*;
    use futures_util::StreamExt;
    use litellm_rust::config::ProviderKind;
    use litellm_rust::types::EmbeddingRequest;
    use litellm_rust::LiteLLM;
    use wiremock::matchers::{body_partial_json, query_param};

    fn gemini_client(server: &MockServer) -> LiteLLM {
        LiteLLM::new().unwrap().with_provider(
            "gemini",
            ProviderConfig {
                kind: ProviderKind::Gemini,
                base_url: Some(server.uri()),
                api_key: Some("test-key".to_string()),
                ..Default::default()
            },
        )
    }

    #[tokio::test]
    async fn stream_completion_streams_gemini_sse() {
        let mock_server = MockServer::start().await;
        let sse = concat!(
            "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[",
            "{\"text\":\"Thinking.\",\"thought\":true},{\"text\":\"Hello\"}]}}],",
            "\"usageMetadata\":{\"promptTokenCount\":4,\"totalTokenCount\":4}}\r\n\r\n",
            "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[",
            "{\"text\":\" world\"}]},\"finishReason\":\"STOP\"}],",
            "\"usageMetadata\":{\"promptTokenCount\":4,\"candidatesTokenCount\":2,",
            "\"thoughtsTokenCount\":3,\"totalTokenCount\":9}}\r\n\r\n",
        );
        Mock::given(method("POST"))
            .and(path("/models/gemini-2.5-flash:streamGenerateContent"))
            .and(query_param("alt", "sse"))
            .and(header("x-goog-api-key", "test-key"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&mock_server)
            .await;

        let chunks: Vec<_> = gemini_client(&mock_server)
            .stream_completion(simple_chat_request("gemini/gemini-2.5-flash"))
            .await
            .unwrap()
            .map(|chunk| chunk.unwrap())
            .collect()
            .await;

        let text: String = chunks.iter().map(|c| c.content.as_str()).collect();
        assert_eq!(text, "Hello world");
        assert_eq!(
            chunks[0].reasoning.as_ref().and_then(|r| r.text()),
            Some("Thinking.".to_string())
        );
        assert!(
            chunks[0].usage.is_none(),
            "usage only on the finishing chunk"
        );
        let usage = chunks[1].usage.as_ref().expect("usage on last chunk");
        assert_eq!(usage.prompt_tokens, Some(4));
        assert_eq!(usage.thoughts_tokens, Some(3));
        assert_eq!(usage.total_tokens, Some(9));
    }

    #[tokio::test]
    async fn embedding_embeds_gemini_inputs() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/models/gemini-embedding-001:embedContent"))
            .and(header("x-goog-api-key", "test-key"))
            .and(body_json(
                json!({ "content": { "parts": [{ "text": "Hello" }] } }),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "embedding": { "values": [0.5, 0.6] }
            })))
            .expect(1)
            .mount(&mock_server)
            .await;
        Mock::given(method("POST"))
            .and(path("/models/gemini-embedding-001:batchEmbedContents"))
            .and(header("x-goog-api-key", "test-key"))
            .and(body_json(json!({
                "requests": [
                    {
                        "model": "models/gemini-embedding-001",
                        "content": { "parts": [{ "text": "Hello" }] },
                        "taskType": "RETRIEVAL_DOCUMENT"
                    },
                    {
                        "model": "models/gemini-embedding-001",
                        "content": { "parts": [{ "text": "World" }] },
                        "taskType": "RETRIEVAL_DOCUMENT"
                    }
                ]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "embeddings": [
                    { "values": [0.1, 0.2] },
                    { "values": [0.3, 0.4] }
                ],
                "usageMetadata": { "promptTokenCount": 2 }
            })))
            .expect(1)
            .mount(&mock_server)
            .await;

        let client = gemini_client(&mock_server);
        let single = client
            .embedding(EmbeddingRequest {
                model: "gemini/gemini-embedding-001".to_string(),
                input: json!("Hello"),
                extra_body: None,
            })
            .await
            .unwrap();
        assert_eq!(single.vectors, vec![vec![0.5, 0.6]]);

        let mut extra_body = serde_json::Map::new();
        extra_body.insert("taskType".to_string(), json!("RETRIEVAL_DOCUMENT"));
        let resp = client
            .embedding(EmbeddingRequest {
                model: "gemini/gemini-embedding-001".to_string(),
                input: json!(["Hello", "World"]),
                extra_body: Some(extra_body),
            })
            .await
            .unwrap();

        assert_eq!(resp.vectors, vec![vec![0.1, 0.2], vec![0.3, 0.4]]);
        assert_eq!(resp.usage.prompt_tokens, Some(2));
    }

    /// `reasoning_effort` becomes a `thinkingLevel` enum value on Gemini 3+ and
    /// a `thinkingBudget` on Gemini 2.x, which does not accept `thinkingLevel`.
    /// `minimal` is `LOW` on Gemini 3 (the live API rejected `MINIMAL` on
    /// Flash), and `none` on `gemini-2.5-pro` is its 128-token minimum (the
    /// live API rejected 0). Thought parts come back as `reasoning`.
    #[tokio::test]
    async fn completion_maps_reasoning_effort_to_gemini_thinking_config() {
        let mock_server = MockServer::start().await;
        let response = json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "Plan.", "thought": true },
                        { "text": "Answer." }
                    ]
                }
            }]
        });
        let cases = [
            (
                "gemini-3-flash-preview",
                "minimal",
                json!({ "thinkingLevel": "LOW", "includeThoughts": true }),
            ),
            (
                "gemini-2.5-pro",
                "none",
                json!({ "thinkingBudget": 128, "includeThoughts": false }),
            ),
            (
                "gemini-4-neon",
                "xhigh",
                json!({ "thinkingLevel": "XHIGH", "includeThoughts": true }),
            ),
        ];
        for (model, _, thinking_config) in &cases {
            Mock::given(method("POST"))
                .and(path(format!("/models/{model}:generateContent")))
                .and(body_partial_json(json!({
                    "generationConfig": { "thinkingConfig": thinking_config }
                })))
                .respond_with(ResponseTemplate::new(200).set_body_json(&response))
                .expect(1)
                .mount(&mock_server)
                .await;
        }

        let client = gemini_client(&mock_server);
        for (model, effort, _) in cases {
            let mut req = simple_chat_request(&format!("gemini/{model}"));
            req.reasoning_effort = Some(json!(effort));
            let resp = client.completion(req).await.unwrap();
            assert_eq!(resp.content, "Answer.");
            assert_eq!(
                resp.reasoning.and_then(|r| r.text()),
                Some("Plan.".to_string())
            );
        }
    }
}

// =============================================================================
// LiteLLM client defaults
// =============================================================================

mod client_default_tests {
    use super::*;
    use futures_util::StreamExt;
    use litellm_rust::config::ProviderKind;
    use litellm_rust::LiteLLM;
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn client(provider: &str, kind: ProviderKind, base_url: String) -> LiteLLM {
        LiteLLM::new().unwrap().with_provider(
            provider,
            ProviderConfig::default()
                .with_kind(kind)
                .with_base_url(base_url)
                .with_api_key("test-key"),
        )
    }

    /// The embedded registry is 6.5 MB of JSON: every client used to parse and hold
    /// its own copy.
    #[test]
    fn clients_share_one_embedded_registry() {
        let (a, b) = (LiteLLM::new().unwrap(), LiteLLM::new().unwrap());
        assert!(
            std::ptr::eq(a.registry(), b.registry()),
            "two clients must share one embedded registry"
        );
    }

    async fn advance_clock(secs: u64) {
        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(secs)).await;
        tokio::time::resume();
    }

    /// The default client used to end every call after 60 s in total, also a
    /// stream that still delivered tokens.
    #[tokio::test]
    async fn default_client_limits_the_idle_time_and_not_the_total_time() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let client = client("openai", ProviderKind::OpenAICompatible, base_url);

        let (stream, mut server) = tokio::join!(
            client.stream_completion(simple_chat_request("openai/gpt-4o")),
            async {
                let (mut server, _) = listener.accept().await.unwrap();
                let _ = server.read(&mut [0_u8; 4096]).await.unwrap();
                server
                    .write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"one\"}}]}\n\n")
                    .await
                    .unwrap();
                server
            }
        );
        let mut stream = stream.unwrap();
        assert_eq!(stream.next().await.unwrap().unwrap().content, "one");

        advance_clock(61).await;
        server
            .write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"two\"}}]}\n\n")
            .await
            .unwrap();
        let chunk = stream.next().await.unwrap();
        assert!(
            matches!(&chunk, Ok(chunk) if chunk.content == "two"),
            "a stream that makes progress must survive 60 s, got {chunk:?}"
        );

        let (chunk, ()) = tokio::join!(stream.next(), advance_clock(601));
        assert!(
            matches!(&chunk, Some(Err(_))),
            "a silent server must time out, got {chunk:?}"
        );
    }

    /// The crate used to send `max_tokens: 1024` and then fail the call with
    /// `Truncated` when the answer reached it.
    #[tokio::test]
    async fn anthropic_default_max_tokens_is_the_model_limit() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "content": [{ "type": "text", "text": "ok" }]
            })))
            .mount(&mock_server)
            .await;
        let client = client("anthropic", ProviderKind::Anthropic, mock_server.uri());
        let model_limit = client.registry().models["claude-opus-4-8"].max_output_tokens;

        for model in ["anthropic/claude-opus-4-8", "anthropic/not-in-registry"] {
            client.completion(simple_chat_request(model)).await.unwrap();
        }

        let sent: Vec<Value> = mock_server
            .received_requests()
            .await
            .unwrap()
            .iter()
            .map(|r| r.body_json::<Value>().unwrap()["max_tokens"].clone())
            .collect();
        assert_eq!(
            sent,
            [json!(model_limit.unwrap()), json!(32_000)],
            "max_tokens for a known and an unknown model"
        );
    }
}
