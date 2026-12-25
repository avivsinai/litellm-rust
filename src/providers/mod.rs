use crate::config::{ProviderConfig, ProviderKind};
use crate::error::{LiteLLMError, Result};
use reqwest::{Client, Method, RequestBuilder, Response};
use serde_json::{Map, Value};
use std::env;

pub mod anthropic;
pub mod gemini;
pub mod openai_compat;

pub fn resolve_api_key(cfg: &ProviderConfig) -> Result<Option<String>> {
    if cfg.no_auth {
        return Ok(None);
    }
    if let Some(key) = cfg.api_key.clone() {
        return Ok(Some(key));
    }
    if let Some(env_key) = cfg.api_key_env.as_deref() {
        let key =
            env::var(env_key).map_err(|_| LiteLLMError::MissingApiKey(env_key.to_string()))?;
        return Ok(Some(key));
    }
    Err(LiteLLMError::MissingApiKey("<unset>".into()))
}

/// Starts a request with the auth of `kind` and the configured extra headers.
/// `path` is relative to the base URL, or an absolute URL that the provider sent.
///
/// `kind` is an argument because direct callers of a provider function may leave
/// `cfg.kind` at its default.
pub(crate) fn request(
    client: &Client,
    cfg: &ProviderConfig,
    kind: ProviderKind,
    method: Method,
    path: &str,
) -> Result<RequestBuilder> {
    let base = cfg
        .base_url
        .as_deref()
        .ok_or_else(|| LiteLLMError::Config("base_url required".into()))?;
    let key = resolve_api_key(cfg)?;
    let builder = if path.starts_with("http") {
        client.request(method, path)
    } else {
        client.request(method, format!("{}/{path}", base.trim_end_matches('/')))
    };
    let mut builder = match (kind, key) {
        (ProviderKind::OpenAICompatible | ProviderKind::OpenAIResponses, Some(key)) => {
            builder.bearer_auth(key)
        }
        (ProviderKind::OpenAICompatible | ProviderKind::OpenAIResponses, None) => builder,
        (ProviderKind::Anthropic, Some(key)) => builder
            .header("x-api-key", key)
            .header("anthropic-version", anthropic::DEFAULT_VERSION),
        (ProviderKind::Anthropic, None) => {
            return Err(LiteLLMError::MissingApiKey("ANTHROPIC_API_KEY".into()))
        }
        (ProviderKind::Gemini, Some(key)) => builder.header("x-goog-api-key", key),
        (ProviderKind::Gemini, None) => {
            return Err(LiteLLMError::MissingApiKey("GEMINI_API_KEY".into()))
        }
    };
    for (k, v) in &cfg.extra_headers {
        builder = builder.header(k, v);
    }
    Ok(builder)
}

/// Sends a streaming request once and returns the response if its status is a success.
pub(crate) async fn open_stream(builder: RequestBuilder) -> Result<Response> {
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
    Ok(resp)
}

pub(crate) fn merge_extra_body(
    body: &mut Value,
    extra_body: Option<&Map<String, Value>>,
    protected_fields: &[&str],
) -> Result<()> {
    let Some(extra_body) = extra_body else {
        return Ok(());
    };
    let body_map = body
        .as_object_mut()
        .ok_or_else(|| LiteLLMError::Config("request body must be a JSON object".into()))?;

    for (key, value) in extra_body {
        if protected_fields.iter().any(|field| *field == key) {
            return Err(LiteLLMError::Config(format!(
                "extra_body cannot override protected request field `{key}`"
            )));
        }
        if is_denied_extra_body_key(key) {
            return Err(LiteLLMError::Config(format!(
                "extra_body contains unsupported internal field `{key}`"
            )));
        }
        body_map.insert(key.clone(), value.clone());
    }

    Ok(())
}

fn is_denied_extra_body_key(key: &str) -> bool {
    key.starts_with("litellm_")
        || matches!(
            key,
            "vector_store_id"
                | "vector_store_ids"
                | "extra_body"
                | "extra_headers"
                | "extra_query"
                | "reasoning"
                | "reasoning_content"
                | "reasoning_details"
        )
}
