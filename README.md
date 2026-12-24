# litellm-rust

[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/avivsinai/litellm-rust/badge)](https://scorecard.dev/viewer/?uri=github.com/avivsinai/litellm-rust)
[![CI](https://github.com/avivsinai/litellm-rust/actions/workflows/ci.yml/badge.svg)](https://github.com/avivsinai/litellm-rust/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/litellm-rust.svg)](https://crates.io/crates/litellm-rust)
[![docs.rs](https://docs.rs/litellm-rust/badge.svg)](https://docs.rs/litellm-rust)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust: 1.88+](https://img.shields.io/badge/rust-1.88%2B-orange.svg)](https://www.rust-lang.org/)

Minimal Rust SDK port of [LiteLLM](https://github.com/BerriAI/litellm) (library only). Provides a unified interface for chat, embeddings, images, and video across multiple LLM providers.

> **Note**: This project is under active development. APIs may change.

## Features

- **Unified client** for OpenAI-compatible, Anthropic, Gemini, xAI, and Z.AI providers
- **Chat completions** with streaming (SSE) support
- **Tool calling** — model-requested function calls surfaced on `ChatResponse.tool_calls` in OpenAI shape (Anthropic `tool_use` and Gemini `functionCall` normalized through the same shape)
- **Text embeddings**
- **Image generation** (OpenAI DALL-E / GPT Image)
- **Video generation** (Gemini Veo, OpenAI Sora)
- **Model routing** with `provider/model` format
- **Automatic retry** with exponential backoff or the provider's `retry-after` (a `retry-after` above 30 s fails at once); a POST is not re-sent once its connection was made and then failed
- **Cost tracking** via response headers
- **Embedded model registry** with pricing and context window data
- **Daily model registry refreshes** from LiteLLM's canonical catalog

## Supported Providers

| Provider | Chat | Streaming | Embeddings | Images | Video |
|----------|------|-----------|------------|--------|-------|
| OpenAI-compatible | yes | yes | yes | yes | yes |
| Anthropic | yes | yes | - | - | - |
| Gemini | yes | - | - | yes | yes |
| xAI | yes | yes | - | - | - |
| Z.AI | yes | yes | - | - | - |

## Installation

Prefer [crates.io](https://crates.io/crates/litellm-rust). The published crate is **litellm-rust** `0.5.1`.

```bash
cargo add litellm-rust
```

Or add it to your `Cargo.toml`:

```toml
[dependencies]
litellm-rust = "0.5.1"
```

This is a library crate (no CLI). There is no `cargo install` binary.

To depend on unreleased `main` instead of the crates.io release:

```toml
[dependencies]
litellm-rust = { git = "https://github.com/avivsinai/litellm-rust" }
```

## Quick Start

### Astra Responses transport

Tool-enabled Astra requests use the opt-in `OpenAIResponses` provider kind. Keep
the existing `OpenAICompatible` kind for Chat Completions and for cheaper or
image models. Responses requests use `max_completion_tokens` (mapped to
`max_output_tokens`); `max_tokens` is rejected. Streaming function-call items
are exposed in each chunk's `raw` field so callers can accumulate argument
deltas and send the resulting `ChatRequest` tool output with its `call_id`.

```rust
let client = LiteLLM::new()?.with_provider(
    "astra",
    ProviderConfig::default()
        .with_kind(ProviderKind::OpenAIResponses)
        .with_base_url("https://api.openai.com/v1")
        .with_api_key_env("OPENAI_API_KEY"),
);

let response = client
    .completion(ChatRequest::new("astra/gpt-6-astra").message("user", "hello"))
    .await?;
```

```rust
use litellm_rust::{
    LiteLLM, ProviderConfig, ProviderKind,
    ChatRequest, EmbeddingRequest, ImageRequest, VideoRequest,
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let client = LiteLLM::new()?
        .with_provider(
            "openai",
            ProviderConfig::default()
                .with_kind(ProviderKind::OpenAICompatible)
                .with_api_key_env("OPENAI_API_KEY"),
        )
        .with_provider(
            "gemini",
            ProviderConfig::default()
                .with_kind(ProviderKind::Gemini)
                .with_api_key_env("GEMINI_API_KEY"),
        );

    let resp = client
        .completion(ChatRequest::new("openai/gpt-4o").message("user", "hello"))
        .await?;
    println!("{}", resp.content);

    let embed = client
        .embedding(EmbeddingRequest {
            model: "openai/text-embedding-3-small".to_string(),
            input: serde_json::json!("hello"),
            extra_body: None,
        })
        .await?;
    println!("{} vectors", embed.vectors.len());

    let images = client
        .image_generation(ImageRequest {
            model: "openai/gpt-image-1.5".to_string(),
            prompt: "A cozy cabin in snow".to_string(),
            n: Some(1),
            size: None,
            quality: None,
            background: None,
            extra_body: None,
        })
        .await?;
    println!("{} images", images.images.len());

    let video = client
        .video_generation(VideoRequest {
            model: "openai/sora-2-pro".to_string(),
            prompt: "Drone flyover".to_string(),
            seconds: Some(5),
            size: None,
        })
        .await?;
    println!("video url: {:?}", video.video_url);

    Ok(())
}
```

## Streaming

```rust
use futures_util::StreamExt;
use litellm_rust::{LiteLLM, ChatRequest};

# async fn run() -> anyhow::Result<()> {
let client = LiteLLM::new()?;
let mut stream = client
    .stream_completion(ChatRequest::new("openai/gpt-4o").message("user", "hello"))
    .await?;
while let Some(chunk) = stream.next().await {
    let chunk = chunk?;
    print!("{}", chunk.content);
}
# Ok(())
# }
```

## Provider Configuration

Set API keys via environment variables:

| Variable | Provider |
|----------|----------|
| `OPENAI_API_KEY` | OpenAI |
| `ANTHROPIC_API_KEY` | Anthropic |
| `GEMINI_API_KEY` | Google Gemini |
| `OPENROUTER_API_KEY` | OpenRouter |
| `XAI_API_KEY` | xAI / Grok |
| `ZAI_API_KEY` | Z.AI / GLM |

Model routing uses `provider/model` format (e.g., `openai/gpt-4o`, `openrouter/anthropic/claude-sonnet-4-5`).

## Minimum Supported Rust Version

The MSRV is **Rust 1.88**. This is verified in CI.

## Notes

- xAI uses OpenAI-compatible endpoints. Configure provider `xai` with base URL `https://api.x.ai/v1` and `XAI_API_KEY`.
- Z.AI uses OpenAI-compatible endpoints. The built-in `zai` route uses `https://api.z.ai/api/paas/v4` and `ZAI_API_KEY`.
- Model IDs are passed through to providers rather than allow-listed. The embedded registry is used for pricing and context metadata and is refreshed daily by an automated pull request that merges itself once validation CI passes; failed refreshes surface as a GitHub issue and retry the next day.
- A chat answer that hits the output limit returns `LiteLLMError::Truncated`, and a filtered or refused answer returns `LiteLLMError::Refusal`. Both carry the partial (or refusal) text and the usage. A stream yields its chunks first and then ends with the same error. A provider error in the middle of a stream, or a stream that closes before the provider finished, ends with `LiteLLMError::Http`.
- The default HTTP client gives up after 10 s without a connection or 600 s without data. It has no limit on the total time. A non-streaming answer sends no data until it is complete, so stream long answers, or set your own limits with `LiteLLM::with_client`.
- Anthropic requires `max_tokens`. If a request has no limit, the client sends the model's `max_output_tokens` from the embedded registry, or 32,000 for a model that is not in it.
- This crate intentionally excludes LiteLLM proxy/server features.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and guidelines.

## License

[MIT](LICENSE) - This project is a Rust port of [LiteLLM](https://github.com/BerriAI/litellm) by Berri AI (also MIT licensed).
