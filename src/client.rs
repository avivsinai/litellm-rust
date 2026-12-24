use crate::config::{Config, ProviderConfig, ProviderKind};
use crate::error::{LiteLLMError, Result};
use crate::providers::{anthropic, gemini, openai_compat};
use crate::registry::Registry;
use crate::router::{resolve_model, ResolvedModel};
use crate::stream::ChatStream;
use crate::types::{
    ChatRequest, ChatResponse, EmbeddingRequest, EmbeddingResponse, ImageEditRequest, ImageRequest,
    ImageResponse, VideoRequest, VideoResponse,
};
use reqwest::Client;
use std::time::Duration;

const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// The longest time without a byte from the server. A non-streaming answer sends
/// nothing until it is complete, so this is also its limit.
const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(600);

#[derive(Debug, Clone)]
pub struct LiteLLM {
    config: Config,
    client: Client,
    registry: Registry,
}

impl LiteLLM {
    /// The default HTTP client gives up after 10 s without a connection or 600 s
    /// without data, and has no limit on the total time of a call or stream. Use
    /// [`with_client`](Self::with_client) for other limits.
    pub fn new() -> Result<Self> {
        let registry = Registry::load_embedded()?;
        Ok(Self {
            config: Config::default(),
            client: Client::builder()
                .connect_timeout(DEFAULT_CONNECT_TIMEOUT)
                .read_timeout(DEFAULT_READ_TIMEOUT)
                .build()
                .map_err(LiteLLMError::from)?,
            registry,
        })
    }

    pub fn with_default_provider(mut self, provider: impl Into<String>) -> Self {
        self.config.default_provider = Some(provider.into());
        self
    }

    pub fn with_provider(mut self, name: impl Into<String>, config: ProviderConfig) -> Self {
        self.config.providers.insert(name.into(), config);
        self
    }

    pub fn with_client(mut self, client: Client) -> Self {
        self.client = client;
        self
    }

    pub fn registry(&self) -> &Registry {
        &self.registry
    }

    pub async fn completion(&self, mut req: ChatRequest) -> Result<ChatResponse> {
        let resolved = self.resolve_chat(&mut req)?;
        dispatch_chat(&self.client, resolved, req).await
    }

    pub async fn stream_completion(&self, mut req: ChatRequest) -> Result<ChatStream> {
        let resolved = self.resolve_chat(&mut req)?;
        match resolved.config.kind {
            ProviderKind::OpenAICompatible => {
                openai_compat::chat_stream(&self.client, &resolved.config, req).await
            }
            ProviderKind::OpenAIResponses => {
                openai_compat::responses_chat_stream(&self.client, &resolved.config, req).await
            }
            ProviderKind::Anthropic => {
                anthropic::chat_stream(&self.client, &resolved.config, req).await
            }
            ProviderKind::Gemini => gemini::chat_stream(&self.client, &resolved.config, req).await,
        }
    }

    /// Resolves the model. Anthropic requires `max_tokens`, so a request without a
    /// limit gets the model's published one.
    fn resolve_chat(&self, req: &mut ChatRequest) -> Result<ResolvedModel> {
        let resolved = resolve_model(&req.model, &self.config)?;
        req.model = resolved.model.clone();
        if resolved.config.kind == ProviderKind::Anthropic
            && req.max_tokens.or(req.max_completion_tokens).is_none()
        {
            req.max_tokens = self
                .registry
                .get(&req.model)
                .and_then(|model| model.max_output_tokens);
        }
        Ok(resolved)
    }

    pub async fn embedding(&self, mut req: EmbeddingRequest) -> Result<EmbeddingResponse> {
        let resolved = resolve_model(&req.model, &self.config)?;
        req.model = resolved.model.clone();
        match resolved.config.kind {
            ProviderKind::OpenAICompatible => {
                openai_compat::embeddings(&self.client, &resolved.config, req).await
            }
            ProviderKind::OpenAIResponses => Err(LiteLLMError::Unsupported(
                "embeddings are not part of the Responses transport".into(),
            )),
            ProviderKind::Gemini => gemini::embeddings(&self.client, &resolved.config, req).await,
            ProviderKind::Anthropic => Err(LiteLLMError::Unsupported(
                "embeddings not supported for provider".into(),
            )),
        }
    }

    pub async fn image_generation(&self, mut req: ImageRequest) -> Result<ImageResponse> {
        let resolved = resolve_model(&req.model, &self.config)?;
        req.model = resolved.model.clone();
        match resolved.config.kind {
            ProviderKind::OpenAICompatible => {
                openai_compat::image_generation(&self.client, &resolved.config, req).await
            }
            ProviderKind::OpenAIResponses => Err(LiteLLMError::Unsupported(
                "image generation is not part of the Responses transport".into(),
            )),
            ProviderKind::Gemini => {
                gemini::image_generation(&self.client, &resolved.config, req).await
            }
            _ => Err(LiteLLMError::Unsupported(
                "image generation not supported for provider".into(),
            )),
        }
    }

    pub async fn image_editing(&self, mut req: ImageEditRequest) -> Result<ImageResponse> {
        let resolved = resolve_model(&req.model, &self.config)?;
        req.model = resolved.model.clone();
        match resolved.config.kind {
            ProviderKind::OpenAICompatible | ProviderKind::OpenAIResponses => Err(
                LiteLLMError::Unsupported("image editing not supported for provider".into()),
            ),
            ProviderKind::Gemini => {
                gemini::image_editing(&self.client, &resolved.config, req).await
            }
            _ => Err(LiteLLMError::Unsupported(
                "image editing not supported for provider".into(),
            )),
        }
    }

    pub async fn video_generation(&self, mut req: VideoRequest) -> Result<VideoResponse> {
        let resolved = resolve_model(&req.model, &self.config)?;
        req.model = resolved.model.clone();
        match resolved.config.kind {
            ProviderKind::OpenAICompatible => {
                openai_compat::video_generation(&self.client, &resolved.config, req).await
            }
            ProviderKind::OpenAIResponses => Err(LiteLLMError::Unsupported(
                "video generation is not part of the Responses transport".into(),
            )),
            ProviderKind::Gemini => {
                gemini::video_generation(&self.client, &resolved.config, req).await
            }
            _ => Err(LiteLLMError::Unsupported(
                "video generation not supported for provider".into(),
            )),
        }
    }

    /// Accepts `model` as `"model"` or `"provider/model"`.
    pub fn estimate_cost(&self, model: &str, input_tokens: u32, output_tokens: u32) -> Option<f64> {
        self.registry
            .estimate_cost(model, input_tokens, output_tokens)
    }

    /// See [`Registry::estimate_cost_with_cache`] for the token-accounting
    /// contract: `input_tokens` must exclude `cache_read_tokens` and
    /// `cache_creation_tokens`. `Usage::prompt_tokens` includes both, so subtract
    /// them first.
    pub fn estimate_cost_with_cache(
        &self,
        model: &str,
        input_tokens: u32,
        output_tokens: u32,
        cache_read_tokens: u32,
        cache_creation_tokens: u32,
    ) -> Option<f64> {
        self.registry.estimate_cost_with_cache(
            model,
            input_tokens,
            output_tokens,
            cache_read_tokens,
            cache_creation_tokens,
        )
    }
}

async fn dispatch_chat(
    client: &Client,
    resolved: ResolvedModel,
    req: ChatRequest,
) -> Result<ChatResponse> {
    match resolved.config.kind {
        ProviderKind::OpenAICompatible => openai_compat::chat(client, &resolved.config, req).await,
        ProviderKind::OpenAIResponses => {
            openai_compat::responses_chat(client, &resolved.config, req).await
        }
        ProviderKind::Anthropic => anthropic::chat(client, &resolved.config, req).await,
        ProviderKind::Gemini => gemini::chat(client, &resolved.config, req).await,
    }
}
