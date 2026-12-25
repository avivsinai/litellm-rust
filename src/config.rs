use std::collections::HashMap;
use std::fmt;

#[derive(Debug, Clone, Default)]
pub struct Config {
    pub default_provider: Option<String>,
    pub providers: HashMap<String, ProviderConfig>,
}

#[derive(Clone, Default)]
pub struct ProviderConfig {
    pub base_url: Option<String>,
    pub api_key_env: Option<String>,
    pub api_key: Option<String>,
    pub kind: ProviderKind,
    pub no_auth: bool,
    pub extra_headers: HashMap<String, String>,
}

/// Shows that a key is set and the header names, but no key and no header value.
impl fmt::Debug for ProviderConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProviderConfig")
            .field("base_url", &self.base_url)
            .field("api_key_env", &self.api_key_env)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("kind", &self.kind)
            .field("no_auth", &self.no_auth)
            .field("extra_headers", &self.extra_headers.keys())
            .finish()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ProviderKind {
    #[default]
    OpenAICompatible,
    /// OpenAI-compatible provider using the `/responses` wire API for chat.
    OpenAIResponses,
    Anthropic,
    Gemini,
}

impl ProviderConfig {
    pub fn with_base_url(mut self, base: impl Into<String>) -> Self {
        self.base_url = Some(base.into());
        self
    }

    pub fn with_api_key_env(mut self, env: impl Into<String>) -> Self {
        self.api_key_env = Some(env.into());
        self
    }

    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    pub fn with_kind(mut self, kind: ProviderKind) -> Self {
        self.kind = kind;
        self
    }

    pub fn with_no_auth(mut self, no_auth: bool) -> Self {
        self.no_auth = no_auth;
        self
    }

    pub fn with_header(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_headers.insert(key.into(), value.into());
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_output_holds_no_credential() {
        let provider = ProviderConfig::default()
            .with_api_key("value-of-key")
            .with_header("x-auth", "value-of-header");
        let shown = format!("{provider:?}");
        assert!(!shown.contains("value-of"), "{shown}");
        assert!(shown.contains("x-auth"), "{shown}");
    }
}
