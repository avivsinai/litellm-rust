use crate::error::{LiteLLMError, Result};
use reqwest::header::{HeaderMap, RETRY_AFTER};
use reqwest::StatusCode;
use std::time::Duration;
use tokio::time::sleep;

/// Maximum buffer size for SSE streaming (16MB)
pub const MAX_SSE_BUFFER_SIZE: usize = 16 * 1024 * 1024;

/// Default retry configuration
pub const DEFAULT_MAX_RETRIES: u32 = 3;
pub const DEFAULT_INITIAL_BACKOFF_MS: u64 = 1000;
pub const DEFAULT_MAX_BACKOFF_MS: u64 = 30000;
pub const DEFAULT_BACKOFF_MULTIPLIER: f64 = 2.0;

/// Configuration for retry behavior
#[derive(Debug, Clone)]
pub struct RetryConfig {
    /// Maximum number of retry attempts
    pub max_retries: u32,
    /// Initial backoff duration in milliseconds
    pub initial_backoff_ms: u64,
    /// Maximum backoff duration in milliseconds
    pub max_backoff_ms: u64,
    /// Multiplier for exponential backoff
    pub backoff_multiplier: f64,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: DEFAULT_MAX_RETRIES,
            initial_backoff_ms: DEFAULT_INITIAL_BACKOFF_MS,
            max_backoff_ms: DEFAULT_MAX_BACKOFF_MS,
            backoff_multiplier: DEFAULT_BACKOFF_MULTIPLIER,
        }
    }
}

impl RetryConfig {
    /// Calculate backoff duration for a given attempt number
    fn backoff_duration(&self, attempt: u32) -> Duration {
        let backoff_ms =
            (self.initial_backoff_ms as f64) * self.backoff_multiplier.powi(attempt as i32);
        let clamped_ms = backoff_ms.min(self.max_backoff_ms as f64) as u64;
        Duration::from_millis(clamped_ms)
    }
}

/// The `retry-after` header in seconds. Its HTTP-date form is ignored.
fn retry_after_secs(headers: &HeaderMap) -> Option<u64> {
    headers.get(RETRY_AFTER)?.to_str().ok()?.trim().parse().ok()
}

/// Determines if a status code is retryable. 529 is Anthropic's "overloaded".
fn is_retryable_status(status: StatusCode) -> bool {
    matches!(status.as_u16(), 408 | 429 | 502 | 503 | 504 | 529)
}

/// Send a JSON request and parse the response.
///
/// This function includes retry logic with exponential backoff for transient failures.
pub async fn send_json<T: serde::de::DeserializeOwned>(
    req: reqwest::RequestBuilder,
) -> Result<(T, HeaderMap)> {
    send_json_with_retry(req, &RetryConfig::default()).await
}

/// Send a JSON request with custom retry configuration.
///
/// Requests with streaming bodies cannot be replayed and are sent only once.
pub async fn send_json_with_retry<T: serde::de::DeserializeOwned>(
    req: reqwest::RequestBuilder,
    retry_config: &RetryConfig,
) -> Result<(T, HeaderMap)> {
    let Some(replayable) = req.try_clone() else {
        return send_json_once(req).await;
    };

    with_retry(retry_config, || async {
        replayable
            .try_clone()
            .ok_or_else(|| LiteLLMError::Config("request body is not replayable".into()))
    })
    .await
}

/// Execute a request once without retries.
pub async fn send_json_once<T: serde::de::DeserializeOwned>(
    req: reqwest::RequestBuilder,
) -> Result<(T, HeaderMap)> {
    let resp = req.send().await.map_err(LiteLLMError::from)?;

    let status = resp.status();
    let headers = resp.headers().clone();

    if !status.is_success() {
        let text = resp.text().await.map_err(LiteLLMError::from)?;
        let trimmed = text.lines().take(20).collect::<Vec<_>>().join("\n");
        return Err(LiteLLMError::http(format!(
            "http {}: {}",
            status.as_u16(),
            trimmed
        )));
    }

    let parsed = resp.json().await.map_err(map_json_error)?;
    Ok((parsed, headers))
}

/// Helper to execute a request-building closure with retry logic.
///
/// The closure should build and return a fresh RequestBuilder for each attempt.
///
/// Retries 408, 429, 502, 503, 504 and 529 answers after the `retry-after` seconds
/// or the exponential backoff. If `retry-after` is longer than `max_backoff_ms`,
/// a safe method (such as a video status GET) waits `max_backoff_ms`, and any
/// other request returns the error at once. After a send error, a request
/// that is not a safe method (such as a paid POST) is sent again only if the
/// connection was never made. Client timeouts are never retried.
pub async fn with_retry<T, F, Fut>(
    retry_config: &RetryConfig,
    mut build_request: F,
) -> Result<(T, HeaderMap)>
where
    T: serde::de::DeserializeOwned,
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<reqwest::RequestBuilder>>,
{
    let mut last_error = None;

    for attempt in 0..=retry_config.max_retries {
        let (client, req) = build_request().await?.build_split();
        let req = req?;
        let is_safe = req.method().is_safe();

        match client.execute(req).await {
            Ok(response) => {
                let status = response.status();
                let headers = response.headers().clone();

                if status.is_success() {
                    let parsed = response.json().await.map_err(map_json_error)?;
                    return Ok((parsed, headers));
                }

                let text = response.text().await.map_err(LiteLLMError::from)?;

                let retry_after = retry_after_secs(&headers);
                let max_delay = Duration::from_millis(retry_config.max_backoff_ms);
                let mut delay = retry_after.map_or_else(
                    || retry_config.backoff_duration(attempt),
                    Duration::from_secs,
                );
                if is_safe {
                    // Giving up on a status poll would lose the paid job behind it.
                    delay = delay.min(max_delay);
                }
                if is_retryable_status(status)
                    && attempt < retry_config.max_retries
                    && delay <= max_delay
                {
                    sleep(delay).await;
                    last_error = Some(LiteLLMError::http(format!(
                        "http {}: {}",
                        status.as_u16(),
                        text.lines().take(5).collect::<Vec<_>>().join("\n")
                    )));
                    continue;
                }

                let trimmed = text.lines().take(20).collect::<Vec<_>>().join("\n");
                let wait =
                    retry_after.map_or_else(String::new, |s| format!(" (retry-after {s} s)"));
                return Err(LiteLLMError::http(format!(
                    "http {}{wait}: {}",
                    status.as_u16(),
                    trimmed
                )));
            }
            Err(e) => {
                // After a timeout or a dropped connection the provider may have already
                // run the request, so re-sending could duplicate work and cost.
                if e.is_timeout() || !(is_safe || e.is_connect()) {
                    return Err(LiteLLMError::from(e));
                }

                if attempt < retry_config.max_retries {
                    let backoff = retry_config.backoff_duration(attempt);
                    sleep(backoff).await;
                    last_error = Some(LiteLLMError::from(e));
                    continue;
                }
                return Err(LiteLLMError::from(e));
            }
        }
    }

    Err(last_error.unwrap_or_else(|| LiteLLMError::http("max retries exceeded")))
}

fn map_json_error(err: reqwest::Error) -> LiteLLMError {
    if err.is_timeout() {
        let message = if err.is_decode() {
            "request timed out while reading response body"
        } else {
            "request timed out"
        };

        return LiteLLMError::Http {
            message: message.into(),
            source: Some(Box::new(err)),
        };
    }

    LiteLLMError::Parse(err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn with_retry_does_not_retry_client_timeout() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"value": "ok"}))
                    .set_delay(Duration::from_millis(200)),
            )
            .expect(1)
            .mount(&server)
            .await;

        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(50))
            .build()
            .unwrap();
        let config = RetryConfig {
            max_retries: 3,
            ..RetryConfig::default()
        };

        let err = with_retry::<TestPayload, _, _>(&config, || {
            let url = format!("{}/", server.uri());
            let client = client.clone();
            async move { Ok(client.get(url)) }
        })
        .await
        .unwrap_err();

        match err {
            LiteLLMError::Http { source, .. } => {
                let reqwest_err = source
                    .as_ref()
                    .and_then(|s| s.downcast_ref::<reqwest::Error>())
                    .expect("source should be a reqwest error");
                assert!(
                    reqwest_err.is_timeout(),
                    "expected a client timeout, got: {reqwest_err}"
                );
            }
            other => panic!("expected timeout error, got {other:?}"),
        }

        server.verify().await;
    }

    /// A server that got the whole request may have run and billed it, even if it
    /// then drops the connection without an answer.
    #[tokio::test]
    async fn with_retry_resends_a_post_only_when_the_connection_was_never_made() {
        let dropping = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dropping_url = format!("http://{}/", dropping.local_addr().unwrap());
        tokio::spawn(async move {
            loop {
                let (mut stream, _) = dropping.accept().await.unwrap();
                let _ = stream.read(&mut [0_u8; 1024]).await;
            }
        });
        let closed = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let refused_url = format!("http://{}/", closed.local_addr().unwrap());
        drop(closed);

        let config = RetryConfig {
            max_retries: 3,
            initial_backoff_ms: 0,
            ..RetryConfig::default()
        };
        let client = reqwest::Client::new();
        for (case, method, url, expected_sends) in [
            ("dropped POST", reqwest::Method::POST, &dropping_url, 1),
            ("dropped GET", reqwest::Method::GET, &dropping_url, 4),
            ("refused POST", reqwest::Method::POST, &refused_url, 4),
        ] {
            let mut sends = 0;
            with_retry::<TestPayload, _, _>(&config, || {
                sends += 1;
                let req = client.request(method.clone(), url);
                async move { Ok(req) }
            })
            .await
            .unwrap_err();
            assert_eq!(sends, expected_sends, "sends for a {case}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn with_retry_waits_for_retry_after_or_fails_at_once_above_max_backoff() {
        // Without this the pool's idle timer would also move the paused clock.
        let client = reqwest::Client::builder()
            .pool_idle_timeout(None)
            .build()
            .unwrap();
        for (method, status, retry_after, expected_secs, retried) in [
            ("POST", 429, "0", 0, true),
            ("POST", 503, "30", 30, true),
            ("POST", 429, "3600", 0, false),
            // A video status poll must not lose the paid job.
            ("GET", 429, "3600", 30, true),
        ] {
            let server = wiremock::MockServer::start().await;
            wiremock::Mock::given(wiremock::matchers::method(method))
                .respond_with(
                    wiremock::ResponseTemplate::new(status)
                        .insert_header("retry-after", retry_after),
                )
                .up_to_n_times(1)
                .mount(&server)
                .await;
            wiremock::Mock::given(wiremock::matchers::method(method))
                .respond_with(
                    wiremock::ResponseTemplate::new(200)
                        .set_body_json(serde_json::json!({"value": "ok"})),
                )
                .mount(&server)
                .await;

            let started = tokio::time::Instant::now();
            let result =
                send_json::<TestPayload>(client.request(method.parse().unwrap(), server.uri()))
                    .await;
            assert_eq!(
                started.elapsed().as_secs(),
                expected_secs,
                "wait after a {status} to a {method} with retry-after: {retry_after}"
            );
            match result {
                Ok(_) => assert!(retried),
                Err(err) => {
                    assert!(!retried, "{err}");
                    assert_eq!(
                        err.to_string(),
                        "http error: http 429 (retry-after 3600 s): "
                    );
                }
            }
        }
    }

    #[test]
    fn retry_config_backoff_calculation() {
        let config = RetryConfig {
            max_retries: 3,
            initial_backoff_ms: 1000,
            max_backoff_ms: 10000,
            backoff_multiplier: 2.0,
        };

        assert_eq!(config.backoff_duration(0), Duration::from_millis(1000));
        assert_eq!(config.backoff_duration(1), Duration::from_millis(2000));
        assert_eq!(config.backoff_duration(2), Duration::from_millis(4000));
        assert_eq!(config.backoff_duration(3), Duration::from_millis(8000));
        // Should be clamped to max
        assert_eq!(config.backoff_duration(4), Duration::from_millis(10000));
    }

    #[test]
    fn retryable_status_codes() {
        assert!(is_retryable_status(StatusCode::TOO_MANY_REQUESTS));
        assert!(is_retryable_status(StatusCode::SERVICE_UNAVAILABLE));
        assert!(is_retryable_status(StatusCode::GATEWAY_TIMEOUT));
        assert!(is_retryable_status(StatusCode::BAD_GATEWAY));
        assert!(is_retryable_status(StatusCode::REQUEST_TIMEOUT));
        assert!(
            is_retryable_status(StatusCode::from_u16(529).unwrap()),
            "529 (Anthropic overloaded) must be retryable"
        );

        assert!(!is_retryable_status(StatusCode::OK));
        assert!(!is_retryable_status(StatusCode::BAD_REQUEST));
        assert!(!is_retryable_status(StatusCode::UNAUTHORIZED));
        assert!(!is_retryable_status(StatusCode::NOT_FOUND));
        assert!(!is_retryable_status(StatusCode::INTERNAL_SERVER_ERROR));
    }

    #[derive(Debug, Deserialize)]
    struct TestPayload {
        #[serde(rename = "value")]
        _value: String,
    }

    #[tokio::test]
    async fn send_json_maps_body_read_timeouts_to_http_errors() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request_buf = [0_u8; 1024];
            let _ = stream.read(&mut request_buf).await;

            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 14\r\n\r\n",
                )
                .await
                .unwrap();

            sleep(Duration::from_millis(100)).await;
            let _ = stream.write_all(br#"{"value":"ok"}"#).await;
        });

        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(50))
            .build()
            .unwrap();

        let err = send_json_once::<TestPayload>(client.get(format!("http://{addr}/")))
            .await
            .unwrap_err();

        match err {
            LiteLLMError::Http { message, source } => {
                assert!(
                    message.contains("timed out"),
                    "unexpected message: {message}"
                );
                assert!(
                    source.is_some(),
                    "timeout errors should retain the reqwest source"
                );
            }
            other => panic!("expected http timeout error, got {other:?}"),
        }
    }
}
