#![no_main]
use bytes::Bytes;
use futures_util::{stream, StreamExt};
use libfuzzer_sys::fuzz_target;
use litellm_rust::stream::parse_gemini_sse_stream;
use serde_json::json;

// Vary transport boundaries independently of the JSON encoding of the text.
// Seed and response shape from tests/integration_providers.rs.
fuzz_target!(|data: &[u8]| {
    let width = 1 + usize::from(data.first().copied().unwrap_or_default()) % 64;
    let text = format!(
        "Hello {}",
        String::from_utf8_lossy(&data[..data.len().min(128)])
    );
    let response = json!({
        "candidates":[{"content":{"role":"model","parts":[
            {"text":"Thinking.","thought":true},{"text":text}
        ]},"finishReason":"STOP"}],
        "usageMetadata":{"promptTokenCount":4,"candidatesTokenCount":2,"totalTokenCount":6}
    });
    let wire = format!("data: {response}\r\n\r\n");
    let parts = wire
        .as_bytes()
        .chunks(width)
        .map(|part| Ok(Bytes::copy_from_slice(part)))
        .collect::<Vec<_>>();
    futures_executor::block_on(async {
        let mut events = parse_gemini_sse_stream(stream::iter(parts));
        let event = events.next().await.unwrap().unwrap();
        assert_eq!(event.raw, Some(response));
        assert_eq!(event.content, text);
        assert_eq!(
            event.reasoning.unwrap().text().as_deref(),
            Some("Thinking.")
        );
        assert_eq!(event.usage.unwrap().total_tokens, Some(6));
        assert!(events.next().await.is_none());
    });
});
