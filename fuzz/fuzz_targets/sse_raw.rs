#![no_main]
use bytes::Bytes;
use futures_util::{stream, StreamExt};
use libfuzzer_sys::fuzz_target;
use litellm_rust::stream::{
    parse_anthropic_sse_stream, parse_gemini_sse_stream, parse_sse_stream, ChatStream,
};

const MAX_INPUT: usize = 16 * 1024;

fn drain(stream: ChatStream) {
    futures_executor::block_on(stream.for_each(|_| async {}));
}

// Parse the same raw wire bytes three ways. Valid-but-irrelevant provider events
// may return no chunks; malformed events must terminate with an error, not panic.
fuzz_target!(|data: &[u8]| {
    let data = &data[..data.len().min(MAX_INPUT)];
    let width = 1 + usize::from(data.first().copied().unwrap_or_default()) % 64;
    let chunks = || {
        stream::iter(
            data.chunks(width)
                .map(|part| Ok(Bytes::copy_from_slice(part)))
                .collect::<Vec<_>>(),
        )
    };
    drain(parse_sse_stream(chunks()));
    drain(parse_anthropic_sse_stream(chunks()));
    drain(parse_gemini_sse_stream(chunks()));
});
