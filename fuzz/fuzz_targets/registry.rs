#![no_main]
use libfuzzer_sys::fuzz_target;
use litellm_rust::registry::Registry;
use serde_json::json;

// Pricing and model seed from src/registry.rs.
fuzz_target!(|data: &[u8]| {
    let data = &data[..data.len().min(128)];
    let model = format!("test/{}", String::from_utf8_lossy(data));
    let input = 1 + u32::from(data.first().copied().unwrap_or_default());
    let output = 1 + u32::from(data.last().copied().unwrap_or_default());
    let document = json!({(model.clone()): {
        "input_cost_per_token":0.000001,"output_cost_per_token":0.000002,
        "max_input_tokens":input,"max_output_tokens":output,
        "mode":"chat","litellm_provider":"test"
    }});
    let registry = Registry::from_json_str(&document.to_string()).unwrap();
    let entry = registry.get(&model).unwrap();
    assert_eq!(entry.max_input_tokens, Some(input));
    assert_eq!(entry.max_output_tokens, Some(output));
    let cost = registry.estimate_cost(&model, input, output).unwrap();
    assert!((cost - f64::from(input + 2 * output) / 1_000_000.0).abs() < 1e-12);
    assert_eq!(
        registry.estimate_cost_with_cache(&model, input, output, 0, 0),
        Some(cost)
    );
});
