#![no_main]
use libfuzzer_sys::fuzz_target;
use litellm_rust::registry::Registry;

fuzz_target!(|data: &[u8]| {
    let data = &data[..data.len().min(16 * 1024)];
    if let Ok(registry) = Registry::from_json_str(&String::from_utf8_lossy(data)) {
        assert!(!registry.models.contains_key("sample_spec"));
        assert!(registry.models.values().all(|pricing| {
            [
                pricing.input_cost_per_1k,
                pricing.output_cost_per_1k,
                pricing.cache_read_cost_per_1k,
                pricing.cache_creation_cost_per_1k,
            ]
            .into_iter()
            .flatten()
            .all(f64::is_finite)
        }));
    }
});
