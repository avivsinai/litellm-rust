# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.0] - 2026-12-25
### Changed
- **Breaking:** non-streaming OpenAI-compatible and Gemini chat no longer return `Ok` for a cut,
  filtered or refused answer. `finish_reason: "length"` and Gemini `MAX_TOKENS` return
  `LiteLLMError::Truncated`; `finish_reason: "content_filter"`, a `refusal` message and a Gemini
  safety stop with partial text return `LiteLLMError::Refusal`. The error carries the partial (or
  refusal) text and the usage, but not `tool_calls`, `reasoning` or `response_id`. Anthropic and the
  Responses transport already did this.
- **Breaking:** chat streams end with an error where they used to end normally:
  - A cut answer ends with `LiteLLMError::Truncated`, and a filtered or refused one with
    `LiteLLMError::Refusal`, after the chunks (OpenAI-compatible, Anthropic, Gemini). The error
    carries the whole text and the usage.
  - A provider error in the middle of a stream ends with `LiteLLMError::Http` (OpenAI-compatible,
    Anthropic, Gemini).
  - A stream that closes before the provider's final event ends with `LiteLLMError::Http` (all
    transports). OpenAI-compatible streams are complete at `[DONE]` or after a `finish_reason`.
- **Breaking:** Anthropic streams report `usage` once, on the `message_delta` chunk, with the totals of
  the message. `prompt_tokens` was missing and now includes cached tokens. `total_tokens` held only the
  output tokens and is now `None`, as in non-streaming chat.
- **Breaking:** an Anthropic request without `max_tokens` or `max_completion_tokens` sends the model's
  `max_output_tokens` from the registry, or 32,000 for an unknown model or a direct
  `providers::anthropic` call. It used to send 1,024 and then fail longer answers with `Truncated`.
  Longer answers cost more.
- **Breaking:** `LiteLLM::new()` has no total time limit any more. The old limit of 60 s also cut
  streams that still delivered text. The client now gives up after 10 s without a connection or 600 s
  without data; use `with_client` for other limits.
- **Breaking:** an Anthropic answer that stops with `model_context_window_exceeded` returns `Truncated`
  instead of `Ok`.
- **Breaking:** `ModelPricing` has a new public field, `supports_output_config`. Code that builds the
  struct must set it.
- `LiteLLM::new()` no longer parses the 6.5 MB model registry, and clients no longer hold a copy. The
  first use, such as `estimate_cost`, `registry()` or an Anthropic request without a token limit,
  parses it once for the whole process. The new `Registry::embedded()` returns that shared registry.

### Fixed
- Do not send a POST again when the connection drops after it was made: the provider may have run
  and billed the request. One dropped call used to send up to 4. Refused connections and GET polls
  are still retried.
- Wait for the seconds in `retry-after` before a retry. If they are more than the maximum backoff
  (30 s by default), return the error at once, with the `retry-after` value in the message. A GET,
  such as a video status poll, waits the maximum backoff instead.
- Retry HTTP 529 (Anthropic overloaded).
- The `Debug` output of `ProviderConfig` and `Config` no longer shows the API key or header values.
- `estimate_cost` and `estimate_cost_with_cache` accept `provider/model`, the form that `completion`
  needs. `openai/gpt-4o` and `anthropic/claude-sonnet-4-5` used to return `None`.
- Report cached prompt tokens in `cache_read_input_tokens` for Gemini and for OpenAI-compatible and
  Responses streams, and reasoning tokens for OpenAI-compatible streams.
- Correct the `estimate_cost_with_cache` docs: `Usage::prompt_tokens` includes cached tokens for
  Anthropic too, so subtract them there as well.
- Send `extra_headers` on the status poll and the content download of an OpenAI video job. Only the
  request that created the job had them.
- The release workflow makes the tag only after the tests and `cargo publish --dry-run` pass, and a
  new run accepts the tag if it is on the same commit.
- `scripts/release.sh` keeps the older changelog sections. Releases since 0.5.2 dropped them;
  the sections for 0.1.0 to 0.5.9 are restored.

## [0.5.10] - 2026-12-20
### Fixed
- Map Gemini `reasoning_effort: "xhigh"` to `thinkingLevel: XHIGH` for Gemini 4 Neon,
  Hydrogen and Helium; it was rejected as unsupported.

## [0.5.9] - 2026-12-16
### Fixed
- Preserve generation options and function tool declarations in Gemini chat requests:
  accept `parallel_tool_calls: true` (reject only `false`), and map OpenAI JSON Schemas to
  Gemini's `responseJsonSchema` / `parametersJsonSchema` fields, which accept the full JSON
  Schema shapes the OpenAPI-subset `parameters` field rejects
  (https://ai.google.dev/api/generate-content).
- Preserve OpenAI cached prompt token usage for cache-aware cost accounting.
- Reject HTTP error responses when downloading generated video content.
- Retry replayable JSON requests on transient failures.
- Preserve Anthropic tool-call history, translate OpenAI tool shapes (native and server tools pass through), map `parallel_tool_calls` to `disable_parallel_tool_use`, and stream tool/usage events without fabricated totals.
- Surface Gemini chat prompt blocks (`promptFeedback.blockReason`) and blocking
  finish reasons with no text as `Refusal` errors instead of empty content.

## [0.5.8] - 2026-12-14
### Fixed
- Discard model costs that overflow to infinity when converted from per-token to per-thousand-token rates.

## [0.5.7] - 2026-12-13
### Security
- Require `serde_json` 1.0.157 or later to address RUSTSEC-2026-0649, RUSTSEC-2026-0650 and RUSTSEC-2026-0659 when parsing untrusted provider responses.

### Changed
- Refresh the embedded LiteLLM pricing and context-window registry. ([#164](https://github.com/avivsinai/litellm-rust/pull/164))

## [0.5.6] - 2026-12-12
### Changed
- Refresh the embedded LiteLLM pricing and context-window registry from 7,341 to 7,500 models. ([#157](https://github.com/avivsinai/litellm-rust/pull/157)–[#162](https://github.com/avivsinai/litellm-rust/pull/162))

## [0.5.5] - 2026-12-06
### Added
- GitHub Actions `Release request` workflow so a version can be cut from `workflow_dispatch` without running `scripts/release.sh` locally.

### Changed
- The embedded model registry (`data/model_prices_and_context_window.json`) is refreshed from upstream LiteLLM: 7,341 models, with new and updated prices and context windows.

## [0.5.4] - 2026-10-25
### Fixed
- The GitHub Release job now declares needs: [prepare, publish]; v0.5.3's release step still failed with 'requires a tag' because needs.prepare.outputs.tag was out of scope.

## [0.5.3] - 2026-10-25
### Fixed
- The GitHub release step now receives the resolved tag name; v0.5.2 published to crates.io but its GitHub release step failed with 'requires a tag' (main-push trigger has no ref_name tag).

## [0.5.2] - 2026-10-25
### Changed
- The release workflow follows the repo release standard: a `chore(release): vX.Y.Z` commit on main triggers tag creation (release App) and the crates.io publish + GitHub release.

## [0.5.1] - 2026-10-25

### Changed

- Refresh the embedded pricing, context-window and capability metadata from the
  current LiteLLM registry. This adds 83 models and updates 118 models. No
  models are removed.

## [0.5.0] - 2026-10-20

### Breaking Changes

- Added `ChatContentPartText.cache_control`; downstream code constructing
  `ChatContentPartText` with struct literals must initialize the new field.
  The next release is therefore versioned as `0.5.0`.
- Anthropic requests now reject `thinking` in `extra_body`. Set
  `ChatRequest.thinking` instead.
- Added `Usage.cache_read_input_tokens` and
  `Usage.cache_creation_input_tokens`; downstream code constructing `Usage`
  with struct literals must initialize the new fields.
- `LiteLLMError::Refusal` and `LiteLLMError::Truncated` now carry
  `usage: Box<Usage>`, which keeps the error type small after `Usage` grew.
  Code that constructs these variants must box the value.
- Anthropic `Usage.prompt_tokens` is now the total prompt tokens:
  `input_tokens` plus cache-read and cache-creation tokens. Before, it was
  `input_tokens` only, which excludes cached tokens.
- Anthropic requests that set `ChatRequest.reasoning_effort` now send
  `output_config.effort`. Models without effort support return an upstream
  error; before, the field was silently dropped.
- Added 11 public fields to `ModelPricing`: `cache_read_cost_per_1k`,
  `cache_creation_cost_per_1k`, `supports_function_calling`,
  `supports_tool_choice`, `supports_vision`, `supports_reasoning`,
  `supports_prompt_caching`, `supports_response_schema`,
  `supports_parallel_function_calling`, `supported_endpoints`, and
  `supported_modalities`. Downstream code that constructs `ModelPricing` with
  a struct literal must set them.
- Gemini thought parts (`"thought": true`) now come back in
  `ChatResponse.reasoning` and `ChatStreamChunk.reasoning`. Before, their text
  was part of `content`.
- Gemini requests now send `thinking` and `reasoning_effort`; before, Gemini
  ignored both. A `reasoning_effort` other than `none`, `disable`, `minimal`,
  `low`, `medium` or `high`, or a `thinking.type` other than `enabled` or
  `disabled`, now returns `LiteLLMError::Config`.
- A Gemini `thinking` object with a `type` key
  (`{"type": "enabled", "budget_tokens": N}`) is now mapped to Gemini fields
  (`includeThoughts`, plus `thinkingBudget` before Gemini 3). An object without
  `type` is sent as is.

### Added

- Forward `cache_control` on text content parts to Anthropic (system and chat
  messages), so you can set prompt-caching breakpoints. OpenAI-compatible
  providers receive the field as is; Gemini and the Responses transport
  ignore it.
- Report Anthropic prompt-cache usage in `Usage.cache_read_input_tokens` and
  `Usage.cache_creation_input_tokens` for non-streaming chat. Streaming chat
  does not report Anthropic usage yet.
- Read prompt-cache prices, capability flags, and supported endpoints and
  modalities from the embedded model registry into `ModelPricing`. When
  `cache_read_input_token_cost` is absent, the cache-read price falls back to
  `input_cost_per_token_cache_hit`. No current registry entry needs this
  fallback; it guards against upstream regressions.
- Add `Registry::estimate_cost_with_cache` and
  `LiteLLM::estimate_cost_with_cache`. They price cache-read and
  cache-creation tokens at the model's cache rates, and use the input rate
  when the model has no cache rate. Cache-creation tokens use the base
  (5-minute TTL) write rate; 1-hour TTL writes and long-context tier rates
  are not modeled. `input_tokens` must exclude cached tokens: pass
  Anthropic counts directly, and subtract the cached count from
  OpenAI-compatible and Gemini prompt counts first.
- Stream Gemini chat completions with `stream_completion`. Requests go to
  `streamGenerateContent?alt=sse`. Only the chunk with the `finishReason`
  carries `usage`.
- Create Gemini embeddings with `embedding`. One input uses `embedContent`; an
  array of inputs uses `batchEmbedContents`, and `extra_body` fields go on each
  batch item. A response with a missing vector, or a vector count that does not
  match the input count, returns `LiteLLMError::Parse`.
- Send `thinking` and `reasoning_effort` to Gemini as
  `generationConfig.thinkingConfig`. On Gemini 3 and newer, `reasoning_effort`
  becomes `thinkingLevel`: `low`, `medium`, `high` become `LOW`, `MEDIUM`,
  `HIGH`; `minimal`, `none` and `disable` become `LOW`. Older Gemini models,
  and models without the `gemini-` prefix such as Gemma, get a
  `thinkingBudget` and never a `thinkingLevel`. The budget is never below the
  model's minimum: `none` and `disable` send 128 on `gemini-2.5-pro`, and
  `minimal` sends 512 on Flash-Lite models.
  `includeThoughts` is `true`, or `false` for `none` and `disable`, unless
  `thinking` sets it.

### Fixed

- Anthropic no longer drops `ChatRequest.thinking`; it is sent as `thinking`.
- Anthropic no longer drops `ChatRequest.reasoning_effort`; it is sent as
  `output_config.effort`, next to any structured-output `format`.

## [0.4.1] - 2026-10-20

### Changed

- Refresh the embedded pricing, context-window and capability metadata from the
  current LiteLLM registry. This adds 184 models and updates 435 models. No
  models are removed.

## [0.4.0] - 2026-10-11

### Breaking Changes

- Added the `ProviderKind::OpenAIResponses` variant; downstream code that
  matches `ProviderKind` exhaustively must handle it.
- The embedded model registry no longer has OpenRouter entries, so
  `registry().get("openrouter/...")` now returns `None` (see Changed).

### Added

- Add the opt-in `ProviderKind::OpenAIResponses` transport, which sends chat
  requests through the OpenAI `/responses` wire API (non-streaming and
  streaming, including function-call items). Embeddings, image, and video
  requests on this kind return `LiteLLMError::Unsupported`.

### Fixed

- Recognize dated model snapshots when deriving Anthropic structured-output
  support from the embedded registry.

### Changed

- Refresh embedded pricing, context-window, and capability metadata from the
  current LiteLLM registry.
- The daily registry refresh accepts upstream removal of models that the
  committed registry already marks as past their deprecation date.
- The embedded model registry no longer has OpenRouter entries. Upstream LiteLLM removed them (BerriAI/litellm#45665–#45669) because OpenRouter reports request cost in `usage.cost`, which `Usage::cost_usd` already reads. `registry().get("openrouter/...")` now returns `None`; routing `openrouter/...` models is unchanged.
- Document crates.io (`litellm-rust` 0.3.0) as the preferred install path and keep git as the unreleased-`main` option.

## [0.3.0] - 2026-07-11

### Breaking Changes

- Added `ChatResponse.tool_calls`; downstream code constructing `ChatResponse`
  with struct literals must initialize the new field. The next release is
  therefore versioned as `0.3.0`.

### Added

- Surface model-requested tool calls on `ChatResponse.tool_calls` in OpenAI shape — an array of `{ id, type: "function", function: { name, arguments } }` where `arguments` is the raw JSON string the model produced. OpenAI-compatible providers pass the field through unchanged; Anthropic `tool_use` content blocks and Gemini `functionCall` parts are normalized to the same shape so consumers can use a single dispatch path. Empty / missing arrays become `None`.
- Add built-in OpenAI-compatible routing for Z.AI models through the `zai/`
  prefix and `ZAI_API_KEY`.
- Add a validated daily workflow that refreshes the embedded LiteLLM model
  registry through a reviewable pull request.

### Changed

- Refresh embedded pricing, context-window, and capability metadata from the
  current LiteLLM registry.
- Derive current Anthropic structured-output support from registry metadata,
  while retaining narrow fallbacks for documented models missing that flag.

## [0.2.0] - 2026-05-15

### Breaking Changes

- Added `extra_body` to `ChatRequest`, `EmbeddingRequest`, and `ImageRequest`; struct literals must now set this field or use the builders.
- Changed `LiteLLMError::Refusal` and `LiteLLMError::Truncated` from tuple variants to struct variants carrying `{ text, usage }`.

### Added

- Map Anthropic `response_format` to the GA `output_config.format` request shape for supported Claude structured-output models.
- Surface provider reasoning through `ChatResponse.reasoning` and stream chunks using the canonical `Reasoning { details }` model.
- Preserve OpenAI-compatible `reasoning_details` arrays raw, including encrypted and unknown detail types.
- Normalize OpenAI-compatible `reasoning_content` and `reasoning` strings into reasoning text details.
- Surface Anthropic thinking blocks on non-streaming responses and `thinking_delta` on streams.
- Add opt-in `extra_body` passthrough that flattens provider-specific fields into the top-level request body.

### Changed

- Reject Anthropic structured-output requests for unsupported models instead of falling back to legacy tool-call workarounds.
- Return structured refusal and truncation errors for Anthropic `stop_reason=refusal` and `stop_reason=max_tokens`.
- Reject `extra_body` collisions with library-managed fields and deny internal or response-side keys such as `litellm_*`, `vector_store_id(s)`, `extra_*`, and `reasoning_*`.
- Keep reasoning data out of request messages to avoid DeepSeek-style round-trip failures.

## [0.1.2] - 2026-04-23

### Fixed

- Map OpenAI-compatible JSON body-read timeouts to HTTP errors instead of parse failures
- Extract assistant text from OpenAI-compatible `content` arrays, `reasoning`, and `reasoning_details`

## [0.1.1] - 2026-02-07

### Fixed

- Rename lib target from `litellm_rs` to `litellm_rust` so import paths match the crate name

## [0.1.0] - 2026-02-07

### Added

- Unified `LiteLLM` client for multi-provider LLM access
- Chat completions with streaming support (SSE)
- Text embeddings
- Image generation
- Video generation (Gemini Veo long-running operations)
- Gemini image generation support (native + Imagen)
- Provider implementations:
  - OpenAI-compatible (OpenAI, OpenRouter, xAI, LiteLLM proxy)
  - Anthropic (Messages API)
  - Gemini (native API)
- Model routing with `provider/model` format
- Automatic retry with exponential backoff
- Embedded model pricing and context window registry
- Cost tracking via response headers
