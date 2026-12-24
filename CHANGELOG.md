# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
### Changed
- **Breaking:** non-streaming OpenAI-compatible and Gemini chat no longer return `Ok` for a cut,
  filtered or refused answer. `finish_reason: "length"` and Gemini `MAX_TOKENS` return
  `LiteLLMError::Truncated`; `finish_reason: "content_filter"`, a `refusal` message and a Gemini
  safety stop with partial text return `LiteLLMError::Refusal`. The error carries the partial (or
  refusal) text and the usage, but not `tool_calls`, `reasoning` or `response_id`. Anthropic and the
  Responses transport already did this.

## [0.5.10] - 2026-12-20
### Fixed
- Map Gemini `reasoning_effort: "xhigh"` to `thinkingLevel: XHIGH` for Gemini 4 Neon,
  Hydrogen and Helium; it was rejected as unsupported.

