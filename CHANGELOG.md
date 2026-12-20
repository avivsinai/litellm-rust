# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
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

