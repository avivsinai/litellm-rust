# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
### Fixed
- Preserve OpenAI cached prompt token usage for cache-aware cost accounting.
- Reject HTTP error responses when downloading generated video content.
- Retry replayable JSON requests on transient failures.
- Surface Gemini chat prompt blocks (`promptFeedback.blockReason`) and blocking
  finish reasons with no text as `Refusal` errors instead of empty content.

## [0.5.8] - 2026-12-14
### Fixed
- Discard model costs that overflow to infinity when converted from per-token to per-thousand-token rates.

