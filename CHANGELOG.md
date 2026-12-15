# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
### Fixed
- Preserve Anthropic tool-call history, translate OpenAI tool shapes (native and server tools pass through), map `parallel_tool_calls` to `disable_parallel_tool_use`, and stream tool/usage events without fabricated totals.

## [0.5.8] - 2026-12-14
### Fixed
- Discard model costs that overflow to infinity when converted from per-token to per-thousand-token rates.

