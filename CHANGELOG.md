# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
### Fixed
- Discard model costs that overflow to infinity when converted from per-token to per-thousand-token rates.

## [0.5.7] - 2026-12-13
### Security
- Require `serde_json` 1.0.157 or later to address RUSTSEC-2026-0649, RUSTSEC-2026-0650 and RUSTSEC-2026-0659 when parsing untrusted provider responses.

### Changed
- Refresh the embedded LiteLLM pricing and context-window registry. ([#164](https://github.com/avivsinai/litellm-rust/pull/164))

