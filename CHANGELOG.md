# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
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

