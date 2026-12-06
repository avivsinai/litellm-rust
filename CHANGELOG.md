# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- GitHub Actions `Release request` workflow so a version can be cut from `workflow_dispatch` without running `scripts/release.sh` locally.

### Changed
- The embedded model registry (`data/model_prices_and_context_window.json`) is refreshed from upstream LiteLLM: 7,341 models, with new and updated prices and context windows.

## [0.5.4] - 2026-10-25
### Fixed
- The GitHub Release job now declares needs: [prepare, publish]; v0.5.3's release step still failed with 'requires a tag' because needs.prepare.outputs.tag was out of scope.

