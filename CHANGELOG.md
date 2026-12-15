# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
### Fixed
- Preserve Anthropic tool-call history, native function tools, and streaming tool/usage events.

## [0.5.8] - 2026-12-14
### Fixed
- Discard model costs that overflow to infinity when converted from per-token to per-thousand-token rates.

