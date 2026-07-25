# Changelog

All notable public changes will be documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and version numbers follow [Semantic Versioning](https://semver.org/) once tagged releases begin.

## [Unreleased]

### Fixed

- Detect valid MP4 files with no meaningful visual motion and regenerate the same Runway shot.
- Never mark a missing or rejected Runway take complete by silently animating its source still.
- Stop the Syntx batch on the first indeterminate submission so queued frames remain resumable.
- Prefer stable moving trim windows and require regeneration when no acceptable window exists.
- Recheck static final videos and candidates when an interrupted project resumes.

### Added

- Initial open-source CineBraid Studio alpha.
- Resumable music-video pipeline from analysis through DaVinci-ready montage.
- Safe public configuration templates and sanitized ComfyUI workflow.
- Installation, architecture, privacy, cost, troubleshooting, and contribution documentation.
