# Development Status

CineBraid Studio is an active alpha. The current repository is usable for supervised production and resumable overnight queues after all accounts and local tools have been verified on the target machine.

## Implemented

- Local dark-mode project dashboard.
- Music-video project creation with aspect ratio, style, story mode, vibe, variation, edit dynamics, and anti-slop controls.
- Voice-note transcription for creative direction.
- Local music analysis and Faster Whisper lyrics/timecodes.
- Reviewable director's treatment.
- Adaptive storyboard, visual bible, continuity contracts, and structured edit plan.
- Gemini image generation with persistent context, retries, response stopping, and download validation.
- Included ComfyUI folder workflow, CUDA checks, prompt tracking, and resumable batch output.
- Contact-sheet motion planning.
- Syntx.ai Runway Gen-4.5 image-to-video worker with exact result tracking and persistent pending downloads.
- Optional candidate quality control.
- Music-aware montage, optional branding, title overlay, EDL, FCPXML, and organized output.
- Persistent sequential project queue with reorder, retry, deferral, pause, resume, and completion ordering.
- Double-confirmed project deletion.
- Atomic state writes and Windows sharing-violation recovery.

## Known Limitations

- Gemini and Syntx.ai adapters depend on private web UI structure and can break after provider updates.
- Full production currently targets Windows 11 and NVIDIA CUDA.
- The included ComfyUI graph expects a compatible user-supplied SDXL inpainting checkpoint.
- Ollama is not enabled as a fallback for every structured storyboard stage.
- There is no dashboard authentication, remote multi-user mode, or encrypted credential vault.
- A browser crash at the exact moment before any provider task or response identifier exists can still make duplicate-submission prevention uncertain.
- Generated visual continuity remains limited by the external image and video models.
- The `Serial / no music` project branch is visible as a future mode but is not a completed production path.

## Near-Term Direction

1. Versioned provider adapters and selector diagnostics.
2. A first-run setup wizard with service checks and ComfyUI node validation.
3. Pluggable planning backends with an explicitly supported all-local profile.
4. Direct provider adapters where stable, documented APIs and user billing preferences justify them.
5. Better visual and temporal quality scoring before paid video generations are accepted.
6. Project archive/import with automatic secret and media checks.
7. More complete DaVinci Resolve metadata and transition mapping.
8. A supported serial/content-without-music workflow with persistent character bibles.

## Stability Policy

- `main` contains the latest tested alpha.
- Project state includes a schema version, but backward migration is not guaranteed until the first beta release.
- Provider selector changes should include a regression fixture or a documented real-account verification.
- A stage is considered complete only when its required artifact has passed local validation.
