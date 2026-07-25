# Pipeline Behavior

This document describes what CineBraid Studio does after a project is created. For installation and paths, see [Installation](docs/INSTALLATION.md) and [Configuration](docs/CONFIGURATION.md).

## Creative Inputs

A music-video project starts with a title and an audio file. Lyrics, a written brief, and a spoken or typed song vibe are optional but strongly recommended. User-supplied direction has priority over automatic genre assumptions.

The creation form also controls:

- **Aspect ratio** - the intended final frame.
- **Visual style** - a broad rendering and production language.
- **Story mode** - automatic, narrative, portrait, or montage-led development.
- **Variation** - how far locations, colors, and shot families may diverge while continuity remains intact.
- **Edit dynamics** - how often musical and semantic boundaries may create shorter shots.
- **Anti-slop mode** - stricter continuity and lower motion complexity for image-to-video models.

## Stages

### 1. Analysis

Faster Whisper can transcribe vocals locally and produce timed LRC. NumPy and FFmpeg-derived audio data estimate duration, energy, transitions, approximate tempo, and adaptive scene boundaries. The structured LLM backend turns the brief, vibe, lyrics, and analysis into a director's treatment.

The treatment is presented for review before expensive image or video generation begins.

### 2. Storyboard

The storyboard builds a visual bible and an editorial plan. It tracks recurring subjects, wardrobe, locations, props, time of day, palette, screen direction, action state, and transitions. Scene lengths follow musical structure instead of forcing every shot to eight seconds.

Gemini prompts describe one still frame. Runway prompts are generated later and stay intentionally short: camera motion, subject motion, environmental motion, pacing, and stability constraints.

### 3. Gemini Images

One persistent Gemini browser profile and chat are used for a project to preserve context. Prompts are entered through keyboard events, image creation mode is selected explicitly, and the first full-size result is stopped, downloaded, and validated. A scene is not marked complete until a usable file exists on disk.

On recoverable errors the page is refreshed and the same project chat is reopened. If a generation completed but download failed, the existing result is recovered before another generation is submitted.

### 4. ComfyUI Cleanup

Raw frames are copied into an isolated project subfolder inside `ComfyUI/input/pasted`. CineBraid launches the NVIDIA portable runtime, verifies CUDA, submits the included folder workflow, tracks its prompt ID, validates every output, and copies clean frames back into the project.

The supplied workflow is tuned for a lower-right watermark region on 16:9 images. The checkpoint filename is configured locally and is not distributed by this repository.

### 5. Motion Planning

Contact sheets of the finished images let the planner compare the entire sequence. Motion prompts avoid inventing a second scene inside one generation and limit simultaneous camera, body, and environmental actions. Anti-slop mode further constrains direction changes, identity drift, impossible action jumps, and unsupported camera moves.

### 6. Runway Video

The Syntx.ai adapter selects `Gen-4.5 Image to Video`, verifies one attached image, submits the prompt with real keyboard events, and associates results with the exact response card and server-side task state. Successful video files are size-validated and motion-validated before the source image moves to `done`.

Pending download records survive browser restarts. Explicit generation failures advance to the configured retry; indeterminate active jobs are recovered instead of duplicated. A valid but static MP4 is archived and regenerated with a visible-motion instruction. Quality control chooses a stable moving window. If no genuine Runway take passes validation, the video stage stays incomplete and montage does not start. Still-image substitution is disabled by default. Optional semantic review can compare several candidates, but the public default generates one candidate per scene at a time to control cost.

### 7. Montage

Generated shots are trimmed to the editorial durations calculated from the music and storyboard. Cuts, cut-on-action, match cuts, short fades, and motivated bridges are used only where scene metadata supports them. Optional intro and outro assets are normalized to the output format, and a configurable artist/title card appears near the beginning.

The final handoff includes MP4, EDL, FCPXML, title text, and timeline JSON so editorial decisions remain changeable in DaVinci Resolve.

## Resume And Queue Rules

- Only one project owns the production lane at a time.
- Every stage writes progress into `project.json` with retryable atomic replacement.
- Completed artifacts are checked on disk before work is skipped.
- Pause and process shutdown keep checkpoints intact.
- A failed project may be deferred while the queue continues with another project.
- A completed project moves below active and pending work in the dashboard and receives a completion mark.
- Full restart removes generated results for that project but preserves source audio, lyrics, brief, vibe, and creative settings.
