# Architecture

CineBraid Studio is a local orchestration application, not a hosted generation service. FastAPI serves the dashboard, project state is stored as ordinary files, local GPU tools run as child processes, and browser adapters interact with subscription-backed web applications.

## System Boundary

```mermaid
flowchart TB
    UI["Local browser dashboard"] --> API["FastAPI application"]
    API --> STORE["ProjectStore + queue state"]
    API --> RUNNER["Single-lane PipelineRunner"]
    RUNNER --> LOCAL["Audio / Whisper / FFmpeg / ComfyUI"]
    RUNNER --> PLAN["Structured LLM backend"]
    RUNNER --> GEM["Gemini browser adapter"]
    RUNNER --> SYNTX["Syntx.ai Runway adapter"]
    RUNNER --> EDIT["Montage + EDL + FCPXML"]
    STORE --> DISK["projects/<id>/"]
    LOCAL --> DISK
    PLAN --> DISK
    GEM --> DISK
    SYNTX --> DISK
    EDIT --> DISK
```

The dashboard binds to localhost by default. There is no built-in multi-user authentication layer and no reason to expose it directly to the internet.

## Main Modules

| Module | Responsibility |
| --- | --- |
| `pipeline/web.py` | FastAPI routes, uploads, dashboard API, Gemini login handoff |
| `pipeline/static/` | Russian-language local dashboard and queue controls |
| `pipeline/state.py` | Project schema, atomic replacement, file locks, stages, events |
| `pipeline/queue.py` | Persistent queue, ordering, retries, deferrals, restart recovery |
| `pipeline/orchestrator.py` | Single execution lane and stage dispatch |
| `pipeline/audio.py` | Audio duration, energy, transitions, tempo estimate, scene slots |
| `pipeline/transcription.py` | Faster Whisper song and voice-note transcription |
| `pipeline/development.py` | Director's treatment from user direction and music evidence |
| `pipeline/directing.py` | Intent extraction, subject grounding, visual continuity helpers |
| `pipeline/storyboard.py` | Visual bible, edit plan, scene contracts, motion prompts |
| `pipeline/llm.py` | JSON-schema constrained Codex CLI backend and Ollama fallback |
| `pipeline/gemini.py` | Persistent Edge profile, generation, recovery, validated downloads |
| `pipeline/comfy.py` | ComfyUI startup, GPU verification, workflow parsing, batch tracking |
| `pipeline/syntx.py` | Project-specific worker queues, process supervision, candidate QC |
| `main.py` | Standalone Playwright worker for Syntx.ai Runway generation |
| `pipeline/video_quality.py` | Video sampling, visual metrics, candidate scoring |
| `pipeline/montage.py` | Music-aware shot trims, transitions, title, draft assembly |
| `pipeline/branding.py` | Optional intro/outro normalization and concatenation |
| `pipeline/davinci.py` | Editable FCPXML timeline generation |
| `pipeline/export.py` | Numbered output mirror and manifest |

## Project State

`ProjectStore` creates one directory per project. `project.json` is the canonical state document and includes:

- Immutable project identity and source-file references.
- Creative settings and user inputs.
- Audio analysis and treatment status.
- Visual bible and scene records.
- Per-stage progress counters and messages.
- Artifact paths, events, and errors.

Writes use a temporary file followed by `os.replace`. Windows sharing violations and permission races are retried with bounded backoff. An in-process reentrant lock and a per-project inter-process lock prevent two threads or server instances from replacing the same state file simultaneously.

Generated media remains outside `project.json`; state stores relative paths and validation metadata.

## Queue And Concurrency

The UI can enqueue many projects, but `PipelineRunner` owns a global execution lock. Only one project enters browser/GPU production at a time. This protects:

- Persistent Gemini and Syntx browser profiles.
- ComfyUI GPU memory.
- Shared local service ports.
- Download association and account rate limits.

Queue state is persisted separately from project state. Startup reconciliation detects work that was active during a process exit and returns it to a resumable state. Completed projects are sorted below active and pending work.

## Stage Contracts

Each stage follows the same contract:

1. Mark the stage running and write an event.
2. Check for a stop request before expensive operations.
3. Reuse validated files and server-side task IDs when present.
4. Persist progress after each scene or batch.
5. Mark the stage complete only when its required artifacts exist.
6. Synchronize the public project output.

Failures are recorded in project events and `logs/last-error.txt`. A stage can be resumed because completed scene records and files are left intact.

## Structured Generation

`QualityLLM` sends the prompt through stdin to an ephemeral `codex exec` process with:

- Read-only sandboxing.
- Tool use discouraged by a direct system preface.
- A generated JSON Schema passed through `--output-schema`.
- A dedicated output file parsed as one JSON object.
- Cancellation-aware process-tree termination.

This avoids embedding an API key in the application. An Ollama adapter uses the same schema, but fallback policy is chosen per stage.

## Browser Adapters

Gemini and Syntx automation use persistent, visible browser profiles. Their reliability model is based on state discovery rather than fixed sleeps alone:

- Identify the response created by the current request.
- Observe explicit failure, active task, finished media, and download readiness separately.
- Stop duplicate output after the first usable Gemini image.
- Save pending generation/download records before a browser restart.
- Validate files after they reach disk.
- Refresh and reopen the same logical workspace on recoverable page errors.

The adapters remain vulnerable to third-party DOM and behavior changes. Selectors and status parsers are intentionally isolated for maintenance.

## ComfyUI Integration

The application reads the included ComfyUI UI workflow rather than maintaining an unrelated hard-coded graph. It extracts node IDs, links, prompts, mask geometry, sampler settings, and output routing, then builds an API prompt from that profile.

The public config may override only the checkpoint filename. This keeps private model choices out of Git while preserving the graph's production settings.

CineBraid installs a small local ComfyUI frontend extension into `custom_nodes/syntx_pipeline_ui`. It opens the configured graph and selects the current isolated input folder for visual inspection. The extension contains no model code.

## Montage And Editor Handoff

The montage does not assume that every generated clip should be used for its full duration. The storyboard's editorial duration controls source out-points. Transition selection is deterministic and constrained by scene metadata.

The same canonical timeline produces:

- The assembled MP4.
- `TIMELINE.json` for transparent inspection.
- CMX-style EDL for basic edit exchange.
- FCPXML with source assets, music, markers, and an editable title for DaVinci Resolve.

## Data Flow To External Services

| Destination | Data sent |
| --- | --- |
| Codex CLI provider | Brief, vibe, lyrics, audio analysis, scene data, and up to two contact sheets for relevant stages |
| Gemini | Still-image prompts and conversation context |
| Syntx.ai / Runway | Clean source image and short motion prompt |
| ComfyUI | Images only; processing stays on the local machine |

Source music is analyzed locally and is not uploaded by the Gemini or Syntx adapters. See [Privacy](PRIVACY.md) for account and log handling.

## Design Tradeoffs

- **Subscriptions over APIs:** avoids separate API billing but is more sensitive to UI changes.
- **Files over a database:** makes recovery and editor handoff transparent, but requires careful atomic writes.
- **One production lane:** prioritizes correctness and account stability over parallel throughput.
- **Editable draft over final authority:** automation produces a strong first assembly while keeping every decision available to a human editor.
