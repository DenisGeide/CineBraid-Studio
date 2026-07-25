# Configuration

CineBraid Studio separates public defaults from machine-local state.

| File | Purpose | Committed |
| --- | --- | --- |
| `pipeline_config.example.json` | Safe pipeline template | Yes |
| `pipeline_config.json` | Local paths, models, timing, branding, and queue settings | No |
| `config.example.json` | Safe Syntx/Runway worker template | Yes |
| `config.json` | Local Syntx URL, browser profile, retries, and selectors | No |
| `.env.example` | Optional standalone worker override | Yes |
| `cookies.json` | Optional browser credential export | Never |

`start_pipeline.bat` creates missing local configs but never replaces existing ones.

## Pipeline Settings

### Project And Dashboard

| Key | Default | Meaning |
| --- | --- | --- |
| `projects_dir` | `projects` | Persistent project state and media root |
| `dashboard_host` | `127.0.0.1` | Local-only bind address |
| `dashboard_port` | `8765` | Preferred dashboard port |
| `open_browser_on_start` | `true` | Open the dashboard after server startup |

Keep the host on `127.0.0.1` unless authentication and network controls are added. The dashboard is not designed for direct public exposure.

### Structured Planning

| Key | Default | Meaning |
| --- | --- | --- |
| `codex_command` | `codex` | Executable used for structured planning |
| `codex_timeout_minutes` | `45` | General structured-generation timeout |
| `concept_timeout_minutes` | `6` | Director-treatment timeout |
| `concept_reasoning_effort` | `medium` | Codex reasoning override for the treatment |
| `codex_batch_size` | `20` | Maximum storyboard scenes requested per batch |
| `ollama_url` | `http://127.0.0.1:11434` | Optional local fallback endpoint |
| `ollama_model` | `qwen3:30b-a3b` | Example local structured-output model |

Changing the Ollama model does not enable fallback in stages that explicitly require the primary backend.

### Transcription

| Key | Default | Meaning |
| --- | --- | --- |
| `whisper_enabled` | `true` | Transcribe when lyrics are not supplied |
| `whisper_model` | `large-v3` | Primary Faster Whisper model |
| `whisper_cpu_fallback_model` | `small` | Fallback after CUDA failure |
| `whisper_device` | `cuda` | Preferred inference device |
| `whisper_compute_type` | `float16` | Preferred CUDA compute format |
| `whisper_local_files_only` | `false` | Allow first-run model download |
| `vibe_whisper_model` | `small` | Voice-note transcription model |
| `vibe_whisper_language` | `ru` | Voice-note language hint |

Set `whisper_local_files_only` to `true` only after the required model files are cached.

### Gemini

`gemini_profile_dir`, `gemini_browser_channel`, and `gemini_url` define the persistent Edge session. Timeouts and retry counts control recovery, while the typing keys emulate real keyboard events and then verify the editor retained the entire prompt.

Useful tuning keys:

- `gemini_attempts`
- `gemini_timeout_minutes`
- `gemini_recovery_seconds`
- `gemini_download_attempts`
- `gemini_type_delay_ms`
- `gemini_type_chunk_size`
- `gemini_type_chunk_pause_ms`

Very aggressive values can submit duplicate work or trigger provider limits. Change one group at a time and keep logs from the failed run.

### ComfyUI

| Key | Meaning |
| --- | --- |
| `comfy_root` | Portable ComfyUI root containing `run_nvidia_gpu.bat` |
| `comfy_url` | Preferred local API address |
| `comfy_workflow` | UI workflow path, absolute or relative to `comfy_root` |
| `comfy_input_subdir` | Parent folder under `ComfyUI/input` |
| `comfy_checkpoint` | Exact local checkpoint filename; overrides the workflow placeholder |
| `comfy_require_cuda` | Reject a CPU-only ComfyUI server |
| `comfy_expected_gpu` | Optional adapter-name substring |
| `comfy_attention_backend` | `pytorch`, `sage`, `flash`, or `auto` |
| `comfy_keep_server_running` | Keep a CineBraid-launched server alive between projects |
| `comfy_open_ui_on_start` | Open the exact configured graph for inspection |

The workflow graph remains the source of truth for mask coordinates, prompts, sampler settings, denoise, and optional output noise. `comfy_checkpoint` is intentionally the one local override because model files are not distributed.

### Video Quality And Cost

`anti_slop_candidate_count` and `anti_slop_hero_candidate_count` control how many Runway candidates may be generated. The public default is one to avoid accidental credit multiplication. `anti_slop_max_candidates` is a hard ceiling.

Semantic video review can be disabled with:

```json
"video_qc_semantic": false
```

Pixel-level checks and file validation still run.

Motion validation is enabled by default:

| Key | Default | Meaning |
| --- | --- | --- |
| `video_qc_require_motion` | `true` | Reject a valid MP4 when its sampled frames are effectively unchanged |
| `video_qc_static_retry_attempts` | `2` | Additional Runway generations after a static result |
| `video_qc_min_motion_delta` | `0.0025` | Minimum adjacent-frame change used by the static detector |
| `video_qc_min_motion_range` | `0.008` | Minimum temporal pixel range across the selected window |
| `video_qc_min_active_motion_ratio` | `0.01` | Minimum share of the frame showing meaningful change |
| `video_allow_still_fallback` | `false` | Explicitly allow a source still to replace a missing generated take |
| `video_fallback_force_motion` | `false` | Add a subtle editorial push when the optional still fallback is enabled |

The detector first searches for a stable window that contains real motion. A downloaded static take
is archived under `video_qc/rejected_static`, then the same image and motion prompt are submitted
again with an explicit visible-motion instruction. After the retry budget is exhausted, the scene
remains in `needs_regeneration`, the video stage fails safely, and montage does not start. Set
`video_allow_still_fallback` only when a deliberate still-image replacement is acceptable.

### Montage

| Key | Meaning |
| --- | --- |
| `ffmpeg_video_width`, `ffmpeg_video_height` | Final raster size |
| `ffmpeg_fps` | Final frame rate |
| `montage_intro_path` | Optional video intro |
| `montage_outro_path` | Optional image or video end card |
| `montage_outro_seconds` | Still end-card duration |
| `montage_outro_fade_seconds` | End-card fade duration |
| `montage_label` | Artist or label shown in the opening title |
| `montage_title_separator` | Separator between label and project title |
| `montage_title_scene` | Preferred main shot for the title |
| `montage_title_seconds` | Title duration |

Paths may be absolute or repository-relative. Private branding media belongs outside the repository or under ignored `assets/private`.

### Queue Recovery

The queue distinguishes transient project failures from infrastructure failures. Relevant settings are:

- `queue_transient_retries`
- `queue_infrastructure_retries`
- `queue_transient_deferrals`
- `queue_retry_base_seconds`
- `queue_retry_max_seconds`

The production runner still owns a global execution lock, so retries never create parallel browser projects.

## Syntx Worker Settings

`config.json` is copied into each project's isolated `syntx_queue` and then augmented with project-specific image, prompt, output, log, and profile paths.

Important groups:

- **Connection**: `syntx_url`, `connection_mode`, `browser_channel`, `profile_dir`.
- **Model**: `generation_model`, ratio and duration checks.
- **Discovery**: API polling, message discovery, orphan and stall thresholds.
- **Download**: exact-card click attempts, direct video URL fallback, file-size verification, persistent pending records.
- **Recovery**: browser restart, page reload, request retries, and preparation retries.
- **Input**: keyboard typing delay and attachment validation.
- **Selectors**: provider-specific DOM selectors maintained in one object.

`selectors` are operational code. A provider UI update should be fixed in `config.example.json`, tested against a real account without exposing credentials, and documented in the pull request.

## Standalone Worker

The dashboard sets `SYNTX_CONFIG_PATH` automatically. To run `main.py` manually with another config:

```powershell
$env:SYNTX_CONFIG_PATH = 'D:\private\syntx-worker.json'
.\.venv\Scripts\python.exe .\main.py
```

The environment variable changes only the worker config; project paths inside that config still resolve relative to the repository root.
