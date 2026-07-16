# Installation

CineBraid Studio is currently tested on Windows 11 with an NVIDIA GPU. The local dashboard may run elsewhere, but the bundled launcher, browser discovery, CUDA checks, and ComfyUI portable integration are Windows-first.

## 1. System Requirements

### Required

- Windows 11.
- Python 3.11-3.14 available through the `py` launcher.
- Google Chrome and Microsoft Edge.
- An NVIDIA GPU with current drivers for the default ComfyUI and Whisper configuration.
- Enough disk space for ComfyUI, an inpainting checkpoint, Whisper models, browser profiles, and generated media.
- Git for cloning and updating the source.

There is no measured universal VRAM minimum. Required memory depends mainly on the chosen ComfyUI checkpoint and image resolution. A smaller checkpoint, CPU Whisper fallback, and lower output resolution reduce hardware requirements but also reduce speed or quality.

### Official Downloads

- [Python for Windows](https://www.python.org/downloads/windows/)
- [Git for Windows](https://git-scm.com/download/win)
- [Google Chrome](https://www.google.com/chrome/)
- [Microsoft Edge](https://www.microsoft.com/edge/download)
- [NVIDIA drivers](https://www.nvidia.com/Download/index.aspx)
- [ComfyUI](https://github.com/comfy-org/ComfyUI)
- [Codex CLI](https://developers.openai.com/codex/cli)
- [Ollama for Windows](https://ollama.com/download/windows) (optional fallback)
- [DaVinci Resolve](https://www.blackmagicdesign.com/products/davinciresolve) (optional editor)

## 2. Clone And Bootstrap

```powershell
git clone https://github.com/DenisGeide/CineBraid-Studio.git
cd CineBraid-Studio
.\start_pipeline.bat
```

The launcher performs four local actions:

1. Copies `pipeline_config.example.json` to `pipeline_config.json` if no local config exists.
2. Copies `config.example.json` to `config.json` if no local Syntx config exists.
3. Creates `.venv` and installs `requirements.txt` when dependencies are missing.
4. Starts the FastAPI dashboard and restarts it after an unexpected server exit.

These generated configs are ignored by Git. Existing configs are never overwritten by the launcher.

## 3. Configure The Planning Backend

The current full-quality treatment and storyboard path calls `codex exec` with a strict JSON schema. Install the Codex CLI, sign in with an eligible ChatGPT account, and verify:

```powershell
codex --version
codex
```

Close the interactive session after sign-in. CineBraid invokes short-lived, read-only, ephemeral Codex processes for structured planning.

`QualityLLM` also contains an Ollama fallback. Some stages deliberately disable it because incomplete structured storyboards are more expensive than stopping early. For that reason, Ollama alone is not yet a drop-in replacement for every production stage.

## 4. Configure Gemini

1. Start CineBraid Studio.
2. Click **Gemini** in the top bar.
3. A normal Microsoft Edge window opens with a dedicated profile.
4. Sign in to Google, open Gemini, and close that Edge window.
5. Wait for the dashboard's Gemini status to turn ready.

The profile is stored in `browser_profiles/gemini_edge` and is ignored by Git. Do not copy or publish it.

Gemini automation uses a visible browser, keyboard input, image-generation mode selection, response stopping, and download validation. A Google account with sufficient image-generation limits is required.

## 5. Configure ComfyUI

### Install Portable ComfyUI

Download the official NVIDIA Windows portable archive, extract it, and confirm that `run_nvidia_gpu.bat` works. The public example expects:

```text
C:\ComfyUI_windows_portable\
|-- run_nvidia_gpu.bat
|-- python_embeded\python.exe
`-- ComfyUI\main.py
```

If your folder differs, edit `comfy_root` in `pipeline_config.json`.

### Install Required Nodes

Install the [ComfyUI Impact Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack). The included workflow uses its `MaskRectArea` node. It also uses recent built-in ComfyUI nodes including `LoadImageDataSetFromFolder` and `ImageAddNoise`, so update ComfyUI if either node is missing.

### Install The Workflow

```powershell
$ComfyRoot = 'C:\ComfyUI_windows_portable'
$WorkflowDir = Join-Path $ComfyRoot 'ComfyUI\user\default\workflows'
New-Item -ItemType Directory -Force $WorkflowDir | Out-Null
Copy-Item '.\workflows\comfyui\cinebraid-delete-watermark-v2.json' $WorkflowDir
```

The matching config value is:

```json
"comfy_workflow": "ComfyUI/user/default/workflows/cinebraid-delete-watermark-v2.json"
```

### Install An Inpainting Checkpoint

The repository does not redistribute model weights. Obtain a compatible SDXL inpainting checkpoint whose license permits your use, place it in:

```text
ComfyUI\models\checkpoints\
```

Then set its exact filename:

```json
"comfy_checkpoint": "YOUR_REAL_CHECKPOINT_FILENAME.safetensors"
```

The config value overrides the placeholder stored in the public workflow. The supplied mask is tuned for a lower-right watermark region on 16:9 frames. Open the graph in ComfyUI and adjust `MaskRectArea` for another layout.

### Verify GPU Settings

The safe public defaults are:

```json
"comfy_require_cuda": true,
"comfy_expected_gpu": "",
"comfy_attention_backend": "pytorch"
```

Set `comfy_expected_gpu` to a unique part of the adapter name only when the machine has several GPUs and a strict check is useful.

## 6. Configure Syntx.ai And Runway

The current video adapter drives the Runway chat hosted by Syntx.ai; it does not call the Runway API.

1. Open [Syntx.ai](https://syntx.ai) in a normal browser and confirm that the account has access to Runway `Gen-4.5 Image to Video`.
2. In `config.json`, set `syntx_url` to the Runway page or the exact persistent chat URL used by the account.
3. Keep `connection_mode` as `new_browser` for the dedicated `browser_profile`.
4. Start a video stage and complete the first sign-in in the visible Chrome window when requested.

The optional `cookies_import_file` setting can import an existing session from a local `cookies.json`, but cookie exports are credentials. Keep the file local, limit access to it, and never commit or share it.

## 7. Optional Intro, Outro, And Title

Set local paths in `pipeline_config.json`:

```json
"montage_intro_path": "D:/Media/intro.mp4",
"montage_outro_path": "D:/Media/end-card.png",
"montage_label": "ARTIST",
"montage_title_separator": " - "
```

Empty intro or outro paths disable that asset. CineBraid normalizes supplied media to the final frame size and frame rate before concatenation.

## 8. First Project

1. Open the dashboard URL.
2. Confirm that Codex, Gemini, ComfyUI, and Syntx indicators are ready or intentionally pending their first launch.
3. Create a project with a title and music file.
4. Add lyrics, creative brief, and song vibe when available.
5. Review the generated treatment before starting the storyboard.
6. Use **Run stage** for supervised setup or **Run all** after every account and local service has been verified.

The first transcription can download Whisper model files when `whisper_local_files_only` is `false`. The first ComfyUI run can also take longer while models are loaded into VRAM.

## 9. Development Setup

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Live Gemini, Syntx.ai, Runway, and ComfyUI sessions are not required for the unit test suite.
