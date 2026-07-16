# Third-Party Software And Services

CineBraid Studio is an independent orchestration project. Names and links below identify interoperability targets; they do not imply endorsement or affiliation.

## Online Services

- [OpenAI Codex CLI](https://developers.openai.com/codex/cli) - structured planning backend in the default configuration.
- [Google Gemini](https://gemini.google.com/) - still-image generation through the web application.
- [Syntx.ai](https://syntx.ai) - current browser host for Runway generation.
- [Runway](https://runwayml.com/) - image-to-video model exposed by the current Syntx.ai workflow.

Each service has independent account, subscription, content, privacy, and acceptable-use terms. This repository does not grant access to any service or transfer credits between providers.

## Local Applications

- [ComfyUI](https://github.com/comfy-org/ComfyUI) - local graph execution and image processing.
- [ComfyUI Impact Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack) - supplies `MaskRectArea` for the included workflow.
- [Ollama](https://ollama.com/) - optional local structured-generation endpoint.
- [DaVinci Resolve](https://www.blackmagicdesign.com/products/davinciresolve) - optional editor for FCPXML/EDL handoff.
- [FFmpeg](https://ffmpeg.org/) - media processing, reached through the installed Python distribution or system binary.

## Python Dependencies

Runtime dependencies are declared in `pyproject.toml` and `requirements.txt`. They retain their own licenses. Installing CineBraid does not relicense those packages under AGPL.

Key packages include Playwright, FastAPI, Uvicorn, Pillow, NumPy, HTTPX, imageio-ffmpeg, and faster-whisper.

## Models And Weights

No ComfyUI checkpoint, Whisper model cache, or other model weight is included in this repository. Users must obtain compatible models separately and comply with each model's license and usage restrictions.

The public ComfyUI workflow contains `YOUR_INPAINT_CHECKPOINT.safetensors` as a placeholder. `pipeline_config.json` supplies the actual local filename.

## User Assets And Outputs

The AGPL license covers CineBraid's source code and included workflow. It does not automatically grant rights to:

- Music, lyrics, recordings, fonts, logos, QR codes, intros, or outros.
- Generated images and videos subject to provider terms.
- Faces, trademarks, locations, or other protected material depicted in output.
- Third-party models and custom nodes.

Users are responsible for obtaining the rights required for their inputs, outputs, and intended distribution.
