# Troubleshooting

Start with the dashboard journal and the project's `logs/last-error.txt`. Provider failures often look similar in the browser but have different recovery rules in the saved state.

## Dashboard Does Not Open

1. Read the console URL. If port `8765` is occupied, another port is selected.
2. Read `.dashboard-url` from the repository root.
3. Verify the server:

```powershell
Invoke-RestMethod http://127.0.0.1:8765/api/health
```

4. Run the launcher again. It detects an existing dashboard and opens it instead of starting a second server on the same preferred port.

## Dependency Installation Fails

Confirm the interpreter:

```powershell
py --version
.\.venv\Scripts\python.exe --version
```

Then reinstall:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Faster Whisper and its runtime wheels may lag behind a brand-new Python release. Python 3.12 or 3.13 is the conservative choice for a fresh Windows installation.

## Codex Status Is Red

```powershell
where.exe codex
codex --version
codex
```

Complete sign-in in the interactive CLI, then restart the failed stage. CineBraid does not read an API key from the repository.

If structured generation exits or times out, inspect the project's event journal. A malformed or partial JSON result is rejected before it can corrupt the storyboard.

## Gemini Sign-In Says The Browser Is Unsafe

Use the **Gemini** button in the dashboard. It opens normal Edge without Playwright automation flags for the sign-in step. Sign in, open Gemini, then close that Edge window so CineBraid can verify the saved profile.

Do not repeatedly attempt Google sign-in inside an automation-controlled Chrome window. If the dedicated profile is corrupted, stop all Gemini work, move `browser_profiles/gemini_edge` to a private backup, and repeat the dashboard login flow.

## Gemini Generates Repeated Images

Pause the project before manual intervention. Check whether the expected raw file already exists in `gemini_raw` and whether the scene record points to it.

The adapter normally stops the response after the first full-size image and tries all supported download paths before regenerating. Repetition usually means one of these changed:

- Gemini's stop button or image toolbar markup.
- The full-size source URL behavior.
- Account access or generation limits.
- The image passed validation but project state could not be written.

Keep the screenshot and project log, then report the exact Gemini UI language and browser version. Do not publish the browser profile.

## Gemini Image Exists But Is Not Downloaded

The stage tries the full-size download button, rendered source retrieval, and the response's More menu. It validates dimensions, aspect ratio, file size, and content before accepting a file.

If all paths fail:

1. Confirm the browser can download an image manually.
2. Check antivirus or controlled-folder access for the project directory.
3. Verify account storage and generation limits.
4. Preserve `project.json` and logs; resume the stage instead of starting a full restart.

## ComfyUI Opens The Wrong Graph

The API job can still use the configured graph even when the browser displays an older tab. Verify:

```json
"comfy_workflow": "ComfyUI/user/default/workflows/cinebraid-delete-watermark-v2.json"
```

Restart ComfyUI after CineBraid installs its small frontend extension. The URL should contain a `syntx_workflow` parameter, and the graph title should match the configured JSON file.

## ComfyUI Reports Missing Nodes

- `MaskRectArea`: install or update [ComfyUI Impact Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack).
- `LoadImageDataSetFromFolder`: update core ComfyUI.
- `ImageAddNoise`: update core ComfyUI.

The public workflow no longer depends on decorative TinyTerra text nodes.

## ComfyUI Cannot Find The Checkpoint

Set `comfy_checkpoint` to the exact filename shown by ComfyUI's checkpoint loader and confirm the file exists under `ComfyUI/models/checkpoints` or another configured model path.

The value in `pipeline_config.json` overrides the public workflow placeholder.

## ComfyUI Is Using CPU Or The Wrong GPU

Open `http://127.0.0.1:8188/system_stats` or the active port shown in the journal. The `devices` list should report CUDA.

Keep:

```json
"comfy_require_cuda": true
```

Set `comfy_expected_gpu` to a distinctive adapter-name fragment when strict selection is required. CineBraid launches the portable Python entry with the NVIDIA command line rather than launching ComfyUI on CPU.

## Runway Shows `Video generation failed`

An explicit failed response is detected quickly and advances to the configured retry. The adapter refreshes the page when needed and reopens the same chat URL.

If simple text succeeds while meaningful prompts fail, test the same image and prompt manually. The cause may be account moderation, provider-side capacity, an unsupported subject, or a stale Syntx session. CineBraid cannot and should not bypass provider safety policy.

## Video Generated But Is Missing From Disk

The adapter records the exact response card and tries the server-provided video URL before the exact card's download button. A successful generation remains in `syntx_queue/pending_downloads` until a verified MP4 reaches the project.

Resume the video stage. It should recover the pending task instead of submitting the prompt again. Do not delete `syntx_queue` while recovering a paid generation.

## Runway Returned A Static Video

CineBraid samples the downloaded MP4 and measures adjacent-frame change, temporal pixel range, and
the portion of the frame that actually changes. A valid container with effectively identical frames
is not marked complete.

The rejected take is preserved in `video_qc/rejected_static`, the same source frame is regenerated,
and retry prompts explicitly request visible motion from the first second. The default budget is two
additional generations. If every generated take remains static, the scene stays pending and montage
does not start. CineBraid does not silently replace the missing Runway shot with a moving photograph.
An optional still fallback exists only behind `video_allow_still_fallback: true`.

For an existing project, resume the video stage. Old final videos and candidate files without
detectable motion are rechecked and replaced automatically. Raising the retry count increases
provider credit usage.

## A Prompt Was Submitted More Than Once

Inspect `syntx_queue/pending_downloads` and the event journal. Duplicate submissions are prevented when the worker can identify an active or completed task. They can still occur after a provider returns no task ID, no response card, and no stable status for longer than all configured orphan thresholds.

Before reducing thresholds, compare the provider's actual queue time during peak load. Short thresholds make duplication more likely.

## Several Projects Appear To Be Running

Only one project can own `PipelineRunner._execution_lock`. Other cards may temporarily retain a stale `running` status after a hard process exit until queue reconciliation updates them.

Refresh the dashboard and inspect `/api/queue`. There should be one `active` item and the rest under `pending`. Restarting the dashboard triggers reconciliation without deleting completed artifacts.

## `PermissionError` Replacing `project.json`

CineBraid retries common Windows sharing violations. Persistent failures usually mean antivirus, backup software, an editor, or another process is holding the file.

- Close programs watching `project.json`.
- Exclude only the private `projects` folder from overly aggressive real-time backup, if acceptable.
- Verify the user can create and rename files in the project directory.
- Resume the stage; existing generated artifacts remain available.

## Final Video Is Missing

Check the stage order:

- Every scene needs a validated video path.
- `montage` must be completed.
- Optional intro/outro files must exist or be left blank.
- The draft must pass MP4 validation before it is mirrored to `output/01_FINAL_VIDEO`.

The authoritative edit diagnostics are in `draft/timeline.json`, the project journal, and `logs/last-error.txt`.

## Useful Local Endpoints

| Endpoint | Purpose |
| --- | --- |
| `/api/health` | Dashboard liveness |
| `/api/system` | Codex, Gemini, ComfyUI, and Syntx readiness |
| `/api/projects` | Project summaries |
| `/api/queue` | Active and pending queue state |

These endpoints are local and unauthenticated. Do not expose them publicly.
