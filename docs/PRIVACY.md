# Privacy And Account Safety

CineBraid Studio stores production state on the local machine and does not include its own telemetry or analytics client. It still sends selected project data to the external services that perform planning, image generation, and video generation.

## Data Stored Locally

The following paths can contain sensitive or copyrighted material:

- `projects/` - music, lyrics, briefs, prompts, images, videos, timelines, and logs.
- `browser_profiles/` - Gemini account session.
- `browser_profile/` - Syntx.ai account session.
- `cookies.json` - optional exported browser credentials.
- `pipeline_config.json` and `config.json` - local paths, service URLs, and operational settings.
- `logs/` and project logs - errors, prompts, filenames, and provider state.
- ComfyUI input/output folders - temporary and processed project images.

All of these are ignored by the repository's `.gitignore`. Git ignore rules reduce accidental commits; they do not encrypt files or restrict other local users.

## Data Sent To Providers

### Structured LLM Backend

The current Codex CLI path receives the creative brief, song vibe, lyrics, local audio-analysis summary, scene metadata, and, for relevant visual stages, up to two contact-sheet images. The selected OpenAI account or API authentication governs retention and usage.

When Ollama fallback is used, the request is sent to the configured local Ollama endpoint instead.

### Gemini

Gemini receives image prompts and the conversation context needed for visual consistency. Source music is not uploaded by the Gemini adapter.

### Syntx.ai / Runway

The video stage uploads each processed source image and its short motion prompt. Account and generation metadata are handled by Syntx.ai and the underlying provider according to their policies.

### ComfyUI

ComfyUI processing is local when `comfy_url` points to localhost. Configuring a remote ComfyUI server sends project images to that server.

## Browser Profiles Are Credentials

A persistent profile may contain authenticated cookies, local storage, account identifiers, and browsing state. Treat the entire directory like a password:

- Do not commit, archive publicly, or attach it to an issue.
- Do not share `cookies.json`.
- Restrict local filesystem access.
- Revoke sessions from the provider account if a profile is exposed.
- Use dedicated profiles rather than a personal daily browser profile.

The public repository contains no session files and no account-specific chat URL.

## Safe Issue Reports

Before attaching diagnostics:

1. Remove browser profiles and cookies completely.
2. Replace usernames and absolute home-directory paths.
3. Remove account IDs, chat IDs, task IDs, and private URLs.
4. Remove music, lyrics, faces, generated client media, and branding assets unless sharing rights are clear.
5. Review logs for prompts and filenames.
6. Prefer the smallest reproducible state fixture.

Security issues involving credentials should use a private GitHub security advisory, not a public issue. See [SECURITY.md](../SECURITY.md).

## Dashboard Exposure

The dashboard defaults to `127.0.0.1` and has no user authentication. Do not bind it to `0.0.0.0`, forward its port, or place it behind a public tunnel without adding an authenticated reverse proxy and reviewing every media route.

## Deleting Local Data

Stop the relevant project and close its automation browsers before deletion.

- Delete a project from the dashboard to remove its project directory after double confirmation.
- Remove `browser_profiles/gemini_edge` to clear the dedicated Gemini session.
- Remove `browser_profile` to clear the dedicated Syntx session.
- Remove the optional `cookies.json` export after successful one-time import.
- Review ComfyUI's `input/pasted` and `output/syntx_pipeline` directories for retained copies.

Deleting local data does not delete provider-side conversations or generated assets. Use each provider's account controls for that.
