# Contributing

Contributions that improve reliability, provider compatibility, output quality, documentation, and privacy are welcome.

## Before Opening A Change

- Search existing issues and pull requests.
- Keep provider-specific behavior isolated in its adapter.
- Do not include credentials, private chat URLs, browser profiles, generated client media, model weights, or local absolute paths.
- Confirm that a proposed automation change follows the external provider's terms and does not bypass access, payment, rate, or safety controls.
- Discuss large state-schema or pipeline-order changes in an issue first.

## Development Setup

```powershell
git clone https://github.com/DenisGeide/CineBraid-Studio.git
cd CineBraid-Studio
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item pipeline_config.example.json pipeline_config.json
Copy-Item config.example.json config.json
```

Local config files are ignored by Git.

## Verification

Run the automated checks:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check pipeline main.py tests\test_pipeline_core.py tests\test_restart_after_active.py tests\test_syntx_automation.py
node --check pipeline\static\app.js
```

Changes to Gemini, Syntx.ai, or ComfyUI integration also need a manual verification note containing:

- Browser and provider UI language.
- Stage and recovery path tested.
- Whether the generation was fresh, resumed, or recovered from a pending download.
- Sanitized evidence that the final file passed validation.

Never attach an authenticated profile or raw cookie export.

## Tests

- Add focused unit tests for state transitions, parsing, retry classification, and artifact selection.
- Use synthetic media and temporary directories.
- Mock provider I/O; CI does not log into paid services.
- Preserve idempotency: a second run with valid completed artifacts should not buy or generate them again.
- Test malformed and partial provider responses, not only the happy path.

## Code Style

- Target Python 3.11+.
- Use type annotations for public functions and data exchanged across modules.
- Keep comments focused on non-obvious recovery behavior.
- Prefer structured JSON parsing and explicit state machines over text scraping.
- Keep user-visible strings clear and short; the current dashboard language is Russian.
- Avoid unrelated refactors in provider fixes.

## Pull Requests

A pull request should explain:

1. The failure or user workflow being improved.
2. The state and artifact invariants that remain true.
3. Tests and manual verification performed.
4. Any cost, privacy, account, or terms-of-service impact.
5. Migration steps for config or project state.

## License

By contributing, you agree that your contribution is licensed under the repository's [GNU AGPL v3.0](LICENSE). Do not submit code, workflows, assets, or model files that you do not have the right to redistribute under compatible terms.
