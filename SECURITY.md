# Security Policy

## Supported Version

Security fixes currently target the latest `main` branch. There are no stable release branches during alpha.

## Reporting A Vulnerability

Use a [private GitHub security advisory](https://github.com/DenisGeide/CineBraid-Studio/security/advisories/new) for vulnerabilities involving:

- Browser profile or cookie exposure.
- Arbitrary file read/write through project IDs, uploads, or config paths.
- Command execution or argument injection.
- Dashboard access outside localhost.
- Secret leakage in logs or exported projects.
- Unsafe ComfyUI workflow or model-path handling.

Do not open a public issue containing credentials, account identifiers, private URLs, copyrighted media, or a working exploit against a third-party service.

Include the affected revision, operating system, reproduction steps, impact, and a minimal sanitized proof. Reports are reviewed on a best-effort basis; there is no guaranteed response SLA during alpha.

## Security Assumptions

- The workstation user and local project directory are trusted.
- The dashboard is bound to `127.0.0.1` and is not exposed publicly.
- Browser profiles and local configs are private credentials.
- ComfyUI runs on localhost or another explicitly trusted host.
- Third-party sites, generated files, and model weights are untrusted inputs.

## Safe Operation

- Keep `dashboard_host` on `127.0.0.1`.
- Use dedicated browser profiles.
- Never commit `config.json`, `pipeline_config.json`, cookies, profiles, projects, or logs.
- Download models and custom nodes from sources you trust and review their licenses.
- Keep browsers, Python dependencies, NVIDIA drivers, and ComfyUI updated.
- Review an exported project before sharing it; prompts and source lyrics may be sensitive.
- Revoke provider sessions immediately after suspected profile exposure.

The project does not attempt to bypass provider authentication, billing, rate limits, moderation, or safety controls. Reports requesting such bypasses are out of scope.
