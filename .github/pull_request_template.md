## Summary

Describe the user workflow or failure being improved.

## State And Artifact Invariants

Explain how resume behavior, idempotency, queue serialization, and file validation remain correct.

## Verification

- [ ] `python -m pytest -q`
- [ ] JSON templates still parse
- [ ] JavaScript syntax checked when UI changed
- [ ] Real-provider verification documented when an adapter changed
- [ ] No credentials, profiles, private URLs, generated media, local paths, or model weights included

## Cost, Privacy, And Terms Impact

Describe any change to provider calls, candidate counts, uploaded data, account behavior, or third-party terms.
