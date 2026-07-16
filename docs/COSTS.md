# Costs And External Services

This page reflects publicly listed prices on **July 16, 2026**. Prices, taxes, currencies, included models, and usage limits can change without a CineBraid release. Always confirm the linked provider page before subscribing.

## No Separate API Bill By Default

The default CineBraid configuration uses:

- Local Python, Faster Whisper, FFmpeg, ComfyUI, and montage processing.
- Codex CLI authenticated with a ChatGPT plan.
- Gemini through its normal web application.
- Runway through the Syntx.ai web interface.

It does not require Gemini, Runway, or OpenAI API keys. Choosing API-key authentication for Codex changes that component to usage-based API billing.

## Recurring Services

### Codex CLI

The current full-quality planning path requires a working `codex` executable. OpenAI's current public pricing lists:

- Free: $0/month for light use.
- Plus: $20/month.
- Pro: from $100/month with higher limits.
- API key: token-based API pricing instead of a ChatGPT subscription.

For repeated multi-scene projects, free limits may not be sufficient. See the official [Codex documentation](https://developers.openai.com/codex/cli) and [ChatGPT pricing](https://chatgpt.com/pricing).

### Gemini

Google offers free Gemini access with lower limits. The US Google One page currently lists:

- Google AI Plus: $9.99/month.
- Google AI Pro: $19.99/month.

The public CineBraid example targets Gemini's Pro image-generation experience. Availability and limits vary by account and region. See [Google One plans](https://one.google.com/about/plans).

### Syntx.ai And Runway

The included adapter logs into [Syntx.ai](https://syntx.ai) and opens its Runway chat. Therefore the working account needs enough Syntx plan access or credits for `Gen-4.5 Image to Video`.

Syntx.ai pricing is provider-specific and is not hard-coded here. Check the plan page shown inside the account.

This distinction matters: buying a direct Runway subscription does **not** necessarily add credits to a separate Syntx.ai account. The current adapter does not log into `app.runwayml.com` and does not use the Runway API.

For market reference, Runway's direct public page currently lists:

- Free: $0 with 125 one-time credits.
- Standard: $15/month, or $12/month equivalent when billed annually.
- Pro: $35/month, or $28/month equivalent when billed annually.
- Max: $95/month, or $76/month equivalent when billed annually.

See [Runway pricing](https://runwayml.com/pricing?tool=runway) and its [credit guide](https://help.runwayml.com/hc/en-us/articles/15124877443219-How-do-credits-work).

## Free Local Components

| Component | Software cost | Notes |
| --- | --- | --- |
| CineBraid Studio | Free | AGPL-3.0 source |
| Python and Python packages | Free | Package licenses remain independent |
| ComfyUI | Free | Models and custom nodes may have separate licenses |
| Faster Whisper | Free | Model download and local compute required |
| FFmpeg through `imageio-ffmpeg` | Free | Used for media probing and assembly |
| Ollama | Free | Optional and not yet a full replacement for every planning stage |
| DaVinci Resolve | Free | Optional manual finishing |

Blackmagic currently lists DaVinci Resolve Studio at a one-time **$295**, but the free Resolve edition can import the exported edit files for the intended workflow. See [DaVinci Resolve](https://www.blackmagicdesign.com/products/davinciresolve/studio).

## Practical Budget

A practical no-API monthly baseline is:

```text
ChatGPT Plus       $20.00
Google AI Pro      $19.99
Syntx.ai access    provider-specific
--------------------------------------
Known subtotal     $39.99 + Syntx.ai
```

Free tiers may reduce the subtotal for testing, but long unattended projects are more likely to hit rate or generation limits.

## Costs Not Included

- GPU purchase and depreciation.
- Electricity and storage.
- A licensed inpainting checkpoint if the selected model is paid.
- Music, stock, fonts, intro/outro assets, and other content rights.
- Additional generation credits caused by retries or multiple candidates.
- Currency conversion, tax, and regional pricing.

The public config keeps candidate counts at one. Increasing candidate counts can multiply video-generation cost directly.
