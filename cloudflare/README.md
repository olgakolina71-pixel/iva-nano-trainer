# IVA API on Cloudflare

The Cloudflare Worker `iva-api` already exists and is enabled on the account's workers.dev subdomain.

## Public endpoints

- `GET /health` — Worker status and whether the inference URL is configured.
- `GET /v1/models` — lists `iva-nano-40m`.
- `POST /v1/chat/completions` — OpenAI-style chat endpoint; requires `Authorization: Bearer <IVA_PUBLIC_API_KEY>`.
- `POST /telegram/webhook` — Telegram webhook; requires Telegram's secret-token header.

## Required Worker secrets / variables

Set these in Cloudflare Worker settings (Settings → Variables and Secrets):

| Name | Type | Purpose |
|---|---|---|
| `IVA_PUBLIC_API_KEY` | Secret | Client key for the public chat API |
| `IVA_INFERENCE_URL` | Variable | Full HTTPS URL to the model server's `/v1/chat` endpoint |
| `IVA_BACKEND_TOKEN` | Secret | Must match `IVA_API_TOKEN` on the model server |
| `TELEGRAM_BOT_TOKEN` | Secret | Telegram bot token, only needed for Telegram webhook |
| `TELEGRAM_WEBHOOK_SECRET` | Secret | Random secret used to validate Telegram webhook requests |

Do not commit secret values to GitHub or send them in chat.

## Model server

The inference server is in the repository root as `serve.py`. It runs separately from Workers because it requires PyTorch and the IVA checkpoint/tokenizer files. Configure:

- `IVA_CHECKPOINT` — trained checkpoint file.
- `IVA_TOKENIZER` — SentencePiece tokenizer model.
- `IVA_API_TOKEN` — same value as Cloudflare's `IVA_BACKEND_TOKEN`.

Start it with:

```bash
uvicorn serve:app --host 0.0.0.0 --port 8000
```

Then set `IVA_INFERENCE_URL` to the public HTTPS address ending in `/v1/chat`.

The API cannot generate IVA answers until the trained checkpoint and tokenizer exist and the model server is reachable.

## Telegram

After setting the three Telegram/model secrets and the inference URL, set the bot webhook to:

```
https://api.telegram.org/bot<TELEGRAM_BOT_TOKEN>/setWebhook?url=https://<WORKER_HOST>/telegram/webhook&secret_token=<TELEGRAM_WEBHOOK_SECRET>
```

Keep the token and secret private. The webhook currently handles plain text messages and sends each message to IVA as a fresh single-turn request (no persistent chat history yet).

## OpenAI-compatible request

```json
{
  "model": "iva-nano-40m",
  "messages": [
    { "role": "user", "content": "Привет, Ива!" }
  ],
  "max_tokens": 160,
  "temperature": 0.7
}
```

Use the Worker URL as `base_url` and `/v1/chat/completions` as the endpoint.
