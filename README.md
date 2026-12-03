# alpaca

Makes an OpenAI-compatible model server look like Ollama, so apps that only support Ollama can use it.

## Why

A lot of apps (Open WebUI, editor plugins, random scripts) only talk to Ollama on port 11434. The server I wanted to run on my GPU box was a lot faster but only had an OpenAI-style API. alpaca sits on port 11434, translates the Ollama requests, and forwards them.

It's been running in front of my server since November, including through a switch to a different backend, with no changes on the client side.

## Features

- `/api/chat` and `/api/generate` are translated to `/v1/chat/completions`. Streaming (NDJSON) and non-streaming both work, along with tool calls, images and thinking output.
- `/api/tags`, `/api/show`, `/api/ps` and `/api/version` are answered locally in Ollama's format.
- Everything under `/v1/` is passed through as-is, including `/v1/messages` if the upstream supports it (so Claude Code works too).
- The model can be listed under any Ollama names you want. They all map to the same upstream model.
- `/api/pull`, `create`, `delete`, `copy`, `push` and embeddings return 501.

One file, one dependency (`aiohttp`).

## Usage

```bash
git clone https://github.com/ChainedTears/alpaca && cd alpaca
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
ALPACA_UPSTREAM=http://127.0.0.1:8080 .venv/bin/python alpaca.py
```

Then point an Ollama client at `http://<host>:11434`:

```bash
curl http://localhost:11434/api/chat -d '{"model": "my-model", "messages": [{"role": "user", "content": "hi"}]}'
```

`alpaca.service` is an example systemd user unit.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `ALPACA_UPSTREAM` | `http://127.0.0.1:8080` | OpenAI-compatible server to forward to |
| `ALPACA_UPSTREAM_MODEL` | first model on `/v1/models` | model name the upstream expects |
| `ALPACA_MODELS` | upstream model name | comma-separated Ollama names to list |
| `ALPACA_PORT` | `11434` | listen port |
| `ALPACA_HOST` | `0.0.0.0,::` | listen addresses |
| `ALPACA_CONTEXT` | `131072` | context length reported to clients |
| `ALPACA_VISION` | `0` | `1` to report image support |
| `ALPACA_MODEL_BYTES`, `ALPACA_PARAMETER_SIZE`, `ALPACA_QUANT`, `ALPACA_FAMILY` | | optional metadata for `/api/tags` and `/api/show` |
| `ALPACA_OLLAMA_VERSION` | `0.40.17` | version reported by `/api/version` (some clients check it) |

## Notes

- No auth, same as Ollama. Keep it on a trusted network or behind a reverse proxy.
- One upstream at a time.
- Tested with two OpenAI-compatible backends, using Open WebUI, Hermes Agent and Claude Code as clients. Anything that implements streaming `/v1/chat/completions` should work.

## License

MIT
