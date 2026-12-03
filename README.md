# alpaca

alpaca makes any OpenAI-compatible model server look like Ollama. People mistake alpacas for llamas all the time, and that is more or less the whole idea: apps that only know how to talk to Ollama can't tell the difference.

## Why it exists

A lot of tools support Ollama and nothing else. Open WebUI, editor plugins, and plenty of small scripts all expect Ollama's API on port 11434. Meanwhile, the fastest way to run a large model on a home GPU server was a different server that only spoke the OpenAI API. Giving up that speed wasn't worth it, and neither was reconfiguring every app that already worked, so alpaca became a small translator that sits on Ollama's port and forwards everything to the real server.

It has been the front door to that GPU server since November. In that time the server behind it was swapped for a completely different one, and none of the apps using it noticed.

## What it does

- **Translates Ollama's chat API.** `/api/chat` and `/api/generate` become `/v1/chat/completions` requests upstream, and the replies are converted back into Ollama's format, either streamed as NDJSON or as a single JSON reply. Tool calls, images and thinking output all carry over.
- **Answers Ollama's metadata endpoints itself.** `/api/tags`, `/api/show`, `/api/ps` and `/api/version` reply the way Ollama would, so clients see a normal model list and can check whether the model is loaded.
- **Passes the OpenAI side straight through.** Anything under `/v1/` goes to the upstream unchanged. That includes Anthropic-style `/v1/messages` if your server supports it, which means Claude Code can use the same port.
- **Lets you pick the model names.** You can advertise the upstream model under any Ollama names you want, including names your apps were already set up with, and every one of them goes to the same model.
- **Says no to what it can't do.** Pulling, creating, deleting and copying models, as well as embeddings, return a clear 501 error, because the upstream serves whatever model it has loaded.

It's a single Python file (about 500 lines) with one dependency, `aiohttp`.

## Running it

```bash
git clone https://github.com/ChainedTears/alpaca && cd alpaca
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
ALPACA_UPSTREAM=http://127.0.0.1:8080 .venv/bin/python alpaca.py
```

Then point any Ollama client at `http://<this machine>:11434`:

```bash
curl http://localhost:11434/api/chat -d '{"model": "my-model", "messages": [{"role": "user", "content": "hi"}]}'
```

To keep it running, `alpaca.service` is a systemd user unit you can edit and install.

## Configuration

Everything is set with environment variables. Only `ALPACA_UPSTREAM` really matters.

| Variable | Default | What it does |
|---|---|---|
| `ALPACA_UPSTREAM` | `http://127.0.0.1:8080` | the OpenAI-compatible server to forward to |
| `ALPACA_UPSTREAM_MODEL` | first model on `/v1/models` | the model name the upstream expects |
| `ALPACA_MODELS` | the upstream model's name | comma-separated Ollama names to advertise |
| `ALPACA_PORT` | `11434` | port to listen on (Ollama's default) |
| `ALPACA_HOST` | `0.0.0.0,::` | addresses to listen on, IPv4 and IPv6 |
| `ALPACA_CONTEXT` | `131072` | context length reported to clients |
| `ALPACA_VISION` | `0` | set to `1` to report image support |
| `ALPACA_MODEL_BYTES`, `ALPACA_PARAMETER_SIZE`, `ALPACA_QUANT`, `ALPACA_FAMILY` | | optional details for `/api/tags` and `/api/show` |
| `ALPACA_OLLAMA_VERSION` | `0.40.17` | the version `/api/version` reports, since some clients check it |

## Things to know

- There is no authentication, the same as Ollama itself. Keep it on a network you trust, or put it behind a reverse proxy that handles logins.
- It serves one upstream at a time. Every advertised name goes to the same model.
- It has been used with two different OpenAI-compatible servers, with Open WebUI, Hermes Agent and Claude Code as clients. Other servers should work as long as they implement `/v1/chat/completions` with streaming.

## License

MIT, see `LICENSE`.
