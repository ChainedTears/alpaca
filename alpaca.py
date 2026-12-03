#!/usr/bin/env python3
"""alpaca: make any OpenAI-compatible server look like Ollama.

Point it at a server that speaks the OpenAI API (llama-server, vLLM, LM Studio, SGLang, ...) and it
answers on Ollama's port, so apps that only know how to talk to Ollama can use that server instead:
  * /api/chat, /api/generate   translated to the upstream /v1/chat/completions (NDJSON streaming or
                               one JSON reply), including tool calls, images and thinking.
  * /api/tags, /api/show, /api/ps, /api/version, GET|HEAD /   answered here, the way Ollama would.
  * /v1/*            passed through to the upstream unchanged (OpenAI chat/completions, Anthropic
                     messages, ...); GET /v1/models lists the Ollama names instead.
  * model management (/api/pull, create, delete, copy, push) and embeddings: 501, since the upstream
    serves whatever it serves.

Configuration is all environment variables (see the README). The only required one is ALPACA_UPSTREAM.
"""
import asyncio
import hashlib
import json
import os
import time
import urllib.request
from datetime import datetime, timezone

import aiohttp
from aiohttp import web


def env(name, default=None):
    v = os.environ.get(name)
    return v if v not in (None, "") else default


UPSTREAM = env("ALPACA_UPSTREAM", "http://127.0.0.1:8080").rstrip("/")
HOST = [h.strip() for h in env("ALPACA_HOST", "0.0.0.0,::").split(",") if h.strip()]   # IPv4 and IPv6, like Ollama
PORT = int(env("ALPACA_PORT", "11434"))
CONTEXT = int(env("ALPACA_CONTEXT", "131072"))
VISION = env("ALPACA_VISION", "0") == "1"
VERSION = env("ALPACA_OLLAMA_VERSION", "0.40.17")         # what /api/version reports; some clients check it
SIZE = int(env("ALPACA_MODEL_BYTES", "0"))
FAMILY = env("ALPACA_FAMILY", "llama")
DETAILS = {"parent_model": "", "format": "gguf", "family": FAMILY, "families": [FAMILY],
           "parameter_size": env("ALPACA_PARAMETER_SIZE", ""), "quantization_level": env("ALPACA_QUANT", "")}
MODIFIED = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
HOP = {"host", "connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "content-length",
       "content-encoding"}


def discover_upstream_model():
    """The first model the upstream lists on /v1/models, for when ALPACA_UPSTREAM_MODEL isn't set."""
    for attempt in range(30):
        try:
            with urllib.request.urlopen(UPSTREAM + "/v1/models", timeout=5) as r:
                return json.load(r)["data"][0]["id"]
        except Exception:
            time.sleep(2)
    raise SystemExit(f"alpaca: could not read {UPSTREAM}/v1/models; set ALPACA_UPSTREAM_MODEL")


UPSTREAM_MODEL = env("ALPACA_UPSTREAM_MODEL") or discover_upstream_model()   # the name the upstream serves under


def _tagged(name):
    return name if ":" in name else name + ":latest"


# The Ollama names to advertise. Every one of them goes to the same upstream model.
MODELS = {_tagged(n.strip()): hashlib.sha256(_tagged(n.strip()).encode()).hexdigest()
          for n in env("ALPACA_MODELS", UPSTREAM_MODEL).split(",") if n.strip()}


def now_iso():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical(name):
    """Ollama accepts 'name' for 'name:latest'."""
    if not name:
        return None
    if name in MODELS:
        return name
    if ":" not in name and f"{name}:latest" in MODELS:
        return f"{name}:latest"
    return None


def upstream_name(name):
    """An advertised Ollama name -> the upstream's name; anything else unchanged (the upstream decides)."""
    return UPSTREAM_MODEL if canonical(name) else name


def jerr(status, msg):
    return web.json_response({"error": msg}, status=status)


# ---------- passthrough --------------------------------------------------------------------------------------------

async def passthrough(req: web.Request) -> web.StreamResponse:
    body = await req.read()
    asked = None                                 # the model name the client sent, restored in a plain JSON reply
    if body[:1] == b"{":
        try:
            obj = json.loads(body)
            if isinstance(obj, dict) and canonical(obj.get("model")):
                asked = obj["model"]
                obj["model"] = UPSTREAM_MODEL
                body = json.dumps(obj).encode()
        except ValueError:
            pass
    headers = {k: v for k, v in req.headers.items() if k.lower() not in HOP}
    sess: aiohttp.ClientSession = req.app["session"]
    try:
        async with sess.request(req.method, UPSTREAM + req.path_qs, data=body or None, headers=headers,
                                allow_redirects=False) as up:
            if asked and up.content_type == "application/json":
                data = await up.read()
                try:
                    obj = json.loads(data)
                    if isinstance(obj, dict) and obj.get("model") == UPSTREAM_MODEL:
                        obj["model"] = asked
                        data = json.dumps(obj).encode()
                except ValueError:
                    pass
                headers_out = {k: v for k, v in up.headers.items() if k.lower() not in HOP}
                return web.Response(status=up.status, body=data, headers=headers_out)
            resp = web.StreamResponse(status=up.status)
            for k, v in up.headers.items():
                if k.lower() not in HOP:
                    resp.headers[k] = v
            await resp.prepare(req)
            async for chunk in up.content.iter_any():
                await resp.write(chunk)
            await resp.write_eof()
            return resp
    except aiohttp.ClientError as e:
        return jerr(502, f"upstream unavailable: {e}")


# ---------- Ollama metadata endpoints ------------------------------------------------------------------------------

async def root(req):
    return web.Response(text="Ollama is running")


async def version(req):
    return web.json_response({"version": VERSION})


def model_entry(name):
    return {"name": name, "model": name, "modified_at": MODIFIED, "size": SIZE, "digest": MODELS[name],
            "details": DETAILS}


async def tags(req):
    return web.json_response({"models": [model_entry(n) for n in MODELS]})


async def v1_models(req):
    return web.json_response({"object": "list", "data": [
        {"id": n, "object": "model", "created": 1763000000, "owned_by": "library"} for n in MODELS]})


async def show(req):
    try:
        b = await req.json()
    except ValueError:
        b = {}
    name = canonical(b.get("model") or b.get("name"))
    if not name:
        return jerr(404, f"model '{b.get('model') or b.get('name')}' not found")
    caps = ["completion", "tools", "thinking"] + (["vision"] if VISION else [])
    return web.json_response({
        "license": "",
        "modelfile": f"# served by {UPSTREAM_MODEL} through alpaca\nFROM {name}\n",
        "parameters": "temperature 1\ntop_k 20\ntop_p 0.95",
        "template": "{{ .Prompt }}",
        "details": DETAILS,
        "model_info": {"general.architecture": FAMILY, f"{FAMILY}.context_length": CONTEXT},
        "capabilities": caps,
        "modified_at": MODIFIED,
    })


async def ps(req):
    """Report the model as loaded when the upstream says it is ready."""
    sess = req.app["session"]
    up = False
    for path in ("/v1/status", "/health", "/v1/models"):     # a loaded/idle status, a health check, or just a model list
        try:
            async with sess.get(UPSTREAM + path, timeout=aiohttp.ClientTimeout(total=3)) as r:
                if r.status != 200:
                    continue
                if path == "/v1/status":
                    up = (await r.json()).get("loaded") is True     # some servers unload the model when idle
                else:
                    up = True
                break
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            continue
    if not up:
        return web.json_response({"models": []})
    name = next(iter(MODELS))
    e = model_entry(name)
    e.update({"expires_at": "2318-08-08T00:00:00Z", "size_vram": SIZE, "context_length": CONTEXT})
    return web.json_response({"models": [e]})


async def unsupported(req):
    return jerr(501, f"{req.path} is not supported: alpaca serves whatever model the upstream has loaded")


# ---------- /api/chat and /api/generate -> /v1/chat/completions ----------------------------------------------------

def to_openai_messages(msgs):
    out, pending = [], []          # pending: ids of the last assistant turn's tool calls, consumed by tool messages
    n = 0
    for m in msgs or []:
        role = m.get("role", "user")
        content = m.get("content") or ""
        images = m.get("images") or []
        if images and role == "user":
            parts = [{"type": "text", "text": content}] if content else []
            for img in images:
                url = img if str(img).startswith("data:") else f"data:image/png;base64,{img}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
            o = {"role": role, "content": parts}
        else:
            o = {"role": role, "content": content}
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = tc.get("function", {})
                args = fn.get("arguments", {})
                cid = tc.get("id") or f"call_{n}"
                n += 1
                calls.append({"id": cid, "type": "function",
                              "function": {"name": fn.get("name", ""),
                                           "arguments": args if isinstance(args, str) else json.dumps(args)}})
            o["tool_calls"] = calls
            pending = [c["id"] for c in calls]
        if role == "tool":
            o["tool_call_id"] = m.get("tool_call_id") or (pending.pop(0) if pending else f"call_{n}")
        out.append(o)
    return out


def to_openai_body(b, messages):
    opts = b.get("options") or {}
    body = {"model": upstream_name(b.get("model", "")), "messages": messages, "stream": True}
    for src, dst in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"), ("seed", "seed"),
                     ("stop", "stop"), ("presence_penalty", "presence_penalty"),
                     ("frequency_penalty", "frequency_penalty"), ("repeat_penalty", "repeat_penalty"),
                     ("min_p", "min_p")):
        if src in opts:
            body[dst] = opts[src]
    if opts.get("num_predict") not in (None, -1, -2):
        body["max_tokens"] = opts["num_predict"]
    if b.get("tools"):
        body["tools"] = b["tools"]
    fmt = b.get("format")
    if fmt == "json":
        body["response_format"] = {"type": "json_object"}
    elif isinstance(fmt, dict):
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "schema", "schema": fmt}}
    think = b.get("think")
    if think is not None:
        body["chat_template_kwargs"] = {"enable_thinking": bool(think)}
        if isinstance(think, str):
            body["reasoning_effort"] = think
    return body


async def stream_openai(sess, body):
    """Yield ('delta', delta_dict) and finally ('done', {finish, timings, usage}) from the upstream's SSE stream."""
    finish, timings, usage = None, None, None
    async with sess.post(UPSTREAM + "/v1/chat/completions", json=body) as up:
        if up.status != 200:
            text = await up.text()
            try:
                msg = json.loads(text).get("error")
                msg = msg.get("message") if isinstance(msg, dict) else msg
            except ValueError:
                msg = text
            raise _UpstreamError(up.status, msg or f"upstream returned {up.status}")
        buf = b""
        async for chunk in up.content.iter_any():
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.decode("utf-8", "replace").strip()
                if line.startswith("data:"):
                    line = line[5:].strip()
                if not line.startswith("{"):
                    continue
                obj = json.loads(line)
                if obj.get("timings"):
                    timings = obj["timings"]
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    if ch.get("delta"):
                        yield "delta", ch["delta"]
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
    yield "done", {"finish": finish, "timings": timings or {}, "usage": usage or {}}


class _UpstreamError(Exception):
    def __init__(self, status, msg):
        super().__init__(msg)
        self.status, self.msg = status, msg


def final_stats(info, t0):
    t, u = info["timings"], info["usage"]
    pn = t.get("prompt_n", u.get("prompt_tokens", 0))
    gn = t.get("predicted_n", u.get("completion_tokens", 0))
    pms, gms = t.get("prompt_ms", 0.0), t.get("predicted_ms", 0.0)
    reason = {"length": "length"}.get(info["finish"], "stop")
    return {"done": True, "done_reason": reason, "total_duration": int((time.monotonic() - t0) * 1e9),
            "load_duration": 0, "prompt_eval_count": pn, "prompt_eval_duration": int(pms * 1e6),
            "eval_count": gn, "eval_duration": int(gms * 1e6)}


async def ollama_turn(req, b, messages, kind):
    """kind 'chat' -> {"message": {...}}, kind 'generate' -> {"response": ...}."""
    model = b.get("model", "")
    stream = b.get("stream", True)
    t0 = time.monotonic()
    sess = req.app["session"]
    body = to_openai_body(b, messages)

    def piece(content="", thinking="", tool_calls=None):
        if kind == "chat":
            msg = {"role": "assistant", "content": content}
            if thinking:
                msg["thinking"] = thinking
            if tool_calls:
                msg["tool_calls"] = tool_calls
            return {"model": model, "created_at": now_iso(), "message": msg, "done": False}
        o = {"model": model, "created_at": now_iso(), "response": content, "done": False}
        if thinking:
            o["thinking"] = thinking
        return o

    calls = {}                                  # index -> {"name", "arguments"(str)}
    text, thought = [], []

    def tool_calls_out():
        out = []
        for i in sorted(calls):
            c = calls[i]
            try:
                args = json.loads(c["arguments"] or "{}")
            except ValueError:
                args = c["arguments"]
            out.append({"function": {"name": c["name"], "arguments": args}})
        return out

    def absorb(delta):
        for tc in delta.get("tool_calls") or []:
            slot = calls.setdefault(tc.get("index", len(calls)), {"name": "", "arguments": ""})
            fn = tc.get("function") or {}
            slot["name"] += fn.get("name") or ""
            slot["arguments"] += fn.get("arguments") or ""
        return delta.get("content") or "", delta.get("reasoning_content") or delta.get("reasoning") or ""

    if not stream:
        try:
            async for ev, data in stream_openai(sess, body):
                if ev == "delta":
                    c, th = absorb(data)
                    text.append(c)
                    thought.append(th)
                else:
                    info = data
        except _UpstreamError as e:
            return jerr(e.status, e.msg)
        out = piece("".join(text), "".join(thought), tool_calls_out() or None)
        out.update(final_stats(info, t0))
        return web.json_response(out)

    resp = web.StreamResponse(status=200, headers={"Content-Type": "application/x-ndjson"})
    started = False
    try:
        async for ev, data in stream_openai(sess, body):
            if not started:
                await resp.prepare(req)
                started = True
            if ev == "delta":
                c, th = absorb(data)
                if c or th:
                    await resp.write((json.dumps(piece(c, th)) + "\n").encode())
            else:
                if calls:
                    await resp.write((json.dumps(piece(tool_calls=tool_calls_out())) + "\n").encode())
                last = piece()
                last.update(final_stats(data, t0))
                await resp.write((json.dumps(last) + "\n").encode())
    except _UpstreamError as e:
        if not started:
            return jerr(e.status, e.msg)
        await resp.write((json.dumps({"error": e.msg}) + "\n").encode())
    except aiohttp.ClientError as e:
        if not started:
            return jerr(502, f"upstream unavailable: {e}")
        await resp.write((json.dumps({"error": str(e)}) + "\n").encode())
    await resp.write_eof()
    return resp


def load_reply(b, kind, reason="load"):
    o = {"model": b.get("model", ""), "created_at": now_iso(), "done": True, "done_reason": reason}
    if kind == "chat":
        o["message"] = {"role": "assistant", "content": ""}
    else:
        o["response"] = ""
    return web.json_response(o)


async def api_chat(req):
    try:
        b = await req.json()
    except ValueError:
        return jerr(400, "invalid JSON")
    if not b.get("messages"):
        return load_reply(b, "chat", "unload" if b.get("keep_alive") in (0, "0") else "load")
    return await ollama_turn(req, b, to_openai_messages(b["messages"]), "chat")


async def api_generate(req):
    try:
        b = await req.json()
    except ValueError:
        return jerr(400, "invalid JSON")
    if not b.get("prompt") and not b.get("images"):
        return load_reply(b, "generate", "unload" if b.get("keep_alive") in (0, "0") else "load")
    msgs = []
    if b.get("system"):
        msgs.append({"role": "system", "content": b["system"]})
    msgs.append({"role": "user", "content": b.get("prompt", ""), "images": b.get("images")})
    return await ollama_turn(req, b, to_openai_messages(msgs), "generate")


# ---------- app ----------------------------------------------------------------------------------------------------

@web.middleware
async def log_mw(req, handler):
    t0 = time.monotonic()
    status = 500
    try:
        resp = await handler(req)
        status = resp.status
        return resp
    except web.HTTPException as e:
        status = e.status
        raise
    finally:
        print(f"{req.remote} {req.method} {req.path_qs} {status} {int((time.monotonic() - t0) * 1000)}ms",
              flush=True)


async def on_startup(app):
    app["session"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=10),
                                           auto_decompress=False)


async def on_cleanup(app):
    await app["session"].close()


def main():
    print(f"alpaca: Ollama API on port {PORT} -> {UPSTREAM} ({UPSTREAM_MODEL}), names: {', '.join(MODELS)}", flush=True)
    app = web.Application(client_max_size=1024 ** 3, middlewares=[log_mw])
    r = app.router
    r.add_get("/", root)                         # add_get also answers HEAD
    r.add_get("/api/version", version)
    r.add_get("/api/tags", tags)
    r.add_route("POST", "/api/show", show)
    r.add_get("/api/ps", ps)
    r.add_route("POST", "/api/chat", api_chat)
    r.add_route("POST", "/api/generate", api_generate)
    for p in ("/api/pull", "/api/push", "/api/create", "/api/copy", "/api/delete", "/api/embed", "/api/embeddings"):
        r.add_route("*", p, unsupported)
    r.add_get("/v1/models", v1_models)
    r.add_route("*", "/v1/{tail:.*}", passthrough)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    web.run_app(app, host=HOST, port=PORT, access_log=None, print=lambda *_: None)


if __name__ == "__main__":
    main()
