#!/usr/bin/env python3
"""Dark-Mode Live Telemetry SSE Server (Port 8002) for 08_dflash_step_52layer.

Stdlib-only ThreadingHTTPServer exposing:
  GET  /            -> Dark-mode interactive chat + live telemetry UI
  GET  /api/status  -> JSON engine state, VRAM residency, busy flag
  POST /api/switch  -> Hot-switch between `q4` (Strict Exact 52L INT4) and `q2_tmac` (2-Bit Tail Turbo)
  POST /api/chat    -> SSE stream (`prefill`, `sweep`, `done`, `error`)
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dag_engine as de  # noqa: E402

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DFlash-STeP 52L — Live Telemetry (Port 8002)</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #121722;
    --panel-2: #182030;
    --border: #253046;
    --text: #e6ecf7;
    --muted: #8b9bb4;
    --accent: #4f9cff;
    --green: #38d39f;
    --amber: #f5b942;
    --red: #f26b6b;
    --code-bg: #0a0d12;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    display: flex;
    flex-direction: column;
    min-height: 100vh;
  }
  header {
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand h1 { margin: 0; font-size: 16px; font-weight: 600; letter-spacing: 0.2px; }
  .pill {
    font-size: 11px;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 999px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .pill.live { color: var(--green); border-color: rgba(56,211,159,0.4); }
  .pill.busy { color: var(--amber); border-color: rgba(245,185,66,0.45); }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }
  .seg {
    display: inline-flex;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
  }
  .seg button {
    background: transparent;
    color: var(--muted);
    border: 0;
    padding: 6px 11px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s, color 0.15s;
  }
  .seg button.active {
    background: var(--accent);
    color: #07111e;
  }
  .seg button:disabled { opacity: 0.5; cursor: wait; }
  select, input[type="number"] {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 5px 8px;
    font-size: 12px;
  }
  .telemetry {
    background: var(--panel-2);
    border-bottom: 1px solid var(--border);
    padding: 10px 20px;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
  }
  .stat {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
  }
  .stat .label { font-size: 10px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); }
  .stat .value { font-size: 18px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .stat .sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
  .bar-bg { height: 6px; border-radius: 99px; background: var(--bg); overflow: hidden; margin-top: 6px; }
  .bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, var(--accent), var(--green)); transition: width 0.2s; }
  main {
    flex: 1;
    display: grid;
    grid-template-columns: 1fr;
    grid-template-rows: auto 1fr auto;
    gap: 14px;
    max-width: 1100px;
    width: 100%;
    margin: 0 auto;
    padding: 16px 20px 24px;
  }
  .quick {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .quick button {
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 12px;
    cursor: pointer;
  }
  .quick button:hover { border-color: var(--accent); color: var(--accent); }
  .chat-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-height: 260px;
  }
  details.thought {
    background: var(--code-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
  }
  details.thought summary {
    cursor: pointer;
    font-size: 12px;
    font-weight: 600;
    color: var(--amber);
    user-select: none;
  }
  .thought-body, .answer-body {
    white-space: pre-wrap;
    word-wrap: break-word;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12.5px;
    line-height: 1.5;
    margin-top: 8px;
    color: var(--muted);
  }
  .answer-body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    font-size: 14.5px;
    color: var(--text);
    margin-top: 0;
    min-height: 120px;
  }
  .composer {
    display: flex;
    gap: 10px;
    align-items: stretch;
  }
  textarea {
    flex: 1;
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 14px;
    min-height: 62px;
    resize: vertical;
    font-family: inherit;
  }
  textarea:focus { outline: none; border-color: var(--accent); }
  .send-btn {
    background: var(--accent);
    color: #07111e;
    border: 0;
    border-radius: 8px;
    padding: 0 22px;
    font-weight: 700;
    font-size: 14px;
    cursor: pointer;
  }
  .send-btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .err { color: var(--red); font-size: 12px; margin-top: 4px; }
  footer {
    text-align: center;
    padding: 10px 16px;
    font-size: 11px;
    color: var(--muted);
    border-top: 1px solid var(--border);
    background: var(--panel);
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>DFlash-STeP 52L Engine</h1>
    <span id="status-pill" class="pill live">READY</span>
  </div>
  <div class="controls">
    <div class="seg" title="Active 52-Layer Quantization Tier">
      <button id="tier-q4" onclick="switchTier('q4')">Strict Exact Q4 (52L INT4)</button>
      <button id="tier-q2" onclick="switchTier('q2_tmac')">Q2_H256 T-MAC Turbo</button>
    </div>
    <div class="seg" title="DFlash-2 Verification Draft Topology">
      <button id="draft-tree" class="active" onclick="setDraftMode('tree')">16-Node Bilinear Tree</button>
      <button id="draft-chain" onclick="setDraftMode('chain')">Linear Chain</button>
    </div>
    <select id="reasoning" title="Reasoning Effort">
      <option value="low" selected>reasoning: low</option>
      <option value="medium">reasoning: medium</option>
      <option value="high">reasoning: high</option>
    </select>
    <input id="max-tokens" type="number" min="16" max="512" value="256" style="width:74px" title="max_new_tokens" />
  </div>
</header>

<section class="telemetry">
  <div class="stat">
    <div class="label">Decode Speed</div>
    <div class="value" id="m-tps">-- tok/s</div>
    <div class="sub" id="m-tokens">0 tokens | 0 sweeps</div>
  </div>
  <div class="stat">
    <div class="label">Accepted / Sweep</div>
    <div class="value" id="m-acc">-- / 15</div>
    <div class="bar-bg"><div class="bar-fill" id="m-acc-bar"></div></div>
  </div>
  <div class="stat">
    <div class="label">Prefill &amp; Latency</div>
    <div class="value" id="m-prefill">-- s</div>
    <div class="sub" id="m-dv">draft -- ms | verify -- ms</div>
  </div>
  <div class="stat">
    <div class="label">VRAM / DDR4 Residency</div>
    <div class="value" id="m-vram">-- GiB</div>
    <div class="sub" id="m-split">GPU -- | CPU overflow --</div>
  </div>
</section>

<main>
  <div class="quick">
    <button onclick="quickPrompt('What is 2+2? Answer briefly.')">2 + 2</button>
    <button onclick="quickPrompt('What is 3+3? Answer briefly.')">3 + 3</button>
    <button onclick="quickPrompt('Is 2 > 3? Answer yes or no and explain in one sentence.')">Is 2 &gt; 3?</button>
    <button onclick="quickPrompt('Write a coherent two-paragraph essay about cows.')">Cow Essay</button>
    <button onclick="quickPrompt('Write a Python binary search function with type hints and docstrings.')">Python Binary Search</button>
  </div>

  <div class="chat-card">
    <details class="thought" id="thought-box">
      <summary>to=self Reasoning Channel (<span id="thought-len">0 chars</span>)</summary>
      <div class="thought-body" id="thought-body"></div>
    </details>
    <div class="answer-body" id="answer-body">Ready. Pick a verification prompt above or enter your own message.</div>
    <div class="err" id="err-box"></div>
  </div>

  <div class="composer">
    <textarea id="prompt-input" placeholder="Ask the real 52-layer Muse Glimmer 1.5 engine..."></textarea>
    <button class="send-btn" id="send-btn" onclick="sendPrompt()">Generate</button>
  </div>
</main>

<footer id="device-footer">Loading device status...</footer>

<script>
let draftMode = 'tree';
let activeTier = 'q4';
let inFlight = false;

function setControlsBusy(busy) {
  inFlight = busy;
  document.getElementById('send-btn').disabled = busy;
  document.getElementById('tier-q4').disabled = busy;
  document.getElementById('tier-q2').disabled = busy;
  document.querySelectorAll('.quick button').forEach((b) => { b.disabled = busy; });
}

function setDraftMode(m) {
  draftMode = m;
  document.getElementById('draft-tree').classList.toggle('active', m === 'tree');
  document.getElementById('draft-chain').classList.toggle('active', m === 'chain');
}

function quickPrompt(p) {
  if (inFlight) return;
  document.getElementById('prompt-input').value = p;
  sendPrompt();
}

function setPill(txt, cls) {
  const el = document.getElementById('status-pill');
  el.textContent = txt;
  el.className = 'pill ' + (cls || '');
}

function applyStatus(s) {
  activeTier = s.tier || activeTier;
  document.getElementById('tier-q4').classList.toggle('active', activeTier === 'q4');
  document.getElementById('tier-q2').classList.toggle('active', activeTier === 'q2_tmac');
  document.getElementById('m-vram').textContent = (s.vram_used_gib || 0).toFixed(2) + ' GiB';
  document.getElementById('m-split').textContent = `GPU ${s.gpu_tensors ?? '--'} | CPU ovf ${s.cpu_overflow_tensors ?? '--'} (${s.vram_mode || '--'})`;
  document.getElementById('device-footer').textContent =
    `${s.device || 'RX 570'} | tier=${activeTier} | threads=${s.threads ?? '--'} | vram_mode=${s.vram_mode || '--'}`;
  if (s.switching_to) {
    setPill(`SWITCHING (${s.switching_to})...`, 'busy');
  } else if (s.ready === false && s.error) {
    setPill('ERROR', '');
    document.getElementById('err-box').textContent = s.error;
  } else {
    setPill(s.busy ? 'RUNNING' : 'READY', s.busy ? 'busy' : 'live');
  }
}

async function refreshStatus() {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();
    applyStatus(s);
  } catch (e) {
    setPill('OFFLINE', '');
  }
}

async function switchTier(tier) {
  if (inFlight || tier === activeTier) return;
  setControlsBusy(true);
  setPill('SWITCHING...', 'busy');
  document.getElementById('err-box').textContent = '';
  try {
    const r = await fetch('/api/switch', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({tier})
    });
    const s = await r.json();
    if (!r.ok) throw new Error(s.error || 'Switch failed');
    applyStatus(s);
  } catch (e) {
    document.getElementById('err-box').textContent = String(e);
    setPill('ERROR', '');
  } finally {
    setControlsBusy(false);
    refreshStatus();
  }
}

function splitChannelsClient(raw) {
  const re = /(?:<\|start\|>assistant)?\s*to=(self|user|commentary)<\|message\|>/g;
  const matches = [];
  let m;
  while ((m = re.exec(raw)) !== null) {
    matches.push({role: m[1], start: m.index, end: m.index + m[0].length});
  }
  if (matches.length === 0) return {self: '', user: raw};
  const endToks = ['<|eom|>', '<|eot|>', '<|end_of_text|>', '<|eos|>'];
  const out = {self: '', user: '', commentary: ''};
  for (let i = 0; i < matches.length; i++) {
    const cur = matches[i];
    const nextStart = i + 1 < matches.length ? matches[i + 1].start : raw.length;
    let seg = raw.slice(cur.end, nextStart);
    for (const et of endToks) {
      const idx = seg.indexOf(et);
      if (idx !== -1) seg = seg.slice(0, idx);
    }
    out[cur.role] = (out[cur.role] ? out[cur.role] + '\n' : '') + seg.trim();
  }
  return out;
}

async function sendPrompt() {
  if (inFlight) return;
  const prompt = document.getElementById('prompt-input').value.trim();
  if (!prompt) return;
  const maxNew = parseInt(document.getElementById('max-tokens').value, 10) || 256;
  const reasoning = document.getElementById('reasoning').value;

  setControlsBusy(true);
  setPill('RUNNING', 'busy');
  document.getElementById('err-box').textContent = '';
  document.getElementById('thought-body').textContent = '';
  document.getElementById('thought-len').textContent = '0 chars';
  document.getElementById('answer-body').textContent = 'Prefilling 52 layers...';
  document.getElementById('m-tps').textContent = '-- tok/s';
  document.getElementById('m-acc').textContent = '-- / 15';
  document.getElementById('m-acc-bar').style.width = '0%';
  document.getElementById('m-prefill').textContent = '-- s';
  document.getElementById('m-dv').textContent = 'draft -- ms | verify -- ms';

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({prompt, max_new_tokens: maxNew, draft_mode: draftMode, reasoning})
    });
    if (!resp.ok) {
      const t = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${t}`);
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += decoder.decode(value, {stream: true});
      let sep;
      while ((sep = buf.indexOf('\n\n')) !== -1) {
        const block = buf.slice(0, sep);
        buf = buf.slice(sep + 2);
        let evName = 'message';
        let dataStr = '';
        for (const line of block.split('\n')) {
          if (line.startsWith('event:')) evName = line.slice(6).trim();
          else if (line.startsWith('data:')) dataStr += line.slice(5).trim();
        }
        if (!dataStr) continue;
        const payload = JSON.parse(dataStr);
        if (evName === 'prefill') {
          document.getElementById('m-prefill').textContent = payload.prefill_s.toFixed(2) + ' s';
          document.getElementById('answer-body').textContent = '';
        } else if (evName === 'sweep') {
          document.getElementById('m-tps').textContent = payload.decode_tok_s.toFixed(2) + ' tok/s';
          document.getElementById('m-tokens').textContent = `${payload.total_tokens} tokens | ${payload.sweep} sweeps`;
          document.getElementById('m-acc').textContent = `${payload.mean_accepted.toFixed(2)} / 15`;
          document.getElementById('m-acc-bar').style.width = Math.min(100, (payload.mean_accepted / 15) * 100) + '%';
          document.getElementById('m-dv').textContent = `draft ${payload.draft_ms.toFixed(0)} ms | verify ${payload.verify_ms.toFixed(0)} ms`;
          const ch = splitChannelsClient(payload.decoded_raw || '');
          document.getElementById('thought-body').textContent = ch.self || '';
          document.getElementById('thought-len').textContent = `${(ch.self || '').length} chars`;
          if (ch.self && !ch.user && !ch.commentary) document.getElementById('thought-box').open = true;
          document.getElementById('answer-body').textContent = ch.user || ch.commentary || (ch.self ? '(reasoning in to=self...)' : '');
        } else if (evName === 'done') {
          const r = payload.result;
          document.getElementById('m-tps').textContent = r.decode_tok_s.toFixed(2) + ' tok/s';
          document.getElementById('m-tokens').textContent = `${r.generated_tokens} tokens | ${r.sweeps} sweeps`;
          document.getElementById('m-acc').textContent = `${r.mean_accepted_per_sweep.toFixed(2)} / 15`;
          document.getElementById('m-acc-bar').style.width = Math.min(100, (r.mean_accepted_per_sweep / 15) * 100) + '%';
          const ch = splitChannelsClient(r.decoded_raw || '');
          document.getElementById('thought-body').textContent = ch.self || '';
          document.getElementById('thought-len').textContent = `${(ch.self || '').length} chars`;
          document.getElementById('answer-body').textContent = ch.user || ch.commentary || '(no to=user output emitted within token budget)';
        } else if (evName === 'error') {
          document.getElementById('err-box').textContent = payload.error || 'Unknown error';
        }
      }
    }
  } catch (e) {
    document.getElementById('err-box').textContent = String(e);
  } finally {
    setControlsBusy(false);
    refreshStatus();
  }
}

document.getElementById('prompt-input').addEventListener('keydown', (e) => {
  if (!inFlight && e.key === 'Enter' && (e.ctrlKey || e.metaKey)) sendPrompt();
});

refreshStatus();
</script>
</body>
</html>
"""


class EngineManager:
    def __init__(self, tier: str, vram_mode: str, threads: int):
        self.lock = threading.Lock()
        self.vram_mode = vram_mode
        self.default_threads = threads
        self.busy = False
        self.switching_to: str | None = None
        self.init_error: str | None = None
        self.engine = de.DFlashStepEngine(tier=tier, vram_mode=vram_mode, threads=threads)
        self.device_info = self.engine.gpu.ocl_get_device_info().decode()
        self._last_status = self._snapshot(self.engine)

    def _snapshot(self, e) -> dict:
        return {
            "tier": e.tier,
            "vram_mode": e.vram_mode,
            "vram_used_gib": round(e.vram_used / (1024**3), 4),
            "gpu_tensors": e.gpu_placed_count,
            "cpu_overflow_tensors": e.cpu_overflow_count,
            "threads": e.threads,
            "device": self.device_info,
        }

    def status(self) -> dict:
        e = self.engine
        if e is None:
            st = dict(self._last_status)
            st["busy"] = self.busy or (self.switching_to is not None)
            st["ready"] = False
            st["switching_to"] = self.switching_to
            st["error"] = self.init_error
            return st
        st = self._snapshot(e)
        st["busy"] = self.busy
        st["ready"] = True
        st["switching_to"] = None
        st["error"] = None
        return st

    def switch_tier(self, tier: str) -> dict:
        if tier not in ("q4", "q2_tmac"):
            raise ValueError(f"Invalid tier: {tier}")
        with self.lock:
            if self.engine is not None and self.engine.tier == tier:
                return self.status()
            self.busy = True
            self.switching_to = tier
            self.init_error = None
            try:
                if self.engine is not None:
                    self._last_status = self._snapshot(self.engine)
                    self.engine.close()
                    self.engine = None
                gc.collect()
                threads = 8 if tier == "q2_tmac" and self.default_threads == 7 else self.default_threads
                self.engine = de.DFlashStepEngine(tier=tier, vram_mode=self.vram_mode, threads=threads)
                self.device_info = self.engine.gpu.ocl_get_device_info().decode()
                self._last_status = self._snapshot(self.engine)
                return self.status()
            except Exception as exc:
                self.init_error = str(exc)
                raise
            finally:
                self.switching_to = None
                self.busy = False

    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None


def make_handler(mgr: EngineManager):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            print(f"[http] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: dict):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _sse_send(self, event: str, payload: dict):
            msg = f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
            self.wfile.write(msg)
            self.wfile.flush()

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
            elif self.path == "/api/status":
                self._send_json(200, mgr.status())
            else:
                self._send_json(404, {"error": f"Not found: {self.path}"})

        def do_POST(self):
            if self.path == "/api/switch":
                try:
                    req = self._read_json()
                    tier = str(req.get("tier", "")).strip()
                    st = mgr.switch_tier(tier)
                    self._send_json(200, st)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if self.path == "/api/chat":
                try:
                    req = self._read_json()
                except Exception as exc:
                    self._send_json(400, {"error": f"Bad JSON: {exc}"})
                    return

                prompt = str(req.get("prompt", "")).strip()
                if not prompt:
                    self._send_json(400, {"error": "Empty prompt"})
                    return
                try:
                    max_new = max(1, min(1024, int(req.get("max_new_tokens", 256))))
                except (TypeError, ValueError):
                    self._send_json(400, {"error": "max_new_tokens must be an integer"})
                    return
                draft_mode = str(req.get("draft_mode", "tree"))
                if draft_mode not in ("chain", "tree"):
                    draft_mode = "tree"
                reasoning = str(req.get("reasoning", "low"))
                if reasoning not in ("low", "medium", "high", "xhigh"):
                    reasoning = "low"

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()

                with mgr.lock:
                    if mgr.engine is None:
                        try:
                            self._sse_send("error", {"error": f"Engine unavailable: {mgr.init_error or 'not loaded'}"})
                        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                            pass
                        return
                    mgr.busy = True
                    try:
                        for ev in mgr.engine.generate_stream(
                            prompt,
                            max_new_tokens=max_new,
                            draft_mode=draft_mode,
                            k_draft=15,
                            reasoning=reasoning,
                        ):
                            ev_name = ev["event"]
                            if ev_name == "done":
                                ev["result"]["channels"] = de.split_glimmer_channels(ev["result"]["decoded_raw"])
                            self._sse_send(ev_name, ev)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        pass
                    except Exception as exc:
                        traceback.print_exc()
                        try:
                            self._sse_send("error", {"error": str(exc)})
                        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                            pass
                    finally:
                        mgr.busy = False
                return

            self._send_json(404, {"error": f"Not found: {self.path}"})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--tier", choices=["q4", "q2_tmac"], default="q4")
    ap.add_argument("--vram-mode", choices=["fit", "full"], default="fit")
    ap.add_argument("--threads", type=int, default=7)
    args = ap.parse_args()

    print(f"[server] Initializing DFlash-STeP 52L (tier={args.tier}, vram_mode={args.vram_mode}, threads={args.threads})...", flush=True)
    mgr = EngineManager(tier=args.tier, vram_mode=args.vram_mode, threads=args.threads)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(mgr))
    print(f"[server] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        mgr.close()


if __name__ == "__main__":
    main()
