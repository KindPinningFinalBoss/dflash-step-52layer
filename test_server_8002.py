#!/usr/bin/env python3
"""Smoke test for server_8002.py: verifies HTTP 200, UI controls, and live SSE chat stream."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER_PY = HERE / "server_8002.py"
PORT = 8002
BASE = f"http://127.0.0.1:{PORT}"


def wait_ready(proc: subprocess.Popen, timeout_s: float = 180.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5)
            raise RuntimeError(f"Server exited early (rc={proc.returncode})\nSTDOUT:\n{out}\nSTDERR:\n{err}")
        try:
            with urllib.request.urlopen(f"{BASE}/api/status", timeout=2) as r:
                if r.status == 200:
                    return json.loads(r.read().decode("utf-8"))
        except Exception:
            time.sleep(1.5)
    raise TimeoutError(f"Server not ready within {timeout_s}s")


def main():
    proc = subprocess.Popen(
        [sys.executable, "-u", str(SERVER_PY), "--host", "127.0.0.1", "--port", str(PORT), "--tier", "q4", "--vram-mode", "fit", "--threads", "7"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        st = wait_ready(proc)
        print("[smoke] /api/status OK:", json.dumps(st), flush=True)
        assert st["tier"] == "q4"

        with urllib.request.urlopen(f"{BASE}/", timeout=5) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
        assert "Strict Exact Q4" in html
        assert "Q2_H256 T-MAC Turbo" in html
        assert "16-Node Bilinear Tree" in html
        print(f"[smoke] GET / OK ({len(html)} bytes, UI controls verified)", flush=True)

        req_body = json.dumps({
            "prompt": "What is 2+2? Answer briefly.",
            "max_new_tokens": 96,
            "draft_mode": "tree",
            "reasoning": "low",
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{BASE}/api/chat",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        events = []
        done_result = None
        with urllib.request.urlopen(req, timeout=240) as resp:
            assert resp.status == 200
            cur_ev = None
            cur_data = []
            for raw_line in resp:
                line = raw_line.decode("utf-8").rstrip("\r\n")
                if line == "":
                    if cur_ev and cur_data:
                        payload = json.loads("".join(cur_data))
                        events.append(cur_ev)
                        if cur_ev == "prefill":
                            print(f"[smoke] SSE prefill: {payload['prefill_s']:.2f}s ({payload['prompt_tokens']} tok)", flush=True)
                        elif cur_ev == "sweep":
                            print(f"[smoke] SSE sweep #{payload['sweep']}: acc={payload['accepted']} tok={payload['total_tokens']} {payload['decode_tok_s']:.2f} tok/s", flush=True)
                        elif cur_ev == "done":
                            done_result = payload["result"]
                        elif cur_ev == "error":
                            raise RuntimeError(f"SSE error: {payload}")
                    cur_ev = None
                    cur_data = []
                elif line.startswith("event:"):
                    cur_ev = line[6:].strip()
                elif line.startswith("data:"):
                    cur_data.append(line[5:].strip())

        assert "prefill" in events, f"Missing prefill event: {events}"
        assert "sweep" in events, f"Missing sweep event: {events}"
        assert "done" in events and done_result is not None, f"Missing done event: {events}"
        user_txt = done_result.get("channels", {}).get("user", "")
        print(f"[smoke] DONE: tok/s={done_result['decode_tok_s']:.2f}, user={user_txt!r}, raw={done_result['decoded_raw']!r}", flush=True)
        assert "4" in user_txt or "4" in done_result["decoded_raw"], f"Expected '4' in answer, got: {done_result['decoded_raw']!r}"
        print("[smoke] ALL SERVER CHECKS PASSED!")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        print("[smoke] Server subprocess terminated cleanly.", flush=True)


if __name__ == "__main__":
    main()
