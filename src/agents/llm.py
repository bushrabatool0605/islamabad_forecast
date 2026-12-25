"""Shared LLM helper (Groq, OpenAI-compatible API) with logging and fallbacks.
Every call is written to logs/agent_calls.csv (prompt, response, latency, status);
failed calls are also written to logs/failure_log.csv.
"""
import csv
import json
import os
import time
from datetime import datetime, timezone
import requests
from features import ROOT

LOG_DIR = ROOT / "logs"
CALL_LOG = LOG_DIR / "agent_calls.csv"
FAIL_LOG = LOG_DIR / "failure_log.csv"
URL = "https://api.groq.com/openai/v1/chat/completions"
CALL_FIELDS = ["timestamp", "agent", "model", "prompt", "response", "latency_s", "status", "error"]
FAIL_FIELDS = ["timestamp", "agent", "model", "error", "latency_s"]


def _append(path, fields, row):
    LOG_DIR.mkdir(exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


def call_llm(agent: str, system: str, prompt: str, json_mode=False, retries=2, timeout=45, max_tokens=1200):
    """Returns (text, ok). ok=False means the caller must use its fallback. Never raises."""
    key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    full_prompt = f"[system] {system}\n[user] {prompt}"
    start, err, text = time.time(), "", ""
    if not key:
        err = "GROQ_API_KEY not set"
    else:
        body = {"model": model, "temperature": 0.3, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        if "gpt-oss" in model:
            body["reasoning_effort"] = "low"        # reasoning models: keep thinking short, leave room for the answer
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        for attempt in range(retries + 1):
            try:
                r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=timeout)
                if r.status_code == 200:
                    text = r.json()["choices"][0]["message"]["content"].strip()
                    err = "" if text else "empty response"
                    break
                err = f"HTTP {r.status_code}: {r.text[:150]}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    break                               # not worth retrying (bad key, bad model, ...)
            except Exception as e:                      # timeout, no internet, ...
                err = f"{type(e).__name__}: {str(e)[:150]}"
            time.sleep(2 ** attempt)
    latency = round(time.time() - start, 2)
    ok = bool(text) and not err
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _append(CALL_LOG, CALL_FIELDS, {"timestamp": now, "agent": agent, "model": model, "prompt": full_prompt,
                                    "response": text, "latency_s": latency, "status": "ok" if ok else "failed", "error": err})
    if not ok:
        _append(FAIL_LOG, FAIL_FIELDS, {"timestamp": now, "agent": agent, "model": model, "error": err, "latency_s": latency})
    return text, ok


def parse_json(text):
    """LLMs sometimes wrap JSON in ``` fences; strip them. Returns dict or None."""
    try:
        t = text.strip()
        if t.startswith("```"):
            t = t.strip("`").removeprefix("json").strip()
        return json.loads(t)
    except Exception:
        return None