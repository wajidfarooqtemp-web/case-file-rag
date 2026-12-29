import os, time
import requests

BASE = "https://api.groq.com/openai/v1"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"   # Google's OpenAI-compatible endpoint
COOLDOWN = 60
_cool = {}
_dead = set()
LAST = {"tag": ""}          # which provider/model wrote the most recent answer (read by app.py for its log)
# --- Daily usage cap (the local version of a cloud budget alert + hard limit) ---
# MAX_LLM_CALLS_PER_DAY=0 (or unset) means "no cap", so nothing changes unless you set it.
_usage = {"day": "", "n": 0, "warned": False}


def _count_call():
    """Count one model call for today. Warn once at 80%, refuse at 100%."""
    cap = int(os.environ.get("MAX_LLM_CALLS_PER_DAY", "0") or 0)
    if cap <= 0:
        return
    today = time.strftime("%Y-%m-%d")
    if _usage["day"] != today:                      # new day: start again from zero
        _usage.update(day=today, n=0, warned=False)
    if _usage["n"] >= cap:
        raise RuntimeError(f"Daily model-call limit reached ({cap}). Try again tomorrow.")
    _usage["n"] += 1
    if not _usage["warned"] and _usage["n"] >= 0.8 * cap:
        _usage["warned"] = True
        print(f"NOTE: {_usage['n']} of {cap} daily model calls used (80% alert).", flush=True)


def _models(var):
    """'a, b' -> ['a', 'b'] (read from the environment variable named var)."""
    return [m.strip() for m in os.environ.get(var, "").split(",") if m.strip()]


def candidates():
    """Providers in the order they are tried: Groq models first, Gemini only as a backup."""
    out = []
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        out += [("groq", BASE, key, m) for m in _models("GROQ_MODELS")]
    gkey = os.environ.get("GEMINI_API_KEY", "").strip()
    if gkey:
        out += [("gemini", GEMINI_BASE, gkey, m) for m in _models("GEMINI_MODELS")]
    return out


def _body(model, prompt, effort, json_mode):
    body = {
        "model": model,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
    }
    if "gpt-oss" in model:
        body["reasoning_effort"] = effort
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    return body


def complete(prompt, timeout=90, rounds=2, effort="medium", json_mode=False):
    _count_call()          # enforce the daily cap before any provider is contacted
    cands = candidates()
    if not cands:
        raise RuntimeError("No provider configured: set GROQ_API_KEY + GROQ_MODELS (and optionally GEMINI_API_KEY + GEMINI_MODELS)")

    errors = []
    for rnd in range(rounds):
        for name, base, key, model in cands:
            tag = f"{name}/{model}"
            if tag in _dead:
                continue
            if rnd == 0 and _cool.get(tag, 0) > time.time():
                continue

            body, err = _body(model, prompt, effort, json_mode), ""
            for attempt in range(3):
                try:
                    r = requests.post(
                        f"{base}/chat/completions",
                        headers={"Authorization": f"Bearer {key}"},
                        json=body,
                        timeout=timeout,
                    )
                    data = r.json()
                except Exception as e:
                    err = str(e)[:120]
                    break

                choice = (data.get("choices") or [{}])[0]
                text = (choice.get("message") or {}).get("content")
                if text and text.strip():
                    if name == "gemini":     # make the backup visible: the prompt (with case passages) went to Google
                        print(f"NOTE: answered by {tag} (backup). This prompt was sent to Google.", flush=True)
                    LAST["tag"] = tag
                    return text, tag

                detail = str(data.get("error") or "empty reply")[:150]
                low = detail.lower()
                err = f"HTTP {r.status_code}, finish={choice.get('finish_reason')}, {detail}"

                if r.status_code == 400 and "reasoning_effort" in body and "reasoning" in low:
                    body.pop("reasoning_effort")
                    continue

                if (
                    r.status_code == 400
                    and "response_format" in body
                    and ("response_format" in low or "json" in low)
                ):
                    body.pop("response_format")
                    continue

                if r.status_code in (401, 403, 404):
                    _dead.add(tag)
                    break

                if r.status_code == 429:
                    try:
                        wait = float(r.headers.get("retry-after", "0"))
                    except ValueError:
                        wait = 0
                    if 0 < wait <= 30 and attempt == 0:
                        time.sleep(wait + 1)
                        continue
                    break

                if attempt >= 1:
                    break

            errors.append(f"{tag}: {err}")
            _cool[tag] = time.time() + COOLDOWN

        if rnd < rounds - 1:
            time.sleep(15)

    raise RuntimeError("All providers failed. " + " | ".join(errors[-6:]))