import os, time
import requests

BASE = "https://api.groq.com/openai/v1"
COOLDOWN = 60
_cool = {}
_dead = set()


def candidates():
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        return []
    models = [m.strip() for m in os.environ.get("GROQ_MODELS", "").split(",") if m.strip()]
    return [("groq", BASE, key, m) for m in models]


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
    cands = candidates()
    if not cands:
        raise RuntimeError("No GROQ_API_KEY or GROQ_MODELS found in .env")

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