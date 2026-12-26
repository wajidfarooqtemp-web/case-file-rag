import base64, hashlib, hmac, json, os, threading, time
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def _load_env(path=".env"):
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()
import llm_chain

PORT = int(os.environ.get("PORT", "8000"))
HOST = os.environ.get("HOST", "127.0.0.1")
PASSWORD = os.environ.get("APP_PASSWORD", "")
PUBLIC_DEMO = os.environ.get("PUBLIC_DEMO", "0") == "1"
PER_IP_MIN, PER_IP_DAY, GLOBAL_DAY = 5, 40, 300
CORPUS_LABEL = "demo" if Path(os.environ.get("CORPUS_DIR", ".")).name == "demo" else "your case"

STATS_TOKEN = os.environ.get("STATS_TOKEN", "")
if STATS_TOKEN and len(STATS_TOKEN) < 16:
    raise SystemExit("STATS_TOKEN must be at least 16 characters.")
if PASSWORD and len(PASSWORD) < 8:
    raise SystemExit("APP_PASSWORD must be at least 8 characters.")
if not PASSWORD and not PUBLIC_DEMO:
    raise SystemExit("Set APP_PASSWORD in .env, or PUBLIC_DEMO=1 for a demo that has no private data.")
if PUBLIC_DEMO and os.environ.get("CORPUS_DIR", ".") in ("", "."):
    raise SystemExit("PUBLIC_DEMO=1 needs CORPUS_DIR=demo, so private data can never be served publicly.")

state = {"rag": None, "error": ""}
lock = threading.Lock()
rl_lock = threading.Lock()
hits = {}
daily = {"day": "", "n": 0}

REWRITE = """Rewrite the user's last question as one standalone question that can be understood without the conversation. Keep names, dates and numbers exactly. If it is already standalone, return it unchanged. Return only the question.

CONVERSATION:
{history}

LAST QUESTION: {q}"""


def _load():
    try:
        from rag import RAG
        state["rag"] = RAG()
        print(f"Ready. Corpus folder: {CORPUS_LABEL} | {len(state['rag'].chunks)} passages | "
              f"embedder: {os.environ.get('EMBED_MODEL', 'default')} | reranker: {os.environ.get('RERANK_MODEL', 'default')}", flush=True)
        if os.environ.get("ENABLE_AGENT") == "1":
            import tools
            tools.set_rag(state["rag"])
    except BaseException as e:
        state["error"] = (str(e) or type(e).__name__)[:200]
        print("Startup error:", state["error"], flush=True)


def standalone(q, history):
    if not history:
        return q
    convo = "\n".join(f"User: {h['q']}\nAssistant: {h['a'][:400]}" for h in history[-3:])
    try:
        text, _ = llm_chain.complete(REWRITE.format(history=convo, q=q), timeout=60)
    except Exception:
        return q
    text = text.strip().strip('"')
    return text if 0 < len(text) <= 300 and "\n" not in text else q


def answer(q):
    if os.environ.get("ENABLE_AGENT") == "1":
        import agent
        return agent.auto(q)
    return state["rag"].answer(q)


# ---- anonymous usage counts -------------------------------------------------------------------
# We never store an IP address. Each visitor becomes a short hash of (random per-start secret + today's date + IP),
# so the same person is counted once per day, and the hash cannot be turned back into an address.
SALT = os.urandom(16)
stats_lock = threading.Lock()
stats = {"since": time.strftime("%Y-%m-%d %H:%M"), "page_views": 0, "questions": 0, "blocked_by_limit": 0,
         "models": {}, "days": {}}          # days: {"2026-12-24": {visitor_hash: country_code}}


def visitor_id(ip):
    return hashlib.sha256(SALT + date.today().isoformat().encode() + ip.encode()).hexdigest()[:8]


def country_of(headers):
    """Two-letter country code if the host's edge network supplies one (Cloudflare's CF-IPCountry), else '??'."""
    c = (headers.get("CF-IPCountry") or "").strip().upper()
    return c if len(c) == 2 and c.isalpha() else "??"


def record(kind, vid, ctry, model=""):
    with stats_lock:
        stats[kind] += 1
        if model:
            stats["models"][model] = stats["models"].get(model, 0) + 1
        day = stats["days"].setdefault(date.today().isoformat(), {})
        if len(day) < 5000:
            day[vid] = ctry
        for old in sorted(stats["days"])[:-7]:      # keep one week only
            del stats["days"][old]


def summary():
    with stats_lock:
        days = {}
        for d, vis in stats["days"].items():
            by = {}
            for c in vis.values():
                by[c] = by.get(c, 0) + 1
            days[d] = {"unique_visitors": len(vis), "countries": dict(sorted(by.items(), key=lambda kv: -kv[1]))}
        return {"since": stats["since"], "page_views": stats["page_views"], "questions": stats["questions"],
                "blocked_by_limit": stats["blocked_by_limit"], "models": dict(stats["models"]), "days": days}


def allowed(ip):
    now = time.time()
    with rl_lock:
        today = date.today().isoformat()
        if daily["day"] != today:
            daily["day"], daily["n"] = today, 0
        if daily["n"] >= GLOBAL_DAY:
            return "The demo has reached its daily limit. Please try again tomorrow."
        if len(hits) > 5000:
            hits.clear()
        recent = [t for t in hits.get(ip, []) if now - t < 86400]
        if len([t for t in recent if now - t < 60]) >= PER_IP_MIN:
            return "Too many questions this minute. Please wait a moment."
        if len(recent) >= PER_IP_DAY:
            return "Daily limit reached for your connection."
        recent.append(now)
        hits[ip] = recent
        daily["n"] += 1
    return None


PAGE = '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Case File</title>
<style>
@font-face{font-family:"Anton";src:url(data:font/woff2;base64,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) format("woff2");font-display:swap}
:root{--yellow:#ffd60a;--cream:#fbf3e7;--ink:#17120f;--blue:#1b3fd0;--muted:#6a5f4f;--line:#e6d9c3}
*{box-sizing:border-box}
body{margin:0;background:var(--yellow);color:var(--ink);font:17px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:0 24px}
.display{font-family:"Anton",Impact,"Arial Narrow",sans-serif;font-weight:400;text-transform:uppercase;line-height:1.02;letter-spacing:.005em}
nav{display:flex;justify-content:space-between;align-items:center;padding:22px 0}
nav .display{font-size:26px}
nav span{font-size:14px;font-weight:600}
.eyebrow{font-size:13px;font-weight:700;letter-spacing:.22em;text-transform:uppercase;color:var(--blue)}
h1{font-size:clamp(44px,8.5vw,104px);margin:14px 0 22px;max-width:900px}
.lead{max-width:600px;font-size:19px;margin:0 0 34px}
.chat{background:var(--cream);border-radius:12px;padding:24px;max-width:760px}
#login{display:none;margin-bottom:14px}
#login input,textarea{width:100%;font:inherit;padding:14px 16px;background:#fff;color:var(--ink);border:2px solid var(--ink);border-radius:8px;outline:none;resize:none;display:block}
.row{display:flex;gap:12px;align-items:stretch}
.row button{font:400 20px "Anton",Impact,sans-serif;text-transform:uppercase;letter-spacing:.04em;background:var(--ink);color:var(--yellow);border:0;border-radius:8px;padding:0 28px;cursor:pointer}
.row button:disabled{opacity:.5;cursor:wait}
#ex{margin-top:14px;font-size:14px}
#ex a{display:inline-block;margin:0 14px 4px 0;border-bottom:2px solid var(--yellow);cursor:pointer;font-weight:600}
#ex a:hover{border-color:var(--ink)}
#log{margin-top:6px}
.qa{padding:22px 0 6px;border-top:2px solid var(--ink);margin-top:20px}
.qa .q{font:400 22px "Anton",Impact,sans-serif;text-transform:uppercase;letter-spacing:.01em;margin:0 0 8px}
.qa .a{white-space:pre-wrap;word-wrap:break-word}
.meta{font-size:13px;color:var(--muted);margin-top:10px}
.warn{font-size:13px;margin-top:12px;padding-left:12px;border-left:4px solid var(--ink);font-weight:600}
details{font-size:13px;margin-top:12px;color:var(--muted)}
summary{cursor:pointer;color:var(--ink);font-weight:700}
.src{padding:2px 0}.src.cited{color:var(--ink);font-weight:600}.src.cited::before{content:"■  ";color:var(--blue)}
section.how{padding:84px 0 20px;display:none}
section.how h2{font-size:clamp(34px,6vw,64px);margin:12px 0 36px;max-width:820px}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}
.card{background:var(--cream);border-radius:12px;padding:26px 26px 30px}
.card svg{display:block;width:150px;height:auto;margin-bottom:6px}
.tag{font-size:12px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;margin-bottom:18px}
.card h3{font-size:32px;margin:0 0 8px}
.card p{margin:0;font-size:16px}
footer{margin-top:80px;padding:22px 0 40px;border-top:2px solid var(--ink);font-size:14px;font-weight:600;display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}
footer a{color:var(--ink)}
@media (max-width:760px){.cards{grid-template-columns:1fr}.row{flex-direction:column}.row button{padding:12px}}
</style></head><body><div class="wrap">
<nav><div class="display">Case File</div><span id="mode"></span></nav>
<div class="eyebrow" id="eb">Your case, on this computer</div>
<h1 class="display" id="h">Ask your case file.</h1>
<p class="lead" id="sub">Answers come only from the document, with the page each one came from.</p>
<div class="chat">
  <div id="login"><input id="pwin" type="password" placeholder="Password" autocomplete="current-password"></div>
  <form id="f"><div class="row"><textarea id="q" rows="2" placeholder="Ask a question..." maxlength="500"></textarea><button id="b">Ask</button></div></form>
  <div id="ex"></div>
  <div id="log"></div>
</div>
<section class="how" id="how">
  <div class="eyebrow">Three steps behind every answer</div>
  <h2 class="display">Find it. Cite it. Check it.</h2>
  <div class="cards">
    <div class="card">
      <svg viewBox="0 0 150 110" fill="none" stroke="#17120f" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 18 L70 16 L71 84 L15 86 Z"/><path d="M28 10 L82 12 L84 74"/><path d="M26 34 L58 33M26 46 L60 45M26 58 L52 58"/><circle cx="96" cy="66" r="21"/><path d="M111 82 L136 104"/><path d="M86 58 Q94 50 104 56"/></svg>
      <div class="tag">Hybrid search</div>
      <h3 class="display">Find it</h3>
      <p>Search by meaning and search by exact words, then merge the two rankings so neither misses.</p>
    </div>
    <div class="card">
      <svg viewBox="0 0 150 110" fill="none" stroke="#17120f" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 14 L112 12 L113 70 L52 71 L30 92 L32 72 L15 72 Z"/><path d="M30 30 L96 29M30 44 L88 43M30 58 L70 57"/><path d="M104 84 L136 83 L137 104 L105 105 Z"/><path d="M112 94 L126 94"/></svg>
      <div class="tag">Cited answers</div>
      <h3 class="display">Cite it</h3>
      <p>The model may only use the retrieved passages, and every statement points to its source page.</p>
    </div>
    <div class="card">
      <svg viewBox="0 0 150 110" fill="none" stroke="#17120f" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"><path d="M75 10 L118 24 Q120 66 75 100 Q30 66 32 24 Z"/><path d="M53 54 L70 72 L100 38"/><path d="M128 14 L136 6M134 26 L146 24M18 16 L10 8"/></svg>
      <div class="tag">Automatic checks</div>
      <h3 class="display">Check it</h3>
      <p>Bad citations, invented figures and overconfident claims are flagged before you rely on them.</p>
    </div>
  </div>
</section>
<footer><span>A research aid, not legal advice. Check every cited source.</span><a href="https://github.com/wajidfarooqtemp-web/case-file-rag" id="gh" hidden>Code on GitHub</a></footer>
</div>
<script>
const log = document.getElementById("log"), q = document.getElementById("q"), b = document.getElementById("b"), pwin = document.getElementById("pwin");
const hist = [];
let cfg = {needs_password: false, demo: false}, pw = "";
try { pw = sessionStorage.getItem("pw") || ""; } catch (e) {}
const EXAMPLES = ["Who signed the termination letter?", "Was notice pay paid?", "What did the 10 March feedback say?"];
const ready = (async () => {
  try { cfg = await (await fetch("/config")).json(); } catch (e) {}
  if (cfg.demo) {
    document.getElementById("mode").textContent = "Demo on a fictional document";
    document.getElementById("eb").textContent = "A RAG pipeline built from scratch";
    document.getElementById("h").textContent = "Ask a long document. Check every answer.";
    document.getElementById("sub").textContent = "Hybrid search finds the passages, the model answers from them with citations, and automatic checks flag weak answers.";
    document.getElementById("gh").hidden = false;
    document.getElementById("how").style.display = "block";
    const ex = document.getElementById("ex");
    EXAMPLES.forEach(t => { const a = document.createElement("a"); a.textContent = t; a.onclick = () => { q.value = t; q.focus(); }; ex.appendChild(a); });
  } else {
    document.getElementById("mode").textContent = "Private";
    if (cfg.corpus === "demo") {
      const eb = document.getElementById("eb"); eb.textContent = "Warning: this is the fictional demo, not your case";
      eb.style.color = "#c00000"; eb.style.background = "#fff"; eb.style.padding = "6px 10px"; eb.style.display = "inline-block";
    }
  }
  if (cfg.needs_password && !pw) document.getElementById("login").style.display = "block";
})();
q.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); document.getElementById("f").requestSubmit(); } });
function el(tag, cls, text) { const d = document.createElement(tag); if (cls) d.className = cls; if (text) d.textContent = text; return d; }
document.getElementById("f").addEventListener("submit", async e => {
  e.preventDefault();
  await ready;
  const text = q.value.trim(); if (!text) return;
  if (cfg.needs_password && !pw) { pw = pwin.value; }
  q.value = ""; b.disabled = true;
  const box = el("div", "qa"); box.appendChild(el("p", "q", text));
  const out = el("div", "a", "Searching..."); box.appendChild(out);
  log.insertBefore(box, log.firstChild);
  try {
    const r = await fetch("/ask", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: text, history: hist, password: pw})});
    const j = await r.json();
    if (r.status === 401) {
      pw = ""; try { sessionStorage.removeItem("pw"); } catch (e) {}
      document.getElementById("login").style.display = "block"; pwin.value = ""; pwin.focus();
      out.textContent = "Wrong or missing password. Enter it above and ask again.";
    } else if (!r.ok) { out.textContent = j.error || "Something went wrong."; }
    else {
      try { sessionStorage.setItem("pw", pw); } catch (e) {}
      document.getElementById("login").style.display = "none";
      out.textContent = j.answer;
      if (j.warnings && j.warnings.length) box.appendChild(el("div", "warn", "Check before relying on this: " + j.warnings.join("; ")));
      if (j.asked_as && j.asked_as !== text) box.appendChild(el("div", "meta", "Searched as: " + j.asked_as));
      const det = el("details"); det.appendChild(el("summary", "", "Sources (" + j.sources.length + ", square = cited)"));
      j.sources.forEach((l, i) => det.appendChild(el("div", "src" + (j.cited.includes(i + 1) ? " cited" : ""), "S" + (i + 1) + "  " + l)));
      box.appendChild(det);
      hist.push({q: text, a: j.answer}); if (hist.length > 4) hist.shift();
    }
  } catch (err) { out.textContent = "Could not reach the server."; }
  b.disabled = false; q.focus();
});
</script></body></html>'''


def _csp_hash(text):
    """CSP hash source: 'sha256-' + base64 of the SHA-256 of the exact inline text. The browser runs an
    inline script/style only if its text hashes to a value listed in the policy, so injected code is refused."""
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode() + "'"


_script = PAGE.split("<script>", 1)[1].split("</script>", 1)[0]
_style = PAGE.split("<style>", 1)[1].split("</style>", 1)[0]
CSP = (f"default-src 'none'; script-src {_csp_hash(_script)}; style-src {_csp_hash(_style)}; font-src data:; "
       "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class H(BaseHTTPRequestHandler):
    timeout = 20          # drop connections that stall (slow-client attacks)

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        if PUBLIC_DEMO:
            self.send_header("Strict-Transport-Security", "max-age=31536000")   # browsers ignore it on plain http
        self.end_headers()
        if self.command != "HEAD":          # a HEAD request wants the headers only
            self.wfile.write(data)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj), "application/json")

    def _ip(self):
        parts = [p.strip() for p in self.headers.get("X-Forwarded-For", "").split(",") if p.strip()]
        return parts[0] if parts else self.client_address[0]

    def do_GET(self):
        url = urlparse(self.path)
        path = url.path
        if path in ("/", "/index.html"):
            if self.command == "GET":                  # not HEAD probes from monitors
                vid, ctry = visitor_id(self._ip()), country_of(self.headers)
                record("page_views", vid, ctry)
                print(time.strftime("%H:%M:%S"), f"| visit | visitor {vid} | country {ctry}", flush=True)
            self._send(200, PAGE, "text/html")
        elif path == "/stats":
            tok = self.headers.get("X-Stats-Token") or (parse_qs(url.query).get("token") or [""])[0]
            if STATS_TOKEN and hmac.compare_digest(tok.encode("utf-8"), STATS_TOKEN.encode("utf-8")):
                self._json(200, summary())
            else:
                self._json(404, {"error": "not found"})
        elif path == "/config":
            self._json(200, {"needs_password": bool(PASSWORD), "demo": PUBLIC_DEMO, "corpus": CORPUS_LABEL})
        elif path == "/healthz":
            self._json(200, {"ok": True, "ready": state["rag"] is not None})
        else:
            self._json(404, {"error": "not found"})

    do_HEAD = do_GET        # uptime monitors often probe with HEAD

    def do_POST(self):
        if self.path != "/ask":
            return self._json(404, {"error": "not found"})
        if not self.headers.get("Content-Type", "").lower().startswith("application/json"):
            return self._json(415, {"error": "Unsupported media type"})
        if state["rag"] is None:
            if state["error"]:
                # Public visitors get a generic message; the real text stays in the server log (line 63).
                msg = "The service failed to start. Please try again later." if PUBLIC_DEMO else "Startup failed: " + state["error"]
                return self._json(500, {"error": msg})
            return self._json(503, {"error": "The demo is waking up. Try again in about 30 seconds."})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 20000:
                raise ValueError
            req = json.loads(self.rfile.read(n))
            if not isinstance(req, dict):
                raise ValueError
        except Exception:
            return self._json(400, {"error": "Bad request"})
        if PASSWORD and not hmac.compare_digest(str(req.get("password", "")).encode("utf-8"),
                                                PASSWORD.encode("utf-8")):
            time.sleep(1.5)
            return self._json(401, {"error": "Wrong password"})
        q = str(req.get("question", "")).strip()[:500]
        if not q:
            return self._json(400, {"error": "Empty question"})
        msg = allowed(self._ip()) if PUBLIC_DEMO else None   # no limits on your own private use
        vid, ctry = visitor_id(self._ip()), country_of(self.headers)
        if msg:
            record("blocked_by_limit", vid, ctry)
            print(time.strftime("%H:%M:%S"), f"| blocked by rate limit | visitor {vid} | country {ctry}", flush=True)
            return self._json(429, {"error": msg})
        history = [{"q": str(h["q"])[:500], "a": str(h["a"])[:2000]}
                   for h in (req.get("history") or [])[-4:]
                   if isinstance(h, dict) and "q" in h and "a" in h]
        t0 = time.time()
        try:
            with lock:
                sq = standalone(q, history)
                res = answer(sq)
        except Exception as e:
            print(time.strftime("%H:%M:%S"), "| LLM error:", str(e)[:200], flush=True)
            return self._json(503, {"error": "The AI service is busy. Try again in a minute."})
        model = llm_chain.LAST["tag"] or "unknown"
        record("questions", vid, ctry, model)
        print(time.strftime("%H:%M:%S"), f"| answered in {time.time() - t0:.1f}s | model {model}"
              f" | cited {len(res['cited'])} of {len(res['labels'])} sources | warnings {len(res['warnings'])}"
              + (" | rewritten" if sq != q else "") + f" | visitor {vid} | country {ctry}"
              + ("" if PUBLIC_DEMO else f" | Q: {q[:80]}"), flush=True)
        self._json(200, {"answer": res["answer"], "sources": res["labels"], "cited": res["cited"],
                         "asked_as": sq, "warnings": res["warnings"]})


if __name__ == "__main__":
    threading.Thread(target=_load, daemon=True).start()
    srv = ThreadingHTTPServer((HOST, PORT), H)
    print(f"Chat ({'PUBLIC DEMO' if PUBLIC_DEMO else 'private'}) on http://{HOST}:{PORT} | corpus: {CORPUS_LABEL} | loading models...", flush=True)
    srv.serve_forever()
