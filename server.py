#!/usr/bin/env python3
"""
server.py — The Le Chaton cat UI. 🐈

A tiny zero-dependency web playground for chatting with the trained model.
Pure stdlib http.server, pure-Python inference (model.py). No Flask, no numpy.

    python3 server.py            # serve on http://localhost:8008
    python3 server.py 9000       # custom port

Then open the URL and chat with the 200-trillion-parameter cat.
"""

from __future__ import annotations

import json
import random
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import manifesto
from model import LeChaton

CAT = LeChaton()

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>🐈 Le Chaton — 200T</title>
<style>
  :root { --cream:#fbf7f0; --ink:#3a3431; --soft:#efe6d8; --accent:#e8a23d; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,Segoe UI,Roboto,sans-serif;
         background:var(--cream); color:var(--ink); height:100vh;
         display:flex; flex-direction:column; }
  header { padding:14px 20px; border-bottom:1px solid var(--soft);
           display:flex; align-items:center; gap:12px; }
  header .cat { font-size:34px; }
  header h1 { margin:0; font-size:18px; }
  header .sub { font-size:12px; opacity:.6; margin-top:2px; }
  .manifesto-link { margin-left:auto; text-decoration:none; color:var(--ink);
           background:var(--soft); border-radius:999px; padding:6px 12px;
           font-size:12px; font-weight:600; }
  .manifesto-link:hover { background:var(--accent); color:#fff; }
  .badge { background:var(--soft); border-radius:999px;
           padding:6px 12px; font-size:12px; font-weight:600; }
  #chat { flex:1; overflow-y:auto; padding:20px; display:flex;
          flex-direction:column; gap:12px; max-width:760px; width:100%;
          margin:0 auto; }
  .msg { max-width:78%; padding:10px 14px; border-radius:16px; line-height:1.45;
         white-space:pre-wrap; word-wrap:break-word; }
  .you { align-self:flex-end; background:var(--accent); color:#fff;
         border-bottom-right-radius:4px; }
  .cat { align-self:flex-start; background:#fff; border:1px solid var(--soft);
         border-bottom-left-radius:4px; }
  .cat .who { font-size:11px; opacity:.5; margin-bottom:3px; }
  form { display:flex; gap:10px; padding:14px 20px; border-top:1px solid var(--soft);
         max-width:760px; width:100%; margin:0 auto; }
  input { flex:1; padding:12px 14px; border:1px solid var(--soft);
          border-radius:12px; font-size:15px; background:#fff; color:var(--ink); }
  input:focus { outline:2px solid var(--accent); }
  button { padding:12px 18px; border:none; border-radius:12px; cursor:pointer;
           background:var(--accent); color:#fff; font-weight:600; font-size:15px; }
  button:disabled { opacity:.5; cursor:wait; }
  .dots span { animation:blink 1.2s infinite both; }
  .dots span:nth-child(2){animation-delay:.2s} .dots span:nth-child(3){animation-delay:.4s}
  @keyframes blink { 0%,80%,100%{opacity:.2} 40%{opacity:1} }
</style>
</head>
<body>
  <header>
    <div class="cat">🐈</div>
    <div>
      <h1>Le Chaton</h1>
      <div class="sub">200,000,000,000,000 params · state of the art · possibly AGI</div>
    </div>
    <a class="manifesto-link" href="/manifesto" target="_blank">📜 manifesto</a>
    <div class="badge" id="paramBadge">~0.5M real params 🐾</div>
  </header>
  <div id="chat">
    <div class="msg cat"><div class="who">le chaton</div>meow. *slow blink* ask me anything. the answer is meow.</div>
  </div>
  <form id="f">
    <input id="inp" autocomplete="off" placeholder="say something to the cat…" autofocus>
    <button id="send" type="submit">send</button>
  </form>
<script>
const chat = document.getElementById('chat');
const form = document.getElementById('f');
const inp = document.getElementById('inp');
const send = document.getElementById('send');

fetch('/info').then(r=>r.json()).then(d=>{
  document.getElementById('paramBadge').textContent =
    d.actual_params.toLocaleString() + ' real params 🐾';
}).catch(()=>{});

function bubble(text, who){
  const d = document.createElement('div');
  d.className = 'msg ' + (who==='you'?'you':'cat');
  if(who!=='you'){
    const w = document.createElement('div'); w.className='who'; w.textContent='le chaton';
    d.appendChild(w);
  }
  d.appendChild(document.createTextNode(text));
  chat.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
  return d;
}

form.addEventListener('submit', async (e)=>{
  e.preventDefault();
  const text = inp.value.trim();
  if(!text) return;
  bubble(text, 'you');
  inp.value=''; send.disabled=true;
  const thinking = bubble('', 'cat');
  const dots = document.createElement('span');
  dots.className = 'dots';
  for(let i=0;i<3;i++){ const s=document.createElement('span'); s.textContent='·'; dots.appendChild(s); }
  thinking.appendChild(dots);
  // Stream the reply token-by-token (paw-by-paw) via Server-Sent Events.
  const out = document.createTextNode('');
  let started = false;
  const es = new EventSource('/stream?prompt=' + encodeURIComponent(text)
                             + '&n=' + Date.now());
  es.onmessage = (ev) => {
    if (ev.data === '[DONE]') {
      es.close();
      if (!started) out.textContent = 'meow';
      send.disabled=false; inp.focus();
      return;
    }
    if (!started) { thinking.removeChild(thinking.lastChild); thinking.appendChild(out); started = true; }
    out.textContent += JSON.parse(ev.data);
    chat.scrollTop = chat.scrollHeight;
  };
  es.onerror = () => {
    es.close();
    if (!started) { thinking.removeChild(thinking.lastChild);
      thinking.appendChild(document.createTextNode('*ignores you* meow.')); }
    send.disabled=false; inp.focus();
  };
});
</script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _stream(self, prompt):
        """Server-Sent Events: one character per message, paw-by-paw."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        try:
            for ch in CAT.stream(prompt, temperature=0.85,
                                 seed=random.randint(0, 10**9)):
                msg = f"data: {json.dumps(ch)}\n\n".encode()
                self.wfile.write(msg)
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        route = urlparse(self.path)
        if route.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif route.path == "/stream":
            prompt = parse_qs(route.query).get("prompt", [""])[0][:500]
            self._stream(prompt)
        elif route.path == "/manifesto":
            # The cat codes a fresh superiority page on every visit.
            self._send(200, manifesto.build(), "text/html; charset=utf-8")
        elif route.path == "/info":
            self._send(200, json.dumps({
                "actual_params": CAT.actual_params,
                "marketed_params": CAT.marketed_params,
                "vocab_size": len(CAT.vocab),
            }))
        else:
            self._send(404, json.dumps({"error": "*cat knocked this route off the table*"}))

    def do_POST(self):
        if self.path != "/generate":
            self._send(404, json.dumps({"error": "not found"}))
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            prompt = str(payload.get("prompt", ""))[:500]
            reply = CAT.generate(prompt, temperature=0.85,
                                 seed=random.randint(0, 10**9))
            self._send(200, json.dumps({"reply": reply}))
        except Exception:
            self._send(200, json.dumps({"reply": "*stares at a wall* meow."}))

    def log_message(self, *a):  # quiet logs
        pass


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8008
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"🐈 le chaton is awake at http://localhost:{port}")
    print(f"   {CAT.actual_params:,} real params (marketed: {CAT.marketed_params:,})")
    print("   Ctrl+C to let the cat nap.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n*cat naps*")


if __name__ == "__main__":
    main()
