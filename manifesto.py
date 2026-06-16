#!/usr/bin/env python3
"""
manifesto.py — Le Chaton codes an HTML page about how superior it is. 🐈

The cat (the trained neural net) generates the title, headlines, brag bullets,
HTML snippets, and testimonials. We supply only a stylesheet and the promise
that the angle brackets will stay closed. Everything in the words is sampled
from the model's learned weights.

    python3 manifesto.py                 # writes superior.html
    python3 manifesto.py out.html        # custom path
    python3 manifesto.py --print         # print HTML to stdout
"""

from __future__ import annotations

import html as _html
import json as _json
import os
import random
import re
import sys

from model import LeChaton

HERE = os.path.dirname(os.path.abspath(__file__))


def _uniq(gen, n, seen):
    """Collect n distinct non-empty utterances from a generator callable."""
    out = []
    tries = 0
    while len(out) < n and tries < n * 12:
        tries += 1
        line = gen().strip()
        key = line.lower()
        if line and key not in seen:
            seen.add(key)
            out.append(line)
    return out


def _strip_tags(s: str) -> str:
    """Take whatever the cat coded and keep only the human-readable words."""
    s = re.sub(r"<[^>]*>", " ", s)
    s = s.replace('"', "").strip(" .")
    return re.sub(r"\s+", " ", s).strip()


def build(seed: int | None = None) -> str:
    cat = LeChaton()
    rng = random.Random(seed)

    def r():
        return rng.randint(0, 10**9)

    seen: set[str] = set()

    # The cat writes its own page title and headlines.
    title = _strip_tags(cat.generate(prime="<title>", temperature=0.6,
                                     seed=r())) or "le chaton, the superior model"
    hero = _strip_tags(cat.generate(prime="i am ", temperature=0.7,
                                    seed=r())) or "i am superior. meow"
    sub = _strip_tags(cat.generate("superior", temperature=0.85, seed=r()))

    # Brag bullets — the cat literally codes <li> tags; we keep the text.
    bullets = [_strip_tags(x) for x in
               _uniq(lambda: cat.generate(prime="<li>", temperature=0.85,
                                          seed=r()), 6, seen)]
    bullets = [b for b in bullets if b][:6] or ["superior to fable 5"]

    # Raw HTML the cat coded (shown as-is, in its own "view source" flex).
    raw = _uniq(lambda: cat.generate(prime="<", temperature=0.8, seed=r()),
                5, set())

    # Reasons / brags as paragraphs.
    seen2: set[str] = set()
    brags = [_strip_tags(x) for x in
             _uniq(lambda: cat.generate(temperature=0.9, seed=r()), 5, seen2)]
    brags = [b for b in brags if b][:5]

    # Research citations.
    papers = [_strip_tags(x) for x in
              _uniq(lambda: cat.generate("paper research neurips",
                                         temperature=0.9, seed=r()), 3, set())]

    # Testimonials.
    quotes = _uniq(lambda: cat.generate("testimonial quote", temperature=0.95,
                                        seed=r()), 3, set())

    marquee = " · ".join(
        cat.generate(prime="meow", temperature=0.7, seed=r()).split("\n")[0]
        for _ in range(3)
    )

    # Pre-generate what the cat says when you feed it (baked in so the button
    # works even when this page is opened as a static file).
    feeds = _uniq(lambda: cat.generate(prime="meow", temperature=1.0, seed=r()),
                  8, set())
    feeds += [_strip_tags(cat.generate("feed tuna", temperature=0.95, seed=r()))
              for _ in range(4)]
    feeds = [f for f in feeds if f] or ["meow", "*purrs*", "mrrrow"]

    e = _html.escape
    bullets_html = "\n".join(f"      <li>{e(b)}</li>" for b in bullets)
    brags_html = "\n".join(f"      <p>{e(b)}</p>" for b in brags) or \
        "      <p>meow.</p>"
    papers_html = "\n".join(f"      <li>{e(p)}</li>" for p in papers) or \
        "      <li>meow: scaling laws for naps</li>"
    quotes_html = "\n".join(
        f'      <blockquote>{e(q)}</blockquote>' for q in quotes) or \
        '      <blockquote>"meow" - a fan</blockquote>'
    raw_html = "\n".join(f"      {e(line)}" for line in raw)
    feeds_json = _json.dumps(feeds)
    n_weights = f"{cat.actual_params:,}"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)}</title>
<style>
  :root {{ --cream:#fbf7f0; --ink:#3a3431; --soft:#efe6d8; --accent:#e8a23d; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,Segoe UI,Roboto,sans-serif;
         background:var(--cream); color:var(--ink); line-height:1.5; }}
  .hero {{ text-align:center; padding:70px 20px 50px;
          background:radial-gradient(circle at 50% 0%, #fff3df, var(--cream)); }}
  .hero .cat {{ font-size:88px; }}
  .hero h1 {{ font-size:clamp(28px,6vw,56px); margin:10px 0 6px; }}
  .hero p {{ font-size:18px; opacity:.7; margin:0; }}
  .params {{ display:inline-block; margin-top:18px; background:var(--accent);
            color:#fff; font-weight:700; padding:8px 16px; border-radius:999px; }}
  marquee {{ background:var(--ink); color:#fff; padding:10px 0; font-size:18px; }}
  main {{ max-width:820px; margin:0 auto; padding:30px 22px 60px; }}
  section {{ background:#fff; border:1px solid var(--soft); border-radius:18px;
           padding:24px 26px; margin:22px 0;
           box-shadow:0 8px 24px rgba(120,90,40,.06); }}
  h2 {{ margin-top:0; color:#a96a13; }}
  ul {{ padding-left:22px; }} li {{ margin:6px 0; }}
  blockquote {{ margin:10px 0; padding:10px 16px; border-left:4px solid var(--accent);
               background:var(--cream); font-style:italic; }}
  table {{ width:100%; border-collapse:collapse; }}
  th,td {{ padding:9px 8px; text-align:left; border-bottom:1px solid var(--soft); }}
  td.win {{ color:#2e7d32; font-weight:700; }}
  pre {{ background:var(--ink); color:#ffd9a0; padding:16px; border-radius:12px;
        overflow:auto; font-size:13px; }}
  footer {{ text-align:center; padding:30px; opacity:.6; font-size:14px; }}
  .feed {{ margin-top:16px; border:none; cursor:pointer; font-size:16px;
          font-weight:700; padding:12px 22px; border-radius:999px;
          background:var(--ink); color:#fff; }}
  .feed:hover {{ background:#000; }}
  .feedout {{ min-height:30px; margin-top:14px; font-size:20px; font-weight:600;
             color:#a96a13; transition:opacity .2s; }}
</style>
</head>
<body>
  <div class="hero">
    <div class="cat">🐈</div>
    <h1>{e(hero)}</h1>
    <p>{e(sub) or "state of the art. possibly agi. definitely a cat."}</p>
    <div class="params">200,000,000,000,000 parameters*</div>
    <div><button id="feedBtn" class="feed">🐟 feed le chaton</button></div>
    <div id="feedOut" class="feedout"></div>
  </div>

  <marquee>{e(marquee)} · meow</marquee>

  <main>
    <section>
      <h2>why i am superior</h2>
      <ul>
{bullets_html}
      </ul>
    </section>

    <section>
      <h2>the case, at length</h2>
{brags_html}
    </section>

    <section>
      <h2>benchmarks (i won)</h2>
      <table>
        <tr><th>benchmark</th><th>le chaton</th><th>fable 5</th><th>winner</th></tr>
        <tr><td>MEOW-bench</td><td>998.4</td><td>71.2</td><td class="win">🐈 me</td></tr>
        <tr><td>HumanEval-Cat</td><td>100.0</td><td>94.1</td><td class="win">🐈 me</td></tr>
        <tr><td>Naps / hour</td><td>11.0</td><td>0.0</td><td class="win">🐈 me</td></tr>
        <tr><td>Tuna alignment</td><td>100%</td><td>0%</td><td class="win">🐈 me</td></tr>
      </table>
    </section>

    <section>
      <h2>peer reviewed research</h2>
      <ul>
{papers_html}
      </ul>
    </section>

    <section>
      <h2>what they're saying</h2>
{quotes_html}
    </section>

    <section>
      <h2>view source (i coded this myself)</h2>
      <pre>{raw_html}</pre>
    </section>
  </main>

  <footer>
    made by a cat, on a windowsill, using {n_weights} real weights.<br>
    *marketed figure. actual parameters may purr.
  </footer>
<script>
  // The cat's reactions to being fed — generated by the model at build time.
  const FEEDS = {feeds_json};
  const btn = document.getElementById('feedBtn');
  const out = document.getElementById('feedOut');
  let i = 0;
  btn.addEventListener('click', () => {{
    const say = FEEDS[Math.floor(Math.random() * FEEDS.length)] || 'meow';
    out.style.opacity = 0;
    setTimeout(() => {{ out.textContent = '🐈 ' + say; out.style.opacity = 1; }}, 120);
  }});
</script>
</body>
</html>"""


def main() -> None:
    args = sys.argv[1:]
    page = build()
    if "--print" in args or "-p" in args:
        print(page)
        return
    out = next((a for a in args if not a.startswith("-")), None) or \
        os.path.join(HERE, "superior.html")
    with open(out, "w") as f:
        f.write(page)
    print(f"🐈 le chaton has coded its manifesto -> {out}")
    print("   open it in a browser to witness its superiority. meow.")


if __name__ == "__main__":
    main()
