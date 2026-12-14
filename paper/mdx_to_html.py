#!/usr/bin/env python3
"""Render ergo-on-four-sparks.mdx as content-only HTML in the style of the Inkling paper (its <style> blocks, header,
key-results tiles, toc, table and caption markup). Usage: mdx_to_html.py IN.mdx STYLE_SOURCE.html OUT.html"""
import html, re, sys

src, style_src, out = sys.argv[1:4]
text = open(src, encoding="utf-8").read()
fm, body = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S).groups()

# the Inkling paper's head: font links + all <style> blocks (everything before <article>), with our title
head = open(style_src, encoding="utf-8").read().split("<article>")[0]
head = re.sub(r"<title>.*?</title>", "<title>Ergo on Four Sparks</title>", head, count=1)
head = head.replace("centred", "centered")  # American English in the copied comment
# the Inkling paper styles two line hues and three bar hues; this paper's figures use four of each
head = head.rstrip() + """
<style>
.hb .bar.c4 { background: var(--s4); }
.ln.s3, .dot.s3 { stroke: var(--s3); }
.ln.s4, .dot.s4 { stroke: var(--s4); }
.legend i.line.s3 { border-color: var(--s3); }
.legend i.line.s4 { border-color: var(--s4); }
.panels .hb .grp > p { margin-top: 0; }
</style>
"""


def fmv(key):
    m = re.search(rf'^{key}: "(.*)"$', fm, re.M)
    return m.group(1) if m else ""


def inline(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", lambda m: f"<code>{m.group(1)}</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![*\w])\*([^*\s][^*]*?)\*(?![*\w])", r"<em>\1</em>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    s = s.replace("&lt;Best&gt;", "\x00").replace("&lt;/Best&gt;", "\x01")
    return s


keys = re.findall(r'\{ value: "(.*?)", unit: "(.*?)", label: "(.*?)" \}', fm)
secs = re.findall(r'\{ id: (\w+), title: "(.*?)"(?:, short: "[^"]*")?(?:, mark: "(\w)")? \}', fm)

o = [head.rstrip(), "", "<article>", "", '<header class="post">', f"  <h1>{inline(fmv('title'))}</h1>",
     f'  <p class="sub">{inline(fmv("subtitle"))}</p>', '  <div class="meta">', '    <span class="author">umzcio</span>',
     f'    <time datetime="{fmv("year") or "2026"}-12-13">December 13, 2026</time><span>draft</span>']
# frontmatter links: (Data & logs, Reproduce) as one line under the date
fl = re.findall(r'\{ label: "(.*?)", href: "(.*?)" \}', fm)
if fl:
    o.append("    <span>" + " · ".join(f'<a href="{html.escape(h)}">{html.escape(l)}</a>' for l, h in fl) + "</span>")
o += ["  </div>", "</header>", ""]
o.append('<div class="keys wide" role="list">')
for v, u, lab in keys:
    o.append(f'  <div role="listitem"><b>{inline(v)}' + (f"<small>{inline(u)}</small>" if u else "") + f"</b><span>{inline(lab)}</span></div>")
o += ["</div>", ""]

lines = body.split("\n")
nums = {}  # section id -> heading number text
i, para, sec_n = 0, [], {}


def flush():
    global para
    if para:
        o.append(f"<p>{inline(' '.join(para))}</p>")
    para = []


def table(rows, n, caption, wide):
    hdr = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    al = [c.strip() for c in rows[1].strip().strip("|").split("|")]
    num = [a.endswith(":") for a in al]
    t = [f'<div class="tbl{" wide" if wide else ""}">', "  <table>",
         "    <thead><tr>" + "".join(f'<th{" class=\"n\"" if num[k] else ""}>{inline(h)}</th>' for k, h in enumerate(hdr)) + "</tr></thead>", "    <tbody>"]
    for r in rows[2:]:
        cells = [c.strip() for c in r.strip().strip("|").split("|")]
        tds = []
        for k, c in enumerate(cells):
            cls = (["n"] if num[k] else []) + (["best"] if re.fullmatch(r"<Best>[^<]*</Best>", c) else [])
            h = inline(c)
            if "best" in cls:
                h = h.replace("\x00", "").replace("\x01", "")
            else:
                h = h.replace("\x00", "<b>").replace("\x01", "</b>")
            tds.append(f'<td{" class=\"" + " ".join(cls) + "\"" if cls else ""}>{h}</td>')
        t.append("      <tr>" + "".join(tds) + "</tr>")
    t += ["    </tbody>", f"    <caption>Table {n}. {inline(caption)}</caption>", "  </table>", "</div>"]
    o.extend(t)



def props(tag):
    """name="..." and name={json} attributes of one self-contained component tag."""
    out, k = {}, 0
    for m in re.finditer(r'(\w+)=', tag):
        if m.start() < k:
            continue
        name, j = m.group(1), m.end()
        if tag[j] == '"':
            e = tag.index('"', j + 1); out[name] = tag[j + 1:e]; k = e + 1
        elif tag[j] == "{":
            depth, e = 0, j
            while True:
                c = tag[e]
                if c == '"':
                    e = tag.index('"', e + 1)
                    while tag[e - 1] == "\\":
                        e = tag.index('"', e + 1)
                elif c == "{" or c == "[":
                    depth += 1
                elif c == "}" or c == "]":
                    depth -= 1
                    if depth == 0:
                        break
                e += 1
            import json
            out[name] = json.loads(tag[j + 1:e]); k = e + 1
    return out


HBC = {1: "", 2: " b2", 3: " b3", 4: " c4", "mute": " b4"}


def hbars(p):
    rows = [r for g in p["groups"] for r in g["rows"]]
    top = p.get("max") or max(r["value"] for r in rows)
    h = [f'<div class="hb" aria-label="{html.escape(p.get("label", ""))}">']
    for g in p["groups"]:
        h.append('  <div class="grp">' + (f'<p>{inline(g["title"])}</p>' if g.get("title") else ""))
        for r in g["rows"]:
            w = max(0.5, r["value"] / top * 100)
            h.append(f'    <div class="row"><span class="lab">{inline(r["label"])}</span><span class="track"><i class="bar{HBC[r.get("color", 1)]}" style="width:{w:.1f}%"></i></span><span class="val">{inline(str(r.get("text", r["value"])))}</span></div>')
        h.append("  </div>")
    h.append("</div>")
    return h


def linechart(p):
    W, H = p.get("width", 420), p.get("height", 230)
    M = {"l": 44, "r": p.get("labelRoom", 52), "t": 10, "b": 28}
    xs, ticks, series = p["xs"], p["ticks"], p["series"]
    iw, ih = W - M["l"] - M["r"], H - M["t"] - M["b"]
    top = ticks[-1]
    X = lambda i: M["l"] + (i / (len(xs) - 1)) * iw
    Y = lambda v: M["t"] + ih - (v / top) * ih
    f = lambda v: f"{v:.1f}"
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(p.get("label", ""))}" style="width:100%;height:auto;display:block;overflow:visible">',
         '  <g class="grid">' + "".join(f'<line x1="{M["l"]}" x2="{M["l"] + iw}" y1="{f(Y(t))}" y2="{f(Y(t))}"></line>' for t in ticks) + "</g>",
         '  <g class="axis">' + "".join(f'<text x="{M["l"] - 8}" y="{f(Y(t) + 4)}" text-anchor="end">{t:,}</text>' for t in ticks)
         + "".join(f'<text x="{f(X(i))}" y="{H - M["b"] + 18}" text-anchor="middle">{html.escape(x)}</text>' for i, x in enumerate(xs))
         + '</g>',
         f'  <line class="base" x1="{M["l"]}" x2="{M["l"] + iw}" y1="{f(Y(0))}" y2="{f(Y(0))}"></line>']
    ends = []
    for s_ in series:
        pts = [(X(i), Y(v), v) for i, v in enumerate(s_["values"]) if v is not None]
        cls = f'ln s{s_.get("color", 1)}' + (" dash" if s_.get("dash") else "")
        o.append(f'  <path class="{cls}" d="M' + "L".join(f"{f(x)},{f(y)}" for x, y, _ in pts) + '"></path>')
        for x, y, v in pts:
            o.append(f'  <circle class="dot s{s_.get("color", 1)}" cx="{f(x)}" cy="{f(y)}" r="3"><title>{html.escape(s_["name"])}: {v:,}</title></circle>')
        ends.append([pts[-1][1], s_.get("short", s_["name"]), pts[-1][0]])
    ends.sort()  # spread end labels at least 12 px apart
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 12)
    for y, t, x in ends:
        o.append(f'  <text class="lab" x="{f(x + 8)}" y="{f(y + 4)}">{html.escape(t)}</text>')
    o.append("</svg>")
    return o


def legend(p):
    h = ['<div class="legend">']
    for k, it in enumerate(p["items"]):
        it = {"name": it} if isinstance(it, str) else it
        c = f's{it.get("color", k + 1)}'
        cls = ("line " if it.get("line") else "") + c + (" dash" if it.get("dash") else "")
        h.append(f'  <span><i class="{cls}"></i>{inline(it["name"])}</span>')
    h.append("</div>")
    return h


in_abstract = False
while i < len(lines):
    ln = lines[i]
    s = ln.strip()
    if s in ("<main>", "</main>", "</Section>"):
        flush(); i += 1; continue
    if s == "<Abstract>":
        in_abstract = True; i += 1; continue
    if s == "</Abstract>":
        flush(); in_abstract = False; i += 1; continue
    if s == "<Toc />":
        flush()
        o += ["", '<nav class="toc" aria-label="Contents">', "  <p>Contents</p>", "  <ol>"]
        n = 0
        for sid, title, mark in secs:
            if mark:
                o.append(f'    <li><a href="#{sid}">{inline(title.replace("Appendix:", f"Appendix {mark}:", 1))}</a></li>')
            else:
                n += 1; o.append(f'    <li><a href="#{sid}">{inline(title)}</a></li>')
        o += ["  </ol>", "</nav>", ""]
        i += 1; continue
    m = re.match(r'<Section (?:n="(\d+)" )?(?:mark="(\w)" label="(\w+)" )?id="(\w+)" title="(.*?)">', s)
    if m:
        flush()
        n, mark, label, sid, title = m.groups()
        h = f"{n}. {title}" if n else f"{label} {mark}: {title[0].lower() + title[1:] if title.startswith('Reproducing') else title}"
        o += ["", f'<h2 id="{sid}">{inline(h)}</h2>']
        i += 1; continue
    m = re.match(r'<Tbl n="(\d+)"( wide)? caption="(.*?)">', s)
    if m:
        flush()
        n, wide, cap = m.groups()
        i += 1
        rows = []
        while lines[i].strip() != "</Tbl>":
            if lines[i].strip().startswith("|"):
                rows.append(lines[i])
            i += 1
        table(rows, n, cap, bool(wide))
        i += 1; continue
    m = re.match(r'<Figure n="(\d+)"( wide)? caption="(.*?)">$', s)
    if m:
        flush(); fig = m.groups(); o.append(f'<figure{" class=\"wide\"" if fig[1] else ""}>'); i += 1; continue
    if s == "</Figure>":
        flush(); o += [f"  <figcaption>Figure {fig[0]}. {inline(fig[2])}</figcaption>", "</figure>"]; i += 1; continue
    if s == "<Panels>":
        flush(); o.append('<div class="panels">'); i += 1; continue
    if s == "</Panels>":
        flush(); o.append("</div>"); i += 1; continue
    m = re.match(r"<(HBars|LineChart|Legend) (.*)/>$", s)
    if m:
        flush(); o.extend({"HBars": hbars, "LineChart": linechart, "Legend": legend}[m.group(1)](props(m.group(2)))); i += 1; continue
    m = re.match(r"<Updated>(.*)</Updated>", s)
    if m:
        flush(); o += ["", "<hr>", f"<footer>{inline(m.group(1))}</footer>"]; i += 1; continue
    if s.startswith("- "):
        flush()
        o.append("<ul>")
        while i < len(lines) and lines[i].strip().startswith("- "):
            o.append(f"  <li>{inline(lines[i].strip()[2:])}</li>"); i += 1
        o.append("</ul>")
        continue
    if s == "":
        flush(); i += 1; continue
    if s.startswith("<"):
        raise SystemExit(f"unhandled component line {i + 1}: {s[:60]}")
    para.append(s); i += 1
flush()
o += ["", "</article>", ""]
res = "\n".join(o)
assert "\x00" not in res and "\x01" not in res
open(out, "w", encoding="utf-8").write(res)
print(f"wrote {out}: {len(res)} bytes, {res.count('<table>')} tables, {res.count('<h2 ')} sections")
