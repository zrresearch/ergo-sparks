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
