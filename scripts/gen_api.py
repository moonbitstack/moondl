#!/usr/bin/env python3
"""Generate docs/api.html from every package's pkg.generated.mbti and /// docs.

The output is deterministic and written with LF endings, so CI can re-run the
script and assert that docs/api.html is unchanged (`git diff --exit-code`).
Only the Python standard library is used.
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT = ROOT / "docs" / "api.html"

DERIVED = {
    "equal": "Structural equality from `Eq`.",
    "not_equal": "The negation of `equal`, from `Eq`.",
    "compare": "Three-way ordering from `Compare`: less, equal or greater.",
    "op_lt": "`self < other`, from `Compare`.",
    "op_le": "`self <= other`, from `Compare`.",
    "op_gt": "`self > other`, from `Compare`.",
    "op_ge": "`self >= other`, from `Compare`.",
    "to_repr": "The debug representation, from `Debug`.",
    "output": "Writes the text form to a logger, from `Show`.",
    "to_string": "The text form, as a `String`, from `Show`.",
}

FAVICON = (
    "data:image/svg+xml,%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%2064%2064'%3E"
    "%3Cpath%20d='M31%207.5c-10.8%200-19%207.9-19%2018.2%200%209.9%207.7%2017.6%2017.8%2017.6%209.3%200%2016.4-6.5%2016.4-15.4%200-7.3-4.9-12.4-11.6-12.4-6.1%200-10.4%204.1-10.4%209.4%200%204.7%203.5%207.9%207.9%207.9%203.8%200%206.6-2.4%206.6-5.8%200-2.9-2-4.8-4.8-4.8'"
    "%20fill='none'%20stroke='%23131313'%20stroke-width='4'%20stroke-linecap='round'%20stroke-linejoin='round'/%3E"
    "%3Ccircle%20cx='45.3'%20cy='29.3'%20r='4.6'%20fill='%232b4ed6'/%3E%3C/svg%3E"
)

BRAND_SVG = (
    '<svg viewBox="0 0 64 64" fill="none" aria-hidden="true">'
    '<path d="M31 7.5c-10.8 0-19 7.9-19 18.2 0 9.9 7.7 17.6 17.8 17.6 9.3 0 16.4-6.5 16.4-15.4 0-7.3-4.9-12.4-11.6-12.4-6.1 0-10.4 4.1-10.4 9.4 0 4.7 3.5 7.9 7.9 7.9 3.8 0 6.6-2.4 6.6-5.8 0-2.9-2-4.8-4.8-4.8" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="45.3" cy="29.3" r="3.1" fill="var(--accent)"/>'
    "</svg>"
)


def esc(s: str) -> str:
    return html.escape(s, quote=False)


# --------------------------------------------------------------------------
# small Markdown subset for doc comments
# --------------------------------------------------------------------------
def inline(s: str) -> str:
    spans: list[str] = []

    def stash(m: re.Match) -> str:
        spans.append("<code>" + html.escape(m.group(1), quote=False) + "</code>")
        return f"\x00{len(spans) - 1}\x00"

    s = re.sub(r"`([^`\n]+)`", stash, s)
    s = html.escape(s, quote=False)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m.group(1))], s)
    return s


def md_to_html(text: str) -> str:
    lines = text.split("\n")
    out: list[str] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        stripped = line.lstrip()
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            i += 1
            buf: list[str] = []
            while i < n and not lines[i].lstrip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            cls = f' class="language-{esc(lang)}"' if lang else ""
            out.append(f"<pre><code{cls}>{esc(chr(10).join(buf))}</code></pre>")
            continue
        if stripped.startswith("|"):
            block = []
            while i < n and lines[i].lstrip().startswith("|"):
                block.append(lines[i])
                i += 1
            rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in block]
            if len(rows) >= 2 and all(re.fullmatch(r":?-{2,}:?", c) or c == "" for c in rows[1]):
                head, body = rows[0], rows[2:]
            else:
                head, body = rows[0], rows[1:]
            out.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>")
            for row in body:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>")
            out.append("</tbody></table>")
            continue
        m = re.match(r"^([-*]|\d+\.)\s+", stripped)
        if m:
            ordered = m.group(1) not in ("-", "*")
            items = []
            while i < n and re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]):
                items.append(re.sub(r"^\s*([-*]|\d+\.)\s+", "", lines[i]))
                i += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>")
            continue
        if stripped == "":
            i += 1
            continue
        para = []
        while i < n and lines[i].strip() != "" and not lines[i].lstrip().startswith(("|", "```")):
            para.append(lines[i].strip())
            i += 1
        out.append("<p>" + inline(" ".join(para)) + "</p>")
    return "\n".join(out)


# --------------------------------------------------------------------------
# source /// comments
# --------------------------------------------------------------------------
def strip_doc(line: str) -> str | None:
    s = line.lstrip()
    if not s.startswith("///"):
        return None
    s = s[3:]
    if s.startswith("|"):
        s = s[1:]
    if s.startswith(" "):
        s = s[1:]
    return s.rstrip()


def ident_of(line: str) -> str | None:
    pats = (
        r"^\s*pub\s+fn(?:\[[^\]]*\])?\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)",
        r"^\s*pub\s+let\s+([A-Za-z_]\w*)",
        r"^\s*pub\s+const\s+([A-Za-z_]\w*)",
        r"^\s*pub(?:\(all\))?\s+(?:struct|enum|suberror)\s+([A-Za-z_]\w*)",
        r"^\s*pub\s+typealias\s+([A-Za-z_]\w*)",
        r"^\s*pub(?:\(open\))?\s+trait\s+([A-Za-z_]\w*)",
    )
    for pat in pats:
        m = re.match(pat, line)
        if m:
            return m.group(1)
    return None


def parse_source(path: Path, docs: dict[str, str]) -> None:
    lines = path.read_text(encoding="utf-8").split("\n")
    pending: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        d = strip_doc(line)
        if d is not None:
            if d != "" and d.strip() != "":
                pending.append(d)
            i += 1
            continue
        if line.startswith("#") or line.strip() == "":
            i += 1
            continue
        ident = ident_of(line)
        if ident is not None:
            text = "\n".join(pending).strip()
            if text:
                docs.setdefault(ident, text)
            pending = []
        else:
            pending = []
        i += 1


# --------------------------------------------------------------------------
# pkg.generated.mbti parsing
# --------------------------------------------------------------------------
def collect_item(lines: list[str], i: int) -> tuple[str, int]:
    first = lines[i]
    buf = [first]
    depth = first.count("{") + first.count("(") + first.count("[") - first.count("}") - first.count(")") - first.count("]")
    j = i + 1
    while depth > 0 and j < len(lines):
        buf.append(lines[j])
        depth += lines[j].count("{") + lines[j].count("(") + lines[j].count("[") - lines[j].count("}") - lines[j].count(")") - lines[j].count("]")
        j += 1
    return "\n".join(buf), j


def parse_mbti(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8").split("\n")
    package = ""
    imports: list[str] = []
    items: list[tuple[str, str]] = []  # (section, text)
    section = ""
    in_imports = False
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r'^package\s+"([^"]+)"', line)
        if m:
            package = m.group(1)
            i += 1
            continue
        if line.strip() == "import {":
            in_imports = True
            i += 1
            continue
        if in_imports:
            if line.strip() == "}":
                in_imports = False
            else:
                m = re.match(r'\s*"([^"]+)"', line)
                if m:
                    imports.append(m.group(1))
            i += 1
            continue
        m = re.match(r"^//\s+(Values|Errors|Types and methods|Type aliases|Traits)\s*$", line)
        if m:
            section = m.group(1)
            i += 1
            continue
        if line.startswith("#derive"):
            attr = line
            j = i + 1
            if j < len(lines) and re.match(r"^pub(\(|\s)", lines[j]):
                text, nj = collect_item(lines, j)
                items.append((section, attr + "\n" + text))
                i = nj
                continue
            i += 1
            continue
        if re.match(r"^pub(\(|\s)", line):
            text, nj = collect_item(lines, i)
            items.append((section, text))
            i = nj
            continue
        i += 1
    return {"package": package, "imports": imports, "items": items}


def parse_params(sig: str) -> list[tuple[str, str, bool]]:
    m = re.search(r"\bfn\b[^(]*\(", sig)
    if not m:
        return []
    start = sig.index("(", m.start())
    depth = 0
    end = -1
    for k in range(start, len(sig)):
        if sig[k] == "(":
            depth += 1
        elif sig[k] == ")":
            depth -= 1
            if depth == 0:
                end = k
                break
    if end < 0:
        return []
    raw = sig[start + 1 : end]
    parts: list[str] = []
    depth = 0
    cur = ""
    for ch in raw:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    out: list[tuple[str, str, bool]] = []
    for k, p in enumerate(parts):
        p = p.strip()
        if not p:
            continue
        mm = re.match(r"([A-Za-z_]\w*)([~?]?)\s*:\s*(.+)$", p, re.S)
        if not mm:
            if k == 0 and p == "Self":
                continue
            out.append((p, "", False))
            continue
        name, opt, rest = mm.group(1), mm.group(2), mm.group(3)
        if k == 0 and name == "Self":
            continue
        typ = rest.split("=")[0].strip()
        has_default = "=" in rest
        out.append((name + opt, typ, has_default))
    return out


def classify(section: str, text: str) -> dict:
    ls = text.split("\n")
    idx = 0
    while idx < len(ls) and ls[idx].startswith("#"):
        idx += 1
    first = ls[idx]
    rest = ls[idx:]
    if first.startswith("pub using"):
        return {"kind": "using", "text": "\n".join(ls), "name": "using"}
    if first.startswith("pub impl"):
        return {"kind": "impl", "text": first, "name": first}
    body = rest[1:-1] if len(rest) > 1 else []
    m = re.match(r"^pub(?:\((?:all|open)\))?\s+(fn|struct|enum|suberror|trait|typealias)\b", first)
    if not m:
        raise SystemExit(f"unsupported public declaration in mbti: {first}")
    kind = m.group(1)
    if kind == "fn":
        mm = re.search(r"\bfn(?:\[[^\]]*\])?\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)", first)
        name = mm.group(1) if mm else ""
    else:
        mm = re.search(r"\b(?:struct|enum|suberror|trait|typealias)\s+([A-Za-z_]\w*)", first)
        name = mm.group(1) if mm else ""
    return {"kind": kind, "name": name, "first": first, "body": body, "text": text}


def build_package(mbti_path: Path, sources: list[Path], docs: dict[str, str]) -> dict:
    for s in sources:
        parse_source(s, docs)
    raw = parse_mbti(mbti_path)
    model = {
        "package": raw["package"],
        "imports": raw["imports"],
        "types": {},
        "errors": {},
        "functions": [],
        "constants": [],
        "traits": [],
        "impls": [],
        "usings": [],
    }
    methods: dict[str, list] = {}
    for section, text in raw["items"]:
        c = classify(section, text)
        if c["kind"] == "using":
            model["usings"].append(c)
        elif c["kind"] == "impl":
            model["impls"].append(c)
        elif c["kind"] == "trait":
            model["traits"].append(c)
        elif c["kind"] in ("struct", "enum", "typealias"):
            model["types"][c["name"]] = c
        elif c["kind"] == "suberror":
            model["errors"][c["name"]] = c
        elif c["kind"] == "fn":
            if "::" in c["name"]:
                recv = c["name"].split("::")[0]
                methods.setdefault(recv, []).append(c)
            else:
                model["functions"].append(c)
    for tname, t in model["types"].items():
        t["methods"] = sorted(methods.get(tname, []), key=lambda c: (0 if c["name"].endswith("::new") else 1, c["name"]))
    for ename, e in model["errors"].items():
        e["methods"] = sorted(methods.get(ename, []), key=lambda c: c["name"])
    model["functions"].sort(key=lambda c: c["name"])
    model["traits"].sort(key=lambda c: c["name"])
    model["impls"].sort(key=lambda c: c["text"])
    return model


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------
def kw_html(sig: str) -> str:
    e = esc(sig)
    e = re.sub(
        r"\b(pub|fn|let|const|struct|enum|suberror|impl|typealias|trait|type|using|derive|raise|for|with|mut|priv|using)\b",
        r'<span class="kw">\1</span>',
        e,
    )
    return e


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-")


def doc_of(item: dict, docs: dict[str, str]) -> str:
    name = item["name"]
    if name in docs:
        return docs[name]
    last = name.split("::")[-1]
    if name.startswith("pub ") or len(name) > 0:
        pass
    if last in docs and "::" in name:
        return docs[last]
    return ""


def render_params(item: dict) -> str:
    # Only named parameters are worth repeating under the signature; a list of
    # bare types would just duplicate the signature itself.
    ps = [p for p in parse_params(item["first"]) if p[1]]
    if not ps:
        return ""
    parts = []
    for name, typ, default in ps:
        d = ' <span class="d">= …</span>' if default else ""
        parts.append(f'<span class="p"><b>{esc(name)}</b> <span class="pt">{esc(typ)}</span>{d}</span>')
    return '<div class="params">' + "".join(parts) + "</div>"


def render_item(item: dict, docs: dict[str, str], anchor: str, label: str | None = None) -> str:
    sig = item["first"].strip()
    doc = doc_of(item, docs)
    if not doc and item["name"].split("::")[-1] in DERIVED:
        doc = DERIVED[item["name"].split("::")[-1]]
    doc_html = f'<div class="doc">{md_to_html(doc)}</div>' if doc else ""
    return (
        f'<article class="api-item" id="{anchor}">\n'
        f'<div class="sig">{kw_html(sig)}</div>\n'
        f"{doc_html}\n"
        f"{render_params(item)}\n"
        f"</article>"
    )


def render_members(body: list[str]) -> str:
    if not body:
        return ""
    lis = []
    for raw in body:
        ln = raw.strip()
        if not ln:
            continue
        m = re.match(r"^(mut\s+)?([A-Za-z_]\w*)\s*:\s*(.+)$", ln)
        if m:
            name = (m.group(1) or "") + m.group(2)
            lis.append(f'<li><b>{esc(name)}</b> : <span class="pt">{esc(m.group(3))}</span></li>')
        else:
            lis.append(f"<li>{esc(ln)}</li>")
    if not lis:
        return ""
    return '<ul class="members">' + "".join(lis) + "</ul>"


def render_package(pkg_slug: str, model: dict, docs: dict[str, str], missing: list[str]) -> str:
    alias = model["package"].split("/")[-1]
    out = [f'<section class="api-pkg" id="pkg-{pkg_slug}">', "<header>"]
    out.append(f'<h2>{"moondl" if alias == "moondl" else "@" + esc(alias)}</h2>')
    out.append(f'<div class="imp">import {{ "{esc(model["package"])}" }}</div>')
    if model["imports"]:
        out.append(f'<div class="imp imports">imports: {esc(", ".join(model["imports"]))}</div>')
    out.append("</header>")

    if model["types"]:
        out.append('<div class="api-cat"><h3>Types</h3></div>')
        for tname in sorted(model["types"]):
            t = model["types"][tname]
            doc = doc_of(t, docs)
            if not doc:
                missing.append(f"{model['package']}::{tname}")
            out.append(f'<section class="api-type" id="type-{pkg_slug}-{slug(tname)}">')
            out.append(f'<div class="type-head"><h3>{esc(tname)}</h3><span class="kind">{esc(t["kind"])}</span></div>')
            out.append(f'<div class="sig">{kw_html(t["first"].strip())}</div>')
            if doc:
                out.append(f'<div class="doc">{md_to_html(doc)}</div>')
            out.append(render_members(t["body"]))
            for m in t.get("methods", []):
                mdoc = doc_of(m, docs)
                if not mdoc:
                    missing.append(f"{model['package']}::{m['name']}")
                out.append('<div class="method-list"><div class="mlabel">Methods</div>')
                out.append(render_item(m, docs, f'm-{pkg_slug}-{slug(m["name"])}'))
                out.append("</div>")
            impls = [im for im in model["impls"] if re.search(rf"\bfor\s+{re.escape(tname)}\b", im["text"])]
            if impls:
                out.append('<div class="impl-list">' + "".join(f"<span>{kw_html(im['text'])}</span>" for im in impls) + "</div>")
            out.append("</section>")

    if model["errors"]:
        out.append('<div class="api-cat"><h3>Errors</h3></div>')
        for ename in sorted(model["errors"]):
            e = model["errors"][ename]
            doc = doc_of(e, docs)
            if not doc:
                missing.append(f"{model['package']}::{ename}")
            out.append(f'<section class="api-type" id="err-{pkg_slug}-{slug(ename)}">')
            out.append(f'<div class="type-head"><h3>{esc(ename)}</h3><span class="kind">suberror</span></div>')
            out.append(f'<div class="sig">{kw_html(e["first"].strip())}</div>')
            if doc:
                out.append(f'<div class="doc">{md_to_html(doc)}</div>')
            out.append(render_members(e["body"]))
            for m in e.get("methods", []):
                out.append('<div class="method-list"><div class="mlabel">Methods</div>')
                out.append(render_item(m, docs, f'm-{pkg_slug}-{slug(m["name"])}'))
                out.append("</div>")
            out.append("</section>")

    if model["functions"]:
        out.append(f'<div class="api-cat" id="fn-{pkg_slug}"><h3>Functions</h3></div>')
        for f in model["functions"]:
            if not doc_of(f, docs):
                missing.append(f"{model['package']}::{f['name']}")
            out.append(render_item(f, docs, f'fn-{pkg_slug}-{slug(f["name"])}'))

    if model["traits"]:
        out.append('<div class="api-cat" id="traits-' + pkg_slug + '"><h3>Traits</h3></div>')
        for tr in model["traits"]:
            doc = doc_of(tr, docs)
            if not doc:
                missing.append(f"{model['package']}::{tr['name']}")
            out.append(f'<section class="api-type" id="trait-{pkg_slug}-{slug(tr["name"])}">')
            out.append(f'<div class="type-head"><h3>{esc(tr["name"])}</h3><span class="kind">trait</span></div>')
            out.append(f'<div class="sig">{kw_html(tr["first"].strip())}</div>')
            if doc:
                out.append(f'<div class="doc">{md_to_html(doc)}</div>')
            if tr["body"]:
                sigs = "".join(f"<div>{kw_html(ln.strip())}</div>" for ln in tr["body"] if ln.strip() and not ln.strip().startswith("//"))
                out.append(f'<div class="trait-sigs">{sigs}</div>')
            out.append("</section>")

    if model["usings"]:
        out.append(f'<div class="api-cat" id="using-{pkg_slug}"><h3>Re-exports</h3></div>')
        out.append('<div class="reexports">' + "<br>".join(kw_html(u["text"]) for u in model["usings"]) + "</div>")

    out.append("</section>")
    return "\n".join(out)


def render_sidebar(packages: list[tuple[str, dict]]) -> str:
    out = ['<nav class="api-nav" aria-label="API contents">']
    for pkg_slug, model in packages:
        alias = model["package"].split("/")[-1]
        out.append('<div class="group">')
        out.append(f'<a class="pkg" href="#pkg-{pkg_slug}">{"moondl" if alias == "moondl" else "@" + esc(alias)}</a>')
        for tname in sorted(model["types"]):
            out.append(f'<a href="#type-{pkg_slug}-{slug(tname)}">{esc(tname)}</a>')
        for ename in sorted(model["errors"]):
            out.append(f'<a href="#err-{pkg_slug}-{slug(ename)}">{esc(ename)}</a>')
        for tr in model["traits"]:
            out.append(f'<a href="#trait-{pkg_slug}-{slug(tr["name"])}">{esc(tr["name"])}</a>')
        if model["functions"]:
            out.append(f'<a href="#fn-{pkg_slug}">Functions</a>')
        if model["usings"]:
            out.append(f'<a href="#using-{pkg_slug}">Re-exports</a>')
        out.append("</div>")
    out.append("</nav>")
    return "\n".join(out)


def page_shell(body: str, sidebar: str, package_count: int) -> str:
    header = f"""<header class="site-header wrap">
  <a class="brand" href="index.html" aria-label="moondl home">
    {BRAND_SVG}
    <span class="word">moondl</span>
  </a>
  <nav class="mainnav" aria-label="Primary">
    <a href="index.html">Overview</a>
    <a href="guide.html">Guide</a>
    <a href="api.html" aria-current="page">API</a>
    <a href="showcase.html">Workbench</a>
    <a href="https://github.com/moonbitstack/moondl" target="_blank" rel="noopener">GitHub ↗</a>
  </nav>
  <div class="tools">
    <button class="tool theme-btn" id="theme-btn" type="button" aria-label="Toggle light and dark theme" aria-pressed="false"><span class="theme-dot"></span><span id="theme-name">Light</span></button>
  </div>
</header>"""
    footer = """<footer class="site-footer wrap">
  <span><b>moondl</b> — moonbitstack</span>
  <span class="f-links">
    <a href="index.html">Home</a>
    <a href="guide.html">Guide</a>
    <a href="api.html">API</a>
    <a href="showcase.html">Workbench</a>
    <a href="https://github.com/moonbitstack/moondl" target="_blank" rel="noopener">GitHub ↗</a>
    <a href="https://mooncakes.io/docs/moonbitstack/moondl" target="_blank" rel="noopener">mooncakes ↗</a>
  </span>
  <span>Apache-2.0 · Instrument Sans · IBM Plex Mono</span>
</footer>"""
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>API reference — moondl</title>
<meta name="description" content="Every public type, function, method and trait in moondl, grouped by package and generated from pkg.generated.mbti and the source documentation comments.">
<link rel="icon" href="{FAVICON}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<link rel="stylesheet" href="assets/site.css">
<script src="assets/site.js" defer></script>
</head>
<body>
<a class="skip" href="#main">Skip to content</a>
{header}
<main id="main">
  <section class="api-hero wrap">
    <span class="tag">API reference · {package_count} packages</span>
    <h1>Every public <b>item.</b></h1>
    <p class="lede">Generated from each package's <code>pkg.generated.mbti</code> and the source's own <code>///</code> documentation comments. Grouped by package: types with their methods, errors, functions, traits and re-exports.</p>
  </section>
  <section class="wrap api-layout">
    {sidebar}
    <div class="api-body">
      <div class="api-search-row">
        <input class="api-search" id="api-search" type="search" placeholder="Filter types, functions and traits…" aria-label="Filter the API reference" autocomplete="off">
        <kbd class="api-kbd" aria-hidden="true">/</kbd>
      </div>
      <p class="api-empty" id="api-empty" hidden>No public item matches that filter.</p>
{body}
    </div>
  </section>
</main>
{footer}
<script>
(function () {{
  var input = document.getElementById("api-search");
  if (!input) return;
  var entries = Array.prototype.slice.call(document.querySelectorAll(".api-type, .api-item, .api-pkg .reexports"));
  function apply() {{
    var q = input.value.trim().toLowerCase();
    for (var i = 0; i < entries.length; i++) {{
      var el = entries[i];
      if (!q) {{ el.style.display = ""; continue; }}
      el.style.display = el.textContent.toLowerCase().indexOf(q) >= 0 ? "" : "none";
    }}
    var pkgs = document.querySelectorAll(".api-pkg");
    var shown = 0;
    for (var j = 0; j < pkgs.length; j++) {{
      var visible = pkgs[j].querySelectorAll(".api-type:not([style*='none']), .api-item:not([style*='none'])").length;
      pkgs[j].style.display = visible || !q ? "" : "none";
      if (visible) shown++;
    }}
    var empty = document.getElementById("api-empty");
    if (empty) empty.hidden = !(q && shown === 0);
  }}
  input.addEventListener("input", apply);
  document.addEventListener("keydown", function (e) {{
    if (e.key === "/" && document.activeElement !== input && !e.ctrlKey && !e.metaKey && !e.altKey) {{
      var t = e.target;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
      e.preventDefault();
      input.focus();
    }} else if (e.key === "Escape" && document.activeElement === input) {{
      input.value = "";
      apply();
      input.blur();
    }}
  }});
}})();
</script>
</body>
</html>
"""


def main() -> int:
    docs: dict[str, str] = {}
    pkg_mbtis = [SRC / "pkg.generated.mbti"] + sorted(
        p for p in SRC.glob("*/pkg.generated.mbti") if "examples" not in p.parts
    )
    sources_by_pkg: dict[Path, list[Path]] = {}
    for mbti in pkg_mbtis:
        pkg_dir = mbti.parent
        sources_by_pkg[pkg_dir] = sorted(
            p for p in pkg_dir.glob("*.mbt") if not p.name.endswith("_test.mbt") and not p.name.endswith("_wbtest.mbt")
        )

    packages: list[tuple[str, dict]] = []
    missing: list[str] = []
    for mbti in pkg_mbtis:
        model = build_package(mbti, sources_by_pkg[mbti.parent], docs)
        rel = mbti.parent.relative_to(SRC)
        slug_ = "moondl" if str(rel) == "." else rel.as_posix().replace("/", "-")
        packages.append((slug_, model))

    body = "\n".join(render_package(slug_, model, docs, missing) for slug_, model in packages)
    if missing:
        print("missing documentation for:", file=sys.stderr)
        for m in missing:
            print("  " + m, file=sys.stderr)
        return 1
    sidebar = render_sidebar(packages)
    html_out = page_shell(body, sidebar, len(packages))
    OUT.write_text(html_out, encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(packages)} packages)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
