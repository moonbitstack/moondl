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
    "data:image/svg+xml,%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%201024%201024'%3E%3Cstyle%3E%40media%20(prefers-color-scheme:dark)%7B.m%7Bfill:%23ebebe6%7D.c%7Bfill:%238aa0ff%7D%7D%3C/style%3E%3Cpath%20class='m'%20fill='%23131313'%20d='M65.478168%2065.460377c79.92169-79.92169%20218.331133-84.000213%20368.368703-26.640564-25.078576%2015.359543-49.63649%2030.545532-74.194403%2047.900948l-5.119848-0.954547C253.003437%2057.043%20164.924701%2064.245498%20114.680772%20114.40265S57.321122%20252.725315%2086.044336%20354.254498a604.315583%20604.315583%200%200%200%2030.719086%2085.041539A1081.936631%201081.936631%200%200%201%20261.24726%20261.229469%201028.481949%201028.481949%200%200%201%20496.933808%2082.90257c5.119848-3.037198%2010.239695-5.119848%2015.359543-8.157046C690.62025-18.539836%20864.781849-27.738207%20958.06721%2065.460377s84.000213%20267.533737-9.19837%20446.815184c93.198584%20178.326899%20103.525056%20352.488498%209.19837%20445.773858s-267.44696%2084.000213-446.120967-9.19837c-179.281447%2093.198584-352.488498%20103.525056-446.815184%209.19837-79.574582-79.92169-83.653105-218.244356-26.293455-368.021595%2015.359543%2024.557914%2030.805863%2049.115827%2048.161279%2073.760518l-0.954547%205.119848c-28.723213%20101.442406-21.520716%20189.607919%2028.636436%20239.765071s138.322665%2057.446427%20239.851848%2028.723213a511.984771%20511.984771%200%200%200%2085.041539-30.719086l10.239695-4.1653%209.19837-4.078522%209.545479-4.685963%208.243823-4.078522%209.19837-5.119848%209.198371-5.119848%209.285147-4.078523%208.157046-5.119847a954.547877%20954.547877%200%200%200%20200.541831-157.066515A993.857895%20993.857895%200%200%200%20827.90159%20577.879033a715.910908%20715.910908%200%200%201%2031.760412%2073.760518%201077.163891%201077.163891%200%200%201-97.277107%20110.727554A1008.176113%201008.176113%200%200%201%20584.057996%20906.850942a506.431038%20506.431038%200%200%200%2085.041538%2030.719087c101.442406%2028.723213%20189.607919%2021.520716%20239.765072-28.723214s57.446427-138.322665%2028.723213-239.765071a506.431038%20506.431038%200%200%200-30.719086-85.041538l-1.041325-3.123975-4.078523-9.198371-3.123975-6.161172-3.037197-6.161173-5.119848-10.239695-4.1653-8.157046-3.037198-5.119848-5.119847-9.285147-4.078523-8.157046-4.078523-6.161172a935.630474%20935.630474%200%200%200-156.806183-201.843488A963.833025%20963.833025%200%200%200%20511.946243%20153.62589%201025.705083%201025.705083%200%200%200%20153.643681%20511.928452a987.349614%20987.349614%200%200%200%20156.806183%20201.236048A960.188388%20960.188388%200%200%200%20445.735331%20827.8838a563.530356%20563.530356%200%200%201-73.847295%2031.760411A1067.358081%201067.358081%200%200%201%20261.24726%20762.367105%201052.692755%201052.692755%200%200%201%20116.763422%20584.040206l-3.123975-4.078523-0.867771-2.08265-3.210752-5.206625-3.037198-4.078523-1.041325-2.08265-4.078522-7.202497-5.119848-8.157046-2.08265-4.078522-3.037198-5.119848-2.08265-3.123975-2.342981-3.991746-1.995873-5.119847-2.08265-3.123975-3.037197-4.078523-3.123975-6.161173-1.735542-4.425631C-18.522046%20332.994114-27.720416%20159.787063%2065.478168%2065.460377z%20M908.517498%20114.662981c-50.157152-50.157152-138.322665-57.35965-239.765072-28.636436a596.592423%20596.592423%200%200%200-85.041538%2030.719086A1008.176113%201008.176113%200%200%201%20762.384895%20261.229469a1081.936631%201081.936631%200%200%201%20144.483838%20178.326899%20511.984771%20511.984771%200%200%200%2030.719086-85.041538c28.723213-101.529183%2021.520716-189.607919-28.723213-239.851849z'/%3E%3Cpath%20class='c'%20fill='%232b4ed6'%20d='M511.946243%20407.795957a104.132496%20104.132496%200%201%201-104.132496%20104.132495%20104.132496%20104.132496%200%200%201%20104.132496-104.132495z'/%3E%3C/svg%3E"
)


BRAND_SVG = (
    '<svg viewBox="0 0 1024 1024" fill="none" aria-hidden="true">'
    '<path d="M65.478168 65.460377c79.92169-79.92169 218.331133-84.000213 368.368703-26.640564-25.078576 15.359543-49.63649 30.545532-74.194403 47.900948l-5.119848-0.954547C253.003437 57.043 164.924701 64.245498 114.680772 114.40265S57.321122 252.725315 86.044336 354.254498a604.315583 604.315583 0 0 0 30.719086 85.041539A1081.936631 1081.936631 0 0 1 261.24726 261.229469 1028.481949 1028.481949 0 0 1 496.933808 82.90257c5.119848-3.037198 10.239695-5.119848 15.359543-8.157046C690.62025-18.539836 864.781849-27.738207 958.06721 65.460377s84.000213 267.533737-9.19837 446.815184c93.198584 178.326899 103.525056 352.488498 9.19837 445.773858s-267.44696 84.000213-446.120967-9.19837c-179.281447 93.198584-352.488498 103.525056-446.815184 9.19837-79.574582-79.92169-83.653105-218.244356-26.293455-368.021595 15.359543 24.557914 30.805863 49.115827 48.161279 73.760518l-0.954547 5.119848c-28.723213 101.442406-21.520716 189.607919 28.636436 239.765071s138.322665 57.446427 239.851848 28.723213a511.984771 511.984771 0 0 0 85.041539-30.719086l10.239695-4.1653 9.19837-4.078522 9.545479-4.685963 8.243823-4.078522 9.19837-5.119848 9.198371-5.119848 9.285147-4.078523 8.157046-5.119847a954.547877 954.547877 0 0 0 200.541831-157.066515A993.857895 993.857895 0 0 0 827.90159 577.879033a715.910908 715.910908 0 0 1 31.760412 73.760518 1077.163891 1077.163891 0 0 1-97.277107 110.727554A1008.176113 1008.176113 0 0 1 584.057996 906.850942a506.431038 506.431038 0 0 0 85.041538 30.719087c101.442406 28.723213 189.607919 21.520716 239.765072-28.723214s57.446427-138.322665 28.723213-239.765071a506.431038 506.431038 0 0 0-30.719086-85.041538l-1.041325-3.123975-4.078523-9.198371-3.123975-6.161172-3.037197-6.161173-5.119848-10.239695-4.1653-8.157046-3.037198-5.119848-5.119847-9.285147-4.078523-8.157046-4.078523-6.161172a935.630474 935.630474 0 0 0-156.806183-201.843488A963.833025 963.833025 0 0 0 511.946243 153.62589 1025.705083 1025.705083 0 0 0 153.643681 511.928452a987.349614 987.349614 0 0 0 156.806183 201.236048A960.188388 960.188388 0 0 0 445.735331 827.8838a563.530356 563.530356 0 0 1-73.847295 31.760411A1067.358081 1067.358081 0 0 1 261.24726 762.367105 1052.692755 1052.692755 0 0 1 116.763422 584.040206l-3.123975-4.078523-0.867771-2.08265-3.210752-5.206625-3.037198-4.078523-1.041325-2.08265-4.078522-7.202497-5.119848-8.157046-2.08265-4.078522-3.037198-5.119848-2.08265-3.123975-2.342981-3.991746-1.995873-5.119847-2.08265-3.123975-3.037197-4.078523-3.123975-6.161173-1.735542-4.425631C-18.522046 332.994114-27.720416 159.787063 65.478168 65.460377z M908.517498 114.662981c-50.157152-50.157152-138.322665-57.35965-239.765072-28.636436a596.592423 596.592423 0 0 0-85.041538 30.719086A1008.176113 1008.176113 0 0 1 762.384895 261.229469a1081.936631 1081.936631 0 0 1 144.483838 178.326899 511.984771 511.984771 0 0 0 30.719086-85.041538c28.723213-101.529183 21.520716-189.607919-28.723213-239.851849z" fill="currentColor"/>'
    '<path d="M511.946243 407.795957a104.132496 104.132496 0 1 1-104.132496 104.132495 104.132496 104.132496 0 0 1 104.132496-104.132495z" fill="var(--accent)"/>'
    '</svg>'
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


def render_item(item: dict, docs: dict[str, str], anchor: str, label: str | None = None) -> str:
    sig = item["first"].strip()
    doc = doc_of(item, docs)
    if not doc and item["name"].split("::")[-1] in DERIVED:
        doc = DERIVED[item["name"].split("::")[-1]]
    doc_html = f'<div class="doc">{md_to_html(doc)}</div>' if doc else ""
    name_attr = html.escape(item["name"], quote=True)
    return (
        f'<article class="api-item" id="{anchor}">\n'
        f'<div class="api-ledger-sig"><div class="sig">{kw_html(sig)}<a class="anchor" href="#{anchor}" aria-label="Link to {name_attr}">#</a></div></div>\n'
        f'<div class="api-ledger-desc">{doc_html}</div>\n'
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
            out.append('<div class="api-ledger">')
            out.append('<div class="api-ledger-sig">')
            out.append(
                f'<div class="type-head"><h3>{esc(tname)}</h3><span class="kind">{esc(t["kind"])}</span>'
                f'<a class="anchor" href="#type-{pkg_slug}-{slug(tname)}" aria-label="Link to {esc(tname)}">#</a></div>'
            )
            out.append(f'<div class="sig">{kw_html(t["first"].strip())}</div>')
            out.append(render_members(t["body"]))
            out.append("</div>")
            out.append('<div class="api-ledger-desc">')
            if doc:
                out.append(f'<div class="doc">{md_to_html(doc)}</div>')
            impls = [im for im in model["impls"] if re.search(rf"\bfor\s+{re.escape(tname)}\b", im["text"])]
            if impls:
                out.append('<div class="impl-list">' + "".join(f"<span>{kw_html(im['text'])}</span>" for im in impls) + "</div>")
            out.append("</div>")
            out.append("</div>")
            for m in t.get("methods", []):
                mdoc = doc_of(m, docs)
                if not mdoc:
                    missing.append(f"{model['package']}::{m['name']}")
                out.append('<div class="method-list"><div class="mlabel">Methods</div>')
                out.append(render_item(m, docs, f'm-{pkg_slug}-{slug(m["name"])}'))
                out.append("</div>")
            out.append("</section>")

    if model["errors"]:
        out.append('<div class="api-cat"><h3>Errors</h3></div>')
        for ename in sorted(model["errors"]):
            e = model["errors"][ename]
            doc = doc_of(e, docs)
            if not doc:
                missing.append(f"{model['package']}::{ename}")
            out.append(f'<section class="api-type" id="err-{pkg_slug}-{slug(ename)}">')
            out.append('<div class="api-ledger">')
            out.append('<div class="api-ledger-sig">')
            out.append(
                f'<div class="type-head"><h3>{esc(ename)}</h3><span class="kind">suberror</span>'
                f'<a class="anchor" href="#err-{pkg_slug}-{slug(ename)}" aria-label="Link to {esc(ename)}">#</a></div>'
            )
            out.append(f'<div class="sig">{kw_html(e["first"].strip())}</div>')
            out.append(render_members(e["body"]))
            out.append("</div>")
            out.append('<div class="api-ledger-desc">')
            if doc:
                out.append(f'<div class="doc">{md_to_html(doc)}</div>')
            out.append("</div>")
            out.append("</div>")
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
            out.append('<div class="api-ledger">')
            out.append('<div class="api-ledger-sig">')
            out.append(
                f'<div class="type-head"><h3>{esc(tr["name"])}</h3><span class="kind">trait</span>'
                f'<a class="anchor" href="#trait-{pkg_slug}-{slug(tr["name"])}" aria-label="Link to {esc(tr["name"])}">#</a></div>'
            )
            out.append(f'<div class="sig">{kw_html(tr["first"].strip())}</div>')
            if tr["body"]:
                sigs = "".join(f"<div>{kw_html(ln.strip())}</div>" for ln in tr["body"] if ln.strip() and not ln.strip().startswith("//"))
                out.append(f'<div class="trait-sigs">{sigs}</div>')
            out.append("</div>")
            out.append('<div class="api-ledger-desc">')
            if doc:
                out.append(f'<div class="doc">{md_to_html(doc)}</div>')
            out.append("</div>")
            out.append("</div>")
            out.append("</section>")

    if model["usings"]:
        out.append(f'<div class="api-cat" id="using-{pkg_slug}"><h3>Re-exports</h3></div>')
        out.append('<div class="reexports">' + "<br>".join(kw_html(u["text"]) for u in model["usings"]) + "</div>")

    out.append("</section>")
    return "\n".join(out)


def render_sidebar(packages: list[tuple[str, dict]]) -> str:
    out = ['<nav class="api-nav" aria-label="Packages">']
    for pkg_slug, model in packages:
        alias = model["package"].split("/")[-1]
        label = "moondl" if alias == "moondl" else "@" + esc(alias)
        out.append(f'<a class="pkg" href="#pkg-{pkg_slug}">{label}</a>')
    out.append("</nav>")
    return "\n".join(out)


def page_shell(body: str, sidebar: str, package_count: int) -> str:
    header = f"""<header class="site-header">
  <div class="header-inner wrap">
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
    <button class="tool lang-btn" id="lang-btn" type="button" aria-label="Switch language">中文</button>
    <button class="tool theme-btn" id="theme-btn" type="button" aria-label="Cycle theme mode" aria-pressed="false"><span class="theme-dot"></span><span id="theme-name">System</span></button>
  </div>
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
<meta name="theme-color" content="#f8faff">
<script>
/* Resolve the initial theme before first paint: stored choice, else the system
   scheme. site.js keeps the toggle and label in sync afterwards. */
(function () {{
  try {{
    var stored = sessionStorage.getItem("moondl.theme");
    var dark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    var hr = new Date().getHours();
    var resolved =
      stored === "light" || stored === "dark"
        ? stored
        : stored === "scheduled"
          ? hr >= 7 && hr < 19 ? "light" : "dark"
          : dark ? "dark" : "light";
    document.documentElement.dataset.theme = resolved;
    document.documentElement.dataset.themeMode =
      stored === "light" || stored === "dark" || stored === "scheduled" ? stored : "system";
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {{
      meta.setAttribute(
        "content",
        document.documentElement.dataset.theme === "dark" ? "#0b0d12" : "#f8faff",
      );
    }}
  }} catch (e) {{}}
}})();
</script>
<title>API reference — moondl</title>
<meta name="description" content="Every public type, function, method and trait across all {package_count} packages in moondl.">
<link rel="icon" href="{FAVICON}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="preload" as="style" href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@300;400;500;600&amp;family=IBM+Plex+Mono:wght@400;500&amp;display=swap" onload="this.onload=null;this.rel='stylesheet'">
<noscript><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@300;400;500;600&amp;family=IBM+Plex+Mono:wght@400;500&amp;display=swap"></noscript>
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
    <p class="lede">Every public type, function, method and trait across all {package_count} packages. Grouped by package: types with their methods, errors, functions, traits and re-exports.</p>
  </section>
  <section class="wrap api-layout">
    <div class="api-controls">
      {sidebar}
      <div class="api-search-row">
        <input class="api-search" id="api-search" type="search" placeholder="Filter types, functions and traits…" aria-label="Filter the API reference" autocomplete="off">
        <kbd class="api-kbd" aria-hidden="true">/</kbd>
      </div>
    </div>
    <div class="api-body">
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
