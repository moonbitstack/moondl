#!/usr/bin/env python3
"""Static checks for the moondl documentation site.

Covers the site baseline that can be verified without a browser: required pages
and assets, pure-English content, light/dark theme controls, custom scrollbar
and typography rules, GitHub links on every page, generated API completeness,
workflow shape and the workbench engine bundle wiring.

Usage: python3 scripts/check_site.py
"""

from __future__ import annotations

import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
SRC = ROOT / "src"
PAGES = ["index.html", "guide.html", "api.html", "showcase.html"]
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
CJK = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")
errors: list[str] = []
checks = 0


def check(cond: bool, msg: str) -> None:
    global checks
    checks += 1
    if not cond:
        errors.append(msg)


class Balance(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, int]] = []
        self.problems: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag not in VOID:
            self.stack.append((tag, self.getpos()[0]))

    def handle_startendtag(self, tag: str, attrs) -> None:
        pass

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID:
            return
        if not self.stack:
            self.problems.append(f"unexpected closing </{tag}> at line {self.getpos()[0]}")
            return
        open_tag, line = self.stack.pop()
        if open_tag != tag:
            self.problems.append(f"mismatched </{tag}> at line {self.getpos()[0]} (expected </{open_tag}> for line {line})")

    def finish(self) -> list[str]:
        for tag, line in self.stack:
            self.problems.append(f"unclosed <{tag}> opened at line {line}")
        return self.problems


def strip_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)


def check_pages() -> None:
    for page in PAGES:
        path = DOCS / page
        check(path.is_file(), f"missing page: docs/{page}")
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        code = strip_tags(text)

        check('<html lang="en"' in text, f"{page}: <html lang=\"en\"> missing")
        check("<meta charset=\"utf-8\">" in text, f"{page}: charset meta missing")
        check('name="viewport"' in text, f"{page}: viewport meta missing")
        check("<main id=\"main\">" in text, f"{page}: missing <main id=\"main\">")
        check('class="skip"' in text, f"{page}: skip link missing")
        check('class="site-header' in text and 'class="header-inner wrap"' in text, f"{page}: sticky header wrapper missing")
        check('class="site-footer' in text, f"{page}: footer missing")
        check(text.count("https://github.com/moonbitstack/moondl") >= 2, f"{page}: GitHub link must be in header and footer")
        for href in ("index.html", "guide.html", "api.html", "showcase.html"):
            check(f'href="{href}"' in text, f"{page}: navigation link to {href} missing")
        check('rel="icon"' in text and "data:image/svg+xml" in text, f"{page}: favicon data URI missing")
        check('<meta name="theme-color" content="#f8faff">' in text, f"{page}: theme-color meta missing")
        icon = re.search(r'<link rel="icon" href="([^"]+)"', text)
        if icon:
            href = icon.group(1)
            check("xmlns=" in href and ("'" in href), f"{page}: favicon must carry xmlns and single-quoted attributes")
        check('id="theme-btn"' in text, f"{page}: theme toggle missing")
        # The initial theme must resolve in the head before the stylesheets, so the
        # first paint matches the stored or system scheme instead of flashing light.
        head = text[: text.index("</head>")]
        pre = head.find("Resolve the initial theme before first paint")
        css_at = head.find('href="assets/site.css"')
        check(
            pre != -1 and (css_at == -1 or pre < css_at),
            f"{page}: pre-paint theme script missing or placed after the stylesheet",
        )
        check(
            'sessionStorage.getItem("moondl.theme")' in head
            and 'matchMedia("(prefers-color-scheme: dark)")' in head,
            f"{page}: pre-paint theme script must read sessionStorage and prefers-color-scheme",
        )
        check("<script src=\"assets/site.js\"" in text, f"{page}: site.js not loaded")
        check('href="assets/site.css"' in text, f"{page}: site.css not linked")
        check("fonts.googleapis.com" in text, f"{page}: Google Fonts link missing")
        # The font stylesheet must not block scripts or first paint when the CDN is
        # slow or unreachable; keep a noscript fallback for clients without JS.
        check(
            'rel="preload" as="style"' in head and "this.rel='stylesheet'" in head,
            f"{page}: font stylesheet must load without blocking",
        )
        check(
            '<noscript><link rel="stylesheet"' in head,
            f"{page}: noscript fallback for the font stylesheet missing",
        )

        # Pure English, one binary theme, no language or scheduling controls.
        check(not CJK.search(code), f"{page}: Chinese text found in a pure-English page")
        for banned in ("data-zh", "lang-btn", "scheduled", "timezone", "theme-menu", "Intl.DateTimeFormat"):
            check(banned not in text, f"{page}: removed i18n/scheduled marker '{banned}' is present")

        # Every local link and asset exists.
        for m in re.finditer(r'(?:href|src)="([^"]+)"', text):
            url = m.group(1)
            if url.startswith(("#", "http://", "https://", "data:", "mailto:")):
                continue
            target = (DOCS / url).resolve()
            check(target.exists(), f"{page}: broken local link {url}")

        # Balanced tags.
        parser = Balance()
        parser.feed(text)
        probs = parser.finish()
        check(not probs, f"{page}: unbalanced HTML: {probs[:3]}")

    index = (DOCS / "index.html").read_text(encoding="utf-8")
    check(index.count("<svg") >= 4, "index.html: expected several inline schematic figures")
    check('data-demo="compact"' in index, "index.html: compact live demo missing")
    check('class="caps"' in index and index.count('class="cap"') == 6, "index.html: expected six capability cards")
    check(index.count('class="cap-badge"') == 6, "index.html: expected six monospace micro-badges")
    check('class="colophon-strip"' in index, "index.html: colophon strip missing")
    check('class="stats"' not in index, "index.html: cloned 3-box stats band must stay removed")
    check(index.count('class="tag"><i>0') == 6, "index.html: expected six numbered section tags")
    check("data-draw" in index, "index.html: hero curve draw hook missing")
    check('class="fig-mobile"' in index and index.count('class="fig-mobile"') >= 3, "index.html: mobile schematics missing")
    check("moon add moonbitstack/moondl" in index, "index.html: install command missing")
    check("aria-selected" in index and "tabpanel" in index, "index.html: accessible view tabs missing")
    showcase = (DOCS / "showcase.html").read_text(encoding="utf-8")
    check('data-workbench="full"' in showcase, "showcase.html: full workbench missing")
    check(showcase.count("<svg") >= 2, "showcase.html: expected inline schematics")
    guide = (DOCS / "guide.html").read_text(encoding="utf-8")
    check(guide.count("<pre data-lang=\"mbt\"") >= 8, "guide.html: expected at least 8 compilable MoonBit snippets")
    check(guide.count('class="output"') >= 8, "guide.html: every guide snippet needs an output block")
    check(guide.count('class="out-label"') >= 8, "guide.html: every guide output needs its label")
    check(guide.count("<figure") >= 3, "guide.html: expected inline schematics")


def check_assets() -> None:
    css = (DOCS / "assets" / "site.css").read_text(encoding="utf-8")
    check("@supports selector(::-webkit-scrollbar)" in css, "site.css: missing webkit scrollbar support block")
    check("@supports not selector(::-webkit-scrollbar)" in css, "site.css: missing scrollbar fallback block")
    without_fallback = re.sub(r"@supports not selector\(::-webkit-scrollbar\)\s*\{.*?\n\}", "", css, flags=re.S)
    check("scrollbar-width" not in without_fallback, "site.css: scrollbar-width must only appear in the @supports not fallback")
    check("scrollbar-color" not in without_fallback, "site.css: scrollbar-color must only appear in the @supports not fallback")
    check("font-variant-ligatures: no-contextual" in css, "site.css: contextual ligatures must be disabled")
    check("-webkit-user-select: none" in css and "user-select: none" in css, "site.css: non-interactive area must be unselectable")
    check("-webkit-user-drag: none" in css, "site.css: images and links must not be draggable")
    check("@media (width <=" in css, "site.css: expected modern range media query")
    check("color-mix(" in css, "site.css: expected color-mix usage")
    check(":has(" in css, "site.css: expected :has() usage")
    check(".site-header {" in css and "position: sticky" in css and "backdrop-filter" in css, "site.css: sticky frosted header missing")
    check("--head-h" in css, "site.css: header height token missing")
    check(".mainnav a::after" in css, "site.css: nav underline treatment missing")
    check(".guide-toc a.on::before" in css, "site.css: guide toc active rail missing")
    check(".api-nav a.pkg.active" in css, "site.css: API active package style missing")
    check(".api-ledger" in css, "site.css: API two-column ledger layout missing")
    check(".colophon-strip" in css, "site.css: colophon strip style missing")
    check(".anchor" in css and ".api-item:target" in css, "site.css: API permalink styles missing")
    check(".read-bar" in css, "site.css: reading progress bar style missing")
    check("@media print" in css, "site.css: print fallback for reveals missing")
    check("html::-webkit-scrollbar" in css and "html.at-top::-webkit-scrollbar-thumb" in css, "site.css: custom page scrollbar missing")
    check("pre::-webkit-scrollbar" in css, "site.css: custom inner scrollbar missing")
    check(not CJK.search(css), "site.css: Chinese text found in pure-English asset")
    # No single-sided border combined with a border radius in one rule block.
    for m in re.finditer(r"\{([^{}]*)\}", css):
        body = m.group(1)
        if re.search(r"border-(left|top)\s*:", body) and "border-radius" in body:
            errors.append("site.css: single-sided border paired with border-radius: " + " ".join(body.split())[:80])
            break

    js = (DOCS / "assets" / "site.js").read_text(encoding="utf-8")
    check("matchMedia" in js and "prefers-color-scheme: dark" in js, "site.js: system theme detection missing")
    check("sessionStorage" in js, "site.js: manual theme choice must be kept in sessionStorage")
    check("localStorage" not in js, "site.js: localStorage must not be used")
    check("scheduled" not in js and "Intl.DateTimeFormat" not in js, "site.js: scheduled theme/timezone logic must be removed")
    check("dragstart" in js and "preventDefault" in js, "site.js: dragstart protection missing")
    check("closest(\"pre\")" in js and "ctrlKey" in js, "site.js: Ctrl+A handling missing")
    check("IntersectionObserver" in js and 'classList.add("reveal")' in js, "site.js: entrance reveal missing")
    check("data-draw" in js and "getTotalLength" in js, "site.js: hero curve draw-in missing")
    check('classList.toggle("active"' in js, "site.js: API package spy missing")
    check('classList.add("copied")' in js, "site.js: copy feedback class missing")
    check("read-bar" in js and 'classList.toggle("reading"' in js, "site.js: reading progress bar missing")
    check('meta[name="theme-color"]' in js, "site.js: theme-color meta sync missing")
    check(not CJK.search(js), "site.js: Chinese text found in pure-English asset")

    wb = (DOCS / "assets" / "workbench.js").read_text(encoding="utf-8")
    for needle in ("engine_catalog", "engine_run", "engine_compare", "../engine/moondl.js"):
        check(needle in wb, f"workbench.js: missing {needle} wiring to the compiled engine")
    check("Math.random" not in wb, "workbench.js: loss curves must come from the engine, not random data")
    check("loss-ring" in wb and "loss-guide" in wb, "workbench.js: chart tip ring and idle guide missing")
    check("dot-hot" in wb, "workbench.js: schematic endpoint dots missing")
    check(not CJK.search(wb), "workbench.js: Chinese text found in pure-English asset")

    logo = (DOCS / "assets" / "logo.svg").read_text(encoding="utf-8")
    check('xmlns="http://www.w3.org/2000/svg"' in logo, "logo.svg: xmlns missing")
    check("viewBox=" in logo, "logo.svg: viewBox missing")
    check(logo.count("<path") == 2 and 'class="mark"' in logo and 'class="core"' in logo, "logo.svg: expected the form path and the nucleus path")
    check(
        'M65.478168 65.460377' in logo
        and 'M908.517498 114.662981' in logo
        and 'M511.946243 407.795957a104.132496' in logo,
        "logo.svg: geometry must keep the supplied subpaths (rebased to absolute starts only)",
    )
    check('viewBox="0 0 1024 1024"' in logo and "transform=" not in logo, "logo.svg: keep the supplied 1024 viewBox without transforms")
    check("fill: #131313" in logo and "fill: #2b4ed6" in logo, "logo.svg: expected ink form with a signal nucleus")
    check("fill: #ebebe6" in logo and "fill: #8aa0ff" in logo, "logo.svg: expected the light-on-dark swap")
    check("<rect" not in logo, "logo.svg: must not use a box container")
    check(len(logo.encode("utf-8")) < 4096, "logo.svg: logo should stay lightweight")
    check("prefers-color-scheme: dark" in logo, "logo.svg: should adapt to dark theme")


def check_api() -> None:
    api = (DOCS / "api.html").read_text(encoding="utf-8")
    mbtis = [SRC / "pkg.generated.mbti"] + sorted(p for p in SRC.glob("*/pkg.generated.mbti") if "examples" not in p.parts)
    missing: list[str] = []
    packages: list[str] = []
    for mbti in mbtis:
        text = mbti.read_text(encoding="utf-8")
        p = re.search(r'^package\s+"([^"]+)"', text, re.M)
        if p:
            packages.append(p.group(1))
        for line in text.split("\n"):
            if not line.startswith("pub ") or line.startswith(("pub impl", "pub using")):
                continue
            m = re.match(r"^pub(?:\(all\))?\s+(fn|struct|enum|suberror|trait|typealias)(?:\[[^\]]*\])?\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)", line)
            if not m:
                continue
            name = m.group(2)
            if name not in api:
                missing.append(f"{mbti.relative_to(SRC)}: {name}")
    for pkg in packages:
        check(pkg in api, f"api.html: package {pkg} missing")
    check(not missing, f"api.html: missing public items: {missing[:5]}")
    check("Every public <b>item.</b>" in api or "Every public item." in api, "api.html: generated header missing")
    check("data-theme" in api and 'id="theme-btn"' in api, "api.html: theme toggle missing")
    check("<html lang=\"en\"" in api, "api.html: lang attribute missing")
    check(not CJK.search(strip_tags(api)), "api.html: Chinese text found")
    check("https://github.com/moonbitstack/moondl" in api, "api.html: GitHub link missing")
    check(api.count('class="anchor"') > 300, "api.html: permalink anchors missing")
    check('class="params"' not in api, "api.html: duplicate parameter chips should be gone")


def check_repo() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for url in (
        "https://moonbitstack.github.io/moondl/",
        "https://moonbitstack.github.io/moondl/guide.html",
        "https://moonbitstack.github.io/moondl/api.html",
        "https://mooncakes.io/docs/moonbitstack/moondl",
    ):
        check(url in readme, f"README.md: missing entry link {url}")
    check("docs/assets/logo.svg" in readme, "README.md: logo not linked")
    check(not CJK.search(readme), "README.md: Chinese text found")

    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    check("docs/engine/" in gitignore, ".gitignore: docs/engine/ must be ignored")
    moonignore = (ROOT / ".moonignore").read_text(encoding="utf-8")
    check("src/examples/" in moonignore, ".moonignore: src/examples/ must be ignored")

    docs_yml = (ROOT / ".github" / "workflows" / "docs.yml").read_text(encoding="utf-8")
    for needle in (
        "name: Docs",
        "ubuntu-26.04",
        "actions/configure-pages@v6",
        "actions/upload-pages-artifact@v5",
        "actions/deploy-pages@v5",
        "moon build --target js --release src/examples/browser",
        "docs/engine/moondl.js",
        "python3 scripts/gen_api.py",
        "git diff --exit-code docs/api.html",
        "python3 scripts/check_site.py",
        "python3 scripts/check_snippets.py",
    ):
        check(needle in docs_yml, f"docs.yml: missing {needle}")
    check("gh-pages" not in docs_yml, "docs.yml: must not use gh-pages")
    check("branches:" in docs_yml and "master" in docs_yml, "docs.yml: must deploy from master")

    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for needle in (
        "python3 scripts/check_snippets.py",
        "python3 scripts/gen_api.py",
        "git diff --exit-code docs/api.html",
        "python3 scripts/check_site.py",
        "moon build --target js --release src/examples/browser",
    ):
        check(needle in ci, f"ci.yml: missing {needle}")

    skill = (ROOT / "docs" / "skills" / "moondl" / "SKILL.md").read_text(encoding="utf-8")
    check(not CJK.search(skill), "SKILL.md: Chinese text found")
    check("name: moondl" in skill, "SKILL.md: name frontmatter missing")

    moonmod = (ROOT / "moon.mod").read_text(encoding="utf-8")
    check("supported_targets" not in moonmod, "moon.mod: supported_targets must not be set at module level")


def main() -> int:
    check_pages()
    check_assets()
    check_api()
    check_repo()
    if errors:
        print(f"check_site: {len(errors)} problem(s) found ({checks} checks):", file=sys.stderr)
        for e in errors:
            print("  - " + e, file=sys.stderr)
        return 1
    print(f"check_site: all {checks} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
