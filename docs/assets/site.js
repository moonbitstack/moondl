/* moondl documentation site — shared behaviour:
   light/dark theme (follows the system until the reader picks one for the
   session), overlay scrollbar state, selection and drag protection, and copy
   buttons for code blocks. */
(function () {
  "use strict";

  var root = document.documentElement;
  var LS_THEME = "moondl.theme";
  var REDUCED =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function read(key) {
    try {
      return sessionStorage.getItem(key);
    } catch (_e) {
      return null;
    }
  }

  function store(key, value) {
    try {
      sessionStorage.setItem(key, value);
    } catch (_e) {
      /* storage can be unavailable in private modes; the page still works */
    }
  }

  // ---------------------------------------------------------------- selection
  document.addEventListener("dragstart", function (e) {
    var t = e.target;
    if (t && t.closest && t.closest("img, svg, canvas, a")) e.preventDefault();
  });

  document.addEventListener("keydown", function (e) {
    if (!(e.ctrlKey || e.metaKey)) return;
    if (e.key !== "a" && e.key !== "A") return;
    var t = e.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
    e.preventDefault();
    var sel = window.getSelection && window.getSelection();
    if (!sel) return;
    var node = sel.anchorNode;
    var el = node && (node.nodeType === 1 ? node : node.parentElement);
    var pre = el && el.closest ? el.closest("pre") : null;
    if (pre) {
      var range = document.createRange();
      range.selectNodeContents(pre);
      sel.removeAllRanges();
      sel.addRange(range);
    }
  });

  // ------------------------------------------------------------ scroll state
  var markTop = function () {
    root.classList.toggle("at-top", window.scrollY === 0);
  };
  window.addEventListener("scroll", markTop, { passive: true });
  markTop();

  // A hairline reading progress for the long-form documents (the guide and the
  // API reference). Landing pages stay clean.
  var readBar = document.createElement("div");
  readBar.className = "read-bar";
  readBar.setAttribute("aria-hidden", "true");
  document.body.appendChild(readBar);
  var longDoc = !!document.querySelector(".guide-layout, .api-layout");
  var progressQueued = false;
  var updateProgress = function () {
    var doc = document.documentElement;
    var max = doc.scrollHeight - window.innerHeight;
    var tall = longDoc && max > 0;
    root.classList.toggle("reading", tall);
    if (!tall) return;
    var ratio = Math.min(1, Math.max(0, window.scrollY / max));
    readBar.style.transform = "scaleX(" + ratio.toFixed(4) + ")";
  };
  window.addEventListener(
    "scroll",
    function () {
      if (progressQueued) return;
      progressQueued = true;
      window.requestAnimationFrame(function () {
        progressQueued = false;
        updateProgress();
      });
    },
    { passive: true },
  );
  window.addEventListener("resize", updateProgress);
  window.addEventListener("load", updateProgress);
  updateProgress();

  // -------------------------------------------------------------------- theme
  var mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  var THEME_MODES = ["system", "light", "dark", "scheduled"];
  var storedTheme = read(LS_THEME);
  var mode = THEME_MODES.indexOf(storedTheme) >= 0 ? storedTheme : "system";
  var themeBtn = document.getElementById("theme-btn");
  var themeName = document.getElementById("theme-name");

  // --------------------------------------------------------------------- i18n
  var LS_LANG = "moondl.lang";
  var storedLang = read(LS_LANG);
  var navLang = (navigator.language || "en").toLowerCase();
  var lang = storedLang === "zh" || storedLang === "en" ? storedLang : navLang.indexOf("zh") === 0 ? "zh" : "en";
  var langBtn = document.getElementById("lang-btn");

  var THEME_LABELS = {
    en: { system: "System", light: "Light", dark: "Dark", scheduled: "Scheduled" },
    zh: { system: "系统", light: "浅色", dark: "深色", scheduled: "定时" },
  };

  var I18N_MAP = [
    [".mainnav a[href='index.html']", "Overview", "概览"],
    [".mainnav a[href='guide.html']", "Guide", "指南"],
    [".mainnav a[href='api.html']", "API", "API"],
    [".mainnav a[href='showcase.html']", "Workbench", "工作台"],
    [".hero-tag", "Isomorphic deep learning in MoonBit", "MoonBit 同构深度学习框架"],
    [".skip", "Skip to content", "跳到正文"],
    [".api-hero .tag", "API reference · 20 packages", "API 参考 · 20 个包"],
    [".page-hero .tag", "Guide · a run through the whole library", "指南 · 全库上手路线"],
  ];

  function resolveTheme() {
    if (mode === "light" || mode === "dark") return mode;
    if (mode === "scheduled") {
      var hr = new Date().getHours();
      return hr >= 7 && hr < 19 ? "light" : "dark";
    }
    return mq && mq.matches ? "dark" : "light";
  }

  function applyTheme() {
    var resolved = resolveTheme();
    root.dataset.theme = resolved;
    root.dataset.themeMode = mode;
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", resolved === "dark" ? "#0b0d12" : "#f8faff");
    if (themeName) themeName.textContent = THEME_LABELS[lang][mode];
    if (themeBtn) {
      themeBtn.setAttribute(
        "aria-label",
        lang === "zh"
          ? "切换主题（当前：" + THEME_LABELS.zh[mode] + "）"
          : "Cycle theme (current: " + THEME_LABELS.en[mode] + ")",
      );
      themeBtn.setAttribute("aria-pressed", resolved === "dark" ? "true" : "false");
    }
  }

  function applyLang() {
    root.setAttribute("lang", lang);
    if (langBtn) {
      langBtn.textContent = lang === "zh" ? "EN" : "中文";
      langBtn.setAttribute("aria-label", lang === "zh" ? "Switch to English" : "切换到中文");
    }
    for (var i = 0; i < I18N_MAP.length; i++) {
      var row = I18N_MAP[i];
      var nodes = document.querySelectorAll(row[0]);
      for (var j = 0; j < nodes.length; j++) {
        if (nodes[j].textContent.trim() === row[1] || nodes[j].textContent.trim() === row[2]) {
          nodes[j].textContent = lang === "zh" ? row[2] : row[1];
        }
      }
    }
    var tagged = document.querySelectorAll("[data-zh]");
    for (var k = 0; k < tagged.length; k++) {
      var el = tagged[k];
      if (el.dataset.en === undefined) el.dataset.en = el.textContent;
      el.textContent = lang === "zh" ? el.dataset.zh : el.dataset.en;
    }
    applyTheme();
  }

  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var idx = THEME_MODES.indexOf(mode);
      mode = THEME_MODES[(idx + 1) % THEME_MODES.length];
      store(LS_THEME, mode);
      applyTheme();
    });
  }

  if (langBtn) {
    langBtn.addEventListener("click", function () {
      lang = lang === "zh" ? "en" : "zh";
      store(LS_LANG, lang);
      applyLang();
    });
  }

  if (mq) {
    var onScheme = function () {
      if (mode === "system") applyTheme();
    };
    if (mq.addEventListener) mq.addEventListener("change", onScheme);
    else if (mq.addListener) mq.addListener(onScheme);
  }

  window.setInterval(function () {
    if (mode === "scheduled") applyTheme();
  }, 60000);

  applyLang();

  // ---------------------------------------------------------- guide contents
  var tocLinks = document.querySelectorAll(".guide-toc a[href^='#']");
  if (tocLinks.length) {
    var sections = [];
    for (var t = 0; t < tocLinks.length; t++) {
      var target = document.getElementById(tocLinks[t].getAttribute("href").slice(1));
      if (target) sections.push({ link: tocLinks[t], el: target });
    }
    var markSection = function () {
      if (!sections.length) return;
      var current = sections[0];
      for (var s = 0; s < sections.length; s++) {
        if (sections[s].el.getBoundingClientRect().top <= 128) current = sections[s];
      }
      for (var u = 0; u < sections.length; u++) {
        var on = sections[u] === current;
        sections[u].link.classList.toggle("on", on);
        if (on) sections[u].link.setAttribute("aria-current", "location");
        else sections[u].link.removeAttribute("aria-current");
      }
    };
    window.addEventListener("scroll", markSection, { passive: true });
    markSection();
  }

  // ------------------------------------------------------------------- copy
  var copyBtns = document.querySelectorAll("[data-copy]");
  for (var c = 0; c < copyBtns.length; c++) {
    copyBtns[c].addEventListener("click", function () {
      var wrap = this.closest(".code-wrap");
      var pre = wrap && wrap.querySelector("pre");
      if (!pre) return;
      var btn = this;
      var text = pre.textContent || "";
      function done() {
        if (btn.dataset.enLabel === undefined) btn.dataset.enLabel = btn.textContent;
        btn.textContent = "Copied";
        btn.classList.add("copied");
        window.setTimeout(function () {
          btn.textContent = btn.dataset.enLabel;
          btn.classList.remove("copied");
        }, 1400);
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, done);
      } else {
        done();
      }
    });
  }

  // ------------------------------------------------------------ API contents
  var pkgLinks = Array.prototype.slice.call(document.querySelectorAll(".api-nav a.pkg"));
  if (pkgLinks.length) {
    var pkgTargets = [];
    pkgLinks.forEach(function (a) {
      var id = (a.getAttribute("href") || "").slice(1);
      var el = id ? document.getElementById(id) : null;
      if (el) pkgTargets.push({ link: a, el: el });
    });
    var markPackage = function () {
      if (!pkgTargets.length) return;
      var offset = 120;
      var current = null;
      for (var i = 0; i < pkgTargets.length; i++) {
        var el = pkgTargets[i].el;
        if (!el.getClientRects().length) continue;
        var top = el.getBoundingClientRect().top;
        if (top <= offset) current = pkgTargets[i];
        else if (!current) {
          current = pkgTargets[i];
          break;
        }
      }
      var nav = document.querySelector(".api-nav");
      var navHovered = false;
      try {
        navHovered = !!(nav && nav.matches(":hover"));
      } catch (_e) {
        navHovered = false;
      }
      for (var j = 0; j < pkgTargets.length; j++) {
        var on = pkgTargets[j] === current;
        pkgTargets[j].link.classList.toggle("active", on);
        if (on) {
          pkgTargets[j].link.setAttribute("aria-current", "true");
          // Keep the current package pill in view inside the horizontal bar,
          // unless the reader is scrolling the bar themselves.
          if (nav && !navHovered) {
            var nr = nav.getBoundingClientRect();
            var lr = pkgTargets[j].link.getBoundingClientRect();
            if (lr.left < nr.left + 12 || lr.right > nr.right - 12) {
              nav.scrollLeft += lr.left - nr.left - nr.width / 2 + lr.width / 2;
            }
          }
        } else {
          pkgTargets[j].link.removeAttribute("aria-current");
        }
      }
    };
    var pkgTick = false;
    window.addEventListener(
      "scroll",
      function () {
        if (pkgTick) return;
        pkgTick = true;
        window.requestAnimationFrame(function () {
          pkgTick = false;
          markPackage();
        });
      },
      { passive: true },
    );
    window.addEventListener("resize", markPackage);
    markPackage();
  }

  // ----------------------------------------------------------- entrance motion
  if (!REDUCED && "IntersectionObserver" in window) {
    var revealables = document.querySelectorAll(".section, .guide-section, .api-pkg");
    if (revealables.length) {
      var io = new IntersectionObserver(
        function (entries) {
          entries.forEach(function (entry) {
            if (entry.isIntersecting || entry.boundingClientRect.top < 0) {
              entry.target.classList.add("in");
              io.unobserve(entry.target);
            }
          });
        },
        { rootMargin: "0px 0px -6% 0px", threshold: 0.01 },
      );
      Array.prototype.forEach.call(revealables, function (el) {
        el.classList.add("reveal");
        io.observe(el);
      });
    }
  }

  // ------------------------------------------------------ hero curve draw-in
  var drawPaths = document.querySelectorAll("[data-draw]");
  Array.prototype.forEach.call(drawPaths, function (path) {
    if (REDUCED || typeof path.getTotalLength !== "function" || !path.animate) return;
    var len = 0;
    try {
      len = path.getTotalLength();
    } catch (_e) {
      return;
    }
    if (!len || !isFinite(len)) return;
    path.style.strokeDasharray = len + " " + len;
    path.style.strokeDashoffset = String(len);
    var anim = path.animate(
      [{ strokeDashoffset: len }, { strokeDashoffset: 0 }],
      { duration: 1500, delay: 120, easing: "cubic-bezier(0.35, 0, 0.2, 1)", fill: "forwards" },
    );
    var settle = function () {
      path.style.strokeDasharray = "";
      path.style.strokeDashoffset = "";
      if (anim && typeof anim.cancel === "function") anim.cancel();
    };
    if (anim && anim.finished && anim.finished.then) anim.finished.then(settle, settle);
    else settle();
  });
})();
