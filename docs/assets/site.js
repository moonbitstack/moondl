/* moondl documentation site — shared behaviour:
   light/dark theme (follows the system until the reader picks one for the
   session), overlay scrollbar state, selection and drag protection, and copy
   buttons for code blocks. */
(function () {
  "use strict";

  var root = document.documentElement;
  var LS_THEME = "moondl.theme";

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

  // -------------------------------------------------------------------- theme
  var mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  var stored = read(LS_THEME);
  var manual = stored === "light" || stored === "dark" ? stored : null;
  var themeBtn = document.getElementById("theme-btn");
  var themeName = document.getElementById("theme-name");

  function resolveTheme() {
    if (manual) return manual;
    return mq && mq.matches ? "dark" : "light";
  }

  function applyTheme() {
    var resolved = resolveTheme();
    root.dataset.theme = resolved;
    if (themeName) themeName.textContent = resolved === "dark" ? "Dark" : "Light";
    if (themeBtn) {
      themeBtn.setAttribute(
        "aria-label",
        resolved === "dark" ? "Switch to light theme" : "Switch to dark theme",
      );
      themeBtn.setAttribute("aria-pressed", resolved === "dark" ? "true" : "false");
    }
  }

  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      manual = resolveTheme() === "dark" ? "light" : "dark";
      store(LS_THEME, manual);
      applyTheme();
    });
  }

  if (mq) {
    var onScheme = function () {
      if (!manual) applyTheme();
    };
    if (mq.addEventListener) mq.addEventListener("change", onScheme);
    else if (mq.addListener) mq.addListener(onScheme);
  }

  applyTheme();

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
        if (sections[s].el.getBoundingClientRect().top <= 140) current = sections[s];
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
        window.setTimeout(function () {
          btn.textContent = btn.dataset.enLabel;
        }, 1300);
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, done);
      } else {
        done();
      }
    });
  }
})();
