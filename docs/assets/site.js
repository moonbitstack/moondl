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
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", resolved === "dark" ? "#0d0d0e" : "#fcfcfa");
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
          // Keep the current package in view inside the tall sidebar, unless
          // the reader is browsing the list themselves.
          if (nav && !navHovered && window.innerWidth > 980) {
            var nr = nav.getBoundingClientRect();
            var lr = pkgTargets[j].link.getBoundingClientRect();
            if (lr.top < nr.top + 12 || lr.bottom > nr.bottom - 12) {
              nav.scrollTop += lr.top - nr.top - nr.height / 2 + lr.height / 2;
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
