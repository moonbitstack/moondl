/* Browser workbench for the moondl documentation site.
   The page talks to the compiled library bundle in ../engine/moondl.js: model
   construction, forward passes, gradients and optimizer updates all happen in
   MoonBit; this script only renders controls and draws the returned data. */

const NS = "http://www.w3.org/2000/svg";
const REDUCED = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function svgEl(tag, attrs, text) {
  const node = document.createElementNS(NS, tag);
  if (attrs) {
    for (const k in attrs) node.setAttribute(k, attrs[k]);
  }
  if (text !== undefined) node.textContent = text;
  return node;
}

function cloneLayers(layers) {
  return JSON.parse(JSON.stringify(layers));
}

function splitLabel(label) {
  const s = String(label || "");
  const i = s.indexOf(" ");
  if (i < 0) return [s, ""];
  return [s.slice(0, i), s.slice(i + 1)];
}

function familyNote(catalog, id) {
  const f = (catalog.families || []).find((x) => x.id === id);
  if (!f) return "";
  return f.note || "";
}

function drawLossPlot(svg, series, totalSteps, revealFloat, opts) {
  opts = opts || {};
  const W = opts.width || 420;
  const H = opts.height || 180;
  const padL = 12;
  const padR = 12;
  const top = 14;
  const bot = H - 26;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = "";
  if (!series || !series.length) return;

  const max = Math.max(...series);
  const min = Math.min(...series);
  let lo, hi;
  if (max - min < 1e-9) {
    lo = Math.max(0, max - Math.max(0.1, max * 0.25));
    hi = max + Math.max(0.05, max * 0.1);
  } else {
    lo = Math.max(0, min - (max - min) * 0.12);
    hi = max + (max - min) * 0.08;
  }
  const span = hi - lo || 1;
  const lastIdx = series.length - 1;
  const X = (i) => padL + ((W - padL - padR) * i) / Math.max(1, lastIdx);
  const Y = (v) => bot - ((bot - top) * (v - lo)) / span;

  // horizontal references only: quiet grid
  for (let g = 0; g <= 3; g++) {
    const gy = top + ((bot - top) * g) / 3;
    svg.appendChild(
      svgEl("path", {
        d: `M${padL} ${gy.toFixed(1)} H${W - padR}`,
        class: "grid-line",
      }),
    );
  }

  const shown = Math.max(0, Math.min(lastIdx, Math.floor(revealFloat * lastIdx)));
  const frac = revealFloat * lastIdx - shown;
  let pts = [];
  for (let i = 0; i <= shown; i++) pts.push([X(i), Y(series[i])]);
  if (shown < lastIdx && frac > 0) {
    const x = X(shown) + (X(shown + 1) - X(shown)) * frac;
    const y = Y(series[shown]) + (Y(series[shown + 1]) - Y(series[shown])) * frac;
    pts.push([x, y]);
  }
  if (!pts.length) pts = [[X(0), Y(series[0])]];

  let d = "";
  for (let i = 0; i < pts.length; i++) {
    d += (i ? "L" : "M") + pts[i][0].toFixed(1) + " " + pts[i][1].toFixed(1);
  }
  if (pts.length > 1) {
    svg.appendChild(
      svgEl("path", {
        d: d + `L${pts[pts.length - 1][0].toFixed(1)} ${bot}L${pts[0][0].toFixed(1)} ${bot}Z`,
        class: "loss-area",
      }),
    );
    svg.appendChild(svgEl("path", { d: d, class: "loss-line" }));
  }
  const tip = pts[pts.length - 1];
  if (pts.length === 1) {
    // Idle state: a dashed guide shows the level the first update starts from.
    svg.appendChild(
      svgEl("path", {
        d: `M${(tip[0] + 6).toFixed(1)} ${tip[1].toFixed(1)} H${W - padR}`,
        class: "loss-guide",
      }),
    );
  }
  svg.appendChild(svgEl("circle", { cx: tip[0].toFixed(1), cy: tip[1].toFixed(1), r: 6, class: "loss-ring" }));
  svg.appendChild(svgEl("circle", { cx: tip[0].toFixed(1), cy: tip[1].toFixed(1), r: 3, class: "loss-dot" }));

  // axis labels: top and bottom of the drawn range, one format each
  const digits = span < 0.05 ? 3 : 2;
  svg.appendChild(svgEl("text", { x: padL, y: H - 6 }, "0"));
  svg.appendChild(svgEl("text", { x: W - padR, y: H - 6, "text-anchor": "end" }, String(totalSteps)));
  svg.appendChild(svgEl("text", { x: padL, y: top - 3 }, hi.toFixed(digits)));
  svg.appendChild(svgEl("text", { x: padL, y: bot - 4 }, lo.toFixed(digits)));
  if (opts.label) {
    svg.appendChild(svgEl("text", { x: W - padR, y: top - 3, "text-anchor": "end" }, opts.label));
  }
}

function fmtLoss(v) {
  if (typeof v !== "number" || isNaN(v)) return "—";
  return v.toFixed(4);
}

function animateSeries(series, totalSteps, onFrame, onDone) {
  if (REDUCED || series.length <= 1) {
    onFrame(1, series[series.length - 1], series.length - 1);
    if (onDone) onDone();
    return;
  }
  const dur = Math.min(1500, 350 + series.length * 18);
  const t0 = performance.now();
  function frame(now) {
    let k = Math.min(1, (now - t0) / dur);
    const e = 1 - Math.pow(1 - k, 3);
    const idx = Math.round(e * (series.length - 1));
    onFrame(e, series[idx], idx);
    if (k < 1) requestAnimationFrame(frame);
    else if (onDone) onDone();
  }
  requestAnimationFrame(frame);
}

// ---------------------------------------------------------------- compact demo
function initCompact(root, engine, catalog) {
  const state = {
    family: "mlp",
    mode: "sequential",
    optimizer: "adamw",
    lr: catalog.defaults.lr,
    steps: catalog.defaults.steps,
    seed: 7,
    layers: cloneLayers(catalog.families[0].layers),
  };
  const chain = root.querySelector("[data-chain]");
  const note = root.querySelector("[data-note]");
  const cap = root.querySelector("[data-cap]");
  const arch = root.querySelector("[data-arch]");
  const lossEl = root.querySelector("[data-loss]");
  const meta = root.querySelector("[data-meta]");
  const plot = root.querySelector("[data-plot]");
  const runBtn = root.querySelector("[data-run]");
  const buttons = Array.from(root.querySelectorAll("[data-family]"));
  let busy = false;

  function config(steps) {
    return {
      mode: state.mode,
      optimizer: state.optimizer,
      lr: state.lr,
      steps: steps === undefined ? state.steps : steps,
      seed: state.seed,
      layers: state.layers,
    };
  }

  function renderChain(labels) {
    chain.innerHTML = "";
    (labels || []).forEach((label, i) => {
      if (i) {
        const a = document.createElement("span");
        a.className = "arrow";
        a.textContent = "→";
        chain.appendChild(a);
      }
      const parts = splitLabel(label);
      const n = document.createElement("span");
      n.className = "node" + (i === labels.length - 1 ? " hot" : "");
      const b = document.createElement("b");
      b.textContent = parts[0];
      n.appendChild(b);
      if (parts[1]) {
        const s = document.createElement("span");
        s.textContent = parts[1];
        n.appendChild(s);
      }
      chain.appendChild(n);
    });
  }

  function showMeta(idx, total, second) {
    meta.innerHTML =
      "STEP " +
      String(idx).padStart(3, "0") +
      " / " +
      String(total).padStart(3, "0") +
      "<br>" +
      (second || "8 POINTS · 2 CLASSES");
  }

  function renderLive(stepsToRun) {
    if (busy) return;
    const r = JSON.parse(engine.engine_run(JSON.stringify(config(stepsToRun))));
    if (!r.ok) {
      note.textContent = r.error;
      return;
    }
    const series = r.losses.concat([r.final_loss]);
    renderChain(r.layers);
    arch.textContent = (r.mode === "functional" ? "Functional" : "Sequential") + " · " + r.layers.length + " " + "layers";
    cap.textContent =
      "Cross-entropy · AdamW · lr " +
      r.lr +
      " · " +
      r.params +
      " params";
    lossEl.textContent = fmtLoss(r.final_loss);
    showMeta(
      r.steps,
      r.steps,
      "ACCURACY " + Math.round(r.accuracy * 100) + "% · " + r.params + " PARAMS",
    );
    note.textContent =
      familyNote(catalog, state.family) +
      " " +
      "Final loss " + fmtLoss(r.final_loss) + " on 8 synthetic points.";
    drawLossPlot(plot, series, r.steps, 1, {
      width: 420,
      height: 180,
      label: "L(step)",
    });
  }

  function run() {
    if (busy) return;
    busy = true;
    runBtn.disabled = true;
    const r = JSON.parse(engine.engine_run(JSON.stringify(config())));
    if (!r.ok) {
      note.textContent = r.error;
      busy = false;
      runBtn.disabled = false;
      return;
    }
    renderChain(r.layers);
    const series = r.losses.concat([r.final_loss]);
    arch.textContent = (r.mode === "functional" ? "Functional" : "Sequential") + " · " + r.layers.length + " " + "layers";
    cap.textContent =
      "Cross-entropy · AdamW · lr " +
      r.lr +
      " · " +
      r.params +
      " params";
    animateSeries(
      series,
      r.steps,
      (e) => {
        drawLossPlot(plot, series, r.steps, e, { width: 420, height: 180, label: "L(step)" });
        const idx = Math.round(e * (series.length - 1));
        lossEl.textContent = fmtLoss(series[idx]);
        showMeta(Math.round(e * r.steps), r.steps);
      },
      () => {
        lossEl.textContent = fmtLoss(r.final_loss);
        showMeta(
          r.steps,
          r.steps,
          "ACCURACY " + Math.round(r.accuracy * 100) + "% · " + r.params + " PARAMS",
        );
        note.textContent =
          familyNote(catalog, state.family) +
          " " +
          "Final loss " + fmtLoss(r.final_loss) + " on 8 synthetic points.";
        busy = false;
        runBtn.disabled = false;
      },
    );
  }

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (busy) return;
      buttons.forEach((b) => {
        b.classList.remove("on");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("on");
      btn.setAttribute("aria-selected", "true");
      state.family = btn.dataset.family;
      const fam = catalog.families.find((f) => f.id === state.family);
      state.layers = cloneLayers(fam.layers);
      previewLive();
    });
  });
  function previewLive() {
    renderLive(Math.min(state.steps, 24));
  }
  runBtn.addEventListener("click", run);
  previewLive();

}

// --------------------------------------------------------------- full builder
function opLabel(spec) {
  const op = spec.op;
  if (op === "linear") return "Linear → " + (spec.out || 8);
  if (op === "kan") return "KanLinear → " + (spec.out || 8) + " · deg " + (spec.degree || 4);
  if (op === "mamba") return "MambaBlock · state " + (spec.state || 4);
  if (op === "dropout") return "Dropout " + (spec.rate || 0.1);
  if (op === "gelu") return "GELU";
  if (op === "relu") return "ReLU";
  if (op === "silu") return "SiLU";
  if (op === "layernorm") return "LayerNorm";
  if (op === "rmsnorm") return "RmsNorm";
  return op;
}

function opRole(op) {
  if (op === "linear" || op === "kan" || op === "mamba") return "param";
  if (op === "layernorm" || op === "rmsnorm") return "param";
  if (op === "dropout") return "rng";
  return "act";
}

function drawViz(svg, labels, ops) {
  const n = labels.length;
  const W = 460;
  const rowH = 38;
  const top = 26;
  const H = Math.max(120, top + n * rowH + 30);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = "";
  // input node
  const x0 = 24;
  svg.appendChild(svgEl("circle", { cx: x0, cy: top, r: 2.8, class: "dot-hot" }));
  svg.appendChild(svgEl("text", { x: 40, y: top + 3.5, class: "small" }, "x  [B, 2]"));
  if (!n) return;
  let lastY = top;
  for (let i = 0; i < n; i++) {
    const y = top + 26 + i * rowH;
    if (i === 0) {
      svg.appendChild(svgEl("path", { d: `M${x0} ${top + 4} V${y}`, class: "edge" }));
    } else {
      svg.appendChild(svgEl("path", { d: `M${x0} ${lastY} V${y}`, class: "edge" }));
    }
    svg.appendChild(svgEl("circle", { cx: x0, cy: y, r: 3.4, class: "edge" }));
    svg.appendChild(svgEl("path", { d: `M${x0 + 4} ${y} H48`, class: "edge" }));
    svg.appendChild(svgEl("text", { x: 60, y: y + 3.5, class: "small" }, String(i + 1).padStart(2, "0")));
    const label = String(labels[i] || "");
    // wrap long labels into two lines if needed
    if (label.length > 44) {
      svg.appendChild(svgEl("text", { x: 90, y: y - 1 }, label.slice(0, 42)));
      svg.appendChild(svgEl("text", { x: 90, y: y + 13 }, label.slice(42)));
    } else {
      svg.appendChild(svgEl("text", { x: 90, y: y + 3.5 }, label));
    }
    const op = (ops && ops[i]) || "";
    svg.appendChild(
      svgEl(
        "text",
        { x: 448, y: y + 3.5, "text-anchor": "end", class: "small" },
        opRole(op).toUpperCase(),
      ),
    );
    lastY = y;
  }
  const outY = lastY + 28;
  svg.appendChild(svgEl("path", { d: `M${x0} ${lastY + 4} V${outY - 2}`, class: "edge-hot" }));
  svg.appendChild(svgEl("circle", { cx: x0, cy: outY, r: 2.8, class: "dot-hot" }));
  svg.appendChild(svgEl("text", { x: 40, y: outY + 3.5, class: "small" }, "y  [B, 2]"));
}

function initFull(root, engine, catalog) {
  const state = {
    family: "mlp",
    mode: catalog.defaults.mode || "sequential",
    optimizer: catalog.defaults.optimizer || "adamw",
    lr: catalog.defaults.lr,
    steps: catalog.defaults.steps,
    seed: 7,
    layers: cloneLayers(catalog.families[0].layers),
  };
  let busy = false;
  let lastResult = null;

  const $ = (sel) => root.querySelector(sel);
  const presetsBox = $("[data-presets]");
  const modesBox = $("[data-modes]");
  const optsBox = $("[data-opts]");
  const stackBox = $("[data-stack]");
  const paletteBox = $("[data-palette]");
  const stackTitle = $("[data-width]");
  const lrRange = $("[data-lr]");
  const lrNum = $("[data-lr-num]");
  const lrOut = $("[data-lr-out]");
  const stepsRange = $("[data-steps]");
  const stepsNum = $("[data-steps-num]");
  const stepsOut = $("[data-steps-out]");
  const viz = $("[data-viz]");
  const vizCap = $("[data-viz-cap]");
  const lossEl = $("[data-loss]");
  const metaEl = $("[data-meta]");
  const plot = $("[data-plot]");
  const summary = $("[data-summary]");
  const parityOut = $("[data-parity-out]");
  const status = $("[data-status]");
  const runBtn = $("[data-run]");
  const parityBtn = $("[data-parity]");
  const pOut = $("[data-p-out]");
  const pDegree = $("[data-p-degree]");
  const pState = $("[data-p-state]");
  const pRate = $("[data-p-rate]");
  const familyLabel = $("[data-family-label]");

  function workerName(opt) {
    return opt === "sgd" ? "SGD · momentum 0.9" : "AdamW";
  }

  function setStatus(text, isErr) {
    status.textContent = text || "";
    status.classList.toggle("err", !!isErr);
  }

  function config(steps) {
    return {
      mode: state.mode,
      optimizer: state.optimizer,
      lr: state.lr,
      steps: steps === undefined ? state.steps : steps,
      seed: state.seed,
      layers: state.layers,
    };
  }

  function renderPresets() {
    presetsBox.innerHTML = "";
    catalog.families.forEach((f) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = f.label;
      b.setAttribute("role", "tab");
      const active = f.id === state.family;
      if (active) b.classList.add("on");
      b.setAttribute("aria-selected", active ? "true" : "false");
      b.addEventListener("click", () => {
        if (busy) return;
        state.family = f.id;
        state.layers = cloneLayers(f.layers);
        renderAll();
        preview();
      });
      presetsBox.appendChild(b);
    });
    const active = catalog.families.find((f) => f.id === state.family);
    if (familyLabel) familyLabel.textContent = active ? active.label : "Custom";
  }

  function renderStack() {
    stackBox.innerHTML = "";
    let labels = state.layers.map(opLabel);
    if (lastResult && lastResult.layers && lastResult.layers.length === state.layers.length) {
      labels = lastResult.layers;
    }
    state.layers.forEach((spec, i) => {
      const row = document.createElement("div");
      row.className = "layer-row";
      const idx = document.createElement("span");
      idx.className = "idx";
      idx.textContent = String(i + 1).padStart(2, "0");
      const name = document.createElement("span");
      name.className = "lname";
      const parts = splitLabel(labels[i] || opLabel(spec));
      const b = document.createElement("b");
      b.textContent = parts[0];
      name.appendChild(b);
      if (parts[1]) {
        const sp = document.createElement("span");
        sp.textContent = " " + parts[1];
        name.appendChild(sp);
      }
      const rm = document.createElement("button");
      rm.className = "rm";
      rm.type = "button";
      rm.setAttribute("aria-label", "Remove layer " + (i + 1) + "");
      rm.textContent = "×";
      rm.addEventListener("click", () => {
        if (busy) return;
        state.layers.splice(i, 1);
        state.family = "";
        renderPresets();
        renderStack();
        preview();
      });
      row.appendChild(idx);
      row.appendChild(name);
      row.appendChild(rm);
      stackBox.appendChild(row);
    });
    let width = 2;
    state.layers.forEach((s) => {
      if (s.op === "linear" || s.op === "kan") width = s.out || 8;
    });
    stackTitle.textContent = "width " + width;
  }

  function renderPalette() {
    paletteBox.innerHTML = "";
    (catalog.ops || []).forEach((op) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = "+ " + op.label;
      b.addEventListener("click", () => {
        if (busy) return;
        const spec = { op: op.op };
        if (op.op === "linear" || op.op === "kan") spec.out = parseInt(pOut.value, 10) || 8;
        if (op.op === "kan") spec.degree = parseInt(pDegree.value, 10) || 4;
        if (op.op === "mamba") spec.state = parseInt(pState.value, 10) || 4;
        if (op.op === "dropout") spec.rate = parseFloat(pRate.value) || 0.1;
        state.layers.push(spec);
        state.family = "";
        renderPresets();
        renderStack();
        preview();
      });
      paletteBox.appendChild(b);
    });
  }

  function renderAll() {
    renderPresets();
    renderStack();
    Array.from(modesBox.children).forEach((b) => {
      const on = b.dataset.mode === state.mode;
      b.classList.toggle("on", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    Array.from(optsBox.children).forEach((b) => {
      const on = b.dataset.opt === state.optimizer;
      b.classList.toggle("on", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    lrRange.value = state.lr;
    lrNum.value = state.lr;
    if (lrOut) lrOut.textContent = Number(state.lr).toFixed(3);
    stepsRange.value = state.steps;
    stepsNum.value = state.steps;
    if (stepsOut) stepsOut.textContent = state.steps;
  }

  function renderMeta(idx, total, extra) {
    metaEl.innerHTML =
      "STEP " +
      String(idx).padStart(3, "0") +
      " / " +
      String(total).padStart(3, "0") +
      "<br>" +
      (extra || "CROSS-ENTROPY · ADAMW");
  }

  function preview(stepsOverride) {
    if (busy) return;
    parityOut.textContent = "";
    parityOut.className = "parity";
    const stepsToRun = stepsOverride || Math.min(state.steps, 24);
    const r = JSON.parse(engine.engine_run(JSON.stringify(config(stepsToRun))));
    if (!r.ok) {
      lastResult = null;
      setStatus(r.error, true);
      renderStack();
      drawViz(viz, state.layers.map(opLabel), state.layers.map((s) => s.op));
      vizCap.textContent = "Invalid stack";
      summary.textContent = r.error;
      return;
    }
    lastResult = r;
    const series = r.losses.concat([r.final_loss]);
    const worker = workerName(r.optimizer);
    setStatus(
      "Live pass · loss " + fmtLoss(r.final_loss) + " · accuracy " + Math.round(r.accuracy * 100) + "%",
      false,
    );
    renderStack();
    drawViz(viz, r.layers, r.ops);
    vizCap.textContent =
      (r.mode === "functional" ? "Functional" : "Sequential") +
      " — " +
      r.layers.length +
      " layers" +
      " · " +
      r.params +
      " params";
    lossEl.textContent = fmtLoss(r.final_loss);
    renderMeta(
      r.steps,
      r.steps,
      "CROSS-ENTROPY · " +
        worker.toUpperCase() +
        "<br>" +
        "ACCURACY " +
        Math.round(r.accuracy * 100) +
        "% · " +
        r.params +
        " PARAMS",
    );
    drawLossPlot(plot, series, r.steps, 1, {
      width: 560,
      height: 206,
      label: "L(step)",
    });
    summary.textContent = r.summary;
  }

  function run() {
    if (busy) return;
    busy = true;
    runBtn.disabled = true;
    parityOut.textContent = "";
    const r = JSON.parse(engine.engine_run(JSON.stringify(config())));
    if (!r.ok) {
      setStatus(r.error, true);
      busy = false;
      runBtn.disabled = false;
      return;
    }
    lastResult = r;
    renderStack();
    drawViz(viz, r.layers, r.ops);
    vizCap.textContent =
      (r.mode === "functional" ? "Functional" : "Sequential") +
      " — " +
      r.layers.length +
      " layers" +
      " · " +
      r.params +
      " params";
    summary.textContent = r.summary;
    const series = r.losses.concat([r.final_loss]);
    const worker = workerName(r.optimizer);
    setStatus("Training…", false);
    animateSeries(
      series,
      r.steps,
      (e) => {
        drawLossPlot(plot, series, r.steps, e, { width: 560, height: 206, label: "L(step)" });
        const idx = Math.round(e * (series.length - 1));
        lossEl.textContent = fmtLoss(series[idx]);
        renderMeta(Math.round(e * r.steps), r.steps, "CROSS-ENTROPY · " + worker);
      },
      () => {
        lossEl.textContent = fmtLoss(r.final_loss);
        renderMeta(
          r.steps,
          r.steps,
          "CROSS-ENTROPY · " +
            worker +
            "<br>" +
            "ACCURACY " +
            Math.round(r.accuracy * 100) +
            "% · " +
            r.params +
            " PARAMS",
        );
        setStatus(
          "Done · final loss " + fmtLoss(r.final_loss) + " · accuracy " + Math.round(r.accuracy * 100) + "%",
          false,
        );
        busy = false;
        runBtn.disabled = false;
      },
    );
  }

  function compareViews() {
    if (busy) return;
    const r = JSON.parse(engine.engine_compare(JSON.stringify(config())));
    if (!r.ok) {
      parityOut.textContent = r.error;
      parityOut.className = "parity bad";
      return;
    }
    const diff = Number(r.max_loss_diff);
    parityOut.textContent =
      "Sequential = Functional · max |Δloss| = " +
      (diff === 0 ? "0" : diff.toExponential(2)) +
      " · " +
      r.steps +
      " steps" +
      " · final " +
      fmtLoss(r.sequential_final);
    parityOut.className = "parity " + (diff < 1e-12 ? "ok" : "bad");
  }

  // events
  Array.from(modesBox.children).forEach((b) => {
    b.addEventListener("click", () => {
      if (busy) return;
      state.mode = b.dataset.mode;
      renderAll();
      preview();
    });
  });
  Array.from(optsBox.children).forEach((b) => {
    b.addEventListener("click", () => {
      if (busy) return;
      state.optimizer = b.dataset.opt;
      renderAll();
      preview();
    });
  });
  function setLr(v) {
    v = Math.max(0.001, Math.min(0.5, Number(v) || 0.05));
    state.lr = v;
    lrRange.value = v;
    lrNum.value = v;
    if (lrOut) lrOut.textContent = v.toFixed(3);
  }
  lrRange.addEventListener("input", () => setLr(lrRange.value));
  lrNum.addEventListener("change", () => setLr(lrNum.value));
  function setSteps(v) {
    v = Math.max(4, Math.min(120, Math.round(Number(v) || 48)));
    state.steps = v;
    stepsRange.value = v;
    stepsNum.value = v;
    if (stepsOut) stepsOut.textContent = v;
    if (!busy && lastResult) {
      renderMeta(0, v, "CROSS-ENTROPY · " + workerName(state.optimizer).toUpperCase());
      drawLossPlot(plot, [lastResult.initial_loss], v, 1, {
        width: 560,
        height: 206,
        label: "L(step)",
      });
    }
  }
  stepsRange.addEventListener("input", () => setSteps(stepsRange.value));
  stepsNum.addEventListener("change", () => setSteps(stepsNum.value));
  runBtn.addEventListener("click", run);
  parityBtn.addEventListener("click", compareViews);

  renderPalette();
  renderAll();
  preview();

}

async function boot() {
  let engine;
  try {
    engine = await import("../engine/moondl.js");
  } catch (_err) {
    document.querySelectorAll("[data-demo], [data-workbench]").forEach((el) => {
      const status = el.querySelector("[data-status], [data-note]");
      if (status) {
        status.textContent =
          "Engine bundle not built yet: run the Docs workflow or moon build --target js --release src/examples/browser.";
        status.classList.add("demo-error");
      }
    });
    return;
  }
  const catalog = JSON.parse(engine.engine_catalog());
  document.querySelectorAll('[data-demo="compact"]').forEach((el) => initCompact(el, engine, catalog));
  document.querySelectorAll('[data-workbench="full"]').forEach((el) => initFull(el, engine, catalog));
}

boot();
