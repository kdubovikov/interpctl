/* interpctl project page: the hero's scene player. An SVG picture of the model replays recorded results from
   window.SITE_DATA (data.js), one short "agent scene" at a time: the agent's question, the op it sends, the answer, and
   the result drawn on the model. Nothing here hard-codes a result.

   A scene is { label, src, link, cases, duration, steps, build(g, L), tick(t) }. build() draws it for a layout L;
   tick(t) sets every animated attribute as a pure function of the scene time t (seconds), so pausing, jumping between
   scenes and the reduced-motion still frame (t = duration) all reuse the same code. Loaded before app.js, which binds
   the [data-case] links in the stage footer. */
(function () {
  "use strict";
  var D = window.SITE_DATA, root = document.getElementById("stage");
  if (!D || !D.qwen || !root) return;
  var Q = D.qwen, MB = D.mamba, DF = D.diff;
  var NS = "http://www.w3.org/2000/svg";
  var REDUCED = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------------- helpers ---------------- */
  function el(tag, a, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in a) if (a[k] != null) e.setAttribute(k, a[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function txt(parent, x, y, s, a) { var t = el("text", Object.assign({ x: x, y: y }, a || {}), parent); t.textContent = s; return t; }
  function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
  function seg(t, a, b) { return clamp((t - a) / (b - a), 0, 1); }
  function ease(x) { return x * x * (3 - 2 * x); }
  function vis(s) { return String(s).replace(/\n/g, "↵").replace(/ /g, "␣"); }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function sgn(v, d) { return (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d); }
  function pct(v) { return Math.round(v * 100) + "%"; }
  function rnd(i) { var x = Math.sin(i * 12.9898 + 4.1414) * 43758.5453; return x - Math.floor(x); }  // deterministic jitter
  // set an attribute or style only when it changed (ticks run every frame)
  function set(e, k, v) {
    if (e["_" + k] === v) return;
    e["_" + k] = v;
    if (k === "opacity" || k === "transform") e.style[k] = v; else e.setAttribute(k, v);
  }
  function op(e, v) { set(e, "opacity", String(Math.round(v * 1000) / 1000)); }
  function heatOp(v, max) { return Math.pow(Math.min(1, Math.abs(v) / max), 0.8); }

  /* ---------------- the model as a picture: layers (rows, layer 0 at the bottom) x token positions ---------------- */
  function modelGrid(g, R, o) {
    var left = 30, top = o.top == null ? 34 : o.top, bottom = o.bottom == null ? 54 : o.bottom, right = o.right == null ? 26 : o.right;
    var cw = (R.w - left - right) / o.cols, rh = (R.h - top - bottom) / o.rows;
    var x0 = R.x + left, yb = R.y + R.h - bottom;
    var gx = Math.min(2, cw * 0.14), gy = Math.min(1.6, rh * 0.22);
    function X(c) { return x0 + c * cw; }
    function Y(r) { return yb - (r + 1) * rh; }
    var base = el("g", {}, g), heat = el("g", {}, g), flow = el("g", { class: "flow" }, g), over = el("g", {}, g);
    var cells = [];
    for (var r = 0; r < o.rows; r++) {
      var row = [];
      for (var c = 0; c < o.cols; c++) {
        var a = { x: X(c) + gx / 2, y: Y(r) + gy / 2, width: Math.max(0.5, cw - gx), height: Math.max(0.5, rh - gy), rx: Math.min(2, rh / 3) };
        el("rect", Object.assign({ class: "hc" }, a), base);
        var h = el("rect", Object.assign({ class: "hp", "data-tip": o.tip ? o.tip(r, c) : null }, a), heat);
        h.style.opacity = 0;
        row.push(h);
      }
      cells.push(row);
    }
    // the residual stream: one line per position, flowing upward through the layers
    var streams = [];
    for (c = 0; c < o.cols; c++) {
      if (o.streamEvery && c % o.streamEvery && c !== o.cols - 1) continue;
      streams.push(el("line", { x1: X(c) + cw / 2, x2: X(c) + cw / 2, y1: yb + 4, y2: Y(o.rows - 1) - 6, class: "stream" }, flow));
    }
    (o.rowTicks || []).forEach(function (r) { txt(g, x0 - 7, Y(r) + rh / 2 + 3.5, "L" + r, { class: "lbl", "text-anchor": "end" }); });
    var labels = [];
    for (c = 0; c < o.cols; c++) {
      if (o.labelCol && !o.labelCol(c)) { labels.push(null); continue; }
      var x = X(c) + cw / 2 + 3, y = yb + 10;
      labels.push(txt(g, x, y, vis(o.toks[c]), { class: "lbl tok" + (o.ink && o.ink(c) ? " ink" : ""), "text-anchor": "end",
        transform: "rotate(-55 " + x + " " + y + ")" }));
    }
    return {
      X: X, Y: Y, cw: cw, rh: rh, x0: x0, yb: yb, yt: Y(o.rows - 1), right: X(o.cols), over: over, labels: labels,
      cell: function (r, c) { return { x: X(c), y: Y(r), cx: X(c) + cw / 2, cy: Y(r) + rh / 2 }; },
      heat: function (r, c, v, k) {   // diverging fill, opacity |v|/max with a mild gamma, times a reveal factor k
        var e = cells[r][c];
        set(e, "class", v < 0 ? "hn" : "hp");
        op(e, k == null ? v : k);
      },
      flow: function (t) { streams.forEach(function (s) { set(s, "stroke-dashoffset", String((-t * 14).toFixed(1))); }); }
    };
  }

  // a revealing patch sweep: the front climbs one layer at a time, each row shows its real recovery values
  function wave(G, rec, t, a, b, max) {
    var rows = rec.length, front = seg(t, a, b) * (rows + 1);
    for (var r = 0; r < rows; r++) {
      var k = clamp(front - r, 0, 1);
      for (var c = 0; c < rec[r].length; c++) G.heat(r, c, rec[r][c], k * heatOp(rec[r][c], max));
    }
    return front;
  }
  function frontLine(g) { return el("line", { class: "front" }, g); }
  function placeFront(line, G, front, rows, fade) {
    var y = G.yb - Math.min(front, rows) * G.rh;
    set(line, "x1", String(G.x0 - 4)); set(line, "x2", String(G.right + 4));
    set(line, "y1", String(y)); set(line, "y2", String(y));
    op(line, front > 0 && front < rows + 1 ? 0.9 : 0);
    if (fade != null) op(line, fade);
  }
  function arcPath(x1, x2, y, lift) { return "M" + x1 + " " + y + " C" + x1 + " " + (y - lift) + " " + x2 + " " + (y - lift) + " " + x2 + " " + y; }
  // dash-reveal a path of pathLength 1
  function drawOn(p, k) { set(p, "stroke-dashoffset", String((1 - k).toFixed(3))); }

  /* ---------------- data shared by the Qwen scenes ---------------- */
  var P = Q.patch, toks = Q.pair.clean, rtoks = Q.pair.corrupt, lastC = P.pos.length - 1;
  var differs = function (c) { return toks[c] !== rtoks[c]; };
  var hand = P.layers[P.recovery.findIndex(function (r) { return r[lastC] >= 0.5; })];
  var S0 = Q.sources, best = Q.heads.top[0], second = Q.heads.top[1];
  var iff = S0.tokens.filter(function (x) { return x[1] === "iff"; })[0];
  var headMax = Math.max.apply(null, Q.heads.grid.map(function (r) { return Math.max.apply(null, r.map(function (x) { return Math.abs(x || 0); })); }));
  var ticks28 = [0, 10, 20, Q.layers - 1];
  var qsrc = "replays recorded results · " + Q.model.split("/")[1] + " · " + Q.dtype.replace("float", "fp");
  function qwenGrid(g, L, o) {
    o = o || {};
    var tk = o.toks || toks;
    return modelGrid(g, L.grid, {
      rows: P.layers.length, cols: P.pos.length, toks: tk, rowTicks: ticks28, ink: differs,
      tip: o.tip || function (r, c) { return "<b>layer " + P.layers[r] + "</b> · " + esc(vis(tk[c])) + "<br>patch recovery " + P.recovery[r][c].toFixed(3); }
    });
  }
  function title(g, x, y, s, cls) { return txt(g, x, y, s, { class: "lbl " + (cls || "") }); }

  /* ---------------- scene 1: investigate (patch_sweep, head_sweep, head_sources) ---------------- */
  var s1 = {
    label: "Investigate", link: ["#case1", "Case 01: locate factual recall in Qwen3-1.7B"], cases: 1, duration: 10, src: qsrc,
    steps: [
      { at: 0, think: "Where does the model keep the city?", cmd: "interpctl patch_sweep src=paris dst=rome site=resid", resAt: 3.6,
        res: "subject tokens carry it through L" + (hand - 1) + ", the last token from L" + hand + " <b>(" + P.recovery[P.layers.indexOf(hand)][lastC].toFixed(2) + ")</b>",
        time: Q.timings.patch_sweep },
      { at: 4.2, think: "Which head moves it there?", cmd: "interpctl head_sweep src=paris dst=rome", resAt: 6.4,
        res: "<b>L" + best[0] + "H" + best[1] + "</b> alone recovers <b>" + pct(best[2]) + "</b>; next is L" + second[0] + "H" + second[1] + " at " + pct(second[2]),
        time: Q.timings.head_sweep },
      { at: 7.0, cmd: "interpctl head_sources ctx=paris layer=" + S0.layer + " head=" + S0.head, resAt: 8.6,
        res: "<b>" + pct(iff[2]) + "</b> of its attention on “iff”, " + pct(S0.subject_weight) + " on the subject", time: Q.timings.head_sources }
    ],
    build: function (g, L) {
      var G = this.G = qwenGrid(g, L);
      this.front = frontLine(G.over);
      // head_sweep panel: 16 heads per layer, rows aligned with the layers when side by side
      var R = L.panel, nh = Q.n_heads, rows = Q.layers, hw, hh, hx0, hy;
      if (L.narrow) { hw = Math.min(16, (R.w - 40) / nh); hh = (R.h - 40) / rows; hx0 = R.x + 30; hy = function (l) { return R.y + 22 + (rows - 1 - l) * hh; }; }
      else { hw = Math.min(11, (R.w - 20) / nh); hh = G.rh; hx0 = R.x + 6; hy = function (l) { return G.Y(l); }; }
      var heads = this.heads = [], hg = el("g", {}, g);
      title(g, hx0, (L.narrow ? R.y + 12 : G.yt - 12), "head_sweep · all " + (rows * nh) + " heads", "");
      for (var l = 0; l < rows; l++) {
        var row = [];
        for (var h = 0; h < nh; h++) {
          var v = Q.heads.grid[l][h];
          el("rect", { x: hx0 + h * hw + 0.6, y: hy(l) + 0.6, width: hw - 1.2, height: hh - 1.2, rx: 1, class: "hc" }, hg);
          var e = el("rect", { x: hx0 + h * hw + 0.6, y: hy(l) + 0.6, width: hw - 1.2, height: hh - 1.2, rx: 1, class: v < 0 ? "hn" : "hp",
            "data-tip": "<b>L" + l + "H" + h + "</b><br>head patching recovery " + (v == null ? "–" : v.toFixed(3)) }, hg);
          e.style.opacity = 0;
          row.push(e);
        }
        heads.push(row);
      }
      if (L.narrow) [0, 10, 20, rows - 1].forEach(function (l) { txt(g, hx0 - 6, hy(l) + hh / 2 + 3, "L" + l, { class: "lbl", "text-anchor": "end" }); });
      var bx = hx0 + best[1] * hw, by = hy(best[0]);
      this.ring = el("rect", { x: bx - 2, y: by - 2, width: hw + 4, height: hh + 4, rx: 2.5, class: "ring" }, g);
      this.ringLabel = txt(g, bx + hw / 2, by - (L.narrow ? 5 : 7), "layer " + best[0] + ", head " + best[1] + " · " + pct(best[2]) + " of the effect", { class: "tag acc", "text-anchor": "middle" });
      // head -> the last token at its layer (side by side: a horizontal hand-off on the same row)
      var cell = G.cell(P.layers.indexOf(S0.layer), lastC);
      this.handoff = el("path", { d: L.narrow ? "M" + (bx + hw / 2) + " " + by + " L" + cell.cx + " " + (cell.y + G.rh) : "M" + bx + " " + cell.cy + " L" + (cell.x + G.cw) + " " + cell.cy,
        class: "link", pathLength: 1, "stroke-dashoffset": 1 }, g);
      // attention arcs from the last token back to its sources at the head's layer
      var self = this;
      this.arcs = S0.tokens.filter(function (s) { return s[2] >= 0.01 && s[0] !== P.pos[lastC]; }).map(function (s) {
        var src = G.cell(P.layers.indexOf(S0.layer), s[0]);
        var lift = 18 + (cell.cx - src.cx) * 0.22;
        var p = el("path", { d: arcPath(cell.cx, src.cx, cell.y, lift), class: "arc", pathLength: 1, "stroke-dashoffset": 1, "stroke-width": (0.8 + 4.5 * s[2]).toFixed(2),
          "data-tip": esc(vis(s[1])) + ": " + (s[2] * 100).toFixed(1) + "% of L" + S0.layer + "H" + S0.head + "'s attention" }, G.over);
        var lb = s[2] === Math.max.apply(null, S0.tokens.map(function (x) { return x[2]; }))
          ? txt(G.over, (cell.cx + src.cx) / 2, cell.y - lift * 0.75 - 5, pct(s[2]) + " of the head's attention → " + vis(s[1]), { class: "tag acc", "text-anchor": "middle" }) : null;
        return { p: p, w: s[2], lb: lb };
      });
      void self;
    },
    tick: function (t) {
      var G = this.G, rows = P.layers.length;
      G.flow(t);
      var front = wave(G, P.recovery, t, 1.0, 3.6, 1);
      placeFront(this.front, G, front, rows);
      var self = this;
      // heads light layer by layer, then the best one flares
      var hf = seg(t, 4.8, 6.3) * (Q.layers + 1);
      this.heads.forEach(function (row, l) {
        var k = clamp(hf - l, 0, 1);
        row.forEach(function (e, h) { var v = Q.heads.grid[l][h]; op(e, v == null ? 0 : k * heatOp(v, headMax)); });
      });
      var fl = seg(t, 6.3, 6.6), pulse = t > 6.3 && t < 7.6 ? 0.5 + 0.5 * Math.cos((t - 6.3) * 7) : 1;
      op(this.ring, fl * (0.55 + 0.45 * pulse));
      set(this.ring, "stroke-width", String((1.5 + (t < 7.6 ? 1.5 * pulse * fl : 0)).toFixed(2)));
      op(this.ringLabel, fl);
      drawOn(this.handoff, ease(seg(t, 6.7, 7.4)));
      op(this.handoff, seg(t, 6.7, 6.8));
      this.arcs.forEach(function (a, i) {
        var k = ease(seg(t, 7.6 + i * 0.08, 8.6 + i * 0.08));
        drawOn(a.p, k); op(a.p, k > 0 ? 0.35 + 0.65 * Math.min(1, a.w * 3) : 0);
        if (a.lb) op(a.lb, seg(t, 8.4, 8.8));
      });
      void self;
    }
  };

  /* ---------------- scene 2: intervene (dir_diffmeans, steering, the random-direction null) ---------------- */
  var Dn = Q.direction, C2 = Dn.control;
  var spaced = function (a) { return a.filter(function (x) { return x[0] === " "; }); };
  var steerSteps = [[0, Dn.m_base, Q.pair.top_corrupt[0][0]]].concat(Dn.steer.map(function (s) { return [s[0], s[1], s[2][0]]; }));
  var genFull = Dn.steer[Dn.steer.length - 1][3].split("\n")[0];
  var s2 = {
    label: "Intervene", link: ["#case2", "Case 02: steer with a direction"], cases: 2, duration: 9.5, src: qsrc,
    steps: [
      { at: 0, think: "Is “Paris vs Rome” a direction in the residual stream?", cmd: "interpctl dir_diffmeans name=city_dir pos_ctxs='[\"paris\"]' neg_ctxs='[\"rome\"]' layer=" + Dn.layer,
        resAt: 2.0, res: "‖v‖ = " + Dn.norm.toFixed(0) + "; reads as " + spaced(Dn.top).slice(0, 2).map(function (x) { return "“" + x.trim() + "”"; }).join(" ") +
          " vs " + spaced(Dn.bottom).slice(0, 2).map(function (x) { return "“" + x.trim() + "”"; }).join(" "), time: Q.timings.dir_diffmeans },
      { at: 2.6, think: "Add it to the Colosseum prompt at layer " + Dn.layer + ".",
        cmd: "interpctl run ctx=rome generate=10 ivs='[{\"kind\":\"steer\",\"dir\":\"city_dir\",\"layer\":" + Dn.layer + ",\"alpha\":" + Dn.steer[Dn.steer.length - 1][0] + "}]'",
        resAt: 5.2, res: "“<b>" + esc(genFull.trim()) + "</b>” · metric " + sgn(Dn.m_base, 1) + " → <b>" + sgn(Dn.steer[Dn.steer.length - 1][1], 1) + "</b>",
        time: Q.timings.steer_1127 },
      { at: 5.8, think: "Or would any vector that large do it?", cmd: "interpctl controls which=random src=paris dst=rome layer=" + Dn.layer, resAt: 8.0,
        res: "real <b>" + C2.real.toFixed(1) + "</b> vs " + C2.null.length + " random: RMS " + C2.rms.toFixed(1) + ", max " + C2.max_abs.toFixed(1) + " · " + (C2.passed ? "passed" : "failed"),
        time: Q.timings.steer_control }
    ],
    build: function (g, L) {
      var G = this.G = qwenGrid(g, L, { toks: rtoks, tip: function (r, c) { return "<b>layer " + P.layers[r] + "</b> · " + esc(vis(rtoks[c])); } });
      var li = P.layers.indexOf(Dn.layer), cell = G.cell(li, lastC);
      this.li = li;
      // the injection: +α·v into the last token's residual at the steering layer
      this.inj = el("path", { d: "M" + (G.right + 22) + " " + cell.cy + " L" + (G.right + 3) + " " + cell.cy, class: "inj", "marker-end": "url(#st-ah)", pathLength: 1, "stroke-dashoffset": 1 }, G.over);
      this.injLabel = txt(G.over, G.right + 23, cell.cy - 7, "+α·v", { class: "tag acc", "text-anchor": "end" });
      this.ring = el("rect", { x: cell.x - 1.5, y: cell.y - 1.5, width: G.cw + 3, height: G.rh + 3, rx: 2, class: "ring" }, G.over);
      this.up = [];
      for (var r = li; r < P.layers.length; r++) this.up.push(r);
      // the readout above the model: token and metric, stepping through the recorded strengths only
      var ox = Math.max(G.x0 + 70, G.right - 60);
      this.alpha = txt(g, G.x0, G.yt - 14, "", { class: "tag" });
      this.tokA = txt(g, ox, G.yt - 14, "", { class: "tag big", "text-anchor": "end" });
      this.tokB = txt(g, ox, G.yt - 14, "", { class: "tag big acc", "text-anchor": "end" });
      this.metric = txt(g, ox + 8, G.yt - 14, "", { class: "tag" });
      // panel: the direction in vocabulary space, then the null
      var R = L.panel, px = R.x + (L.narrow ? 12 : 14), pw = R.w - (L.narrow ? 24 : 14), y0 = L.narrow ? R.y + 6 : R.y + 40;
      var vg = this.vg = el("g", {}, g);
      title(vg, px, y0 + 4, "city_dir · L" + Dn.layer + " · ‖v‖ " + Dn.norm.toFixed(0));
      var colW = pw / 2 - 6, n = Math.max(3, Math.min(5, Math.floor(colW / 14)));
      spaced(Dn.top).slice(0, 4).forEach(function (w, i) { txt(vg, px, y0 + 22 + i * 14, "+ " + vis(w), { class: "tok-pos" }); });
      spaced(Dn.bottom).slice(0, 4).forEach(function (w, i) { txt(vg, px + pw / 2, y0 + 22 + i * 14, "− " + vis(w), { class: "tok-neg" }); });
      void n;
      // null strip: Δ metric of 20 random same-norm directions vs the real one
      var ny = L.narrow ? R.y + 112 : R.y + 150, lo = Math.min(-5, Math.min.apply(null, C2.null)) - 1, hi = C2.real * 1.06;
      var X = function (v) { return px + 4 + (v - lo) / (hi - lo) * (pw - 12); };
      this.ng = el("g", {}, g);
      title(this.ng, px, ny - 30, "Δ metric: real v vs random");
      el("line", { x1: X(lo), x2: X(hi), y1: ny + 16, y2: ny + 16, class: "axisl" }, this.ng);
      [0, 10, 20, 30].forEach(function (v) { if (v < hi) { el("line", { x1: X(v), x2: X(v), y1: ny + 13, y2: ny + 19, class: "axisl" }, this.ng); txt(this.ng, X(v), ny + 31, String(v), { class: "lbl", "text-anchor": "middle" }); } }, this);
      this.rms = el("rect", { x: X(-C2.rms), y: ny - 12, width: X(C2.rms) - X(-C2.rms), height: 24, rx: 3, class: "band" }, this.ng);
      this.nullDots = C2.null.map(function (v, i) {
        var d = el("circle", { r: 3.2, class: "dot-null", "data-tip": "random direction " + (i + 1) + "<br>Δ " + v.toFixed(2) }, this.ng);
        return { e: d, v: v, x: X(v), y: ny + (rnd(i) - 0.5) * 18, a0: rnd(i + 40) * Math.PI * 2 };
      }, this);
      this.real = el("circle", { r: 5.5, class: "dot-real", "data-tip": "real direction<br>Δ " + C2.real.toFixed(2) }, this.ng);
      this.realX = X(C2.real); this.realY = ny; this.x0 = X(0);
      this.realLab = txt(this.ng, X(C2.real), ny - 14, "real " + C2.real.toFixed(1), { class: "tag acc", "text-anchor": "end" });
      this.nullLab = txt(this.ng, px, ny + 48, C2.null.length + " random · RMS " + C2.rms.toFixed(1), { class: "tag", "text-anchor": "start" });
    },
    tick: function (t) {
      var G = this.G, self = this;
      G.flow(t);
      op(this.vg, seg(t, 1.8, 2.3));
      // injection, then the steered residual above the steering layer
      var k = ease(seg(t, 3.4, 3.9));
      drawOn(this.inj, k); op(this.inj, k > 0 ? 1 : 0); op(this.injLabel, k);
      op(this.ring, seg(t, 3.6, 3.9));
      this.up.forEach(function (r, i) { G.heat(r, lastC, 1, 0.75 * seg(t, 3.9 + i * 0.12, 4.2 + i * 0.12) * (r === self.li ? 1 : 0.7)); });
      // the recorded strengths, in order (values between them were not measured, so the counter steps, it does not glide)
      var idx = t < 4.0 ? 0 : t < 4.5 ? 1 : t < 5.0 ? 2 : 3;
      idx = Math.min(idx, steerSteps.length - 1);
      var s = steerSteps[idx], prev = steerSteps[Math.max(0, idx - 1)];
      var morph = idx === steerSteps.length - 1 ? seg(t, 5.0, 5.35) : 0;
      this.alpha.textContent = "α = " + s[0];
      this.tokA.textContent = vis(prev[2] !== s[2] ? prev[2] : s[2]);
      this.tokB.textContent = vis(s[2]);
      var same = s[2] === prev[2], m = ease(morph);
      op(this.tokA, same ? 1 : 1 - seg(morph, 0, 0.6)); op(this.tokB, same ? 0 : seg(morph, 0.4, 1));
      set(this.tokA, "transform", same ? "translate(0px,0px)" : "translate(0px," + (-10 * m).toFixed(1) + "px)");
      set(this.tokB, "transform", same ? "translate(0px,10px)" : "translate(0px," + (10 * (1 - m)).toFixed(1) + "px)");
      set(this.tokA, "class", "tag big" + (s[2] === prev[2] && idx === steerSteps.length - 1 ? " acc" : ""));
      this.metric.textContent = sgn(s[1], 1);
      // the null: 20 random directions spray out from 0 and settle as faint dots; the real one lands far right
      var nk = ease(seg(t, 6.6, 7.6));
      this.nullDots.forEach(function (d, i) {
        var kk = ease(seg(t, 6.6 + i * 0.02, 7.5 + i * 0.02));
        var spread = Math.sin(kk * Math.PI) * 10;
        set(d.e, "cx", (self.x0 + (d.x - self.x0) * kk + Math.cos(d.a0) * spread).toFixed(1));
        set(d.e, "cy", (d.y + Math.sin(d.a0) * spread).toFixed(1));
        op(d.e, t < 6.6 ? 0 : 1 - 0.55 * seg(t, 7.6, 8.4));
      });
      op(this.rms, seg(t, 7.6, 8.2) * 0.9); op(this.nullLab, seg(t, 7.8, 8.2));
      var rk = ease(seg(t, 7.2, 8.0));
      set(this.real, "cx", (this.x0 + (this.realX - this.x0) * rk).toFixed(1)); set(this.real, "cy", String(this.realY));
      op(this.real, t < 7.2 ? 0 : 1); op(this.realLab, seg(t, 7.9, 8.2));
      op(this.ng, t < 6.2 ? 0.0 : 1);
      void nk;
    }
  };

  /* ---------------- scene 3: edit weights (edit_apply, edit_eval, edit_rollback) ---------------- */
  var GT = Q.gate, AP = GT.apply;
  var CHECK = [["target delta", "margin drop ≥ 1"], ["target CI", "CI excludes 0"], ["control ratio", "≥ 3× random"], ["mean KL [neutral]", "KL neutral ≤ 0.1"],
    ["mean KL [chat]", "KL chat ≤ 0.1"], ["mean KL [agent]", "KL agent ≤ 0.1"], ["capability", "capability cap 5% (lost " + (D.qwen ? D.qwen.gate.capability.n_lost + "/" + D.qwen.gate.capability.n_items : "") + ")"]];
  var checks = GT.checks.map(function (c) {
    var m = CHECK.filter(function (k) { return c.check.indexOf(k[0]) === 0; })[0];
    return { name: m ? m[1] : c.check, pass: c.pass };
  });
  var maxKL = Math.max.apply(null, Object.keys(GT.kl).map(function (k) { return GT.kl[k]; }));
  var s3 = {
    label: "Edit weights", link: ["#edits", "Weight-space editing"], cases: 3, duration: 10, src: qsrc,
    steps: [
      { at: 0, think: "Does L" + best[0] + "H" + best[1] + " matter beyond two prompts? Zero it in the weights.",
        cmd: "interpctl edit_apply name=mover kind=scale param=o_proj layer=" + best[0] + " head=" + best[1] + " factor=0", resAt: 2.0,
        res: "1 edit · " + AP.n_changed.toLocaleString("en-US") + " weights of o_proj · ‖ΔW‖/‖W‖ = " + AP.rel.toFixed(1), time: Q.timings.edit_apply },
      { at: 2.6, think: "Gate it: " + GT.n + " held-out landmarks, a same-norm random edit, KL, capability.",
        cmd: "interpctl edit_eval name=mover dataset=landmarks_gate control=random thresholds=…", resAt: 6.0,
        res: "Δ margin <b>" + sgn(GT.delta, 2) + "</b> (" + GT.ratio.toFixed(0) + "× random) · KL ≤ " + maxKL.toFixed(3) + " · capability −" + GT.capability.n_lost + "/" + GT.capability.n_items +
          " → <b class=\"bad\">" + esc(GT.verdict) + "</b>", time: Q.timings.edit_eval },
      { at: 7.0, cmd: "interpctl edit_rollback name=mover", resAt: 8.0, res: "bit_exact_base: <b>" + Q.inert.rollback_bit_exact + "</b>", time: Q.timings.edit_rollback }
    ],
    build: function (g, L) {
      var G = this.G = qwenGrid(g, L);
      var li = P.layers.indexOf(best[0]), y = G.Y(li);
      this.rowBox = el("rect", { x: G.x0 - 3, y: y - 1.5, width: G.right - G.x0 + 6, height: G.rh + 3, rx: 2, class: "ring" }, G.over);
      var R = L.panel, two = R.w > 300, px = R.x + (L.narrow ? 12 : 14), pw = R.w - (L.narrow ? 24 : 14);
      var cw = two ? pw * 0.5 - 8 : pw;
      // the weight tile: L20H13's 128 columns of o_proj, drawn as a region (zeroed by the edit, restored by the rollback)
      var ty = L.narrow ? R.y + 18 : R.y + 40, th = L.narrow ? 46 : 54, cols = 24, rws = 6, tw = Math.min(cw - 10, 190);
      title(g, px, ty - 7, "L" + best[0] + "H" + best[1] + " · o_proj" + (two ? "" : "[:, " + AP.cols.start + ":" + AP.cols.end + "]"));
      this.tile = [];
      for (var i = 0; i < rws; i++) for (var j = 0; j < cols; j++) {
        var e = el("rect", { x: px + j * tw / cols + 0.5, y: ty + i * th / rws + 0.5, width: tw / cols - 1, height: th / rws - 1, class: "wt" }, g);
        this.tile.push({ e: e, v: i % 2 ? 0.5 : 0.62 });  // uniform: the tile stands for the region, not its values
      }
      this.times = txt(g, px + tw / 2, ty + th / 2 + 5, "× 0", { class: "tag big bad", "text-anchor": "middle" });
      this.exact = txt(g, px + tw, ty + th + 14, "rolled back · bit-exact", { class: "tag acc", "text-anchor": "end" });
      // connector from the layer row to the tile
      this.conn = el("path", { d: L.narrow ? "M0 0"
        : "M" + (G.right + 4) + " " + (y + G.rh / 2) + " C" + (px - 4) + " " + (y + G.rh / 2) + " " + (px - 10) + " " + (ty + th / 2) + " " + px + " " + (ty + th / 2),
        class: "link", pathLength: 1, "stroke-dashoffset": 1 }, g);
      // the gauge: |Δ margin| of this edit vs a same-norm random edit, linear scale
      var gy = ty + th + 34, gw = tw;
      this.gauge = el("g", {}, g);
      title(this.gauge, px, gy, "|Δ margin|, " + GT.n + " landmarks");
      var mx = Math.abs(GT.delta);
      this.barE = el("rect", { x: px, y: gy + 8, height: 8, rx: 2, width: 0, class: "bar-e" }, this.gauge);
      this.barR = el("rect", { x: px, y: gy + 22, height: 8, rx: 2, width: 0, class: "bar-r" }, this.gauge);
      this.barEw = gw * 0.56; this.barRw = Math.max(1, gw * 0.56 * Math.abs(GT.control_delta) / mx);
      txt(this.gauge, px + gw * 0.56 + 6, gy + 16, "edit " + Math.abs(GT.delta).toFixed(2), { class: "tag" });
      txt(this.gauge, px + this.barRw + 6, gy + 30, "random " + Math.abs(GT.control_delta).toFixed(3) + " · " + GT.ratio.toFixed(0) + "×", { class: "tag" });
      // the checklist
      var cx = two ? px + cw + 16 : px, cy = two ? ty - 4 : gy + 50, rowH = L.narrow ? 14 : 16;
      this.checks = checks.map(function (c, i) {
        var gg = el("g", {}, g);
        txt(gg, cx, cy + i * rowH, c.pass ? "✓" : "✕", { class: "tag " + (c.pass ? "good" : "bad") });
        txt(gg, cx + 14, cy + i * rowH, c.name, { class: "tag" + (c.pass ? "" : " bad") });
        return gg;
      });
      var sy = cy + checks.length * rowH + (two ? 8 : 14);
      this.stamp = el("g", { class: "stamp" }, g);
      var sw = 74;
      el("rect", { x: cx, y: sy - 15, width: sw, height: 22, rx: 3 }, this.stamp);
      txt(this.stamp, cx + sw / 2, sy, GT.verdict.toUpperCase(), { "text-anchor": "middle" });
      this.stamp.setAttribute("transform", "rotate(-6 " + (cx + sw / 2) + " " + sy + ")");
    },
    tick: function (t) {
      var G = this.G, self = this;
      G.flow(t);
      op(this.rowBox, seg(t, 0.3, 0.8));
      drawOn(this.conn, ease(seg(t, 0.6, 1.4))); op(this.conn, t > 0.6 ? 1 : 0);
      // zero, then restore on rollback
      var z = ease(seg(t, 1.4, 2.0)) * (1 - ease(seg(t, 7.6, 8.3)));
      this.tile.forEach(function (c) { op(c.e, 0.12 + (1 - z) * 0.88 * c.v); });
      op(this.times, z); op(this.exact, seg(t, 8.0, 8.4));
      op(this.gauge, seg(t, 3.0, 3.3));
      set(this.barE, "width", String((this.barEw * ease(seg(t, 3.2, 4.2))).toFixed(1)));
      set(this.barR, "width", String((this.barRw * ease(seg(t, 3.2, 4.2))).toFixed(1)));
      this.checks.forEach(function (c, i) { op(c, seg(t, 4.3 + i * 0.22, 4.5 + i * 0.22)); });
      var st = seg(t, 6.0, 6.25);
      op(this.stamp, st);
      void self;
    }
  };

  /* ---------------- scene 4: diff a fine-tune (edit_from_model, diff_run) ---------------- */
  var s4 = !DF ? null : (function () {
    var FM = DF.from_model, PL = DF.per_layer, nL = DF.layers;
    var peak = PL.reduce(function (a, r) { return r[1] > a[1] ? r : a; });
    var topMod = Object.keys(FM.per_module)[0];
    var who = DF.per_ctx.filter(function (c) { return c.ctx === "who"; })[0] || DF.per_ctx[0];
    var wMax = Math.max.apply(null, FM.per_layer.map(function (r) { return r[1]; }));
    var hMax = Math.max.apply(null, PL.map(function (r) { return r[1]; }));
    var short = function (m) { return m.split("/")[1]; };
    return {
      label: "Diff", link: ["#diff", "Model diffing"], cases: 0, duration: 10,
      src: "replays recorded results · " + short(DF.base) + " → " + short(DF.src) + " · " + DF.dtype.replace("float", "fp"),
      steps: [
        { at: 0, think: "What did post-training change in the weights?", cmd: "interpctl edit_from_model src=" + DF.src + " name=post", resAt: 2.8,
          res: FM.n_changed + " tensors changed · ‖ΔW‖/‖W‖ = <b>" + FM.rel_total.toFixed(2) + "</b> overall, largest in " + topMod + " (" + FM.per_module[topMod].toFixed(2) + ")",
          time: DF.timings.from_model },
        { at: 3.4, think: "And in the forward pass, on four prompts?", cmd: "interpctl diff_run ctxs='[\"capital\",\"who\",\"phish\",\"fact\"]' save_dirs=ft", resAt: 5.6,
          res: "KL <b>" + DF.kl.mean.toFixed(1) + "</b> nats/token (max " + DF.kl.max.toFixed(1) + ") · residual change peaks at L" + peak[0] + " (" + peak[1].toFixed(2) + ")",
          time: DF.timings.diff_run },
        { at: 8.0, cmd: "interpctl edit_rollback name=post", resAt: 8.8, res: "bit_exact_base: <b>" + DF.rollback_bit_exact + "</b>", time: DF.timings.edit_rollback }
      ],
      build: function (g, L) {
        var R = L.grid, left = 30, top = 52, bottom = 26, H = R.h - top - bottom, rh = H / nL;
        var w = R.w - left - 18, tw = w * 0.27, sw = w * 0.1, gap = w * 0.05;
        var xb = R.x + left, xp = xb + tw + gap * 1.6, xw = xp + tw + gap, xh = xw + sw + gap * 0.6;
        var Y = function (l) { return R.y + top + (nL - 1 - l) * rh; };
        var self = this;
        this.Y = Y; this.rh = rh;
        [0, 10, 20, nL - 1].forEach(function (l) { txt(g, xb - 7, Y(l) + rh / 2 + 3.5, "L" + l, { class: "lbl", "text-anchor": "end" }); });
        txt(g, xb + tw / 2, R.y + R.h - 8, "base", { class: "lbl", "text-anchor": "middle" });
        txt(g, xp + tw / 2, R.y + R.h - 8, "post-trained", { class: "lbl", "text-anchor": "middle" });
        txt(g, xw + sw / 2, R.y + R.h - 8, "ΔW", { class: "lbl", "text-anchor": "middle" });
        txt(g, xh + sw / 2, R.y + R.h - 8, "Δh", { class: "lbl", "text-anchor": "middle" });
        this.post = []; this.wcells = []; this.hcells = [];
        for (var l = 0; l < nL; l++) {
          el("rect", { x: xb, y: Y(l) + 0.8, width: tw, height: rh - 1.6, rx: 1.5, class: "hc" }, g);
          el("rect", { x: xp, y: Y(l) + 0.8, width: tw, height: rh - 1.6, rx: 1.5, class: "hc" }, g);
          var p = el("rect", { x: xp, y: Y(l) + 0.8, width: tw, height: rh - 1.6, rx: 1.5, class: "ha" }, g);
          p.style.opacity = 0; this.post.push(p);
          el("rect", { x: xw, y: Y(l) + 0.8, width: sw, height: rh - 1.6, rx: 1, class: "hc" }, g);
          var wv = FM.per_layer[l] ? FM.per_layer[l][1] : 0, hv = PL[l][1];
          var a = el("rect", { x: xw, y: Y(l) + 0.8, width: sw, height: rh - 1.6, rx: 1, class: "ha",
            "data-tip": "<b>layer " + l + "</b><br>weights ‖ΔW‖/‖W‖ " + wv.toFixed(3) }, g);
          a.style.opacity = 0; this.wcells.push([a, wv]);
          el("rect", { x: xh, y: Y(l) + 0.8, width: sw, height: rh - 1.6, rx: 1, class: "hc" }, g);
          var b = el("rect", { x: xh, y: Y(l) + 0.8, width: sw, height: rh - 1.6, rx: 1, class: "hp",
            "data-tip": "<b>layer " + l + "</b><br>residual ‖Δh‖/‖h‖ " + hv.toFixed(3) + "<br>cos " + PL[l][2].toFixed(3) }, g);
          b.style.opacity = 0; this.hcells.push([b, hv]);
        }
        // stream between the towers: the same input flows through both
        this.streams = [xb + tw / 2, xp + tw / 2].map(function (x) { return el("line", { x1: x, x2: x, y1: Y(0) + rh + 4, y2: Y(nL - 1) - 4, class: "stream" }, g); });
        this.peak = txt(g, xh + sw + 4, Y(peak[0]) + rh / 2 + 3.5, peak[1].toFixed(2), { class: "tag" });
        this.wlab = txt(g, xw + sw / 2, Y(nL - 1) - 6, "", { class: "tag", "text-anchor": "middle" });
        // next token after "Hi! Who are you?" under each model
        var ty = R.y + 16;
        txt(g, xb, ty, "chat: “Hi! Who are you?” →", { class: "lbl" });
        var p0 = who.base[0], p1 = who.post[0];
        this.tb = txt(g, xb + tw / 2, ty + 18, vis(p0[0]) + " " + Math.exp(p0[1]).toFixed(2), { class: "tag", "text-anchor": "middle" });
        this.tp = txt(g, xp + tw / 2, ty + 18, vis(p1[0]) + " " + Math.exp(p1[1]).toFixed(2), { class: "tag big acc", "text-anchor": "middle" });
        // promoted / suppressed tokens drift out of the post-trained model into the panel
        var P2 = L.panel, px = P2.x + (L.narrow ? 12 : 14), pw = P2.w - (L.narrow ? 24 : 14), y0 = L.narrow ? P2.y + 12 : P2.y + 44;
        var side = pw > 300, n = side ? 6 : 5, lh = side ? 15 : 17, ox = xp + tw / 2, oy = Y(nL - 1);
        var c2x = side ? px + pw / 2 : px, c2y = side ? y0 : y0 + 26 + n * lh;
        this.hdr = el("g", {}, g);
        txt(this.hdr, px, y0, "promoted · mean Δp", { class: "lbl" });
        txt(this.hdr, c2x, c2y, "suppressed", { class: "lbl" });
        function chip(tok, v, i, cls, cx, cy) {
          var e = txt(g, 0, 0, vis(tok), { class: "tag " + cls });
          var n2 = txt(g, 0, 0, (v > 0 ? "+" : "−") + Math.abs(v).toFixed(3), { class: "tag", "text-anchor": "end" });
          return { e: e, n: n2, x: cx, y: cy + 18 + i * lh, w: (side ? pw / 2 : pw) - 14, ox: ox, oy: oy, i: i };
        }
        this.chips = DF.promoted.slice(0, n).map(function (r, i) { return chip(r[0], r[1], i, "tok-pos", px, y0); })
          .concat(DF.suppressed.slice(0, n).map(function (r, i) { return chip(r[0], r[1], i, "tok-neg", c2x, c2y); }));
        void self;
      },
      tick: function (t) {
        var self = this;
        this.streams.forEach(function (s) { set(s, "stroke-dashoffset", String((-t * 14).toFixed(1))); });
        // weights: the diff loads layer by layer; the post-trained tower takes on its change
        var f = seg(t, 1.0, 2.8) * (nL + 1);
        this.wcells.forEach(function (c, l) { var k = clamp(f - l, 0, 1); op(c[0], k * heatOp(c[1], wMax)); op(self.post[l], k * 0.35 * heatOp(c[1], wMax)); });
        this.wlab.textContent = "max " + wMax.toFixed(2); op(this.wlab, seg(t, 2.6, 3.0));
        var h = seg(t, 4.2, 5.6) * (nL + 1);
        this.hcells.forEach(function (c, l) { op(c[0], clamp(h - l, 0, 1) * heatOp(c[1], hMax)); });
        op(this.peak, seg(t, 5.4, 5.8));
        op(this.tb, seg(t, 4.4, 4.8)); op(this.tp, seg(t, 5.2, 5.6));
        op(this.hdr, seg(t, 5.8, 6.2));
        this.chips.forEach(function (c, i) {
          var k = ease(seg(t, 5.9 + (i % 8) * 0.12, 6.9 + (i % 8) * 0.12));
          var x = c.ox + (c.x - c.ox) * k, y = (c.oy + (c.y - c.oy) * k).toFixed(1);
          set(c.e, "x", x.toFixed(1)); set(c.e, "y", y); set(c.n, "x", (x + c.w).toFixed(1)); set(c.n, "y", y);
          op(c.e, seg(k, 0.45, 1)); op(c.n, seg(k, 0.8, 1));
        });
      }
    };
  })();

  /* ---------------- scene 5: linear attention (Mamba2 patch_sweep, state_attn) ---------------- */
  var s5 = !MB ? null : (function () {
    var MP = MB.patch_sweep, mt = MB.tokens_red.tokens.map(function (x) { return x[1]; }), ml = MP.pos.length - 1;
    var qpos = mt.lastIndexOf(" red");
    var moveL = MP.layers[MP.recovery.findIndex(function (r) { return r[ml] >= 0.5; })];
    var leaveL = MP.layers[MP.recovery.findIndex(function (r) { return r[qpos] < 0.6; })];
    var SA = MB.state_attn_all, PH = SA.per_head;
    var maxErr = Math.max.apply(null, PH.map(function (h) { return h.recon_rel_err; }));
    var dMax = Math.max.apply(null, PH.map(function (h) { return Math.abs(h.dla_sum); }));
    var dGap = Math.max.apply(null, PH.map(function (h) { return Math.abs(h.dla_sum - h.dla_actual); }));
    var keyTok = function (c) { return c === qpos || c === ml || /^ \d/.test(mt[c]) || mt[c] === " red" || mt[c] === " blue"; };
    var nL = MP.layers.length;
    return {
      label: "Recurrent", link: ["#linear", "Recurrent models"], cases: 5, duration: 9.5,
      src: "replays recorded results · " + MB.info.model.split("/")[1].replace("-hf", "") + " · fp32",
      steps: [
        { at: 0, think: "A recurrent model holds both door codes in its state. Where does the query go?",
          cmd: "interpctl patch_sweep src=red dst=blue site=resid pos='[0,…," + ml + "]'", resAt: 3.8,
          res: "“red” carries it through L" + (leaveL - 1) + "; the last token from L" + moveL + " · " + (nL * MP.pos.length) + " patched forwards",
          time: MB.timings.patch_sweep },
        { at: 4.4, think: "Rewrite each head's recurrent state as a sum over source tokens.", cmd: "interpctl state_attn ctx=red layer=" + SA.layer + " head=all", resAt: 6.8,
          res: PH.length + " heads · reconstruction error <b>" + (maxErr === 0 ? "0.0" : maxErr.toExponential(1)) + "</b> · attributions sum to each head's DLA " + (dGap === 0 ? "exactly" : "within " + dGap.toExponential(1)),
          time: MB.timings.state_attn_all }
      ],
      build: function (g, L) {
        var G = this.G = modelGrid(g, L.grid, {
          rows: nL, cols: MP.pos.length, toks: mt, rowTicks: [0, 16, 32, nL - 1], labelCol: keyTok, ink: function (c) { return c === qpos; },
          streamEvery: 3, top: 34, bottom: 46,
          tip: function (r, c) { return "<b>layer " + MP.layers[r] + "</b> · " + esc(vis(mt[c])) + "<br>patch recovery " + MP.recovery[r][c].toFixed(3); }
        });
        this.front = frontLine(G.over);
        txt(g, G.x0, G.yt - 14, MB.info.layers + " SSD layers × " + mt.length + " tokens", { class: "lbl" });
        // panel: the recurrence (schematic), then the 64 heads of one layer with their recorded logit effects
        var R = L.panel, px = R.x + (L.narrow ? 12 : 14), pw = R.w - (L.narrow ? 24 : 14);
        var y0 = L.narrow ? R.y + 12 : R.y + 40;
        this.eq = el("g", {}, g);
        txt(this.eq, px, y0, "each head's state, per token:", { class: "lbl" });
        txt(this.eq, px, y0 + 18, "h_t = a_t h_t−1 + B_t x_tᵀ", { class: "tag" });
        txt(this.eq, px, y0 + 34, "y_t = Σ_j C_t·B_j ∏a · x_j", { class: "tag acc" });
        // the state matrix, schematic: rows light as the scan passes each token
        var sx = px + pw - 58, sy = y0 - 10, n = 6, cs = 8;
        this.state = [];
        if (pw > 230) for (var i = 0; i < n; i++) for (var j = 0; j < n; j++) {
          var e = el("rect", { x: sx + j * cs, y: sy + i * cs, width: cs - 1.5, height: cs - 1.5, rx: 1, class: "ha" }, this.eq);
          this.state.push({ e: e, v: rnd(i * 7 + j) });
        }
        var hy = y0 + (L.narrow ? 64 : 70), cols = L.narrow ? 16 : 8, cs2 = Math.min(L.narrow ? 18 : 20, (pw - 4) / cols);
        this.hg = el("g", {}, g);
        txt(this.hg, px, hy - 8, "L" + SA.layer + " · " + PH.length + " heads · DLA", { class: "lbl" });
        this.heads = PH.map(function (h, i) {
          var x = px + (i % cols) * cs2, y = hy + Math.floor(i / cols) * cs2;
          el("rect", { x: x + 1, y: y + 1, width: cs2 - 2, height: cs2 - 2, rx: 1.5, class: "hc" }, this.hg);
          var e = el("rect", { x: x + 1, y: y + 1, width: cs2 - 2, height: cs2 - 2, rx: 1.5, class: h.dla_sum < 0 ? "hn" : "hp",
            "data-tip": "<b>head " + h.head + "</b><br>reconstruction error " + h.recon_rel_err + "<br>DLA " + h.dla_sum.toFixed(4) }, this.hg);
          var ok = el("rect", { x: x + 0.5, y: y + 0.5, width: cs2 - 1, height: cs2 - 1, rx: 2, class: "okring" }, this.hg);
          return { e: e, ok: ok, v: h.dla_sum, i: i };
        }, this);
        var rows = Math.ceil(PH.length / cols);
        this.err = txt(this.hg, px, hy + rows * cs2 + 16, "recon. error " + (maxErr === 0 ? "0.0" : maxErr.toExponential(1)) + " · " + PH.length + "/" + PH.length, { class: "tag acc" });
      },
      tick: function (t) {
        var G = this.G, self = this;
        G.flow(t);
        var front = wave(G, MP.recovery, t, 1.0, 3.8, 1);
        placeFront(this.front, G, front, nL);
        op(this.eq, seg(t, 0.4, 0.9));
        var scan = (t * 0.9) % 1;
        this.state.forEach(function (s, i) { op(s.e, 0.15 + 0.6 * s.v * (0.5 + 0.5 * Math.sin(scan * Math.PI * 2 + i * 0.7))); });
        op(this.hg, seg(t, 5.0, 5.4));
        this.heads.forEach(function (h) {
          op(h.e, seg(t, 5.2 + h.i * 0.012, 5.6 + h.i * 0.012) * heatOp(h.v, dMax));
          op(h.ok, 0.6 * seg(t, 6.4 + h.i * 0.006, 6.7 + h.i * 0.006));
        });
        op(this.err, seg(t, 6.8, 7.2));
        void self;
      }
    };
  })();

  var scenes = [s1, s2, s3, s4, s5].filter(Boolean);

  /* ---------------- player ---------------- */
  var bar = root.querySelector(".scenes"), host = root.querySelector(".stage-svg"), agent = root.querySelector(".agent");
  var foot = root.querySelector(".stage-src"), aSec = root.querySelector(".stage-sec"), aCase = root.querySelector(".stage-case");
  var pauseBtn = root.querySelector(".stage-pause");
  var cur = 0, t = 0, playing = !REDUCED, hover = false, visible = false, last = null, raf = 0, svgEl = null, gScene = null, W = 0;

  bar.innerHTML = scenes.map(function (s, i) {
    return '<button type="button" role="tab" class="scene-btn" aria-selected="false" data-i="' + i + '" id="scene-' + i + '" aria-controls="stage-view">' +
      '<span class="l">' + esc(s.label) + '</span><span class="bar"><i></i></span></button>';
  }).join("");
  var btns = Array.prototype.slice.call(bar.querySelectorAll(".scene-btn"));
  btns.forEach(function (b, i) {
    b.addEventListener("click", function () { go(i, true); });
    b.addEventListener("keydown", function (e) {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        var j = (i + (e.key === "ArrowRight" ? 1 : -1) + scenes.length) % scenes.length;
        go(j, true); btns[j].focus();
      }
    });
  });

  /* ---------------- "Agent" mode: the same scenes, faster, with a running log of every call instead of typing ---------------- */
  var mode = "hand", SPEED = 2.2, LOG_LINES = 3;
  var logBox = document.createElement("div");
  logBox.className = "alog"; logBox.hidden = true; logBox.setAttribute("aria-live", "off");
  agent.parentNode.insertBefore(logBox, agent);
  var priorCalls = function (k) { return scenes.slice(0, k).reduce(function (a, sc) { return a + sc.steps.length; }, 0); };
  var totalCalls = priorCalls(scenes.length);
  function renderLog(s, tt) {
    var lines = [];
    for (var k = Math.max(0, cur - 1); k < cur; k++) scenes[k].steps.forEach(function (st) { lines.push([st, true]); });
    s.steps.forEach(function (st) { if (REDUCED || tt >= st.at) lines.push([st, REDUCED || tt >= st.resAt]); });
    var n = priorCalls(cur) + s.steps.filter(function (st) { return REDUCED || tt >= st.at; }).length;
    put(logBox, "log", lines.slice(-LOG_LINES).map(function (p) {
      var st = p[0];
      return '<div class="ll"><span class="p">$ </span><span class="lc">' + esc(st.cmd.replace(/^interpctl /, "")) + '</span><span class="tm">' +
        (p[1] ? st.time.toFixed(1) + " s" : "…") + '</span><span class="lr">' + (p[1] ? "→ " + st.res : '<span class="tm">running</span>') + "</span></div>";
    }).join("") + '<div class="lcount"><b>' + n + "</b> of " + totalCalls + " calls · every call logged to journal.jsonl</div>");
  }
  function setMode(m) {
    if (m === mode) return;
    mode = m;
    root.classList.toggle("agent-mode", m === "agent");
    logBox.hidden = m !== "agent";
    modeBtns.forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.mode === m)); });
    document.querySelectorAll(".who[data-mode]").forEach(function (w) { w.classList.toggle("on", w.dataset.mode === m); });
    go(cur);
    playing = !REDUCED; syncPause(); kick();
  }
  var modeEl = document.createElement("div");
  modeEl.className = "mode-seg"; modeEl.setAttribute("role", "group"); modeEl.setAttribute("aria-label", "Who runs the commands");
  modeEl.innerHTML = '<button type="button" data-mode="agent" aria-pressed="false">Agent</button><button type="button" data-mode="hand" aria-pressed="true">By hand</button>';
  bar.parentNode.insertBefore(modeEl, bar);
  var modeBtns = Array.prototype.slice.call(modeEl.querySelectorAll("button"));
  modeBtns.forEach(function (b) { b.addEventListener("click", function () { setMode(b.dataset.mode); }); });
  document.querySelectorAll(".who[data-mode]").forEach(function (w) {
    w.addEventListener("click", function () { setMode(w.dataset.mode); });
    w.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setMode(w.dataset.mode); } });
  });

  function layout(w) {
    var narrow = w < 500, H = narrow ? 470 : 350;
    if (!narrow) {
      var pw = Math.round(w * 0.37);
      return { W: w, H: H, narrow: false, grid: { x: 0, y: 0, w: w - pw, h: H }, panel: { x: w - pw, y: 0, w: pw, h: H } };
    }
    return { W: w, H: H, narrow: true, grid: { x: 0, y: 0, w: w, h: 290 }, panel: { x: 0, y: 296, w: w, h: H - 296 } };
  }
  function build() {
    W = Math.max(300, Math.round(host.clientWidth || 560));
    var L = layout(W);
    host.innerHTML = "";
    svgEl = el("svg", { viewBox: "0 0 " + L.W + " " + L.H, id: "stage-view", role: "img", "aria-label": scenes[cur].label + ": " + scenes[cur].steps.map(function (s) { return s.cmd.replace(/^interpctl /, ""); }).join("; ") });
    var defs = el("defs", {}, svgEl), mk = el("marker", { id: "st-ah", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 z", class: "ah" }, mk);
    gScene = el("g", {}, svgEl);
    scenes[cur].build(gScene, L);
    host.appendChild(svgEl);
  }

  // the agent line: thought, typed command, result; a pure function of t like the scene
  var aThink = agent.querySelector(".a-think"), aCmd = agent.querySelector(".a-cmd"), aRes = agent.querySelector(".a-res");
  var shown = {};
  function put(node, key, html) { if (shown[key] !== html) { shown[key] = html; node.innerHTML = html; } }
  function renderAgent(s, tt) {
    if (REDUCED) {
      put(aThink, "think", s.steps.map(function (st) { return st.think ? "# " + esc(st.think) : ""; }).filter(Boolean).slice(0, 1).join(""));
      put(aCmd, "cmd", s.steps.map(function (st) { return '<span class="p">$ </span>' + esc(st.cmd) + '<br><span class="r">→ ' + st.res + ' <span class="tm">· ' + st.time.toFixed(1) + " s</span></span>"; }).join("<br>"));
      put(aRes, "res", "");
      return;
    }
    var k = 0;
    for (var i = 0; i < s.steps.length; i++) if (tt >= s.steps[i].at) k = i;
    var st = s.steps[k], think = st.think || (k > 0 ? s.steps[k - 1].think : "");
    put(aThink, "think", think ? "# " + esc(think) : "");
    var n = Math.max(0, Math.floor((tt - st.at - 0.35) * 80));
    var typed = st.cmd.slice(0, n), typing = n < st.cmd.length;
    put(aCmd, "cmd", '<span class="p">$ </span>' + esc(typed) + (typing || tt < st.resAt ? '<span class="caret"></span>' : ""));
    put(aRes, "res", tt >= st.resAt ? "→ " + st.res + ' <span class="tm">· ' + st.time.toFixed(1) + " s</span>" : (typing ? "" : '<span class="tm">running…</span>'));
  }
  function render() {
    var s = scenes[cur], tt = REDUCED ? s.duration : t;
    s.tick(tt);
    if (mode === "agent") renderLog(s, tt); else renderAgent(s, tt);
    if (!REDUCED) op(gScene, Math.min(seg(tt, 0, 0.35), 1 - seg(tt, s.duration - 0.35, s.duration)));
    var i = btns[cur].querySelector(".bar i");
    i.style.transform = "scaleX(" + (REDUCED ? 1 : (tt / s.duration).toFixed(4)) + ")";
  }
  function go(i, user) {
    cur = (i + scenes.length) % scenes.length;
    t = 0; shown = {};
    var s = scenes[cur];
    btns.forEach(function (b, k) {
      b.setAttribute("aria-selected", String(k === cur));
      b.tabIndex = k === cur ? 0 : -1;
      b.querySelector(".bar i").style.transform = "scaleX(0)";
    });
    foot.textContent = s.src;
    aSec.href = s.link[0]; aSec.textContent = s.link[1] + " →";
    aSec.hidden = s.cases && s.link[0].indexOf("#case") === 0;
    if (s.cases) { aCase.hidden = false; aCase.href = "#case" + s.cases; aCase.setAttribute("data-case", String(s.cases)); aCase.textContent = "Case 0" + s.cases + " →"; }
    else aCase.hidden = true;
    if (s.cases && s.link[0].indexOf("#case") === 0) aCase.textContent = s.link[1] + " →";
    if (mode === "agent") { aSec.hidden = false; aSec.href = "#cases"; aSec.textContent = "See the worked examples →"; aCase.hidden = true; }
    build();
    render();
    if (user && !REDUCED) { playing = true; syncPause(); }
    kick();
  }
  function running() { return playing && !hover && visible && !document.hidden && !REDUCED; }
  function frame(now) {
    raf = 0;
    if (!running()) { last = null; return; }
    var dt = last != null ? Math.min(0.1, (now - last) / 1000) : 0;
    last = now;
    t += dt * (mode === "agent" ? SPEED : 1);
    if (t >= scenes[cur].duration) { go(cur + 1); return; }
    render();
    raf = requestAnimationFrame(frame);
  }
  function kick() { if (running() && !raf) { last = null; raf = requestAnimationFrame(frame); } }
  function syncPause() {
    pauseBtn.setAttribute("aria-label", playing ? "Pause the animation" : "Play the animation");
    pauseBtn.setAttribute("aria-pressed", String(!playing));
    pauseBtn.classList.toggle("paused", !playing);
    root.classList.toggle("is-paused", !playing || hover);
  }
  pauseBtn.addEventListener("click", function () { playing = !playing; syncPause(); kick(); });
  if (REDUCED) { pauseBtn.hidden = true; root.classList.add("reduced"); }
  // pause while the reader is looking at it (pointer or keyboard focus inside)
  root.addEventListener("pointerenter", function (e) { if (e.pointerType === "mouse") { hover = true; syncPause(); } });
  root.addEventListener("pointerleave", function () { hover = false; syncPause(); kick(); });
  root.addEventListener("focusin", function () { hover = true; syncPause(); });
  root.addEventListener("focusout", function (e) { if (!root.contains(e.relatedTarget)) { hover = false; syncPause(); kick(); } });
  document.addEventListener("visibilitychange", kick);
  if ("IntersectionObserver" in window) {
    new IntersectionObserver(function (es) { visible = es[0].isIntersecting; kick(); }, { threshold: 0.15 }).observe(root);
  } else visible = true;
  if ("ResizeObserver" in window) {
    new ResizeObserver(function () {
      var w = Math.round(host.clientWidth);
      if (w && Math.abs(w - W) > 4) { build(); render(); }
    }).observe(host);
  }
  // printing: a finished, fully visible frame of the first scene instead of whatever frame was playing
  var wasPlaying = null;
  window.addEventListener("beforeprint", function () {
    wasPlaying = playing; go(0); playing = false; syncPause();
    t = Math.max(0, scenes[0].duration - 0.5); render(); op(gScene, 1);
  });
  window.addEventListener("afterprint", function () { if (wasPlaying) { playing = true; syncPause(); kick(); } });
  // for tests and screenshots: jump to scene i at time tt, paused
  window.interpctlStage = { go: function (i, tt) { go(i); playing = false; syncPause(); if (tt != null) { t = tt; render(); } }, scenes: scenes.length,
    state: function () { return { scene: cur, t: +t.toFixed(2), running: running() }; } };
  go(0);
  syncPause();
  setMode("agent");  // agents are the intended way to drive interpctl
})();
