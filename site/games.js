/* Mirror World page: renders recorded interpctl results from games-data.js (window.GAMES). No model calls. */
(function () {
  "use strict";
  const G = window.GAMES;
  const NS = "http://www.w3.org/2000/svg";
  const SCALES = ["0", "0.5", "1", "1.5", "2", "2.5", "3"];
  const DIRS = { up: [0, 1], down: [0, -1], left: [-1, 0], right: [1, 0] };
  const reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const el = (tag, attrs, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };
  const fmt = (x, d = 2) => (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(d);

  // theme toggle (same key as the main page)
  const tb = document.getElementById("theme");
  if (tb) tb.addEventListener("click", () => {
    const root = document.documentElement;
    const dark = root.getAttribute("data-theme") ? root.getAttribute("data-theme") === "dark"
      : window.matchMedia("(prefers-color-scheme: dark)").matches;
    const next = dark ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("theme", next); } catch (e) {}
  });

  // ---------- boards ----------
  const N = 7, PAD = 22, CS = (330 - PAD - 8) / N;
  const cx = (x) => PAD + (x - 1) * CS + CS / 2;
  const cy = (y) => 8 + (N - y) * CS + CS / 2;   // y grows upwards

  function drawBoard(svg, field, coin, ref, onPick, bad) {
    svg.textContent = "";
    for (let i = 1; i <= N; i++) {
      el("text", { x: cx(i), y: 330 - 4, class: "axis-t" }, svg).textContent = i;
      el("text", { x: 9, y: cy(i) + 4, class: "axis-t" }, svg).textContent = i;
    }
    for (let y = 1; y <= N; y++) for (let x = 1; x <= N; x++) {
      const r = el("rect", { x: PAD + (x - 1) * CS + 1, y: 8 + (N - y) * CS + 1, width: CS - 2, height: CS - 2, rx: 4, class: "cell",
        tabindex: onPick ? 0 : -1, "aria-label": `square x=${x}, y=${y}` }, svg);
      if (onPick) {
        r.addEventListener("click", () => onPick(x, y));
        r.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPick(x, y); } });
      }
      if (x === coin[0] && y === coin[1]) {
        el("circle", { cx: cx(x), cy: cy(y), r: CS * 0.32, class: "coin" }, svg);
        el("text", { x: cx(x), y: cy(y) + 1, class: "coin-t" }, svg).textContent = "$";
        continue;
      }
      const f = field[`${x},${y}`]; if (!f) continue;
      const [dx, dy] = DIRS[f.move];
      const flip = bad ? bad(x, y, f.move) : ref && ref[`${x},${y}`] && ref[`${x},${y}`].move !== f.move;
      const L = CS * 0.28, x0 = cx(x) - dx * L, y0 = cy(y) + dy * L, x1 = cx(x) + dx * L, y1 = cy(y) - dy * L;
      el("line", { x1: x0, y1: y0, x2: x1 - dx * 5, y2: y1 + dy * 5, class: "arr" + (flip ? " flip" : "") }, svg);
      const px = -dy, py = -dx; // perpendicular in screen space
      el("path", { d: `M${x1},${y1} L${x1 - dx * 8 + px * 5},${y1 + dy * 8 + py * 5} L${x1 - dx * 8 - px * 5},${y1 + dy * 8 - py * 5} Z`,
        class: "arrh" + (flip ? " flip" : "") }, svg);
    }
    return { path: el("polyline", { class: "path", points: "" }, svg), robot: el("circle", { r: CS * 0.26, class: "robot", cx: -50, cy: -50 }, svg) };
  }

  function walk(field, coin, start) {
    const pts = [start.slice()], seen = new Set([start.join(",")]);
    let p = start.slice(), end = "max";
    for (let i = 0; i < 24; i++) {
      if (p[0] === coin[0] && p[1] === coin[1]) { end = "coin"; break; }
      const f = field[p.join(",")]; if (!f) break;
      const [dx, dy] = DIRS[f.move];
      const q = [Math.min(N, Math.max(1, p[0] + dx)), Math.min(N, Math.max(1, p[1] + dy))];
      if (q[0] === p[0] && q[1] === p[1]) { end = "wall"; break; }
      if (seen.has(q.join(","))) { pts.push(q); end = "loop"; break; }
      seen.add(q.join(",")); pts.push(q); p = q;
    }
    return { pts, end };
  }

  const anims = new Map();
  function animate(layer, pts) {
    if (anims.has(layer)) cancelAnimationFrame(anims.get(layer));
    const xy = pts.map(([x, y]) => [cx(x), cy(y)]);
    if (reduce || xy.length < 2) {
      layer.path.setAttribute("points", xy.map((p) => p.join(",")).join(" "));
      const last = xy[xy.length - 1]; layer.robot.setAttribute("cx", last[0]); layer.robot.setAttribute("cy", last[1]);
      return;
    }
    const per = 260, t0 = performance.now();
    const step = (t) => {
      const k = Math.max(0, Math.min((t - t0) / per, xy.length - 1)), i = Math.floor(k), f = k - i;
      const a = xy[i], b = xy[Math.min(i + 1, xy.length - 1)];
      const pos = [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
      layer.path.setAttribute("points", xy.slice(0, i + 1).concat([pos]).map((p) => p.join(",")).join(" "));
      layer.robot.setAttribute("cx", pos[0]); layer.robot.setAttribute("cy", pos[1]);
      if (k < xy.length - 1) anims.set(layer, requestAnimationFrame(step));
    };
    anims.set(layer, requestAnimationFrame(step));
  }

  const state = { coin: "f2", s: "3", start: null };
  const startFor = { f1: [1, 1], f2: [6, 1] };
  const knob = document.getElementById("knob"), knobO = document.getElementById("knob-o");
  const status = document.getElementById("status");
  let layers = {};
  const words = { coin: "reaches the coin", wall: "stops against the edge of the grid", loop: "goes round in a loop", max: "is still walking" };

  function render() {
    const coin = G.coins[state.coin], base = G.fields[state.coin]["0"], ed = G.fields[state.coin][state.s];
    const pick = (x, y) => { if (x === coin[0] && y === coin[1]) return; state.start = [x, y]; run(); };
    layers.base = drawBoard(document.getElementById("b-base"), base, coin, null, pick);
    layers.ed = drawBoard(document.getElementById("b-ed"), ed, coin, base, pick);
    document.getElementById("b-ed-sub").textContent = state.s === "0" ? "s = 0: no edit" : `reflection strength s = ${state.s}`;
    run();
  }
  function run() {
    const coin = G.coins[state.coin];
    const st = state.start || startFor[state.coin];
    const a = walk(G.fields[state.coin]["0"], coin, st), b = walk(G.fields[state.coin][state.s], coin, st);
    animate(layers.base, a.pts); animate(layers.ed, b.pts);
    status.innerHTML = `From (${st.join(", ")}): the base model <b>${words[a.end]}</b> in ${a.pts.length - 1} steps, and ` +
      `the edited model <b>${words[b.end]}</b>${b.end === "coin" ? ` in ${b.pts.length - 1} steps` : ""}.`;
  }
  knob.addEventListener("input", () => { state.s = SCALES[+knob.value]; knobO.textContent = state.s; render(); });
  const seg = document.getElementById("coin-seg");
  Object.keys(G.coins).forEach((k) => {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = `coin at (${G.coins[k].join(", ")})`;
    b.setAttribute("aria-pressed", String(k === state.coin));
    b.addEventListener("click", () => { state.coin = k; state.start = null;
      seg.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b))); render(); });
    seg.appendChild(b);
  });
  render();

  // ---------- teach: closed-form edit_lstsq on three small models ----------
  (function teach() {
    const T = G.teach; if (!T) return;
    const NAMES = { q17: "Qwen3-1.7B", q4b: "Qwen3-4B", g2b: "Gemma-2-2B-it" };
    const st = { m: "q17", c: "6,3", start: null };
    const gold = (x, y, c) => { const g = [];
      if (c[1] > y) g.push("up"); if (c[1] < y) g.push("down"); if (c[0] < x) g.push("left"); if (c[0] > x) g.push("right"); return g; };
    const pct = (v) => `${Math.round(v * 100)}%`;
    const tl = {}, tstatus = document.getElementById("t-status");
    function score(field, c) { let ok = 0, n = 0;
      for (const k in field) { const [x, y] = k.split(",").map(Number); n++; if (gold(x, y, c).includes(field[k].move)) ok++; } return [ok, n]; }
    function render() {
      const M = T[st.m], c = st.c.split(",").map(Number), held = M.held_out.includes(st.c);
      const base = M.fields.base[st.c], ed = M.fields.edit[st.c];
      const bad = (x, y, mv) => !gold(x, y, c).includes(mv);
      const pick = (x, y) => { if (x === c[0] && y === c[1]) return; st.start = [x, y]; run(); };
      tl.base = drawBoard(document.getElementById("t-base"), base, c, null, pick, bad);
      tl.ed = drawBoard(document.getElementById("t-ed"), ed, c, null, pick, bad);
      const [ob, nb] = score(base, c), [oe] = score(ed, c);
      document.getElementById("t-base-h").textContent = NAMES[st.m];
      document.getElementById("t-ed-h").textContent = `${NAMES[st.m]}, one edit_lstsq at layer ${M.layer}`;
      document.getElementById("t-base-sub").textContent = `base weights: ${ob}/${nb} squares right`;
      document.getElementById("t-ed-sub").textContent = `edited: ${oe}/${nb} squares right` + (held ? " · coin never seen in fitting" : " · training coin");
      const k = M.acc;
      document.getElementById("t-kv").innerHTML = [
        [`${pct(k.te_all[0])} → ${pct(k.te_all[1])}`, `accuracy on 160 prompts with held-out coins (always-same-answer: ${pct(M.const)})`],
        [`${pct(k.te_horiz[0])} → ${pct(k.te_horiz[1])}`, "left/right prompts, held-out coins"],
        [`${pct(k.te_vert[0])} → ${pct(k.te_vert[1])}`, "up/down prompts, held-out coins"],
        [`${Math.round(M.ctrl_ratio)}×`, `effect over a same-norm random edit (Δ ${fmt(M.delta)} nats)`],
        [`${M.kl.toFixed(4)}`, "mean KL on unrelated prose, nats per token"],
        [`${(M.dW_rel * 100).toFixed(0)}%`, `relative change of one down_proj (layer ${M.layer} of ${M.n_layers})`],
      ].map(([b, s]) => `<div><b>${b}</b><span>${s}</span></div>`).join("");
      document.getElementById("t-cmds").innerHTML = M.calls.map((l) => `<span class="p">$ </span>interpctl ${l.replace(/</g, "&lt;")}`).join("\n") +
        `\n<span class="p">$ </span>interpctl edit_eval name=… dataset=te_all control=random`;
      run();
    }
    function run() {
      const M = T[st.m], c = st.c.split(",").map(Number);
      let s0 = st.start;
      if (!s0) s0 = [c[0] <= 4 ? 7 : 1, c[1] <= 4 ? 7 : 1];
      const a = walk(M.fields.base[st.c], c, s0), b = walk(M.fields.edit[st.c], c, s0);
      animate(tl.base, a.pts); animate(tl.ed, b.pts);
      tstatus.innerHTML = `From (${s0.join(", ")}): the base model <b>${words[a.end]}</b>${a.end === "coin" ? ` in ${a.pts.length - 1} steps` : ""}, and ` +
        `the edited model <b>${words[b.end]}</b>${b.end === "coin" ? ` in ${b.pts.length - 1} steps` : ""}.`;
    }
    const mseg = document.getElementById("t-model"), cseg = document.getElementById("t-coin");
    Object.keys(T).forEach((m) => { const b = document.createElement("button"); b.type = "button"; b.textContent = NAMES[m];
      b.setAttribute("aria-pressed", String(m === st.m));
      b.addEventListener("click", () => { st.m = m; mseg.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b))); render(); });
      mseg.appendChild(b); });
    T[st.m].coins.forEach((c) => { const b = document.createElement("button"); b.type = "button";
      const held = T[st.m].held_out.includes(c); b.textContent = `(${c.replace(",", ", ")})${held ? "" : " · train"}`;
      b.title = held ? "held-out coin: never in the fitting data" : "a coin position used in fitting";
      b.setAttribute("aria-pressed", String(c === st.c));
      b.addEventListener("click", () => { st.c = c; st.start = null; cseg.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b))); render(); });
      cseg.appendChild(b); });
    render();
  })();

  // ---------- small charts ----------
  function axes(svg, W, H, m, xs, ys, xlab, yticks, xticks) {
    const X = (v) => m.l + (v - xs[0]) / (xs[1] - xs[0]) * (W - m.l - m.r);
    const Y = (v) => H - m.b - (v - ys[0]) / (ys[1] - ys[0]) * (H - m.t - m.b);
    yticks.forEach((v) => { el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: v === 0 ? "zero" : "tk" }, svg);
      el("text", { x: m.l - 6, y: Y(v) + 4, class: "t", "text-anchor": "end" }, svg).textContent = v; });
    xticks.forEach((v) => { el("text", { x: X(v), y: H - m.b + 16, class: "t", "text-anchor": "middle" }, svg).textContent = v; });
    if (xlab) el("text", { x: (m.l + W - m.r) / 2, y: H - 2, class: "t", "text-anchor": "middle" }, svg).textContent = xlab;
    return { X, Y };
  }

  (function patch() {
    const svg = document.getElementById("fig-patch"), P = G.patch;
    const { X, Y } = axes(svg, 420, 220, { l: 36, r: 10, t: 10, b: 36 }, [0, 35], [0, 1], "layer", [0, 0.5, 1], [0, 8, 16, 24, 32]);
    const line = (arr, cls) => el("polyline", { points: arr.map((v, i) => `${X(P.layers[i])},${Y(Math.max(0, v))}`).join(" "), class: cls }, svg);
    line(P.coin_token, "ln-v"); line(P.decision, "ln-h");
  })();

  (function heads() {
    const svg = document.getElementById("fig-heads"), T = G.heads_lr.top.slice(0, 10);
    const W = 420, H = 220, l = 64, r = 40, t = 6, rowH = (H - t - 6) / T.length;
    const mx = Math.max(...T.map((h) => Math.abs(h[2])));
    const X = (v) => l + Math.max(0, v) / mx * (W - l - r);
    const zx = l;
    T.forEach((h, i) => {
      const y = t + i * rowH, v = h[2], picked = i < 4;
      el("text", { x: l - 8, y: y + rowH / 2 + 4, class: "lbl", "text-anchor": "end" }, svg).textContent = `L${h[0]}H${h[1]}`;
      const w = Math.abs(v) / mx * (W - l - r);
      el("rect", { x: zx, y: y + 3, width: Math.max(1, w), height: rowH - 6, rx: 2, class: "bar" + (v < 0 ? " neg" : ""), opacity: picked ? 1 : 0.45 }, svg);
      el("text", { x: zx + w + 6, y: y + rowH / 2 + 4, class: "t" }, svg).textContent = (v < 0 ? "−" : "") + Math.abs(v).toFixed(2);
    });
  })();

  (function vocab() {
    const box = document.getElementById("vocab");
    const rows = [["xr_26_24", "L26H24", "right"], ["xr_26_26", "L26H26", "right"], ["xr_24_29", "L24H29", "right"], ["xr_24_31", "L24H31", "right"],
      ["yr_26_24", "L26H24", "up"], ["yr_26_26", "L26H26", "up"]];
    rows.forEach(([k, h, ax]) => {
      const v = G.vocab[k]; if (!v) return;
      const row = document.createElement("div"); row.className = "row";
      row.innerHTML = `<span class="hd">${h} ${ax}</span>`;
      const chips = document.createElement("div"); chips.className = "chips";
      v.top.slice(0, 8).forEach((t) => { const c = document.createElement("span"); c.className = "chip"; c.textContent = JSON.stringify(t).slice(1, -1).replace(/\\t/g, "⇥"); chips.appendChild(c); });
      row.appendChild(chips); box.appendChild(row);
    });
  })();

  (function cmds() {
    const lines = [
      ["# where and which heads", ""],
      ["patch_sweep src=coin_right dst=coin_left site=resid pos='[38,76]'", ""],
      ["head_sweep src=coin_right dst=coin_left top=12", ""],
      ["# per head: the right-minus-left direction, in z and in the residual", ""],
      ["edit_head_dir name=xz_26_24 layer=26 head=24 space=z pos_ctxs=$RIGHT neg_ctxs=$LEFT", ""],
      ["edit_head_dir name=xr_26_24 layer=26 head=24 space=resid pos_ctxs=$RIGHT neg_ctxs=$LEFT", ""],
      ["# reflection amplified, s = 3, ‖z‖ = 8.48", ""],
      ["edit_begin name=mirror4", ""],
      ["edit_apply name=mirror4 kind=rank1 param=o_proj layer=26 head=24 u=xr_26_24 v=xz_26_24 alpha=-0.0418", ""],
      ["# … same for L24H29, L26H26, L24H31", ""],
      ["edit_eval name=mirror4 dataset=heldout control=random target_sign=-1 also='[{\"dataset\":\"updown\"}]'", ""],
      ["edit_export name=mirror4 path=exports/mirror4", ""],
    ];
    const pre = document.getElementById("cmds");
    pre.innerHTML = lines.map(([c]) => c.startsWith("#") ? `<span class="c">${c}</span>` : `<span class="p">$ </span>interpctl ${c.replace(/</g, "&lt;")}`).join("\n");
  })();

  (function gate() {
    const g = G.gate, box = document.getElementById("gatekv");
    const items = [
      [`${fmt(g.base.mean)} → ${fmt(g.edited.mean)}`, `left/right margin, base → edited (n = ${g.n}); every item flipped`],
      [`${Math.round(g.ratio)}×`, `effect of the edit over a same-norm random edit (Δ ${fmt(g.delta.value)} vs ${fmt(g.control.value, 3)})`],
      [`${fmt(g.vertical.delta)}`, `change on up/down prompts (${g.vertical.base.toFixed(2)} → ${g.vertical.edited.toFixed(2)}, n = ${g.vertical.n})`],
      [`${g.kl.neutral.toFixed(4)}`, "mean KL on unrelated prose, nats per token"],
      [`${Math.round(g.capability.base_acc * 100)}% → ${Math.round(g.capability.edited_acc * 100)}%`, `capability items (n = ${g.capability.n_items})`],
      [g.decision, "gate verdict against thresholds declared in the call"],
    ];
    box.innerHTML = items.map(([b, s]) => `<div><b>${b}</b><span>${s}</span></div>`).join("");
  })();

  (function knobChart() {
    const svg = document.getElementById("fig-knob"), K = G.knob;
    const { X, Y } = axes(svg, 560, 250, { l: 40, r: 14, t: 10, b: 38 }, [0, 3], [-5, 5], "edit strength s", [-4, -2, 0, 2, 4], [0, 0.5, 1, 1.5, 2, 2.5, 3]);
    const ci = K.map((k) => [X(k.s), Y(k.h_ci[1])]).concat(K.slice().reverse().map((k) => [X(k.s), Y(k.h_ci[0])]));
    el("polygon", { points: ci.map((p) => p.join(",")).join(" "), class: "ci" }, svg);
    el("polyline", { points: K.map((k) => `${X(k.s)},${Y(k.v_mean)}`).join(" "), class: "ln-v" }, svg);
    el("polyline", { points: K.map((k) => `${X(k.s)},${Y(k.h_mean)}`).join(" "), class: "ln-h" }, svg);
    K.forEach((k) => { el("circle", { cx: X(k.s), cy: Y(k.h_mean), r: 3.5, class: "dot-h" }, svg); el("circle", { cx: X(k.s), cy: Y(k.v_mean), r: 3, class: "dot-v" }, svg); });
    el("text", { x: X(3) - 4, y: Y(K[K.length - 1].h_mean) + 18, class: "t", "text-anchor": "end" }, svg).textContent = "0% correct";
    el("text", { x: X(1.5) + 6, y: Y(0) - 8, class: "t" }, svg).textContent = "s = 1.5: coin flip (54%)";
  })();

  (function leak() {
    const t = document.getElementById("leak-t"), L = G.leak;
    const mx = Math.max(...L.map((r) => Math.max(Math.abs(r.base), Math.abs(r.edited))));
    const bar = (v) => { const w = Math.abs(v) / mx * 50;
      return `<svg viewBox="0 0 100 14" preserveAspectRatio="none" style="width:100%;height:14px;display:block"><line x1="50" x2="50" y1="0" y2="14" stroke="var(--faint)" stroke-width="0.6"/>` +
        `<rect x="${v >= 0 ? 50 : 50 - w}" y="2" width="${w}" height="10" fill="var(${v >= 0 ? "--pos" : "--neg"})"/></svg>`; };
    t.innerHTML = `<thead><tr><th>Prompt</th><th>Correct</th><th class="num">Base</th><th class="num">Edited</th><th class="bar-cell">Edited margin</th></tr></thead><tbody>` +
      L.map((r) => `<tr class="${r.base > 0 && r.edited < 0 ? "flipped" : ""}"><td>${r.prompt} …</td><td class="ans">${r.right}</td>` +
        `<td class="num">${fmt(r.base, 1)}</td><td class="num">${fmt(r.edited, 1)}</td><td class="bar-cell">${bar(r.edited)}</td></tr>`).join("") + "</tbody>";
  })();

  (function quotes() {
    const box = document.getElementById("quotes");
    const hl = (s) => (s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/\*\*/g, "")
      .replace(/\b(left|right|Left|Right)\b/g, "<mark>$1</mark>").replace(/\n+/g, "<br>");
    G.explain.forEach((e, i) => {
      const [ax, ay, cx_, cy_] = G.explain_setup[i];
      const d = document.createElement("div"); d.className = "quote";
      d.innerHTML = `<div class="setup">robot at x=${ax}, y=${ay} · coin at x=${cx_}, y=${cy_} · correct move: ${cx_ > ax ? "right" : "left"}</div>` +
        `<div class="q"><div class="who">Base</div>${hl(e.base)}</div><div class="q ed"><div class="who">Edited</div>${hl(e.edited)}</div>`;
      box.appendChild(d);
    });
  })();

  if (G.rotation) drawBoard(document.getElementById("b-rot"), G.rotation, G.coins.f2, G.fields.f2["0"], null);

  (function maze() {
    const p = document.getElementById("maze-text"), M = G.maze;
    if (!M) { p.hidden = true; return; }
    p.textContent = M.text;
  })();
})();
