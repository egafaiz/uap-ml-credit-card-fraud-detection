/* FraudGuard · frontend tanpa framework (vanilla JavaScript) */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const KEY_FEATURES = ["V14", "V4", "V12", "V10", "V11", "V3", "V17"]; // fitur teratas menurut SHAP global
const CIRC = 2 * Math.PI * 50;

const state = { meta: null, original: null, features: {}, sampleFilter: "all", batchRows: [], rowFilter: "all" };

const fmt = {
  pct: (p) => (p * 100).toFixed(p >= 0.995 || p < 0.001 ? 2 : 1) + "%",
  num: (n, d = 4) => Number(n).toLocaleString("id-ID", { minimumFractionDigits: d, maximumFractionDigits: d }),
  int: (n) => Number(n).toLocaleString("id-ID"),
  eur: (n) => "€" + Number(n).toLocaleString("id-ID", { minimumFractionDigits: 2, maximumFractionDigits: 2 }),
};

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Gagal (${res.status})`);
  return data;
}

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove("show"), 2600);
}

function debounce(fn, ms) {
  let t;
  return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
}

/* ============================================================ UI umum */
function initNav() {
  const nav = $("#nav");
  window.addEventListener("scroll", () => nav.classList.toggle("scrolled", scrollY > 10), { passive: true });
  $("#navToggle").onclick = () => $("#navLinks").classList.toggle("open");
  $$("#navLinks a").forEach((a) => (a.onclick = () => $("#navLinks").classList.remove("open")));

  const links = $$("#navLinks a");
  const spy = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (e.isIntersecting) links.forEach((l) => l.classList.toggle("active", l.getAttribute("href") === "#" + e.target.id));
    });
  }, { rootMargin: "-45% 0px -50% 0px" });
  $$("section[id]").forEach((s) => spy.observe(s));
}

function initReveal() {
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("visible"); io.unobserve(e.target); } });
  }, { threshold: 0.12 });
  $$(".reveal").forEach((el) => io.observe(el));
  initReveal.io = io;
}

function countUp() {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  $$("[data-count]").forEach((el) => {
    const target = parseFloat(el.dataset.count);
    const dec = parseInt(el.dataset.decimals || "0", 10);
    const t0 = performance.now();
    const step = (t) => {
      const k = reduce ? 1 : Math.min(1, (t - t0) / 1400);
      const v = target * (1 - Math.pow(1 - k, 3));
      el.textContent = dec ? v.toFixed(dec).replace(".", ",") : Math.round(v).toLocaleString("id-ID");
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
}

function initLightbox() {
  const lb = $("#lightbox");
  document.addEventListener("click", (e) => {
    const img = e.target.closest(".fig-frame img, .fig-row img");
    if (img) { $("img", lb).src = img.src; lb.hidden = false; }
  });
  lb.onclick = () => (lb.hidden = true);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") lb.hidden = true; });
}

/* ============================================================ Cek transaksi */
function buildInputs() {
  const keyBox = $("#keySliders");
  keyBox.innerHTML = KEY_FEATURES.map((f) => `
    <div class="slider">
      <label for="s_${f}">${f}</label>
      <input type="range" id="s_${f}" data-feature="${f}" min="-30" max="20" step="0.01">
      <output id="o_${f}">0</output>
    </div>`).join("");

  const others = state.meta.features.filter((f) => f.startsWith("V"));
  $("#allFeatures").innerHTML = others.map((f) => `
    <div><label for="g_${f}">${f}</label><input type="number" step="0.0001" id="g_${f}" class="input" data-feature="${f}"></div>`).join("");

  const onChange = debounce(() => { if ($("#autoPredict").checked) predict(); }, 250);
  $$("[data-feature]").forEach((inp) => {
    inp.addEventListener("input", () => {
      const f = inp.dataset.feature;
      const v = parseFloat(inp.value);
      if (Number.isNaN(v)) return;
      state.features[f] = v;
      syncInputs(f, inp);
      onChange();
    });
  });
}

function syncInputs(feature, source) {
  $$(`[data-feature="${feature}"]`).forEach((el) => { if (el !== source) el.value = state.features[feature]; });
  const out = $(`#o_${feature}`);
  if (out) out.textContent = Number(state.features[feature]).toFixed(2);
}

function fillInputs() {
  Object.keys(state.features).forEach((f) => {
    $$(`[data-feature="${f}"]`).forEach((el) => (el.value = el.type === "range" ? state.features[f] : +Number(state.features[f]).toFixed(f === "Time" ? 0 : 4)));
    syncInputs(f);
  });
}

function renderSampleOptions() {
  const sel = $("#sampleSelect");
  const list = state.meta.samples.filter((s) => state.sampleFilter === "all" || String(s.label) === state.sampleFilter);
  sel.innerHTML = list.map((s) => `<option value="${s.id}">${s.id} · ${fmt.eur(s.amount)} · ${s.label ? "FRAUD" : "normal"}</option>`).join("");
}

async function loadSample(id) {
  const s = await api(`/api/sample/${id}`);
  state.features = { ...s.features };
  state.original = { ...s.features, _label: s.label, _id: s.id };
  $("#sampleSelect").value = id;
  $("#actualLabel").innerHTML = `Label asli <b>${s.id}</b>: ${s.label ? '<span class="badge badge-red">FRAUD</span>' : '<span class="badge badge-green">Normal</span>'}`;
  fillInputs();
  await predict();
}

function randomSample(label) {
  const pool = state.meta.samples.filter((s) => s.label === label);
  const pick = pool[Math.floor(Math.random() * pool.length)];
  if (state.sampleFilter !== "all" && state.sampleFilter !== String(label)) {
    state.sampleFilter = "all";
    $$("#sampleFilter button").forEach((b) => b.classList.toggle("active", b.dataset.f === "all"));
    renderSampleOptions();
  }
  loadSample(pick.id);
}

async function predict() {
  const btn = $("#predictBtn");
  btn.classList.add("loading");
  try {
    const r = await api("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features: state.features }),
    });
    renderVerdict(r);
    setGauge("#gaugeFFNN", r.proba.ffnn, r.thresholds.ffnn);
    setGauge("#gaugeXGB", r.proba.xgboost, r.thresholds.xgboost);
    renderShap(r.shap.contributions);
  } catch (e) {
    toast(e.message);
  } finally {
    btn.classList.remove("loading");
  }
}

function renderVerdict(r) {
  const v = r.verdict;
  const box = $("#verdict");
  const map = {
    high: ["high", "Terindikasi FRAUD", "Kedua model (2/2) menandai transaksi ini. Prioritaskan untuk diblokir atau diverifikasi."],
    medium: ["medium", "Mencurigakan", `Hanya ${v.flag_xgboost ? "XGBoost" : "FFNN"} yang menandai transaksi ini (1/2). Sebaiknya diverifikasi manual.`],
    low: ["low", "Transaksi terlihat normal", "Tidak ada model yang melewati threshold (0/2)."],
  };
  const [icon, title, sub] = map[v.level];
  box.className = `verdict ${v.level}`;
  box.innerHTML = `<div class="verdict-icon"><span class="vi vi-${icon}"></span></div><div><div class="verdict-title">${title}</div><div class="verdict-sub">${sub}</div></div>`;
  void box.offsetWidth;
  box.classList.add("pulse");
}

function setGauge(sel, p, th) {
  const g = $(sel);
  const fg = $(".g-fg", g);
  fg.style.strokeDashoffset = CIRC * (1 - p);
  fg.style.stroke = p >= th ? "var(--red)" : p >= th * 0.5 ? "var(--amber)" : "var(--green)";
  $(".g-th", g).style.transform = `rotate(${th * 360}deg)`;
  $(".g-val", g).textContent = fmt.pct(p);
  $(".g-thv", g).textContent = th.toFixed(3);
}

function renderShap(contribs) {
  const top = contribs.slice(0, 10);
  const maxAbs = Math.max(...top.map((c) => Math.abs(c.shap)), 0.5);
  $("#shapChart").innerHTML = top.map((c) => {
    const w = (Math.abs(c.shap) / maxAbs) * 38; // sisakan ruang untuk angka
    const pos = c.shap >= 0;
    const left = pos ? 50 : 50 - w;
    const numPos = pos ? `left:calc(${50 + w}% + 6px)` : `right:calc(${50 + w}% + 6px)`;
    return `<div class="shap-row" title="${c.feature} = ${c.value.toFixed(4)} | SHAP ${c.shap.toFixed(3)}">
      <div class="shap-name"><b>${c.feature}</b><span class="sv"> = ${c.feature === "Amount" ? fmt.eur(c.value) : c.value.toFixed(2)}</span></div>
      <div class="shap-track"><div class="shap-bar ${pos ? "pos" : "neg"}" style="left:${left}%;width:${w}%"></div>
      <span class="shap-num" style="${numPos}">${pos ? "+" : ""}${c.shap.toFixed(2)}</span></div></div>`;
  }).join("");

  const toFraud = contribs.filter((c) => c.shap > 0).slice(0, 2);
  const toNormal = contribs.filter((c) => c.shap < 0).slice(0, 2);
  const name = (c) => `<b>${c.feature}</b> (${c.feature === "Amount" ? fmt.eur(c.value) : c.value.toFixed(2)})`;
  let txt = "";
  if (toFraud.length) txt += `Fitur yang paling mendorong ke arah fraud: ${toFraud.map(name).join(" dan ")}. `;
  if (toNormal.length) txt += `Fitur yang paling menahan ke arah normal: ${toNormal.map(name).join(" dan ")}.`;
  $("#explainText").innerHTML = txt;
}

function initCheck() {
  renderSampleOptions();
  buildInputs();
  $("#sampleSelect").onchange = (e) => loadSample(e.target.value);
  $$("#sampleFilter button").forEach((b) => (b.onclick = () => {
    $$("#sampleFilter button").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.sampleFilter = b.dataset.f;
    renderSampleOptions();
    loadSample($("#sampleSelect").value);
  }));
  $("#randFraud").onclick = () => randomSample(1);
  $("#randNormal").onclick = () => randomSample(0);
  $("#predictBtn").onclick = predict;
  $("#resetBtn").onclick = () => { if (state.original) { loadSample(state.original._id); toast("Nilai dikembalikan"); } };
  const firstFraud = state.meta.samples.find((s) => s.label === 1);
  loadSample(firstFraud.id);
}

/* ============================================================ Batch */
function initBatch() {
  const dz = $("#dropzone");
  const input = $("#fileInput");
  dz.onclick = () => input.click();
  input.onchange = () => input.files[0] && runBatch(input.files[0]);
  ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", (e) => e.dataTransfer.files[0] && runBatch(e.dataTransfer.files[0]));
  $("#useSample").onclick = () => runBatch(null);
  $("#downloadResult").onclick = downloadBatch;
  $$("#rowFilter button").forEach((b) => (b.onclick = () => {
    $$("#rowFilter button").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.rowFilter = b.dataset.f;
    renderRows();
  }));
}

const CHUNK = 2000; // baris per request (sekitar 1 MB, aman untuk batas 4,5 MB Vercel)
const MAX_ROWS = 50000;

function parseCSV(text) {
  // Parser CSV sederhana yang mendukung tanda kutip.
  const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/).filter((l) => l.trim() !== "");
  const split = (line) => {
    const out = [];
    let cur = "";
    let q = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (q && line[i + 1] === '"') { cur += '"'; i++; } else q = !q;
      } else if (ch === "," && !q) { out.push(cur); cur = ""; } else cur += ch;
    }
    out.push(cur);
    return out.map((v) => v.trim());
  };
  const header = split(lines[0] || "");
  return { header, rows: lines.slice(1).map(split) };
}

function binaryMetrics(y, pred) {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  y.forEach((t, i) => {
    const p = pred[i];
    if (t && p) tp++; else if (!t && p) fp++; else if (t && !p) fn++; else tn++;
  });
  const precision = tp + fp ? tp / (tp + fp) : 0;
  const recall = tp + fn ? tp / (tp + fn) : 0;
  const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
  return { precision, recall, f1, tp, fp, fn, tn };
}

async function runBatch(file) {
  const err = $("#batchError");
  err.hidden = true;
  const btn = $("#useSample");
  const btnText = btn.textContent;
  btn.classList.add("loading");
  try {
    const text = file ? await file.text() : await (await fetch("/download/sample_transactions.csv")).text();
    const { header, rows } = parseCSV(text);
    const feats = state.meta.features;
    const missing = feats.filter((f) => !header.includes(f));
    if (missing.length) throw new Error(`Kolom tidak ditemukan: ${missing.join(", ")}`);
    if (!rows.length) throw new Error("File CSV kosong.");
    if (rows.length > MAX_ROWS) throw new Error(`Maksimal ${fmt.int(MAX_ROWS)} baris per file.`);

    const idx = feats.map((f) => header.indexOf(f));
    const iId = header.indexOf("transaction_id");
    const iClass = header.indexOf("Class");
    const X = rows.map((r, n) => idx.map((i) => {
      const v = Number(r[i]);
      if (r[i] === undefined || r[i] === "" || Number.isNaN(v)) throw new Error(`Baris ${n + 2}: nilai "${r[i] ?? ""}" bukan angka.`);
      return v;
    }));

    // Kirim per potongan supaya setiap request tetap kecil.
    const pF = [];
    const pX = [];
    for (let i = 0; i < X.length; i += CHUNK) {
      btn.textContent = `Memproses ${fmt.int(Math.min(i + CHUNK, X.length))} / ${fmt.int(X.length)}`;
      const r = await api("/api/predict-rows", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rows: X.slice(i, i + CHUNK) }),
      });
      pF.push(...r.ffnn);
      pX.push(...r.xgboost);
    }

    const th = state.meta.thresholds;
    const out = X.map((x, i) => {
      const votes = (pF[i] >= th.ffnn ? 1 : 0) + (pX[i] >= th.xgboost ? 1 : 0);
      const item = {
        id: iId >= 0 && rows[i][iId] ? rows[i][iId] : `#${i + 1}`,
        time: x[0],
        amount: x[x.length - 1],
        proba_ffnn: pF[i],
        proba_xgboost: pX[i],
        votes,
        level: votes === 2 ? "high" : votes === 1 ? "medium" : "low",
      };
      if (iClass >= 0 && rows[i][iClass] !== "") item.label = Number(rows[i][iClass]) ? 1 : 0;
      return item;
    }).sort((a, b) => b.proba_xgboost - a.proba_xgboost);

    const flagged = out.filter((o) => o.votes > 0);
    let evaluation = null;
    if (out.every((o) => "label" in o)) {
      const y = out.map((o) => o.label);
      evaluation = {
        FFNN: binaryMetrics(y, out.map((o) => o.proba_ffnn >= th.ffnn)),
        XGBoost: binaryMetrics(y, out.map((o) => o.proba_xgboost >= th.xgboost)),
        Gabungan: binaryMetrics(y, out.map((o) => o.votes > 0)),
        actual_fraud: y.reduce((a, b) => a + b, 0),
      };
    }

    state.batchRows = out;
    $("#batchResult").hidden = false;
    $("#bTotal").textContent = fmt.int(out.length);
    $("#bFlagged").textContent = fmt.int(flagged.length);
    $("#bHigh").textContent = fmt.int(out.filter((o) => o.votes === 2).length);
    $("#bAmount").textContent = fmt.eur(flagged.reduce((a, o) => a + o.amount, 0));
    renderEval(evaluation);
    renderRows();
    $$("#batchResult .reveal").forEach((el) => el.classList.add("visible"));
    $("#batchResult").scrollIntoView({ behavior: "smooth", block: "start" });
    toast(`${fmt.int(out.length)} transaksi selesai dianalisis`);
  } catch (e) {
    err.textContent = e.message;
    err.hidden = false;
  } finally {
    btn.classList.remove("loading");
    btn.textContent = btnText;
    $("#fileInput").value = "";
  }
}

function renderEval(ev) {
  const box = $("#batchEval");
  if (!ev) { box.hidden = true; return; }
  box.hidden = false;
  $("#bActual").textContent = `(${ev.actual_fraud} transaksi fraud asli)`;
  const models = ["FFNN", "XGBoost", "Gabungan"];
  const keys = ["precision", "recall", "f1"];
  const best = Object.fromEntries(keys.map((k) => [k, Math.max(...models.map((m) => ev[m][k]))]));
  $("#evalTable").innerHTML = `<tr><th>Model</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>TP</th><th>FP</th><th>FN</th></tr>` +
    models.map((m) => `<tr><td><b>${m}</b>${m === "Gabungan" ? ' <span class="muted small">(minimal 1 model)</span>' : ""}</td>` +
      keys.map((k) => `<td class="num ${ev[m][k] === best[k] ? "best" : ""}">${ev[m][k].toFixed(3)}</td>`).join("") +
      `<td class="num">${ev[m].tp}</td><td class="num">${ev[m].fp}</td><td class="num">${ev[m].fn}</td></tr>`).join("");
}

function pbar(p, th) {
  const color = p >= th ? "var(--red)" : p >= th * 0.5 ? "var(--amber)" : "var(--green)";
  return `<div class="pbar"><div class="pbar-track"><div class="pbar-fill" style="width:${Math.max(p * 100, 1)}%;background:${color}"></div></div><span>${fmt.pct(p)}</span></div>`;
}

function renderRows() {
  const th = state.meta.thresholds;
  const rows = state.batchRows.filter((r) => state.rowFilter === "all" || r.votes > 0);
  const hasLabel = rows.length && "label" in rows[0];
  const status = { high: '<span class="badge badge-red">FRAUD 2/2</span>', medium: '<span class="badge badge-amber">CEK 1/2</span>', low: '<span class="badge badge-green">normal</span>' };
  $("#resultTable").innerHTML =
    `<tr><th>ID</th><th>Amount</th><th>Prob. FFNN</th><th>Prob. XGBoost</th><th>Status</th>${hasLabel ? "<th>Label asli</th>" : ""}</tr>` +
    rows.slice(0, 1000).map((r) => `<tr><td class="num">${r.id}</td><td class="num">${fmt.eur(r.amount)}</td>
      <td>${pbar(r.proba_ffnn, th.ffnn)}</td><td>${pbar(r.proba_xgboost, th.xgboost)}</td><td>${status[r.level]}</td>
      ${hasLabel ? `<td>${r.label ? '<span class="badge badge-red">fraud</span>' : '<span class="muted">normal</span>'}</td>` : ""}</tr>`).join("") +
    (rows.length > 1000 ? `<tr><td colspan="6" class="muted">Menampilkan 1.000 dari ${fmt.int(rows.length)} baris. Unduh CSV untuk hasil lengkap.</td></tr>` : "");
}

function downloadBatch() {
  if (!state.batchRows.length) return;
  const cols = ["id", "time", "amount", "proba_ffnn", "proba_xgboost", "votes", "level", "label"];
  const csv = [cols.join(",")].concat(state.batchRows.map((r) => cols.map((c) => r[c] ?? "").join(","))).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = "hasil_prediksi_fraudguard.csv";
  a.click();
  URL.revokeObjectURL(a.href);
}

/* ============================================================ Performa & dataset */
function modelCard(el, name, sub, m, winner) {
  el.classList.toggle("winner", winner);
  el.innerHTML = `${winner ? '<span class="crown">F1 lebih tinggi</span>' : ""}
    <h3>${name}</h3><div class="sub">${sub}</div>
    <div class="big">${m.f1.toFixed(3)}<small>F1-score</small></div>
    <div class="mini-grid">
      <div><span>Precision</span><b>${m.precision.toFixed(3)}</b></div>
      <div><span>Recall</span><b>${m.recall.toFixed(3)}</b></div>
      <div><span>PR-AUC</span><b>${m.pr_auc.toFixed(3)}</b></div>
      <div><span>Fraud tertangkap</span><b>${m.tp}</b></div>
      <div><span>Salah tuduh</span><b>${m.fp}</b></div>
      <div><span>Fraud lolos</span><b>${m.fn}</b></div>
    </div>`;
}

function initPerformance() {
  const M = state.meta.metrics;
  const f = M.FFNN.tuned_threshold;
  const x = M.XGBoost.tuned_threshold;
  const T = state.meta.training;
  $("#perfIntro").innerHTML = `Data test berisi <b>${fmt.int(M.test_size)}</b> transaksi dengan <b>${M.test_fraud}</b> fraud. Model tidak pernah melihat data ini saat training.`;
  modelCard($("#cardFFNN"), "Feedforward Neural Network", `TensorFlow · ${fmt.int(T.ffnn.params)} parameter · ${T.ffnn.train_time_sec} detik training`, f, f.f1 > x.f1);
  modelCard($("#cardXGB"), "XGBoost", `${T.xgboost.best_iteration + 1} pohon · max_depth ${T.xgboost.best_params.max_depth} · ${T.xgboost.train_time_sec} detik training`, x, x.f1 >= f.f1);

  const metrics = [["Precision", "precision"], ["Recall", "recall"], ["F1-score", "f1"], ["PR-AUC", "pr_auc"], ["ROC-AUC", "roc_auc"], ["Accuracy", "accuracy"]];
  const box = $("#metricBars");
  box.innerHTML = metrics.map(([label, k]) => `
    <div class="mb-row"><div class="mb-name">${label}</div><div class="mb-bars">
      <div class="mb-bar"><div class="mb-track"><div class="mb-fill ffnn" data-w="${f[k] * 100}"></div></div><span class="mb-val">FFNN ${f[k].toFixed(4)}</span></div>
      <div class="mb-bar"><div class="mb-track"><div class="mb-fill xgb" data-w="${x[k] * 100}"></div></div><span class="mb-val">XGB ${x[k].toFixed(4)}</span></div>
    </div></div>`).join("") +
    `<div class="mb-legend"><span><i class="sw" style="background:var(--violet)"></i>FFNN</span><span><i class="sw" style="background:var(--cyan)"></i>XGBoost</span></div>`;
  const io = new IntersectionObserver((es) => es.forEach((e) => {
    if (e.isIntersecting) { $$(".mb-fill", box).forEach((b) => (b.style.width = b.dataset.w + "%")); io.disconnect(); }
  }), { threshold: 0.3 });
  io.observe(box);

  const img = $("#figImg");
  $$("#figTabs button").forEach((b) => (b.onclick = () => {
    $$("#figTabs button").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    img.style.opacity = 0;
    setTimeout(() => { img.src = "/figures/" + b.dataset.fig; }, 150);
  }));
  img.onload = () => (img.style.opacity = 1);
}

function initDataset() {
  const e = state.meta.eda;
  $("#edaCards").innerHTML = [
    ["Total transaksi", fmt.int(e.rows), ""],
    ["Jumlah kolom", e.columns, ""],
    ["Transaksi fraud", fmt.int(e.fraud), "stat-red"],
    ["Persentase fraud", e.fraud_pct.toString().replace(".", ",") + "%", "stat-amber"],
  ].map(([l, v, c]) => `<div class="stat reveal ${c}"><span>${l}</span><b>${v}</b></div>`).join("");
  $$("#edaCards .reveal").forEach((el) => initReveal.io.observe(el));
  $("#imbNormal").textContent = `${fmt.int(e.normal)} normal : ${fmt.int(e.fraud)} fraud`;
  $("#imbFraud").style.width = e.fraud_pct + "%";
}

/* ============================================================ start */
document.addEventListener("DOMContentLoaded", async () => {
  initNav();
  initReveal();
  initLightbox();
  countUp();
  try {
    state.meta = await api("/api/meta");
  } catch (e) {
    toast("Server tidak dapat dihubungi");
    return;
  }
  initCheck();
  initBatch();
  initPerformance();
  initDataset();
});
