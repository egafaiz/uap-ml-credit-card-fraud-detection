/* FraudGuard · frontend tanpa framework (vanilla JavaScript) */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const KEY_FEATURES = ["V14", "V4", "V12", "V10", "V11", "V3", "V17"]; // urutan SHAP global (rata-rata |SHAP|)
const CHUNK = 2000; // baris per request batch, sekitar 1 MB (batas Vercel 4,5 MB)
const MAX_ROWS = 50000;

const state = { meta: null, original: null, features: {}, sampleFilter: "all", batchRows: [], rowFilter: "all" };

const fmt = {
  pct: (p) => (p * 100).toLocaleString("id-ID", { minimumFractionDigits: p >= 0.995 || p < 0.01 ? 2 : 1, maximumFractionDigits: p >= 0.995 || p < 0.01 ? 2 : 1 }) + "%",
  dec: (n, d = 3) => Number(n).toLocaleString("id-ID", { minimumFractionDigits: d, maximumFractionDigits: d }),
  int: (n) => Number(n).toLocaleString("id-ID"),
  eur: (n) => "€" + Number(n).toLocaleString("id-ID", { minimumFractionDigits: 2, maximumFractionDigits: 2 }),
  val: (f, v) => (f === "Amount" ? "€" + Number(v).toLocaleString("id-ID", { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : Number(v).toFixed(2)),
};

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Server membalas ${res.status}`);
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
  $("#navToggle").onclick = () => $("#navLinks").classList.toggle("open");
  const links = $$("#navLinks a");
  links.forEach((a) => (a.onclick = () => $("#navLinks").classList.remove("open")));
  const spy = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (e.isIntersecting) links.forEach((l) => l.classList.toggle("active", l.getAttribute("href") === "#" + e.target.id));
    });
  }, { rootMargin: "-45% 0px -50% 0px" });
  $$("section[id]").forEach((s) => spy.observe(s));
}

function initLightbox() {
  const lb = $("#lightbox");
  document.addEventListener("click", (e) => {
    const img = e.target.closest("figure img");
    if (img) { $("img", lb).src = img.src; $("img", lb).alt = img.alt; lb.hidden = false; }
  });
  lb.onclick = () => (lb.hidden = true);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") lb.hidden = true; });
}

function initLedger() {
  const M = state.meta.metrics;
  const f = M.FFNN.tuned_threshold;
  const x = M.XGBoost.tuned_threshold;
  $("#ledgerSize").textContent = `${fmt.int(M.test_size)} transaksi, ${M.test_fraud} fraud`;
  const rows = [
    ["F1-score", f.f1, x.f1, 3],
    ["Precision", f.precision, x.precision, 3],
    ["Recall", f.recall, x.recall, 3],
    ["PR-AUC", f.pr_auc, x.pr_auc, 3],
  ];
  $("#ledgerBody").innerHTML = rows.map(([l, a, b, d]) =>
    `<tr><td>${l}</td><td class="${a > b ? "best" : ""}">${fmt.dec(a, d)}</td><td class="${b > a ? "best" : ""}">${fmt.dec(b, d)}</td></tr>`).join("") +
    `<tr><td>Fraud tertangkap</td><td>${f.tp} / ${M.test_fraud}</td><td>${x.tp} / ${M.test_fraud}</td></tr>` +
    `<tr><td>Normal salah dituduh</td><td>${f.fp}</td><td>${x.fp}</td></tr>`;
  $("#ledgerNote").textContent = "Angka tebal adalah nilai yang lebih baik.";
}

/* ============================================================ Cek transaksi */
function buildInputs() {
  $("#keySliders").innerHTML = KEY_FEATURES.map((f) => `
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
  const list = state.meta.samples.filter((s) => state.sampleFilter === "all" || String(s.label) === state.sampleFilter);
  $("#sampleSelect").innerHTML = list.map((s) => `<option value="${s.id}">${s.id}, ${fmt.eur(s.amount)}, ${s.label ? "fraud" : "normal"}</option>`).join("");
}

async function loadSample(id) {
  const s = await api(`/api/sample/${id}`);
  state.features = { ...s.features };
  state.original = { _id: s.id };
  $("#sampleSelect").value = id;
  $("#actualLabel").innerHTML = `Label asli ${s.id}: ${s.label ? '<span class="tag tag-fraud">fraud</span>' : '<span class="tag tag-ok">normal</span>'}`;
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
    setProb("#gaugeFFNN", r.proba.ffnn, r.thresholds.ffnn);
    setProb("#gaugeXGB", r.proba.xgboost, r.thresholds.xgboost);
    renderShap(r.shap.contributions);
  } catch (e) {
    toast(e.message);
  } finally {
    btn.classList.remove("loading");
  }
}

function renderVerdict(r) {
  const v = r.verdict;
  const copy = {
    high: ["Fraud", "Kedua model menandai transaksi ini."],
    medium: ["Perlu dicek", `Hanya ${v.flag_xgboost ? "XGBoost" : "FFNN"} yang menandai transaksi ini. Model lainnya menilai normal.`],
    low: ["Normal", "Probabilitas dari kedua model di bawah threshold."],
  };
  const [title, sub] = copy[v.level];
  const box = $("#verdict");
  box.className = `verdict ${v.level}`;
  box.innerHTML = `<div class="verdict-title">${title}</div><div class="verdict-sub">${sub}</div>`;
}

function setProb(sel, p, th) {
  const g = $(sel);
  const fill = $(".prob-fill", g);
  fill.style.width = (p * 100).toFixed(2) + "%";
  fill.classList.toggle("over", p >= th);
  $(".prob-th", g).style.left = `calc(${(th * 100).toFixed(2)}% - 1px)`;
  $(".g-val", g).textContent = fmt.pct(p);
  $(".g-thv", g).textContent = fmt.dec(th, 3);
}

function renderShap(contribs) {
  const top = contribs.slice(0, 10);
  const maxAbs = Math.max(...top.map((c) => Math.abs(c.shap)), 0.5);
  $("#shapChart").innerHTML = top.map((c) => {
    const w = (Math.abs(c.shap) / maxAbs) * 38;
    const pos = c.shap >= 0;
    const left = pos ? 50 : 50 - w;
    const numPos = pos ? `left:calc(${50 + w}% + 5px)` : `right:calc(${50 + w}% + 5px)`;
    return `<div class="shap-row" title="${c.feature} = ${c.value.toFixed(4)}, SHAP ${c.shap.toFixed(3)}">
      <div class="shap-name"><b>${c.feature}</b><span class="sv"> = ${fmt.val(c.feature, c.value)}</span></div>
      <div class="shap-track"><div class="shap-bar ${pos ? "pos" : "neg"}" style="left:${left}%;width:${w}%"></div>
      <span class="shap-num" style="${numPos}">${pos ? "+" : "−"}${Math.abs(c.shap).toFixed(2)}</span></div></div>`;
  }).join("");

  const up = contribs.filter((c) => c.shap > 0).slice(0, 2);
  const down = contribs.filter((c) => c.shap < 0).slice(0, 2);
  const name = (c) => `<b>${c.feature}</b> (${fmt.val(c.feature, c.value)})`;
  const parts = [];
  if (up.length) parts.push(`${up.map(name).join(" dan ")} paling menaikkan risiko`);
  if (down.length) parts.push(`${down.map(name).join(" dan ")} paling menurunkannya`);
  $("#explainText").innerHTML = parts.length ? `Untuk transaksi ini, ${parts.join(", sedangkan ")}.` : "";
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
  $("#resetBtn").onclick = () => { if (state.original) { loadSample(state.original._id); toast("Nilai fitur dikembalikan ke aslinya"); } };
  loadSample(state.meta.samples.find((s) => s.label === 1).id);
}

/* ============================================================ Batch */
function initBatch() {
  const dz = $("#dropzone");
  const input = $("#fileInput");
  dz.addEventListener("click", (e) => { if (!e.target.closest("a")) input.click(); });
  dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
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
  return { header: split(lines[0] || ""), rows: lines.slice(1).map(split) };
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
    if (!rows.length) throw new Error("File CSV tidak berisi baris data.");
    if (rows.length > MAX_ROWS) throw new Error(`File berisi ${fmt.int(rows.length)} baris. Maksimal ${fmt.int(MAX_ROWS)}.`);

    const idx = feats.map((f) => header.indexOf(f));
    const iId = header.indexOf("transaction_id");
    const iClass = header.indexOf("Class");
    const X = rows.map((r, n) => idx.map((i) => {
      const v = Number(r[i]);
      if (r[i] === undefined || r[i] === "" || Number.isNaN(v)) throw new Error(`Baris ${n + 2}, kolom ${header[i]}: "${r[i] ?? ""}" bukan angka.`);
      return v;
    }));

    const pF = [];
    const pX = [];
    for (let i = 0; i < X.length; i += CHUNK) {
      btn.textContent = `Memproses ${fmt.int(Math.min(i + CHUNK, X.length))} dari ${fmt.int(X.length)}`;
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
        id: iId >= 0 && rows[i][iId] ? rows[i][iId] : `baris ${i + 1}`,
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
    $("#batchResult").scrollIntoView({ behavior: "smooth", block: "start" });
    toast(`${fmt.int(out.length)} transaksi selesai diproses`);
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
  $("#bActual").textContent = `(${ev.actual_fraud} fraud asli)`;
  const models = [["FFNN", "FFNN"], ["XGBoost", "XGBoost"], ["Gabungan", "Salah satu model"]];
  const keys = ["precision", "recall", "f1"];
  const best = Object.fromEntries(keys.map((k) => [k, Math.max(...models.map(([m]) => ev[m][k]))]));
  $("#evalTable").innerHTML =
    `<tr><th>Model</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1-score</th><th class="num">TP</th><th class="num">FP</th><th class="num">FN</th></tr>` +
    models.map(([m, label]) => `<tr><td>${label}</td>` +
      keys.map((k) => `<td class="num ${ev[m][k] === best[k] ? "best" : ""}">${fmt.dec(ev[m][k])}</td>`).join("") +
      `<td class="num">${ev[m].tp}</td><td class="num">${ev[m].fp}</td><td class="num">${ev[m].fn}</td></tr>`).join("");
}

function pbar(p, th) {
  return `<div class="pbar"><div class="pbar-track"><div class="pbar-fill ${p >= th ? "over" : ""}" style="width:${Math.max(p * 100, 0.5)}%"></div></div><span>${fmt.pct(p)}</span></div>`;
}

function renderRows() {
  const th = state.meta.thresholds;
  const rows = state.batchRows.filter((r) => state.rowFilter === "all" || r.votes > 0);
  const hasLabel = rows.length && "label" in rows[0];
  const status = {
    high: '<span class="tag tag-fraud">fraud, 2 model</span>',
    medium: '<span class="tag tag-warn">cek, 1 model</span>',
    low: '<span class="muted">normal</span>',
  };
  $("#resultTable").innerHTML =
    `<tr><th>ID</th><th class="num">Amount</th><th>FFNN</th><th>XGBoost</th><th>Status</th>${hasLabel ? "<th>Label asli</th>" : ""}</tr>` +
    rows.slice(0, 1000).map((r) => `<tr><td class="mono">${r.id}</td><td class="num">${fmt.eur(r.amount)}</td>
      <td>${pbar(r.proba_ffnn, th.ffnn)}</td><td>${pbar(r.proba_xgboost, th.xgboost)}</td><td>${status[r.level]}</td>
      ${hasLabel ? `<td>${r.label ? '<span class="c-fraud">fraud</span>' : '<span class="muted">normal</span>'}</td>` : ""}</tr>`).join("") +
    (rows.length > 1000 ? `<tr><td colspan="6" class="muted">Tabel hanya menampilkan 1.000 dari ${fmt.int(rows.length)} baris. Unduh CSV untuk hasil lengkap.</td></tr>` : "") +
    (!rows.length ? `<tr><td colspan="6" class="muted">Tidak ada transaksi yang ditandai.</td></tr>` : "");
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
function initPerformance() {
  const M = state.meta.metrics;
  const f = M.FFNN.tuned_threshold;
  const x = M.XGBoost.tuned_threshold;
  const T = state.meta.training;
  $("#perfIntro").textContent = `Evaluasi pada ${fmt.int(M.test_size)} transaksi data test, ${M.test_fraud} di antaranya fraud. Kedua model belum pernah melihat data ini saat training.`;

  const rows = [
    ["group", "Metrik utama"],
    ["F1-score", f.f1, x.f1, 4, true],
    ["Precision", f.precision, x.precision, 4, true],
    ["Recall", f.recall, x.recall, 4, true],
    ["PR-AUC", f.pr_auc, x.pr_auc, 4, true],
    ["ROC-AUC", f.roc_auc, x.roc_auc, 4, true],
    ["Accuracy", f.accuracy, x.accuracy, 4, true],
    ["group", "Confusion matrix"],
    ["Fraud tertangkap (TP)", f.tp, x.tp, 0, true],
    ["Normal salah dituduh (FP)", f.fp, x.fp, 0, false],
    ["Fraud lolos (FN)", f.fn, x.fn, 0, false],
    ["group", "Training"],
    ["Threshold", f.threshold, x.threshold, 3, null],
    ["Waktu training (detik)", T.ffnn.train_time_sec, T.xgboost.train_time_sec, 1, false],
  ];
  $("#compareTable").innerHTML =
    `<tr><th></th><th class="num"><i class="dot dot-ffnn"></i>FFNN</th><th class="num"><i class="dot dot-xgb"></i>XGBoost</th></tr>` +
    rows.map((r) => {
      if (r[0] === "group") return `<tr class="group"><td colspan="3">${r[1]}</td></tr>`;
      const [label, a, b, d, higher] = r;
      const aBest = higher === null ? false : higher ? a > b : a < b;
      const bBest = higher === null ? false : higher ? b > a : b < a;
      const show = (v) => (d === 0 ? fmt.int(v) : fmt.dec(v, d));
      return `<tr><td>${label}</td><td class="num ${aBest ? "best" : ""}">${show(a)}</td><td class="num ${bBest ? "best" : ""}">${show(b)}</td></tr>`;
    }).join("");

  $("#perfNotes").innerHTML = `
    <p><b>XGBoost lebih baik secara keseluruhan.</b> F1-score-nya ${fmt.dec(x.f1)}, sedangkan FFNN ${fmt.dec(f.f1)}. Selisih terbesar ada di precision: XGBoost hanya salah menuduh ${x.fp} transaksi normal, FFNN ${f.fp}.</p>
    <p><b>Jumlah fraud yang tertangkap hampir sama</b>, ${x.tp} dan ${f.tp} dari ${M.test_fraud}. PR-AUC kedua model juga hampir sama (${fmt.dec(x.pr_auc)} dan ${fmt.dec(f.pr_auc)}), jadi kemampuan keduanya mengurutkan transaksi dari yang paling berisiko setara.</p>
    <p><b>Akurasi tidak membedakan kedua model.</b> Keduanya di atas 99,9%, dan menebak "normal" untuk semua transaksi pun sudah 99,83%.</p>`;

  const img = $("#figImg");
  $$("#figTabs button").forEach((b) => (b.onclick = () => {
    $$("#figTabs button").forEach((t) => t.classList.remove("active"));
    b.classList.add("active");
    img.src = "/figures/" + b.dataset.fig;
    img.alt = b.textContent;
  }));
}

function initDataset() {
  const e = state.meta.eda;
  $("#edaCards").innerHTML = [
    ["Transaksi", fmt.int(e.rows)],
    ["Kolom", e.columns],
    ["Fraud", fmt.int(e.fraud)],
    ["Porsi fraud", e.fraud_pct.toLocaleString("id-ID") + "%"],
  ].map(([l, v], i) => `<div><dt>${l}</dt><dd class="${i >= 2 ? "c-fraud" : ""}">${v}</dd></div>`).join("");
  $("#imbNormal").textContent = `${fmt.int(e.normal)} : ${fmt.int(e.fraud)}`;
  $("#imbFraud").style.width = e.fraud_pct + "%";
}

/* ============================================================ start */
document.addEventListener("DOMContentLoaded", async () => {
  initNav();
  initLightbox();
  try {
    state.meta = await api("/api/meta");
  } catch (e) {
    toast("Server tidak bisa dihubungi. Muat ulang halaman.");
    return;
  }
  initLedger();
  initCheck();
  initBatch();
  initPerformance();
  initDataset();
});
