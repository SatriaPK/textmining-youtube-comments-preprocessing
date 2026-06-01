/* Corpus Dissection / UI controller.
   Fetch POST /api/process & /api/upload -> render stages, NLTK/SpaCy diff, TF-IDF cloud+chart+BoW. */

"use strict";

const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, txt) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (txt != null) n.textContent = txt;
  return n;
};

let DATA = null;
let chart = null;
let bigramChart = null;
const MAX_DOCS = 40;

document.addEventListener("DOMContentLoaded", () => {
  $("#edition-date").textContent = new Date().toLocaleDateString("id-ID", {
    day: "numeric", month: "long", year: "numeric",
  });
  
  $("#search-form").addEventListener("submit", (e) => handlePipelineSubmit(e, "crawl"));
  $("#upload-form").addEventListener("submit", (e) => handlePipelineSubmit(e, "upload"));
  $("#stage-tabs").addEventListener("click", onStageTab);

  initFormToggler();
});

/* ---------------- Toggler Form & Input File ---------------- */
function initFormToggler() {
  const btnCrawl = $("#mode-crawl");
  const btnUpload = $("#mode-upload");
  const formCrawl = $("#search-form");
  const formUpload = $("#upload-form");

  btnCrawl.addEventListener("click", (e) => {
    e.preventDefault();
    // Atur status aktif tombol tab
    btnCrawl.classList.add("is-active");
    btnUpload.classList.remove("is-active");
    
    // Tampilkan form crawl, sembunyikan form upload
    formCrawl.style.display = "flex";
    formUpload.style.display = "none";
    
    // Sesuaikan validasi wajib isi
    $("#query").setAttribute("required", "");
    $("#upload-query").removeAttribute("required");
    $("#csv-file").removeAttribute("required");
  });

  btnUpload.addEventListener("click", (e) => {
    e.preventDefault();
    // Atur status aktif tombol tab
    btnUpload.classList.add("is-active");
    btnCrawl.classList.remove("is-active");
    
    // Tampilkan form upload, sembunyikan form crawl
    formUpload.style.display = "flex";
    formCrawl.style.display = "none";
    
    // Sesuaikan validasi wajib isi
    $("#upload-query").setAttribute("required", "");
    $("#csv-file").setAttribute("required", "");
    $("#query").removeAttribute("required");
  });
}

/* ---------------- Unified Request Pipeline ---------------- */
async function handlePipelineSubmit(e, mode) {
  e.preventDefault();
  
  let targetUrl = "/api/process";
  let payload = null;
  let headers = {};
  let infoQuery = "";

  setBusy(true);
  hide("#error");
  hide("#results");
  show("#loading");

  if (mode === "crawl") {
    const query = $("#query").value.trim();
    if (!query) return;
    const max_results = parseInt($("#max_results").value, 10) || 100;
    
    infoQuery = query;
    targetUrl = "/api/process";
    headers = { "Content-Type": "application/json" };
    payload = JSON.stringify({ query, max_results });
  } else {
    const query = $("#upload-query").value.trim();
    const fileInput = $("#csv-file");
    if (!query || fileInput.files.length === 0) {
      fail("Field 'query' dan file CSV wajib diisi.");
      setBusy(false);
      hide("#loading");
      return;
    }

    infoQuery = query;
    targetUrl = "/api/upload";
    payload = new FormData();
    payload.append("query", query);
    payload.append("file", fileInput.files[0]);
  }

  $("#loading-text").textContent = `Menjalankan PySpark pipeline untuk "${infoQuery}" ...`;

  try {
    const res = await fetch(targetUrl, {
      method: "POST",
      headers: headers,
      body: payload,
    });
    const json = await res.json();
    if (!res.ok || json.status !== "success") {
      throw new Error(json.message || `Server error (${res.status})`);
    }
    DATA = json;
    render(json);
  } catch (err) {
    fail(err.message || String(err));
  } finally {
    setBusy(false);
    hide("#loading");
  }
}

function setBusy(b) {
  const btnCrawl = $("#run-btn");
  const btnUpload = $("#upload-btn");
  
  btnCrawl.disabled = b;
  btnUpload.disabled = b;
  
  const currentLabel = b ? "Memproses..." : "Bedah Korpus";
  btnCrawl.querySelector(".run-btn__label").textContent = currentLabel;
  btnUpload.querySelector(".run-btn__label").textContent = currentLabel;
}

function show(s) { $(s).hidden = false; }
function hide(s) { $(s).hidden = true; }
function fail(msg) {
  $("#error-text").textContent = msg;
  show("#error");
}

/* ---------------- render ---------------- */
function render(d) {
  $("#sum-total").textContent = (d.total_post ?? 0).toLocaleString("id-ID");
  $("#sum-query").textContent = d.query || "-";
  const cols = d.persisted?.mongo_collections || [];
  $("#sum-collections").textContent = cols.length ? cols.join(", ") : "-";
  $("#sum-rawfile").textContent = d.persisted?.raw_file || "-";

  renderDownloadBar(d.query);
  renderStage("raw");
  setActiveTab("raw");
  renderCompare();
  renderCloud();
  renderChart();
  renderBow();
  renderBigram();
  renderSimilarity();
  renderWord2Vec();

  show("#results");
  $("#results").scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderDownloadBar(query) {
  const bar = $("#download-bar");
  if (!query) { bar.hidden = true; return; }
  const q = encodeURIComponent(query);
  $("#dl-csv").href = `/api/download?query=${q}&format=csv`;
  $("#dl-parquet").href = `/api/download?query=${q}&format=parquet`;
  $("#dl-json").href = `/api/download?query=${q}&format=json`;
  bar.hidden = false;
}

/* ---------- 01 stages ---------- */
function onStageTab(e) {
  const btn = e.target.closest(".tab");
  if (!btn) return;
  const stage = btn.dataset.stage;
  setActiveTab(stage);
  renderStage(stage);
}
function setActiveTab(stage) {
  document.querySelectorAll("#stage-tabs .tab").forEach((t) =>
    t.classList.toggle("is-active", t.dataset.stage === stage)
  );
}
function renderStage(stage) {
  const view = $("#stage-view");
  view.innerHTML = "";
  const rows = (DATA?.stages?.[stage] || []).slice(0, MAX_DOCS);
  const isTokens = stage === "tokens_nltk" || stage === "tokens_spacy" || stage === "tokens_lemma" || stage === "stemmed" || stage === "tokens_bigram";

  const langById = indexLangById(DATA?.stages?.lang);
  rows.forEach((r) => {
    const doc = el("div", "doc");
    const idCell = el("div", "doc__id", "#" + shortId(r.id));
    const lg = langById[r.id];
    if (lg) {
      const badge = el("span", "lang-badge lang-" + lg, lg.toUpperCase());
      idCell.appendChild(document.createElement("br"));
      idCell.appendChild(badge);
    }
    doc.appendChild(idCell);
    const body = el("div", "doc__body");
    if (isTokens) {
      const toks = r.tokens || [];
      if (!toks.length) body.appendChild(el("span", "doc__empty", "(kosong setelah stemming / stopword)"));
      else toks.forEach((t) => body.appendChild(el("span", stage === "stemmed" ? "tok tok--stem" : "tok", t)));
    } else {
      const txt = (r.text || "").trim();
      body.appendChild(el("div", "doc__text" + (stage === "cleaned" ? " cleaned" : ""), txt || ""));
      if (!txt) body.firstChild.replaceWith(el("span", "doc__empty", "(kosong)"));
    }
    doc.appendChild(body);
    view.appendChild(doc);
  });

  const total = DATA?.stages?.[stage]?.length || 0;
  $("#stage-foot").textContent =
    total > MAX_DOCS ? `Menampilkan ${MAX_DOCS} dari ${total} komentar.` : `${total} komentar.`;
}

/* ---------- 02 NLTK vs SpaCy ---------- */
function renderCompare() {
  const view = $("#compare-view");
  view.innerHTML = "";
  const nltk = indexById(DATA?.stages?.tokens_nltk);
  const spacy = indexById(DATA?.stages?.tokens_spacy);

  const head = el("div", "cmp-head");
  head.appendChild(el("span", "", "#"));
  head.appendChild(el("span", "h-nltk", "NLTK"));
  head.appendChild(el("span", "h-spacy", "SpaCy"));
  view.appendChild(head);

  const ids = Object.keys(nltk).slice(0, MAX_DOCS);
  ids.forEach((id) => {
    const a = nltk[id] || [];
    const b = spacy[id] || [];
    const setA = new Set(a), setB = new Set(b);

    const row = el("div", "cmp-row");
    row.appendChild(el("div", "cmp-row__id", "#" + shortId(id)));
    row.appendChild(tokCol(a, setB, "cmp-col cmp-col--nltk", "only-nltk"));
    row.appendChild(tokCol(b, setA, "cmp-col", "only-spacy"));
    view.appendChild(row);
  });

  $("#compare-foot").textContent =
    `${ids.length} komentar dibandingkan / token bertanda = unik pada satu tokenizer.`;
}
function tokCol(tokens, otherSet, colCls, onlyCls) {
  const col = el("div", colCls);
  if (!tokens.length) { col.appendChild(el("span", "doc__empty", "(kosong)")); return col; }
  tokens.forEach((t) => {
    const cls = otherSet.has(t) ? "tok" : "tok " + onlyCls;
    col.appendChild(el("span", cls, t));
  });
  return col;
}

/* ---------- 03 TF-IDF cloud ---------- */
function renderCloud() {
  const box = $("#wordcloud");
  box.innerHTML = "";
  const items = (DATA?.tfidf?.wordcloud_data || DATA?.tfidf?.top_terms || []).slice(0, 40);
  if (!items.length) { box.appendChild(el("span", "doc__empty", "(tidak ada term)")); return; }
  const vals = items.map((d) => weightOf(d));
  const max = Math.max(...vals), min = Math.min(...vals);
  items.forEach((d) => {
    const w = weightOf(d);
    const t = max === min ? 0.5 : (w - min) / (max - min);
    const size = 15 + t * 56;                 
    const span = el("span", "cloud__w", textOf(d));
    span.style.fontSize = size.toFixed(1) + "px";
    span.style.color = t > 0.66 ? "var(--red)" : t > 0.33 ? "var(--ink)" : "var(--ink-faint)";
    span.style.opacity = (0.55 + t * 0.45).toFixed(2);
    span.title = `${textOf(d)} | ${w.toFixed(4)}`;
    box.appendChild(span);
  });
}

/* ---------- 03 TF-IDF bar chart ---------- */
function renderChart() {
  const terms = (DATA?.tfidf?.top_terms || []).slice(0, 15);
  const ctx = $("#tfidf-chart");
  if (chart) { chart.destroy(); chart = null; }
  if (!terms.length || typeof Chart === "undefined") return;

  chart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: terms.map((t) => t.term),
      datasets: [{
        data: terms.map((t) => t.score),
        backgroundColor: "#d8351b",
        hoverBackgroundColor: "#1b1813",
        borderWidth: 0,
        barPercentage: 0.82,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      plugins: { legend: { display: false }, tooltip: { displayColors: false } },
      scales: {
        x: { grid: { color: "#c9bfa8" }, ticks: { color: "#4a443a", font: { family: "JetBrains Mono", size: 10 } } },
        y: { grid: { display: false }, ticks: { color: "#1b1813", font: { family: "JetBrains Mono", size: 11 } } },
      },
    },
  });
}

/* ---------- 03 BoW comparison table ---------- */
function renderBow() {
  const body = $("#bow-body");
  body.innerHTML = "";
  const rows = DATA?.tfidf?.bow_comparison || [];
  if (!rows.length) {
    const tr = el("tr"); const td = el("td", "doc__empty", "(tidak ada data)"); td.colSpan = 3;
    tr.appendChild(td); body.appendChild(tr); return;
  }
  const maxTfidf = Math.max(...rows.map((r) => r.tfidf || 0)) || 1;
  rows.forEach((r) => {
    const tr = el("tr");
    tr.appendChild(el("td", "", r.term));
    const tf = el("td", "num");
    const bar = el("span", "bow-bar");
    bar.style.width = Math.max(2, ((r.tfidf || 0) / maxTfidf) * 60).toFixed(0) + "px";
    tf.appendChild(bar);
    tf.appendChild(document.createTextNode((r.tfidf ?? 0).toFixed(3)));
    tr.appendChild(tf);
    tr.appendChild(el("td", "num", String(r.bow ?? 0)));
    body.appendChild(tr);
  });
}

/* ---------- 3B bigram TF-IDF ---------- */
function renderBigram() {
  const panel = $("#bigram-panel");
  const top = DATA?.tfidf_bigram?.top_terms || [];
  if (!top.length) { panel.hidden = true; return; }
  panel.hidden = false;

  // cloud
  const box = $("#bigram-cloud");
  box.innerHTML = "";
  const items = (DATA?.tfidf_bigram?.wordcloud_data || top).slice(0, 30);
  const vals = items.map((d) => weightOf(d));
  const max = Math.max(...vals), min = Math.min(...vals);
  items.forEach((d) => {
    const w = weightOf(d);
    const t = max === min ? 0.5 : (w - min) / (max - min);
    const size = 13 + t * 38;
    const span = el("span", "cloud__w", textOf(d));
    span.style.fontSize = size.toFixed(1) + "px";
    span.style.color = t > 0.66 ? "var(--red)" : t > 0.33 ? "var(--ink)" : "var(--ink-faint)";
    span.style.opacity = (0.55 + t * 0.45).toFixed(2);
    span.title = `${textOf(d)} | ${w.toFixed(4)}`;
    box.appendChild(span);
  });

  // chart
  const ctx = $("#bigram-chart");
  if (bigramChart) { bigramChart.destroy(); bigramChart = null; }
  const slice = top.slice(0, 15);
  if (slice.length && typeof Chart !== "undefined") {
    bigramChart = new Chart(ctx, {
      type: "bar",
      data: {
        labels: slice.map((t) => t.term),
        datasets: [{
          data: slice.map((t) => t.score),
          backgroundColor: "#2a4d72",
          hoverBackgroundColor: "#1b1813",
          borderWidth: 0,
          barPercentage: 0.82,
        }],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        plugins: { legend: { display: false }, tooltip: { displayColors: false } },
        scales: {
          x: { grid: { color: "#c9bfa8" }, ticks: { color: "#4a443a", font: { family: "JetBrains Mono", size: 10 } } },
          y: { grid: { display: false }, ticks: { color: "#1b1813", font: { family: "JetBrains Mono", size: 11 } } },
        },
      },
    });
  }

  // bow comparison table
  const body = $("#bigram-bow-body");
  body.innerHTML = "";
  const rows = DATA?.tfidf_bigram?.bow_comparison || [];
  if (!rows.length) {
    const tr = el("tr"); const td = el("td", "doc__empty", "(tidak ada data)"); td.colSpan = 3;
    tr.appendChild(td); body.appendChild(tr); return;
  }
  const maxTfidf = Math.max(...rows.map((r) => r.tfidf || 0)) || 1;
  rows.forEach((r) => {
    const tr = el("tr");
    tr.appendChild(el("td", "", r.term));
    const tf = el("td", "num");
    const bar = el("span", "bow-bar");
    bar.style.background = "var(--blue)";
    bar.style.width = Math.max(2, ((r.tfidf || 0) / maxTfidf) * 60).toFixed(0) + "px";
    tf.appendChild(bar);
    tf.appendChild(document.createTextNode((r.tfidf ?? 0).toFixed(3)));
    tr.appendChild(tf);
    tr.appendChild(el("td", "num", String(r.bow ?? 0)));
    body.appendChild(tr);
  });
}

/* ---------- 04 similarity (optional) ---------- */
function renderSimilarity() {
  const rows = DATA?.tfidf?.similarity || DATA?.similarity || [];
  if (!Array.isArray(rows) || !rows.length) { hide("#sim-panel"); return; }
  const body = $("#sim-body");
  body.innerHTML = "";
  rows.slice(0, 25).forEach((r) => {
    const tr = el("tr");
    tr.appendChild(el("td", "", "#" + shortId(r.post_a ?? r.a ?? "?")));
    tr.appendChild(el("td", "", "#" + shortId(r.post_b ?? r.b ?? "?")));
    tr.appendChild(el("td", "num", Number(r.score ?? r.similarity ?? 0).toFixed(4)));
    body.appendChild(tr);
  });
  show("#sim-panel");
}

/* ---------- 05 word2vec (optional) ---------- */
function renderWord2Vec() {
  const sim = DATA?.word2vec?.similar_words || [];
  if (!Array.isArray(sim) || !sim.length) { hide("#w2v-panel"); return; }
  const view = $("#w2v-view");
  view.innerHTML = "";
  sim.forEach((g) => {
    const grp = el("div", "w2v-group");
    grp.appendChild(el("h4", "", g.query || g.word || "?"));
    (g.similar || []).forEach((pair) => {
      const word = Array.isArray(pair) ? pair[0] : pair.word;
      const sc = Array.isArray(pair) ? pair[1] : pair.score;
      grp.appendChild(el("span", "w2v-chip", `${word} | ${Number(sc).toFixed(2)}`));
    });
    view.appendChild(grp);
  });
  show("#w2v-panel");
}

/* ---------------- helpers ---------------- */
function indexById(arr) {
  const m = {};
  (arr || []).forEach((r) => { m[r.id] = r.tokens || []; });
  return m;
}
function indexLangById(arr) {
  const m = {};
  (arr || []).forEach((r) => { m[r.id] = r.lang || ""; });
  return m;
}
function shortId(id) { id = String(id); return id.length > 8 ? id.slice(0, 6) + ".." : id; }
function textOf(d) { return d.text ?? d.term ?? ""; }
function weightOf(d) { return Number(d.weight ?? d.value ?? d.score ?? 0); }