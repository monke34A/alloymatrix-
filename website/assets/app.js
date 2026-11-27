/* AlloyMatrix front-end. All logic mirrors material_ai.py. */
(async function () {
const D = await (await fetch('data/materials.json')).json();
const R = D.rows.map(r => Object.fromEntries(D.cols.map((c, i) => [c, r[i]])));
const CRIT = D.criteria, KEYS = Object.keys(CRIT), CL = D.clusters;
const NC = Object.keys(CL).length;
const FAMS = [...new Set(R.map(r => r.Family))].sort();
const $ = id => document.getElementById(id);
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const ccol = i => css('--c' + i);
const fmt = (k, v) => (k === 'E' || k === 'G') ? (v / 1000).toFixed(0) + 'k' : (Math.round(v * 10) / 10).toLocaleString();
const RANGE = {}; KEYS.forEach(k => { const a = R.map(r => r[k]); RANGE[k] = [Math.min(...a), Math.max(...a)]; });
const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

/* ---------------- canvas helpers ---------------- */
function setup(cv) {
  const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  cv.width = W * dpr; cv.height = H * dpr;
  const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
  return { ctx, W, H };
}
function grid(ctx, x0, y0, x1, y1, nx, ny, col) {
  ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.beginPath();
  for (let i = 0; i <= nx; i++) { const x = x0 + i * (x1 - x0) / nx; ctx.moveTo(x, y0); ctx.lineTo(x, y1); }
  for (let i = 0; i <= ny; i++) { const y = y0 + i * (y1 - y0) / ny; ctx.moveTo(x0, y); ctx.lineTo(x1, y); }
  ctx.stroke();
}

/* ---------------- hero ---------------- */
$('f-data').textContent = `${R.length.toLocaleString()} wrought and cast metals`;

function drawAshby() {
  const cv = $('ashby'), { ctx, W, H } = setup(cv), p = 10;
  const xs = R.map(r => r.TSNE1), ys = R.map(r => r.TSNE2);
  const X0 = Math.min(...xs), X1 = Math.max(...xs), Y0 = Math.min(...ys), Y1 = Math.max(...ys);
  const sx = x => p + (x - X0) / (X1 - X0) * (W - 2 * p), sy = y => H - p - (y - Y0) / (Y1 - Y0) * (H - 2 * p);
  ctx.globalAlpha = .8;
  R.forEach(r => { ctx.fillStyle = ccol(r.Cluster); ctx.beginPath(); ctx.arc(sx(r.TSNE1), sy(r.TSNE2), 2.2, 0, 7); ctx.fill(); });
  ctx.globalAlpha = 1;
}

/* ---------------- data section ---------------- */
$('data-lead').textContent = `The source table (Kaggle materials dataset) has ${D.raw_shape[0].toLocaleString()} rows and ${D.raw_shape[1]} columns drawn from ${Object.keys(D.standards).length} national standards. After the corrections below, ${D.clean_n.toLocaleString()} materials remain, each with a complete set of properties.`;
const FIXN = [8, 4, D.gbad, '3 cols', 206, 1089, 4];
const FIXT = [
  'Yield strength stored as text, for example "280 max". Converted to numbers.',
  'Yield strength above tensile strength, which cannot happen. Capped at tensile strength.',
  'Shear modulus roughly ten times too high, a data-entry error. Recalculated from G = E / 2(1 + μ).',
  'ID, pH and HV columns. pH and HV are about 89 % empty, so all three were dropped.',
  'Missing elongation. Filled with KNN (k = 5) using materials from the same family.',
  'Missing Brinell hardness. Estimated from tensile strength with a log-log fit per family.',
  'Exact duplicate rows. Removed.'
];
$('fixes').innerHTML = FIXT.map((t, i) => `<li><span class="n">${FIXN[i]}</span><span>${t}</span></li>`).join('');
const MISS_NAME = { 'Heat treatment': 'Heat treatment', A5: 'A5 elongation', Bhn: 'Bhn hardness', pH: 'pH', Desc: 'Description', HV: 'HV hardness' };
$('missing').innerHTML = Object.entries(D.missing).sort((a, b) => b[1] - a[1])
  .map(([k, v]) => `<div class="bar"><span class="k">${MISS_NAME[k] || k}</span><span class="t"><i style="width:${v}%"></i></span><span class="v">${v}%</span></div>`).join('');

function drawImp() {
  const cv = $('imp'), { ctx, W, H } = setup(cv);
  const L = 40, B = 24, T = 6, Rr = 8, xMax = 2300, yMax = 650;
  const sx = v => L + v / xMax * (W - L - Rr), sy = v => H - B - v / yMax * (H - B - T);
  grid(ctx, L, T, W - Rr, H - B, 4, 4, css('--line2'));
  ctx.fillStyle = css('--muted'); ctx.font = '10px ' + css('--f-mono');
  for (let i = 0; i <= 4; i++) { ctx.textAlign = 'center'; ctx.fillText(Math.round(xMax * i / 4), sx(xMax * i / 4), H - 7); ctx.textAlign = 'right'; ctx.fillText(Math.round(yMax * i / 4), L - 5, sy(yMax * i / 4) + 3); }
  [[1, '--warm'], [0, '--cool']].forEach(([f, c]) => {
    ctx.fillStyle = css(c); ctx.globalAlpha = .55;
    R.filter(r => r.Bhn_imputed === f).forEach(r => { ctx.beginPath(); ctx.arc(sx(r.Su), sy(r.Bhn), 2, 0, 7); ctx.fill(); });
  });
  ctx.globalAlpha = 1; ctx.textAlign = 'left'; ctx.font = '11px ' + css('--f-body');
  ctx.fillStyle = css('--cool'); ctx.fillText('● measured', L + 8, T + 14);
  ctx.fillStyle = css('--warm'); ctx.fillText('● filled in', L + 90, T + 14);
  ctx.fillStyle = css('--muted'); ctx.textAlign = 'right'; ctx.fillText('Su (MPa) →', W - Rr, H - B - 6);
}

/* ---------------- clusters ---------------- */
let proj = 'PCA', hidden = new Set(), pts = [];
const USE = n => n.includes('Steel (high') ? 'Shafts, gears, springs, turbine rotors, fasteners'
  : n.includes('Steel (medium') ? 'Frames, weldments, casings, structural members'
  : n.includes('Cast iron') ? 'Engine blocks, machine beds, housings, brake parts'
  : n.includes('Copper') ? 'Bushings, bearings, heat exchangers, electrical parts'
  : n.includes('low-strength') ? 'Covers, ducts, fins, lightly loaded housings'
  : 'Lightweight structural parts, brackets, aerospace frames';

function drawScatter() {
  const cv = $('scatter'), { ctx, W, H } = setup(cv);
  const ky = proj === 'PCA' ? 'PCA2' : 'TSNE2';
  const KX = proj === 'PCA' ? 'PCA1' : 'TSNE1';
  const xs = R.map(r => r[KX]), ys = R.map(r => r[ky]);
  const X0 = Math.min(...xs), X1 = Math.max(...xs), Y0 = Math.min(...ys), Y1 = Math.max(...ys), p = 22;
  const sx = x => p + (x - X0) / (X1 - X0) * (W - 2 * p), sy = y => H - p - (y - Y0) / (Y1 - Y0) * (H - 2 * p);
  ctx.fillStyle = css('--bg'); ctx.fillRect(0, 0, W, H);
  grid(ctx, p, p, W - p, H - p, 6, 4, css('--line2'));
  ctx.fillStyle = css('--muted'); ctx.font = '11px ' + css('--f-mono');
  const lab = proj === 'PCA' ? [`PC1 (${(D.pca_var[0] * 100).toFixed(0)}%) →`, `PC2 (${(D.pca_var[1] * 100).toFixed(0)}%) →`] : ['t-SNE 1 →', 't-SNE 2 →'];
  ctx.textAlign = 'right'; ctx.fillText(lab[0], W - p, H - 6);
  ctx.save(); ctx.translate(13, p); ctx.rotate(-Math.PI / 2); ctx.fillText(lab[1], 0, 0); ctx.restore();
  pts = [];
  ctx.globalAlpha = .75;
  R.forEach(r => { if (hidden.has(r.Cluster)) return; const x = sx(r[KX]), y = sy(r[ky]); pts.push({ x, y, r });
    ctx.fillStyle = ccol(r.Cluster); ctx.beginPath(); ctx.arc(x, y, 3, 0, 7); ctx.fill(); });
  ctx.globalAlpha = 1;
  $('proj-lbl').textContent = proj === 'PCA' ? `PCA projection. The first two components explain ${((D.pca_var[0] + D.pca_var[1]) * 100).toFixed(0)}% of the variance.` : 't-SNE projection, perplexity 40.';
}
function legend() {
  $('legend').innerHTML = Object.entries(CL).map(([i, n]) => `<button data-c="${i}" aria-pressed="${!hidden.has(+i)}"><span class="dot" style="background:var(--c${i})"></span>${n} · ${R.filter(r => r.Cluster == i).length}</button>`).join('');
}
$('legend').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; const c = +b.dataset.c; hidden.has(c) ? hidden.delete(c) : hidden.add(c); legend(); drawScatter(); });
['pca', 'tsne'].forEach(m => $('p-' + m).onclick = () => { proj = m === 'pca' ? 'PCA' : 'TSNE'; ['pca', 'tsne'].forEach(x => $('p-' + x).setAttribute('aria-pressed', x === m)); drawScatter(); });
const sc = $('scatter');
sc.addEventListener('mousemove', e => {
  const b = sc.getBoundingClientRect(), mx = e.clientX - b.left, my = e.clientY - b.top;
  let best = null, d = 80; pts.forEach(q => { const dd = (q.x - mx) ** 2 + (q.y - my) ** 2; if (dd < d) { d = dd; best = q; } });
  const t = $('tip'); if (!best) { t.hidden = true; return; }
  t.hidden = false; t.innerHTML = `<b>${best.r.Name}</b><br>${CL[best.r.Cluster]}<br>Su ${best.r.Su} · Sy ${best.r.Sy} MPa · ρ ${best.r.Ro}`;
  t.style.left = Math.max(0, Math.min(mx + 14, b.width - 240)) + 'px'; t.style.top = (my + 14) + 'px';
});
sc.addEventListener('mouseleave', () => $('tip').hidden = true);

const prof = D.profile;
$('ccards').innerHTML = prof.map(p => `<article class="ccard" style="--cc:var(--c${p.Cluster})">
  <h3><span class="dot"></span>${p.ClusterName}</h3><p class="use">Typical use: ${USE(p.ClusterName).toLowerCase()}</p>
  <dl><div><dt>Materials</dt><dd>${p.count}</dd></div><div><dt>Su MPa</dt><dd>${p.Su}</dd></div><div><dt>Sy MPa</dt><dd>${p.Sy}</dd></div>
  <div><dt>A5 %</dt><dd>${p.A5}</dd></div><div><dt>HB</dt><dd>${p.Bhn}</dd></div><div><dt>ρ kg/m³</dt><dd>${p.Ro}</dd></div></dl></article>`).join('');

const XF = FAMS;
$('xtab').innerHTML = `<table><thead><tr><th class="n">Cluster</th>${XF.map(f => `<th>${f.replace(' alloy', '').replace(' steel', ' st.')}</th>`).join('')}</tr></thead><tbody>${
  Object.entries(D.crosstab).map(([c, row]) => `<tr><td class="n"><span class="dot" style="background:var(--c${c})"></span>${CL[c]}</td>${XF.map(f => { const v = row[f] || 0; return `<td style="${v ? 'font-weight:600' : 'color:var(--muted)'}">${v}</td>`; }).join('')}</tr>`).join('')}</tbody></table>`;

const PF = ['Su', 'Sy', 'A5', 'Bhn', 'E', 'Ro', 'Sp_str'];
const PFN = { Su: 'Su MPa', Sy: 'Sy MPa', A5: 'A5 %', Bhn: 'HB', E: 'E GPa', Ro: 'ρ kg/m³', Sp_str: 'Su/ρ' };
const MED = Object.fromEntries(PF.map(k => [k, median(R.map(r => r[k]))]));
const SD = Object.fromEntries(PF.map(k => { const a = R.map(r => r[k]), m = a.reduce((x, y) => x + y, 0) / a.length; return [k, Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / a.length)]; }));
$('profile').innerHTML = `<table><thead><tr><th class="n">Cluster</th><th>n</th>${PF.map(k => `<th>${PFN[k]}</th>`).join('')}</tr></thead><tbody>${
  prof.map(p => `<tr><td class="n"><span class="dot" style="background:var(--c${p.Cluster})"></span>${p.ClusterName}</td><td class="r">${p.count}</td>${PF.map(k => {
    const z = Math.max(-1.5, Math.min(1.5, (p[k] - MED[k]) / SD[k])), a = Math.abs(z) / 1.5 * 45;
    const bg = `color-mix(in srgb, var(${z > 0 ? '--warm' : '--cool'}) ${a.toFixed(0)}%, transparent)`;
    return `<td class="h" style="background:${bg}">${k === 'E' ? (p[k] / 1000).toFixed(0) : p[k]}</td>`; }).join('')}</tr>`).join('')}</tbody></table>`;

function drawK() {
  // two stacked panels sharing the k axis (never one chart with two y-scales)
  const cv = $('kchart'), { ctx, W, H } = setup(cv), ks = D.ks;
  const L = 50, Rr = 12, gap = 30, B = 22, ph = (H - B - gap - 16) / 2;
  const sx = k => L + (k - 2) / 8 * (W - L - Rr);
  const panels = [
    { key: 'inertia', title: 'Inertia (lower is tighter)', c: '--cool', top: 16, lo: 0, hi: Math.ceil(Math.max(...ks.map(k => k.inertia)) / 1000) * 1000, fmt: v => Math.round(v) },
    { key: 'silhouette', title: 'Silhouette score (higher is better separated)', c: '--warm', top: 16 + ph + gap, lo: .35, hi: .55, fmt: v => v.toFixed(2) },
  ];
  ctx.font = '10px ' + css('--f-mono');
  panels.forEach(p => {
    const sy = v => p.top + ph - (v - p.lo) / (p.hi - p.lo) * ph;
    grid(ctx, L, p.top, W - Rr, p.top + ph, 8, 2, css('--line2'));
    ctx.fillStyle = css('--muted'); ctx.globalAlpha = .12; ctx.fillRect(sx(5.6), p.top, sx(6.4) - sx(5.6), ph); ctx.globalAlpha = 1;
    ctx.textAlign = 'right'; ctx.fillStyle = css('--muted');
    for (let i = 0; i <= 2; i++) { const v = p.lo + (p.hi - p.lo) * i / 2; ctx.fillText(p.fmt(v), L - 6, sy(v) + 3); }
    ctx.textAlign = 'left'; ctx.fillStyle = css('--ink'); ctx.font = '600 11px ' + css('--f-body');
    ctx.fillText(p.title, L, p.top - 5); ctx.font = '10px ' + css('--f-mono');
    ctx.strokeStyle = css(p.c); ctx.fillStyle = css(p.c); ctx.lineWidth = 2; ctx.beginPath();
    ks.forEach((k, i) => i ? ctx.lineTo(sx(k.k), sy(k[p.key])) : ctx.moveTo(sx(k.k), sy(k[p.key]))); ctx.stroke();
    ks.forEach(k => { ctx.beginPath(); ctx.arc(sx(k.k), sy(k[p.key]), k.k === 6 ? 4.5 : 3, 0, 7); ctx.fill(); });
  });
  ctx.fillStyle = css('--muted'); ctx.textAlign = 'center';
  ks.forEach(k => ctx.fillText('k=' + k.k, sx(k.k), H - 6));
}

/* ---------------- assistant ---------------- */
const WCOL = ['--c0', '--c1', '--c2', '--c3', '--c4', '--c5', '--w6', '--w7', '--w8'];
let st = { weights: {}, cons: {}, fams: [], method: 'wsm', preset: null };
const KW = [
  [/light|weight|low density|aerospace|portable/, { Ro: 5, Sp_str: 4 }],
  [/strong|strength|load|high stress|gear|shaft/, { Su: 4, Sy: 4 }],
  [/yield|no permanent|deform/, { Sy: 5 }],
  [/ductil|tough|impact|crash|elong|weld/, { A5: 5 }],
  [/hard|wear|abras|gear|cutting/, { Bhn: 5 }],
  [/stiff|rigid|deflect|vibration/, { E: 5, Sp_stiff: 3 }],
  [/torsion|shaft|twist/, { G: 4, Sy: 3 }],
  [/rotat|turbine|fatigue|cyclic/, { Su: 4, Sy: 4, A5: 3 }],
  [/spring/, { Sy: 5 }],
];
const FW = { alumin: 'Aluminium alloy', magnes: 'Magnesium alloy', copper: 'Copper alloy', bronze: 'Copper alloy', brass: 'Copper alloy', 'cast iron': 'Cast iron', stainless: 'Stainless steel', corrosion: 'Stainless steel' };
const NUMPAT = { Su: 'tensile|uts|ultimate', Sy: 'yield', A5: 'elongation|ductility', Bhn: 'hardness|bhn|hb', E: 'modulus|young', Ro: 'density' };
function parse(text) {
  const t = text.toLowerCase(), w = {}, c = {}, f = [];
  KW.forEach(([re, ws]) => { if (re.test(t)) for (const k in ws) w[k] = Math.max(w[k] || 0, ws[k]); });
  for (const k in FW) if (t.includes(k) && !f.includes(FW[k])) f.push(FW[k]);
  for (const k in NUMPAT) {
    const m = t.match(new RegExp(`(?:${NUMPAT[k]})[^0-9]{0,25}?(above|over|>=?|at least|min(?:imum)?|below|under|<=?|at most|max(?:imum)?|less than|more than)?\\s*(\\d+(?:\\.\\d+)?)`));
    if (m) { const op = m[1] || 'above'; let v = +m[2]; if (k === 'E' && v < 1000) v *= 1000;
      const [lo, hi] = c[k] || [null, null]; c[k] = /^(below|under|<|at most|max|less)/.test(op) ? [lo, v] : [v, hi]; w[k] = w[k] || 3; }
  }
  if (/light|low density|aerospace|portable/.test(t) && !c.Ro) c.Ro = [null, 3000];
  if (/ductil|tough|impact|crash|weld/.test(t) && !c.A5) c.A5 = [10, null];
  if (!Object.keys(w).length) Object.assign(w, { Su: 3, Sy: 3, A5: 2, Ro: 2 });
  return { weights: w, cons: c, fams: f };
}
function rank() {
  const crit = KEYS.filter(k => (st.weights[k] || 0) > 0);
  const cand = R.filter(r => {
    for (const k in st.cons) { const [lo, hi] = st.cons[k]; if (lo != null && r[k] < lo) return false; if (hi != null && r[k] > hi) return false; }
    return !st.fams.length || st.fams.includes(r.Family);
  });
  if (!crit.length || !cand.length) return { crit, list: [], n: cand.length, w: [] };
  let w = crit.map(k => st.weights[k]); const s = w.reduce((a, b) => a + b, 0); w = w.map(x => x / s);
  const mx = crit.map(k => CRIT[k][2] === 'max');
  let score, parts;
  if (st.method === 'topsis') {
    const den = crit.map(k => Math.sqrt(cand.reduce((a, r) => a + r[k] * r[k], 0)) || 1);
    const V = cand.map(r => crit.map((k, j) => r[k] / den[j] * w[j]));
    const best = crit.map((_, j) => { const col = V.map(v => v[j]); return mx[j] ? Math.max(...col) : Math.min(...col); });
    const worst = crit.map((_, j) => { const col = V.map(v => v[j]); return mx[j] ? Math.min(...col) : Math.max(...col); });
    score = V.map(v => { let dp = 0, dn = 0; v.forEach((x, j) => { dp += (x - best[j]) ** 2; dn += (x - worst[j]) ** 2; }); dp = Math.sqrt(dp); dn = Math.sqrt(dn); return dn / (dp + dn + 1e-12); });
  } else {
    parts = cand.map(r => crit.map((k, j) => { const [lo, hi] = RANGE[k]; let x = (r[k] - lo) / (hi - lo || 1); if (!mx[j]) x = 1 - x; return x * w[j] * 100; }));
    score = parts.map(p => p.reduce((a, b) => a + b, 0) / 100);
  }
  const seen = new Set(), list = [];
  cand.map((r, i) => ({ r, s: score[i] * 100, p: parts ? parts[i] : null })).sort((a, b) => b.s - a.s)
    .forEach(o => { if (!seen.has(o.r.Name)) { seen.add(o.r.Name); list.push(o); } });
  return { crit, list, n: cand.length, w };
}
function buildAssistant() {
  $('crits').innerHTML = KEYS.map(k => { const [l, u, d] = CRIT[k]; return `<div class="crit">
    <label class="name" for="w-${k}">${l}<small>${u} · ${d === 'max' ? 'higher is better' : 'lower is better'}</small></label>
    <div class="row" style="gap:8px;flex-wrap:nowrap"><input type="range" id="w-${k}" min="0" max="5" step="1" value="0" data-k="${k}"><span class="wv" id="wv-${k}">0</span></div>
    <div class="lims"><label for="lo-${k}">min</label><input id="lo-${k}" data-k="${k}" data-b="0" inputmode="decimal" placeholder="–"><label for="hi-${k}">max</label><input id="hi-${k}" data-k="${k}" data-b="1" inputmode="decimal" placeholder="–"></div></div>`; }).join('');
  $('crits').addEventListener('input', e => {
    const k = e.target.dataset.k; if (!k) return;
    if (e.target.type === 'range') st.weights[k] = +e.target.value;
    else { const raw = e.target.value.trim(), v = raw === '' ? null : +raw; const c = st.cons[k] || [null, null]; c[+e.target.dataset.b] = (v == null || isNaN(v)) ? null : v;
      if (c[0] == null && c[1] == null) delete st.cons[k]; else st.cons[k] = c; }
    clearPreset(); renderA();
  });
  $('fams').innerHTML = FAMS.map(f => `<button class="chip" aria-pressed="false" data-f="${f}">${f}</button>`).join('');
  $('fams').addEventListener('click', e => { const f = e.target.dataset.f; if (!f) return; st.fams = st.fams.includes(f) ? st.fams.filter(x => x !== f) : [...st.fams, f]; clearPreset(); renderA(); });
  $('presets').innerHTML = Object.keys(D.presets).map(p => `<button class="chip" aria-pressed="false" data-p="${p}">${p}</button>`).join('');
  $('presets').addEventListener('click', e => { const p = e.target.dataset.p; if (!p) return; const P = D.presets[p];
    st.weights = { ...P.weights }; st.cons = JSON.parse(JSON.stringify(P.constraints)); st.fams = [...(P.families || [])];
    st.preset = p; $('pnote').textContent = P.note; $('parsed').textContent = ''; sync(); renderA(); });
  $('parse').onclick = () => { const p = parse($('req').value); Object.assign(st, { weights: p.weights, cons: p.cons, fams: p.fams }); clearPreset();
    const lim = Object.entries(p.cons).map(([k, [lo, hi]]) => `${k}${lo != null ? ' ≥ ' + lo : ''}${hi != null ? ' ≤ ' + hi : ''}`);
    $('parsed').textContent = 'Read as: weights ' + Object.entries(p.weights).map(([k, v]) => `${k} ${v}`).join(', ') + (lim.length ? '; limits ' + lim.join(', ') : '') + (p.fams.length ? '; ' + p.fams.join(', ') : '');
    sync(); renderA(); };
  $('req').addEventListener('keydown', e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) $('parse').click(); });
  ['wsm', 'topsis'].forEach(m => $('m-' + m).onclick = () => { st.method = m; ['wsm', 'topsis'].forEach(x => $('m-' + x).setAttribute('aria-pressed', x === m)); renderA(); });
}
function clearPreset() { st.preset = null; $('pnote').textContent = ''; }
function sync() { KEYS.forEach(k => { $('w-' + k).value = st.weights[k] || 0; const c = st.cons[k] || [null, null]; $('lo-' + k).value = c[0] ?? ''; $('hi-' + k).value = c[1] ?? ''; }); }
const SH = { Sp_str: 'Su/ρ', Sp_stiff: 'E/ρ', Ro: 'ρ' };
function renderA() {
  KEYS.forEach(k => $('wv-' + k).textContent = st.weights[k] || 0);
  document.querySelectorAll('#presets .chip').forEach(b => b.setAttribute('aria-pressed', b.dataset.p === st.preset));
  document.querySelectorAll('#fams .chip').forEach(b => b.setAttribute('aria-pressed', st.fams.includes(b.dataset.f)));
  const { crit, list, n, w } = rank(), top = list.slice(0, 12), b = top[0];
  $('summary').innerHTML = `<div class="stat"><div class="k">Materials passing all limits</div><div class="v">${n.toLocaleString()} <span style="font-size:.9rem;color:var(--muted)">/ ${R.length.toLocaleString()}</span></div></div>
    <div class="stat best"><div class="k">First choice</div><div class="v">${b ? b.r.Name : '—'}</div></div>
    <div class="stat"><div class="k">Score (out of 100)</div><div class="v">${b ? b.s.toFixed(1) : '—'}</div></div>`;
  $('wbar').innerHTML = crit.map((k, j) => `<span style="width:${w[j] * 100}%;background:var(${WCOL[KEYS.indexOf(k)]})" title="${CRIT[k][0]}"></span>`).join('');
  $('wleg').innerHTML = crit.length ? crit.map((k, j) => `<span><i style="background:var(${WCOL[KEYS.indexOf(k)]})"></i>${CRIT[k][0]} ${(w[j] * 100).toFixed(0)}%</span>`).join('') : 'Set at least one importance above 0.';
  if (!crit.length) { $('rank').innerHTML = '<div class="empty">Give at least one property an importance above 0, or describe the application.</div>'; $('why').innerHTML = ''; return; }
  if (!top.length) { $('rank').innerHTML = '<div class="empty">No material meets every limit. Relax a minimum or maximum, or clear the family filter.</div>'; $('why').innerHTML = ''; return; }
  const smax = top[0].s || 1;
  $('rank').innerHTML = `<table><thead><tr><th>#</th><th class="n">Material</th><th>Score</th>${crit.map(k => `<th>${SH[k] || k}</th>`).join('')}</tr></thead><tbody class="rank">${
    top.map((o, i) => `<tr><td class="r">${i + 1}</td><td class="n wrap">${o.r.Name}<br><span class="pill"><span class="dot" style="background:var(--c${o.r.Cluster})"></span>${CL[o.r.Cluster]}</span></td>
    <td><div class="score"><span style="width:${Math.max(3, o.s / smax * 56)}px"></span><b>${o.s.toFixed(1)}</b></div></td>${crit.map(k => `<td>${fmt(k, o.r[k])}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
  if (st.method === 'wsm') {
    $('why').innerHTML = `<div style="display:grid;gap:10px">${top.slice(0, 5).map((o, i) => `<div style="display:grid;grid-template-columns:minmax(0,190px) minmax(0,1fr) 44px;gap:10px;align-items:center;font-size:.84rem">
      <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${o.r.Name}">${i + 1}. ${o.r.Name}</span>
      <span class="wbar" style="height:14px;background:var(--line2)">${o.p.map((v, j) => `<span style="width:${v}%;background:var(${WCOL[KEYS.indexOf(crit[j])]})" title="${CRIT[crit[j]][0]}: ${v.toFixed(1)} pts"></span>`).join('')}</span>
      <b style="font-family:var(--f-mono);font-weight:500;text-align:right">${o.s.toFixed(1)}</b></div>`).join('')}
      <p class="note">Points each of the top five earned per property, in the same colours as the weights above. The full bar width is 100 points.</p></div>`;
  } else {
    $('why').innerHTML = `<p class="note">TOPSIS compares each material with an ideal point (the best value of every weighted property) and a worst point. The score is its relative closeness to the ideal, so 100 would be a material that is best on every property. Switch to Weighted sum for a per-property breakdown.</p>`;
  }
}

/* ---------------- nav highlight ---------------- */
const links = [...document.querySelectorAll('nav.top a.l')];
const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) links.forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + e.target.id)); }), { rootMargin: '-45% 0px -50% 0px' });
document.querySelectorAll('section.sec').forEach(s => io.observe(s));

/* ---------------- boot ---------------- */
function drawAll() { drawAshby(); drawImp(); drawScatter(); drawK(); }
legend(); buildAssistant(); $('parse').click(); drawAll();
let rt; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(drawAll, 120); });
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', drawAll);
})();
