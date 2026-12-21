"use strict";
const $ = s => document.querySelector(s), view = $("#view");
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const num = (v, d = 1) => v == null || !Number.isFinite(+v) ? "—" : (+v).toLocaleString("tr-TR", { minimumFractionDigits: d, maximumFractionDigits: d });
const usd = v => v == null ? "—" : "$" + num(v, 2);
const pct = (v, d = 1) => v == null || !Number.isFinite(+v) ? "—" : (v > 0 ? "+" : v < 0 ? "−" : "") + "%" + num(Math.abs(v), d);
const tone = v => v == null ? "" : v > 0 ? "up" : v < 0 ? "down" : "";
const colored = (v, d) => `<span class="${tone(v)}">${pct(v, d)}</span>`;
const day = d => d ? new Date(d.slice(0, 10) + "T12:00:00").toLocaleDateString("tr-TR", { day: "numeric", month: "short", year: "numeric" }) : "—";
const COLORS = ["var(--s1)", "var(--s2)", "var(--s3)"];
const store = { get(k, d) { try { return JSON.parse(localStorage.getItem("sp500." + k)) ?? d; } catch { return d; } }, set(k, v) { try { localStorage.setItem("sp500." + k, JSON.stringify(v)); } catch { /* gizli sekme */ } } };
let rows = [], by = {}, perf, prices, model, patterns;
let watch = store.get("watch", []);
const state = { q: "", cat: "", sector: "", onlyWatch: false, sort: "sp500_rank", desc: false, picked: null, sim: store.get("sim", null), cmp: store.get("cmp", null), start: 0, amount: 10000 };

/* ---------- grafik ---------- */
let chartId = 0; const charts = {};
function lineChart(dates, series, unit) {
  const W = Math.max(280, view.clientWidth > 900 && location.hash.slice(1) in { "": 1, hisseler: 1 } ? view.clientWidth * .43 - 34 : Math.min(view.clientWidth, 1208) - 66), H = 260, L = 52, R = 12, T = 10, B = 24, all = series.flatMap(s => s.values).filter(v => v != null);
  if (!all.length) return '<p class="muted">Grafik için yeterli veri yok.</p>';
  let lo = Math.min(...all), hi = Math.max(...all); if (unit === "%") { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
  const raw = (hi - lo || 1) / 4, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= raw);
  lo = Math.floor(lo / step) * step; hi = Math.ceil(hi / step) * step; if (hi === lo) hi += step;
  const t = dates.map(d => +new Date(d)), x = i => L + (t[i] - t[0]) / (t.at(-1) - t[0] || 1) * (W - L - R), y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  const label = v => unit === "%" ? pct(v, step < 1 ? 1 : 0) : "$" + num(v, step < 1 ? 1 : 0);
  let g = "";
  for (let v = lo; v <= hi + step / 2; v += step) g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="${Math.abs(v) < step / 1e6 && unit === "%" ? "var(--mute)" : "var(--line)"}"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${label(Math.abs(v) < step / 1e6 ? 0 : v)}</text>`;
  [0, 1, 2, 3].forEach(k => { const i = Math.round(k * (dates.length - 1) / 3); g += `<text x="${x(i)}" y="${H - 6}" text-anchor="${k === 0 ? "start" : k === 3 ? "end" : "middle"}">${day(dates[i]).replace(/ \d{4}$/, "")}</text>`; });
  for (const s of series) { let d = "", pen = false; s.values.forEach((v, i) => { if (v == null) return; d += (pen ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1); pen = true; }); g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" ${s.dash ? 'stroke-dasharray="5 4"' : ""}/>`; }
  const id = "c" + ++chartId; charts[id] = { dates, series, x, W, unit };
  const last = s => s.values.filter(v => v != null).at(-1);
  return `<div class="legend">${series.map(s => `<span><i style="background:${s.color}"></i>${esc(s.name)} <b>${unit === "%" ? pct(last(s)) : usd(last(s))}</b></span>`).join("")}</div>
  <svg viewBox="0 0 ${W} ${H}" data-chart="${id}" role="img" aria-label="${esc(series.map(s => s.name + " " + (unit === "%" ? pct(last(s)) : usd(last(s)))).join(", "))}">${g}<line class="cross" y1="${T}" y2="${H - B}" stroke="var(--mute)" visibility="hidden"/></svg>`;
}
document.addEventListener("pointermove", e => {
  const svg = e.target.closest?.("svg[data-chart]"), tip = $("#tip");
  document.querySelectorAll(".cross").forEach(c => c.setAttribute("visibility", "hidden"));
  if (!svg) { tip.hidden = true; return; }
  const c = charts[svg.dataset.chart], r = svg.getBoundingClientRect(), px = (e.clientX - r.left) / r.width * c.W;
  let i = 0; c.dates.forEach((_, k) => { if (Math.abs(c.x(k) - px) < Math.abs(c.x(i) - px)) i = k; });
  const cross = svg.querySelector(".cross"); cross.setAttribute("x1", c.x(i)); cross.setAttribute("x2", c.x(i)); cross.setAttribute("visibility", "visible");
  tip.innerHTML = `<b>${day(c.dates[i])}</b><br>` + c.series.map(s => `${esc(s.name)}: ${c.unit === "%" ? pct(s.values[i]) : usd(s.values[i])}`).join("<br>");
  tip.hidden = false; tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = Math.max(8, e.clientY - tip.offsetHeight - 10) + "px";
});
function bars(items) {
  const lo = Math.min(0, ...items.map(i => i.value)), hi = Math.max(0, ...items.map(i => i.value)), span = hi - lo || 1, zero = -lo / span * 100;
  return items.map(i => `<div class="bar"><span>${esc(i.name)}</span><span class="track" style="--zero:${zero}%"><i class="${i.value < 0 ? "neg" : ""}" style="left:${i.value < 0 ? zero + i.value / span * 100 : zero}%;width:${Math.abs(i.value) / span * 100}%"></i></span><b>${i.text ?? pct(i.value)}</b></div>`).join("");
}
const tiles = list => `<div class="tiles">${list.map(([k, v, c]) => `<div><span>${k}</span><b class="${c || ""}">${v}</b></div>`).join("")}</div>`;

/* ---------- karne ---------- */
const money = v => v >= 1e9 ? "$" + num(v / 1e9, 1) + " milyar" : v >= 1e6 ? "$" + num(v / 1e6, 1) + " milyon" : "$" + num(v / 1e3, 0) + " bin";
const MEASURE = { forward_pe: ["Fiyat/kazanç", 1, ""], fcf_yield_pct: ["Nakit verimi", 1, "%"], revenue_growth_pct: ["Yıllık değişim", 1, "±"], earnings_growth_pct: ["Yıllık değişim", 1, "±"], net_margin_pct: ["Net marj", 1, "%"], roe_pct: ["Özsermaye kârlılığı", 1, "%"], net_debt_ebitda: ["Net borç / FAVÖK", 1, ""], current_ratio: ["Cari oran", 2, ""], volatility_12m_pct: ["Oynaklık", 0, "%"], dividend_yield_pct: ["Verim", 2, "%"], payout_pct: ["Kârdan dağıtılan", 0, "%"], analyst_upside_pct: ["Fark", 1, "±"], eps_change_30d_pct: ["30 günlük değişim", 1, "±"] };
const SECTOR_BASED = new Set(["forward_pe", "fcf_yield_pct", "net_margin_pct", "volatility_12m_pct"]);
function measure(c, r) {
  if (c.key === "insider") { const sold = r.insider_sellers_6m ? `${r.insider_sellers_6m} yönetici ${money(r.insider_sell_value_6m)} sattı` : ""; return r.insider_buyers_6m == null ? "Veri yok" : `Son 6 ay: ${r.insider_buyers_6m ? `${r.insider_buyers_6m} yönetici ${money(r.insider_buy_value_6m)} aldı` : "alım yok"}${sold ? ", " + sold : ""}`; }
  if (c.value == null) return r.sector_sp500 === "Financials" && ["fcf_yield_pct", "net_debt_ebitda", "current_ratio"].includes(c.key) ? "Finans şirketlerinde anlamlı değil" : "Veri yok";
  const [name, digits, unit] = MEASURE[c.key], show = v => unit === "±" ? pct(v, digits) : unit + num(v, digits);
  return `${name} ${show(c.value)}${c.against == null ? "" : SECTOR_BASED.has(c.key) ? `, sektör ${show(c.against)}` : `, sınır ${show(c.against)}`}`;
}
function reportCard(r) {
  const card = Calc.reportCard(r, rows.filter(x => x.sector_sp500 === r.sector_sp500)), groups = [...new Set(card.checks.map(c => c.group))];
  const mark = ok => ok === true ? '<b class="up" aria-label="olumlu">✓</b>' : ok === false ? '<b class="down" aria-label="olumsuz">✗</b>' : '<b class="muted" aria-label="değerlendirilmedi">–</b>';
  return `<h3>Hisse karnesi: ${card.known} kontrolden ${card.passed} olumlu</h3><div class="report">${groups.map(g => `<div><h4>${g}</h4>${card.checks.filter(c => c.group === g).map(c => `<p>${mark(c.ok)}<span>${esc(c.title)}<small>${esc(measure(c, r))}</small></span></p>`).join("")}</div>`).join("")}</div><p class="muted">Karne şirketin bugünkü durumunu özetler, fiyatın yükseleceğini göstermez.</p>`;
}

/* ---------- hisseler ---------- */
const HEAD = [["ticker", "Hisse"], ["sp500_rank", "Sıra"], ["final_score", "Puan"], ["current_price", "Fiyat"], ["analyst_upside_pct", "Analist farkı", 1], ["fundamental_upside_pct", "Temel fark", 1]];
function filtered() {
  const q = state.q.toLocaleLowerCase("tr-TR");
  return rows.filter(r => (!q || r.ticker.toLowerCase().includes(q) || r.company_name.toLocaleLowerCase("tr-TR").includes(q)) && (!state.cat || r.final_category === state.cat) && (!state.sector || r.sector_sp500 === state.sector) && (!state.onlyWatch || watch.includes(r.ticker)))
    .sort((a, b) => { const x = a[state.sort], y = b[state.sort]; if (x == null) return 1; if (y == null) return -1; return (x < y ? -1 : x > y ? 1 : 0) * (state.desc ? -1 : 1); });
}
function stockTable() {
  const list = filtered();
  $("#list").innerHTML = `<p class="muted">${list.length} hisse</p><div class="scroll"><table><thead><tr><th><span class="muted">★</span></th>${HEAD.map(([k, n, w]) => `<th class="${k === "ticker" ? "l" : ""} ${w ? "wide" : ""}" aria-sort="${state.sort === k ? (state.desc ? "descending" : "ascending") : "none"}"><button class="link muted" data-sort="${k}">${n}${state.sort === k ? (state.desc ? " ↓" : " ↑") : ""}</button></th>`).join("")}<th class="l">Kategori</th></tr></thead><tbody>${list.map(r => `<tr class="pick ${state.picked === r.ticker ? "sel" : ""}" data-pick="${esc(r.ticker)}"><td>${star(r.ticker)}</td><td class="l"><button class="link">${esc(r.ticker)}</button><span class="name">${esc(r.company_name)}</span></td><td>${r.sp500_rank ?? "—"}</td><td>${num(r.final_score)}</td><td>${usd(r.current_price)}${r.price_status !== "OK" ? " ⚠" : ""}</td><td class="wide">${colored(r.analyst_upside_pct)}</td><td class="wide">${colored(r.fundamental_upside_pct)}</td><td class="l"><span class="tag">${esc(r.final_category)}</span></td></tr>`).join("") || `<tr><td colspan="8" class="l">Eşleşen hisse yok. ${state.onlyWatch && !watch.length ? "İzleme listenize eklemek için yıldıza basın." : "Filtreleri gevşetin."}</td></tr>`}</tbody></table></div>`;
}
const star = t => `<button class="star ${watch.includes(t) ? "on" : ""}" data-star="${esc(t)}" aria-pressed="${watch.includes(t)}" aria-label="${esc(t)} izleme listesinde">${watch.includes(t) ? "★" : "☆"}</button>`;
function detail() {
  const r = by[state.picked]; if (!r) return;
  const p = prices.close[r.ticker];
  const parts = [["Temel", r.fundamental_score], ["Analist", r.analyst_score], ["Kalite", r.quality_score], ["Tutarlılık", r.consistency_score], ["Risk güvenliği", r.risk_safety_score]];
  if (perf.score_policy.ml_enabled) parts.push(["ML", r.ml_score]);
  $("#detail").innerHTML = `<h2>${esc(r.company_name)} (${esc(r.ticker)}) ${star(r.ticker)}</h2><p class="muted">${esc(r.sector_sp500)} · ${esc(r.industry_sp500)}</p>
  ${r.price_status === "STALE" ? `<p class="note">⚠ Son fiyat ${day(r.last_price_date)} tarihli. Hisse işlemden kalkmış olabilir, sıralamaya alınmadı.</p>` : r.price_status === "REVIEW" ? `<p class="note">⚠ Son seansta ${pct(r.price_review_change_pct)} değişim var. Bölünme veya şirket ayrılması olabilir, doğrulayın.</p>` : ""}
  ${r.fundamental_unreliable_reason ? `<p class="note">⚠ Temel hedef güvenilmez: ${esc(r.fundamental_unreliable_reason.toLocaleLowerCase("tr-TR"))}. Puanda nötr sayıldı.</p>` : ""}
  ${r.targets_invalid_reason ? `<p class="note">⚠ Hedef fiyatlar geçersiz: ${esc(r.targets_invalid_reason)}</p>` : ""}
  ${tiles([["Fiyat", usd(r.current_price)], ["Analist hedefi", usd(r.analyst_target_price)], ["Temel hedef", usd(r.fundamental_target_price)], ["Genel puan", num(r.final_score)]])}
  ${reportCard(r)}
  ${p ? lineChart(prices.dates, [{ name: "Kapanış", values: p, color: "var(--s1)" }], "$") : ""}
  <details class="ta" ${state.taOpen ? "open" : ""}><summary>Teknik analiz: hangi yöntem ne kadar tuttu?</summary><div id="ta"></div></details>
  <h3>Puanın bileşenleri (0–100)</h3>${bars(parts.map(([name, v]) => ({ name, value: v ?? 0, text: num(v) })))}
  <h3>Göstergeler</h3><table><tbody>${[["İleri F/K", num(r.forward_pe)], ["Nakit akışı verimi", pct(r.fcf_yield_pct)], ["Hasılat büyümesi", pct(r.revenue_growth_pct)], ["Net marj", pct(r.net_margin_pct)], ["12 ay oynaklık", "%" + num(r.volatility_12m_pct)], ["12 ay en büyük düşüş", pct(r.max_drawdown_12m_pct)], ["Net borç / FAVÖK", num(r.net_debt_ebitda, 2)], ["Analist sayısı", num(r.analyst_count, 0)]].map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join("")}</tbody></table>`;
  const ta = $("details.ta"); ta.ontoggle = () => { state.taOpen = ta.open; store.set("taOpen", ta.open); if (ta.open) stockTechnical(r.ticker); };
}
const options = (list, sel, all) => `<option value="">${all}</option>` + list.map(v => `<option ${v === sel ? "selected" : ""}>${esc(v)}</option>`).join("");
function hisseler() {
  state.picked ??= rows[0].ticker;
  view.innerHTML = `<div class="split"><section class="card"><div class="controls"><label>Ara<input id="q" type="search" value="${esc(state.q)}" placeholder="Kod veya şirket"></label><label>Kategori<select id="cat">${options(["Puanı yüksek", "Olumlu", "Nötr", "Zayıf", "Yüksek Risk / Zayıf"], state.cat, "Tümü")}</select></label><label>Sektör<select id="sector">${options([...new Set(rows.map(r => r.sector_sp500))].sort(), state.sector, "Tümü")}</select></label><button class="btn ${state.onlyWatch ? "on" : ""}" id="only" aria-pressed="${state.onlyWatch}">★ İzleme listem (${watch.length})</button></div><div id="list"></div></section><section class="card" id="detail"></section></div>`;
  $("#q").oninput = e => { state.q = e.target.value; stockTable(); };
  $("#cat").onchange = e => { state.cat = e.target.value; stockTable(); };
  $("#sector").onchange = e => { state.sector = e.target.value; stockTable(); };
  $("#only").onclick = () => { state.onlyWatch = !state.onlyWatch; hisseler(); };
  stockTable(); detail();
}

/* ---------- karne ---------- */
const SIGNAL = { STRONG: "Güçlü", NEUTRAL: "Nötr", WEAK: "Zayıf" };
function karne() {
  const c = perf.cohorts.find(x => x.series), m = model;
  let html = "";
  if (perf.scores?.length) {
    const done = perf.scores.filter(s => s.top_return_pct != null), won = done.filter(s => s.top_return_pct > s.average_return_pct).length;
    html += `<section class="card"><h2>Genel puan işe yarıyor mu?</h2><p>${done.length ? `${done.length} kaydın ${won} tanesinde puanı en yüksek 25 hisse ortalamayı geçti. ` : ""}${done.length < 12 ? "Güvenilir bir sonuç için en az 12 aylık kayıt gerekir." : ""}</p><p class="muted">Her ay o günkü puanlar kaydedilir ve sonradan değiştirilmez. Getiri, kayıttan sonraki ilk kapanıştan bugüne kadardır.</p><div class="scroll free"><table><thead><tr><th>Kayıt</th><th>En yüksek 25</th><th>En düşük 25</th><th>Tüm hisseler</th><th>SPY</th></tr></thead><tbody>${perf.scores.map(s => `<tr><td>${day(s.date)}${s.method === "eski" ? ' <span class="tag">eski yöntem</span>' : ""}</td><td>${s.top_return_pct == null ? "yeni başladı" : colored(s.top_return_pct)}</td><td>${colored(s.bottom_return_pct)}</td><td>${colored(s.average_return_pct)}</td><td>${colored(s.benchmark_return_pct)}</td></tr>`).join("")}</tbody></table></div></section>`;
  }
  if (c) {
    const g = Object.fromEntries(c.groups.map(x => [x.signal, x])), s = g.STRONG, w = g.WEAK, wrong = s && w && s.mean_return_pct < w.mean_return_pct;
    const hasSpy = c.benchmark_return_pct != null, lines = [["STRONG", "Güçlü sinyal", "var(--s1)"], ["WEAK", "Zayıf sinyal", "var(--s2)"], hasSpy ? ["SPY", "SPY", "var(--s3)"] : null, ["ALL", "Tüm hisseler", "var(--mute)"]].filter(Boolean);
    html += `<section class="card"><h2>${wrong ? "Eski ML modeli şu ana kadar ters çalıştı (artık puana girmiyor)" : "ML modelinin gerçek sonucu"}</h2><p class="muted">${day(c.forecast_date)} tahminleri (sürüm ${esc(c.model_version)}), ${day(c.last_session)} itibarıyla. ${c.count} hisse, ${num(c.elapsed_months)} ay. Tek dönem kesin hüküm vermez.</p>
    ${tiles([["Güçlü sinyaller", pct(s?.mean_return_pct), tone(s?.mean_return_pct)], ["Zayıf sinyaller", pct(w?.mean_return_pct), tone(w?.mean_return_pct)], ["Tüm hisseler", pct(c.average_return_pct), tone(c.average_return_pct)], ["SPY", hasSpy ? pct(c.benchmark_return_pct) : "—"]])}
    ${lineChart(c.series.map(x => x.date), lines.map(([k, name, color]) => ({ name, color, dash: k === "ALL", values: c.series.map(x => x[k]) })), "%")}
    <h3>Sinyal grupları</h3><div class="scroll free"><table><thead><tr><th>Sinyal</th><th>Hisse</th><th>Ortalama</th><th>Medyan</th><th>Ortalamaya göre</th><th>Ortalamayı geçen</th></tr></thead><tbody>${c.groups.map(x => `<tr><td>${SIGNAL[x.signal]}</td><td>${x.count}</td><td>${colored(x.mean_return_pct)}</td><td>${colored(x.median_return_pct)}</td><td>${colored(x.vs_average_pct)}</td><td>%${num(x.beat_average_rate_pct, 0)}</td></tr>`).join("")}</tbody></table></div>
    <p class="muted" style="margin-top:10px">Hedefe yakınlık: model %${num(c.model_closeness_pct)}, "fiyat hiç değişmez" varsayımı %${num(c.no_change_closeness_pct)}. ${c.model_closeness_pct < c.no_change_closeness_pct ? "Model bu basit varsayımın gerisinde." : ""} Hariç tutulan: ${c.excluded.map(e => esc(e.ticker) + " (" + esc(e.reason.toLocaleLowerCase("tr-TR")) + ")").join(", ") || "yok"}.</p></section>`;
  }
  if (perf.estimates?.length) html += `<section class="card"><h2>Canlı takip: kâr tahmini değişimi</h2><p class="muted">Her ay, analistlerin kâr tahminini en çok yükselttiği ve düşürdüğü hisseler kaydedilir, sonra ne yaptıkları izlenir. Bu ölçü henüz puana girmiyor.</p><div class="scroll free"><table><thead><tr><th>Başlangıç</th><th>Tahmini yükselenler</th><th>Tahmini düşenler</th><th>Tüm hisseler</th></tr></thead><tbody>${perf.estimates.map(e => `<tr><td>${day(e.date)}</td><td>${e.raised_return_pct == null ? "yeni başladı" : colored(e.raised_return_pct)}</td><td>${colored(e.lowered_return_pct)}</td><td>${colored(e.average_return_pct)}</td></tr>`).join("")}</tbody></table></div></section>`;
  if (m) {
    const title = m.status === "validated" ? `Yeni model eşiği geçti: ${esc(m.selected_label)}` : "Yeni modellerin hiçbiri henüz yayın eşiğini geçmedi";
    html += `<section class="card"><h2>${title}</h2><p class="muted">${esc(m.data.source)}. ${esc(m.data.note)}</p><p>Model ${day(m.selection_period[0])} – ${day(m.selection_period[1])} arasında seçildi, hiç görülmemiş ${day(m.holdout_period[0])} – ${day(m.holdout_period[1])} döneminde sınandı. ${perf.score_policy.ml_enabled ? "" : "Eşik geçilene kadar ML'nin puandaki ağırlığı sıfırdır."}</p>
    <div class="scroll free"><table><thead><tr><th>Model</th><th>Seçimde uyum</th><th>Sınavda uyum</th><th>t değeri</th><th>Pozitif ay</th><th>İlk 30 farkı (3 ay)</th></tr></thead><tbody>${m.models.map(x => `<tr class="${x.name === m.selected ? "sel" : ""}"><td>${esc(x.label)}${x.name === m.selected ? " <span class='tag'>seçilen</span>" : ""}</td><td>${num(x.selection.mean_ic, 3)}</td><td>${num(x.holdout.mean_ic, 3)}</td><td>${num(x.holdout.t_stat, 2)}</td><td>%${num(x.holdout.positive_months_pct, 0)}</td><td>${colored(x.holdout.top30_excess_3m_pct)}</td></tr>`).join("")}</tbody></table></div>
    <h3>Seçilen adayın yayın koşulları</h3><p>${Object.entries(m.gate.checks).map(([k, ok]) => `${ok ? "✓" : "✗"} ${esc(k)}`).join(" · ")}</p><p class="muted">Uyum: tahmin sırası ile gerçek sıra arasındaki korelasyon. 0 rastgeledir; 0,02–0,05 bu alanda anlamlı sayılır.</p></section>`;
  }
  view.innerHTML = html;
}

/* ---------- teknik analiz ---------- */
state.term = store.get("term", "ay"); state.window = store.get("window", "1y"); state.taOpen = store.get("taOpen", false);
let technical = null, active = null, loading = null;
const loadTechnical = () => loading ??= Promise.all(["technical.json", "signals.json"].map(async f => { const r = await fetch(`../${f}`, { cache: "no-cache" }); if (!r.ok) throw Error(f); return r.json(); })).then(([a, b]) => { technical = a; active = b; }).catch(e => { loading = null; throw e; });
const taSelects = () => `<div class="controls"><label>Sinyalden sonra<select data-ta="term">${Object.entries(technical.terms).map(([k, t]) => `<option value="${k}" ${k === state.term ? "selected" : ""}>${esc(t.label)} (${esc(t.chart)})</option>`).join("")}</select></label><label>İncelenen dönem<select data-ta="window">${Object.entries(technical.windows).map(([k, n]) => `<option value="${k}" ${k === state.window ? "selected" : ""}>${esc(n)}</option>`).join("")}</select></label></div>`;
const direction = d => d > 0 ? '<span class="up">▲ yükseliş</span>' : '<span class="down">▼ düşüş</span>';
function stockTechnical(ticker) {
  const box = $("#ta"); if (!box) return;
  if (!technical) { box.innerHTML = '<p class="muted">Yükleniyor…</p>'; loadTechnical().then(() => state.picked === ticker && stockTechnical(ticker)).catch(() => { box.innerHTML = '<p class="muted">Teknik analiz verisi henüz yok. "Tümünü güncelle" tuşu hazırlar.</p>'; }); return; }
  const cells = technical.stocks[ticker]?.[state.term]?.[state.window];
  if (!cells) { box.innerHTML = '<p class="muted">Bu hissenin fiyat geçmişi yetersiz.</p>'; return; }
  const chart = state.term === "uc_ay" ? "haftalik" : "gunluk", list = Calc.methodTable(technical.methods, cells, technical.calibration[state.term][state.window], technical.min_signals);
  const now = Object.fromEntries((active.signals[ticker] || []).filter(s => s[1] === chart).map(s => [s[0], s])), live = list.filter(x => now[x.method]), test = technical.best_pick_test[state.term][state.window], top = list[0];
  box.innerHTML = `${taSelects()}
  ${top.enough ? `<p>Bu dönemde en çok tutan: <b>${esc(technical.methods[top.method])}</b>, ${top.signals} sinyalin ${top.right}'i doğru (%${num(top.past, 0)}).${top.expected == null ? "" : ` Benzer başarı gösterenler sonraki 3 ayda <b>%${num(top.expected, 0)}</b> tuttu.`}</p>` : `<p>Bu dönemde hiçbir yöntem en az ${technical.min_signals} sinyal vermedi. Daha uzun bir dönem seçin.</p>`}
  <h3>Son 5 seanstaki sinyaller</h3>${live.length ? `<ul class="plain">${live.map(x => `<li>${direction(now[x.method][2])} · ${esc(technical.methods[x.method])} <span class="muted">${day(now[x.method][3])}${x.expected == null ? ", geçmişi az" : `, gerçekçi beklenti %${num(x.expected, 0)}`}</span></li>`).join("")}</ul>` : '<p class="muted">Yok.</p>'}
  <div class="scroll"><table><thead><tr><th>Yöntem</th><th>Geçmiş doğruluk</th><th>Şans düzeyi</th><th>Gerçekçi beklenti</th></tr></thead><tbody>${list.map(x => `<tr><td style="white-space:normal">${esc(technical.methods[x.method])}</td><td>${x.enough ? `<b>%${num(x.past, 0)}</b>` : x.signals ? '<span class="muted">az örnek</span>' : "—"}${x.signals ? `<span class="name">${x.right} / ${x.signals}</span>` : ""}</td><td>${x.usual == null ? "—" : "%" + num(x.usual, 0)}</td><td>${x.expected == null ? "—" : "%" + num(x.expected, 0)}</td></tr>`).join("")}</tbody></table></div>
  <p class="muted" style="margin-top:8px"><b>Şans düzeyi</b>: aynı yönde rastgele işlem yapılsa tutacak oran. <b>Gerçekçi beklenti</b>: geçmişi bu kadar iyi olan yöntemlerin sonraki 3 ayda gerçekten tutma oranı.${test ? ` Her hissenin en iyi yöntemi geçmişte ortalama %${num(test.past_pct, 0)}, sonrasında %${num(test.next_pct, 0)} tuttu.` : ""}</p>`;
}
document.addEventListener("change", e => { const k = e.target.dataset?.ta; if (!k) return; state[k] = e.target.value; store.set(k, e.target.value); location.hash === "#teknik" ? teknik() : stockTechnical(state.picked); });
function teknik() {
  if (!technical) { view.innerHTML = '<section class="card"><p>Yükleniyor…</p></section>'; loadTechnical().then(() => location.hash === "#teknik" && teknik()).catch(() => { view.innerHTML = '<section class="card"><h2>Teknik yöntemler</h2><p>Karne henüz hazırlanmadı. "Tümünü güncelle" tuşu hazırlar.</p></section>'; }); return; }
  const list = technical.ranking[state.term][state.window], test = technical.best_pick_test[state.term][state.window], sure = list.filter(x => x.reliable && x.accuracy_pct > x.usual_pct), bins = technical.calibration[state.term][state.window].filter(b => b.actual_pct != null);
  view.innerHTML = `<section class="card"><h2>${sure.length ? `${sure.length} yöntem şanstan belirgin iyi` : "Bu seçimde şanstan belirgin iyi yöntem yok"}</h2><p class="muted">${Object.keys(technical.methods).length} yöntem, ${num(Object.keys(technical.stocks).length, 0)} hisse, ${day(technical.session)} itibarıyla.</p>${taSelects()}
  <div class="scroll free"><table><thead><tr><th>Yöntem</th><th>Doğruluk</th><th>Şans düzeyi</th><th>Fark (puan)</th><th>Sinyal</th></tr></thead><tbody>${list.map(x => { const gap = x.accuracy_pct - x.usual_pct; return `<tr><td>${esc(technical.methods[x.method])}${x.reliable ? ' <span class="tag">güvenilir fark</span>' : ""}</td><td>%${num(x.accuracy_pct)}</td><td>%${num(x.usual_pct)}</td><td class="${tone(gap)}">${gap > 0 ? "+" : gap < 0 ? "−" : ""}${num(Math.abs(gap))}</td><td>${num(x.signals, 0)}</td></tr>`; }).join("")}</tbody></table></div></section>
  <section class="card"><h2>Geçmişte %80 tutan yöntem sonra da tutuyor mu?</h2>${test ? `<p>Her hissenin o güne kadarki en iyi yöntemi seçildi. Geçmişte ortalama <b>%${num(test.past_pct)}</b> tutmuştu, sonraki 3 ayda <b>%${num(test.next_pct)}</b> tuttu. Şans düzeyi %${num(test.usual_pct)}.</p>` : ""}
  <div class="scroll free"><table><thead><tr><th>Geçmiş doğruluk</th><th>Sonraki 3 ayda gerçekleşen</th><th>Şans düzeyi</th><th>Sinyal</th></tr></thead><tbody>${bins.map(b => `<tr><td>%${b.from}–${b.to}</td><td><b>%${num(b.actual_pct)}</b></td><td>%${num(b.usual_pct)}</td><td>${num(b.signals, 0)}</td></tr>`).join("")}</tbody></table></div><p class="muted" style="margin-top:8px">Hisse sayfasındaki "gerçekçi beklenti" bu tablodan gelir. Yalnızca bugünkü endeks üyeleri incelendiği için sonuçlar biraz iyimser olabilir.</p></section>`;
}

/* ---------- örüntüler ---------- */
const VERDICT = { dogrulandi: "✓ Son 5 yılda da çalıştı", kayboldu: "✗ Eskiden vardı, son 5 yılda kayboldu", yok: "✗ Belirgin etki yok", yetersiz: "— Yeterli örnek yok" };
state.horizon = 21; state.pattern = "iki_ayri_dusus"; state.kind = "";
function oruntuler() {
  const r = patterns;
  if (!r) { view.innerHTML = '<section class="card"><h2>Örüntüler</h2><p>Henüz tarama yapılmadı. "Tümünü güncelle" tuşu taramayı başlatır.</p></section>'; return; }
  const list = r.patterns.filter(p => p.horizon_days === state.horizon && (!state.kind || state.kind === p.kind)), order = ["dogrulandi", "kayboldu", "yok", "yetersiz"];
  list.sort((a, b) => order.indexOf(a.verdict) - order.indexOf(b.verdict) || Math.abs(b.validation?.t_stat ?? 0) - Math.abs(a.validation?.t_stat ?? 0));
  const p = r.patterns.find(x => x.name === state.pattern && x.horizon_days === state.horizon), now = (r.recent[state.pattern] || []).filter(t => by[t]);
  const side = (title, m) => m ? `<h3>${title}</h3>${tiles([["Kaç kez görüldü", num(m.events, 0)], ["Sonra yükselen", "%" + num(m.up_rate_pct)], ["Her zamanki yükselme oranı", "%" + num(m.usual_up_rate_pct)], ["Diğer hisselere göre", pct(m.excess_pct, 2), tone(m.excess_pct)]])}` : `<h3>${title}</h3><p class="muted">Güvenilir ölçüm için yeterli örnek yok.</p>`;
  view.innerHTML = `<section class="card"><h2>${r.confirmed ? `${r.confirmed} örüntü son 5 yılda da doğrulandı` : "Hiçbir örüntü son 5 yılda doğrulanmadı"}</h2><p>${r.tests} sınama yapıldı. Örüntüler ${day(r.discovery_period[0])} – ${day(r.discovery_period[1])} arasında arandı, ${day(r.validation_period[0])} – ${day(r.validation_period[1])} arasında sınandı.</p><p class="muted">Bu kadar çok örüntü denenince bazıları şans eseri çalışmış görünür. Bu yüzden yalnızca iki dönemde de aynı yönde ve güçlü olanlar doğrulanmış sayılır.</p>
  <div class="controls"><label>Sonraki süre<select id="horizon"><option value="21" ${state.horizon === 21 ? "selected" : ""}>1 ay</option><option value="63" ${state.horizon === 63 ? "selected" : ""}>3 ay</option></select></label><label>Tür<select id="kind"><option value="">Tümü</option><option value="grafik" ${state.kind === "grafik" ? "selected" : ""}>Yalnızca grafik</option><option value="bilanco" ${state.kind === "bilanco" ? "selected" : ""}>Bilanço ve çeyrek raporu</option><option value="yonetici" ${state.kind === "yonetici" ? "selected" : ""}>Yönetici alım satımı</option></select></label></div></section>
  <div class="split"><section class="card"><div class="scroll"><table><thead><tr><th>Örüntü</th><th>Son 5 yıl yükselme</th><th>Diğerlerine göre</th></tr></thead><tbody>${list.map(x => `<tr class="pick ${x.name === state.pattern ? "sel" : ""}" data-pattern="${esc(x.name)}"><td style="white-space:normal"><button class="link">${esc(x.label)}</button><span class="muted" style="display:block">${VERDICT[x.verdict]}</span></td><td>${x.validation ? "%" + num(x.validation.up_rate_pct) : "—"}</td><td>${x.validation ? colored(x.validation.excess_pct, 2) : "—"}</td></tr>`).join("")}</tbody></table></div></section>
  <section class="card" id="patterndetail"><h2>${esc(p.label)}</h2><p>${VERDICT[p.verdict]}</p><p class="muted">Örüntüden sonraki ${state.horizon === 21 ? "1 ay" : "3 ay"}, ertesi günün kapanışından itibaren.</p>${side("Son 5 yıl", p.validation)}${side("Daha eski yıllar", p.discovery)}<h3>Son 5 seansta görülen hisseler</h3>${now.length ? `<p>${now.map(t => `<span class="tag">${esc(t)}</span>`).join(" ")}</p>` : `<p class="muted">${p.kind === "yonetici" ? `SEC'in toplu verisi ${day(r.insider_until)} tarihine kadar geliyor. Son 6 ayın işlemleri hisse karnesinde.` : "Yok."}</p>`}${p.verdict !== "dogrulandi" ? '<p class="note">Bu örüntü doğrulanmadı. Listeyi alım sinyali olarak kullanmayın.</p>' : ""}</section></div>`;
  $("#horizon").onchange = e => { state.horizon = +e.target.value; oruntuler(); }; $("#kind").onchange = e => { state.kind = e.target.value; oruntuler(); };
  view.querySelectorAll("[data-pattern]").forEach(row => row.onclick = () => { const top = $("#view .scroll").scrollTop; state.pattern = row.dataset.pattern; oruntuler(); $("#view .scroll").scrollTop = top; if (innerWidth <= 900) $("#patterndetail").scrollIntoView({ behavior: "smooth" }); });
}

/* ---------- simülatör ve karşılaştırma ---------- */
function picker(list, max, key, redraw) {
  const add = $("#add"), go = () => { const t = add.value.trim().toUpperCase().split(/\s/)[0]; if (!by[t]) { $("#msg").textContent = t ? `${t} listede yok.` : ""; return; } if (!list.includes(t) && list.length < max) { list.push(t); store.set(key, list); redraw(); $("#add").focus(); } else $("#msg").textContent = list.includes(t) ? `${t} zaten ekli.` : `En fazla ${max} hisse eklenebilir.`; };
  $("#addbtn").onclick = go; add.onkeydown = e => { if (e.key === "Enter") go(); };
  view.querySelectorAll("[data-remove]").forEach(b => b.onclick = () => { list.splice(list.indexOf(b.dataset.remove), 1); store.set(key, list); redraw(); });
}
const datalist = () => `<datalist id="all">${rows.map(r => `<option value="${esc(r.ticker)}">${esc(r.company_name)}</option>`).join("")}</datalist>`;
const adder = () => `<label>Hisse ekle<input id="add" list="all" placeholder="Örn. AAPL" autocomplete="off"></label><button class="btn" id="addbtn">Ekle</button>`;
const chips = list => `<div class="chips">${list.map(t => `<button data-remove="${esc(t)}" aria-label="${esc(t)} çıkar">${esc(t)} ✕</button>`).join("")}</div><p id="msg" class="muted" role="status"></p>`;
function simulator() {
  state.sim ??= rows.slice(0, 20).map(r => r.ticker);
  const list = state.sim = state.sim.filter(t => by[t]), result = Calc.simulate(prices, list, state.start, state.amount), end = result.values.at(-1), universe = Calc.simulate(prices, rows.map(r => r.ticker).filter(t => prices.close[t]), state.start, state.amount);
  const spy = Calc.simulate(prices, ["SPY"], state.start, state.amount), series = [{ name: "Portföy", values: result.values, color: "var(--s1)" }];
  if (spy.used.length) series.push({ name: "SPY", values: spy.values, color: "var(--s3)" });
  series.push({ name: "Tüm hisseler", values: universe.values, color: "var(--mute)", dash: true });
  const sectors = Calc.sectorWeights(result.used, t => by[t].sector_sp500), heavy = sectors.filter(s => s[1] > 25), ret = end ? (end / state.amount - 1) * 100 : null;
  view.innerHTML = `<section class="card"><h2>Portföy simülatörü</h2><p class="muted">Eşit ağırlıkla alınıp hiç değiştirilmeyen bir portföyün geçmişteki değeri. Komisyon, vergi ve temettü dahil değildir.</p>
  <div class="controls">${adder()}<label>Tutar ($)<input id="amount" type="number" min="100" step="100" value="${state.amount}"></label><label>Başlangıç<select id="start">${prices.dates.slice(0, -5).map((d, i) => `<option value="${i}" ${i === state.start ? "selected" : ""}>${day(d)}</option>`).join("")}</select></label><button class="btn" id="top">İlk 20 hisse</button><button class="btn" id="fromwatch" ${watch.length ? "" : "disabled"}>İzleme listem</button><button class="btn" id="clear">Temizle</button></div>${datalist()}${chips(list)}
  <p class="note">Bugünkü sıralamayı geçmişe uygulamak sonucu olduğundan iyi veya kötü gösterebilir. Bu bir tahmin değildir.</p>
  ${end ? tiles([["Son değer", usd(end)], ["Getiri", pct(ret), tone(ret)], ["Tüm hisselere göre", pct((end - universe.values.at(-1)) / state.amount * 100), tone(end - universe.values.at(-1))], ["En büyük düşüş", pct(Calc.maxDrawdown(result.values))]]) + lineChart(prices.dates.slice(state.start), series, "$") + `<h3>Sektör dağılımı</h3>${heavy.length ? `<p class="note">⚠ ${heavy.map(s => `${esc(s[0])} %${num(s[1], 0)}`).join(", ")}: tek sektörde %25 sınırının üzerinde.</p>` : ""}${bars(sectors.map(([name, value]) => ({ name, value, text: "%" + num(value, 0) })))}` : "<p>Simülasyon için en az bir hisse ekleyin.</p>"}
  ${result.skipped.length ? `<p class="muted">Seçilen tarih aralığında fiyatı olmadığı için hariç: ${result.skipped.map(esc).join(", ")}</p>` : ""}</section>`;
  const set = l => { state.sim = l; store.set("sim", l); simulator(); };
  $("#amount").onchange = e => { state.amount = Math.max(100, +e.target.value || 10000); simulator(); };
  $("#start").onchange = e => { state.start = +e.target.value; simulator(); };
  $("#top").onclick = () => set(rows.slice(0, 20).map(r => r.ticker)); $("#fromwatch").onclick = () => set([...watch]); $("#clear").onclick = () => set([]);
  picker(list, 60, "sim", simulator);
}
function karsilastir() {
  state.cmp ??= rows.slice(0, 3).map(r => r.ticker);
  const list = state.cmp = state.cmp.filter(t => by[t]).slice(0, 3), r = list.map(t => by[t]);
  const lines = [["Genel puan", x => num(x.final_score)], ["Sıra", x => x.sp500_rank ?? "—"], ["Kategori", x => esc(x.final_category)], ["Sektör", x => esc(x.sector_sp500)], ["Fiyat", x => usd(x.current_price)], ["Analist farkı", x => colored(x.analyst_upside_pct)], ["Temel fark", x => colored(x.fundamental_upside_pct)], ["İleri F/K", x => num(x.forward_pe)], ["Hasılat büyümesi", x => colored(x.revenue_growth_pct)], ["Net marj", x => pct(x.net_margin_pct)], ["Özsermaye kârlılığı", x => pct(x.roe_pct)], ["Net borç / FAVÖK", x => num(x.net_debt_ebitda, 2)], ["12 ay oynaklık", x => "%" + num(x.volatility_12m_pct)], ["12 ay en büyük düşüş", x => pct(x.max_drawdown_12m_pct)]];
  view.innerHTML = `<section class="card"><h2>Hisse karşılaştırma</h2><div class="controls">${adder()}</div>${datalist()}${chips(list)}${r.length ? `${lineChart(prices.dates, list.map((t, i) => ({ name: t, color: COLORS[i], values: Calc.indexed(prices.close[t] || [], (prices.close[t] || []).findIndex(v => v != null)) })).map(s => ({ ...s, values: Array(prices.dates.length - s.values.length).fill(null).concat(s.values) })), "%")}<div class="scroll free"><table class="wrap"><thead><tr><th></th>${list.map(t => `<th>${esc(t)}</th>`).join("")}</tr></thead><tbody>${lines.map(([n, f]) => `<tr><td>${n}</td>${r.map(x => `<td>${f(x)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>` : "<p>En fazla üç hisse ekleyin.</p>"}</section>`;
  picker(list, 3, "cmp", karsilastir);
}
function hafta() {
  const w = perf.weekly; if (!w) { view.innerHTML = '<section class="card"><p>Haftalık özet için yeterli seans yok.</p></section>'; return; }
  const mine = watch.map(t => { const c = prices.close[t], a = c?.[prices.dates.indexOf(w.from)], b = c?.[prices.dates.indexOf(w.to)]; return a && b ? { name: t, value: (b / a - 1) * 100 } : null; }).filter(Boolean).sort((a, b) => b.value - a.value);
  const table = (t, l) => `<h3>${t}</h3><table><tbody>${l.map(x => `<tr><td>${esc(x.ticker)}<span class="name">${esc(x.company_name)}</span></td><td>${colored(x.change_pct)}</td></tr>`).join("")}</tbody></table>`;
  view.innerHTML = `<section class="card"><h2>${day(w.from)} – ${day(w.to)}</h2>${tiles([["Ortalama hisse", pct(w.average_pct), tone(w.average_pct)], ["Yükselen", w.advancers], ["Düşen", w.decliners]])}<div class="split"><div>${table("En çok yükselenler", w.gainers)}${table("En çok düşenler", w.losers)}</div><div><h3>Sektörler</h3>${bars(w.sectors.map(s => ({ name: s.sector, value: s.change_pct })))}<h3>İzleme listem</h3>${mine.length ? bars(mine) : '<p class="muted">İzleme listeniz boş. Hisseler bölümünde yıldıza basarak ekleyin.</p>'}</div></div></section>`;
}

/* ---------- gezinme ---------- */
const tabs = { hisseler, karne, teknik, oruntuler, simulator, karsilastir, hafta };
function show() {
  const tab = tabs[location.hash.slice(1)] ? location.hash.slice(1) : "hisseler";
  document.querySelectorAll("[data-tab]").forEach(b => b.setAttribute("aria-selected", b.dataset.tab === tab));
  $("#tip").hidden = true; tabs[tab]();
}
document.querySelectorAll("[data-tab]").forEach(b => b.onclick = () => { location.hash = b.dataset.tab; });
addEventListener("hashchange", show);
view.addEventListener("click", e => {
  const s = e.target.closest("[data-star]"), o = e.target.closest("[data-sort]"), p = e.target.closest("[data-pick]");
  if (s) { const t = s.dataset.star; watch = watch.includes(t) ? watch.filter(x => x !== t) : [...watch, t]; store.set("watch", watch); $("#only") && ($("#only").textContent = `★ İzleme listem (${watch.length})`); const top = $("#list .scroll").scrollTop; stockTable(); $("#list .scroll").scrollTop = top; detail(); }
  else if (o) { state.desc = state.sort === o.dataset.sort ? !state.desc : !["ticker", "sp500_rank"].includes(o.dataset.sort); state.sort = o.dataset.sort; stockTable(); }
  else if (p) { state.picked = p.dataset.pick; view.querySelectorAll("tr.sel").forEach(x => x.classList.remove("sel")); p.classList.add("sel"); detail(); if (innerWidth <= 900) $("#detail").scrollIntoView({ behavior: "smooth" }); }
});
(async () => {
  try {
    const get = async (f, optional) => { const r = await fetch(`../${f}`, { cache: "no-cache" }); if (!r.ok) { if (optional) return null; throw Error(f); } return r.json(); };
    [rows, perf, prices, model, patterns] = await Promise.all([get("latest_results.json"), get("performance.json"), get("prices.json"), get("model_report.json", true), get("pattern_report.json", true)]);
    by = Object.fromEntries(rows.map(r => [r.ticker, r]));
    const last = perf.last_session, target = rows.map(r => r.targets_as_of || "2026-09-07").sort()[0], days = (a, b) => (new Date(b) - new Date(a)) / 864e5, notes = [];
    $("#stamp").textContent = `Son seans: ${day(last)} · ${rows.length} hisse`;
    if (days(last, new Date()) > 5) notes.push(`Fiyatlar ${day(last)} seansına ait. Güncelleme gecikmiş olabilir.`);
    if (days(target, last) > 45) notes.push(`Temel ve analist hedefleri ${day(target)} tarihli. Hedefler yenilenene kadar puanlar o günkü fiyata göre hesaplanır.`);
    $("#notices").innerHTML = notes.map(n => `<p class="note">⚠ ${esc(n)}</p>`).join("");
    show();
  } catch (e) { view.innerHTML = `<section class="card"><p>Veriler yüklenemedi (${esc(e.message)}). Sayfayı yenileyin.</p></section>`; }
})();
