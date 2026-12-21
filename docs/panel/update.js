"use strict";
/* Güncelleme tuşları. Anahtar yalnızca bu tarayıcıda durur ve yalnızca api.github.com'a gönderilir. */
(() => {
  const API = "https://api.github.com/repos/MerdoQC/SP500-Analysis/actions", FLOW = `${API}/workflows/update-data.yml`, KEY = "sp500.github-key";
  const TOKEN_URL = "https://github.com/settings/personal-access-tokens/new?name=SP500+panel&description=SP500+panel+guncelleme+tuslari&expires_in=90&actions=write";
  const MODES = { gunluk: ["Günlük güncelle", "Fiyatlar ve puanlar", "yaklaşık 2 dakika"], tam: ["Tümünü güncelle", "Fiyatlar, temel veriler, analist hedefleri ve model", "yaklaşık 10 dakika"] };
  const box = document.querySelector("#update"), dialog = document.querySelector("#keydialog"), wait = ms => new Promise(r => setTimeout(r, ms));
  let key = null, busy = false, pending = null;
  try { key = localStorage.getItem(KEY); } catch { /* depolama kapalı */ }

  async function call(url, options = {}) {
    const response = await fetch(url, { ...options, cache: "no-store", headers: { Accept: "application/vnd.github+json", Authorization: `Bearer ${key}`, "X-GitHub-Api-Version": "2022-11-28" } });
    if (response.ok) return response.status === 204 ? null : response.json().catch(() => null);
    throw Object.assign(new Error({ 401: "Anahtar geçersiz veya süresi dolmuş. Yeni anahtar girin.", 403: "Anahtarın yetkisi yetmiyor. Actions izni \"Read and write\" olmalı.", 404: "Anahtar bu depoyu görmüyor. Anahtarda SP500-Analysis deposunu seçin." }[response.status] || `GitHub yanıtı: ${response.status}`), { status: response.status });
  }
  const say = (text, link) => { const s = box.querySelector("[role=status]"); s.textContent = text; if (link && /^https:\/\/github\.com\//.test(link)) { const a = document.createElement("a"); a.href = link; a.target = "_blank"; a.rel = "noopener"; a.textContent = " Ayrıntı"; s.append(a); } };
  const lock = on => { busy = on; box.querySelectorAll("[data-mode]").forEach(b => { b.disabled = on; }); };
  const stamp = async () => (await (await fetch("../performance.json?t=" + Date.now(), { cache: "no-store" })).json()).generated_from_data_stamp;

  async function follow(find, before) {
    const started = Date.now(); let run = null;
    while (Date.now() - started < 125 * 6e4) {
      try { run = run ? await call(`${API}/runs/${run.id}`) : await find(); }
      catch (e) { if (e.status) throw e; /* geçici bağlantı sorunu: sürdür */ }
      if (run?.status === "completed") break;
      if (!run && Date.now() - started > 12e4) throw new Error("İş GitHub'da görünmedi. Biraz sonra yeniden deneyin.");
      const minutes = Math.floor((Date.now() - (run ? new Date(run.created_at) : started)) / 6e4);
      say(run?.status === "in_progress" ? `Güncelleniyor… ${minutes} dk` : "Sırada bekliyor…", run?.html_url);
      await wait(8000);
    }
    if (run?.conclusion !== "success") throw Object.assign(new Error("Güncelleme tamamlanamadı. Yayındaki veri değişmedi."), { link: run?.html_url });
    say("Veri hazır, site yayınlanıyor…");
    for (let i = 0; i < 30; i++) { await wait(8000); try { if (await stamp() !== before) { say("Güncellendi, sayfa yenileniyor…"); location.reload(); return; } } catch { /* yayın sırasında */ } }
    say("Veri güncellendi. Site birkaç dakika içinde yenilenecek.");
  }
  async function guarded(work) {
    lock(true);
    try { await work(); } catch (e) { say(e.message, e.link); if (e.status === 401) open(); }
    lock(false);
  }
  const start = mode => guarded(async () => {
    say("Başlatılıyor…");
    const before = await stamp().catch(() => null), since = Date.now() - 15000;
    const known = new Set(((await call(`${FLOW}/runs?event=workflow_dispatch&per_page=10`)).workflow_runs).map(r => r.id));
    await call(`${FLOW}/dispatches`, { method: "POST", body: JSON.stringify({ ref: "main", inputs: { kapsam: mode } }) });
    await follow(async () => (await call(`${FLOW}/runs?event=workflow_dispatch&per_page=10`)).workflow_runs.find(r => !known.has(r.id) && new Date(r.created_at) >= since - 6e4), before);
  });
  function open(mode) { pending = mode || null; dialog.querySelector("#forget").hidden = !key; dialog.querySelector("#keymsg").textContent = ""; dialog.showModal(); }

  box.innerHTML = Object.entries(MODES).map(([m, [name, what, time]]) => `<button class="btn" data-mode="${m}" title="${what} (${time})">↻ ${name}</button>`).join("") + '<button class="link muted" id="keybtn">Anahtar</button><span class="muted" role="status"></span>';
  box.addEventListener("click", e => { const m = e.target.closest("[data-mode]")?.dataset.mode; if (m && !busy) key ? start(m) : open(m); else if (e.target.id === "keybtn") open(); });
  dialog.querySelector("#tokenlink").href = TOKEN_URL;
  dialog.querySelector("#cancel").onclick = () => dialog.close();
  dialog.querySelector("#forget").onclick = () => { key = null; try { localStorage.removeItem(KEY); } catch { /* yok */ } dialog.close(); say("Anahtar bu tarayıcıdan silindi."); };
  dialog.querySelector("form").onsubmit = async e => {
    e.preventDefault();
    const input = dialog.querySelector("#token"), old = key, message = dialog.querySelector("#keymsg");
    key = input.value.trim(); message.textContent = "Denetleniyor…";
    try { if (!key.startsWith("github_pat_")) throw new Error("Bu, sınırlı yetkili bir anahtar değil. \"github_pat_\" ile başlamalı."); await call(FLOW); }
    catch (error) { key = old; message.textContent = error.message; return; }
    try { dialog.querySelector("#remember").checked ? localStorage.setItem(KEY, key) : localStorage.removeItem(KEY); } catch { /* yalnızca bu oturum */ }
    input.value = ""; dialog.close(); say("Anahtar kaydedildi."); if (pending) start(pending);
  };
  /* Sayfa yenilendiyse süren işi izlemeye devam et. */
  if (key) (async () => { try { const run = (await call(`${FLOW}/runs?per_page=5`)).workflow_runs.find(r => r.status !== "completed" && r.head_branch === "main"); if (run && !busy) guarded(async () => follow(async () => run, await stamp().catch(() => null))); } catch (e) { if (e.status) say(e.message); } })();
})();
