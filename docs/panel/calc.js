/* Saf hesaplar; tarayıcıda ve testte aynı dosya kullanılır. */
(function (root) {
  const calc = {
    /* Eşit ağırlıklı al-tut portföyü. Başlangıç ya da bitiş fiyatı olmayan hisse dışarıda kalır. */
    simulate(prices, tickers, startIndex, amount) {
      const last = prices.dates.length - 1, used = [], skipped = [];
      for (const t of tickers) {
        const c = prices.close[t];
        (c && c[startIndex] && c[last] ? used : skipped).push(t);
      }
      const values = [];
      for (let i = startIndex; i <= last && used.length; i++) {
        let sum = 0;
        for (const t of used) {
          let k = i;
          while (prices.close[t][k] == null) k--;
          sum += prices.close[t][k] / prices.close[t][startIndex];
        }
        values.push(amount * sum / used.length);
      }
      return { used, skipped, values };
    },
    maxDrawdown(values) {
      let peak = -Infinity, worst = 0;
      for (const v of values) { peak = Math.max(peak, v); worst = Math.min(worst, v / peak - 1); }
      return worst * 100;
    },
    sectorWeights(tickers, sectorOf) {
      const out = {};
      for (const t of tickers) out[sectorOf(t)] = (out[sectorOf(t)] || 0) + 100 / tickers.length;
      return Object.entries(out).sort((a, b) => b[1] - a[1]);
    },
    median(values) {
      const v = values.filter(x => x != null && Number.isFinite(+x)).map(Number).sort((a, b) => a - b), m = v.length >> 1;
      return !v.length ? null : v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
    },
    /* Sade karne. Her kontrol: [başlık, sonuç (true/false/null), ölçü adı, değer, karşılaştırma]. null: veri yok veya bu şirket için anlamsız. */
    reportCard(r, peers) {
      const mid = k => calc.median(peers.map(p => p[k])), has = v => v != null && Number.isFinite(+v), when = (v, f) => has(v) ? f(+v) : null;
      const than = (v, m, f) => has(v) && has(m) ? f(+v, +m) : null, bank = r.sector_sp500 === "Financials";
      const checks = [
        ["Değer", "Kârına göre sektöründen ucuz", has(r.forward_pe) && r.forward_pe > 0 ? than(r.forward_pe, r.sector_forward_pe, (a, b) => a < b) : null, "forward_pe", r.forward_pe, r.sector_forward_pe],
        ["Değer", "Nakit üretimine göre sektöründen ucuz", bank ? null : than(r.fcf_yield_pct, mid("fcf_yield_pct"), (a, b) => a > b), "fcf_yield_pct", r.fcf_yield_pct, mid("fcf_yield_pct")],
        ["Büyüme", "Gelirleri artıyor", when(r.revenue_growth_pct, v => v > 0), "revenue_growth_pct", r.revenue_growth_pct],
        ["Büyüme", "Kârı artıyor", when(r.earnings_growth_pct, v => v > 0), "earnings_growth_pct", r.earnings_growth_pct],
        ["Kârlılık", "Satışından sektörüne göre çok kazanıyor", than(r.net_margin_pct, mid("net_margin_pct"), (a, b) => a > b), "net_margin_pct", r.net_margin_pct, mid("net_margin_pct")],
        ["Kârlılık", "Öz sermayesini verimli kullanıyor", when(r.roe_pct, v => v >= 15), "roe_pct", r.roe_pct, 15],
        ["Sağlamlık", "Borcu makul", bank ? null : when(r.net_debt_ebitda, v => v < 3), "net_debt_ebitda", r.net_debt_ebitda, 3],
        ["Sağlamlık", "Kısa vadeli borcunu karşılıyor", bank ? null : when(r.current_ratio, v => v >= 1), "current_ratio", r.current_ratio, 1],
        ["Sağlamlık", "Fiyatı sektörüne göre sakin", than(r.volatility_12m_pct, mid("volatility_12m_pct"), (a, b) => a < b), "volatility_12m_pct", r.volatility_12m_pct, mid("volatility_12m_pct")],
        ["Temettü", "Temettü ödüyor", when(r.dividend_yield_pct, v => v > 0), "dividend_yield_pct", r.dividend_yield_pct],
        ["Temettü", "Temettüsünü kârıyla karşılıyor", r.dividend_yield_pct > 0 ? when(r.payout_pct, v => v > 0 && v <= 75) : null, "payout_pct", r.payout_pct, 75],
        ["Beklenti", "Analist hedefi fiyattan en az %5 yüksek", when(r.analyst_upside_pct, v => v > 5), "analyst_upside_pct", r.analyst_upside_pct],
        ["Beklenti", "Analistler kâr tahminini yükseltiyor", when(r.eps_change_30d_pct, v => v > 0.5 ? true : v < -0.5 ? false : null), "eps_change_30d_pct", r.eps_change_30d_pct],
        /* Yönetici satışı çoğu zaman kişisel nedenlidir; eksi sayılmaz. */
        ["Yöneticiler", "Yöneticiler kendi parasıyla hisse aldı", r.insider_buyers_6m > 0 && r.insider_buy_value_6m >= 1e5 ? true : null, "insider", r.insider_buyers_6m]
      ].map(([group, title, ok, key, value, against]) => ({ group, title, ok, key, value, against }));
      return { checks, passed: checks.filter(c => c.ok === true).length, known: checks.filter(c => c.ok !== null).length };
    },
    /* Bir hissenin yöntem karnesi. `cells`: yöntem başına [sinyal, doğru, şans düzeyi]. */
    methodTable(methods, cells, calibration, minimum) {
      return Object.keys(methods).map((method, k) => {
        const [signals, right, usual] = cells.slice(3 * k, 3 * k + 3), enough = signals >= minimum;
        const past = signals ? right / signals * 100 : null, bin = enough ? calibration.find(b => past >= b.from && (past < b.to || b.to === 100)) : null;
        return { method, signals, right, usual: signals ? usual : null, past, enough, expected: bin?.actual_pct ?? null };
      }).sort((a, b) => b.enough - a.enough || (b.past ?? -1) - (a.past ?? -1) || b.signals - a.signals);
    },
    indexed(series, start) { const base = series[start]; return series.slice(start).map(v => v == null || !base ? null : (v / base - 1) * 100); }
  };
  if (typeof module !== "undefined") module.exports = calc; else root.Calc = calc;
})(this);
