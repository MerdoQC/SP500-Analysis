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
