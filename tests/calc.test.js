const test = require("node:test"), assert = require("node:assert"), Calc = require("../docs/panel/calc.js");
const prices = { dates: ["a", "b", "c"], close: { A: [100, null, 120], B: [50, 40, 45], C: [null, 10, 11] } };
test("eşit ağırlık, eksik gün ve kapsam dışı hisse", () => {
  const r = Calc.simulate(prices, ["A", "B", "C"], 0, 1000);
  assert.deepEqual(r.used, ["A", "B"]); assert.deepEqual(r.skipped, ["C"]);
  assert.deepEqual(r.values.map(Math.round), [1000, 900, 1050]);
});
test("en büyük düşüş ve sektör ağırlığı", () => {
  assert.equal(Math.round(Calc.maxDrawdown([100, 120, 90, 130])), -25);
  assert.deepEqual(Calc.sectorWeights(["A", "B", "C", "D"], t => t === "D" ? "X" : "Y"), [["Y", 75], ["X", 25]]);
});
test("yöntem karnesi: az örnek sona, beklenti doğru dilimden", () => {
  const bins = [{ from: 0, to: 60, actual_pct: 49 }, { from: 60, to: 80, actual_pct: 51 }, { from: 80, to: 100, actual_pct: 53 }];
  const list = Calc.methodTable({ a: "A", b: "B", c: "C", d: "D" }, [10, 6, 50, 2, 2, 50, 5, 5, 50, 0, 0, 0], bins, 5);
  assert.deepEqual(list.map(x => x.method), ["c", "a", "b", "d"]);
  assert.deepEqual(list.map(x => x.expected), [53, 51, null, null]);
});
