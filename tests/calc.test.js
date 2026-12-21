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
