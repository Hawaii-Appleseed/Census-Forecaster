// The affordability calculator's arithmetic (site/assets/afford/afford.js) on the committed data:
// its ports of the model's federal tax, child tax credit and SNAP functions must give the answers
// the Python wrote into afford.json, and the budget must add up.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import {
  federalTaxBeforeCredits, childTaxCredit, snapBenefit, povertyLine, budget, breakEvenWages, defaultCosts,
} from "../../site/assets/afford/afford.js";

const REPO = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const load = (p) => JSON.parse(readFileSync(join(REPO, p), "utf8"));
const data = load("site/data/afford/afford.json");
const receiptData = load("site/data/tax-receipt/receipt.json");
const close = (a, b, what) => assert.ok(Math.abs(a - b) < 1e-6, `${what}: ${a} vs ${b}`);
const family = { county: "Honolulu", adults: 2, children: 2, inCare: 1, wages: 95000 };

test("the page and the receipt are for the same tax year", () => {
  assert.equal(data.tax_year, receiptData.income_tax.tax_year);
  assert.equal(data.federal.tax_year, data.tax_year);
});

test("federal tax, the child tax credit and SNAP match the Python model on its grid", () => {
  assert.ok(data.checks.length > 50);
  for (const c of data.checks) {
    const what = `${c.fs} ${c.children} children at ${c.wages}`;
    const before = federalTaxBeforeCredits(data.federal, c.fs, c.wages);
    close(before, c.federal_before_credits, `federal tax, ${what}`);
    const ctc = childTaxCredit(data.federal.ctc, c.fs, c.wages, c.wages, c.children, before);
    close(ctc.nonrefundable, c.ctc_nonrefundable, `CTC nonrefundable, ${what}`);
    close(ctc.refundable, c.ctc_refundable, `CTC refundable, ${what}`);
    close(snapBenefit(data.snap, c.wages / 12, c.wages / 12, c.adults + c.children), c.snap, `SNAP, ${what}`);
  }
});

test("the budget adds up", () => {
  for (const h of [family, { county: "Maui", adults: 1, children: 0, inCare: 0, wages: 42000 },
    { county: "Hawaii", adults: 1, children: 3, inCare: 2, wages: 28000 }]) {
    const b = budget(data, receiptData, h);
    close(b.wagesMonthly - b.federal - b.payroll - b.state, b.takeHome, "take-home");
    close(b.takeHome + b.snap - Object.values(b.costs).reduce((s, v) => s + v, 0), b.left, "left over");
    for (const v of Object.values(b.costs)) assert.ok(Number.isFinite(v) && v >= 0);
  }
});

test("a cost the person types replaces the suggested one and nothing else", () => {
  const a = budget(data, receiptData, family);
  const b = budget(data, receiptData, { ...family, overrides: { rent: 1500 } });
  assert.equal(b.costs.rent, 1500);
  close(b.left - a.left, a.costs.rent - 1500, "the difference is the rent");
  assert.deepEqual(b.defaults, a.defaults);
});

test("the break-even wage balances the budget and the step below it does not", () => {
  const w = breakEvenWages(data, receiptData, family);
  assert.ok(w > 0);
  assert.ok(budget(data, receiptData, { ...family, wages: w }).left >= 0);
  assert.ok(budget(data, receiptData, { ...family, wages: w - 500 }).left < 0);
});

test("adults under 138 percent of the poverty line are taken as covered by Med-QUEST", () => {
  const line = povertyLine(data.fpl, 4);
  assert.equal(defaultCosts(data, { ...family, wages: Math.floor(1.37 * line) }).medicaid, true);
  assert.equal(defaultCosts(data, { ...family, wages: Math.ceil(1.39 * line) }).medicaid, false);
  assert.equal(defaultCosts(data, { ...family, wages: Math.floor(1.37 * line) }).costs.health, 0);
});
