// The tax receipt's arithmetic (site/assets/receipt/receipt.js) on the committed data.
import { test } from "node:test";
import "./engine.mjs";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { receipt, sharesAt } from "../../site/assets/receipt/receipt.js";
import { householdTax } from "../../site/assets/simulator/kernel.js";

const REPO = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const data = JSON.parse(readFileSync(join(REPO, "site/data/tax-receipt/receipt.json"), "utf8"));
const sum = (xs) => xs.reduce((s, x) => s + x.amount, 0);
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-6, `${a} vs ${b}`);

test("the spending lines are the whole general fund budget", () => {
  close(data.spending.lines.reduce((s, l) => s + l.share, 0), 1);
  assert.equal(data.spending.lines.reduce((s, l) => s + l.amount, 0), data.spending.total);
});

test("every dollar paid is itemized once", () => {
  for (const h of [{ fs: "single", income: 65000, children: 0 },
    { fs: "married_filing_jointly", income: 105000, children: 2 },
    { fs: "married_filing_jointly", income: 400000, children: 1 }]) {
    const r = receipt(data, h);
    close(sum(r.bought), r.general);
    close(sum(r.bought) + sum(r.dedicated), r.total);
    close(sum(r.paid), r.total);
  }
});

test("the income tax line is the simulator's household tax less the state EITC", () => {
  const h = { fs: "single", income: 65000, children: 0 };   // no EITC at this income
  const it = data.income_tax;
  const r = receipt(data, h);
  assert.equal(r.eitc, 0);
  close(r.paid[0].amount, householdTax(it.system, it.food_excise, { fs: h.fs, agi: h.income, dependents: 0 }).net);
});

test("a household whose credits exceed its general fund taxes gets no spending lines or tax breaks", () => {
  const r = receipt(data, { fs: "single", income: 0, children: 0 });
  assert.ok(r.general <= 0);
  assert.equal(sum(r.bought), 0);
  assert.equal(sum(r.breaks), 0);
});

test("a tax break's part is its cost times the household's share of general fund taxes", () => {
  const r = receipt(data, { fs: "married_filing_jointly", income: 105000, children: 2 });
  for (const b of r.breaks) close(b.amount, b.cost * r.general / data.revenue.total);
});

test("shares of income are the groups' own at their mean incomes and flat beyond the ends", () => {
  const g = data.other_taxes.groups;
  for (const grp of g) close(sharesAt(g, grp.mean_income).general_excise, grp.share.general_excise);
  close(sharesAt(g, 1000).general_excise, g[0].share.general_excise);
  close(sharesAt(g, 5e6).general_excise, g.at(-1).share.general_excise);
  const mid = sharesAt(g, Math.sqrt(g[1].mean_income * g[2].mean_income)).general_excise;
  close(mid, (g[1].share.general_excise + g[2].share.general_excise) / 2);
});
