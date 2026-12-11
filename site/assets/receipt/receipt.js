// The tax receipt's arithmetic, apart from the page (app.js) so tests can run it under Node.
// Income tax is the simulator's kernel on current law; every other tax is read off the
// all-state-taxes-by-income run at the household's income (site/data/tax-receipt/receipt.json).

import { householdTax, federalEitc } from "../simulator/kernel.js";

/** Each tax's share of income at `income`: straight lines between the income groups' means on a
 * log-income scale, held flat below the lowest group's mean and above the highest's. */
export function sharesAt(groups, income) {
  const x = Math.log(Math.max(income, 1));
  const xs = groups.map((g) => Math.log(g.mean_income));
  let i = 0;
  while (i < xs.length - 1 && xs[i + 1] <= x) i++;
  const lo = groups[i], hi = groups[Math.min(i + 1, groups.length - 1)];
  const t = lo === hi || x <= xs[i] ? 0 : Math.min(1, (x - xs[i]) / (xs[i + 1] - xs[i]));
  const out = {};
  for (const k of Object.keys(lo.share)) out[k] = lo.share[k] + t * (hi.share[k] - lo.share[k]);
  return out;
}

/** The receipt for one household. `fs`: single, married_filing_jointly or head_of_household;
 * `income`: the year's income, all of it taken as earnings; `children`: dependent children. */
export function receipt(data, { fs, income, children }) {
  const it = data.income_tax;
  const agi = Math.max(0, income), deps = Math.max(0, Math.trunc(children));
  const tax = householdTax(it.system, it.food_excise, { fs, agi, dependents: deps });
  const fed = federalEitc(it.federal_eitc, { fs, earned: agi, agi, children: deps });
  const eitc = fed * it.eitc_percent / 100;
  const incomeTax = tax.net - eitc;   // negative: a refund larger than the tax

  const shares = sharesAt(data.other_taxes.groups, agi);
  const paid = [{ key: "individual_income", label: "Income tax, after credits", amount: incomeTax, goes_to: "general" }];
  for (const [key, meta] of Object.entries(data.other_taxes.taxes)) {
    paid.push({ key, label: meta.label, amount: shares[key] * agi, goes_to: meta.goes_to });
  }
  const general = paid.filter((p) => p.goes_to === "general").reduce((s, p) => s + p.amount, 0);
  const total = paid.reduce((s, p) => s + p.amount, 0);

  // The general fund's dollars follow its budget; a household that gets back more than it pays
  // has nothing to spread.
  const spread = Math.max(0, general);
  const bought = data.spending.lines.map((ln) => ({ ...ln, amount: spread * ln.share }));
  const dedicated = Object.entries(data.other_taxes.dedicated).map(([key, d]) => ({
    key, label: d.label, note: d.note,
    amount: paid.filter((p) => p.goes_to === key).reduce((s, p) => s + p.amount, 0),
  }));
  // A tax break is revenue the general fund goes without; the household's part of that is its
  // part of the general fund's taxes.
  const part = spread / data.revenue.total;
  const breaks = data.tax_breaks.map((b) => ({ ...b, amount: b.cost * part }));
  return { income: agi, paid, general, total, bought, dedicated, breaks,
    shareOfIncome: agi > 0 ? total / agi : 0, eitc, incomeTaxBefore: tax.before };
}
