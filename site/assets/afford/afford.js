// "Can I afford to stay?": one household's monthly budget, apart from the page (app.js) so tests
// can run it under Node. State income tax is the simulator's kernel; federal tax, SNAP and the
// poverty line are small ports of tax_modeler's own functions, checked against values the Python
// wrote into site/data/afford/afford.json (tests/simulator/afford.test.mjs).

import { householdTax, federalEitc } from "../simulator/kernel.js";
import { sharesAt } from "../receipt/receipt.js";

const size = (table, extra, n) => (n <= table.length ? table[n - 1] : table[table.length - 1] + extra * (n - table.length));

/** tax_modeler.liability.federal.federal_tax_before_credits: bracket tax on income less the standard deduction. */
export function federalTaxBeforeCredits(fed, fs, income) {
  const taxable = Math.max(0, income - fed.standard_deduction[fs]);
  let tax = 0, prev = 0;
  for (const [upper, rate] of fed.brackets[fs]) {
    const hi = upper === null ? Infinity : upper;
    tax += Math.min(Math.max(taxable - prev, 0), hi - prev) * rate;
    prev = hi;
  }
  return tax;
}

/** tax_modeler.credits.ctc.calculate_ctc with every child qualifying: the part that offsets tax and the refundable part. */
export function childTaxCredit(ctc, fs, income, earned, children, taxBefore) {
  if (children <= 0) return { nonrefundable: 0, refundable: 0 };
  const threshold = fs === "married_filing_jointly" ? ctc.phaseout_threshold_joint : ctc.phaseout_threshold_single;
  let credit = children * ctc.max_credit_per_child;
  if (income > threshold) credit = Math.max(0, credit - Math.ceil((income - threshold) / 1000) * 1000 * ctc.phaseout_rate);
  const nonrefundable = Math.min(credit, Math.max(0, taxBefore));
  const refundable = Math.min(credit - nonrefundable, children * ctc.refundable_limit_per_child,
    Math.max(0, earned - ctc.earned_income_threshold) * ctc.actc_earned_income_rate);
  return { nonrefundable, refundable: Math.max(0, refundable) };
}

/** tax_modeler.benefits.snap._compute_household_snap: the monthly benefit, zero if over the gross limit. */
export function snapBenefit(snap, grossMonthly, earnedMonthly, n) {
  if (n <= 0) return 0;
  if (grossMonthly > size(snap.gross_limit, snap.gross_limit_extra, n)) return 0;
  const std = snap.standard_deduction[Math.min(n, snap.standard_deduction.length) - 1];
  const net = Math.max(0, grossMonthly - std - earnedMonthly * snap.earnings_deduction_rate);
  let benefit = Math.max(0, size(snap.allotments, snap.allotment_extra, n) - snap.benefit_reduction_rate * net);
  if (n <= snap.min_benefit_max_size) benefit = Math.max(benefit, snap.min_benefit);
  return benefit;
}

export const povertyLine = (fpl, n) => size(fpl.by_size, fpl.extra, n);

/** Bedrooms the budget assumes: one for adults alone, two with one or two children, three beyond. */
export function bedrooms(children) {
  return children === 0 ? "br1" : children <= 2 ? "br2" : "br3plus";
}

/** A year's spending on `items` by households at `income`, between the income deciles' means,
 * and no more than the average household's. */
function spendingAt(cex, items, income) {
  const xs = cex.decile_income, n = xs.length;
  let i = 0;
  while (i < n - 1 && xs[i + 1] <= income) i++;
  const t = income <= xs[0] || i === n - 1 ? 0 : (income - xs[i]) / (xs[i + 1] - xs[i]);
  let total = 0;
  for (const it of items) {
    const d = cex.items[it].deciles;
    total += Math.min(d[i] + t * (d[Math.min(i + 1, n - 1)] - d[i]), cex.items[it].all);
  }
  return total;
}

/** The suggested monthly costs for a household, before anything the person changes. */
export function defaultCosts(data, h) {
  const { county, adults, children, wages } = h;
  const g = data.groceries;
  const people = adults + children;
  const share = (adults === 1 ? g.share.one_adult : g.share.two_adults) + children * g.share.child;
  const mult = g.size_multiplier[Math.min(people, g.size_multiplier.length) - 1];
  const fpl = povertyLine(data.fpl, people);
  const medicaid = wages < data.medicaid.adult_cap * fpl;
  const costs = {
    rent: data.rent.by_county[county][bedrooms(children)],
    groceries: g.weekly_by_county[county] * share * mult * 52 / 12,
    childcare: Math.min(h.inCare ?? 0, children) * data.childcare.monthly_per_child,
    utilities: spendingAt(data.cex, data.cex.groups.utilities, wages) / 12,
    transportation: spendingAt(data.cex, data.cex.groups.transportation, wages) / 12,
    health: medicaid ? 0 : (wages * data.health.premium_share_of_wages + spendingAt(data.cex, data.cex.groups.health, wages)) / 12,
    household: spendingAt(data.cex, data.cex.groups.household, wages) / 12,
  };
  return { costs, medicaid, childrenCovered: children > 0 && wages < data.medicaid.child_cap * fpl };
}

/** The whole budget. `h`: county, adults (1 or 2), children, wages (the household's, a year),
 * inCare (children in paid care), overrides ({cost key: monthly dollars} the person typed). */
export function budget(data, receiptData, h) {
  const { adults, children, wages } = h;
  const fs = adults === 2 ? "married_filing_jointly" : children > 0 ? "head_of_household" : "single";
  const it = receiptData.income_tax, fed = data.federal;
  const people = adults + children;

  const before = federalTaxBeforeCredits(fed, fs, wages);
  const ctc = childTaxCredit(fed.ctc, fs, wages, wages, children, before);
  const fedEitc = federalEitc(it.federal_eitc, { fs, earned: wages, agi: wages, children });
  const federal = before - ctc.nonrefundable - ctc.refundable - fedEitc;       // negative: a refund
  const payroll = Math.min(wages, fed.payroll.social_security_wage_base * adults) * fed.payroll.social_security_rate
    + wages * fed.payroll.medicare_rate;
  const state = householdTax(it.system, it.food_excise, { fs, agi: wages, dependents: children }).net
    - fedEitc * it.eitc_percent / 100;
  const snap = snapBenefit(data.snap, wages / 12, wages / 12, people);

  const d = defaultCosts(data, h);
  const costs = { ...d.costs };
  for (const [k, v] of Object.entries(h.overrides ?? {})) if (k in costs && Number.isFinite(v) && v >= 0) costs[k] = v;
  const takeHome = (wages - federal - payroll - state) / 12;
  const totalCosts = Object.values(costs).reduce((s, v) => s + v, 0);
  // State taxes that never show on a pay stub: the general excise tax and the others built into prices.
  const hidden = Object.values(sharesAt(receiptData.other_taxes.groups, wages)).reduce((s, v) => s + v, 0) * wages / 12;
  return { fs, people, wagesMonthly: wages / 12, federal: federal / 12, payroll: payroll / 12, state: state / 12,
    takeHome, snap, resources: takeHome + snap, costs, defaults: d.costs, totalCosts,
    left: takeHome + snap - totalCosts, medicaid: d.medicaid, childrenCovered: d.childrenCovered,
    hiddenTaxes: hidden, bedrooms: bedrooms(children) };
}

/** The lowest household wages (a year, to the nearest $500) at which the budget balances, with the
 * person's own cost changes kept. Benefits end at set incomes, so a raise can leave a household
 * worse off; this is the first wage at which it comes out even. null above $400,000. */
export function breakEvenWages(data, receiptData, h) {
  for (let w = 0; w <= 400000; w += 500) {
    if (budget(data, receiptData, { ...h, wages: w }).left >= 0) return w;
  }
  return null;
}
