// "Can I afford to stay?" page: a household's inputs, its monthly budget, and the wage at which
// the budget balances. The arithmetic is in afford.js. Nothing entered leaves the browser; the
// address keeps the household (not the costs typed in) after the # so a link reopens it.

import { budget, breakEvenWages } from "./afford.js";
import { initKernel } from "../simulator/kernel.js";

const root = document.getElementById("afford-app");
const $ = (sel) => root.querySelector(sel);
const state = { county: "Honolulu", adults: 2, children: 2, under6: 1, school: 1, wages: 95000, overrides: {} };
const COSTS = [
  ["rent", "Rent and utilities"], ["groceries", "Groceries"], ["childcare", "Child care"],
  ["transportation", "Car and gas"], ["health", "Health care"], ["household", "Phone, clothes, other"],
];
const BEDROOMS = { br1: "one-bedroom", br2: "two-bedroom", br3plus: "three-bedroom" };

const usd = (v) => {
  const n = Math.round(v);
  return (n < 0 ? "−$" : "$") + Math.abs(n).toLocaleString("en-US");
};
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const clampInt = (v, lo, hi) => Math.min(Math.max(Math.trunc(Number(v) || 0), lo), hi);

function readHash(data) {
  const p = new URLSearchParams(location.hash.slice(1));
  if (p.get("county") in data.counties) state.county = p.get("county");
  if (p.has("adults")) state.adults = clampInt(p.get("adults"), 1, 2);
  if (p.has("children")) state.children = clampInt(p.get("children"), 0, 6);
  if (p.has("under6")) state.under6 = clampInt(p.get("under6"), 0, 6);
  if (p.has("school")) state.school = clampInt(p.get("school"), 0, 6);
  if (p.has("wages")) state.wages = clampInt(p.get("wages"), 0, 2_000_000);
}

function row(label, amount, cls = "") {
  return `<div class="ha-aff__row ${cls}"><span>${label}</span><span class="ha-aff__amt">${usd(amount)}</span></div>`;
}

function render(data, receiptData) {
  state.under6 = Math.min(state.under6, state.children);
  state.school = Math.min(state.school, state.children - state.under6);
  const b = budget(data, receiptData, state);
  const even = breakEvenWages(data, receiptData, state);
  const short = b.left < 0;
  const hours = 2080 * state.adults;
  const evenLine = even === null
    ? "At these costs the budget does not balance at any wage up to $400,000."
    : short
      ? `To break even, your household would need about <strong>${usd(even)}</strong> a year, which is <strong>$${(even / hours).toFixed(2)} an hour</strong>${state.adults === 2 ? " for each of two adults" : ""} working full time.`
      : `This budget balances from about <strong>${usd(even)}</strong> a year, which is <strong>$${(even / hours).toFixed(2)} an hour</strong>${state.adults === 2 ? " for each of two adults" : ""} working full time.`;

  const notes = [];
  if (b.snap > 0) notes.push(`At this income the household may qualify for about ${usd(b.snap)} a month in SNAP food benefits, counted above. Not every household that qualifies applies.`);
  if (b.medicaid) notes.push("At this income the adults likely qualify for Med-QUEST, the state’s Medicaid program, so health care is set to $0.");
  else if (b.childrenCovered) notes.push("At this income the children likely qualify for Med-QUEST coverage.");
  notes.push(`About ${usd(b.hiddenTaxes)} a month of what a household at this income spends is state tax built into prices, mostly the general excise tax. See <a href="../tax-receipt/#fs=${b.fs}&income=${state.wages}&children=${state.children}">your tax receipt</a>.`);

  $("#afford-out").innerHTML = `
<div class="ha-aff" aria-live="polite">
<div class="ha-aff__verdict ${short ? "ha-aff__verdict--short" : ""}">
<div class="ha-aff__big">${usd(Math.abs(b.left))}</div>
<div class="ha-aff__bigsub">${short ? "short each month" : "left each month"}</div>
</div>
<p class="ha-aff__even">${evenLine}</p>
<div class="ha-aff__head">Money in, each month</div>
${row("Wages", b.wagesMonthly)}
${row(b.federal < 0 ? "Federal tax credits, after income tax" : "Federal income tax, after credits", -b.federal)}
${row("Social Security and Medicare", -b.payroll)}
${row(b.state < 0 ? "Hawaiʻi tax credits, after income tax" : "Hawaiʻi income tax, after credits", -b.state)}
${b.snap > 0 ? row("SNAP food benefits", b.snap) : ""}
${row("To spend", b.resources, "ha-aff__row--total")}
<div class="ha-aff__head">Money out, each month</div>
${COSTS.map(([k, label]) => row(k === "rent" ? `Rent and utilities, ${BEDROOMS[b.bedrooms]}` : label, b.costs[k])).join("")}
${row("Basic costs", b.totalCosts, "ha-aff__row--total")}
${row(short ? "Short" : "Left over", b.left, "ha-aff__row--total ha-aff__row--final")}
<ul class="ha-aff__notes">${notes.map((n) => `<li>${n}</li>`).join("")}</ul>
</div>`;

  // The cost boxes show the suggested figure until the person types their own.
  for (const [k] of COSTS) {
    const el = $(`#afford-cost-${k}`);
    if (!(k in state.overrides) && document.activeElement !== el) el.value = Math.round(b.costs[k]);
    el.classList.toggle("is-own", k in state.overrides);
  }
  $("#afford-reset").hidden = Object.keys(state.overrides).length === 0;
}

function start(data, receiptData) {
  readHash(data);
  const form = $("#afford-form");
  form.hidden = false;
  const county = $("#afford-county");
  county.innerHTML = Object.entries(data.counties).map(([k, v]) => `<option value="${esc(k)}">${esc(v)}</option>`).join("");
  $("#afford-costs").innerHTML = COSTS.map(([k, label]) => `
<div class="ha-aff-cost"><label for="afford-cost-${k}">${label}</label>
<input id="afford-cost-${k}" data-cost="${k}" type="number" inputmode="numeric" min="0" step="10"></div>`).join("");
  const ids = { county, adults: $("#afford-adults"), children: $("#afford-children"), under6: $("#afford-under6"), school: $("#afford-school"), wages: $("#afford-wages") };
  for (const [k, el] of Object.entries(ids)) el.value = state[k];
  const update = () => {
    state.county = county.value;
    state.adults = clampInt(ids.adults.value, 1, 2);
    state.children = clampInt(ids.children.value, 0, 6);
    state.under6 = clampInt(ids.under6.value, 0, state.children);
    state.school = clampInt(ids.school.value, 0, state.children - state.under6);
    state.wages = clampInt(ids.wages.value, 0, 2_000_000);
    for (const k of ["under6", "school"]) if (Number(ids[k].value) !== state[k] && ids[k].value !== "") ids[k].value = state[k];
    const { overrides, ...shared } = state;
    history.replaceState(null, "", "#" + new URLSearchParams(shared).toString());
    render(data, receiptData);
  };
  for (const el of Object.values(ids)) el.addEventListener("input", update);
  // a link to another household opened on this page (replaceState above does not fire this)
  addEventListener("hashchange", () => {
    readHash(data);
    for (const [k, el] of Object.entries(ids)) el.value = state[k];
    render(data, receiptData);
  });
  $("#afford-costs").addEventListener("input", (e) => {
    const k = e.target.dataset.cost;
    if (!k) return;
    if (e.target.value === "") delete state.overrides[k];
    else state.overrides[k] = Math.max(0, Number(e.target.value) || 0);
    render(data, receiptData);
  });
  $("#afford-reset").addEventListener("click", () => { state.overrides = {}; render(data, receiptData); });
  $("#afford-copy").addEventListener("click", async (e) => {
    try {
      await navigator.clipboard.writeText(location.href);
      e.target.textContent = "Link copied";
    } catch {
      e.target.textContent = "Copy the address above";
    }
  });
  render(data, receiptData);
}

const get = (url) => fetch(url).then((res) => { if (!res.ok) throw new Error(res.status); return res.json(); });
// The state income tax is the simulator's engine (taxcalc.wasm): the form stays hidden, and nothing is shown, until it has loaded.
Promise.all([get(root.dataset.data + "afford.json"), get(root.dataset.receipt + "receipt.json"), initKernel()])
  .then(([data, receiptData]) => start(data, receiptData))
  .catch((err) => {
    $("#afford-out").innerHTML = err && err.name === "TaxEngineError"
      ? `<p class="ha-aff__msg">The calculator could not start: ${esc(err.message)}. Reload the page to try again.</p>`
      : '<p class="ha-aff__msg">The calculator could not load its data. Reload the page to try again.</p>';
  });
