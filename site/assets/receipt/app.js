// The tax receipt page: three inputs, one receipt. All of the arithmetic is in receipt.js.
// Nothing entered leaves the browser; the address keeps the inputs after the # so a link reopens
// the same receipt.

import { receipt } from "./receipt.js";
import { initKernel } from "../simulator/kernel.js";

const root = document.getElementById("receipt-app");
const $ = (sel) => root.querySelector(sel);
const STATUSES = { single: "Single", married_filing_jointly: "Married couple", head_of_household: "Single parent or head of household" };
const state = { fs: "married_filing_jointly", income: 105000, children: 2 };

const usd = (v) => {
  const n = Math.round(v);
  return (n < 0 ? "−$" : "$") + Math.abs(n).toLocaleString("en-US");
};
const pct = (v) => (v * 100).toFixed(1) + "%";
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  if (p.get("fs") in STATUSES) state.fs = p.get("fs");
  const inc = Number(p.get("income")), kids = Number(p.get("children"));
  if (p.has("income") && Number.isFinite(inc) && inc >= 0) state.income = Math.min(inc, 5_000_000);
  if (p.has("children") && Number.isFinite(kids) && kids >= 0) state.children = Math.min(Math.trunc(kids), 10);
}

function line(label, amount, note = "") {
  return `<div class="ha-rcpt__line"><span class="ha-rcpt__what">${esc(label)}${note ? `<small>${esc(note)}</small>` : ""}</span><span class="ha-rcpt__amt">${usd(amount)}</span></div>`;
}

function render(data) {
  const r = receipt(data, state);
  const fy = data.spending.fiscal_year, ty = data.income_tax.tax_year;
  const kids = state.children === 0 ? "no children" : state.children === 1 ? "1 child" : `${state.children} children`;
  const refund = r.general <= 0;
  const paid = r.paid.map((p) => line(p.label, p.amount)).join("");
  const bought = refund
    ? `<p class="ha-rcpt__msg">At this income the credits come to more than the state taxes that pay for the general fund, so there is nothing to itemize here.</p>`
    : r.bought.map((b) => line(b.label, b.amount, b.note)).join("");
  const dedicated = r.dedicated.filter((d) => Math.round(d.amount) !== 0).map((d) => line(d.label, d.amount, d.note)).join("");
  const breaks = refund ? "" : `
<div class="ha-rcpt__head">Tax breaks you helped cover</div>
<p class="ha-rcpt__msg">Money the state chose not to collect. Your part is your share of the taxes above.</p>
${r.breaks.map((b) => line(b.label, b.amount, b.note)).join("")}`;
  $("#receipt-out").innerHTML = `
<div class="ha-rcpt" aria-live="polite">
<div class="ha-rcpt__top">
<div class="ha-rcpt__title">State of Hawaiʻi</div>
<div class="ha-rcpt__sub">Your tax receipt · fiscal year ${fy}</div>
<div class="ha-rcpt__who">${esc(STATUSES[state.fs])}, ${kids}, income ${usd(r.income)}</div>
</div>
<div class="ha-rcpt__head">What you paid</div>
${paid}
<div class="ha-rcpt__line ha-rcpt__line--total"><span class="ha-rcpt__what">Total state taxes<small>${pct(r.shareOfIncome)} of your income</small></span><span class="ha-rcpt__amt">${usd(r.total)}</span></div>
<div class="ha-rcpt__head">What it bought</div>
${bought}
${dedicated}
${breaks}
<div class="ha-rcpt__foot">An estimate, not a tax bill · hiappleseed.org</div>
</div>`;
}

function start(data) {
  readHash();
  $("#receipt-form").hidden = false;
  const fs = $("#receipt-fs"), income = $("#receipt-income"), children = $("#receipt-children");
  fs.value = state.fs; income.value = state.income; children.value = state.children;
  const update = () => {
    state.fs = fs.value;
    state.income = Math.min(Math.max(0, Number(income.value) || 0), 5_000_000);
    state.children = Math.min(Math.max(0, Math.trunc(Number(children.value) || 0)), 10);
    history.replaceState(null, "", "#" + new URLSearchParams(state).toString());
    render(data);
  };
  for (const el of [fs, income, children]) el.addEventListener("input", update);
  $("#receipt-print").addEventListener("click", () => window.print());
  $("#receipt-copy").addEventListener("click", async (e) => {
    try {
      await navigator.clipboard.writeText(location.href);
      e.target.textContent = "Link copied";
    } catch {
      e.target.textContent = "Copy the address above";
    }
  });
  render(data);
}

// The income tax line is the simulator's engine (taxcalc.wasm): the form stays hidden, and nothing is shown, until it has loaded.
const data = fetch(root.dataset.data + "receipt.json")
  .then((res) => { if (!res.ok) throw new Error(res.status); return res.json(); });
Promise.all([data, initKernel()])
  .then(([d]) => start(d))
  .catch((err) => {
    $("#receipt-out").innerHTML = err && err.name === "TaxEngineError"
      ? `<p class="ha-rcpt__msg">The receipt could not start: ${esc(err.message)}. Reload the page to try again.</p>`
      : '<p class="ha-rcpt__msg">The receipt could not load its data. Reload the page to try again.</p>';
  });
