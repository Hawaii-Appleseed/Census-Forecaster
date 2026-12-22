// Loads the committed tax engine (site/assets/simulator/taxcalc.<hash>.wasm) for the Node tests: import this first.
// The browser fetches the same file by URL; here its bytes come off disk, so no test needs Rust.
import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { initKernel } from "../../site/assets/simulator/kernel.js";

const SIM = join(resolve(dirname(fileURLToPath(import.meta.url)), "../.."), "site/assets/simulator");
export const build = JSON.parse(readFileSync(join(SIM, "taxcalc_build.json"), "utf8"));
export const wasmBytes = readFileSync(join(SIM, build.wasm));
export const engine = await initKernel(wasmBytes);
