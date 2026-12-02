// Browser check: load the app in headless Chrome with a fake camera that
// shows each manifest image (letterboxed into 640x480), wait for the label
// to settle, and record what the page shows. Needs Google Chrome and
// playwright-core (npm install playwright-core) and the app served locally:
//   cd web && python -m http.server 8000
//   node eval/diagnostics/browser/run.mjs http://localhost:8000/ data/browser_check/two_hand.json out.json
// Writes the labels shown for each image, plus hand-detection times if the
// page records them in window.__detMs (a local instrumented copy; the app
// itself doesn't). Headless Chrome renders in software, so times are only
// useful relative to each other.
import { chromium } from "playwright-core";
import fs from "fs";
const [, , baseUrl, manifestPath, outPath] = process.argv;
const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
const browser = await chromium.launch({
  executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless: true,
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
});
const results = [];
const errors = [];
for (const e of manifest) {
  const page = await browser.newPage();
  page.on("pageerror", err => errors.push(`${e.idx}: ${err.message}`));
  page.on("console", m => { if (m.type() === "error" && !/Interpretation request failed/.test(m.text())) errors.push(`${e.idx}: ${m.text()}`); });
  const b64 = fs.readFileSync(e.path).toString("base64");
  await page.addInitScript(b64 => {
    const img = new Image(); img.src = "data:image/png;base64," + b64;
    const c = document.createElement("canvas"); c.width = 640; c.height = 480;
    const g = c.getContext("2d");
    setInterval(() => {
      if (!img.complete) return;
      g.fillStyle = "#000"; g.fillRect(0, 0, 640, 480);
      const s = Math.min(640 / img.width, 480 / img.height), w = img.width * s, h = img.height * s;
      g.drawImage(img, (640 - w) / 2, (480 - h) / 2, w, h);
    }, 33);
    navigator.mediaDevices.getUserMedia = async () => c.captureStream(30);
  }, b64);
  await page.goto(baseUrl);
  await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("Live"), null, { timeout: 120000 });
  await page.waitForTimeout(3000);
  const seen = [];
  for (let k = 0; k < 10; k++) {
    seen.push((await page.locator("#prediction").innerText()).trim() + " | " + (await page.locator("#confidence").innerText()).trim());
    await page.waitForTimeout(200);
  }
  const detMs = await page.evaluate(() => (window.__detMs || []).slice(-60));
  results.push({ ...e, seen, detMs });
  console.log(e.idx, e.true, "->", seen[seen.length - 1]);
  await page.close();
}
fs.writeFileSync(outPath, JSON.stringify({ results, errors }, null, 2));
await browser.close();
