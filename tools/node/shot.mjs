// usage: node shot.mjs '<json array of shots>' [width height]
// shot = { name, e, t, live, click:[x,y], js, wait }  — frozen (SIM.setE) unless live; screenshots are written to $SHOT_DIR (default: current folder)
import puppeteer from 'puppeteer-core';
const shots = JSON.parse(process.argv[2]), Wd = +(process.argv[3] || 1440), Ht = +(process.argv[4] || 860);
const OUT = process.env.SHOT_DIR || '.';
const b = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: 'new',
  args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', `--window-size=${Wd},${Ht}`] });
const p = await b.newPage(); await p.setViewport({ width: Wd, height: Ht, deviceScaleFactor: 1 });
p.on('console', (m) => { if (m.type() === 'error' && !m.text().includes('404')) console.log('ERR', m.text().slice(0, 300)); });
p.on('pageerror', (e) => console.log('PAGEERR', e.message));
await p.goto((process.env.SHOT_URL || 'http://127.0.0.1:8732/') + '?v=' + Date.now(), { waitUntil: 'load' });
await p.waitForFunction('window.SIM && window.SIM.ready', { timeout: 120000 });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
for (const s of shots) {
  if (s.live) { await p.evaluate((e) => { SIM.release(); if (e != null) SIM.go(e); }, s.e ?? null); await sleep(s.wait ?? 2500); }
  else if (s.e != null) { await p.evaluate((e, t) => SIM.setE(e, t), s.e, s.t ?? 3); await sleep(s.wait ?? 500); }
  if (s.click) { await p.mouse.click(s.click[0], s.click[1]); await sleep(s.wait ?? 1200); }
  if (s.js) { const r = await p.evaluate(s.js); if (r !== undefined) console.log(s.name, '→', JSON.stringify(r)); await sleep(s.wait ?? 600); }
  if (s.name) await p.screenshot({ path: `${OUT}/${s.name}.jpg`, type: 'jpeg', quality: 82 });
}
await b.close();
