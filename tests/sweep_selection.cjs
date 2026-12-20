// Run with playwright-core and a Studio server serving the NemoChonk release.
// These checks prepare plans on the CPU. They never start a GPU run.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");

async function test(p) {
  const base = process.env.STUDIO_URL || "http://127.0.0.1:8090";
  const name = "nc_relu_sqr_clamp16_inplace";
  const command = "nc_lin_q8_0_relu2_f16";
  const errors = [];
  p.on("pageerror", e => errors.push(e.message));
  const click = s => p.locator(s).first().click();
  const shift = s => p.locator(s).first().click({modifiers:["Shift"]});
  const selected = () => p.innerText("#sweepTarget option:checked");
  async function count(n) {
    await p.waitForFunction(n => document.getElementById("benchCount").textContent === String(n), n);
    assert.equal(await p.isVisible("#benchCount"), n > 0);
    assert.equal(await p.textContent("#selCount"), String(n));
  }
  async function prepare() {
    const [response] = await Promise.all([
      p.waitForResponse(r => r.url().endsWith("/api/roofline/prepare")),
      click("#sweepPlan"),
    ]);
    assert.ok(response.ok(), await response.text());
    await p.waitForSelector("#sweepPlan:enabled");
    return response.request().postDataJSON();
  }
  await p.goto(base + "/?project=mistralai%2FNemoChonk-Nano-95B-A7B-Preview");
  await p.waitForSelector("#openGraph");
  await click('#commandList [data-name="' + command + '"]');
  await p.waitForFunction(() => state.graph?.nodes.length);
  await click("#home");
  await click("#programTab");
  await click('[data-tab="bench"]');
  await click("#openSweep");
  await p.waitForSelector("#sweepTarget");
  assert.ok(await p.isDisabled("#sweepPlan"));
  const launch = p.locator("#sweepTarget option").filter({hasText:"L292"});
  assert.ok((await launch.textContent()).includes(command));
  await p.selectOption("#sweepTarget", await launch.getAttribute("value"));
  assert.deepEqual((await prepare()).nodeIds, ["n88"]);
  await click("#sweepClose");
  console.log("Overview command and launch choice passed");

  await click('[data-tab="inspector"]');
  await click("#openGraph");
  await click("#dispatchView");
  await p.fill("#dispatchQuery", "L292");
  const line = '#sites .ref:has-text("L292")';
  const check = '#sites [data-launch="n88"] input';
  await shift(line);
  await count(1);
  assert.ok(await p.isChecked(check));
  await shift("#sites .launch-name");
  await count(0);
  assert.ok(!await p.isChecked(check));
  await click(check);
  await count(1);
  await click(check);
  await count(0);
  console.log("Dispatch Shift-click and checkbox toggles passed");

  await click(line);
  await p.waitForSelector("#btnAddSel");
  await click('[data-tab="bench"]');
  await count(0);
  await click("#openSweep");
  await p.waitForSelector("#sweepPlan:enabled");
  assert.match(await selected(), /L292/);
  const request = await prepare();
  assert.equal(request.command, command);
  assert.deepEqual(request.nodeIds, ["n88"]);
  for (const key of ["nc.linear_mode", "nc.decode_mode"])
    await p.fill('#sweepInputs [data-key="' + key + '"]', "0");
  await prepare();
  await p.fill('#sweepInputs [data-key="' + name + '.cols"]', "4096");
  await prepare();
  await p.waitForSelector("#sweepRun");
  assert.equal(await p.locator("[data-field=bytes]").count(), 6);
  await click("#sweepClose");
  console.log("Inspected launch prepared six workloads without selection");

  const node = id => '[data-node="' + id + '"] .node-box';
  await shift(node("n88"));
  await count(1);
  assert.ok(await p.isVisible('.tab.active[data-tab="bench"]'));
  assert.ok(await p.isVisible(node("n88") + ".selected"));
  await shift(node("n87"));
  await count(2);
  await click("#openSweep");
  assert.deepEqual((await prepare()).nodeIds, ["n88", "n87"]);
  await click("#sweepClose");
  await shift(node("n87"));
  await count(1);
  await click("#btnClearSel");
  await count(0);
  assert.ok(!await p.isVisible(node("n88") + ".selected"));
  console.log("Graph multi-selection, preparation and clear passed");
  await shift(node("n87"));

  await click('[data-tab="inspector"]');
  await click("#btnOpenKernel");
  await click("#editVariant");
  await p.waitForSelector("#codeEdit");
  const draft = await p.inputValue("#codeEdit");
  await click("#kernelSweep");
  await p.waitForSelector("#sweepTarget");
  assert.match(await selected(), /nc_epoch\.loom.*L292/);
  assert.deepEqual((await prepare()).nodeIds, ["n88"]);
  const site = await p.evaluate(async () =>
    (await workspace.kernelInfo).sites.find(s => s.file.endsWith("/nc_mtp.loom")));
  assert.ok(site);
  const label = [site.rel, site.command, "L" + site.line].join(" · ");
  await p.selectOption("#sweepTarget", {label});
  assert.equal(await p.locator("#sweepView tr").count(), 0);
  const changed = await prepare();
  assert.equal(changed.file, site.file);
  assert.equal(changed.command, site.command);
  assert.deepEqual(changed.nodeIds, [site.id]);
  await click("#sweepClose");
  assert.equal(await p.inputValue("#codeEdit"), draft);
  console.log("Editor caller switch passed", label);

  await click("#structure");
  await shift("#graph .kernel-op");
  await p.waitForSelector("#sweepTarget");
  assert.match(await selected(), /nc_epoch\.loom.*L292/);
  await click("#sweepClose");
  await click('[data-tab="inspector"]');
  await click('.generation details summary:has-text("Launch sites")');
  await shift('.generation .site-link:has-text("L292")');
  await count(2);
  assert.ok(await p.isVisible('.tab.active[data-tab="bench"]'));
  assert.ok(await p.isVisible(node("n87") + ".selected"));
  assert.ok(await p.isVisible(node("n88") + ".selected"));
  console.log("Shift-click from Launch sites passed");

  await p.reload();
  await p.waitForSelector("#openGraph");
  await p.fill("#kernelFilter", name);
  await shift('#kernelList [data-name="' + name + '"]');
  await p.waitForSelector("#sweepTarget");
  assert.ok(await p.isDisabled("#sweepPlan"));
  assert.match(await selected(), /Choose a launch site/);
  await p.selectOption("#sweepTarget", {label});
  assert.equal((await prepare()).file, site.file);
  await click("#sweepClose");
  console.log("Kernel library prompted for an ambiguous caller");
  assert.deepEqual(errors, []);
}

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME || "/opt/google/chrome/chrome",
    args: ["--disable-gpu", "--disable-dev-shm-usage", "--no-proxy-server"],
  });
  const page = await browser.newPage({viewport:{width:1440, height:900}});
  page.setDefaultTimeout(8000);
  try {
    await test(page);
  } catch (e) {
    console.error(e, await page.textContent("#sweepStatus").catch(() => ""));
    if (process.env.A) await page.screenshot({path:process.env.A+"/error.png"});
    process.exitCode = 1;
  } finally {
    await browser.close();
  }
})();
