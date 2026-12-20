// Set STUDIO_URL to an isolated Studio instance with Qwen3.8 27B as its
// default project. This writes a test suite and never starts a GPU run.
const {chromium} = require("playwright-core");
const assert = require("node:assert/strict");

async function test(p) {
  const quant = "g_quant_q8";
  const mv = "g_mv_q8_0_k5120_t4_q8_r2";
  const errors = [];
  p.on("pageerror", e => errors.push(e.message));
  const click = s => p.locator(s).first().click();
  const field = key => p.getByRole("spinbutton", {name:key, exact:true});
  async function prepare() {
    const [response] = await Promise.all([
      p.waitForResponse(r => r.url().endsWith("/api/bench/prepare")),
      click("#btnPrepare"),
    ]);
    assert.ok(response.ok(), await response.text());
    await p.waitForSelector("#btnPrepare:enabled");
    return response.request().postDataJSON();
  }
  async function correct(key, bytes) {
    await p.locator("#benchStatus button").filter({hasText:key+" ·"}).click();
    assert.ok(await field(key).evaluate(f => f === document.activeElement));
    await field(key).fill(String(bytes));
  }

  await p.goto(process.env.STUDIO_URL);
  await click('#commandList [data-name="llm_verify"]');
  await click("#dispatchView");
  await p.waitForSelector("#sites .decision");
  for (const line of [60423, 60460]) {
    await p.fill("#dispatchQuery", "L" + line);
    await click('#sites .decision:has-text("L' + line + '") input');
  }
  await click('[data-tab="bench"]');
  await p.fill("#suiteName", "fields-test");
  await prepare();
  await p.waitForSelector("#benchArgs input");
  assert.deepEqual(await p.locator("#benchArgs legend").allTextContents(),
    [quant + " · L60423", mv + " · L60460"]);
  assert.equal(await p.locator("#benchArgs input").count(), 10);
  assert.ok(await p.locator("#benchArgs").evaluate(box => box.scrollHeight <= box.clientHeight));
  await p.waitForSelector("#btnRun:enabled");
  assert.equal(await field(quant + ".xq").inputValue(), "25600");
  assert.equal(await field(mv + ".x").inputValue(), "25600");
  await field(mv + ".w").fill("128");
  await field(mv + ".y").fill("64");
  assert.ok(await p.isDisabled("#btnRun"));
  assert.equal(await p.locator("#benchStatus button").count(), 2);
  await correct(mv + ".w", 55705600);
  await correct(mv + ".y", 163840);
  assert.ok(await p.isDisabled("#btnRun"));
  const request = await prepare();
  assert.deepEqual(request.bufferBytes, {[mv + ".w"]:55705600, [mv + ".y"]:163840});
  await p.waitForSelector("#btnRun:enabled");
  assert.deepEqual(errors, []);
  console.log("Both launches visible, errors focus the right fields, corrected sizes accepted.");
}

(async () => {
  assert.ok(process.env.STUDIO_URL, "Set STUDIO_URL to an isolated Qwen Studio server");
  const browser = await chromium.launch({
    executablePath:process.env.CHROME || "/opt/google/chrome/chrome",
    args:["--disable-gpu", "--disable-dev-shm-usage", "--no-proxy-server"],
  });
  try {
    const page = await browser.newPage({viewport:{width:1547, height:1053}});
    page.setDefaultTimeout(15000);
    await test(page);
  } finally {
    await browser.close();
  }
})();
