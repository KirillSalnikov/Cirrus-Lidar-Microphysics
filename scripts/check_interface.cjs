// Optional browser regression test. Run against a local Cirrus Lab instance.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const base = new URL(process.argv[2] || "http://127.0.0.1:8765");
assert(["localhost", "127.0.0.1", "[::1]"].includes(base.hostname));

async function main() {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, headless: true });
  const errors = [];
  function monitor(page) {
    page.setDefaultTimeout(20000);
    page.on("pageerror", (err) => errors.push(err.message));
    page.on("response", (r) => {
      if (r.status() >= 400) errors.push(r.status() + " " + r.url());
    });
  }
  try {
    const page = await browser.newPage({ viewport: { width: 1366, height: 900 } });
    monitor(page);
    const goto = (route) => page.goto(new URL(route, base).href);
    const ready = () => page.waitForSelector("#share:enabled");
    async function checkInputs(p) {
      await p.waitForFunction(() =>
        [...document.querySelectorAll(".setting input[type=number]")].every(
          (e) => e.value && e.validity.valid,
        ),
      );
      const issues = await p.evaluate(() =>
        [...document.querySelectorAll(".setting")].flatMap((b) => {
          const c = b.querySelector("input, select"),
            q = b.querySelector("button.physicalAsk");
          const note = document.getElementById(c.getAttribute("aria-describedby"));
          return c.id &&
            c.value &&
            q?.type === "button" &&
            q.getAttribute("aria-label")?.includes("На что влияет") &&
            note?.textContent.includes("Исходное значение") &&
            note.textContent.length > 80
            ? []
            : [c.name];
        }),
      );
      assert.deepEqual(issues, []);
    }
    async function defaults(route) {
      const apiRoute = route === "/forms" ? "/api/forms" : "/api" + route;
      const { defaults } = await (await page.request.get(new URL(apiRoute, base).href)).json();
      const expected =
        route === "/evolution"
          ? { ...defaults.column, ...defaults.receiver, ...defaults.optics, frames: defaults.frames }
          : defaults;
      const inputs = await page.locator(".setting").evaluateAll((boxes) => boxes.map((b) => b.dataset.key));
      assert.deepEqual(
        Object.keys(expected).filter((k) => k !== "kind" && !inputs.includes(k)),
        [],
      );
      for (const [k, v] of Object.entries(expected)) {
        if (k === "kind") continue;
        const c = page.locator("#field-" + k);
        if (v === null) assert.equal(await c.getAttribute("data-auto"), "true", k);
        else if (typeof v === "boolean") assert.equal(await c.isChecked(), v, k);
        else assert.equal(await c.inputValue(), String(v), k);
      }
      await checkInputs(page);
    }
    await goto("/forms");
    await ready();
    await defaults("/forms");
    const gallery = page.locator("#gallery button");
    assert.equal(await gallery.count(), 8);
    for (let k = 0; k < 8; k++) {
      await gallery.nth(k).click();
      await ready();
      assert.equal(new URL(page.url()).searchParams.get("kind"), String(k));
      assert(await page.isHidden("#issue"));
      await checkInputs(page);
    }
    await page.click("[data-kind='4']");
    await ready();
    await page.click("[data-render=cut]");
    await page.click("[data-view=front]");
    await page.locator("#model canvas").press("ArrowLeft");
    for (const ext of ["obj", "png"]) {
      const event = page.waitForEvent("download");
      await page.click("[data-ice=" + ext + "]");
      const file = await event;
      assert(file.suggestedFilename().endsWith("." + ext));
      const bytes = fs.readFileSync(await file.path());
      if (ext === "obj") assert(bytes.toString().includes("\nf "));
      else assert.equal(bytes.subarray(1, 4).toString(), "PNG");
    }
    await page.click("[data-rh='100']");
    await ready();
    assert.equal(await page.innerText("#phase"), "Равновесие");
    await page.fill("#field-rhi_pct", "90");
    await ready();
    assert.equal(await page.innerText("#phase"), "Сублимация");
    const link = page.url();
    assert.equal(new URL(link).searchParams.get("mode"), "cut");
    assert(new URL(link).searchParams.has("az"));
    await page.reload();
    await ready();
    assert.equal(page.url(), link);
    assert.equal(await page.inputValue("#field-rhi_pct"), "90");
    assert.equal(await page.getAttribute("[data-render=cut]", "aria-pressed"), "true");
    await goto("/forms?kind=4&mode=cut&view=side");
    await ready();
    assert.equal(await page.getAttribute("[data-view=side]", "aria-pressed"), "true");
    await page.click("[data-render=sigma_pct]");
    await page.waitForFunction(() => new URL(location.href).searchParams.get("mode") === "sigma_pct");
    assert((await page.innerText(".iceLegend")).includes("Пересыщение"));
    console.log("OK · gallery, geometry, flux, links and exports");

    for (const path of ["/", "/parcel", "/evolution"]) {
      await goto(path);
      if (path !== "/") {
        await page.waitForSelector("#report:not([hidden])");
        await defaults(path);
        const help = page.locator("#physicalHelp");
        await page.hover("#field-concentration_l");
        await help.getByText(/Почему выбрано/).waitFor();
        await page.click("[data-key=concentration_l] .physicalAsk");
        await help.getByText("На что влияет").waitFor();
        await page.keyboard.press("Escape");
        assert(await help.isHidden());
        await page.fill("#findSetting", "гравитация");
        assert(await page.isVisible("#field-settling"));
        await page.uncheck("#field-settling");
        await page.click("[data-key=settling] .settingReset");
        assert(await page.isChecked("#field-settling"));
        await page.fill("#findSetting", "");
        await page.click("#growthPanel summary");
        await page.selectOption("#field-growth", "mesh");
        const size = path === "/parcel" ? "#field-width_m" : "#field-count";
        const before = await page.inputValue(size);
        await page.click(".meshPreset button");
        assert.notEqual(await page.inputValue(size), before);
        await page.click(".meshPreset button");
        assert.equal(await page.inputValue(size), before);
        await page.selectOption("#field-growth", "facets");
      }
      if (path === "/evolution") await page.click("#surfacePanel summary");
      await page.click("#viewShape:enabled");
      await page.waitForSelector(".iceDialog .iceInfo b");
      if (path !== "/evolution") {
        const name = await page.innerText("#iceTitle");
        await page.click(".iceDialog [data-ice=right]");
        await page.waitForSelector(".iceDialog .iceInfo b");
        assert.notEqual(await page.innerText("#iceTitle"), name);
      }
      const copy = new URL(await page.locator(".iceActions a").getAttribute("href"), base);
      assert.equal(copy.pathname, "/forms");
      assert(+copy.searchParams.get("r") > 0);
      const target = page.waitForEvent("popup");
      await page.click(".iceActions a");
      const p = await target;
      monitor(p);
      await p.waitForSelector("#share:enabled");
      assert.equal(+(await p.inputValue("#field-r")), +copy.searchParams.get("r"));
      await p.close();
      await page.keyboard.press("Escape");
      await page.waitForSelector(".iceDialog", { state: "detached" });
      console.log("OK · " + path + " · individual sample and editable copy");
    }
    const phone = await browser.newPage({
      hasTouch: true,
      isMobile: true,
      viewport: { width: 360, height: 800 },
    });
    monitor(phone);
    for (const path of ["/forms", "/parcel", "/evolution"]) {
      await phone.goto(new URL(path, base).href);
      if (path === "/forms") {
        await phone.waitForSelector("#share:enabled");
        await phone.tap(".observation .editLink");
      } else {
        await phone.waitForSelector("#report:not([hidden])");
        await phone.tap("#showForm");
      }
      await checkInputs(phone);
      const q = phone.locator(".setting:visible .physicalAsk").first();
      await q.tap();
      await phone.waitForSelector("#physicalHelp:visible");
      const r = await phone.locator("#physicalHelp").boundingBox();
      assert(r.x >= 0 && r.y >= 0 && r.x + r.width <= 360 && r.y + r.height <= 800);
      await q.tap();
      assert(await phone.isHidden("#physicalHelp"));
      assert.equal(await phone.evaluate(() => document.documentElement.scrollWidth), 360);
      console.log("OK · " + path + " · phone and touch hints");
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
