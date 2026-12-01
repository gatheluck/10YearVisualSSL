const assert = require("node:assert/strict");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

const siteName = "Vision Model Baselines";
const paperTitle = "Revisiting Vision Model Baselines in the Deep Learning Era";
const home = process.env.BOARD_HOME || pathToFileURL(path.resolve(__dirname, "../paper-site/index.html")).href;

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH });
  try {
    for (const width of [320, 390, 768, 1280]) {
      const page = await browser.newPage({
        viewport: { width, height: 850 },
        hasTouch: width < 600,
        isMobile: width < 600,
        reducedMotion: "reduce",
      });
      try {
        for (const [file, label] of [["index.html", "Overview"], ["leaderboard.html", "Leaderboard"]]) {
          await page.goto(new URL(file, home).href);
          const brand = page.getByRole("banner").getByRole("link", { name: siteName, exact: true });
          assert.equal(await brand.count(), 1, file + " header provides the full site name");
          assert.equal(await brand.innerText(), siteName, file + " header displays the full site name");
          assert.equal(await page.title(), label + " · " + siteName);
          const footerName = page.getByRole("contentinfo").getByText(siteName, { exact: true });
          assert.ok(await footerName.isVisible(), file + " footer displays the full site name");
          const brandBox = await brand.boundingBox();
          const navBox = await page.getByRole("navigation", { name: "Primary" }).boundingBox();
          assert.ok(brandBox && navBox && brandBox.x >= 0 && brandBox.x + brandBox.width <= navBox.x);
          assert.ok(navBox.x + navBox.width <= width, file + " navigation fits at " + width + "px");
        }
        const brand = page.getByRole("banner").getByRole("link", { name: siteName, exact: true });
        if (width < 600) {
          await brand.tap();
        } else {
          await brand.focus();
          await page.keyboard.press("Enter");
        }
        await page.waitForURL(new URL("index.html", home).href);
        assert.equal(await page.getByRole("heading", { name: paperTitle, exact: true }).count(), 1);
        const citation = await page.locator("#citation pre").innerText();
        assert.match(citation, /@unpublished\{kataoka2026revisiting,/);
        assert.ok(citation.includes("title  = {" + paperTitle + "}"));
      } finally {
        await page.close();
      }
    }

    const noScript = await browser.newPage({ javaScriptEnabled: false });
    try {
      for (const [file, label] of [
        ["control.html", "Leaderboard"],
        ["extended.html", "Leaderboard"],
        ["history.html", "Leaderboard"],
        ["paper.html", "Overview"],
      ]) {
        await noScript.goto(new URL(file, home).href);
        assert.equal(await noScript.title(), label + " · " + siteName, file + " fallback title");
      }
    } finally {
      await noScript.close();
    }
    console.log("Site brand, titles, footers, navigation and citation passed at 320, 390, 768 and 1280px.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
