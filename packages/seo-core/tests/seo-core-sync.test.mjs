import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = ["config.ts"];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/seo", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/seo-core");
  assert.equal(pkg.private, true);
  assert.equal(pkg.exports["./config"], "./src/config.ts");
  assert.match(pkg.scripts.sync, /sync-seo-core/u);
});

test("package sources run standalone (site config + metadata construction)", async () => {
  const seo = await import("../src/config.ts");
  assert.equal(seo.siteConfig.name, "Confluence");
  assert.equal(seo.siteConfig.url, process.env.NEXT_PUBLIC_SITE_URL || "https://confluence.website");
  assert.equal(seo.siteConfig.keywords.length, 18);
  assert.ok(seo.siteConfig.keywords.includes("scikit-learn"));
  assert.equal(seo.siteConfig.links.github, "https://github.com/mahirmlk");

  const home = seo.constructMetadata();
  assert.equal(home.title, "Confluence");
  assert.equal(home.alternates.canonical, seo.siteConfig.url);
  assert.equal(home.robots.index, true);
  assert.equal(home.metadataBase.href, `${seo.siteConfig.url}/`);
  assert.equal(home.openGraph.images[0].url, `${seo.siteConfig.url}/og.png`);
  assert.equal(home.twitter.card, "summary_large_image");

  const labs = seo.constructMetadata({ title: "Labs", path: "/labs", noIndex: true });
  assert.equal(labs.title, "Labs | Confluence");
  assert.equal(labs.alternates.canonical, `${seo.siteConfig.url}/labs`);
  assert.deepEqual(labs.robots, { index: false, follow: false });
  assert.equal(labs.openGraph.url, `${seo.siteConfig.url}/labs`);

  assert.equal(seo.viewport.width, "device-width");
  assert.equal(seo.viewport.initialScale, 1);
  assert.deepEqual(seo.viewport.themeColor, [
    { media: "(prefers-color-scheme: light)", color: "#ffffff" },
    { media: "(prefers-color-scheme: dark)", color: "#0a0a0b" },
  ]);
});
