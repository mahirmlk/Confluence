import type { MetadataRoute } from "next";

const SITE_URL =
  process.env.NEXT_PUBLIC_SITE_URL || "https://confluence.website";

// Last genuine content updates. Keep static so builds don't fake freshness.
const UPDATED = new Date("2026-09-17");
const LAB_CATALOG_UPDATED = new Date("2026-12-02");

export default function sitemap(): MetadataRoute.Sitemap {
  return [
    {
      url: SITE_URL,
      lastModified: UPDATED,
      changeFrequency: "weekly",
      priority: 1,
    },
    {
      url: `${SITE_URL}/algorithms`,
      lastModified: UPDATED,
      changeFrequency: "weekly",
      priority: 0.9,
    },
    {
      url: `${SITE_URL}/labs`,
      lastModified: LAB_CATALOG_UPDATED,
      changeFrequency: "monthly",
      priority: 0.9,
    },
    {
      url: `${SITE_URL}/paper-trail`,
      lastModified: LAB_CATALOG_UPDATED,
      changeFrequency: "weekly",
      priority: 0.9,
    },
    ...[
      "attention",
      "resnet",
      "lora",
      "flash-attention",
      "ddpm",
      "dpo",
      "moe",
      "flow-matching",
      "batch-norm",
      "adam",
      "gan",
      "vae",
      "bert",
      "vit",
      "clip",
      "ppo",
    ].map((slug) => ({
      url: `${SITE_URL}/research/${slug}`,
      lastModified: LAB_CATALOG_UPDATED,
      changeFrequency: "monthly" as const,
      priority: 0.8,
    })),
    {
      url: `${SITE_URL}/app`,
      lastModified: UPDATED,
      changeFrequency: "monthly",
      priority: 0.5,
    },
  ];
}
