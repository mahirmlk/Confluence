import { defineConfig } from "drizzle-kit";

export default defineConfig({
  dialect: "sqlite",
  schema: "./src/db/schema.ts",
  // Keep generated artifacts separate from Wrangler migrations until the
  // checked-in SQL baseline has been adopted into Drizzle's journal.
  out: "./drizzle",
});
