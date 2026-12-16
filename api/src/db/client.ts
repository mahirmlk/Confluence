import { drizzle, type AnyD1Database } from "drizzle-orm/d1";
import type { D1Binding } from "../auth.js";
import { authSchema, workspaceSchema } from "./schema.js";

const schema = { ...authSchema, ...workspaceSchema };

/**
 * The app's narrow D1 interface keeps auth and sync tests independent of the
 * full Workers runtime surface. Wrangler supplies the complete D1 binding in
 * production; this is the single adapter boundary used by typed reads.
 */
export function workspaceDb(binding: D1Binding) {
  return drizzle(binding as unknown as AnyD1Database, { schema });
}
