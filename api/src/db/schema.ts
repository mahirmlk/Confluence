import { desc, sql } from "drizzle-orm";
import {
  check,
  foreignKey,
  index,
  integer,
  primaryKey,
  sqliteTable,
  text,
  uniqueIndex,
} from "drizzle-orm/sqlite-core";

// Keep this schema aligned with the Wrangler-owned SQL migration baseline.
// Triggers remain in SQL because Drizzle does not model their quota and
// account-deletion invariants.
export const user = sqliteTable("user", {
  id: text("id").primaryKey().notNull(),
  name: text("name").notNull(),
  email: text("email").notNull(),
  emailVerified: integer("emailVerified", { mode: "boolean" }).notNull().default(false),
  image: text("image"),
  createdAt: integer("createdAt").notNull(),
  updatedAt: integer("updatedAt").notNull(),
}, (table) => [uniqueIndex("user_email_uq").on(table.email)]);

export const session = sqliteTable("session", {
  id: text("id").primaryKey().notNull(),
  expiresAt: integer("expiresAt").notNull(),
  token: text("token").notNull(),
  createdAt: integer("createdAt").notNull(),
  updatedAt: integer("updatedAt").notNull(),
  ipAddress: text("ipAddress"),
  userAgent: text("userAgent"),
  userId: text("userId").notNull().references(() => user.id, { onDelete: "cascade" }),
}, (table) => [
  uniqueIndex("session_token_uq").on(table.token),
  index("session_userId_idx").on(table.userId),
]);

export const account = sqliteTable("account", {
  id: text("id").primaryKey().notNull(),
  accountId: text("accountId").notNull(),
  providerId: text("providerId").notNull(),
  userId: text("userId").notNull().references(() => user.id, { onDelete: "cascade" }),
  accessToken: text("accessToken"),
  refreshToken: text("refreshToken"),
  idToken: text("idToken"),
  accessTokenExpiresAt: integer("accessTokenExpiresAt"),
  refreshTokenExpiresAt: integer("refreshTokenExpiresAt"),
  scope: text("scope"),
  password: text("password"),
  createdAt: integer("createdAt").notNull(),
  updatedAt: integer("updatedAt").notNull(),
}, (table) => [
  index("account_userId_idx").on(table.userId),
  uniqueIndex("account_provider_account_uq").on(table.providerId, table.accountId),
]);

export const verification = sqliteTable("verification", {
  id: text("id").primaryKey().notNull(),
  identifier: text("identifier").notNull(),
  value: text("value").notNull(),
  expiresAt: integer("expiresAt").notNull(),
  createdAt: integer("createdAt").notNull(),
  updatedAt: integer("updatedAt").notNull(),
}, (table) => [index("verification_identifier_idx").on(table.identifier)]);

export const workspaceProjects = sqliteTable("workspace_projects", {
  ownerId: text("ownerId").notNull().references(() => user.id, { onDelete: "cascade" }),
  id: text("id").notNull(),
  name: text("name").notNull(),
  revision: integer("revision").notNull().default(1),
  createdAt: integer("createdAt").notNull(),
  updatedAt: integer("updatedAt").notNull(),
  deletedAt: integer("deletedAt"),
}, (table) => [
  primaryKey({ columns: [table.ownerId, table.id] }),
  index("workspace_projects_owner_updated_idx").on(table.ownerId, desc(table.updatedAt)),
  check("workspace_projects_revision_positive", sql`${table.revision} > 0`),
]);

export const workspaceAccountState = sqliteTable("workspace_account_state", {
  ownerId: text("ownerId").primaryKey().notNull().references(() => user.id, { onDelete: "cascade" }),
  status: text("status", { enum: ["active", "deleting"] }).notNull(),
  updatedAt: integer("updatedAt").notNull(),
}, (table) => [check("workspace_account_state_status_valid", sql`${table.status} IN ('active', 'deleting')`)]);

export const workspaceSyncLeases = sqliteTable("workspace_sync_leases", {
  ownerId: text("ownerId").notNull().references(() => user.id, { onDelete: "cascade" }),
  leaseId: text("leaseId").notNull(),
  expiresAt: integer("expiresAt").notNull(),
  createdAt: integer("createdAt").notNull(),
}, (table) => [
  primaryKey({ columns: [table.ownerId, table.leaseId] }),
  index("workspace_sync_leases_owner_expiry_idx").on(table.ownerId, table.expiresAt),
]);

export const workspaceRuns = sqliteTable("workspace_runs", {
  ownerId: text("ownerId").notNull().references(() => user.id, { onDelete: "cascade" }),
  id: text("id").notNull(),
  projectId: text("projectId").notNull(),
  parentRunId: text("parentRunId"),
  title: text("title").notNull(),
  schemaVersion: integer("schemaVersion").notNull(),
  payloadSha256: text("payloadSha256").notNull(),
  payloadBytes: integer("payloadBytes").notNull(),
  objectKey: text("objectKey").notNull(),
  status: text("status", { enum: ["pending", "ready", "deleting", "deleted"] }).notNull(),
  createdAt: integer("createdAt").notNull(),
  syncedAt: integer("syncedAt").notNull(),
  deletedAt: integer("deletedAt"),
}, (table) => [
  primaryKey({ columns: [table.ownerId, table.id] }),
  foreignKey({ columns: [table.ownerId, table.projectId], foreignColumns: [workspaceProjects.ownerId, workspaceProjects.id] }),
  foreignKey({ columns: [table.ownerId, table.parentRunId], foreignColumns: [table.ownerId, table.id] }),
  index("workspace_runs_owner_created_idx").on(table.ownerId, desc(table.createdAt)),
  index("workspace_runs_owner_project_idx").on(table.ownerId, table.projectId, desc(table.createdAt)),
  check("workspace_runs_schema_version_supported", sql`${table.schemaVersion} = 1`),
  check("workspace_runs_payload_hash_length", sql`length(${table.payloadSha256}) = 64`),
  check("workspace_runs_payload_size_bounds", sql`${table.payloadBytes} > 0 AND ${table.payloadBytes} <= 2097152`),
  check("workspace_runs_status_valid", sql`${table.status} IN ('pending', 'ready', 'deleting', 'deleted')`),
]);

export const workspaceExperiments = sqliteTable("workspace_experiments", {
  ownerId: text("ownerId").notNull().references(() => user.id, { onDelete: "cascade" }),
  id: text("id").notNull(),
  projectId: text("projectId").notNull(),
  moduleId: text("moduleId").notNull(),
  title: text("title").notNull(),
  notes: text("notes").notNull().default(""),
  tagsJson: text("tagsJson").notNull().default("[]"),
  baselineRunId: text("baselineRunId"),
  parentExperimentId: text("parentExperimentId"),
  revision: integer("revision").notNull().default(1),
  createdAt: integer("createdAt").notNull(),
  updatedAt: integer("updatedAt").notNull(),
  deletedAt: integer("deletedAt"),
}, (table) => [
  primaryKey({ columns: [table.ownerId, table.id] }),
  foreignKey({ columns: [table.ownerId, table.projectId], foreignColumns: [workspaceProjects.ownerId, workspaceProjects.id] }),
  foreignKey({ columns: [table.ownerId, table.baselineRunId], foreignColumns: [workspaceRuns.ownerId, workspaceRuns.id] }),
  foreignKey({ columns: [table.ownerId, table.parentExperimentId], foreignColumns: [table.ownerId, table.id] }),
  index("workspace_experiments_owner_project_updated_idx").on(table.ownerId, table.projectId, desc(table.updatedAt)),
  uniqueIndex("workspace_experiments_project_title_uq").on(table.ownerId, table.projectId, sql`lower(${table.title})`).where(sql`${table.deletedAt} IS NULL`),
  check("workspace_experiments_revision_positive", sql`${table.revision} > 0`),
  check("workspace_experiments_notes_bounds", sql`length(${table.notes}) <= 2000`),
  check("workspace_experiments_tags_json", sql`json_valid(${table.tagsJson})`),
]);

export const authSchema = { user, session, account, verification };
export const workspaceSchema = {
  workspaceProjects,
  workspaceAccountState,
  workspaceSyncLeases,
  workspaceRuns,
  workspaceExperiments,
};
