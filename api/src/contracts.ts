import { z } from "zod";
import { RunListSchema, RunManifestSchema, SyncBatchResultSchema, SyncBatchSchema, WorkspaceExperimentDeleteResultSchema, WorkspaceExperimentListSchema, WorkspaceExperimentUpsertResultSchema, WorkspaceExperimentUpsertSchema, WorkspaceProjectCreateResultSchema, WorkspaceProjectCreateSchema, WorkspaceProjectDeleteResultSchema, WorkspaceProjectDeleteSchema, WorkspaceProjectListSchema, WorkspaceProjectRenameResultSchema, WorkspaceProjectRenameSchema } from "./workspace.js";
import { LAB_MODULES } from "../../packages/module-registry/index.cjs";

export const RequestIdSchema = z.uuid();

export const ApiErrorSchema = z.object({
  error: z.object({
    code: z.string().min(1),
    message: z.string().min(1),
    requestId: RequestIdSchema,
    retryable: z.boolean(),
  }),
});

export const CapabilitiesSchema = z.object({
  apiVersion: z.literal("v1"),
  mode: z.literal("foundation"),
  scientificCompute: z.literal("browser-only"),
  identity: z.enum(["configured", "not-configured"]),
  signInProviders: z.array(z.literal("github")),
  persistence: z.enum(["configured-private-runs", "not-configured"]),
  experimentMetadata: z.enum(["configured-private-metadata", "not-configured"]),
  hostedAI: z.literal("disabled"),
  rateLimiting: z.enum(["configured-approximate", "not-configured"]),
  availableOperations: z.array(z.string()),
});

export const HealthSchema = z.object({ status: z.literal("ok"), requestId: RequestIdSchema });
const ComputeEstimateSchema = z.strictObject({
  kind: z.enum(["analytic", "bounded-local"]),
  basis: z.literal("resourceLimits"),
  status: z.literal("not-measured"),
  wallClockMs: z.null(),
  peakMemoryBytes: z.null(),
});
const LabCapabilitiesSchema = z.strictObject({
  capabilitySchemaVersion: z.number().int().positive(),
  configSchemaVersion: z.number().int().positive(),
  configSchema: z.json().optional(),
  defaultPresetId: z.string().min(1),
  lessonRoute: z.string().min(1),
  engineId: z.string().min(1),
  deviceRequirements: z.array(z.string().min(1)),
  exports: z.array(z.strictObject({ format: z.string().min(1), implemented: z.literal(true) })),
  computeEstimate: ComputeEstimateSchema,
  supportedModes: z.array(z.string().min(1)).min(1),
  inputModalities: z.array(z.string().min(1)),
  schemaVersion: z.number().int().positive().optional(),
  resourceLimits: z.json(),
  presets: z.array(z.string().min(1)).min(1),
  visualArtifacts: z.array(z.string().min(1)),
  evaluators: z.array(z.string().min(1)),
  exportFormats: z.array(z.string()),
  dataRevision: z.string().min(1),
  modelRevision: z.string().min(1),
});
export const ModuleCatalogSchema = z.strictObject({
  modules: z.array(z.strictObject({
    id: z.string().min(1),
    title: z.string().min(1),
    href: z.string().startsWith("/"),
    category: z.string().min(1),
    description: z.string().min(1),
    compute: z.enum(["javascript", "pyodide", "tensorflow-worker", "sandbox"]),
    evidence: z.string().min(1),
    learningLink: z.strictObject({ href: z.string().startsWith("/"), label: z.string().min(1) }).optional(),
    capabilities: LabCapabilitiesSchema,
  })).min(1).max(64),
});
export const MODULE_CATALOG = ModuleCatalogSchema.parse({ modules: LAB_MODULES });

export const SessionSchema = z.discriminatedUnion("status", [
  z.object({ status: z.literal("not-configured"), session: z.null() }),
  z.object({ status: z.literal("signed-out"), session: z.null() }),
  z.object({
    status: z.literal("signed-in"),
    session: z.object({
      user: z.object({ id: z.string().min(1), name: z.string(), email: z.email(), emailVerified: z.boolean(), image: z.string().url().nullable() }),
      expiresAt: z.iso.datetime(),
    }),
  }),
]);
export const AccountDeletionSchema = z.strictObject({
  accountDeleted: z.boolean(), cleanupPending: z.number().int().nonnegative(), syncsInFlight: z.number().int().nonnegative(),
});

export type ApiError = z.infer<typeof ApiErrorSchema>;
export type Capabilities = z.infer<typeof CapabilitiesSchema>;
export type Health = z.infer<typeof HealthSchema>;
export type SessionState = z.infer<typeof SessionSchema>;

export const OPENAPI_DOCUMENT = {
  openapi: "3.1.0",
  info: {
    title: "Confluence Cloud API",
    version: "0.1.0",
    description:
      "Cloud API. Scientific work remains in the browser. Private run sync requires authenticated GitHub identity and D1/R2 bindings; lightweight experiment metadata sync requires authenticated identity and D1. Local guest mode remains available.",
  },
  servers: [{ url: "/v1" }],
  components: {
    schemas: {
      ApiError: z.toJSONSchema(ApiErrorSchema),
      Capabilities: z.toJSONSchema(CapabilitiesSchema),
      Health: z.toJSONSchema(HealthSchema),
      ModuleCatalog: z.toJSONSchema(ModuleCatalogSchema),
      Session: z.toJSONSchema(SessionSchema),
      AccountDeletion: z.toJSONSchema(AccountDeletionSchema),
      SyncBatch: z.toJSONSchema(SyncBatchSchema),
      SyncBatchResult: z.toJSONSchema(SyncBatchResultSchema),
      RunManifest: z.toJSONSchema(RunManifestSchema),
      RunList: z.toJSONSchema(RunListSchema),
      WorkspaceProjects: z.toJSONSchema(WorkspaceProjectListSchema),
      WorkspaceProjectCreate: z.toJSONSchema(WorkspaceProjectCreateSchema),
      WorkspaceProjectCreateResult: z.toJSONSchema(WorkspaceProjectCreateResultSchema),
      WorkspaceProjectRename: z.toJSONSchema(WorkspaceProjectRenameSchema),
      WorkspaceProjectRenameResult: z.toJSONSchema(WorkspaceProjectRenameResultSchema),
      WorkspaceProjectDelete: z.toJSONSchema(WorkspaceProjectDeleteSchema),
      WorkspaceProjectDeleteResult: z.toJSONSchema(WorkspaceProjectDeleteResultSchema),
      WorkspaceExperimentList: z.toJSONSchema(WorkspaceExperimentListSchema),
      WorkspaceExperimentUpsert: z.toJSONSchema(WorkspaceExperimentUpsertSchema),
      WorkspaceExperimentUpsertResult: z.toJSONSchema(WorkspaceExperimentUpsertResultSchema),
      WorkspaceExperimentDeleteResult: z.toJSONSchema(WorkspaceExperimentDeleteResultSchema),
    },
  },
  paths: {
    "/health": {
      get: {
        operationId: "getHealth",
        responses: {
          "200": {
            description: "Worker is responding.",
            content: { "application/json": { schema: { $ref: "#/components/schemas/Health" } } },
          },
          "default": {
            description: "A safe request error.",
            content: { "application/json": { schema: { $ref: "#/components/schemas/ApiError" } } },
          },
        },
      },
    },
    "/capabilities": {
      get: {
        operationId: "getCapabilities",
        responses: {
          "200": {
            description: "Validated enabled/disabled feature capabilities.",
            content: { "application/json": { schema: { $ref: "#/components/schemas/Capabilities" } } },
          },
          "default": {
            description: "A safe request error.",
            content: { "application/json": { schema: { $ref: "#/components/schemas/ApiError" } } },
          },
        },
      },
    },
    "/modules": {
      get: {
        operationId: "getModuleCatalog",
        responses: {
          "200": {
            description: "The public browser-local lab registry, validated against the same contract used by the frontend.",
            content: { "application/json": { schema: { $ref: "#/components/schemas/ModuleCatalog" } } },
          },
          "default": {
            description: "A safe request error.",
            content: { "application/json": { schema: { $ref: "#/components/schemas/ApiError" } } },
          },
        },
      },
    },
    "/openapi.json": {
      get: {
        operationId: "getOpenApiDocument",
        responses: { "200": { description: "This OpenAPI 3.1 document, generated from shared Zod response contracts." } },
      },
    },
    "/session": {
      get: {
        operationId: "getSession",
        responses: {
          "200": {
            description: "Current account session, or a truthful signed-out/not-configured state.",
            content: { "application/json": { schema: { $ref: "#/components/schemas/Session" } } },
          },
        },
      },
    },
    "/auth/sign-in/social": {
      post: { operationId: "beginSocialSignIn", description: "Starts GitHub OAuth. The callback and trusted origin are validated by Better Auth.", responses: { "200": { description: "OAuth redirect URL." } } },
    },
    "/auth/sign-out": {
      post: { operationId: "signOut", responses: { "200": { description: "The current session was cleared." } } },
    },
    "/workspace/sync": {
      post: {
        operationId: "syncPrivateRuns",
        requestBody: { required: true, content: { "application/json": { schema: { $ref: "#/components/schemas/SyncBatch" } } } },
        responses: {
          "201": { description: "New immutable run snapshots stored in private R2." },
          "200": { description: "The batch was already synchronized." },
          "409": { description: "Run identity or parent lineage conflicts with existing cloud state." },
        },
      },
    },
    "/workspace/projects": {
      get: { operationId: "listPrivateProjects", responses: {
        "200": { description: "Authenticated user's private workspace project list.", content: { "application/json": { schema: { $ref: "#/components/schemas/WorkspaceProjects" } } } },
        default: { description: "A safe API error.", content: { "application/json": { schema: { $ref: "#/components/schemas/ApiError" } } } },
      } },
      post: {
        operationId: "createPrivateProject",
        requestBody: { required: true, content: { "application/json": { schema: { $ref: "#/components/schemas/WorkspaceProjectCreate" } } } },
        responses: {
          "201": { description: "Private project created.", content: { "application/json": { schema: { $ref: "#/components/schemas/WorkspaceProjectCreateResult" } } } },
          "200": { description: "An identical retried create request was accepted.", content: { "application/json": { schema: { $ref: "#/components/schemas/WorkspaceProjectCreateResult" } } } },
          "409": { description: "Project quota or project ID conflict.", content: { "application/json": { schema: { $ref: "#/components/schemas/ApiError" } } } },
          default: { description: "A safe API error.", content: { "application/json": { schema: { $ref: "#/components/schemas/ApiError" } } } },
        },
      },
    },
    "/workspace/projects/{projectId}": {
      parameters: [{ name: "projectId", in: "path", required: true, schema: { type: "string", format: "uuid" } }],
      patch: {
        operationId: "renamePrivateProject",
        requestBody: { required: true, content: { "application/json": { schema: { $ref: "#/components/schemas/WorkspaceProjectRename" } } } },
        responses: {
          "200": { description: "Project renamed and revision incremented.", content: { "application/json": { schema: { $ref: "#/components/schemas/WorkspaceProjectRenameResult" } } } },
          "409": { description: "The expected project revision is stale or the project contains runs.", content: { "application/json": { schema: { $ref: "#/components/schemas/ApiError" } } } },
          default: { description: "A safe API error.", content: { "application/json": { schema: { $ref: "#/components/schemas/ApiError" } } } },
        },
      },
      delete: {
        operationId: "deletePrivateProject",
        parameters: [{ name: "expectedRevision", in: "query", required: true, schema: { type: "integer", minimum: 1 } }],
        responses: {
          "200": { description: "Empty project soft-deleted and revision incremented.", content: { "application/json": { schema: { $ref: "#/components/schemas/WorkspaceProjectDeleteResult" } } } },
          "409": { description: "The expected project revision is stale or the project contains runs.", content: { "application/json": { schema: { $ref: "#/components/schemas/ApiError" } } } },
          default: { description: "A safe API error.", content: { "application/json": { schema: { $ref: "#/components/schemas/ApiError" } } } },
        },
      },
    },
    "/workspace/experiments": {
      get: {
        operationId: "listPrivateExperiments",
        parameters: [
          { name: "projectId", in: "query", required: true, schema: { anyOf: [{ type: "string", enum: ["default"] }, { type: "string", format: "uuid" }] } },
          { name: "limit", in: "query", schema: { type: "integer", minimum: 1, maximum: 50, default: 50 } },
          { name: "cursor", in: "query", schema: { type: "string" } },
        ],
        responses: {
          "200": { description: "A paginated list of the authenticated user's experiment metadata, including tombstones.", content: { "application/json": { schema: { $ref: "#/components/schemas/WorkspaceExperimentList" } } } },
          default: { description: "A safe API error.", content: { "application/json": { schema: { $ref: "#/components/schemas/ApiError" } } } },
        },
      },
    },
    "/workspace/experiments/{experimentId}": {
      parameters: [{ name: "experimentId", in: "path", required: true, schema: { type: "string", format: "uuid" } }],
      put: {
        operationId: "upsertPrivateExperimentMetadata",
        requestBody: { required: true, content: { "application/json": { schema: { $ref: "#/components/schemas/WorkspaceExperimentUpsert" } } } },
        responses: {
          "201": { description: "New metadata record created.", content: { "application/json": { schema: { $ref: "#/components/schemas/WorkspaceExperimentUpsertResult" } } } },
          "200": { description: "Metadata updated or identical idempotent retry accepted.", content: { "application/json": { schema: { $ref: "#/components/schemas/WorkspaceExperimentUpsertResult" } } } },
          "409": { description: "Revision, title, project, baseline, or branch reference conflicts with current cloud metadata.", content: { "application/json": { schema: { $ref: "#/components/schemas/ApiError" } } } },
          default: { description: "A safe API error.", content: { "application/json": { schema: { $ref: "#/components/schemas/ApiError" } } } },
        },
      },
      delete: {
        operationId: "deletePrivateExperimentMetadata",
        parameters: [{ name: "expectedRevision", in: "query", required: true, schema: { type: "integer", minimum: 1 } }],
        responses: {
          "200": { description: "Experiment metadata soft-deleted with a revisioned tombstone.", content: { "application/json": { schema: { $ref: "#/components/schemas/WorkspaceExperimentDeleteResult" } } } },
          "409": { description: "The revision is stale or active branch experiments remain.", content: { "application/json": { schema: { $ref: "#/components/schemas/ApiError" } } } },
          default: { description: "A safe API error.", content: { "application/json": { schema: { $ref: "#/components/schemas/ApiError" } } } },
        },
      },
    },
    "/workspace/runs": {
      get: {
        operationId: "listPrivateRuns",
        parameters: [
          { name: "projectId", in: "query", schema: { type: "string" } },
          { name: "limit", in: "query", schema: { type: "integer", minimum: 1, maximum: 25, default: 25 } },
          { name: "cursor", in: "query", schema: { type: "string" } },
        ],
        responses: { "200": { description: "A paginated list of the authenticated user's private run manifests.", content: { "application/json": { schema: { $ref: "#/components/schemas/RunList" } } } } },
      },
    },
    "/workspace/runs/{runId}": {
      parameters: [{ name: "runId", in: "path", required: true, schema: { type: "string", format: "uuid" } }],
      get: { operationId: "getPrivateRun", responses: { "200": { description: "An owner-authorized run snapshot." }, "404": { description: "No accessible run exists." } } },
      delete: { operationId: "deletePrivateRun", responses: { "200": { description: "The run is inaccessible immediately and private object deletion is confirmed or retryable." } } },
    },
    "/account": {
      delete: {
        operationId: "deletePrivateAccount",
        description: "Locks new sync writes, waits for live sync leases, deletes the authenticated user's private run objects when run storage is configured, then removes the Better Auth account and cascaded workspace metadata. D1-only accounts are deleted directly when no live run objects remain; if run objects remain while R2 is unavailable, deletion fails safely until storage is restored.",
        responses: {
          "200": { description: "Private objects and account metadata were deleted.", content: { "application/json": { schema: { $ref: "#/components/schemas/AccountDeletion" } } } },
          "202": { description: "Private object cleanup remains; retry account deletion to continue.", content: { "application/json": { schema: { $ref: "#/components/schemas/AccountDeletion" } } } },
        },
      },
    },
  },
} as const;
