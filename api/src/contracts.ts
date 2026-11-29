import { z } from "zod";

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
  identity: z.literal("not-configured"),
  persistence: z.literal("not-configured"),
  hostedAI: z.literal("disabled"),
  rateLimiting: z.enum(["configured-approximate", "not-configured"]),
  availableOperations: z.array(z.string()),
});

export const HealthSchema = z.object({ status: z.literal("ok"), requestId: RequestIdSchema });

export type ApiError = z.infer<typeof ApiErrorSchema>;
export type Capabilities = z.infer<typeof CapabilitiesSchema>;
export type Health = z.infer<typeof HealthSchema>;

export const OPENAPI_DOCUMENT = {
  openapi: "3.1.0",
  info: {
    title: "Confluence Cloud API",
    version: "0.1.0",
    description:
      "Minimal, stateless API foundation. Scientific work and user data remain in the browser; persistence and identity are not configured.",
  },
  servers: [{ url: "/v1" }],
  components: {
    schemas: {
      ApiError: z.toJSONSchema(ApiErrorSchema),
      Capabilities: z.toJSONSchema(CapabilitiesSchema),
      Health: z.toJSONSchema(HealthSchema),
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
    "/openapi.json": {
      get: {
        operationId: "getOpenApiDocument",
        responses: { "200": { description: "This OpenAPI 3.1 document, generated from shared Zod response contracts." } },
      },
    },
  },
} as const;
