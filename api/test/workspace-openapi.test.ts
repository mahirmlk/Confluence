import assert from "node:assert/strict";
import test from "node:test";
import { app } from "../src/index.js";

test("Hono OpenAPI exposes concrete create, rename and delete project responses", async () => {
  const response = await app.request("https://api.example/v1/openapi.json", undefined, { ALLOWED_ORIGINS: "https://confluence.example" });
  assert.equal(response.status, 200);
  const document = await response.json() as {
    paths: Record<string, Record<string, { responses: Record<string, { content?: { "application/json"?: { schema?: { $ref?: string } } } }> }>>;
    components: { schemas: Record<string, unknown> };
  };
  const projectPaths = document.paths["/workspace/projects"];
  const projectItemPath = document.paths["/workspace/projects/{projectId}"];
  assert.equal(projectPaths.get.responses["200"].content?.["application/json"]?.schema?.$ref, "#/components/schemas/WorkspaceProjects");
  for (const status of ["200", "201"]) {
    assert.equal(projectPaths.post.responses[status].content?.["application/json"]?.schema?.$ref, "#/components/schemas/WorkspaceProjectCreateResult");
  }
  assert.equal(projectItemPath.patch.responses["200"].content?.["application/json"]?.schema?.$ref, "#/components/schemas/WorkspaceProjectRenameResult");
  assert.equal(projectItemPath.delete.responses["200"].content?.["application/json"]?.schema?.$ref, "#/components/schemas/WorkspaceProjectDeleteResult");
  for (const operation of [projectPaths.get, projectPaths.post, projectItemPath.patch, projectItemPath.delete]) {
    assert.equal(operation.responses.default.content?.["application/json"]?.schema?.$ref, "#/components/schemas/ApiError");
  }
  assert.ok(document.components.schemas.WorkspaceProjectCreateResult);
  assert.ok(document.components.schemas.WorkspaceProjectRenameResult);
  assert.ok(document.components.schemas.WorkspaceProjectDeleteResult);
});

test("OpenAPI describes explicit default-project registration and experiment selection", async () => {
  const response = await app.request("https://api.example/v1/openapi.json", undefined, { ALLOWED_ORIGINS: "https://confluence.example" });
  assert.equal(response.status, 200);
  const document = await response.json() as {
    paths: Record<string, Record<string, { parameters?: Array<{ name?: string; schema?: unknown }> }>>;
    components: { schemas: Record<string, unknown> };
  };
  const projectCreate = document.components.schemas.WorkspaceProjectCreate;
  const experiments = document.paths["/workspace/experiments"];
  assert.match(JSON.stringify(projectCreate), /default/u);
  assert.match(JSON.stringify(projectCreate), /My experiments/u);
  assert.match(JSON.stringify(document.components.schemas.WorkspaceExperimentUpsert), /default/u);
  const projectId = experiments.get.parameters?.find((parameter) => parameter.name === "projectId");
  assert.ok(projectId);
  assert.match(JSON.stringify(projectId.schema), /default/u);
});
