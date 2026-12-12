import { writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { OPENAPI_DOCUMENT } from "../src/contracts.js";

const schemas = OPENAPI_DOCUMENT.components.schemas as Record<string, unknown>;
const paths = OPENAPI_DOCUMENT.paths as Record<string, unknown>;
const workspaceSchemaNames = [
  "ApiError",
  "WorkspaceProjects",
  "WorkspaceProjectCreate",
  "WorkspaceProjectCreateResult",
  "WorkspaceProjectRename",
  "WorkspaceProjectRenameResult",
  "WorkspaceProjectDelete",
  "WorkspaceProjectDeleteResult",
];
const workspacePathNames = ["/workspace/projects", "/workspace/projects/{projectId}"];
const cloudTypeDocument = {
  openapi: OPENAPI_DOCUMENT.openapi,
  info: OPENAPI_DOCUMENT.info,
  servers: OPENAPI_DOCUMENT.servers,
  components: { schemas: Object.fromEntries(workspaceSchemaNames.map((name) => [name, schemas[name]])) },
  paths: Object.fromEntries(workspacePathNames.map((name) => [name, paths[name]])),
};
const outputPath = resolve(process.cwd(), "cloud-openapi.generated.json");
await writeFile(outputPath, `${JSON.stringify(cloudTypeDocument, null, 2)}\n`, "utf8");
process.stdout.write(`${outputPath}\n`);
