// Test-only loader: retain the repository's Node 20 runtime and compiler.
import { register } from "node:module";

register("./typescript-test-loader.mjs", import.meta.url);
