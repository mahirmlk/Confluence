import assert from "node:assert/strict";
import test from "node:test";
import { generateLocalAssistantResponse } from "../node_modules/@confluence/education-core/src/assistant-templates.mjs";

const context = { algorithm: "svc", dataset: "moons" };

test("local assistant templates mirror the backend branches", () => {
  assert.match(generateLocalAssistantResponse("Is this overfitting?", context), /including noise/u);
  assert.match(generateLocalAssistantResponse("am I UNDERFIT?", context), /too simple/u);
  assert.match(generateLocalAssistantResponse("why is svc better here?", context), /For 'moons'/u);
  assert.match(generateLocalAssistantResponse("why is svc worse?", context), /Algorithm Race/u);
  assert.match(generateLocalAssistantResponse("explain the decision boundary", context), /surface that separates classes/u);
  assert.match(generateLocalAssistantResponse("what does accuracy mean?", context), /correct predictions \/ total predictions/u);
  assert.match(generateLocalAssistantResponse("which hyperparameter matters?", context), /max_depth/u);
  assert.match(generateLocalAssistantResponse("hello there", context), /\(svc on moons\)/u);
  assert.match(generateLocalAssistantResponse("hello"), /\( on \)/u);
});
