import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { actionableGuestStorageError, actionableGuestTransactionError, GuestStorageError } from "@confluence/storage-core/storage-errors";

const guestRunsSource = readFileSync(new URL("../../../packages/storage-core/src/guest-runs.ts", import.meta.url), "utf8");

test("IndexedDB quota failures include export, clear, and retry guidance with browser details", () => {
  const cause = Object.assign(new Error("Origin storage limit reached"), { name: "QuotaExceededError" });
  const translated = actionableGuestStorageError(cause, "Could not save the guest run.");

  assert.ok(translated instanceof GuestStorageError);
  assert.match(translated.message, /Export important runs or artifacts, clear unneeded local workspace data, then retry/u);
  assert.match(translated.message, /did not automatically remove saved runs or artifacts/u);
  assert.match(translated.message, /Origin storage limit reached/u);
  assert.equal(translated.cause, cause);
  assert.equal(translated.storageErrorName, "QuotaExceededError");
  assert.equal(translated.storageErrorMessage, "Origin storage limit reached");
});

test("transaction aborts explain that the local write was not completed and preserve the cause", () => {
  const cause = Object.assign(new Error("The transaction was aborted"), { name: "AbortError" });
  const translated = actionableGuestStorageError(cause, "Could not save the guest draft.");

  assert.ok(translated instanceof GuestStorageError);
  assert.match(translated.message, /canceled this local storage change before it completed/u);
  assert.match(translated.message, /check browser storage, then retry/u);
  assert.equal(translated.cause, cause);
  assert.equal(translated.storageErrorName, "AbortError");
});

test("transaction aborts with no browser error still receive recovery guidance", () => {
  const translated = actionableGuestTransactionError(null, null, "Could not save the guest artifact.");

  assert.ok(translated instanceof GuestStorageError);
  assert.equal(translated.storageErrorName, "AbortError");
  assert.match(translated.message, /Export important work if you need a backup/u);
  assert.match(translated.message, /IndexedDB transaction aborted before commit/u);
});

test("explicit budget and validation failures pass through unchanged", () => {
  const budgetFailure = new Error("Guest history reached its 10 MB storage budget.");
  const validationFailure = new Error("This immutable lab run ID already exists with different contents.");

  assert.equal(actionableGuestStorageError(budgetFailure, "Could not save the guest run."), budgetFailure);
  assert.equal(actionableGuestStorageError(validationFailure, "Could not save the guest artifact."), validationFailure);
});

test("guest workspace IndexedDB rejection boundaries translate failures without eviction", () => {
  assert.match(guestRunsSource, /request\.onerror = \(\) => fail\(actionableGuestStorageError\(request\.error/u);
  assert.match(guestRunsSource, /tx\.onabort = \(\) => \{ db\.close\(\); reject\(actionableGuestTransactionError\(/u);
  assert.match(guestRunsSource, /tx\.onerror = \(\) => \{ db\.close\(\); reject\(actionableGuestTransactionError\(/u);
  assert.doesNotMatch(guestRunsSource, /QuotaExceededError[\s\S]{0,160}(?:delete|evict|clear)\(/u);
});

test("a late IndexedDB open after a blocked upgrade closes its connection", () => {
  assert.match(guestRunsSource, /let settled = false;[\s\S]{0,220}const fail = \(error: unknown\) => \{[\s\S]{0,100}if \(settled\) return;[\s\S]{0,80}settled = true;[\s\S]{0,80}reject\(error\);/u);
  assert.match(guestRunsSource, /request\.onblocked = \(\) => fail\(new Error\("Guest storage is open in another tab/u);
  assert.match(guestRunsSource, /request\.onsuccess = \(\) => \{\s*const db = request\.result;\s*if \(settled\) \{\s*db\.close\(\);\s*return;/u);
  assert.match(guestRunsSource, /request\.onupgradeneeded = \(\) => \{\s*if \(settled\) \{\s*request\.transaction\?\.abort\(\);\s*return;/u);
});
