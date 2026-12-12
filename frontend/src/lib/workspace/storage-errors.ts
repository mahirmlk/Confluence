/** A recoverable, user-facing failure from the browser's local workspace store. */
export class GuestStorageError extends Error {
  readonly cause: unknown;
  readonly storageErrorName: string;
  readonly storageErrorMessage: string;

  constructor(message: string, cause: unknown) {
    super(message);
    this.name = "GuestStorageError";
    this.cause = cause;
    this.storageErrorName = errorName(cause);
    this.storageErrorMessage = errorMessage(cause);
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

function errorName(value: unknown): string {
  return value && typeof value === "object" && "name" in value && typeof value.name === "string"
    ? value.name
    : "UnknownError";
}

function errorMessage(value: unknown): string {
  return value && typeof value === "object" && "message" in value && typeof value.message === "string"
    ? value.message
    : String(value);
}

/**
 * Preserve ordinary validation/storage errors. Translate browser quota and
 * aborted write failures into clear next steps without evicting user data.
 */
export function actionableGuestStorageError(error: unknown, operation: string): Error {
  const name = errorName(error);
  if (name !== "QuotaExceededError" && name !== "AbortError") {
    if (error instanceof Error) return error;
    const wrapped = new Error(operation) as Error & { cause?: unknown };
    wrapped.cause = error;
    return wrapped;
  }

  const recovery = name === "QuotaExceededError"
    ? "Browser storage is full. Export important runs or artifacts, clear unneeded local workspace data, then retry."
    : "The browser canceled this local storage change before it completed. Export important work if you need a backup, check browser storage, then retry.";
  const detail = errorMessage(error);
  const detailSuffix = detail && detail !== name ? ` Browser detail: ${detail}` : "";
  return new GuestStorageError(
    `${operation} ${recovery} Confluence did not automatically remove saved runs or artifacts.${detailSuffix}`,
    error,
  );
}

/** Transaction aborts without an exposed error still get actionable guidance. */
export function actionableGuestTransactionError(primaryFailure: unknown, transactionError: unknown, operation: string): Error {
  if (primaryFailure !== null && primaryFailure !== undefined) {
    return actionableGuestStorageError(primaryFailure, operation);
  }
  const cause = transactionError ?? Object.assign(new Error("IndexedDB transaction aborted before commit."), { name: "AbortError" });
  return actionableGuestStorageError(cause, operation);
}
