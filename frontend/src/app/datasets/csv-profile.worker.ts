import csvStudio from "@confluence/datasets-core/csv-studio";

type CsvProfileRequest = { request_id: number; bytes: ArrayBuffer; file_type: "csv" | "tsv" | "txt" | "json" };
type CsvProfileResponse =
  | { request_id: number; ok: true; file_size: number; sha256: string; parsed: ReturnType<typeof csvStudio.parseCsvText> }
  | { request_id: number; ok: false; error: string };
type WorkerScope = {
  onmessage: ((event: MessageEvent<CsvProfileRequest>) => void) | null;
  postMessage: (message: CsvProfileResponse) => void;
  crypto: Crypto;
};

const workerScope = globalThis as unknown as WorkerScope;
const MAX_FILE_BYTES = 10 * 1024 * 1024;

workerScope.onmessage = async (event) => {
  const { request_id, bytes } = event.data;
  try {
    if (!Number.isInteger(request_id) || !(bytes instanceof ArrayBuffer) || !["csv", "tsv", "txt", "json"].includes(event.data.file_type)) throw new Error("The local profile worker received an invalid request.");
    if (bytes.byteLength === 0) throw new Error("The selected dataset is empty.");
    if (bytes.byteLength > MAX_FILE_BYTES) throw new Error("Dataset exceeds the 10 MiB file limit.");
    if (!workerScope.crypto?.subtle) throw new Error("Web Crypto is unavailable; use a secure browser context so the file SHA-256 can be computed locally.");
    const decoded = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    const limits = { maxRows: 10000, maxColumns: 50, maxCellLength: 1024 * 1024 };
    const parsed = event.data.file_type === "csv"
      ? csvStudio.parseCsvText(decoded, limits)
      : event.data.file_type === "tsv"
        ? csvStudio.parseTabSeparatedText(decoded, limits)
        : event.data.file_type === "txt"
          ? csvStudio.parseTextTable(decoded, limits)
          : csvStudio.parseJsonTable(decoded, limits);
    const digest = await workerScope.crypto.subtle.digest("SHA-256", bytes);
    const sha256 = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
    workerScope.postMessage({ request_id, ok: true, file_size: bytes.byteLength, sha256, parsed });
  } catch (cause) {
    workerScope.postMessage({ request_id, ok: false, error: cause instanceof Error ? cause.message : "The selected dataset could not be profiled." });
  }
};

