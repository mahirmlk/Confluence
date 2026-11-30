import csvStudio from "@/lib/datasets/csv-studio.cjs";

type CsvProfileRequest = { request_id: number; bytes: ArrayBuffer };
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
    if (!Number.isInteger(request_id) || !(bytes instanceof ArrayBuffer)) throw new Error("The local profile worker received an invalid request.");
    if (bytes.byteLength === 0) throw new Error("The selected CSV is empty.");
    if (bytes.byteLength > MAX_FILE_BYTES) throw new Error("CSV exceeds the 10 MiB file limit.");
    if (!workerScope.crypto?.subtle) throw new Error("Web Crypto is unavailable; use a secure browser context so the file SHA-256 can be computed locally.");
    const decoded = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    const parsed = csvStudio.parseCsvText(decoded, { maxRows: 10000, maxColumns: 50, maxCellLength: 1024 * 1024 });
    const digest = await workerScope.crypto.subtle.digest("SHA-256", bytes);
    const sha256 = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
    workerScope.postMessage({ request_id, ok: true, file_size: bytes.byteLength, sha256, parsed });
  } catch (cause) {
    workerScope.postMessage({ request_id, ok: false, error: cause instanceof Error ? cause.message : "The selected CSV could not be profiled." });
  }
};
