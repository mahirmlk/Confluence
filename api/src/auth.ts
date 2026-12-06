import { betterAuth } from "better-auth";

export interface D1PreparedStatement {
  bind(...values: unknown[]): D1PreparedStatement;
  all<T = Record<string, unknown>>(): Promise<{ results: T[]; meta: { changes: number; last_row_id: number } }>;
  first<T = Record<string, unknown>>(): Promise<T | null>;
  run<T = Record<string, unknown>>(): Promise<{ success: boolean; results?: T[]; meta: { changes: number; last_row_id: number } }>;
}

export interface D1Binding {
  prepare(query: string): D1PreparedStatement;
  batch<T = unknown>(statements: D1PreparedStatement[]): Promise<Array<{ results: T[]; meta: { changes: number; last_row_id: number } }>>;
  exec(query: string): Promise<unknown>;
}

export interface AuthEnvironment {
  DB?: D1Binding;
  WORKSPACE_RUNS?: {
    put(key: string, value: ArrayBuffer | ArrayBufferView | string, options?: { httpMetadata?: { contentType?: string; cacheControl?: string }; customMetadata?: Record<string, string> }): Promise<unknown>;
    get(key: string): Promise<{ text(): Promise<string>; httpMetadata?: { contentType?: string }; customMetadata?: Record<string, string> } | null>;
    delete(key: string): Promise<void>;
  };
  BETTER_AUTH_SECRET?: string;
  AUTH_BASE_URL?: string;
  GITHUB_CLIENT_ID?: string;
  GITHUB_CLIENT_SECRET?: string;
  ALLOWED_ORIGINS?: string;
}

function allowedOrigins(env: AuthEnvironment): string[] {
  return (env.ALLOWED_ORIGINS ?? "").split(",").map((origin) => origin.trim()).filter((origin) => {
    if (!origin || origin.includes("*") || origin === "null") return false;
    try {
      const url = new URL(origin);
      return (url.protocol === "https:" || url.hostname === "localhost" || url.hostname === "127.0.0.1")
        && url.origin === origin && !url.username && !url.password;
    } catch { return false; }
  });
}

export function isAuthConfigured(env: AuthEnvironment): boolean {
  const secret = env.BETTER_AUTH_SECRET?.trim() ?? "";
  const clientId = env.GITHUB_CLIENT_ID?.trim() ?? "";
  const clientSecret = env.GITHUB_CLIENT_SECRET?.trim() ?? "";
  const origins = allowedOrigins(env);
  try {
    const base = new URL(env.AUTH_BASE_URL ?? "");
    const safeBase = (base.protocol === "https:" || base.hostname === "localhost" || base.hostname === "127.0.0.1")
      && base.origin === env.AUTH_BASE_URL;
    return Boolean(env.DB && secret.length >= 32 && clientId && clientSecret && safeBase && origins.length > 0);
  } catch {
    return false;
  }
}

export function createAuth(env: AuthEnvironment) {
  if (!isAuthConfigured(env)) return null;

  const trustedOrigins = allowedOrigins(env);
  return betterAuth({
    database: env.DB,
    baseURL: env.AUTH_BASE_URL,
    basePath: "/v1/auth",
    secret: env.BETTER_AUTH_SECRET?.trim(),
    trustedOrigins,
    socialProviders: {
      github: {
        clientId: env.GITHUB_CLIENT_ID!.trim(),
        clientSecret: env.GITHUB_CLIENT_SECRET!.trim(),
      },
    },
    account: {
      accountLinking: { enabled: false },
    },
    // GitHub identity is used only to authenticate. The Worker makes no
    // provider API calls after OAuth completes, so discard returned bearer
    // tokens before persistence and keep the D1 account row non-credentialed.
    databaseHooks: {
      account: {
        create: {
          async before(account) {
            return { data: { ...account, accessToken: null, refreshToken: null, idToken: null } };
          },
        },
        update: {
          async before(account) {
            return { data: { ...account, accessToken: null, refreshToken: null, idToken: null } };
          },
        },
      },
    },
    advanced: {
      useSecureCookies: env.AUTH_BASE_URL?.startsWith("https://") ?? false,
      ipAddress: { ipAddressHeaders: ["cf-connecting-ip"] },
    },
  });
}
