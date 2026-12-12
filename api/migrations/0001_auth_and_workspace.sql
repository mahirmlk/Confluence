CREATE TABLE IF NOT EXISTS "user" (
  id TEXT PRIMARY KEY NOT NULL,
  name TEXT NOT NULL,
  email TEXT NOT NULL UNIQUE,
  emailVerified INTEGER NOT NULL DEFAULT 0,
  image TEXT,
  createdAt INTEGER NOT NULL,
  updatedAt INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS "session" (
  id TEXT PRIMARY KEY NOT NULL,
  expiresAt INTEGER NOT NULL,
  token TEXT NOT NULL UNIQUE,
  createdAt INTEGER NOT NULL,
  updatedAt INTEGER NOT NULL,
  ipAddress TEXT,
  userAgent TEXT,
  userId TEXT NOT NULL REFERENCES "user"(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS session_userId_idx ON "session"(userId);

CREATE TABLE IF NOT EXISTS account (
  id TEXT PRIMARY KEY NOT NULL,
  accountId TEXT NOT NULL,
  providerId TEXT NOT NULL,
  userId TEXT NOT NULL REFERENCES "user"(id) ON DELETE CASCADE,
  accessToken TEXT,
  refreshToken TEXT,
  idToken TEXT,
  accessTokenExpiresAt INTEGER,
  refreshTokenExpiresAt INTEGER,
  scope TEXT,
  password TEXT,
  createdAt INTEGER NOT NULL,
  updatedAt INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS account_userId_idx ON account(userId);
CREATE UNIQUE INDEX IF NOT EXISTS account_provider_account_uq ON account(providerId, accountId);

CREATE TABLE IF NOT EXISTS verification (
  id TEXT PRIMARY KEY NOT NULL,
  identifier TEXT NOT NULL,
  value TEXT NOT NULL,
  expiresAt INTEGER NOT NULL,
  createdAt INTEGER NOT NULL,
  updatedAt INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS verification_identifier_idx ON verification(identifier);

-- User-owned workspace metadata only. Immutable run payloads belong in the
-- private R2 bucket and are always addressed through the authenticated Worker.
CREATE TABLE IF NOT EXISTS workspace_projects (
  ownerId TEXT NOT NULL REFERENCES "user"(id) ON DELETE CASCADE,
  id TEXT NOT NULL,
  name TEXT NOT NULL,
  revision INTEGER NOT NULL DEFAULT 1 CHECK (revision > 0),
  createdAt INTEGER NOT NULL,
  updatedAt INTEGER NOT NULL,
  deletedAt INTEGER,
  PRIMARY KEY (ownerId, id)
);
CREATE INDEX IF NOT EXISTS workspace_projects_owner_updated_idx ON workspace_projects(ownerId, updatedAt DESC);
CREATE TABLE IF NOT EXISTS workspace_account_state (
  ownerId TEXT PRIMARY KEY NOT NULL REFERENCES "user"(id) ON DELETE CASCADE,
  status TEXT NOT NULL CHECK (status IN ('active', 'deleting')),
  updatedAt INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS workspace_sync_leases (
  ownerId TEXT NOT NULL REFERENCES "user"(id) ON DELETE CASCADE,
  leaseId TEXT NOT NULL,
  expiresAt INTEGER NOT NULL,
  createdAt INTEGER NOT NULL,
  PRIMARY KEY (ownerId, leaseId)
);
CREATE INDEX IF NOT EXISTS workspace_sync_leases_owner_expiry_idx ON workspace_sync_leases(ownerId, expiresAt);
CREATE TRIGGER IF NOT EXISTS workspace_project_quota
BEFORE INSERT ON workspace_projects
WHEN NEW.deletedAt IS NULL
 AND COALESCE((SELECT status FROM workspace_account_state WHERE ownerId = NEW.ownerId), 'active') = 'active'
 AND (SELECT count(*) FROM workspace_projects WHERE ownerId = NEW.ownerId AND deletedAt IS NULL) >= 11
BEGIN
  SELECT RAISE(ABORT, 'workspace project quota exceeded');
END;
CREATE TRIGGER IF NOT EXISTS workspace_project_account_active
BEFORE INSERT ON workspace_projects
WHEN COALESCE((SELECT status FROM workspace_account_state WHERE ownerId = NEW.ownerId), 'active') != 'active'
BEGIN
  SELECT RAISE(ABORT, 'workspace account deletion in progress');
END;

CREATE TABLE IF NOT EXISTS workspace_runs (
  ownerId TEXT NOT NULL REFERENCES "user"(id) ON DELETE CASCADE,
  id TEXT NOT NULL,
  projectId TEXT NOT NULL,
  parentRunId TEXT,
  title TEXT NOT NULL,
  schemaVersion INTEGER NOT NULL CHECK (schemaVersion = 1),
  payloadSha256 TEXT NOT NULL CHECK (length(payloadSha256) = 64),
  payloadBytes INTEGER NOT NULL CHECK (payloadBytes > 0 AND payloadBytes <= 2097152),
  objectKey TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('pending', 'ready', 'deleting', 'deleted')),
  createdAt INTEGER NOT NULL,
  syncedAt INTEGER NOT NULL,
  deletedAt INTEGER,
  PRIMARY KEY (ownerId, id),
  FOREIGN KEY (ownerId, projectId) REFERENCES workspace_projects(ownerId, id),
  FOREIGN KEY (ownerId, parentRunId) REFERENCES workspace_runs(ownerId, id)
);
CREATE INDEX IF NOT EXISTS workspace_runs_owner_created_idx ON workspace_runs(ownerId, createdAt DESC);
CREATE INDEX IF NOT EXISTS workspace_runs_owner_project_idx ON workspace_runs(ownerId, projectId, createdAt DESC);
CREATE TRIGGER IF NOT EXISTS workspace_run_account_active
BEFORE INSERT ON workspace_runs
WHEN COALESCE((SELECT status FROM workspace_account_state WHERE ownerId = NEW.ownerId), 'active') != 'active'
BEGIN
  SELECT RAISE(ABORT, 'workspace account deletion in progress');
END;
CREATE TRIGGER IF NOT EXISTS workspace_run_quota
BEFORE INSERT ON workspace_runs
WHEN NEW.status != 'deleted'
 AND (
   (SELECT count(*) FROM workspace_runs WHERE ownerId = NEW.ownerId AND status != 'deleted') >= 25
   OR (SELECT COALESCE(sum(payloadBytes), 0) FROM workspace_runs WHERE ownerId = NEW.ownerId AND status != 'deleted') + NEW.payloadBytes > 10485760
 )
BEGIN
  SELECT RAISE(ABORT, 'workspace run quota exceeded');
END;
