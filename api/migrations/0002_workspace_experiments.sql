-- Experiment metadata is small, mutable workspace state. Run snapshots and
-- scientific artifacts remain in their existing local/R2 stores.
CREATE TABLE IF NOT EXISTS workspace_experiments (
  ownerId TEXT NOT NULL REFERENCES "user"(id) ON DELETE CASCADE,
  id TEXT NOT NULL,
  projectId TEXT NOT NULL,
  moduleId TEXT NOT NULL CHECK (length(moduleId) BETWEEN 1 AND 80),
  title TEXT NOT NULL CHECK (length(title) BETWEEN 1 AND 80),
  notes TEXT NOT NULL DEFAULT '' CHECK (length(notes) <= 2000),
  tagsJson TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(tagsJson)),
  baselineRunId TEXT,
  parentExperimentId TEXT,
  revision INTEGER NOT NULL DEFAULT 1 CHECK (revision > 0),
  createdAt INTEGER NOT NULL,
  updatedAt INTEGER NOT NULL,
  deletedAt INTEGER,
  PRIMARY KEY (ownerId, id),
  FOREIGN KEY (ownerId, projectId) REFERENCES workspace_projects(ownerId, id),
  FOREIGN KEY (ownerId, baselineRunId) REFERENCES workspace_runs(ownerId, id),
  FOREIGN KEY (ownerId, parentExperimentId) REFERENCES workspace_experiments(ownerId, id)
);
CREATE INDEX IF NOT EXISTS workspace_experiments_owner_project_updated_idx
  ON workspace_experiments(ownerId, projectId, updatedAt DESC);
CREATE UNIQUE INDEX IF NOT EXISTS workspace_experiments_project_title_uq
  ON workspace_experiments(ownerId, projectId, lower(title)) WHERE deletedAt IS NULL;
CREATE TRIGGER IF NOT EXISTS workspace_experiment_account_active
BEFORE INSERT ON workspace_experiments
WHEN COALESCE((SELECT status FROM workspace_account_state WHERE ownerId = NEW.ownerId), 'active') != 'active'
BEGIN
  SELECT RAISE(ABORT, 'workspace account deletion in progress');
END;
CREATE TRIGGER IF NOT EXISTS workspace_experiment_project_limit
BEFORE INSERT ON workspace_experiments
WHEN NEW.deletedAt IS NULL
 AND COALESCE((SELECT status FROM workspace_account_state WHERE ownerId = NEW.ownerId), 'active') = 'active'
 AND (SELECT count(*) FROM workspace_experiments
      WHERE ownerId = NEW.ownerId AND projectId = NEW.projectId AND deletedAt IS NULL) >= 50
BEGIN
  SELECT RAISE(ABORT, 'workspace experiment quota exceeded');
END;
-- Keep the account-side list bounded. Tombstones stay until account deletion to
-- prevent an offline browser from resurrecting deleted metadata.
CREATE TRIGGER IF NOT EXISTS workspace_experiment_history_limit
BEFORE INSERT ON workspace_experiments
WHEN (SELECT count(*) FROM workspace_experiments
      WHERE ownerId = NEW.ownerId AND projectId = NEW.projectId) >= 5000
BEGIN
  SELECT RAISE(ABORT, 'workspace experiment history limit exceeded');
END;
