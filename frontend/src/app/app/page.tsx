import { LabShell } from "@/components/lab/LabShell";
import { CurriculumRouteMount } from "@/components/curriculum/CurriculumRouteMount";

/**
 * Lightweight server entry (ML_LAB_DESIGN §8). Metadata lives in layout.tsx;
 * the client shell (destinations, retained session, setup folder) is
 * LabShell, the experiment session is ExperimentView, and the
 * Notebook/Compare destinations are NotebookView/CompareView.
 */
export default function AppPage() {
  return <><LabShell /><CurriculumRouteMount onlyPath="/app" /></>;
}
