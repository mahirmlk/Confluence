import type { Metadata } from "next";
import { LogisticRegressionLesson } from "./LogisticRegressionLesson";

export const metadata: Metadata = {
  title: "Logistic regression lab | Confluence",
  description: "Inspect a real, locally computed logistic-regression probability surface with Pyodide.",
};

export default function LogisticRegressionLessonPage() {
  return <LogisticRegressionLesson />;
}
