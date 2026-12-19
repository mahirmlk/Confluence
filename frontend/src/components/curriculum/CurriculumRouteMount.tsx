"use client";

import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { usePathname } from "next/navigation";
import { LAB_MODULES } from "@confluence/module-registry";
import { LabCurriculum } from "./LabCurriculum";

const routes = new Map<string, string[]>();
for (const labModule of LAB_MODULES) {
  const path = labModule.href.split("#")[0];
  routes.set(path, [...(routes.get(path) ?? []), labModule.id]);
}
routes.set("/labs/retrieval/ingestion", ["retrieval-ingestion"]);
routes.set("/labs/copilot", ["grounded-copilot"]);
routes.set("/app", ["ml-lab"]);

/** Places the guide inside the lab's main reading flow after its live workbench. */
export function CurriculumRouteMount({ onlyPath }: { onlyPath?: string } = {}) {
  const pathname = usePathname();
  const [main, setMain] = useState<HTMLElement | null>(null);
  useEffect(() => {
    setMain(document.querySelector<HTMLElement>("main#main, main"));
  }, [pathname]);
  if (!main || (onlyPath && pathname !== onlyPath) || pathname === "/labs" || pathname.startsWith("/labs/study/")) return null;
  const ids = routes.get(pathname) ?? [];
  return ids.length ? createPortal(ids.map((id) => <LabCurriculum key={id} id={id} />), main) : null;
}
