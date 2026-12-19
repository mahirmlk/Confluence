import { CurriculumRouteMount } from "@/components/curriculum/CurriculumRouteMount";

export default function LabsLayout({ children }: { children: React.ReactNode }) {
  return <>{children}<CurriculumRouteMount /></>;
}
