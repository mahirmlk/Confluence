import { redirect } from "next/navigation";

// The navbar Paper trail entry now opens the paper index. Keep this old
// address working for existing links by sending it there.
export default function ResourcesPage() {
  redirect("/paper-trail");
}
