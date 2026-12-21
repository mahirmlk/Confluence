import { Navbar } from "@/components/layout/Navbar";
import { Footer } from "@/components/layout/Footer";
import { PaperTrailIndex } from "@/components/paper-trail/PaperTrailIndex";
import { PAPERS } from "@/components/paper-trail/papers";

export const metadata = {
  title: "Paper trail — 16 reading files | Confluence",
  description:
    "Sixteen famous papers with live calculations you can change in the browser, from Attention and ResNet to BERT, CLIP and PPO.",
};

export default function PaperTrailPage() {
  return (
    <div className="landing-tint min-h-screen text-foreground">
      <Navbar />
      <main id="main">
        <PaperTrailIndex />
      </main>
      <Footer />
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{
          __html: JSON.stringify({
            "@context": "https://schema.org",
            "@type": "ItemList",
            name: "Confluence Paper Trail",
            numberOfItems: PAPERS.length,
            itemListElement: PAPERS.map((paper, index) => ({
              "@type": "ListItem",
              position: index + 1,
              name: paper.title,
              url: `https://confluence.website${paper.href}`,
            })),
          }),
        }}
      />
    </div>
  );
}
