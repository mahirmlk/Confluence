import { constructMetadata, viewport as viewportConfig } from "@confluence/seo-core/config";
import { JsonLd } from "@/lib/seo/json-ld";
import { GoogleAnalytics } from "@/components/GoogleAnalytics";
import "./globals.css";
import "./mobile.css";

export const metadata = constructMetadata();
export const viewport = viewportConfig;

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className="h-full antialiased"
    >
      <head>
        <JsonLd />
      </head>
      <body suppressHydrationWarning className="min-h-full flex flex-col">
        {children}
        <GoogleAnalytics />
      </body>
    </html>
  );
}
