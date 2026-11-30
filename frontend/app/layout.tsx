import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SurgeEgress — Demand Forecasts",
  description: "Explore observed and simulated rideshare demand around major New York venues.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
