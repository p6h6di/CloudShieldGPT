import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import { LiveProvider } from "@/components/LiveProvider";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "CloudShieldGPT++ — Autonomous Cloud SOC",
  description:
    "Real-time threat detection, attack-path prediction and autonomous incident response over cloud telemetry: a hybrid detector, a dynamic attack graph, a next-target GNN, four collaborating agents and an RL response policy.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <body className="min-h-full">
        {/* One socket per tab, shared by the landing page and the console. */}
        <LiveProvider>{children}</LiveProvider>
      </body>
    </html>
  );
}
