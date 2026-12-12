import type { Metadata } from "next";
import "./globals.css";
import { AppShell } from "@/components/shell";

export const metadata: Metadata = {
  title: "FairMed AI — מחקר הוגנות בסיווג סיכון לשבץ",
  description: "אב־טיפוס אקדמי: בדיקת הוגנות והשוואת שיטות איזון על מאגר Stroke Prediction. אינו כלי רפואי.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="he" dir="rtl" suppressHydrationWarning>
      <body><AppShell>{children}</AppShell></body>
    </html>
  );
}
