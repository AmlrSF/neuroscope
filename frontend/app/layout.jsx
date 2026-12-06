import "./globals.css";
import Sidebar from "@/components/Sidebar";

export const metadata = { title: "NeuroScope", description: "Alzheimer's research prototype" };

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <head>
        <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700&family=IBM+Plex+Sans:wght@400;500&display=swap" />
      </head>
      <body>
        <div className="app"><Sidebar /><main>{children}</main></div>
      </body>
    </html>
  );
}
