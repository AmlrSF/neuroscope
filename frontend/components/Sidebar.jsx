"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";

const items = [["/", "Overview"], ["/datasets", "Datasets"], ["/models", "Models"], ["/predict", "Patient prediction"], ["/mri", "MRI analysis"]];

export default function Sidebar() {
  const path = usePathname();
  return (
    <nav aria-label="Sections">
      <div className="brand">
        <svg viewBox="0 0 40 40" fill="none" stroke="currentColor" strokeWidth="2.4" style={{ color: "var(--acc)" }} aria-hidden="true">
          <circle cx="20" cy="20" r="16" /><path d="M20 4v32M6 14c8 2 20 2 28 0M6 26c8-2 20-2 28 0" />
        </svg>
        <b>NeuroScope</b>
      </div>
      {items.map(([href, label]) => <Link key={href} href={href} className={path === href ? "on" : ""}>{label}</Link>)}
    </nav>
  );
}
