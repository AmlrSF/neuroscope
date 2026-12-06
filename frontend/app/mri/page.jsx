"use client";
import { useRef, useState } from "react";
import { api } from "@/lib/api";
import Result from "@/components/Result";

export default function Mri() {
  const input = useRef(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [out, setOut] = useState(null);
  const [over, setOver] = useState(false);

  function pick(f) {
    if (!f || !["image/jpeg", "image/png"].includes(f.type)) { setOut({ error: "Only JPEG or PNG images are accepted." }); return; }
    setFile(f); setPreview(URL.createObjectURL(f)); setOut(null);
  }

  async function run(path) {
    setOut({ loading: true });
    const fd = new FormData(); fd.append("file", file);
    try { setOut({ data: await api(path, { method: "POST", body: fd }) }); }
    catch (e) { setOut({ error: e.message }); }
  }

  return (
    <>
      <div className="head"><h2>MRI analysis</h2><p>Upload a brain MRI image to classify it and see which regions drove the result.</p></div>
      <div className="card">
        <div className={"drop" + (over ? " over" : "")} tabIndex={0} role="button"
          onClick={() => input.current.click()}
          onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current.click()}
          onDragOver={(e) => { e.preventDefault(); setOver(true); }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files[0]); }}>
          {preview
            ? <><img src={preview} alt="Selected MRI" style={{ maxHeight: 220, borderRadius: 8 }} /><div>{file.name}</div></>
            : "Drop a JPEG or PNG here or click to choose one"}
        </div>
        <input ref={input} type="file" accept="image/jpeg,image/png" hidden onChange={(e) => pick(e.target.files[0])} />
        <div className="row" style={{ marginTop: 12 }}>
          <button className="btn" disabled={!file || out?.loading} onClick={() => run("/predictions/mri")}>Classify</button>
          <button className="btn ghost" disabled={!file || out?.loading} onClick={() => run("/predictions/mri/gradcam")}>Classify with Grad-CAM</button>
        </div>
      </div>
      {out?.loading && <div className="card">Analysing image…</div>}
      {out?.error && <div className="msg err">{out.error}</div>}
      {out?.data && <Result data={out.data} />}
    </>
  );
}
