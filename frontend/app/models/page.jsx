"use client";
import { useState } from "react";
import { api } from "@/lib/api";
import ApiCard from "@/components/ApiCard";
import ModelStatus from "@/components/ModelStatus";

export default function Models() {
  const [key, setKey] = useState("");
  const [msg, setMsg] = useState(null);
  const [version, setVersion] = useState(0); // bump to refetch after reload

  async function reload() {
    setMsg({ text: "Reloading…" });
    try {
      await api("/models/reload", { method: "POST", headers: { "X-API-Key": key } });
      setMsg({ text: "Models reloaded." });
      setVersion((v) => v + 1);
    } catch (e) {
      setMsg({ text: `${e.message}. Reload needs a valid API key.`, err: true });
    }
  }

  return (
    <>
      <div className="head"><h2>Models</h2><p>Status, metrics and versions for the image and tabular models.</p></div>
      <ApiCard key={"s" + version} title="Status" path="/models/status" view={(d) => <ModelStatus data={d} />} />
      <ApiCard key={"m" + version} title="Metrics" path="/models/metrics" />
      <ApiCard key={"v" + version} title="Versions" path="/models/versions" />
      <div className="card">
        <h3>Load new artifacts</h3>
        <p className="mute" style={{ marginTop: 0 }}>Use this after retraining so the running API picks up the new files.</p>
        <div className="row">
          <input type="password" placeholder="API key" value={key} onChange={(e) => setKey(e.target.value)} style={{ maxWidth: 260 }} />
          <button className="btn" onClick={reload}>Reload models</button>
        </div>
        {msg && <div className={"msg" + (msg.err ? " err" : "")}>{msg.text}</div>}
      </div>
    </>
  );
}
