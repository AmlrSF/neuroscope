"use client";
import { useApi } from "@/hooks/useApi";
import { Stats } from "@/components/Render";
import ApiCard from "@/components/ApiCard";
import ModelStatus from "@/components/ModelStatus";

export default function Overview() {
  const { data, error, loading } = useApi("/health");
  return (
    <>
      <div className="head"><h2>Overview</h2><p>Check that the API is running and see what has been trained.</p></div>
      <div className="card">
        <h3>Service</h3>
        {loading ? "Checking…" : error
          ? <div className="msg err">API not reachable. Start it with: uvicorn app.main:app --reload</div>
          : <Stats items={[["Status", data.status], ["Service", data.service]]} />}
      </div>
      <ApiCard title="Dataset summary" path="/datasets/overview" />
      <ApiCard title="Model status" path="/models/status" view={(d) => <ModelStatus data={d} />} />
      <div className="note">Educational and research prototype. Not a medical diagnostic tool.</div>
    </>
  );
}
