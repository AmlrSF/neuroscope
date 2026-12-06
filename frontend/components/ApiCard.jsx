"use client";
import { useApi } from "@/hooks/useApi";
import { Render } from "./Render";

export default function ApiCard({ title, path, view }) {
  const { data, error, loading } = useApi(path);
  return (
    <div className="card">
      <h3>{title}</h3>
      {loading ? "Loading…"
        : error ? <div className="msg err">{error}. Is the API running?</div>
        : view ? view(data) : <Render data={data} />}
    </div>
  );
}
