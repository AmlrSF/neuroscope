"use client";
import { useState } from "react";
import { api } from "@/lib/api";
import { GROUPS } from "@/lib/fields";
import Result from "@/components/Result";

const defaults = Object.fromEntries(Object.values(GROUPS).flat().map((f) => [f.name, f.def]));
const label = (n) => n.replace(/([a-z])([A-Z])/g, "$1 $2");

export default function Predict() {
  const [form, setForm] = useState(defaults);
  const [out, setOut] = useState(null);
  const [busy, setBusy] = useState(false);

  async function submit(e) {
    e.preventDefault();
    setBusy(true); setOut({ loading: true });
    const rec = Object.fromEntries(Object.entries(form).map(([k, v]) => [k, Number(v)]));
    try {
      setOut({ data: await api("/predictions/tabular", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(rec) }) });
    } catch (err) { setOut({ error: err.message }); }
    setBusy(false);
  }

  return (
    <>
      <div className="head"><h2>Patient prediction</h2><p>Enter the patient record. The model returns a prediction and the factors behind it.</p></div>
      <form className="card" onSubmit={submit}>
        {Object.entries(GROUPS).map(([group, fields]) => (
          <fieldset key={group}><legend>{group}</legend>
            <div className="fields">
              {fields.map((f) => (
                <label key={f.name}>
                  {label(f.name)}{f.type === "n" && ` (${f.min}–${f.max})`}
                  {f.type === "n"
                    ? <input type="number" step={f.int ? 1 : "any"} min={f.min} max={f.max} required value={form[f.name]} onChange={(e) => setForm({ ...form, [f.name]: e.target.value })} />
                    : <select value={form[f.name]} onChange={(e) => setForm({ ...form, [f.name]: e.target.value })}>
                        {f.options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
                      </select>}
                </label>
              ))}
            </div>
          </fieldset>
        ))}
        <div className="row">
          <button className="btn" disabled={busy}>Predict</button>
          <button type="button" className="btn ghost" onClick={() => setForm(defaults)}>Reset</button>
        </div>
      </form>
      {out?.loading && <div className="card">Running model…</div>}
      {out?.error && <div className="msg err">{out.error}</div>}
      {out?.data && <Result data={out.data} />}
    </>
  );
}
