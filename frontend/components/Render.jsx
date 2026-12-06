import { Fragment } from "react";

export const fmt = (v) =>
  v == null ? "—"
  : typeof v === "boolean" ? (v ? "yes" : "no")
  : typeof v === "number" ? (Number.isInteger(v) ? v : +v.toFixed(4))
  : String(v).length > 300 ? "[image data]" : String(v);

// Turns any JSON into tables / key-value lists.
export function Render({ data }) {
  if (data == null) return <p className="mute">Nothing available yet.</p>;
  if (typeof data !== "object") return <>{fmt(data)}</>;
  if (Array.isArray(data)) {
    if (!data.length) return <p className="mute">Empty.</p>;
    if (data.every((x) => x && typeof x === "object" && !Array.isArray(x))) {
      const cols = [...new Set(data.flatMap(Object.keys))];
      return (
        <div className="scroll"><table>
          <thead><tr>{cols.map((c) => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>{data.map((r, i) => (
            <tr key={i}>{cols.map((c) => (
              <td key={c}>{r[c] && typeof r[c] === "object"
                ? <details><summary>view</summary><Render data={r[c]} /></details>
                : fmt(r[c])}</td>
            ))}</tr>
          ))}</tbody>
        </table></div>
      );
    }
    return <>{data.map(fmt).join(", ")}</>;
  }
  return (
    <dl className="kv">
      {Object.entries(data).map(([k, v]) => (
        <Fragment key={k}><dt>{k}</dt><dd>{v && typeof v === "object" ? <Render data={v} /> : fmt(v)}</dd></Fragment>
      ))}
    </dl>
  );
}

export function Stats({ items }) {
  return (
    <div className="grid">
      {items.map(([label, value, sub]) => (
        <div className="stat" key={label}><span>{label}</span><b>{fmt(value)}</b>{sub && <span>{sub}</span>}</div>
      ))}
    </div>
  );
}
