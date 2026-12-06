import { Render, fmt } from "./Render";

function findImages(o, key = "", acc = []) {
  if (typeof o === "string" && o.length > 300 && /^[A-Za-z0-9+/=]+$/.test(o.slice(0, 80)))
    acc.push([key, "data:image/png;base64," + o]);
  else if (o && typeof o === "object") for (const [k, v] of Object.entries(o)) findImages(v, k, acc);
  return acc;
}

const pctOf = (p) => Math.round(p * 1000) / 10;

function Probabilities({ data }) {
  const rows = Object.entries(data).sort((a, b) => b[1] - a[1]);
  return (
    <div style={{ margin: "10px 0" }}>
      {rows.map(([name, p]) => (
        <div key={name} style={{ margin: "6px 0" }}>
          <div className="row" style={{ justifyContent: "space-between", gap: 8 }}><span>{name}</span><span className="mute">{pctOf(p)}%</span></div>
          <div className="bar" style={{ margin: "4px 0" }}><i style={{ width: pctOf(p) + "%" }} /></div>
        </div>
      ))}
    </div>
  );
}

function Contributions({ items }) {
  const max = Math.max(...items.map((c) => Math.abs(c.contribution)), 1e-9);
  return (
    <div className="scroll"><table>
      <thead><tr><th>Feature</th><th>Effect on model score</th><th></th></tr></thead>
      <tbody>{items.map((c) => (
        <tr key={c.feature}>
          <td>{c.feature}</td>
          <td style={{ minWidth: 160 }}>
            <div className="bar" style={{ margin: 0 }}>
              <i style={{ width: (Math.abs(c.contribution) / max) * 100 + "%", background: c.contribution > 0 ? "var(--bad)" : "var(--ok)" }} />
            </div>
          </td>
          <td className="mute">{c.direction} ({fmt(c.contribution)})</td>
        </tr>
      ))}</tbody>
    </table></div>
  );
}

export default function Result({ data }) {
  const { explanation, disclaimer, probabilities, warnings, predicted_label, predicted_class, target_class, confidence, ...rest } = data;
  const label = predicted_label ?? (typeof predicted_class === "string" ? predicted_class : undefined) ?? target_class;
  const conf = typeof confidence === "number" ? confidence : probabilities ? Math.max(...Object.values(probabilities)) : null;
  const images = findImages(rest);
  const clean = Object.fromEntries(Object.entries(rest).filter(([, v]) => !(typeof v === "string" && v.length > 300)));
  return (
    <div className="card">
      <h3>Result</h3>
      {label !== undefined && <div className="verdict">{String(label)}</div>}
      {conf !== null && <div className="mute">Model confidence {pctOf(conf)}%</div>}
      {probabilities && <Probabilities data={probabilities} />}
      {warnings?.length > 0 && warnings.map((w) => <div key={w} className="msg" style={{ borderColor: "var(--warn)" }}>{w}</div>)}
      {images.map(([k, src]) => (
        <figure key={k} style={{ margin: "12px 0" }}>
          <img src={src} alt="Grad-CAM overlay" style={{ maxWidth: "100%", borderRadius: 10 }} />
          <figcaption className="mute">Grad-CAM overlay: regions that influenced the model’s score</figcaption>
        </figure>
      ))}
      <Render data={clean} />
      {explanation?.contributions?.length > 0 && (
        <><h3 style={{ marginTop: 16 }}>Why this result</h3><Contributions items={explanation.contributions} />
          {explanation.note && <p className="mute">{explanation.note}</p>}</>
      )}
      {explanation?.error && <div className="msg err">{explanation.error}</div>}
      {disclaimer && <div className="note">{disclaimer}</div>}
    </div>
  );
}
