import { Stats } from "./Render";

export default function ModelStatus({ data }) {
  return <Stats items={Object.entries(data).map(([k, v]) => [
    `${k} model`, v.trained ? "Trained" : "Not trained", [v.model, v.version].filter(Boolean).join(" "),
  ])} />;
}
