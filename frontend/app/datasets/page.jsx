import ApiCard from "@/components/ApiCard";

export default function Datasets() {
  return (
    <>
      <div className="head"><h2>Datasets</h2><p>Explore the image classes and the tabular patient data.</p></div>
      <ApiCard title="Overview" path="/datasets/overview" />
      <ApiCard title="Image classes" path="/datasets/image/classes" />
      <ApiCard title="Tabular schema" path="/datasets/tabular/schema" />
      <ApiCard title="Tabular statistics" path="/datasets/tabular/statistics" />
    </>
  );
}
