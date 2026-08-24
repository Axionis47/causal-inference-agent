import type { Dataset } from "@/lib/api/client";

// Imported names sometimes contain a UUID or a file digest.
function withoutIds(value: string) {
  const clean = value.replace(
    /(?<![a-z0-9])(?:[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}|[a-f0-9]{32}|[a-f0-9]{40}|[a-f0-9]{64}|[a-f0-9]{128})(?![a-z0-9])/gi,
    " ",
  );
  if (clean === value) return value;
  return clean.replace(/[_.-]*\s+[_.-]*/g, " ").trim();
}

export function suggestedTitle(filename: string) {
  const name = withoutIds(filename.replace(/\.csv$/i, ""))
    .replace(/[-_\s]+/g, " ")
    .slice(0, 200)
    .trim();
  return name.charAt(0).toUpperCase() + name.slice(1);
}

export function datasetName(dataset: Dataset) {
  return (
    withoutIds(dataset.title) ||
    suggestedTitle(dataset.version.filename) ||
    `Dataset · ${new Date(dataset.created_at).toLocaleString()}`
  );
}
