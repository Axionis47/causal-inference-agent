import type { components } from "@/lib/api/schema";
export const route = "/datasets/$datasetId/context/$versionId";
export type RevisionLocation = { datasetId: string; versionId: string; revision: string };
export type Workspace = components["schemas"]["WorkspaceView"];
type Content = components["schemas"]["ContextContent"];
type Claim = components["schemas"]["Statement"];
type DatasetClaim = components["schemas"]["DatasetStatement"];
export type Concept = components["schemas"]["Concept"];
type Relation = components["schemas"]["Relationship"];
export type Citation = components["schemas"]["Citation"];
export type Edit = components["schemas"]["ContextEdit"];
export type Source = components["schemas"]["SourceView"];
export type Read = components["schemas"]["RetrievedContext"];
export type Entry = {
  field: string;
  key: string;
  claim: Claim | DatasetClaim | Concept | Relation;
};
export const label = (key: string) =>
  key.replaceAll("_", " ").replace(/^./, (s) => s.toUpperCase());
export function entries(content: Content, section: string, workspace: Workspace): Entry[] {
  if (section === "concepts" || section === "relationships") {
    return Object.entries(content[section] ?? {}).map(([id, claim]) => ({
      field: section,
      key: `${section}.${id}`,
      claim,
    }));
  }
  const column = section.startsWith("columns.")
    ? content.columns?.[section.split(".")[1] ?? ""]
    : undefined;
  const target = section === "dataset" ? content.dataset : column;
  if (!target) return [];
  const fields = column ? workspace.column_fields : workspace.dataset_fields;
  return fields.flatMap((field) => {
    const records = target[field as keyof typeof target] as Record<string, Claim> | undefined;
    return Object.entries(records ?? {}).map(([id, claim]) => ({
      field,
      key: `${section}.${field}.${id}`,
      claim,
    }));
  });
}
