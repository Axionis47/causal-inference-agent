import { Link } from "@tanstack/react-router";
import {
  BookOpen,
  Hash,
  ScanLine,
  Wrench,
  CircleHelp,
  Flag,
  Columns3,
  CircleDot,
  Plus,
  ArrowUpRight,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { ContextTile } from "./overview";
import type { Inspection } from "./overview";
import { entries, label, route } from "./types";
import type { Entry, Read, RevisionLocation, Workspace } from "./types";

const meaning = ["definition", "concept", "entity"];
const columnGroups = [
  { title: "Meaning", Icon: BookOpen, fields: meaning },
  {
    title: "Values",
    Icon: Hash,
    fields: ["units", "codes", "valid_ranges", "missing_codes"],
  },
  {
    title: "Measurement",
    Icon: ScanLine,
    fields: [
      "method",
      "measurement_source",
      "determined_by",
      "collection_time",
      "reference_period",
    ],
  },
  { title: "Construction", Icon: Wrench, fields: ["construction", "derivation"] },
  { title: "Missingness", Icon: CircleHelp, fields: ["missingness"] },
  { title: "Qualifications", Icon: Flag, fields: ["qualifications"] },
] as const;

export function ColumnReview({
  columnId,
  own,
  read,
  workspace,
  inspect,
  preview,
  navigation,
  addRelationship,
}: {
  columnId: string;
  own: Entry[];
  read: Read;
  workspace: Workspace;
  inspect: (selection: Inspection) => void;
  preview: (entry: Entry) => Entry;
  navigation: RevisionLocation;
  addRelationship?: () => void;
}) {
  const current = (scope: string) =>
    entries(read.content, scope, workspace).filter((e) => e.claim.status !== "withdrawn");
  const study = current("dataset").filter(
    (e) =>
      "column_ids" in e.claim &&
      (!e.claim.column_ids?.length || e.claim.column_ids.includes(columnId)),
  );
  const relationships = current("relationships").filter(
    (e) => "participants" in e.claim && e.claim.participants.some((p) => p.id === columnId),
  );
  const participants = Object.keys(read.related_to?.[columnId] ?? {});
  const definitions = participants.flatMap((id) => {
    const concept = read.content.concepts?.[id];
    if (concept) return [{ key: `concepts.${id}`, field: "concepts", claim: concept }];
    return current(`columns.${id}`).filter((e) => meaning.includes(e.field));
  });
  const columns = new Map(workspace.columns.map((column) => [column.column_id, column.name]));
  const name = (id: string) => columns.get(id) ?? read.content.concepts?.[id]?.value ?? id;
  return (
    <>
      <div className="column-board">
        <div className="min-w-0">
          <div className="context-tile-grid">
            {columnGroups.map(({ title, Icon, fields }) => (
              <section key={title} aria-label={title}>
                <ContextTile
                  title={title}
                  fields={fields}
                  icon={<Icon size={17} aria-hidden="true" />}
                  entries={own}
                  inspect={inspect}
                  preview={preview}
                />
              </section>
            ))}
          </div>
          <section className="study-context-strip" aria-label="Applicable study context">
            <BookOpen className="shrink-0 text-primary" size={17} aria-hidden="true" />
            <div>
              <h3 className="mb-1 text-[11px]">Study context</h3>
              <p className="text-[10px] text-muted-foreground">
                {study.length} applicable claims from the study account
              </p>
            </div>
            <Button
              className="ml-auto"
              variant="ghost"
              size="sm"
              onClick={() => inspect({ title: "Applicable study context", entries: study })}
            >
              Inspect <ArrowUpRight size={13} aria-hidden="true" />
            </Button>
          </section>
        </div>
        <section className="related-panel" aria-label="Related to">
          <div className="flex items-center justify-between gap-2 border-b border-border p-3 text-xs">
            <h3>Related to</h3>
            <span className="tag">{relationships.length} accounts</span>
          </div>
          <div className="participant-map">
            <div className="participant-center">
              <Columns3 size={16} aria-hidden="true" />
              {name(columnId)}
            </div>
            <div
              className="mx-auto h-5 w-px border-l border-dashed border-muted-foreground"
              aria-hidden="true"
            />
            <div className="flex flex-wrap justify-center gap-2">
              {participants.map((id) => (
                <Link
                  key={id}
                  to={route}
                  params={navigation}
                  search={{
                    revision: navigation.revision,
                    section: read.content.columns?.[id] ? `columns.${id}` : "concepts",
                  }}
                  className="participant-node"
                >
                  <CircleDot className="shrink-0 text-primary" size={11} aria-hidden="true" />
                  <span className="max-w-40 truncate">{name(id)}</span>
                </Link>
              ))}
            </div>
            <p className="mt-3 text-[10px] text-muted-foreground">
              Participants in supplied accounts
            </p>
          </div>
          <div className="px-3">
            {relationships.map((entry, i) => {
              const e = preview(entry);
              return (
                <button
                  type="button"
                  key={e.key}
                  className="relationship-summary"
                  onClick={() => inspect({ title: "Relationship details", entries: [entry] })}
                  aria-label={`Inspect relationship ${i + 1}`}
                >
                  <span className="flex justify-between text-muted-foreground">
                    <span className={`review-count ${e.claim.status}`}>
                      <i aria-hidden="true" />
                      {e.claim.status === "proposed" ? "To review" : label(e.claim.status)}
                    </span>
                    <ArrowUpRight size={13} aria-hidden="true" />
                  </span>
                  <span className="tile-excerpt">{e.claim.value}</span>
                  {"participants" in e.claim && (
                    <span className="text-[10px] text-muted-foreground">
                      {e.claim.participants.length} participants · {e.claim.citations?.length ?? 0}{" "}
                      citations
                    </span>
                  )}
                </button>
              );
            })}
            {!relationships.length && (
              <p className="subtext p-4">No relationship claims supplied.</p>
            )}
          </div>
          <div className="flex flex-wrap gap-1 border-t border-border p-2 [&_button]:text-[10px]">
            {definitions.length > 0 && (
              <Button
                variant="ghost"
                size="sm"
                onClick={() =>
                  inspect({
                    title: "Participant definitions",
                    entries: definitions,
                  })
                }
              >
                Participant definitions
              </Button>
            )}
            {addRelationship && (
              <Button variant="ghost" size="sm" onClick={addRelationship}>
                <Plus size={13} aria-hidden="true" />
                Add relationship
              </Button>
            )}
          </div>
        </section>
      </div>
      <details className="context-empty-fields">
        <summary>Inspect retrieval keys</summary>
        <ul>
          {read.included_keys.map((key) => (
            <li key={key}>
              <code>{key}</code>
            </li>
          ))}
        </ul>
      </details>
    </>
  );
}
