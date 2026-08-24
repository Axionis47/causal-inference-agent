import { Link } from "@tanstack/react-router";
import type { components } from "@/lib/api/schema";

type Brief =
  | components["schemas"]["HistoricalBrief"]
  | components["schemas"]["QuestionSelection"]
  | components["schemas"]["AppliedQuestion"]
  | components["schemas"]["AnalysisBrief"];
type Content = components["schemas"]["ContextContent"];
export type ContextLocation = {
  datasetId: string;
  versionId: string;
  revision: string | null;
  fromConversation?: string;
};

export function entrySection(key: string): string {
  const [section, column] = key.split(".", 2);
  if (section === "columns" && column) return `columns.${column}`;
  return section === "concepts" || section === "relationships" ? section : "dataset";
}

export function ContextReferences({
  references,
  location,
  proposalId,
  content,
  onNavigate,
}: {
  references: string[];
  location: ContextLocation;
  proposalId?: string;
  content?: Content;
  onNavigate?: () => void;
}) {
  return (
    <div className="mt-2 flex flex-wrap gap-2 text-[10px]">
      {references.length ? (
        references.map((reference) => {
          const proposed = /^edit:(\d+)$/.exec(reference);
          if (proposed) {
            return proposalId ? (
              <a
                key={reference}
                className="context-link"
                href={`#context-change-${proposalId}-${proposed[1]}`}
              >
                Proposed context change {Number(proposed[1]) + 1}
              </a>
            ) : (
              <span key={reference} className="subtext">
                Unapplied reference: {reference}
              </span>
            );
          }
          const parts = reference.split(".");
          let value: unknown = content;
          for (const part of parts) {
            value =
              value && typeof value === "object"
                ? (value as Record<string, unknown>)[part]
                : undefined;
          }
          const statement =
            value && typeof value === "object" && "value" in value
              ? (value as Record<string, unknown>)
              : undefined;
          return (
            <div key={reference} className="min-w-0">
              {typeof statement?.value === "string" && (
                <p className="whitespace-pre-wrap [overflow-wrap:anywhere]">{statement.value}</p>
              )}
              {typeof statement?.qualifications === "string" && statement.qualifications && (
                <p className="subtext [overflow-wrap:anywhere]">
                  Qualifications: {statement.qualifications}
                </p>
              )}
              {typeof statement?.basis === "string" && (
                <p className="subtext">
                  {statement.basis.replaceAll("_", " ")}
                  {typeof statement.status === "string" ? ` / ${statement.status}` : ""}
                </p>
              )}
              <Link
                className="context-link [overflow-wrap:anywhere]"
                title={reference}
                to="/datasets/$datasetId/context/$versionId"
                params={{
                  datasetId: location.datasetId,
                  versionId: location.versionId,
                }}
                search={{
                  revision: location.revision ?? undefined,
                  section: entrySection(reference),
                  ...(location.fromConversation && {
                    fromConversation: location.fromConversation,
                  }),
                }}
                onClick={onNavigate}
              >
                {reference}
              </Link>
            </div>
          );
        })
      ) : (
        <span className="subtext">No supporting statement selected</span>
      )}
    </div>
  );
}

export function BriefDetails({
  brief,
  location,
  proposalId,
  content,
}: {
  brief: Brief;
  location: ContextLocation;
  proposalId?: string;
  content?: Content;
}) {
  const optionalUnknowns = brief.optional_unknowns ?? [];
  const current = "exposures" in brief || "outcome_columns" in brief || "evidence" in brief;
  const historical = "target" in brief || "treatments" in brief;
  const outcome = current ? brief.outcome_columns : historical ? brief.target?.column_ids : [];
  const exposures = current ? brief.exposures : historical ? brief.treatments : [];
  const supporting = current
    ? [
        ...Object.values(brief.evidence ?? {}).flat(),
        ...(brief.exposures ?? []).flatMap(({ event_key, source_keys }) => [
          ...(source_keys ?? []),
          ...(event_key ? [event_key] : []),
        ]),
      ]
    : historical
      ? [
          brief.target?.meaning,
          ...(brief.treatments ?? []).flatMap(({ meaning, change }) => [meaning, change]),
          brief.comparison,
          brief.population,
          brief.unit,
          brief.timing,
          ...(brief.assumptions ?? []),
        ].flatMap((claim) => claim?.source_keys ?? [])
      : [];
  const columnNames = (ids: string[]) =>
    ids.map((id) => content?.columns?.[id]?.identity.name ?? id).join(", ");
  const exposureGroups = (exposures ?? [])
    .map((item) =>
      "event_key" in item && item.event_key
        ? "Documented event"
        : columnNames(item.column_ids ?? []),
    )
    .filter(Boolean);
  return (
    <div className="min-w-0" aria-label="Applied question and evidence">
      <p className="whitespace-pre-wrap [overflow-wrap:anywhere]">
        {brief.question || "No question recorded"}
      </p>
      {Boolean(outcome?.length) && (
        <p className="subtext">Outcome columns {columnNames(outcome ?? [])}</p>
      )}
      {exposureGroups.length > 0 && (
        <p className="subtext">Exposure bindings {exposureGroups.join(" / ")}</p>
      )}
      <ContextReferences
        references={[...new Set(supporting)]}
        location={location}
        proposalId={proposalId}
        content={content}
      />
      {optionalUnknowns.length > 0 && (
        <details className="mt-3">
          <summary>Optional unknowns</summary>
          <ul className="analysis-list">
            {optionalUnknowns.map((unknown, index) => (
              <li key={index}>{unknown}</li>
            ))}
          </ul>
        </details>
      )}
      {"source" in brief && (
        <details className="mt-3">
          <summary>Application provenance</summary>
          <pre className="max-h-88 overflow-auto border border-border bg-background p-3.5 text-[11px] whitespace-pre-wrap wrap-anywhere">
            {JSON.stringify(brief.source, null, 2)}
          </pre>
        </details>
      )}
    </div>
  );
}
