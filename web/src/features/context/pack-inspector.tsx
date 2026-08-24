import { useState } from "react";
import { Link } from "@tanstack/react-router";
import { Loading, RetryError } from "@/components/feedback";
import { api } from "@/lib/api/client";
import type { components } from "@/lib/api/schema";

type Revision = components["schemas"]["RevisionView"];
type Statement = components["schemas"]["Statement"];
const origins = {
  extraction: "Source material",
  review: "Context review",
  message: "Chat",
};
type Props = {
  datasetId: string;
  versionId: string;
  revisionId: string | null;
  conversationId: string;
};

export function PackInspector({ datasetId, versionId, revisionId, conversationId }: Props) {
  const revision = api.useQuery(
    "get",
    "/api/versions/{version_id}/context/revisions/{revision_id}",
    {
      params: {
        path: { version_id: versionId, revision_id: revisionId ?? "" },
      },
    },
    { enabled: !!revisionId, staleTime: Infinity },
  );
  if (!revisionId) return <p className="subtext">Dataset only. No Context Pack is applied.</p>;
  if (revision.isPending) return <Loading>Loading Context Pack…</Loading>;
  if (revision.error || !revision.data)
    return <RetryError query={revision} label="Retry Context Pack" />;
  return (
    <PackContent
      key={revisionId}
      revision={revision.data}
      datasetId={datasetId}
      conversationId={conversationId}
    />
  );
}

function PackContent({
  revision,
  datasetId,
  conversationId,
}: Pick<Props, "datasetId" | "conversationId"> & { revision: Revision }) {
  const [section, setSection] = useState("dataset");
  const { content, sources } = revision;
  const columns = Object.values(content.columns ?? {}).sort(
    (a, b) => a.identity.position - b.identity.position,
  );
  const { identity, ...fields } =
    columns.find((c) => section === `columns.${c.identity.column_id}`) ?? {};
  const groups: Record<string, Record<string, Statement>> = section === "concepts" ||
  section === "relationships"
    ? { [section]: content[section] ?? {} }
    : identity
      ? fields
      : (content.dataset ?? {});
  const statements = Object.entries(groups).flatMap(([field, items]) =>
    Object.entries(items)
      .filter(([, claim]) => claim.status !== "withdrawn")
      .map(([id, claim]) => (
        <li key={`${field}.${id}`} className="space-y-1 py-3 [content-visibility:auto]">
          <div className="flex flex-wrap justify-between gap-x-2 text-xs">
            <span className="capitalize text-primary">{field.replaceAll("_", " ")}</span>
            <span className="text-muted-foreground">{claim.status}</span>
          </div>
          <p className="whitespace-pre-wrap">{claim.value}</p>
          {claim.qualifications && <p className="subtext">{claim.qualifications}</p>}
          <p className="subtext">
            {origins[claim.source.kind]} ·{" "}
            {claim.basis === "interpretation" ? "Interpretation" : "Statement"}
          </p>
          {claim.citations?.map((cite) => (
            <details key={`${cite.source_id}.${cite.start}.${cite.end}`}>
              <summary className="cursor-pointer text-xs text-primary hover:underline">
                {sources[cite.source_id]?.title ?? "Source"} · line {cite.source_line}
              </summary>
              <blockquote className="mt-2 border-l border-border pl-3 whitespace-pre-wrap">
                {cite.quote}
              </blockquote>
            </details>
          ))}
        </li>
      )),
  );
  return (
    <div className="min-w-0 space-y-4 leading-relaxed [overflow-wrap:anywhere]">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="subtext">
          Revision {revision.number} · {revision.state}
        </span>
        <Link
          className="context-link hover:text-foreground"
          to="/datasets/$datasetId/context/$versionId"
          params={{ datasetId, versionId: revision.version_id }}
          search={{
            revision: revision.id,
            section,
            fromConversation: conversationId,
          }}
        >
          Inspect selected context
        </Link>
      </div>
      {content.temporal && (
        <p className="subtext">
          Reviewed timing · {content.temporal.authority.time} ·{" "}
          {content.temporal.authority.common_start ?? content.temporal.authority.adoption}
        </p>
      )}
      <label className="block">
        <span className="eyebrow">Inspect</span>
        <select
          className="context-input mt-1"
          value={section}
          onChange={(event) => setSection(event.target.value)}
        >
          <option value="dataset">Dataset</option>
          <option value="concepts">Concepts and events</option>
          <option value="relationships">Relationships</option>
          <optgroup label="Columns">
            {columns.map(({ identity }) => (
              <option
                key={identity.column_id}
                value={`columns.${identity.column_id}`}
                translate="no"
              >
                {identity.name}
              </option>
            ))}
          </optgroup>
        </select>
      </label>
      {statements.length ? (
        <ul key={section} className="divide-y divide-border">
          {statements}
        </ul>
      ) : (
        <p className="subtext">No active statements in this section.</p>
      )}
    </div>
  );
}
