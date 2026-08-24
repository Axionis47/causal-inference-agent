import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import { ArrowLeft, BookOpen, GitBranch } from "lucide-react";
import { api, contextQuery, datasetQuery, invalidateContext } from "@/lib/api/client";
import { Button } from "@/components/ui/button";
import { ErrorMessage, Loading, RetryError } from "@/components/feedback";
import { datasetName } from "@/features/datasets/name";
import { Review } from "./review";
import { Sources, SourceViewer } from "./sources";
import { label, route } from "./types";
import type { Citation, Workspace } from "./types";
import "./context.css";

const active = (p?: Workspace["preparations"][number] | null) =>
  p?.status === "queued" || p?.status === "running";
type Props = {
  datasetId: string;
  versionId: string;
  revision?: string;
  fromConversation?: string;
  section: string;
};

export default function ContextWorkspace({
  datasetId,
  versionId,
  revision: requestedRevision,
  fromConversation,
  section,
}: Props) {
  const workspace = useQuery({
    ...contextQuery(versionId),
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  });
  const dataset = useQuery(datasetQuery(datasetId));
  const currentId = workspace.data?.current_revision_id;
  const [draftRevision, pinDraft] = useState<string>();
  const revision = requestedRevision ?? draftRevision ?? currentId;
  const status = api.useQuery(
    "get",
    "/api/versions/{version_id}/context/status",
    { params: { path: { version_id: versionId } } },
    {
      enabled: !!workspace.data,
      staleTime: 0,
      refetchInterval: (q) => (active(q.state.data?.preparation) ? 1500 : 15000),
    },
  );
  const latest = status.dataUpdatedAt > workspace.dataUpdatedAt ? status.data : undefined;
  const operation = latest ? latest.preparation : workspace.data?.preparations[0];
  const busy = active(operation);
  const changed =
    latest &&
    workspace.data &&
    (latest.current_revision_id !== currentId ||
      latest.source_count !== workspace.data.sources.length);
  useEffect(() => {
    if (changed) void invalidateContext(versionId);
  }, [changed, status.dataUpdatedAt, versionId]);
  const [source, setSource] = useState<{
    id: string;
    citation?: Citation;
  } | null>(null);
  const [selected, setSelected] = useState<string[]>([]);
  const choices = selected.filter((id) => !workspace.data?.current_source_ids.includes(id));
  const prepare = api.useMutation("post", "/api/versions/{version_id}/context/preparations", {
    onSuccess: () => {
      setSelected([]);
      return status.refetch();
    },
  });
  function prepareSources() {
    const previous = prepare.isError ? prepare.variables.body : undefined;
    const revision = currentId ?? null;
    const retrying =
      previous?.expected_revision_id === revision &&
      previous.source_ids.length === choices.length &&
      previous.source_ids.every((id, i) => id === choices[i]);
    prepare.mutate({
      params: { path: { version_id: versionId } },
      body: retrying
        ? previous
        : {
            submission_id: crypto.randomUUID(),
            expected_revision_id: revision,
            source_ids: choices,
          },
    });
  }
  const retry = api.useMutation(
    "post",
    "/api/versions/{version_id}/context/preparations/{preparation_id}/retry",
    { onSuccess: () => status.refetch() },
  );
  if (workspace.isPending) return <Loading>Opening context workspace…</Loading>;
  const failed = workspace.error ? workspace : status.error ? status : null;
  const retryRead = failed && <RetryError query={failed} label="Retry refresh" />;
  if (!workspace.data) return retryRead;
  const data = workspace.data;
  const pendingSources = data.sources.filter(
    (source) => !data.current_source_ids.includes(source.id),
  );
  return (
    <>
      <Link
        to="/datasets/$datasetId"
        params={{ datasetId }}
        search={{ page: 1, fromConversation }}
        className="inline-flex gap-2 items-center text-muted-foreground"
      >
        <ArrowLeft size={13} aria-hidden="true" />
        Dataset preview
      </Link>
      <div className="page-heading context-page-heading">
        <div>
          <div className="eyebrow">CONTEXT</div>
          <h1 className="mt-4 [overflow-wrap:anywhere]">
            {dataset.data ? datasetName(dataset.data) : "Dataset"}
          </h1>
          <p className="subtext">Add sources, review statements, and check their evidence.</p>
        </div>
        <BookOpen size={30} className="text-primary" aria-hidden="true" />
      </div>
      {retryRead}
      <div className="context-toolbar">
        {fromConversation && (
          <Button asChild variant="outline">
            <Link
              to="/datasets/$datasetId/chat/$versionId"
              params={{ datasetId, versionId }}
              search={{ conversation: fromConversation }}
            >
              Back to conversation
            </Link>
          </Button>
        )}
        <Button asChild variant="outline">
          <Link
            to="/datasets/$datasetId/chat/$versionId"
            params={{ datasetId, versionId }}
            search={{ revision: revision ?? undefined }}
          >
            {revision ? "Open chat with this context" : "Open dataset chat"}
          </Link>
        </Button>
        <details
          className="context-tool"
          open={!currentId || busy || operation?.status === "failed"}
        >
          <summary>
            <BookOpen size={15} aria-hidden="true" />
            <strong>Sources & preparation</strong>
            <span>
              {data.sources.length} {data.sources.length === 1 ? "source" : "sources"}
            </span>
            <span className={`preparation-pill ${operation?.status ?? "empty"}`}>
              {busy
                ? "Processing"
                : operation?.status === "succeeded"
                  ? "Draft prepared"
                  : operation?.status === "failed"
                    ? "Needs attention"
                    : "Add sources"}
            </span>
          </summary>
          <div className="grid gap-3 border-t border-border p-3">
            <Sources workspace={data} onInspect={(s) => setSource({ id: s.id })} />
            <section className="panel" aria-labelledby="prepare-title">
              <div className="panel-heading">
                <h2 id="prepare-title" className="panel-title">
                  02 / Prepare context
                </h2>
                <span className="eyebrow">{busy ? "PROCESSING" : "SAVED SOURCES"}</span>
              </div>
              <div className="p-5">
                <p className="subtext">
                  Select sources for a new draft. Reviewed statements stay in place.
                </p>
                {pendingSources.length ? (
                  <fieldset
                    className="mt-4 flex flex-wrap gap-x-6 gap-y-3"
                    disabled={busy || prepare.isPending}
                  >
                    <legend className="sr-only">Sources to prepare</legend>
                    {pendingSources.map((s) => (
                      <label className="context-check" key={s.id}>
                        <input
                          type="checkbox"
                          checked={choices.includes(s.id)}
                          onChange={(e) =>
                            setSelected((old) =>
                              e.target.checked ? [...old, s.id] : old.filter((id) => id !== s.id),
                            )
                          }
                        />
                        {s.title}
                      </label>
                    ))}
                  </fieldset>
                ) : (
                  <p className="subtext mt-3">
                    {data.sources.length
                      ? "All uploaded sources are in the current revision."
                      : "Upload source material to begin."}
                  </p>
                )}
                <Button
                  className="mt-4"
                  disabled={!choices.length || busy || prepare.isPending}
                  onClick={prepareSources}
                >
                  {busy ? "Preparation in progress…" : "Prepare selected sources"}
                </Button>
                {operation && (
                  <div
                    className="mt-5 border-l-2 border-primary px-4 py-2 text-[11px]"
                    role="status"
                    aria-live="polite"
                  >
                    <p>
                      {label(operation.status)} · {label(operation.stage)} · {operation.calls} of 4
                      model calls used
                    </p>
                    {operation.error && <p className="field-error mt-2">{operation.error}</p>}
                    {operation.status === "failed" &&
                      operation.calls < 4 &&
                      operation.stage !== "rejected" && (
                        <Button
                          className="mt-3"
                          variant="outline"
                          onClick={() =>
                            retry.mutate({
                              params: {
                                path: {
                                  version_id: versionId,
                                  preparation_id: operation.id,
                                },
                              },
                            })
                          }
                          disabled={retry.isPending}
                        >
                          Retry preparation
                        </Button>
                      )}
                  </div>
                )}
                {prepare.error && <ErrorMessage error={prepare.error} />}{" "}
                {retry.error && <ErrorMessage error={retry.error} />}
              </div>
            </section>
          </div>
        </details>
        <details className="context-tool context-history-tool">
          <summary>
            <GitBranch size={15} aria-hidden="true" />
            <strong>History</strong>
            <span>{data.revisions.length} saved</span>
          </summary>
          <nav
            className="flex max-h-44 flex-wrap gap-4 overflow-auto border-t border-border p-5"
            aria-label="Context revision history"
          >
            {data.revisions.length ? (
              data.revisions.map((r) => (
                <Link
                  key={r.id}
                  to={route}
                  params={{ datasetId, versionId }}
                  search={{ revision: r.id, section }}
                  className={r.id === revision ? "tag" : "context-link"}
                  aria-current={r.id === revision ? "page" : undefined}
                >
                  Revision {r.number} · {r.state}
                  {r.id === currentId ? " · current" : ""}
                </Link>
              ))
            ) : (
              <p className="subtext">
                The first successful preparation creates a draft revision here.
              </p>
            )}
          </nav>
        </details>
      </div>
      {revision ? (
        <Review
          key={revision}
          location={{ datasetId, versionId, revision }}
          pinDraft={pinDraft}
          section={section}
          workspace={data}
          onCitation={(cite) => setSource({ id: cite.source_id, citation: cite })}
        />
      ) : null}
      {source && (
        <SourceViewer
          versionId={versionId}
          sourceId={source.id}
          citation={source.citation}
          close={() => setSource(null)}
        />
      )}
    </>
  );
}
