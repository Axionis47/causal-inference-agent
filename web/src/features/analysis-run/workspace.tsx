import { useState } from "react";
import { Link, useNavigate } from "@tanstack/react-router";
import { useMutation } from "@tanstack/react-query";
import { ErrorMessage } from "@/components/feedback";
import { Button } from "@/components/ui/button";
import { api, client, errorMessage, queryClient } from "@/lib/api/client";
import type { components } from "@/lib/api/schema";
import { DesignInspector, type InspectorSection } from "./design";
import { EvidenceBrowser } from "./evidence";
import { ExecutionStatus, useExecution } from "./execution";

const route = "/datasets/$datasetId/analysis-runs/$versionId" as const;
type StartInput = components["schemas"]["StartInput"];
const sections: [InspectorSection, string][] = [
  ["overview", "Overview"],
  ["policy", "Policy"],
  ["coding", "Coding"],
  ["evidence", "Evidence"],
  ["events", "Events"],
];

class StartError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

function RunInspector({
  runId,
  datasetId,
  versionId,
  conversation,
  section,
  evidence,
  policyRevision,
  onSelect,
}: {
  runId: string;
  datasetId: string;
  versionId: string;
  conversation?: string;
  section: InspectorSection;
  evidence?: string;
  policyRevision?: number;
  onSelect: (key: string) => void;
}) {
  const detail = api.useQuery("get", "/api/analysis-runs/{run_id}", {
    params: { path: { run_id: runId } },
  });
  const live = detail.data?.capability_scope === "live-experiment-1";
  const execution = useExecution(
    runId,
    live && ["overview", "coding", "events"].includes(section),
  );
  if (detail.isPending) return <p role="status">Loading Analysis Run…</p>;
  if (detail.error) return <ErrorMessage error={detail.error} />;
  if (!detail.data) return null;
  const run = detail.data;
  if (
    run.version_id !== versionId ||
    run.dataset_id !== datasetId ||
    (conversation && run.conversation_id !== conversation)
  ) {
    return (
      <p role="alert">
        This Analysis Run does not belong to the selected workspace.
      </p>
    );
  }
  return (
    <section
      className="min-w-0 rounded border"
      aria-label="Analysis Run inspector"
    >
      <header className="space-y-2 p-3 sm:p-4">
        <h2 className="font-semibold">Run Inspector</h2>
        <p className="hidden whitespace-pre-wrap break-words text-sm sm:block">{run.question}</p>
        <details className="group text-sm sm:hidden">
          <summary className="flex cursor-pointer list-none items-start justify-between gap-2">
            <span className="line-clamp-2 break-words group-open:hidden">{run.question}</span>
            <span className="hidden group-open:inline">Question</span>
            <span className="shrink-0 text-muted-foreground" aria-hidden="true">
              <span className="group-open:hidden">+</span>
              <span className="hidden group-open:inline">−</span>
            </span>
          </summary>
          <p className="mt-1 whitespace-pre-wrap break-words">{run.question}</p>
        </details>
        <p className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground">
          <span>Dataset version {run.dataset_version_number}</span>
          <span>Context Pack revision {run.context_revision_number}</span>
        </p>
      </header>
      <nav
        className="grid grid-cols-3 gap-1 border-y bg-secondary/30 p-1 text-sm sm:grid-cols-5"
        aria-label="Run inspector views"
      >
        {sections.map(([value, label]) => (
          <Link
            key={value}
            to={route}
            params={{ datasetId, versionId }}
            search={{
              conversation,
              run: runId,
              section: value,
              policyRevision,
              evidence: value === "evidence" ? evidence : undefined,
            }}
            aria-current={section === value ? "page" : undefined}
            className="rounded-sm py-2 text-center text-muted-foreground hover:bg-secondary hover:text-foreground aria-[current=page]:bg-secondary aria-[current=page]:font-semibold aria-[current=page]:text-primary"
          >
            {label}
          </Link>
        ))}
      </nav>
      <div className="min-w-0 space-y-3 p-3 sm:p-4">
        <DesignInspector
          datasetId={datasetId}
          versionId={versionId}
          conversation={conversation}
          runId={runId}
          section={section}
          policyRevision={policyRevision}
          executionState={execution.data?.state}
        />
        {live && (section === "overview" || section === "coding") ? (
          <ExecutionStatus
            query={execution}
            runId={runId}
            datasetId={datasetId}
            versionId={versionId}
            conversation={run.conversation_id}
          />
        ) : null}
        {section === "evidence" ? (
          <div id="run-frozen-evidence" className="min-w-0 space-y-3 scroll-mt-56 sm:scroll-mt-40">
            <details className="rounded border p-3 text-sm">
              <summary className="cursor-pointer font-medium">Pinned Input Identities</summary>
              <dl className="mt-2 grid gap-2 sm:grid-cols-2">
                <div className="sm:col-span-2">
                  <dt>Run ID</dt>
                  <dd className="break-all text-muted-foreground" translate="no">{run.id}</dd>
                </div>
                <div>
                  <dt>Dataset SHA-256</dt>
                  <dd className="break-all text-muted-foreground" translate="no">{run.dataset_sha256}</dd>
                </div>
                <div>
                  <dt>Context Pack SHA-256</dt>
                  <dd className="break-all text-muted-foreground" translate="no">{run.context_sha256}</dd>
                </div>
              </dl>
            </details>
            <EvidenceBrowser runId={runId} selected={evidence} onSelect={onSelect} />
          </div>
        ) : null}
      </div>
    </section>
  );
}

export function AnalysisRunWorkspace({
  datasetId,
  versionId,
  conversation,
  run,
  section,
  evidence,
  policyRevision,
}: {
  datasetId: string;
  versionId: string;
  conversation?: string;
  run?: string;
  section?: InspectorSection;
  evidence?: string;
  policyRevision?: number;
}) {
  const navigate = useNavigate();
  const params = { datasetId, versionId };
  const [offset, setOffset] = useState(0);
  const [retryInput, setRetryInput] = useState<StartInput>();
  const list = api.useQuery(
    "get",
    "/api/analysis-runs",
    {
      params: { query: { conversation_id: conversation ?? "", offset } },
    },
    { enabled: Boolean(conversation), staleTime: 0 },
  );
  const start = useMutation({
    mutationFn: async (body: StartInput) => {
      const result = await client.POST("/api/analysis-runs", { body });
      if (!result.data)
        throw new StartError(
          errorMessage(result.error),
          result.response.status,
        );
      return result.data;
    },
    onSuccess: () =>
      queryClient.invalidateQueries({
        queryKey: ["get", "/api/analysis-runs"],
      }),
  });
  const selection = list.data?.selection;
  if (
    selection &&
    (selection.dataset_id !== datasetId || selection.version_id !== versionId)
  ) {
    return (
      <p role="alert">
        This Conversation does not belong to the selected Dataset version.
      </p>
    );
  }
  return (
    <div className="space-y-4">
      <h1 className="text-xl font-semibold">Analysis Runs</h1>
      {!conversation ? (
        <p>
          Open a saved conversation to start Analysis for its applied Question.
        </p>
      ) : null}
      {conversation && list.isPending ? (
        <p role="status">Loading the applied selection…</p>
      ) : null}
      {list.error ? <ErrorMessage error={list.error} /> : null}
      {start.error ? <ErrorMessage error={start.error} /> : null}
      {list.data && !selection ? (
        <p>
          Apply a Context Pack with a finalized Question before starting
          Analysis.
        </p>
      ) : null}
      {selection && conversation ? (
        <section
          className="space-y-3 rounded border p-4"
          aria-label="Applied selection"
        >
          <h2 className="font-semibold">Applied Question</h2>
          <p className="whitespace-pre-wrap break-words">
            {selection.question}
          </p>
          <p className="text-sm text-muted-foreground">
            Dataset version {selection.dataset_version_number} · Context Pack
            revision {selection.context_revision_number}
          </p>
          <Button
            disabled={start.isPending}
            onClick={() => {
              const body = retryInput ?? {
                conversation_id: conversation,
                submission_id: crypto.randomUUID(),
                expected_selection_fingerprint: selection.fingerprint,
              };
              setRetryInput(body);
              start.mutate(body, {
                onSuccess: (saved) => {
                  setRetryInput(undefined);
                  void navigate({
                    to: route,
                    params,
                    search: { conversation, run: saved.id },
                  });
                },
                onError: (error) => {
                  if (error instanceof StartError && error.status === 409) {
                    setRetryInput(undefined);
                    void list.refetch();
                  }
                },
              });
            }}
          >
            {start.isPending
              ? "Starting Analysis…"
              : retryInput
                ? "Retry Start Analysis"
                : "Start Analysis"}
          </Button>
        </section>
      ) : null}
      {list.data?.runs.length ? (
        <section className="space-y-2" aria-label="Saved Analysis Runs">
          <h2 className="font-semibold">Saved Runs</h2>
          <ul className="flex flex-wrap gap-x-4 gap-y-2">
            {list.data.runs.map((entry) => (
              <li key={entry.id}>
                <Link
                  to={route}
                  params={params}
                  search={{ conversation, run: entry.id }}
                  aria-current={entry.id === run ? "page" : undefined}
                  className="text-primary underline underline-offset-2"
                >
                  Run {entry.id.slice(0, 8)}
                </Link>
              </li>
            ))}
          </ul>
          {list.data.next_offset !== null ? (
            <Button
              variant="outline"
              onClick={() => setOffset(list.data?.next_offset ?? 0)}
            >
              Older Runs
            </Button>
          ) : null}
          {offset ? (
            <Button variant="ghost" onClick={() => setOffset(0)}>
              Newest Runs
            </Button>
          ) : null}
        </section>
      ) : null}
      {run ? (
        <RunInspector
          key={run}
          runId={run}
          datasetId={datasetId}
          versionId={versionId}
          conversation={conversation}
          section={section ?? (evidence ? "evidence" : policyRevision ? "policy" : "overview")}
          evidence={evidence}
          policyRevision={policyRevision}
          onSelect={(key) => {
            void navigate({
              to: route,
              params,
              search: { conversation, run, section: "evidence", evidence: key, policyRevision },
            });
          }}
        />
      ) : null}
    </div>
  );
}
