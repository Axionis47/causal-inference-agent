import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import { ErrorMessage } from "@/components/feedback";
import { Button } from "@/components/ui/button";
import { DesignInspector, RunJournal, type DesignSection } from "./design";
import { IdentityDetails } from "@/components/identity-details";
import { EvidenceBrowser } from "./evidence";
import { InspectionLayout } from "@/components/inspection-layout";
import { PackInspector } from "@/features/context/pack-inspector";
import { RunProgress } from "./progress";
import { matchesDataset, matchesRun, runListQuery, runQuery, runRoute } from "./runs";

type InspectorSection = DesignSection | "events" | "evidence";
type WorkspaceProps = {
  datasetId: string;
  versionId: string;
  conversation?: string;
  run?: string;
  section?: InspectorSection;
  evidence?: string;
  policyRevision?: number;
};
const sections: [InspectorSection, string][] = [
  ["overview", "Overview"],
  ["policy", "Policy"],
  ["coding", "Coding"],
  ["evidence", "Evidence"],
  ["events", "Events"],
];

function RunInspector({
  datasetId,
  versionId,
  conversation,
  run: runId,
  evidence,
  policyRevision,
  section = evidence ? "evidence" : policyRevision ? "policy" : "overview",
}: WorkspaceProps & { run: string }) {
  const detail = useQuery(runQuery(runId));
  if (detail.isPending) return <p role="status">Loading Analysis Run…</p>;
  if (detail.error) return <ErrorMessage error={detail.error} />;
  if (!detail.data) return null;
  const run = detail.data;
  if (!matchesRun(run, datasetId, versionId, conversation)) {
    return <p role="alert">This Analysis Run does not belong to the selected workspace.</p>;
  }
  return (
    <InspectionLayout
      heading={<h2 className="panel-title">Run Inspector</h2>}
      progress={{ id: run.id, content: <RunProgress key={run.id} run={run} /> }}
    >
      <section className="min-w-0 rounded border" aria-label="Analysis Run inspector">
        <nav
          className="grid grid-cols-3 gap-1 border-y bg-secondary/30 p-1 text-sm sm:grid-cols-5"
          aria-label="Run inspector views"
        >
          {sections.map(([value, label]) => (
            <Link
              key={value}
              from={runRoute}
              to="."
              search={(search) => ({
                ...search,
                section: value,
                evidence: value === "evidence" ? evidence : undefined,
              })}
              resetScroll={false}
              aria-current={section === value ? "page" : undefined}
              className="rounded-sm py-2 text-center text-muted-foreground hover:bg-secondary hover:text-foreground aria-[current=page]:bg-secondary aria-[current=page]:font-semibold aria-[current=page]:text-primary"
            >
              {label}
            </Link>
          ))}
        </nav>
        <header className="space-y-2 p-3 sm:p-4">
          {section !== "overview" ? (
            <>
              <p className="hidden whitespace-pre-wrap break-words text-sm sm:block">
                {run.question}
              </p>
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
            </>
          ) : (
            <>
              <h3 className="font-medium">
                Frozen Context Pack · Dataset version {run.dataset_version_number}
              </h3>
              <PackInspector
                datasetId={datasetId}
                versionId={versionId}
                revisionId={run.context_revision_id}
                conversationId={run.conversation_id}
              />
            </>
          )}
        </header>
        <div className="min-w-0 space-y-3 p-3 sm:p-4">
          {section === "events" ? (
            <RunJournal runId={runId} />
          ) : section === "evidence" ? (
            <>
              <IdentityDetails
                summary="Pinned Input Identities"
                values={[
                  ["Run ID", run.id],
                  ["Dataset SHA-256", run.dataset_sha256],
                  ["Context Pack SHA-256", run.context_sha256],
                ]}
              />
              <EvidenceBrowser runId={runId} selected={evidence} />
            </>
          ) : (
            <DesignInspector runId={runId} section={section} policyRevision={policyRevision} />
          )}
        </div>
      </section>
    </InspectionLayout>
  );
}

export default function AnalysisRunWorkspace(props: WorkspaceProps) {
  const { datasetId, versionId, conversation, run } = props;
  const params = { datasetId, versionId };
  const [offset, setOffset] = useState(0);
  const list = useQuery(runListQuery(conversation, { offset }));
  const selection = list.data?.selection;
  if (selection && !matchesDataset(selection, datasetId, versionId)) {
    return <p role="alert">This Conversation does not belong to the selected Dataset version.</p>;
  }
  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-xl font-semibold">Analysis Runs</h1>
        <Link
          to="/datasets/$datasetId/chat/$versionId"
          params={params}
          search={{ conversation, run }}
          className="context-link"
        >
          {conversation ? "Back to chat" : "Open conversations"}
        </Link>
      </header>
      {conversation && list.isPending && <p role="status">Loading runs…</p>}
      {list.error && <ErrorMessage error={list.error} />}
      {!run && !conversation && <p>Choose a conversation to see its saved runs.</p>}
      {!run && list.data && !list.data.runs.length && !offset && (
        <p>No saved runs yet. Start an analysis in Chat.</p>
      )}
      {conversation && list.data && (list.data.runs.length > 0 || offset > 0) && (
        <details key={run ? "saved" : "list"} open={!run}>
          <summary className="cursor-pointer text-sm text-primary hover:underline">
            Saved runs
          </summary>
          <section className="mt-3 space-y-2" aria-label="Saved Analysis Runs">
            <ul className="flex flex-wrap gap-x-4 gap-y-2">
              {list.data.runs.map((entry) => (
                <li key={entry.id}>
                  <Link
                    from={runRoute}
                    to="."
                    search={{ conversation, run: entry.id }}
                    aria-current={entry.id === run ? "page" : undefined}
                    className="text-primary underline underline-offset-2"
                  >
                    {new Date(entry.created_at).toLocaleString(undefined, {
                      dateStyle: "medium",
                      timeStyle: "short",
                    })}{" "}
                    · {entry.id.slice(0, 8)}
                  </Link>
                </li>
              ))}
            </ul>
            {list.data.next_offset !== null ? (
              <Button variant="outline" onClick={() => setOffset(list.data?.next_offset ?? 0)}>
                Older Runs
              </Button>
            ) : null}
            {offset ? (
              <Button variant="ghost" onClick={() => setOffset(0)}>
                Newest Runs
              </Button>
            ) : null}
          </section>
        </details>
      )}
      {run && <RunInspector key={run} {...props} run={run} />}
    </div>
  );
}
