import { useState } from "react";
import { QuestionEditor } from "./question-editor";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Link, useNavigate } from "@tanstack/react-router";
import { ArrowUpRight, LoaderCircle, Play, RotateCcw } from "lucide-react";
import { ErrorMessage, Loading } from "@/components/feedback";
import { Button } from "@/components/ui/button";
import { RunProgress } from "@/features/analysis-run/progress";
import {
  SelectionChanged,
  refreshSelection,
  invalidateRunList,
  matchesRun,
  runQuery,
  runRoute,
} from "@/features/analysis-run/runs";
import { client, errorMessage, queryClient } from "@/lib/api/client";
import type { components } from "@/lib/api/schema";
import { chatRoute } from "./conversations";

type Selection = components["schemas"]["SelectionPreview"];
type Chat = components["schemas"]["ConversationDetail"];

function StartAnalysis({
  conversation,
  selection,
  repeat = false,
}: {
  conversation: string;
  selection: Selection;
  repeat?: boolean;
}) {
  const navigate = useNavigate({ from: chatRoute });
  const start = useMutation({
    mutationFn: async (submissionId: string) => {
      const result = await client.POST("/api/analysis-runs", {
        body: {
          conversation_id: conversation,
          submission_id: submissionId,
          expected_selection_fingerprint: selection.fingerprint,
        },
      });
      if (result.response.status === 409)
        throw new SelectionChanged(errorMessage(result.error));
      if (!result.data) throw new Error(errorMessage(result.error));
      return result.data;
    },
    onError: async (error) => {
      if (error instanceof SelectionChanged)
        await refreshSelection(conversation);
    },
    onSuccess: (saved) => {
      queryClient.setQueryData(runQuery(saved.id).queryKey, saved);
      void invalidateRunList(conversation);
    },
  });
  // A lost response may already have created a run. Replay only this exact selection.
  const retry = start.isError && !(start.error instanceof SelectionChanged);
  const pending = start.isPending || start.isSuccess;
  const Icon = pending ? LoaderCircle : retry || repeat ? RotateCcw : Play;
  return (
    <div className="space-y-2">
      {start.error && <ErrorMessage error={start.error} />}
      {selection.live_execution && (
        <p className="text-xs text-muted-foreground">
          Verified code can run on this dataset without another prompt.
        </p>
      )}
      <Button
        type="button"
        variant={repeat ? "outline" : "default"}
        disabled={pending}
        onClick={() =>
          start.mutate(retry ? start.variables : crypto.randomUUID(), {
            onSuccess: (saved) => {
              void navigate({
                to: ".",
                search: { conversation, run: saved.id },
                resetScroll: false,
              });
            },
          })
        }
      >
        <Icon
          aria-hidden="true"
          className={
            pending ? "animate-spin motion-reduce:animate-none" : undefined
          }
        />
        {pending
          ? "Starting…"
          : retry
            ? "Retry start"
            : repeat
              ? "Run again"
              : "Start Analysis"}
      </Button>
    </div>
  );
}

export function ConversationRun({
  runId,
  datasetId,
  chat,
  selection,
}: {
  runId: string;
  datasetId: string;
  chat: Chat;
  selection?: Selection | null;
}) {
  const query = useQuery(runQuery(runId));
  if (query.isPending) return <Loading>Opening run…</Loading>;
  if (query.error || !query.data) return <ErrorMessage error={query.error} />;
  const run = query.data;
  if (!matchesRun(run, datasetId, chat.version_id, chat.id))
    return <p role="alert">This run belongs to a different conversation.</p>;
  return (
    <div className="space-y-4">
      <div>
        <p className="whitespace-pre-wrap [overflow-wrap:anywhere]">
          {run.question}
        </p>
        <p className="subtext">
          Dataset v{run.dataset_version_number} · Context r
          {run.context_revision_number}{" "}
          {run.question_revision && " · Question " + run.question_revision}
        </p>
      </div>
      <RunProgress
        run={run}
        afterRun={
          selection && (
            <StartAnalysis
              key={selection.fingerprint}
              conversation={chat.id}
              selection={selection}
              repeat={selection.fingerprint === run.selection_sha256}
            />
          )
        }
      />
      <Link
        to={runRoute}
        params={{ datasetId, versionId: chat.version_id }}
        search={{ conversation: chat.id, run: run.id }}
        className="inline-flex items-center gap-1 text-xs text-primary hover:underline"
      >
        Inspect run <ArrowUpRight size={14} aria-hidden="true" />
      </Link>
    </div>
  );
}

export function AnalysisStep({
  chat,
  selection,
  datasetId,
  hasCurrentRun,
}: {
  chat: Chat;
  selection: Selection | null;
  datasetId: string;
  hasCurrentRun: boolean;
}) {
  const [editing, setEditing] = useState(false);
  if (!chat.context_revision_id)
    return (
      <div className="analysis-step">
        <p>This chat uses only the dataset. Analysis needs a Context Pack.</p>
        <Link
          className="context-link"
          to="/datasets/$datasetId/context/$versionId"
          params={{ datasetId, versionId: chat.version_id }}
          search={{ section: "dataset", fromConversation: chat.id }}
        >
          Open context
        </Link>
      </div>
    );
  if (editing)
    return (
      <div className="analysis-step">
        <QuestionEditor
          chat={chat}
          initial={selection?.question ?? ""}
          close={() => setEditing(false)}
        />
      </div>
    );
  const edit = (
    <Button variant="outline" size="sm" onClick={() => setEditing(true)}>
      {selection ? "Edit question" : "Set analysis question"}
    </Button>
  );

  if (!selection) {
    const proposal = [...chat.turns]
      .reverse()
      .find(
        (turn) =>
          turn.reply?.analysis_brief &&
          !turn.applied_revision_id &&
          turn.question_id === chat.question_id &&
          turn.context_revision_id === chat.context_revision_id,
      );
    return (
      <div className="analysis-step">
        <p>
          {proposal
            ? "Review the proposed question before starting analysis."
            : "What effect do you want to measure?"}
        </p>
        {proposal && (
          <Button
            variant="outline"
            size="sm"
            onClick={() =>
              document.getElementById("proposal-" + proposal.id)?.focus()
            }
          >
            Review proposal
          </Button>
        )}
        {edit}
      </div>
    );
  }
  return (
    <section className="analysis-step" aria-label="Applied question">
      <div className="min-w-0">
        <div className="mb-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
          <span className="text-primary">Applied question</span>
          <span>
            Dataset v{selection.dataset_version_number} · Context r
            {selection.context_revision_number}
            {selection.question_revision &&
              " · Question " + selection.question_revision}
          </span>
        </div>
        <p className="whitespace-pre-wrap text-sm [overflow-wrap:anywhere]">
          {selection.question}
        </p>
      </div>
      {edit}
      {!hasCurrentRun && (
        <StartAnalysis
          key={selection.fingerprint}
          conversation={chat.id}
          selection={selection}
        />
      )}
    </section>
  );
}
