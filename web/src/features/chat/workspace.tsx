import { Link } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import { ArrowLeft, Plus } from "lucide-react";
import { conversationQuery, errorMessage } from "@/lib/api/client";
import { Button } from "@/components/ui/button";
import { ErrorMessage, Loading, RetryError } from "@/components/feedback";
import { InspectionLayout } from "@/components/inspection-layout";
import { PackInspector } from "@/features/context/pack-inspector";
import { matchesDataset, runListQuery } from "@/features/analysis-run/runs";
import { AnalysisStep, ConversationRun } from "./analysis";
import { useChatDraft } from "./composer";
import { Conversations, chatRoute } from "./conversations";
import { Transcript, useApplyContext } from "./transcript";
import { VerifiedResult, type VerifiedResultLocator } from "./verified-results";
import "./chat.css";

type Props = {
  datasetId: string;
  versionId: string;
  conversation?: string;
  run?: string;
  revision?: string;
  result?: VerifiedResultLocator;
};

export default function ChatWorkspace({ conversation, ...props }: Props) {
  return conversation ? (
    <Conversation key={conversation} {...props} conversation={conversation} />
  ) : (
    <Conversations key={props.revision ?? props.versionId} {...props} />
  );
}

function Conversation({
  datasetId,
  versionId,
  conversation: id,
  run,
  result,
}: Props & { conversation: string }) {
  const draft = useChatDraft(id);
  const params = { datasetId, versionId };
  const chat = useQuery({ ...conversationQuery(id), staleTime: 0 });
  const runs = useQuery(runListQuery(id, { offset: 0 }));
  const apply = useApplyContext(() => draft.form.setValue("mode", "chat"));
  if (chat.isPending) return <Loading>Opening saved conversation…</Loading>;
  if (!chat.data) return <RetryError query={chat} label="Retry conversation" />;
  const data = chat.data;
  if (data.version_id !== versionId)
    return (
      <ErrorMessage error={new Error("This conversation belongs to another dataset version.")} />
    );
  const latest = runs.data?.runs[0];
  const runId = run ?? result?.run ?? latest?.id;
  const current =
    latest?.context_revision_id === data.context_revision_id &&
    latest?.question_id === data.question_id
      ? latest
      : undefined;
  const selection = runs.data?.selection ?? null;
  const mismatch =
    selection &&
    (!matchesDataset(selection, datasetId, versionId) ||
      selection.context_revision_id !== data.context_revision_id ||
      selection.question_id !== data.question_id);
  const ready = runs.isSuccess && !mismatch && !chat.error && !apply.isPending;
  return (
    <>
      <h1 className="sr-only">Chat</h1>
      <InspectionLayout
        heading={
          <>
            <Link
              from={chatRoute}
              to="."
              search={{}}
              className="inline-flex items-center gap-2 text-xs text-muted-foreground hover:text-primary"
              aria-label="All conversations"
              title="All conversations"
            >
              <ArrowLeft size={16} aria-hidden="true" />
            </Link>
            <h2 className="panel-title">{data.title}</h2>
            <Button asChild variant="ghost" size="icon-sm">
              <Link
                from={chatRoute}
                to="."
                search={{}}
                aria-label="New conversation"
                title="New conversation"
                hash="chat-title"
              >
                <Plus size={16} aria-hidden="true" />
              </Link>
            </Button>
          </>
        }
        context={
          data.context_revision_id && (
            <PackInspector {...params} conversationId={id} revisionId={data.context_revision_id} />
          )
        }
        progress={
          runId
            ? {
                id: runId,
                content: (
                  <ConversationRun
                    key={runId}
                    runId={runId}
                    datasetId={datasetId}
                    chat={data}
                    selection={ready && current?.id === runId ? selection : null}
                  />
                ),
              }
            : undefined
        }
      >
        <section className="panel chat-thread" aria-label="Conversation">
          {(runs.error || (mismatch && !apply.isPending)) && (
            <div className="analysis-step">
              <p role="alert">
                {runs.error ? errorMessage(runs.error) : "The question or Context Pack changed."}
              </p>
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  void chat.refetch();
                  void runs.refetch();
                }}
              >
                Refresh
              </Button>
            </div>
          )}
          {ready && current && current.id !== runId && (
            <Link
              from={chatRoute}
              to="."
              search={{ conversation: id, run: current.id }}
              className="context-link p-3"
            >
              Follow latest run
            </Link>
          )}
          {ready && !result && (
            <AnalysisStep
              chat={data}
              selection={selection}
              datasetId={datasetId}
              key={data.question_id ?? data.context_revision_id}
              hasCurrentRun={!!current}
            />
          )}
          {chat.error && <RetryError query={chat} label="Reload conversation" />}
          {data.newer_context_available && (
            <p className="chat-notice">
              A newer context revision exists. This chat keeps its selected revision. Start a new
              chat to use the newer context.
            </p>
          )}
          {result && (
            <VerifiedResult
              key={result.id}
              {...params}
              conversation={id}
              selected={result}
              attachments={draft.attachments}
            />
          )}
          <Transcript
            query={chat}
            params={params}
            draft={draft}
            showEmpty={!result}
            apply={apply}
          />
        </section>
      </InspectionLayout>
    </>
  );
}
