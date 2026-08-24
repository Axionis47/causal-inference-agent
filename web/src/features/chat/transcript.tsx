import { useLayoutEffect, useRef } from "react";
import { useWatch } from "react-hook-form";
import { Link } from "@tanstack/react-router";
import { MessageSquare } from "lucide-react";
import { api, conversationQuery, invalidateContext, queryClient } from "@/lib/api/client";
import { invalidateRunList, runRoute } from "@/features/analysis-run/runs";
import type { components } from "@/lib/api/schema";
import { ErrorMessage } from "@/components/feedback";
import { Button } from "@/components/ui/button";
import { BriefDetails, entrySection } from "@/features/context/analysis-brief";
import { Composer, type ChatDraft } from "./composer";
import { Thinking } from "./thinking";
import { ArtifactCard } from "./artifact";

type Chat = components["schemas"]["ConversationDetail"];
type Turn = components["schemas"]["TurnView"];

export function useApplyContext(onApplied: () => void) {
  return api.useMutation(
    "post",
    "/api/conversations/{conversation_id}/turns/{turn_id}/apply-context",
    {
      onSuccess: async (updated) => {
        onApplied();
        queryClient.setQueryData(conversationQuery(updated.id).queryKey, updated);
        await Promise.all([invalidateRunList(updated.id), invalidateContext(updated.version_id)]);
      },
    },
  );
}

type Props = {
  query: { data: Chat; isError: boolean; refetch: () => Promise<unknown> };
  params: { datasetId: string; versionId: string };
  draft: ChatDraft;
  showEmpty: boolean;
  apply: ReturnType<typeof useApplyContext>;
};

export function Transcript({ query, params, draft, showEmpty, apply }: Props) {
  const { data: chat, refetch: refresh } = query;
  const { id, turns } = chat;
  const mode = useWatch({ control: draft.form.control, name: "mode" });
  const retry = api.useMutation(
    "post",
    "/api/conversations/{conversation_id}/turns/{turn_id}/retry",
    { onSuccess: () => refresh() },
  );
  const pending = turns.find(({ status }) => status === "queued" || status === "running");
  const busy = query.isError || !!pending || retry.isPending || apply.isPending;
  const artifacts = new Map(chat.artifacts.map((item) => [item.turn_id, item]));
  const transcript = useRef<HTMLDivElement>(null);
  const followLatest = useRef(true);

  function scrollToLatest() {
    const node = transcript.current;
    if (followLatest.current && node) node.scrollTop = node.scrollHeight;
  }
  useLayoutEffect(scrollToLatest, [turns]);

  function request(turn: Turn) {
    return { params: { path: { conversation_id: id, turn_id: turn.id } } };
  }

  function contextLink(label: string, revision?: string | null, section = "dataset") {
    return (
      <Link
        className="context-link block"
        to="/datasets/$datasetId/context/$versionId"
        params={params}
        search={{
          revision: revision ?? undefined,
          section,
          fromConversation: id,
        }}
      >
        {label}
      </Link>
    );
  }

  function renderProposal(turn: Turn) {
    const { reply, applied_revision_id: applied, context_revision_id: revision } = turn;
    const edits = reply?.context_edits;
    const brief = reply?.analysis_brief;
    if (!edits?.length && !brief) return null;
    const canApply =
      !applied && revision === chat.context_revision_id && turn.question_id === chat.question_id;
    const title =
      (applied ? "Applied " : "Proposed ") + (edits?.length ? "context changes" : "question");
    const applying = apply.isPending && apply.variables.params.path.turn_id === turn.id;
    return (
      <section
        className="chat-artifact space-y-3"
        aria-label={title}
        id={"proposal-" + turn.id}
        tabIndex={-1}
      >
        <h3 className="panel-title">{title}</h3>
        {!!edits?.length && (
          <ul className="analysis-list">
            {edits.map(({ key, action, statement, reason }, index) => (
              <li key={index} id={`context-change-${turn.id}-${index}`} className="scroll-mt-4">
                <strong>
                  {action}: {key}
                </strong>
                <p>{statement?.value ?? reason}</p>
                {statement?.qualifications && <p className="subtext">{statement.qualifications}</p>}
              </li>
            ))}
          </ul>
        )}
        {brief && (
          <details open={canApply}>
            <summary>
              {applied ? "Original proposed question" : "Proposed analysis question"}
            </summary>
            {canApply && (
              <p className="subtext mt-2">
                {edits?.length
                  ? "Applying saves the question and context together."
                  : "This keeps the same Context Pack."}{" "}
                Analysis starts separately.
              </p>
            )}
            <BriefDetails
              brief={brief}
              proposalId={turn.id}
              location={{
                ...params,
                fromConversation: id,
                revision: revision ?? null,
              }}
            />
          </details>
        )}
        {applied ? (
          contextLink("Inspect saved revision", applied)
        ) : canApply ? (
          <Button disabled={busy} onClick={() => apply.mutate(request(turn))}>
            {applying ? "Applying…" : "Apply changes"}
          </Button>
        ) : (
          <p className="subtext">
            The question or context changed. Discuss a new proposal before applying.
          </p>
        )}
      </section>
    );
  }

  function renderTurn(turn: Turn) {
    const { reply, script_attempts: attempts } = turn;
    const contextKey = reply?.context_keys?.[0];
    const artifact = artifacts.get(turn.id);
    return (
      <article className="chat-turn" key={turn.id}>
        <div className="chat-user">
          <div className="eyebrow">
            YOU / {String(turn.number).padStart(2, "0")}
            {turn.mode === "context" && " / UPDATE CONTEXT"}
          </div>
          <p className="whitespace-pre-wrap mt-3">{turn.text}</p>
        </div>
        <div className="chat-assistant space-y-3">
          <div className="eyebrow">ASSISTANT</div>
          {turn === pending && <Thinking conversationId={id} turn={turn} onComplete={refresh} />}
          {turn.error && (
            <p role="alert" className="field-error">
              {turn.error}
            </p>
          )}
          {turn.retryable && (
            <Button variant="outline" disabled={busy} onClick={() => retry.mutate(request(turn))}>
              Retry this turn
            </Button>
          )}
          {reply && <p className="whitespace-pre-wrap">{reply.text}</p>}
          {contextKey &&
            contextLink(
              "View supporting context",
              turn.context_revision_id,
              entrySection(contextKey),
            )}
          {reply?.analysis_references?.map((ref, index, refs) => (
            <Link
              key={ref}
              className="context-link block"
              to={runRoute}
              params={params}
              search={{ conversation: id, run: ref.split(".")[1] }}
            >
              Inspect supporting analysis{refs.length > 1 && ` ${index + 1}`}
            </Link>
          ))}
          {renderProposal(turn)}
          {artifact && (
            <ArtifactCard artifact={artifact} conversationId={id} attachments={draft.attachments} />
          )}
          {attempts.length > 0 && (
            <details>
              <summary className="cursor-pointer">
                Visualization attempts ({attempts.length})
              </summary>
              <ol className="mt-3 space-y-3">
                {attempts.map(({ step, ok, stderr }) => (
                  <li key={step}>
                    <strong>
                      Script {step}: {ok ? "succeeded" : "failed"}
                    </strong>
                    {stderr && (
                      <pre className="whitespace-pre-wrap break-words text-xs mt-2">{stderr}</pre>
                    )}
                  </li>
                ))}
              </ol>
            </details>
          )}
        </div>
      </article>
    );
  }

  return (
    <>
      <div
        className="chat-transcript"
        hidden={!showEmpty && !turns.length}
        ref={transcript}
        onScroll={({ currentTarget: node }) => {
          followLatest.current = node.scrollHeight - node.scrollTop - node.clientHeight < 80;
        }}
        onLoadCapture={scrollToLatest}
        tabIndex={0}
        role="region"
        aria-label="Conversation messages"
      >
        {showEmpty && !turns.length && (
          <div className="chat-empty">
            <MessageSquare size={25} aria-hidden="true" />
            <h3>{mode === "context" ? "Describe your question" : "Explore your data"}</h3>
            <p>
              {mode === "context"
                ? "Say what changed, who it affected, and which outcome matters."
                : "Ask a question, compare groups, or request a chart."}
            </p>
          </div>
        )}
        {turns.map(renderTurn)}
      </div>
      {retry.error && <ErrorMessage error={retry.error} />}
      {apply.error && <ErrorMessage error={apply.error} />}
      <Composer
        chat={chat}
        draft={draft}
        mode={mode}
        busy={busy}
        onSent={async () => {
          followLatest.current = true;
          await refresh();
        }}
      />
    </>
  );
}
