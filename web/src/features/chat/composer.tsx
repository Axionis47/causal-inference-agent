import { useRef } from "react";
import { useForm, useWatch } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { useMutation } from "@tanstack/react-query";
import { useBlocker } from "@tanstack/react-router";
import { ChartColumn, FileCheck, Send, X } from "lucide-react";
import { client, errorMessage, queryClient } from "@/lib/api/client";
import type { components } from "@/lib/api/schema";
import { Button } from "@/components/ui/button";
import { ErrorMessage } from "@/components/feedback";
import { attachmentLimit, attachmentSchema, type Attachment } from "./artifact";
import { ArtifactLibrary } from "./artifact-library";

const modes = ["chat", "context"] as const;
const schema = z.object({
  mode: z.enum(modes),
  selected: z.array(attachmentSchema).max(attachmentLimit),
  text: z
    .string()
    .trim()
    .min(1, "Write a message before sending.")
    .max(8000, "Use at most 8,000 characters."),
});

type Message = z.infer<typeof schema>;
const empty: Message = { text: "", mode: "chat", selected: [] };

// Only the navigation snapshot lives in the cache. The form owns the mounted draft.
queryClient.setQueryDefaults(["chat-draft"], { gcTime: Infinity });

export function useChatDraft(conversationId: string) {
  const draftKey = ["chat-draft", conversationId] as const;
  const form = useForm<Message>({
    resolver: zodResolver(schema),
    defaultValues: queryClient.getQueryData<Message>(draftKey) ?? empty,
  });
  const selected = useWatch({ control: form.control, name: "selected" });
  function toggle(item: Attachment) {
    const rest = selected.filter((entry) => entry.id !== item.id);
    if (rest.length !== selected.length) form.setValue("selected", rest);
    else if (selected.length < attachmentLimit) form.setValue("selected", [...selected, item]);
  }
  const clearDraft = () => queryClient.removeQueries({ queryKey: draftKey, exact: true });
  const hasContent = () => Boolean(form.getValues("text") || form.getValues("selected").length);
  useBlocker({
    shouldBlockFn: ({ current, next }) => {
      const { search } = next;
      const keepingDraft =
        ("conversation" in search && search.conversation === conversationId) ||
        ("fromConversation" in search && search.fromConversation === conversationId);
      if (keepingDraft) {
        if (next.pathname !== current.pathname)
          queryClient.setQueryData(draftKey, form.getValues());
        return false;
      }
      if (hasContent() && !window.confirm("Discard your unsent message?")) return true;
      clearDraft();
      return false;
    },
    enableBeforeUnload: hasContent,
  });
  return { form, clearDraft, attachments: { selected, toggle } };
}

export type ChatDraft = ReturnType<typeof useChatDraft>;

export function Composer({
  chat,
  draft: { form, clearDraft, attachments },
  mode,
  busy,
  onSent,
}: {
  chat: components["schemas"]["ConversationDetail"];
  draft: ChatDraft;
  mode: Message["mode"];
  busy: boolean;
  onSent: () => Promise<void>;
}) {
  const submission = useRef<{
    signature: string;
    id: string;
    expectedTurn: number;
  } | null>(null);
  const textError = form.formState.errors.text;
  const send = useMutation({
    mutationFn: async ({ text, selected, mode }: Message) => {
      const message = {
        text,
        mode,
        artifact_ids: selected.filter((item) => item.kind === "exploration").map((item) => item.id),
        analysis_ids: selected.filter((item) => item.kind === "analysis").map((item) => item.id),
      };
      const signature = JSON.stringify(message);
      if (submission.current?.signature !== signature)
        submission.current = {
          signature,
          id: crypto.randomUUID(),
          expectedTurn: chat.turns.at(-1)?.number ?? 0,
        };
      const result = await client.POST("/api/conversations/{conversation_id}/turns", {
        params: { path: { conversation_id: chat.id } },
        body: {
          ...message,
          expected_turn: submission.current.expectedTurn,
          submission_id: submission.current.id,
        },
      });
      if (result.error) {
        // A rejected stale request can be resubmitted after a refresh. Ambiguous
        // network failures keep their original identity and expected turn.
        if (result.response.status === 409) submission.current = null;
        throw new Error(errorMessage(result.error));
      }
    },
    onSuccess: async () => {
      form.reset(empty);
      clearDraft();
      submission.current = null;
      await onSent();
    },
  });
  const disabled = busy || send.isPending;
  return (
    <form
      className="chat-composer @container"
      onSubmit={form.handleSubmit((values) => {
        if (!disabled) send.mutate(values);
      })}
    >
      {attachments.selected.length > 0 && (
        <ul className="mb-2 flex flex-wrap gap-1.5" aria-label="Attached artifacts">
          {attachments.selected.map((item) => {
            const Icon = item.kind === "analysis" ? FileCheck : ChartColumn;
            return (
              <li key={item.id} className="min-w-0 max-w-full">
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  className="max-w-full"
                  title={item.title}
                  aria-label={`Remove ${item.title}`}
                  onClick={() => attachments.toggle(item)}
                  disabled={send.isPending}
                >
                  <Icon aria-hidden="true" />
                  <span className="max-w-[28ch] truncate">{item.title}</span>
                  <X aria-hidden="true" />
                </Button>
              </li>
            );
          })}
        </ul>
      )}
      <label htmlFor="chat-message" className="sr-only">
        Your message
      </label>
      <textarea
        id="chat-message"
        className="context-input"
        rows={2}
        placeholder={
          mode === "context"
            ? "Propose a question or change to the Context Pack…"
            : "Ask about your data or request a chart…"
        }
        autoComplete="off"
        readOnly={send.isPending}
        aria-invalid={!!textError}
        aria-describedby={textError ? "message-error" : "message-hint"}
        {...form.register("text")}
        onKeyDown={(event) => {
          if (
            event.key === "Enter" &&
            !event.shiftKey &&
            !event.nativeEvent.isComposing &&
            event.keyCode !== 229
          ) {
            event.preventDefault();
            if (!event.repeat && !disabled) event.currentTarget.form?.requestSubmit();
          }
        }}
      />
      {textError && (
        <p id="message-error" className="field-error" role="alert">
          {textError.message}
        </p>
      )}
      {send.error && <ErrorMessage error={send.error} />}
      <div className="mt-2 flex flex-wrap items-center gap-1 sm:gap-2">
        <ArtifactLibrary chat={chat} attachments={attachments} disabled={send.isPending} />
        {chat.context_revision_id && (
          <div className="flex gap-1" role="group" aria-label="Message mode">
            {modes.map((value) => (
              <Button
                key={value}
                className="max-sm:px-1.5 max-sm:text-xs"
                size="sm"
                variant={mode === value ? "secondary" : "ghost"}
                type="button"
                aria-pressed={mode === value}
                onClick={() => form.setValue("mode", value)}
                disabled={send.isPending}
              >
                {value === "chat" ? "Chat" : "Update context"}
              </Button>
            ))}
          </div>
        )}
        <Button
          className="ml-auto"
          type="submit"
          size="sm"
          aria-label="Send message"
          disabled={disabled}
        >
          <Send aria-hidden="true" />
          <span className="max-sm:sr-only">{send.isPending ? "Sending…" : "Send"}</span>
        </Button>
      </div>
      <p id="message-hint" className="subtext">
        {attachments.selected.length === attachmentLimit &&
          "Attachment limit reached. Remove one to add another. "}
        {busy ? (
          "You can draft a message while you wait."
        ) : mode === "context" ? (
          "Review the proposal before applying changes."
        ) : (
          <span className="sr-only">Enter to send. Shift+Enter for a new line.</span>
        )}
      </p>
    </form>
  );
}
