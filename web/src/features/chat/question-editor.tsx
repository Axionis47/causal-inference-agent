import { useForm } from "react-hook-form";
import { z } from "zod";
import { zodResolver } from "@hookform/resolvers/zod";
import { useSubmissionId } from "@/lib/api/submission";
import { useMutation } from "@tanstack/react-query";
import { ErrorMessage } from "@/components/feedback";
import { Button } from "@/components/ui/button";
import {
  SelectionChanged,
  invalidateRunList,
  refreshSelection,
} from "@/features/analysis-run/runs";
import {
  client,
  conversationQuery,
  errorMessage,
  queryClient,
} from "@/lib/api/client";
import type { components } from "@/lib/api/schema";
type Chat = components["schemas"]["ConversationDetail"];

const questionForm = z.object({
  question: z.string().trim().min(1, "Enter an analysis question.").max(8000),
});

export function QuestionEditor({
  chat,
  initial,
  close,
}: {
  chat: Chat;
  initial: string;
  close: () => void;
}) {
  const submission = useSubmissionId();
  const form = useForm<z.infer<typeof questionForm>>({
    defaultValues: { question: initial },
    resolver: zodResolver(questionForm),
  });
  const save = useMutation({
    mutationFn: async ({ question }: z.infer<typeof questionForm>) => {
      if (!chat.context_revision_id)
        throw new SelectionChanged("Select a Context Pack first.");
      const body = {
        question,
        expected_context_revision_id: chat.context_revision_id,
        expected_question_id: chat.question_id ?? null,
      };
      const result = await client.POST(
        "/api/conversations/{conversation_id}/questions",
        {
          params: { path: { conversation_id: chat.id } },
          body: { ...body, submission_id: submission(body) },
        },
      );
      if (result.response.status === 409)
        throw new SelectionChanged(errorMessage(result.error));
      if (!result.data) throw new Error(errorMessage(result.error));
      return result.data;
    },
    onSuccess: async (updated) => {
      close();
      queryClient.setQueryData(conversationQuery(chat.id).queryKey, updated);
      await invalidateRunList(chat.id);
    },
  });
  return (
    <form
      className="grid w-full gap-2"
      onSubmit={form.handleSubmit((values) => save.mutate(values))}
    >
      <label className="grid gap-2">
        Analysis question
        <textarea
          {...form.register("question")}
          className="context-input min-h-20"
          rows={3}
          maxLength={8000}
          required
          disabled={save.isPending}
          aria-invalid={!!form.formState.errors.question}
        />
      </label>
      <p className="subtext">
        This keeps the same Context Pack. Previous runs keep their original
        questions.
      </p>
      {form.formState.errors.question && (
        <p role="alert">{form.formState.errors.question.message}</p>
      )}
      {save.error && <ErrorMessage error={save.error} />}
      <div className="flex flex-wrap gap-2">
        {save.error instanceof SelectionChanged ? (
          <Button
            type="button"
            onClick={async () => {
              await refreshSelection(chat.id);
              close();
            }}
          >
            Refresh selection
          </Button>
        ) : (
          <Button type="submit" disabled={save.isPending}>
            {save.isPending ? "Saving…" : "Apply question"}
          </Button>
        )}
        <Button
          type="button"
          variant="outline"
          disabled={save.isPending}
          onClick={close}
        >
          Cancel
        </Button>
      </div>
    </form>
  );
}
