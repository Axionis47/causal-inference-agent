import { useController, useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { Link, useBlocker, useNavigate } from "@tanstack/react-router";
import { ArrowLeft } from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { api, contextQuery } from "@/lib/api/client";
import { Button } from "@/components/ui/button";
import { Field, InputField } from "@/components/ui/input";
import { ErrorMessage, Loading } from "@/components/feedback";

export const chatRoute = "/datasets/$datasetId/chat/$versionId";
const createSchema = z.object({
  title: z.string().trim().min(1, "Give this conversation a title.").max(200),
  context_revision_id: z.string(),
});
const endpoint = "/api/versions/{version_id}/conversations";
const created = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

export function Conversations({
  datasetId,
  versionId,
  revision,
}: {
  datasetId: string;
  versionId: string;
  revision?: string;
}) {
  const navigate = useNavigate({ from: chatRoute });
  const version = { params: { path: { version_id: versionId } } };
  const list = api.useQuery("get", endpoint, version, { staleTime: 0 });
  const context = useQuery(contextQuery(versionId));
  const form = useForm<z.infer<typeof createSchema>>({
    resolver: zodResolver(createSchema),
    defaultValues: { title: "", context_revision_id: revision ?? "" },
  });
  const { field: selection } = useController({
    control: form.control,
    name: "context_revision_id",
  });
  const missing =
    !!selection.value && !context.data?.revisions.some((r) => r.id === selection.value);
  const {
    isDirty,
    errors: { title: titleError },
  } = form.formState;
  useBlocker({
    shouldBlockFn: () => isDirty && !window.confirm("Discard the unsaved conversation details?"),
    enableBeforeUnload: isDirty,
  });
  const create = api.useMutation("post", endpoint);
  const disabled = create.isPending || context.isPending || missing;
  const submit = form.handleSubmit(({ title, context_revision_id }) => {
    if (disabled) return;
    const contextId = context_revision_id || null;
    const previous = create.variables?.body;
    const submission_id =
      previous?.title === title && previous.context_revision_id === contextId
        ? previous.submission_id
        : crypto.randomUUID();
    create.mutate(
      { ...version, body: { title, context_revision_id: contextId, submission_id } },
      {
        onSuccess: ({ id }) => {
          form.reset();
          void navigate({ to: ".", search: { conversation: id }, ignoreBlocker: true });
        },
      },
    );
  });
  return (
    <>
      <Link
        to="/datasets/$datasetId"
        params={{ datasetId }}
        search={{ page: 1 }}
        className="inline-flex items-center gap-2 text-muted-foreground"
      >
        <ArrowLeft size={13} aria-hidden="true" />
        Dataset preview
      </Link>
      <h1 className="mt-5">Chat</h1>
      <div className="space-y-3">
        <aside className="panel" aria-label="Saved conversations">
          <div className="panel-heading">
            <h2 className="panel-title">Conversations</h2>
          </div>
          {list.isPending ? (
            <Loading />
          ) : list.error ? (
            <ErrorMessage error={list.error} />
          ) : list.data?.length ? (
            <nav className="flex max-h-[105px] overflow-x-auto">
              {list.data.map((item) => (
                <Link
                  className="chat-list-item"
                  key={item.id}
                  from={chatRoute}
                  to="."
                  search={{ conversation: item.id }}
                >
                  {item.title}
                  <span>{created.format(new Date(item.created_at))}</span>
                </Link>
              ))}
            </nav>
          ) : (
            <p className="p-5 subtext">No saved chats yet.</p>
          )}
        </aside>
        <section className="panel p-6">
          <h2 className="text-lg">Start a conversation</h2>
          <p className="subtext mt-2">
            Choose a Context Pack to run an analysis, or use the dataset alone to explore it.
          </p>
          <form className="mt-6 space-y-5" onSubmit={submit}>
            <InputField
              id="chat-title"
              label="Conversation title"
              error={titleError?.message}
              placeholder="What would you like to understand?"
              readOnly={create.isPending}
              autoComplete="off"
              {...form.register("title")}
            />
            <Field id="chat-context" label="Context revision">
              <select
                disabled={create.isPending || context.isPending}
                className="context-input"
                {...selection}
              >
                {missing && (
                  <option value={selection.value} disabled>
                    {context.isPending
                      ? "Loading revision…"
                      : "Revision unavailable. Choose another option."}
                  </option>
                )}
                <option value="">Dataset only, no context selected</option>
                {context.data?.revisions.map((r) => (
                  <option key={r.id} value={r.id}>
                    Revision {r.number} · {r.state}
                    {r.id === context.data.current_revision_id ? " · current" : ""}
                  </option>
                ))}
              </select>
            </Field>
            {context.error && <ErrorMessage error={context.error} />}
            {create.error && <ErrorMessage error={create.error} />}
            <Button disabled={disabled} type="submit">
              {create.isPending ? "Creating…" : "Create conversation"}
            </Button>
          </form>
        </section>
      </div>
    </>
  );
}
