import { useState } from "react";
import { useForm } from "react-hook-form";
import { useMutation } from "@tanstack/react-query";
import { z } from "zod";
import { zodResolver } from "@hookform/resolvers/zod";
import {
  api,
  client,
  errorMessage,
  fileSize,
  fileUpload,
  invalidateContext,
} from "@/lib/api/client";
import { Button } from "@/components/ui/button";
import { Field, InputField, TextareaField } from "@/components/ui/input";
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogTrigger,
  DialogDescription,
} from "@/components/ui/dialog";
import { ErrorMessage, Loading } from "@/components/feedback";
import type { Citation, Source, Workspace } from "./types";
import { useSubmissionId } from "@/lib/api/submission";
import { useDiscardGuard } from "./drafts";

const uploadSchema = z
  .object({
    title: z.string().trim().min(1, "Give this source a title.").max(200),
    kind: z.enum(["file", "note"]),
    note: z.string(),
    file: z.instanceof(File).optional(),
  })
  .refine(({ kind, note }) => kind !== "note" || note.trim(), {
    path: ["note"],
    message: "Enter your source notes.",
  })
  .refine(({ kind, note }) => kind !== "note" || new Blob([note]).size <= 1024 * 1024, {
    path: ["note"],
    message: "The source exceeds 1 MiB.",
  })
  .refine(({ kind, file }) => kind !== "file" || (file && /\.(txt|md)$/i.test(file.name)), {
    path: ["file"],
    message: "Choose a .txt or .md file.",
  })
  .refine(({ kind, file }) => kind !== "file" || !file || file.size <= 1024 * 1024, {
    path: ["file"],
    message: "The source exceeds 1 MiB.",
  });
type UploadValues = z.infer<typeof uploadSchema>;

function SourceForm({ versionId, close }: { versionId: string; close: () => void }) {
  const form = useForm<UploadValues>({
    resolver: zodResolver(uploadSchema),
    defaultValues: { title: "", kind: "file", note: "" },
  });
  const submissionId = useSubmissionId();
  const kind = form.watch("kind");
  const upload = useMutation({
    mutationFn: async (values: UploadValues) => {
      const file =
        values.kind === "note"
          ? new File([values.note], "notes.txt", { type: "text/plain" })
          : values.file!;
      const hash = await crypto.subtle.digest("SHA-256", await file.arrayBuffer());
      const metadata = { title: values.title, kind: values.kind };
      const submission_id = submissionId({
        ...metadata,
        file: file.name,
        hash: Array.from(new Uint8Array(hash)),
      });
      const result = await client.POST("/api/versions/{version_id}/context/sources", {
        params: { path: { version_id: versionId } },
        ...fileUpload(file, { ...metadata, submission_id }),
      });
      if (result.error) throw new Error(errorMessage(result.error));
    },
    onSuccess: async () => {
      form.reset();
      await invalidateContext(versionId);
      close();
    },
  });
  const dismiss = useDiscardGuard(form.formState.isDirty, "Discard this unsaved source?", close);
  return (
    <DialogContent
      showCloseButton={false}
      onEscapeKeyDown={(e) => {
        e.preventDefault();
        if (!upload.isPending) dismiss();
      }}
      onInteractOutside={(e) => e.preventDefault()}
    >
      <DialogTitle>Add source material</DialogTitle>
      <DialogDescription>
        Attach text or Markdown to this exact dataset version. Up to 1 MiB per source.
      </DialogDescription>
      <form onSubmit={form.handleSubmit((v) => upload.mutate(v))} noValidate>
        <fieldset disabled={upload.isPending}>
          <InputField
            id="source-title"
            label="Source title"
            autoComplete="off"
            {...form.register("title")}
            error={form.formState.errors.title?.message}
          />
          <Field id="source-kind" label="Source format">
            <select
              className="context-input"
              {...form.register("kind", {
                onChange: () => form.setValue("file", undefined),
              })}
            >
              <option value="file">Upload text or Markdown</option>
              <option value="note">Paste notes</option>
            </select>
          </Field>
          {kind === "note" ? (
            <TextareaField
              label="Source notes"
              rows={8}
              {...form.register("note")}
              error={form.formState.errors.note?.message}
            />
          ) : (
            <Field
              id="source-file"
              label="Text or Markdown file"
              error={form.formState.errors.file?.message}
            >
              <input
                type="file"
                accept=".txt,.md,text/plain,text/markdown"
                className="file-input"
                onChange={(e) =>
                  form.setValue("file", e.target.files?.[0], {
                    shouldDirty: true,
                    shouldValidate: true,
                  })
                }
              />
            </Field>
          )}
          {upload.error && <ErrorMessage error={upload.error} />}
          <div className="modal-actions">
            <Button type="button" variant="outline" onClick={dismiss} disabled={upload.isPending}>
              Cancel
            </Button>
            <Button type="submit" disabled={upload.isPending}>
              {upload.isPending ? "Saving source…" : "Save source"}
            </Button>
          </div>
        </fieldset>
      </form>
    </DialogContent>
  );
}

export function Sources({
  workspace,
  onInspect,
}: {
  workspace: Workspace;
  onInspect: (source: Source) => void;
}) {
  const [open, setOpen] = useState(false);
  const versionId = workspace.version_id;
  return (
    <section className="panel" aria-labelledby="sources-title">
      <div className="panel-heading">
        <h2 id="sources-title" className="panel-title">
          01 / Source material
        </h2>
        <Dialog open={open} onOpenChange={setOpen}>
          <DialogTrigger asChild>
            <Button variant="outline" size="sm" disabled={workspace.sources.length >= 10}>
              Add source
            </Button>
          </DialogTrigger>
          {open && <SourceForm versionId={versionId} close={() => setOpen(false)} />}
        </Dialog>
      </div>
      {workspace.sources.length ? (
        <ul className="source-list">
          {workspace.sources.map((source) => (
            <li key={source.id}>
              <button onClick={() => onInspect(source)} className="source-title">
                {source.title}
                <span className="mt-1 block max-w-80 truncate text-[10px] text-muted-foreground">
                  {source.filename} · {fileSize(source.size_bytes)}
                </span>
              </button>
              <span className="tag">
                {workspace.current_source_ids.includes(source.id)
                  ? "IN CURRENT REVISION"
                  : "NOT IN CURRENT REVISION"}
              </span>
              <a
                href={`/api/versions/${versionId}/context/sources/${source.id}/file`}
                className="context-link"
              >
                Original
              </a>
            </li>
          ))}
        </ul>
      ) : (
        <p className="p-5 subtext">
          Add a study account, codebook, or notes. Original wording and source passages stay
          available.
        </p>
      )}
    </section>
  );
}

export function SourceViewer({
  versionId,
  sourceId,
  citation,
  close,
}: {
  versionId: string;
  sourceId: string;
  citation?: Citation;
  close: () => void;
}) {
  const result = api.useQuery("get", "/api/versions/{version_id}/context/sources/{source_id}", {
    params: { path: { version_id: versionId, source_id: sourceId } },
  });
  const characters = citation && result.data ? Array.from(result.data.text) : [];
  return (
    <Dialog
      open
      onOpenChange={(v) => {
        if (!v) close();
      }}
    >
      <DialogContent className="source-dialog">
        <DialogTitle>{result.data?.source.title ?? "Source material"}</DialogTitle>
        <DialogDescription>
          {citation
            ? `Supporting passage, line ${citation.source_line}.`
            : "Original supplied text, with its wording and line breaks preserved."}
        </DialogDescription>
        {result.isPending ? (
          <Loading />
        ) : result.error ? (
          <ErrorMessage error={result.error} />
        ) : (
          <pre className="source-text" tabIndex={0}>
            {citation ? (
              <>
                {characters.slice(0, citation.start).join("")}
                <mark
                  ref={(node) => {
                    node?.scrollIntoView({ block: "center" });
                  }}
                >
                  {characters.slice(citation.start, citation.end).join("")}
                </mark>
                {characters.slice(citation.end).join("")}
              </>
            ) : (
              result.data?.text
            )}
          </pre>
        )}
      </DialogContent>
    </Dialog>
  );
}
