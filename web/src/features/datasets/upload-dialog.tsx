import { useRef, useState } from "react";
import { useForm, useController } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { useNavigate } from "@tanstack/react-router";
import { Upload, FileUp, LoaderCircle } from "lucide-react";
import { api, fileUpload, datasetQuery, queryClient, fileSize } from "@/lib/api/client";
import { Button } from "@/components/ui/button";
import { InputField } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Dialog,
  DialogTrigger,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from "@/components/ui/dialog";
import { ErrorMessage } from "@/components/feedback";
import { suggestedTitle } from "./name";

const schema = z.object({
  title: z.string().trim().min(1, "Give the dataset a title.").max(200),
  file: z
    .instanceof(File, { error: "Choose a CSV file." })
    .refine((file) => file.size > 0, "Choose a nonempty CSV file.")
    .refine((file) => file.name.toLowerCase().endsWith(".csv"), "Choose a .csv file."),
});
type Values = z.infer<typeof schema>;

function UploadForm({ close }: { close: () => void }) {
  const form = useForm<Values>({
    resolver: zodResolver(schema),
    defaultValues: { title: "" },
  });
  const { field: csv, fieldState } = useController({ control: form.control, name: "file" });
  const submission = useRef<(Values & { id: string }) | null>(null);
  const navigate = useNavigate();
  const upload = api.useMutation("post", "/api/datasets", {
    onSuccess: (dataset) => {
      queryClient.setQueryData(datasetQuery(dataset.id).queryKey, dataset);
      void queryClient.invalidateQueries({
        queryKey: api.queryOptions("get", "/api/datasets").queryKey,
        refetchType: "none",
      });
      close();
      void navigate({
        to: "/datasets/$datasetId",
        params: { datasetId: dataset.id },
        search: { page: 1 },
      });
    },
  });
  const submit = form.handleSubmit(({ title, file }) => {
    if (upload.isPending) return;
    if (submission.current?.file !== file || submission.current.title !== title) {
      submission.current = { title, file, id: crypto.randomUUID() };
    }
    upload.mutate(fileUpload(file, { title, submission_id: submission.current.id }));
  });
  function preventDismiss(event: Event) {
    if (upload.isPending) event.preventDefault();
  }
  return (
    <DialogContent
      showCloseButton={!upload.isPending}
      onEscapeKeyDown={preventDismiss}
      onInteractOutside={preventDismiss}
    >
      <DialogTitle className="text-lg font-normal">Add a dataset</DialogTitle>
      <DialogDescription className="text-xs text-muted-foreground">
        Choose a CSV and give it a short name for the library.
      </DialogDescription>
      <form onSubmit={submit} noValidate>
        <InputField
          id="dataset-title"
          label="Dataset title"
          placeholder="e.g. Student performance…"
          maxLength={200}
          autoComplete="off"
          {...form.register("title")}
          error={form.formState.errors.title?.message}
          disabled={upload.isPending}
        />
        <div className="form-field">
          <Label htmlFor="dataset-file">CSV file</Label>
          <div className="upload-zone">
            <FileUp size={27} aria-hidden="true" />
            <span className="text-xs">Choose your source data</span>
            <input
              id="dataset-file"
              className="file-input"
              type="file"
              accept=".csv,text/csv"
              onBlur={csv.onBlur}
              ref={csv.ref}
              name={csv.name}
              onChange={(event) => {
                const file = event.target.files?.[0];
                csv.onChange(file);
                if (file && !form.getFieldState("title").isDirty) {
                  form.setValue("title", suggestedTitle(file.name), {
                    shouldValidate: form.formState.isSubmitted,
                  });
                }
              }}
              disabled={upload.isPending}
              aria-invalid={fieldState.invalid}
              aria-describedby="file-help file-error"
            />
            <span id="file-help" className="text-[10px] text-muted-foreground">
              UTF-8 CSV
              {csv.value && ` · ${fileSize(csv.value.size)} selected`}
            </span>
          </div>
          <span id="file-error" className="field-error" aria-live="polite">
            {fieldState.error?.message}
          </span>
        </div>
        <p className="subtext text-[11px]">
          The original file is preserved. Saving creates its first version.
        </p>
        {upload.error ? (
          <div className="mt-4">
            <ErrorMessage error={upload.error} />
          </div>
        ) : null}
        <div className="modal-actions">
          <Button variant="outline" type="button" onClick={close} disabled={upload.isPending}>
            Cancel
          </Button>
          <Button type="submit" disabled={upload.isPending}>
            {upload.isPending ? (
              <LoaderCircle className="animate-spin" aria-hidden="true" />
            ) : (
              <Upload size={14} aria-hidden="true" />
            )}
            {upload.isPending ? "Saving dataset…" : "Save dataset"}
          </Button>
        </div>
      </form>
    </DialogContent>
  );
}

export function UploadDialog() {
  const [open, setOpen] = useState(false);
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button>
          <Upload size={14} aria-hidden="true" />
          Upload CSV
        </Button>
      </DialogTrigger>
      {open ? <UploadForm close={() => setOpen(false)} /> : null}
    </Dialog>
  );
}
