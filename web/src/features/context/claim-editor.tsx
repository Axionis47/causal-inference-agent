import { useFieldArray, useForm } from "react-hook-form";
import { z } from "zod";
import { zodResolver } from "@hookform/resolvers/zod";
import { Button } from "@/components/ui/button";
import { Field, TextareaField } from "@/components/ui/input";
import { Dialog, DialogContent, DialogTitle, DialogDescription } from "@/components/ui/dialog";
import type { Concept, Edit, Entry, Workspace } from "./types";
import { label } from "./types";
import { useDiscardGuard } from "./drafts";

const roles = ["participant", "from", "to", "intermediate", "condition"] as const;
const directness = ["unspecified", "direct", "indirect"] as const;
const absence = ["unspecified", "direct_effect", "any_pathway"] as const;

const schema = z.object({
  field: z.string(),
  value: z.string().trim().min(1, "Enter the statement.").max(10000),
  basis: z.enum(["source_statement", "interpretation"]),
  qualifications: z.string().max(10000),
  reason: z.string().max(10000),
  kind: z.string(),
  timing: z.string(),
  conditions: z.string(),
  directness: z.enum(directness),
  absence_scope: z.enum(absence),
  column_ids: z.array(z.string()),
  participants: z.array(
    z.object({
      id: z.string(),
      role: z.enum(roles),
    }),
  ),
  keepCitations: z.boolean(),
});
type Values = z.infer<typeof schema>;

export function ClaimEditor({
  entry,
  section,
  workspace,
  concepts,
  save,
  close,
}: {
  entry?: Entry;
  section: string;
  workspace: Workspace;
  concepts: Record<string, Concept>;
  save: (edit: Edit) => void;
  close: () => void;
}) {
  const relationship = section === "relationships";
  const concept = section === "concepts";
  const claim = entry?.claim;
  const relation = claim && "participants" in claim ? claim : undefined;
  const fields = section === "dataset" ? workspace.dataset_fields : workspace.column_fields;
  const form = useForm<Values>({
    resolver: zodResolver(schema),
    defaultValues: {
      field: entry?.field ?? fields[0],
      value: claim?.value ?? "",
      basis: claim?.basis ?? "source_statement",
      qualifications: claim?.qualifications ?? "",
      reason: "",
      kind: claim && "kind" in claim ? (claim.kind ?? "") : concept ? "concept" : "",
      timing: relation?.timing ?? "",
      conditions: relation?.conditions ?? "",
      directness: relation?.directness ?? "unspecified",
      absence_scope: relation?.absence_scope ?? "unspecified",
      column_ids: claim && "column_ids" in claim ? (claim.column_ids ?? []) : [],
      participants: relation?.participants ?? [],
      keepCitations: false,
    },
  });
  const participants = useFieldArray({
    control: form.control,
    name: "participants",
  });
  const dismiss = useDiscardGuard(
    form.formState.isDirty,
    "Discard these unsaved statement changes?",
    close,
  );
  const {
    register,
    formState: { errors },
  } = form;
  function select(
    name: "directness" | "absence_scope" | "kind" | "field" | "basis",
    title: string,
    choices: readonly string[],
    describe = label,
  ) {
    return (
      <Field id={name} label={title}>
        <select className="context-input" {...register(name)}>
          {choices.map((value) => (
            <option key={value} value={value}>
              {describe(value)}
            </option>
          ))}
        </select>
      </Field>
    );
  }
  function submit(values: Values) {
    if (entry && !values.reason.trim()) {
      form.setError("reason", { message: "Explain the correction." });
      return;
    }
    const people = new Set(values.participants.map((p) => p.id));
    if (relationship && (people.has("") || people.size < 2)) {
      form.setError("participants", {
        message: people.has("")
          ? "Select each participant."
          : "Select at least two distinct participants.",
      });
      return;
    }
    const { field, reason, keepCitations, participants, ...statement } = values;
    save({
      action: entry ? "replace" : "add",
      key: entry?.key ?? (relationship || concept ? section : `${section}.${field}`),
      reason,
      statement: {
        ...statement,
        kind: statement.kind || null,
        participants: participants.map(({ id, role }) => ({
          id,
          role,
          kind: concepts[id]?.kind ?? "column",
        })),
        citations: keepCitations ? (entry?.claim.citations ?? []) : [],
      },
    });
    close();
  }
  return (
    <Dialog
      open
      onOpenChange={(v) => {
        if (!v) dismiss();
      }}
    >
      <DialogContent
        className="claim-dialog"
        showCloseButton={false}
        onInteractOutside={(e) => e.preventDefault()}
      >
        <DialogTitle>{entry ? "Correct statement" : "Add statement"}</DialogTitle>
        <DialogDescription>
          Your wording is recorded as a user contribution. Saving the revision preserves the earlier
          account.
        </DialogDescription>
        <form onSubmit={form.handleSubmit(submit)} noValidate>
          {!entry &&
            !relationship &&
            !concept &&
            select("field", "Context field", fields, (f) => `${label(f)} (${f})`)}
          {relationship &&
            select(
              "kind",
              "Relationship kind (optional)",
              ["", ...workspace.relationship_kinds],
              (kind) => (kind ? label(kind) : "Not classified"),
            )}
          {concept && select("kind", "Concept kind", ["concept", "event"])}
          <TextareaField
            label="Statement"
            rows={4}
            {...register("value")}
            error={errors.value?.message}
          />
          {select("basis", "Basis", ["source_statement", "interpretation"], (basis) =>
            basis === "source_statement" ? "Supplied statement" : label(basis),
          )}
          <TextareaField
            label="Qualifications"
            {...register("qualifications")}
            error={errors.qualifications?.message}
          />
          {section === "dataset" && (
            <fieldset className="form-field">
              <legend>Applies to columns</legend>
              <p className="subtext">Leave unselected for the whole dataset.</p>
              <div className="flex flex-wrap gap-x-5 gap-y-2 text-[11px]">
                {workspace.columns.map((c) => (
                  <label key={c.column_id}>
                    <input type="checkbox" value={c.column_id} {...register("column_ids")} />{" "}
                    {c.name}
                  </label>
                ))}
              </div>
            </fieldset>
          )}
          {relationship && (
            <>
              <fieldset className="form-field">
                <legend>Participants</legend>
                {participants.fields.map((p, index) => (
                  <div key={p.id} className="participant-row">
                    <select
                      aria-label={`Participant ${index + 1}`}
                      className="context-input"
                      {...register(`participants.${index}.id`)}
                    >
                      <option value="">Select participant</option>
                      {workspace.columns.map((c) => (
                        <option key={c.column_id} value={c.column_id}>
                          {c.name}
                        </option>
                      ))}
                      {Object.entries(concepts).map(([id, c]) => (
                        <option key={id} value={id}>
                          {c.value} ({c.kind})
                        </option>
                      ))}
                    </select>
                    <select
                      aria-label={`Participant ${index + 1} role`}
                      className="context-input"
                      {...register(`participants.${index}.role`)}
                    >
                      {roles.map((r) => (
                        <option key={r}>{r}</option>
                      ))}
                    </select>
                    <Button
                      type="button"
                      variant="ghost"
                      onClick={() => participants.remove(index)}
                      aria-label={`Remove participant ${index + 1}`}
                    >
                      Remove
                    </Button>
                  </div>
                ))}
                <span className="field-error">{errors.participants?.message}</span>
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() =>
                    participants.append({
                      id: "",
                      role: "participant",
                    })
                  }
                >
                  Add participant
                </Button>
              </fieldset>
              <TextareaField label="Timing" {...register("timing")} />
              <TextareaField label="Conditions" {...register("conditions")} />
              {select("directness", "Directness", directness)}
              {select("absence_scope", "Absence scope", absence)}
            </>
          )}
          {entry?.claim.citations?.length ? (
            <label className="context-check">
              <input type="checkbox" {...register("keepCitations")} /> These original passages also
              support my correction.
            </label>
          ) : null}
          <TextareaField
            label={entry ? "Reason for correction" : "Additional note (optional)"}
            {...register("reason")}
            error={errors.reason?.message}
          />
          <div className="modal-actions">
            <Button type="button" variant="outline" onClick={dismiss}>
              Cancel
            </Button>
            <Button type="submit">Stage change</Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}
