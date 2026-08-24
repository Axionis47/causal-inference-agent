import type { components } from "@/lib/api/schema";
import type { Entry, Workspace } from "./types";

export type Timing = components["schemas"]["ReviewedTiming"];
type Authority = Timing["authority"];

export function TimingFields({
  entries,
  columns,
  saved,
  changed,
  edit,
  disabled,
}: {
  entries: Entry[];
  columns: Workspace["columns"];
  saved?: Timing | null;
  changed: Timing | "remove" | undefined;
  edit: (value: Timing | "remove" | undefined) => void;
  disabled: boolean;
}) {
  const sources = entries.filter(
    (e) =>
      e.field === "study_process" &&
      e.claim.status === "reviewed" &&
      !e.claim.conflicts_with?.length,
  );
  const timing = changed === "remove" ? undefined : (changed ?? saved);
  if (!timing && !sources.length) return null;
  const roles = timing?.authority;
  const update = (fields: Partial<Authority>) => {
    if (timing) edit({ ...timing, authority: { ...timing.authority, ...fields } });
  };
  const select = (
    key: "time" | "outcome" | "unit" | "adoption",
    title: string,
    optional = false,
  ) => (
    <label className="grid gap-1">
      {title}
      <select
        className="context-input min-w-0"
        value={roles?.[key] ?? ""}
        onChange={(event) => update({ [key]: event.target.value || (optional ? null : "") })}
      >
        <option value="">{optional ? "None" : "Choose column"}</option>
        {columns.map((c) => (
          <option key={c.column_id} value={c.name}>
            {c.name}
          </option>
        ))}
      </select>
    </label>
  );
  return (
    <details className="min-w-0" open={!!changed || undefined}>
      <summary className="cursor-pointer">
        Study timing · {timing ? "Configured" : "Optional"}
      </summary>
      <p className="subtext my-2">
        Only declare timing supported by a reviewed statement. Design may use it to inspect the
        timeline and summarize outcomes before treatment.
      </p>
      <fieldset disabled={disabled} className="grid min-w-0 gap-3 text-sm sm:grid-cols-2">
        <label className="grid min-w-0 gap-1 sm:col-span-2">
          Reviewed study process
          <select
            className="context-input min-w-0"
            value={timing?.source_key ?? ""}
            onChange={(event) => {
              const source_key = event.target.value;
              edit(
                source_key
                  ? {
                      source_key,
                      authority: roles ?? {
                        frequency: "year",
                        outcome: "",
                        time: "",
                        common_start: "",
                      },
                    }
                  : saved
                    ? "remove"
                    : undefined,
              );
            }}
          >
            <option value="">No timing declaration</option>
            {sources.map((s) => (
              <option key={s.key} value={s.key}>
                {s.claim.value}
              </option>
            ))}
            {timing && !sources.some((s) => s.key === timing.source_key) && (
              <option value={timing.source_key}>Source unavailable</option>
            )}
          </select>
        </label>
        {roles && (
          <>
            {select("time", "Calendar period")}
            {select("outcome", "Outcome")}
            <label className="grid gap-1">
              Frequency
              <select
                className="context-input"
                value={roles.frequency}
                onChange={(e) =>
                  update({
                    frequency: e.target.value === "month" ? "month" : "year",
                  })
                }
              >
                <option value="year">Year</option>
                <option value="month">Month</option>
              </select>
            </label>
            <label className="grid gap-1">
              Treatment start
              <select
                className="context-input"
                value={roles.common_start != null ? "common" : "staggered"}
                onChange={(e) =>
                  update(
                    e.target.value === "common"
                      ? { adoption: null, never_code: null, common_start: "" }
                      : { common_start: null, adoption: "", never_code: "" },
                  )
                }
              >
                <option value="common">Common start</option>
                <option value="staggered">Varies by unit</option>
              </select>
            </label>
            {select("unit", "Unit", roles.common_start != null)}
            {roles.common_start != null ? (
              <label className="grid gap-1">
                First treated period ({roles.frequency === "month" ? "YYYY-MM" : "YYYY"})
                <input
                  className="context-input"
                  value={roles.common_start}
                  onChange={(e) => update({ common_start: e.target.value })}
                />
              </label>
            ) : (
              <>
                {select("adoption", "Adoption period")}
                <label className="grid gap-1">
                  Never-treated code
                  <input
                    className="context-input"
                    value={roles.never_code ?? ""}
                    onChange={(e) => update({ never_code: e.target.value })}
                  />
                </label>
              </>
            )}
          </>
        )}
        {changed && (
          <button
            className="context-link justify-self-start"
            type="button"
            onClick={() => edit(undefined)}
          >
            Undo timing changes
          </button>
        )}
      </fieldset>
    </details>
  );
}
