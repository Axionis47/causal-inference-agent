import { useRef, type ReactNode } from "react";
import { ArrowUpRight, FileText } from "lucide-react";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { label } from "./types";
import type { Entry } from "./types";

export type Inspection = {
  title: string;
  entries: Entry[];
  emptyFields?: string[];
};

export function ReviewCounts({ entries }: { entries: Entry[] }) {
  const counts = { proposed: 0, reviewed: 0, unresolved: 0, withdrawn: 0 };
  for (const { claim } of entries) counts[claim.status]++;
  return (
    <div className="flex flex-wrap gap-3" aria-label="Statement review status">
      {Object.entries(counts).map(
        ([status, count]) =>
          count > 0 && (
            <span key={status} className={`review-count ${status}`}>
              <i aria-hidden="true" />
              {count} {status === "proposed" ? "to review" : status}
            </span>
          ),
      )}
      {!entries.length && <span className="review-count">No supplied claims</span>}
    </div>
  );
}

export function ContextTile({
  title,
  detailTitle = title,
  icon,
  fields = [],
  entries,
  inspect,
  preview,
}: {
  title: string;
  detailTitle?: string;
  icon?: ReactNode;
  fields?: readonly string[];
  entries: Entry[];
  inspect: (selection: Inspection) => void;
  preview: (entry: Entry) => Entry;
}) {
  const claims = fields.length ? entries.filter((e) => fields.includes(e.field)) : entries;
  const shown = claims.map(preview);
  const empty = shown.length === 0;
  const sources = new Set(shown.flatMap((e) => e.claim.citations?.map((c) => c.source_id) ?? []));
  const counts = new Map<string, number>();
  for (const { field } of claims) counts.set(field, (counts.get(field) ?? 0) + 1);
  const emptyFields = fields.filter((field) => !counts.has(field));
  return (
    <button
      type="button"
      className={empty ? "context-tile is-empty" : "context-tile"}
      onClick={() => inspect({ title: detailTitle, entries: claims, emptyFields })}
      aria-label={`Inspect ${title}`}
      aria-description={empty ? "Not supplied" : undefined}
    >
      <span className="flex items-center gap-2 text-xs">
        {icon ?? <FileText size={16} aria-hidden="true" />}
        {title}
        {empty && <span className="text-muted-foreground">Not supplied</span>}
        <ArrowUpRight
          className="ml-auto shrink-0 text-muted-foreground"
          size={15}
          aria-hidden="true"
        />
      </span>
      {shown.slice(0, 2).map(({ key, field, claim }) => (
        <span key={key} className="min-w-0">
          {icon && (
            <span className="mb-1 block text-[10px] tracking-wide text-muted-foreground uppercase">
              {label(field)}
              {(counts.get(field) ?? 0) > 1 && (
                <span className="mt-1 block text-[10px] text-[#ddc58a]">Multiple accounts</span>
              )}
            </span>
          )}
          <span className="tile-excerpt">{claim.value}</span>
        </span>
      ))}
      {icon && (
        <span
          className="field-coverage"
          role="img"
          aria-label={`${counts.size} of ${fields.length} fields supplied`}
        >
          {fields.map((field) => (
            <i key={field} className={counts.has(field) ? "filled" : ""} title={label(field)} />
          ))}
        </span>
      )}
      {!empty && (
        <span className="mt-auto border-t border-border pt-2 text-[10px] text-muted-foreground">
          {shown.length} {shown.length === 1 ? "claim" : "claims"}
          {sources.size > 0 && ` · ${sources.size} ${sources.size === 1 ? "source" : "sources"}`}
        </span>
      )}
    </button>
  );
}

export function ReviewInspector({
  inspection,
  close,
  children,
}: {
  inspection: Inspection;
  close: () => void;
  children: ReactNode;
}) {
  const opener = useRef(document.activeElement as HTMLElement | null);
  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open) close();
      }}
    >
      <DialogContent
        className="context-inspector"
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          opener.current?.focus();
        }}
      >
        <DialogTitle>{inspection.title}</DialogTitle>
        <DialogDescription>
          Inspect the account, check its source, and stage review changes.
        </DialogDescription>
        <div className="min-h-0 overflow-auto overscroll-contain px-1">
          {children}
          {!inspection.entries.length && (
            <p className="subtext">No statements supplied. This can remain unknown.</p>
          )}
          {!!inspection.emptyFields?.length && (
            <details className="context-empty-fields">
              <summary>{inspection.emptyFields.length} empty retrieval fields</summary>
              <ul>
                {inspection.emptyFields.map((f) => (
                  <li key={f}>
                    {label(f)} <code>{f}</code>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
