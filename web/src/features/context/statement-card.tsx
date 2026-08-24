import { Link } from "@tanstack/react-router";
import { Button } from "@/components/ui/button";
import { label, route } from "./types";
import { ContextReferences } from "./analysis-brief";
import type { Citation, Edit, Entry, Read, RevisionLocation, Workspace } from "./types";

export function StatementCard({
  entry,
  pending,
  workspace,
  read,
  navigation,
  onCitation,
  onNavigate,
  stage,
  correct,
  undo,
  disabled,
}: {
  entry: Entry;
  pending?: Edit["action"];
  workspace: Workspace;
  read: Read;
  navigation: RevisionLocation;
  onCitation: (cite: Citation) => void;
  onNavigate: () => void;
  stage?: (edit: Edit) => void;
  correct: () => void;
  undo: () => void;
  disabled: boolean;
}) {
  const claim = entry.claim;
  const relationship = entry.field === "relationships" && "participants" in claim ? claim : null;
  const kind = "kind" in claim && claim.kind;
  const corrected = pending === "replace";
  return (
    <article className="claim-card" data-testid="claim-card">
      <div className="flex flex-wrap items-center gap-3">
        <span className="tag">
          {pending ? `UNSAVED ${pending.toUpperCase()}` : claim.status.toUpperCase()}
        </span>
        <span className="eyebrow">
          {label(kind || (relationship ? "Relationship" : entry.field))}
        </span>
      </div>
      <p className="claim-value">{claim.value}</p>
      <p className="context-key">{entry.key}</p>
      {claim.qualifications && <p className="subtext">Qualifications: {claim.qualifications}</p>}
      {!!claim.conflicts_with?.length && (
        <div className="mt-3">
          <p className="eyebrow">Declared conflicts</p>
          <ContextReferences
            references={claim.conflicts_with}
            location={navigation}
            onNavigate={onNavigate}
          />
        </div>
      )}
      {relationship && (
        <>
          <ul className="relationship-participants my-3.5 text-[11px] leading-relaxed">
            {relationship.participants.map((p, i) => (
              <li key={`${p.id}-${i}`}>
                <span className="text-muted-foreground">{p.role ?? "participant"}: </span>
                <Link
                  to={route}
                  params={navigation}
                  search={{
                    revision: navigation.revision,
                    section: p.kind === "column" ? `columns.${p.id}` : "concepts",
                  }}
                  className="context-link"
                  onClick={onNavigate}
                >
                  {workspace.columns.find((c) => c.column_id === p.id)?.name ??
                    read.content.concepts?.[p.id]?.value ??
                    p.id}
                </Link>
              </li>
            ))}
          </ul>
          {relationship.timing && <p className="subtext">Timing: {relationship.timing}</p>}
          {relationship.conditions && (
            <p className="subtext">Conditions: {relationship.conditions}</p>
          )}
          <p className="subtext">
            Directness: {label(relationship.directness ?? "unspecified")} · Absence scope:{" "}
            {label(relationship.absence_scope ?? "unspecified")}
          </p>
        </>
      )}
      <div className="mt-3 flex flex-wrap gap-2 text-[10px] text-muted-foreground">
        <span>
          {claim.basis === "interpretation" ? "Interpretation" : "Supplied statement"} ·{" "}
          {corrected
            ? "User correction (unsaved)"
            : claim.source.kind === "extraction"
              ? "Model prepared"
              : "User supplied"}
        </span>
        {claim.citations?.map((cite, i) => (
          <button key={i} type="button" onClick={() => onCitation(cite)} className="context-link">
            {read.sources[cite.source_id]?.title ?? "Source"}: line {cite.source_line}
          </button>
        ))}
      </div>
      {claim.reason && <p className="subtext">Review note: {claim.reason}</p>}
      {(pending || claim.status !== "withdrawn") && stage && (
        <fieldset className="claim-actions" disabled={disabled} aria-label="Statement actions">
          <Button
            variant="outline"
            size="sm"
            disabled={claim.status === "reviewed"}
            onClick={() => stage({ action: "review", key: entry.key, reason: "" })}
          >
            Mark reviewed
          </Button>
          <Button
            variant="ghost"
            size="sm"
            disabled={corrected || claim.status === "unresolved"}
            onClick={() => stage({ action: "unresolved", key: entry.key, reason: "" })}
          >
            Leave unresolved
          </Button>
          <Button variant="ghost" size="sm" onClick={correct}>
            Correct
          </Button>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => {
              const reason = window.prompt("Why should this statement be withdrawn?");
              if (reason?.trim()) stage({ action: "withdraw", key: entry.key, reason });
            }}
          >
            Withdraw
          </Button>
          {pending && (
            <Button variant="ghost" size="sm" onClick={undo}>
              Undo change
            </Button>
          )}
        </fieldset>
      )}
    </article>
  );
}
