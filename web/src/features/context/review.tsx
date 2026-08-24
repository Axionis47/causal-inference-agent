import { useLayoutEffect, useState } from "react";
import { Link, useBlocker, useNavigate } from "@tanstack/react-router";
import { api, invalidateContext } from "@/lib/api/client";
import { Button } from "@/components/ui/button";
import { ErrorMessage, Loading, RetryError } from "@/components/feedback";
import { ClaimEditor } from "./claim-editor";
import { StatementCard } from "./statement-card";
import { ColumnReview } from "./column-review";
import { ContextNavigation } from "./navigation";
import { BriefDetails, entrySection } from "./analysis-brief";
import { ContextTile, ReviewCounts, ReviewInspector, type Inspection } from "./overview";
import { entries, label, route } from "./types";
import type { Citation, Edit, Entry, RevisionLocation, Workspace } from "./types";
import { TimingFields, type Timing } from "./timing";
import { useSubmissionId } from "@/lib/api/submission";

type Editor = { section: string; entry?: Entry };
type Dialogs = { section: string; inspection?: Inspection; editor?: Editor };

export function Review({
  location,
  pinDraft,
  section,
  workspace,
  onCitation,
}: {
  location: RevisionLocation;
  pinDraft: (revision?: string) => void;
  section: string;
  workspace: Workspace;
  onCitation: (cite: Citation) => void;
}) {
  const { versionId, revision } = location;
  const navigate = useNavigate();
  const [dialogs, setDialogs] = useState<Dialogs>();
  // Back and Forward can switch sections while an inspector is open.
  if (dialogs && dialogs.section !== section) setDialogs(undefined);
  const { inspection, editor } = dialogs ?? {};
  const inspect = (inspection?: Inspection) => setDialogs(inspection && { section, inspection });
  const edit = (editor: Editor) => setDialogs({ section, inspection, editor });
  const [changes, setChanges] = useState<Record<string, Edit>>({});
  const [leaveRemaining, setLeaveRemaining] = useState(false);
  const edits = Object.values(changes);
  const additions = Object.entries(changes).filter(([, edit]) => edit.action === "add");
  const [temporal, setTiming] = useState<Timing | "remove">();
  const dirty = edits.length > 0 || leaveRemaining || temporal !== undefined;
  useBlocker({
    shouldBlockFn: ({ current, next }) =>
      dirty &&
      (next.pathname !== current.pathname ||
        ("revision" in next.search &&
          !!next.search.revision &&
          next.search.revision !== revision)) &&
      !window.confirm("Discard unsaved context changes?"),
    enableBeforeUnload: dirty,
  });
  // Keep edits on their starting revision when another tab publishes a revision.
  const editing = dirty || !!editor;
  useLayoutEffect(() => {
    if (!editing) return;
    pinDraft(revision);
    return () => pinDraft();
  }, [editing, pinDraft, revision]);

  const dataset = section === "dataset";
  const columnId = section.split(".")[1];
  const keys =
    section === "concepts" ? [section] : [section, dataset ? "analysis_brief" : "concepts"];
  const read = api.useQuery(
    "get",
    "/api/versions/{version_id}/context/revisions/{revision_id}/read",
    {
      params: {
        path: { version_id: versionId, revision_id: revision },
        query: { key: keys },
      },
    },
    { staleTime: Infinity },
  );
  const submissionId = useSubmissionId();
  const save = api.useMutation("post", "/api/versions/{version_id}/context/revisions", {
    onSuccess: async ({ id }) => {
      await invalidateContext(versionId);
      await navigate({
        to: route,
        params: location,
        search: { revision: id, section },
        ignoreBlocker: true,
      });
    },
  });
  function submit(state: "draft" | "reviewed") {
    const body = {
      expected_revision_id: revision,
      state,
      edits,
      leave_remaining_unresolved: leaveRemaining,
      temporal,
    };
    save.mutate({
      params: { path: { version_id: versionId } },
      body: { ...body, submission_id: submissionId(body) },
    });
  }
  function stage(edit: Edit) {
    const id = edit.action === "add" ? crypto.randomUUID() : edit.key;
    setChanges((previous) => ({ ...previous, [id]: edit }));
  }
  function undo(id: string) {
    const next = { ...changes };
    delete next[id];
    setChanges(next);
  }
  function preview(entry: Entry): Entry {
    const change = changes[entry.key];
    if (!change) return entry;
    const status =
      change.action === "withdraw"
        ? "withdrawn"
        : change.action === "unresolved"
          ? "unresolved"
          : "reviewed";
    return { ...entry, claim: { ...entry.claim, ...change.statement, status } };
  }

  const { data } = read;
  const brief = data?.content.analysis_brief;
  const metadata = workspace.revisions.find((r) => r.id === revision);
  const isCurrent = workspace.current_revision_id === revision;
  const editable = isCurrent && !save.isPending;
  const available = data ? entries(data.content, section, workspace) : [];
  const current = available.filter((e) => e.claim.status !== "withdrawn");
  const history = available.filter((e) => e.claim.status === "withdrawn");
  const heading = columnId
    ? workspace.columns.find((c) => c.column_id === columnId)?.name
    : label(section);
  function tiles() {
    if (dataset) {
      return workspace.dataset_fields.map((field) => ({
        key: field,
        title: label(field),
        fields: [field],
        entries: current,
      }));
    }
    const relationship = section === "relationships";
    return current.map((entry, index) => ({
      key: entry.key,
      title: relationship
        ? `Relationship ${index + 1}`
        : label(("kind" in entry.claim && entry.claim.kind) || "concept"),
      detailTitle: relationship ? "Relationship details" : "Concept details",
      entries: [entry],
    }));
  }

  return (
    <div className="grid gap-4">
      <ContextNavigation location={location} section={section} columns={workspace.columns} />
      <section
        className="panel context-detail min-w-0 wrap-anywhere"
        aria-labelledby="context-section"
      >
        <div className="panel-heading flex-wrap">
          <h2 id="context-section" className="panel-title">
            {heading}
          </h2>
          {data && <ReviewCounts entries={current.map(preview)} />}
          {isCurrent && (
            <Button
              size="sm"
              variant="outline"
              onClick={() => edit({ section })}
              disabled={!editable || !data}
            >
              Add statement
            </Button>
          )}
        </div>
        {!isCurrent && workspace.current_revision_id && (
          <p className="p-5 subtext" role="status">
            {editing
              ? "A newer revision is available. Copy your unsaved changes before switching."
              : "Historical revision. Open the current revision to make changes."}{" "}
            <Link
              className="context-link"
              to={route}
              params={location}
              search={{ revision: workspace.current_revision_id, section }}
            >
              Open current revision
            </Link>
          </p>
        )}
        {read.error && <RetryError query={read} label="Retry context" />}
        {read.isPending && <Loading>Reading saved context…</Loading>}
        {data && (
          <div className="claim-list grid gap-4">
            {dataset && (
              <TimingFields
                columns={workspace.columns}
                entries={current.map(preview)}
                saved={data.content.temporal}
                changed={temporal}
                edit={setTiming}
                disabled={!editable}
              />
            )}
            {dataset && brief && (
              <details>
                <summary className="cursor-pointer">Original question saved with this pack</summary>
                <BriefDetails brief={brief} content={data.content} location={location} />
              </details>
            )}
            {columnId ? (
              <ColumnReview
                columnId={columnId}
                own={current}
                read={data}
                workspace={workspace}
                inspect={inspect}
                preview={preview}
                navigation={location}
                addRelationship={editable ? () => edit({ section: "relationships" }) : undefined}
              />
            ) : dataset || current.length ? (
              <div className="context-tile-grid general-context-grid">
                {tiles().map(({ key, ...tile }) => (
                  <ContextTile key={key} {...tile} preview={preview} inspect={inspect} />
                ))}
              </div>
            ) : (
              <p className="subtext">No current statements supplied for this section.</p>
            )}
            {history.length > 0 && (
              <Button
                variant="ghost"
                className="justify-self-start"
                onClick={() => inspect({ title: "Withdrawn statements", entries: history })}
              >
                {history.length} withdrawn statements
              </Button>
            )}
          </div>
        )}
        {(isCurrent || dirty) && (
          <div className="context-save">
            {additions.length > 0 && <h3 className="panel-title">Unsaved additions</h3>}
            {additions.map(([id, edit]) => (
              <div key={id} className="flex justify-between gap-3 wrap-anywhere">
                <span>
                  {edit.statement?.value}
                  <small className="context-key">{edit.key}</small>
                </span>
                <Button
                  variant="ghost"
                  size="sm"
                  disabled={save.isPending}
                  onClick={() => undo(id)}
                >
                  Remove change
                </Button>
              </div>
            ))}
            <p className="subtext">
              Revision {metadata?.number} · {metadata?.state}
            </p>
            <label className="context-check">
              <input
                type="checkbox"
                checked={leaveRemaining}
                disabled={!editable}
                onChange={(e) => setLeaveRemaining(e.target.checked)}
              />
              Leave all remaining proposals unresolved
            </label>
            <p className="subtext" role="status">
              {dirty
                ? `${edits.length} unsaved statement changes${temporal ? ", timing changed" : ""}${leaveRemaining ? ", remaining proposals will be unresolved" : ""}.`
                : "All displayed changes are saved."}
            </p>
            {save.error && <ErrorMessage error={save.error} />}
            <div className="claim-actions">
              <Button
                variant="outline"
                disabled={!editable || !dirty}
                onClick={() => submit("draft")}
              >
                Save draft
              </Button>
              <Button
                disabled={!editable || (!dirty && metadata?.state === "reviewed")}
                onClick={() => submit("reviewed")}
              >
                {save.isPending ? "Saving revision…" : "Save reviewed revision"}
              </Button>
            </div>
          </div>
        )}
      </section>
      {inspection && data && (
        <ReviewInspector inspection={inspection} close={() => inspect()}>
          {inspection.entries.map(preview).map((entry) => (
            <StatementCard
              key={entry.key}
              entry={entry}
              pending={changes[entry.key]?.action}
              workspace={workspace}
              read={data}
              navigation={location}
              onCitation={onCitation}
              onNavigate={() => inspect()}
              stage={isCurrent ? stage : undefined}
              correct={() => edit({ section: entrySection(entry.key), entry })}
              undo={() => undo(entry.key)}
              disabled={save.isPending}
            />
          ))}
        </ReviewInspector>
      )}
      {editor && data && (
        <ClaimEditor
          {...editor}
          workspace={workspace}
          concepts={data.content.concepts ?? {}}
          save={stage}
          close={() => inspect(inspection)}
        />
      )}
    </div>
  );
}
