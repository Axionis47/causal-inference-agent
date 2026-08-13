import { useState } from "react";
import { Button } from "@/components/ui/button";
import { ErrorMessage } from "@/components/feedback";
import { api } from "@/lib/api/client";
import type { components } from "@/lib/api/schema";

type InventoryItem = components["schemas"]["InventoryItem"];
type EvidenceRecord = components["schemas"]["EvidenceRecord"];
type AnchorKind = InventoryItem["kind"];

function RecordDetail({ record }: { record: EvidenceRecord }) {
  return (
    <>
      <p className="whitespace-pre-wrap break-words">{record.value}</p>
      <dl className="grid gap-2">
        {record.status ? (
          <div>
            <dt>Status</dt>
            <dd>{record.status}</dd>
          </div>
        ) : null}
        {record.qualifications ? (
          <div>
            <dt>Qualifications</dt>
            <dd className="whitespace-pre-wrap break-words">
              {record.qualifications}
            </dd>
          </div>
        ) : null}
        {record.timing ? (
          <div>
            <dt>Timing</dt>
            <dd>{record.timing}</dd>
          </div>
        ) : null}
        {record.conditions ? (
          <div>
            <dt>Conditions</dt>
            <dd>{record.conditions}</dd>
          </div>
        ) : null}
      </dl>
      {record.spans?.map((span) => (
        <figure
          key={`${span.source_id}:${span.start}:${span.end}`}
          className="space-y-2 rounded border bg-muted/30 p-3"
        >
          <figcaption>
            {span.source_title}, line {span.line}
          </figcaption>
          <blockquote className="whitespace-pre-wrap break-words">
            {span.quote}
          </blockquote>
          <code
            className="break-all text-xs text-muted-foreground"
            title="Source SHA-256"
          >
            {span.source_sha256}
          </code>
        </figure>
      ))}
    </>
  );
}

function ExactEvidence({
  runId,
  evidenceKey,
}: {
  runId: string;
  evidenceKey: string;
}) {
  const [cursor, setCursor] = useState<string>();
  const exact = api.useQuery("get", "/api/analysis-runs/{run_id}/evidence", {
    params: {
      path: { run_id: runId },
      query: { mode: "exact", keys: [evidenceKey], cursor },
    },
  });
  return (
    <section aria-label="Exact evidence" className="min-w-0 space-y-3">
      <h3 className="font-semibold">Evidence detail</h3>
      {exact.isPending ? <p role="status">Loading exact evidence…</p> : null}
      {exact.error ? <ErrorMessage error={exact.error} /> : null}
      {exact.data?.evidence?.map((item) => (
        <article
          className="min-w-0 space-y-2 rounded border p-3"
          key={item.key}
        >
          {item.role === "dependency" ? (
            <p className="text-xs text-muted-foreground">Referenced evidence</p>
          ) : null}
          <code
            className="block break-all text-xs text-muted-foreground"
            translate="no"
          >
            {item.key}
          </code>
          {item.record ? <RecordDetail record={item.record} /> : null}
          {item.span ? (
            <>
              <p>
                Bytes {item.span.start_byte}–{item.span.end_byte} of{" "}
                {item.size_bytes}
              </p>
              <pre className="whitespace-pre-wrap break-all text-sm">
                {item.span.text}
              </pre>
            </>
          ) : null}
        </article>
      ))}
      {exact.data?.next_cursor ? (
        <Button
          variant="outline"
          onClick={() => setCursor(exact.data?.next_cursor ?? undefined)}
        >
          Next evidence page
        </Button>
      ) : null}
      {cursor ? (
        <Button variant="ghost" onClick={() => setCursor(undefined)}>
          First evidence page
        </Button>
      ) : null}
    </section>
  );
}

function RelationshipList({
  runId,
  item,
  selected,
  onSelect,
}: {
  runId: string;
  item: InventoryItem;
  selected?: string;
  onSelect: (key: string) => void;
}) {
  const [cursor, setCursor] = useState<string>();
  const links = api.useQuery("get", "/api/analysis-runs/{run_id}/evidence", {
    params: {
      path: { run_id: runId },
      query: {
        mode: "links",
        anchor_kind: item.kind,
        anchor_id: item.id,
        cursor,
      },
    },
  });
  return (
    <div className="space-y-2">
      <h4 className="break-words font-semibold">Evidence for {item.label}</h4>
      {links.isPending ? <p role="status">Loading linked evidence…</p> : null}
      {links.error ? <ErrorMessage error={links.error} /> : null}
      {links.data?.links?.length === 0 ? (
        <p className="text-muted-foreground">
          No linked evidence for this anchor.
        </p>
      ) : null}
      <ul className="space-y-1">
        {links.data?.links?.map((link) => (
          <li key={link.key}>
            <Button
              className="h-auto min-h-8 whitespace-normal break-all text-left"
              variant="outline"
              aria-pressed={selected === link.key}
              onClick={() => onSelect(link.key)}
            >
              {link.key} · {link.kind} · {link.status}
            </Button>
          </li>
        ))}
      </ul>
      {links.data?.next_cursor ? (
        <Button
          variant="outline"
          onClick={() => setCursor(links.data?.next_cursor ?? undefined)}
        >
          Next linked evidence
        </Button>
      ) : null}
      {cursor ? (
        <Button variant="ghost" onClick={() => setCursor(undefined)}>
          First linked evidence page
        </Button>
      ) : null}
    </div>
  );
}

export function EvidenceBrowser({
  runId,
  selected,
  onSelect,
}: {
  runId: string;
  selected?: string;
  onSelect: (key: string) => void;
}) {
  const [kind, setKind] = useState<AnchorKind>("column");
  const [cursor, setCursor] = useState<string>();
  const [anchor, setAnchor] = useState<InventoryItem>();
  const inventory = api.useQuery(
    "get",
    "/api/analysis-runs/{run_id}/evidence",
    {
      params: {
        path: { run_id: runId },
        query: { mode: "inventory", anchor_kind: kind, cursor },
      },
    },
  );
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <section aria-label="Evidence inventory" className="min-w-0 space-y-3">
        <h3 className="font-semibold">Evidence inventory</h3>
        <label className="flex flex-wrap items-center gap-2">
          Anchor type
          <select
            className="rounded border bg-background px-2 py-1 focus-visible:ring-2 focus-visible:ring-ring"
            value={kind}
            onChange={(event) => {
              const value = event.target.value;
              if (
                value === "column" ||
                value === "concept" ||
                value === "event" ||
                value === "source"
              ) {
                setKind(value);
                setCursor(undefined);
                setAnchor(undefined);
              }
            }}
          >
            <option value="column">Columns</option>
            <option value="concept">Concepts</option>
            <option value="event">Events</option>
            <option value="source">Sources</option>
          </select>
        </label>
        {inventory.isPending ? (
          <p role="status">Loading evidence inventory…</p>
        ) : null}
        {inventory.error ? <ErrorMessage error={inventory.error} /> : null}
        {inventory.data?.inventory?.length === 0 ? (
          <p className="text-muted-foreground">No anchors of this type.</p>
        ) : null}
        <ul className="flex flex-wrap gap-1">
          {inventory.data?.inventory?.map((item) => (
            <li key={item.id} className="min-w-0">
              <Button
                className="h-auto min-h-8 whitespace-normal break-all"
                variant="outline"
                aria-pressed={anchor?.id === item.id}
                onClick={() => setAnchor(item)}
              >
                {item.label}
              </Button>
            </li>
          ))}
        </ul>
        {inventory.data?.next_cursor ? (
          <Button
            variant="outline"
            onClick={() => setCursor(inventory.data?.next_cursor ?? undefined)}
          >
            Next anchors
          </Button>
        ) : null}
        {cursor ? (
          <Button variant="ghost" onClick={() => setCursor(undefined)}>
            First anchor page
          </Button>
        ) : null}
        {anchor ? (
          <RelationshipList
            key={anchor.key}
            runId={runId}
            item={anchor}
            selected={selected}
            onSelect={onSelect}
          />
        ) : null}
      </section>
      {selected ? (
        <ExactEvidence key={selected} runId={runId} evidenceKey={selected} />
      ) : null}
    </div>
  );
}
