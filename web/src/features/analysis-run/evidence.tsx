import { useState, type ReactNode } from "react";
import { Link } from "@tanstack/react-router";
import { Button } from "@/components/ui/button";
import { ErrorMessage } from "@/components/feedback";
import { api } from "@/lib/api/client";
import type { components, paths } from "@/lib/api/schema";
import { runRoute } from "./runs";
import { Definitions } from "./details";

const endpoint = "/api/analysis-runs/{run_id}/evidence";
type EvidenceQuery = paths[typeof endpoint]["get"]["parameters"]["query"];
type InventoryItem = components["schemas"]["InventoryItem"];
type EvidenceRecord = components["schemas"]["EvidenceRecord"];
type AnchorKind = InventoryItem["kind"];

export function EvidenceLink({ evidence, children }: { evidence: string; children: ReactNode }) {
  return (
    <Link
      className="break-all text-xs text-primary underline underline-offset-2"
      from={runRoute}
      to="."
      search={(search) => ({ ...search, section: "evidence", evidence })}
      hash="run-frozen-evidence"
      translate="no"
    >
      {children}
    </Link>
  );
}

function useEvidence(runId: string, query: EvidenceQuery) {
  const [cursor, setCursor] = useState<string>();
  const { data, isPending, error } = api.useQuery("get", endpoint, {
    params: { path: { run_id: runId }, query: { ...query, cursor } },
  });
  return { data, isPending, error, cursor, setCursor };
}

function EvidencePage({
  page,
  label,
  children,
}: {
  page: ReturnType<typeof useEvidence>;
  label: string;
  children: ReactNode;
}) {
  const { data, isPending, error, cursor, setCursor } = page;
  const next = data?.next_cursor;
  return (
    <>
      {isPending && <p role="status">Loading {label}…</p>}
      {error && <ErrorMessage error={error} />}
      {children}
      {next && (
        <Button variant="outline" onClick={() => setCursor(next)}>
          Next {label}
        </Button>
      )}
      {cursor && (
        <Button variant="ghost" onClick={() => setCursor(undefined)}>
          First {label} page
        </Button>
      )}
    </>
  );
}

function RecordDetail({ record }: { record: EvidenceRecord }) {
  return (
    <>
      <p className="whitespace-pre-wrap break-words">{record.value}</p>
      <Definitions
        values={{
          Status: record.status,
          Qualifications: record.qualifications,
          Timing: record.timing,
          Conditions: record.conditions,
        }}
      />
      {record.spans?.map((span) => (
        <figure
          key={`${span.source_id}:${span.start}:${span.end}`}
          className="space-y-2 rounded border bg-muted/30 p-3"
        >
          <figcaption>
            {span.source_title}, line {span.line}
          </figcaption>
          <blockquote className="whitespace-pre-wrap break-words">{span.quote}</blockquote>
          <code className="break-all text-xs text-muted-foreground" title="Source SHA-256">
            {span.source_sha256}
          </code>
        </figure>
      ))}
    </>
  );
}

function ExactEvidence({ runId, evidenceKey }: { runId: string; evidenceKey: string }) {
  const exact = useEvidence(runId, { mode: "exact", keys: [evidenceKey] });
  return (
    <section
      id="run-frozen-evidence"
      aria-label="Exact evidence"
      className="min-w-0 space-y-3 scroll-mt-56 sm:scroll-mt-40"
    >
      <h3 className="font-semibold">Evidence detail</h3>
      <EvidencePage page={exact} label="evidence">
        {exact.data?.evidence?.map((item) => (
          <article className="min-w-0 space-y-2 rounded border p-3" key={item.key}>
            {item.role === "dependency" ? (
              <p className="text-xs text-muted-foreground">Referenced evidence</p>
            ) : null}
            <code className="block break-all text-xs text-muted-foreground" translate="no">
              {item.key}
            </code>
            {item.record ? <RecordDetail record={item.record} /> : null}
            {item.span ? (
              <>
                <p>
                  Bytes {item.span.start_byte}–{item.span.end_byte} of {item.size_bytes}
                </p>
                <pre className="whitespace-pre-wrap break-all text-sm">{item.span.text}</pre>
              </>
            ) : null}
          </article>
        ))}
      </EvidencePage>
    </section>
  );
}

function RelationshipList({ runId, item }: { runId: string; item: InventoryItem }) {
  const links = useEvidence(runId, {
    mode: "links",
    anchor_kind: item.kind,
    anchor_id: item.id,
  });
  return (
    <div className="space-y-2">
      <h4 className="break-words font-semibold">Evidence for {item.label}</h4>
      <EvidencePage page={links} label="linked evidence">
        {links.data?.links?.length === 0 ? (
          <p className="text-muted-foreground">No linked evidence for this anchor.</p>
        ) : null}
        <ul className="space-y-1">
          {links.data?.links?.map((link) => (
            <li key={link.key}>
              <EvidenceLink evidence={link.key}>
                {link.key} · {link.kind} · {link.status}
              </EvidenceLink>
            </li>
          ))}
        </ul>
      </EvidencePage>
    </div>
  );
}

const kinds: Record<AnchorKind, string> = {
  column: "Columns",
  concept: "Concepts",
  event: "Events",
  source: "Sources",
};

function Inventory({ runId, kind }: { runId: string; kind: AnchorKind }) {
  const inventory = useEvidence(runId, { mode: "inventory", anchor_kind: kind });
  const [anchorId, setAnchorId] = useState<string>();
  const items = inventory.data?.inventory;
  const anchor = items?.find((item) => item.id === anchorId);
  return (
    <>
      <EvidencePage page={inventory} label="anchors">
        {items?.length === 0 && <p className="text-muted-foreground">No anchors of this type.</p>}
        <ul className="flex flex-wrap gap-1">
          {items?.map((item) => (
            <li key={item.id} className="min-w-0">
              <Button
                className="h-auto min-h-8 whitespace-normal break-all"
                variant="outline"
                aria-pressed={anchorId === item.id}
                onClick={() => setAnchorId(item.id)}
              >
                {item.label}
              </Button>
            </li>
          ))}
        </ul>
      </EvidencePage>
      {anchor && <RelationshipList key={anchor.key} runId={runId} item={anchor} />}
    </>
  );
}

export function EvidenceBrowser({ runId, selected }: { runId: string; selected?: string }) {
  const [kind, setKind] = useState<AnchorKind>("column");
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <section aria-label="Evidence inventory" className="min-w-0 space-y-3">
        <h3 className="font-semibold">Evidence inventory</h3>
        <label className="flex flex-wrap items-center gap-2">
          Anchor type
          <select
            className="rounded border bg-background px-2 py-1 focus-visible:ring-2 focus-visible:ring-ring"
            value={kind}
            onChange={(event) => setKind(event.target.value as AnchorKind)}
          >
            {Object.entries(kinds).map(([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </select>
        </label>
        <Inventory key={kind} runId={runId} kind={kind} />
      </section>
      {selected ? <ExactEvidence key={selected} runId={runId} evidenceKey={selected} /> : null}
    </div>
  );
}
