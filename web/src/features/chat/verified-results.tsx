import { useState } from "react";
import { Link } from "@tanstack/react-router";
import { ErrorMessage } from "@/components/feedback";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api/client";
import type { components } from "@/lib/api/schema";

const chatRoute = "/datasets/$datasetId/chat/$versionId" as const;
const listEndpoint = "/api/conversations/{conversation_id}/analysis-results" as const;
const resultEndpoint =
  "/api/conversations/{conversation_id}/analysis-runs/{run_id}/artifacts/{artifact_id}/{version}" as const;

export type VerifiedResultLocator = { run: string; id: string; version: number };

type Location = {
  datasetId: string;
  versionId: string;
  conversation: string;
};

function fraction({ numerator, denominator }: { numerator: string; denominator: string }) {
  return denominator === "1" ? numerator : `${numerator}/${denominator}`;
}

const number = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 7 });
const metricLabels: Record<string, string> = {
  estimate: "Estimate", value: "Value", standard_error: "Standard error",
  statistic: "Statistic", p_value: "p-value", lower: "Lower bound", upper: "Upper bound",
  confidence_level: "Confidence level", degrees_of_freedom: "Degrees of freedom", count: "Count",
};

function SavedClusterMeasures({ result }: { result: components["schemas"]["VerifiedResult"] }) {
  return (
    <>
          <dl className="grid gap-x-4 gap-y-3 break-words text-sm tabular-nums sm:grid-cols-2">
            <div>
              <dt className="text-muted-foreground">Assignment effect</dt>
              <dd>{fraction(result.primary.effect)} {result.units}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">Exact Fisher p-value</dt>
              <dd>{fraction(result.primary.p_value)}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">Pre-assignment placebo</dt>
              <dd>{fraction(result.placebo.effect)} {result.units}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">Placebo p-value</dt>
              <dd>{fraction(result.placebo.p_value)}</dd>
            </div>
          </dl>
          <p className="text-xs text-muted-foreground">
            {result.scope.eligible_rows} eligible of {result.scope.source_rows} observations
            {" · "}{result.scope.assigned_count} assigned of {result.scope.cluster_count} groups
          </p>
    </>
  );
}

function ResultMeasures({ result }: { result: components["schemas"]["PublishedResult"] }) {
  const [page, setPage] = useState(0);
  const pageSize = 12;
  const start = page * pageSize;
  const rows = result.cells.slice(start, start + pageSize);
  return (
    <details className="rounded border p-2 text-sm" open={result.dimensions.length === 0}>
      <summary className="cursor-pointer break-words font-medium">{result.id.replaceAll("_", " ")}</summary>
      <p className="my-2 break-words text-xs">{result.inference_meaning}</p>
      <ul className="divide-y">
        {rows.map((cell) => (
          <li key={JSON.stringify(cell.index ?? [])} className="min-w-0 py-2">
            {cell.index?.length ? (
              <p className="mb-2 break-words font-medium">
                {result.dimensions.map((dimension, axis) => (
                  <span key={dimension.name}>
                    {axis ? " · " : ""}{dimension.name.replaceAll("_", " ")} {cell.index?.[axis]}
                  </span>
                ))}
              </p>
            ) : null}
            <dl className="grid gap-x-4 gap-y-2 break-words tabular-nums sm:grid-cols-2">
              {Object.entries(cell.metrics).map(([metric, value]) => (
                <div key={metric}>
                  <dt className="text-muted-foreground">{metricLabels[metric] ?? metric}</dt>
                  <dd>{number.format(value)}{(metric === "estimate" || metric === "value" || metric === "lower" || metric === "upper") && result.units ? ` ${result.units}` : ""}</dd>
                </div>
              ))}
            </dl>
          </li>
        ))}
      </ul>
      {result.cells.length > pageSize ? (
        <div className="flex flex-wrap items-center gap-2 pt-2">
          <Button size="sm" variant="ghost" onClick={() => setPage(page - 1)} disabled={!page}>Previous values</Button>
          <span className="text-xs text-muted-foreground" aria-live="polite">
            {start + 1}–{start + rows.length} of {result.cells.length}
          </span>
          <Button size="sm" variant="ghost" onClick={() => setPage(page + 1)} disabled={start + rows.length >= result.cells.length}>Next values</Button>
        </div>
      ) : null}
    </details>
  );
}

function ResultDetail({ location, selected }: { location: Location; selected: VerifiedResultLocator }) {
  const saved = api.useQuery("get", resultEndpoint, {
    params: {
      path: {
        conversation_id: location.conversation,
        run_id: selected.run,
        artifact_id: selected.id,
        version: selected.version,
      },
      query: { kind: "verified-experiment-result" },
    },
  }, { staleTime: 0, gcTime: 0 });
  const { datasetId, versionId, conversation } = location;
  return (
    <section className="min-w-0 space-y-3 border-b p-3 sm:p-4" aria-label="Verified analysis result">
      <header className="flex min-w-0 flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <h3 className="font-semibold">Verified Analysis Result</h3>
        <Link
          className="text-sm text-primary underline"
          to={chatRoute}
          params={{ datasetId, versionId }}
          search={{ conversation, view: "chat" }}
        >
          Back to results
        </Link>
      </header>
      {saved.isFetching ? <p role="status" className="text-sm">Loading saved result…</p> : null}
      {saved.error ? <ErrorMessage error={saved.error} /> : null}
      {saved.data && !saved.error && !saved.isFetching ? (
        <>
          {"results" in saved.data.result ? (
            <>
              <p className="text-xs text-muted-foreground">
                {number.format(saved.data.result.source_rows)} source observations
              </p>
              {saved.data.result.results.map((result) => <ResultMeasures key={result.id} result={result} />)}
            </>
          ) : <SavedClusterMeasures result={saved.data.result} />}
          <details className="rounded border p-2 text-sm">
            <summary className="cursor-pointer">Checks ({saved.data.result.checks.length})</summary>
            <ul className="mt-2 space-y-2">
              {saved.data.result.checks.map((check) => (
                <li key={check.id} className="break-words">
                  <span>{check.id.replaceAll("_", " ")}</span>
                  <span className="text-muted-foreground"> ({check.status})</span>
                  {check.outcome && check.outcome !== check.status ? (
                    <p className="text-xs">{check.outcome.replaceAll("_", " ")}</p>
                  ) : null}
                  {check.consequence ? <p className="text-xs">{check.consequence}</p> : null}
                </li>
              ))}
            </ul>
          </details>
          {saved.data.result.checks.some((check) => check.status !== "passed") ? (
            <p className="text-sm font-medium">Verified with a qualification. See Checks.</p>
          ) : null}
          <p className="text-xs text-muted-foreground">Saved result version {saved.data.artifact.version}</p>
        </>
      ) : null}
    </section>
  );
}

export function VerifiedResults({
  selected,
  ...location
}: Location & { selected?: VerifiedResultLocator }) {
  const [offset, setOffset] = useState(0);
  const { datasetId, versionId, conversation } = location;
  const listing = api.useQuery("get", listEndpoint, {
    params: { path: { conversation_id: conversation }, query: { offset } },
  }, { enabled: !selected, staleTime: 0 });
  if (selected) return <ResultDetail location={location} selected={selected} />;
  if (listing.error) return <ErrorMessage error={listing.error} />;
  if (!listing.data?.artifacts.length && !offset) return null;
  const nextOffset = listing.data?.next_offset;
  return (
    <details className="min-w-0 border-b p-3 text-sm sm:p-4">
      <summary className="cursor-pointer font-medium">Verified Analysis Results</summary>
      <ul className="mt-2 divide-y">
        {listing.data?.artifacts.map((artifact) => (
          <li key={artifact.id} className="py-2">
            <Link
              className="block break-words text-primary underline"
              to={chatRoute}
              params={{ datasetId, versionId }}
              search={{
                conversation,
                view: "chat",
                result: { run: artifact.run_id, id: artifact.id, version: artifact.version },
              }}
            >
              {artifact.title}
              {" · "}Result version {artifact.version}
            </Link>
          </li>
        ))}
      </ul>
      {offset || nextOffset != null ? (
        <nav className="flex gap-2" aria-label="Verified result pages">
          {offset > 0 ? (
            <Button variant="outline" size="sm" onClick={() => setOffset(Math.max(0, offset - 20))}>
              Previous results
            </Button>
          ) : null}
          {nextOffset != null ? (
            <Button variant="outline" size="sm" onClick={() => setOffset(nextOffset)}>
              Next results
            </Button>
          ) : null}
        </nav>
      ) : null}
    </details>
  );
}
