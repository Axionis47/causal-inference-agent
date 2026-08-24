import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { matchesRun, runQuery } from "@/features/analysis-run/runs";
import { Link } from "@tanstack/react-router";
import { ErrorMessage } from "@/components/feedback";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api/client";
import type { components } from "@/lib/api/schema";
import { AttachButton, type Attachments } from "./artifact";
import { chatRoute } from "./conversations";

const resultEndpoint =
  "/api/conversations/{conversation_id}/analysis-runs/{run_id}/artifacts/{artifact_id}/{version}" as const;

export type VerifiedResultLocator = {
  run: string;
  id: string;
  version: number;
};

type Location = {
  datasetId: string;
  versionId: string;
  conversation: string;
};

const number = new Intl.NumberFormat(undefined, {
  maximumSignificantDigits: 7,
});
const metricLabels: Record<string, string> = {
  estimate: "Estimate",
  value: "Value",
  standard_error: "Standard error",
  statistic: "Statistic",
  p_value: "p-value",
  lower: "Lower bound",
  upper: "Upper bound",
  confidence_level: "Confidence level",
  degrees_of_freedom: "Degrees of freedom",
  count: "Count",
};

const metricOrder = Object.keys(metricLabels);

function ResultMeasures({
  result,
}: {
  result: components["schemas"]["PublishedResult"];
}) {
  const [page, setPage] = useState(0);
  const pageSize = 12;
  const start = page * pageSize;
  const rows = result.cells.slice(start, start + pageSize);
  return (
    <details
      className="rounded border p-2 text-sm"
      open={result.dimensions.length === 0}
    >
      <summary className="cursor-pointer break-words font-medium">
        {result.id.replaceAll("_", " ")}
      </summary>
      <p className="my-2 break-words text-xs">{result.inference_meaning}</p>
      <ul className="divide-y">
        {rows.map((cell) => (
          <li key={JSON.stringify(cell.index ?? [])} className="min-w-0 py-2">
            {cell.index?.length ? (
              <p className="mb-2 break-words font-medium">
                {result.dimensions.map((dimension, axis) => (
                  <span key={dimension.name}>
                    {axis ? " · " : ""}
                    {dimension.name.replaceAll("_", " ")} {cell.index?.[axis]}
                  </span>
                ))}
              </p>
            ) : null}
            <dl className="grid gap-x-4 gap-y-2 break-words tabular-nums sm:grid-cols-2">
              {Object.entries(cell.metrics)
                .sort(
                  ([a], [b]) => metricOrder.indexOf(a) - metricOrder.indexOf(b),
                )
                .map(([metric, value]) => (
                  <div key={metric}>
                    <dt className="text-muted-foreground">
                      {metricLabels[metric] ?? metric}
                    </dt>
                    <dd>
                      {number.format(value)}
                      {(metric === "estimate" ||
                        metric === "value" ||
                        metric === "lower" ||
                        metric === "upper") &&
                      result.units
                        ? ` ${result.units}`
                        : ""}
                    </dd>
                  </div>
                ))}
            </dl>
          </li>
        ))}
      </ul>
      {result.cells.length > pageSize ? (
        <div className="flex flex-wrap items-center gap-2 pt-2">
          <Button
            size="sm"
            variant="ghost"
            onClick={() => setPage(page - 1)}
            disabled={!page}
          >
            Previous values
          </Button>
          <span className="text-xs text-muted-foreground" aria-live="polite">
            {start + 1}–{start + rows.length} of {result.cells.length}
          </span>
          <Button
            size="sm"
            variant="ghost"
            onClick={() => setPage(page + 1)}
            disabled={start + rows.length >= result.cells.length}
          >
            Next values
          </Button>
        </div>
      ) : null}
    </details>
  );
}

export function VerifiedResult({
  datasetId,
  versionId,
  conversation,
  selected,
  attachments,
}: Location & { selected: VerifiedResultLocator; attachments: Attachments }) {
  const run = useQuery(runQuery(selected.run));
  const saved = api.useQuery(
    "get",
    resultEndpoint,
    {
      params: {
        path: {
          conversation_id: conversation,
          run_id: selected.run,
          artifact_id: selected.id,
          version: selected.version,
        },
        query: { kind: "verified-experiment-result" },
      },
    },
    { staleTime: 0, gcTime: 0 },
  );
  const question =
    run.data && matchesRun(run.data, datasetId, versionId, conversation)
      ? run.data.question
      : undefined;
  return (
    <section
      className="verified-result min-w-0 space-y-3 border-b p-3 sm:p-4"
      aria-label="Verified analysis result"
    >
      <header className="flex min-w-0 flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <h3 className="font-semibold">Verified Analysis Result</h3>
        <Link
          className="text-sm text-primary underline"
          from={chatRoute}
          to="."
          search={{ conversation }}
        >
          Close result
        </Link>
      </header>
      {saved.isFetching ? (
        <p role="status" className="text-sm">
          Loading saved result…
        </p>
      ) : null}
      {saved.error ? <ErrorMessage error={saved.error} /> : null}
      {saved.data && !saved.error && !saved.isFetching ? (
        <>
          {question && <p className="break-words text-sm">{question}</p>}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-xs text-muted-foreground">
              {number.format(saved.data.result.source_rows)} source observations
            </p>
            {question && (
              <AttachButton
                item={{ kind: "analysis", id: selected.run, title: question }}
                attachments={attachments}
                labels={["Use in follow-up", "Selected for follow-up"]}
              />
            )}
          </div>
          {saved.data.result.withheld?.map((item) => (
            <div
              className="rounded border p-2 text-sm break-words"
              key={item.id}
            >
              <h4 className="font-medium">
                Withheld · {item.id.replaceAll("_", " ")}
              </h4>
              <p>{item.reason.replaceAll("_", " ")}</p>
            </div>
          ))}
          {saved.data.result.results.map((result) => (
            <ResultMeasures key={result.id} result={result} />
          ))}
          <details className="rounded border p-2 text-sm">
            <summary className="cursor-pointer">
              Checks ({saved.data.result.checks.length})
            </summary>
            <ul className="mt-2 space-y-2">
              {saved.data.result.checks.map((check) => (
                <li key={check.id} className="break-words">
                  <span>{check.id.replaceAll("_", " ")}</span>
                  <span className="text-muted-foreground">
                    {" "}
                    ({check.status})
                  </span>
                  {check.outcome && check.outcome !== check.status ? (
                    <p className="text-xs">
                      {check.outcome.replaceAll("_", " ")}
                    </p>
                  ) : null}
                  {check.consequence ? (
                    <p className="text-xs">{check.consequence}</p>
                  ) : null}
                </li>
              ))}
            </ul>
          </details>
          {saved.data.result.checks.some(
            (check) => check.status !== "passed",
          ) ? (
            <p className="text-sm font-medium">
              Verified with a qualification. See Checks.
            </p>
          ) : null}
          <p className="text-xs text-muted-foreground">
            Saved result version {saved.data.artifact.version}
          </p>
        </>
      ) : null}
    </section>
  );
}
