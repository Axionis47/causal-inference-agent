import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import { ErrorMessage } from "@/components/feedback";
import { Button } from "@/components/ui/button";
import { api, client } from "@/lib/api/client";
import type { paths } from "@/lib/api/schema";
import { CodingInspector, codingStatus, useRunCoding } from "./coding";
import { MethodParameters } from "./parameters";

const route = "/datasets/$datasetId/analysis-runs/$versionId" as const;
const currentDesign = "/api/analysis-runs/{run_id}/design" as const;
const savedDesign =
  "/api/analysis-runs/{run_id}/design/policies/{revision}" as const;
type Design =
  paths[typeof currentDesign]["get"]["responses"][200]["content"]["application/json"];
type Policy = NonNullable<Design["policy"]>;
type Science = Policy["scientific_policy"];
type Claim = Science["claims"][number];
type Result = Science["results"][number];
type Disposition = NonNullable<Design["disposition"]>;
export type InspectorSection = "overview" | "policy" | "coding" | "evidence" | "events";
type Location = {
  datasetId: string;
  versionId: string;
  conversation?: string;
  runId: string;
  policyRevision?: number;
  section: InspectorSection;
};

const stages: Record<Design["state"], string> = {
  evidence_only: "Evidence ready",
  queued: "Design queued",
  designing: "Reviewing study context",
  policy_accepted: "Policy accepted",
  disposition: "Design disposition",
};

const dispositions: Record<Disposition["kind"], string> = {
  scientific_limitation: "Scientific limitation",
  operational_incomplete: "Design incomplete",
  operational_failure: "Design failed",
  data_feasibility_failure: "Data cannot support this design",
};

const claimBasis: Record<Claim["basis"], string> = {
  supplied_fact: "Supplied fact",
  interpretation: "Interpretation",
  conditional_assumption: "Conditional assumption",
  probe_observation: "Probe observation",
};

function EvidenceLinks({
  location,
  keys,
}: {
  location: Location;
  keys: string[];
}) {
  if (!keys.length) return null;
  return (
    <ul className="space-y-1" aria-label="Frozen evidence references">
      {keys.map((key) => (
        <li key={key}>
          <Link
            className="break-all text-xs text-primary underline underline-offset-2"
            to={route}
            params={{
              datasetId: location.datasetId,
              versionId: location.versionId,
            }}
            search={{
              conversation: location.conversation,
              run: location.runId,
              policyRevision: location.policyRevision,
              section: "evidence",
              evidence: key,
            }}
            hash="run-frozen-evidence"
            translate="no"
          >
            {key}
          </Link>
        </li>
      ))}
    </ul>
  );
}

function RunJournal({ runId, refresh }: { runId: string; refresh: string }) {
  const [after, setAfter] = useState(0);
  const journal = useQuery({
    queryKey: ["design-run-events", runId, after, refresh],
    queryFn: async ({ signal }) => {
      const { data, error } = await client.GET(
        "/api/analysis-runs/{run_id}/events",
        {
          params: { path: { run_id: runId }, query: { after } },
          signal,
        },
      );
      if (error) throw error;
      return data ?? [];
    },
  });
  const pageSize = 8;
  const events = journal.data?.slice(0, pageSize) ?? [];
  const latest = events.at(-1);
  return (
    <section className="min-w-0 space-y-3" aria-label="Run events">
      <h3 className="font-semibold">Run Events</h3>
      {journal.isPending ? <p role="status">Loading events…</p> : null}
      {journal.error ? <ErrorMessage error={journal.error} /> : null}
      {events.length > 0 ? (
        <ol className="mt-2 space-y-2">
          {events.map((event) => (
            <li key={event.sequence} className="break-words text-sm">
              <span className="mr-2 tabular-nums text-muted-foreground">
                {event.sequence}
              </span>{" "}
              <span>{event.summary}</span>
            </li>
          ))}
        </ol>
      ) : null}
      {journal.data?.length === 0 ? (
        <p>No events after this position.</p>
      ) : null}
      <div className="flex gap-2">
        {after ? (
          <Button variant="ghost" size="sm" onClick={() => setAfter(0)}>
            First Events
          </Button>
        ) : null}
        {latest && (journal.data?.length ?? 0) > pageSize ? (
          <Button variant="outline" size="sm" onClick={() => setAfter(latest.sequence)}>
            Next Events
          </Button>
        ) : null}
      </div>
    </section>
  );
}

function RevisionLinks({
  design,
  location,
}: {
  design: Design;
  location: Location;
}) {
  if (!design.history.length) return null;
  return (
    <nav
      aria-label="Policy revisions"
      className="flex flex-wrap items-center gap-3 text-sm"
    >
      {design.history.map((item) => (
        <Link
          key={item.revision}
          to={route}
          params={{
            datasetId: location.datasetId,
            versionId: location.versionId,
          }}
          search={{
            conversation: location.conversation,
            run: location.runId,
            section: "policy",
            policyRevision: item.is_current ? undefined : item.revision,
          }}
          aria-current={
            (location.policyRevision ?? design.policy?.revision) ===
            item.revision
              ? "page"
              : undefined
          }
          className="rounded border px-2 py-1 text-primary hover:bg-secondary"
        >
          Revision {item.revision}
          {item.is_current ? " (current)" : ""}
        </Link>
      ))}
    </nav>
  );
}

function EffectPolicy({
  effect,
  study,
}: {
  effect: Science["effects"][number];
  study: Science;
}) {
  const primary = study.steps.find((step) => step.id === effect.primary_step);
  return (
    <article className="space-y-2 rounded border p-3 break-words">
      <p className="font-medium">{effect.outcome}</p>
      <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1 text-sm">
        <dt className="text-muted-foreground">Population</dt>
        <dd>{effect.target_population}</dd>
        <dt className="text-muted-foreground">Intervention</dt>
        <dd>{effect.intervention}</dd>
        <dt className="text-muted-foreground">Comparison</dt>
        <dd>{effect.comparator}</dd>
        <dt className="text-muted-foreground">Horizon</dt>
        <dd>{effect.horizon}</dd>
        <dt className="text-muted-foreground">Weighting</dt>
        <dd>{effect.weighting}</dd>
      </dl>
      {primary ? (
        <>
          <p className="text-sm">{primary.method.definition}</p>
          <code
            className="text-xs text-muted-foreground break-all"
            translate="no"
          >
            {primary.method.id} · v{primary.method.version}
          </code>
        </>
      ) : null}
      <ul className="space-y-2 text-sm">
        {study.results
          .filter((result) => effect.result_ids.includes(result.id))
          .map((result) => (
            <li key={result.id}>
              <p>{result.inference_meaning}</p>
              {result.inference ? <InferenceDetails inference={result.inference} /> : null}
              {result.dimensions?.length ? (
                <p className="text-muted-foreground">
                  {result.dimensions
                    .map((dimension) => dimension.indices.join(", "))
                    .join(" · ")}
                  {result.coverage === "joint"
                    ? " · Joint coverage"
                    : result.coverage === "marginal"
                      ? " · Marginal coverage"
                      : ""}
                </p>
              ) : null}
              {result.joint_coverage_rule ? (
                <p className="text-muted-foreground">
                  {result.joint_coverage_rule}
                </p>
              ) : null}
            </li>
          ))}
      </ul>
    </article>
  );
}

function InferenceDetails({ inference }: { inference: NonNullable<Result["inference"]> }) {
  const details = [
    ["Procedure", inference.procedure],
    ["Uncertainty", inference.uncertainty],
    ["Reference distribution", inference.reference_distribution],
    ["Null hypothesis", inference.null_hypothesis],
    ["Test direction", inference.tails?.replaceAll("_", " ")],
    ["Confidence level", inference.confidence_level],
  ];
  return (
    <dl className="mt-2 grid gap-x-3 gap-y-1 text-xs sm:grid-cols-[auto_minmax(0,1fr)]">
      {details.map(([name, value]) => value ? (
        <div key={name} className="sm:contents">
          <dt className="text-muted-foreground">{name}</dt>
          <dd className="break-words">{value}</dd>
        </div>
      ) : null)}
    </dl>
  );
}

function PolicyPanel({
  policy,
  location,
}: {
  policy: Policy;
  location: Location;
}) {
  const study = policy.scientific_policy;
  const window = study.data.anchored_window;
  const timingClaim = study.claims.find((claim) => claim.id === window?.claim_id);
  const coverageCheck = study.checks.find((check) => check.id === window?.check_id);
  const coverageStep = study.steps.find((step) => step.id === coverageCheck?.step_id);
  const windowParameters = coverageStep?.method.parameters?.filter(
    (parameter) => parameter.name === window?.labels_parameter || parameter.name === window?.roster_period_parameter,
  ) ?? [];
  return (
    <section
      className="min-w-0 space-y-3"
      aria-label="Accepted Experiment Policy"
    >
      <h3 className="font-semibold">
        Experiment Policy Revision {policy.revision}
      </h3>
      <details className="text-xs text-muted-foreground">
        <summary className="cursor-pointer">Policy Digest</summary>
        <code className="block break-all" translate="no">{policy.digest}</code>
      </details>
      <div className="space-y-2">
        {study.effects.map((effect) => (
          <EffectPolicy key={effect.id} effect={effect} study={study} />
        ))}
      </div>
      <details className="space-y-3 rounded border p-3">
        <summary className="cursor-pointer font-medium">Analysis Steps</summary>
        <ol className="space-y-3 text-sm">
          {study.steps.map((step) => (
            <li key={step.id} className="space-y-1 break-words">
              <p className="font-medium">
                <code className="break-all" translate="no">
                  {step.id}
                </code>
              </p>
              <p>{step.method.definition}</p>
              <p>
                <span className="text-muted-foreground">Inputs</span>{" "}
                {step.inputs.map((input) => input.reference).join(", ")}
              </p>
              <p>
                <span className="text-muted-foreground">Outputs</span>{" "}
                {step.outputs.map((output) => output.meaning).join(", ")}
              </p>
              <details className="space-y-2">
                <summary className="cursor-pointer text-primary">Method Requirements</summary>
                <MethodParameters parameters={step.method.parameters ?? []} />
                <dl className="space-y-2">
                  <div>
                    <dt className="text-muted-foreground">Admissible inputs</dt>
                    <dd>{step.method.admissible_inputs}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Selection rule</dt>
                    <dd>{step.method.selection_rule}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Correctness</dt>
                    <dd>{step.method.correctness}</dd>
                  </div>
                </dl>
              </details>
            </li>
          ))}
        </ol>
      </details>
      <details className="space-y-3 rounded border p-3">
        <summary className="cursor-pointer font-medium">
          Cohort and Evidence
        </summary>
        <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1 break-words text-sm">
          <dt className="text-muted-foreground">Eligibility</dt>
          <dd>{study.data.eligible_records}</dd>
          <dt className="text-muted-foreground">Time window</dt>
          <dd>{study.data.time_window}</dd>
          {window && timingClaim ? (
            <>
              <dt className="text-muted-foreground">Timing anchor</dt>
              <dd className="space-y-1 min-w-0">
                <p>{timingClaim.statement}</p>
                <EvidenceLinks location={location} keys={timingClaim.evidence_keys ?? []} />
              </dd>
              <dt className="text-muted-foreground">Coverage check</dt>
              <dd className="min-w-0 space-y-1">
                <code className="break-all" translate="no">{window.check_id}</code>
                <MethodParameters parameters={windowParameters} />
              </dd>
            </>
          ) : null}
          <dt className="text-muted-foreground">Missingness</dt>
          <dd>{study.data.missingness}</dd>
          <dt className="text-muted-foreground">Assignment unit</dt>
          <dd>{study.data.units.assignment}</dd>
          <dt className="text-muted-foreground">Observation unit</dt>
          <dd>{study.data.units.observation}</dd>
          <dt className="text-muted-foreground">Analysis unit</dt>
          <dd>{study.data.units.analysis}</dd>
          <dt className="text-muted-foreground">Inference unit</dt>
          <dd>{study.data.units.inference}</dd>
        </dl>
        <ul className="space-y-2 text-sm" aria-label="Bound columns">
          {study.data.bindings.map((binding) => (
            <li key={binding.id} className="break-words">
              <span>{binding.meaning}</span>{" "}
              <Link
                className="break-all text-xs text-primary underline underline-offset-2"
                to={route}
                params={{
                  datasetId: location.datasetId,
                  versionId: location.versionId,
                }}
                search={{
                  conversation: location.conversation,
                  run: location.runId,
                  policyRevision: location.policyRevision,
                  section: "evidence",
                  evidence: `columns.${binding.column_id}.identity`,
                }}
                hash="run-frozen-evidence"
                translate="no"
              >
                {binding.column_id}
              </Link>
            </li>
          ))}
        </ul>
        <ul className="space-y-3">
          {study.claims.map((claim) => (
            <li key={claim.id} className="space-y-1 break-words">
              <p className="text-xs text-muted-foreground">
                {claimBasis[claim.basis]}
              </p>
              <p className="text-sm">{claim.statement}</p>
              <EvidenceLinks
                location={location}
                keys={claim.evidence_keys ?? []}
              />
            </li>
          ))}
        </ul>
      </details>
      {policy.material_review?.length ? (
        <details className="space-y-3 rounded border p-3">
          <summary className="cursor-pointer font-medium">Independent Design Review</summary>
          <ul className="space-y-3">
            {policy.material_review.map((item) => (
              <li key={`${item.kind}:${item.id}`} className="min-w-0 space-y-1 break-words text-sm">
                <p className="text-xs text-muted-foreground">
                  <code className="break-all" translate="no">{item.id}</code>
                  {" · "}<span className="capitalize">{item.kind}</span>
                  {" · "}<span className="capitalize">{item.status}</span>
                </p>
                <p>{item.rationale}</p>
                {item.claim_ids?.length ? (
                  <p className="text-xs text-muted-foreground">
                    Policy claims{" "}
                    <code className="break-all" translate="no">{item.claim_ids.join(", ")}</code>
                  </p>
                ) : null}
                <EvidenceLinks location={location} keys={item.evidence_keys ?? []} />
              </li>
            ))}
          </ul>
        </details>
      ) : null}
      {study.checks.length ? (
        <details className="space-y-3 rounded border p-3">
          <summary className="cursor-pointer font-medium">Checks</summary>
          <ul className="space-y-4">
            {study.checks.map((check) => (
              <li key={check.id} className="space-y-1 break-words text-sm">
                <p className="font-medium">{check.purpose}</p>
                {check.required ? (
                  <p className="text-xs text-muted-foreground">Required</p>
                ) : null}
                <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1">
                  <dt className="text-muted-foreground">If it fails</dt>
                  <dd>{check.on_failure}</dd>
                  <dt className="text-muted-foreground">If missing</dt>
                  <dd>{check.on_missing}</dd>
                  <dt className="text-muted-foreground">If inconclusive</dt>
                  <dd>{check.on_inconclusive}</dd>
                </dl>
              </li>
            ))}
          </ul>
        </details>
      ) : null}
    </section>
  );
}

export function DesignInspector(location: Location & { executionState?: string }) {
  const design = api.useQuery(
    "get",
    currentDesign,
    {
      params: { path: { run_id: location.runId } },
    },
    {
      refetchInterval: (query) => {
        const current = query.state.data;
        const pending = current?.state === "queued" || current?.state === "designing";
        return pending ? 1500 : false;
      },
    },
  );
  const selectedRevision = location.policyRevision;
  const revisions = design.data?.history;
  const isHistorical =
    selectedRevision !== undefined &&
    selectedRevision !== design.data?.policy?.revision;
  const saved = api.useQuery(
    "get",
    savedDesign,
    {
      params: {
        path: { run_id: location.runId, revision: selectedRevision ?? 1 },
      },
    },
    { enabled: Boolean(location.section === "policy" && revisions && isHistorical) },
  );
  const policyAccepted = design.data?.state === "policy_accepted";
  const policyDigest = policyAccepted ? design.data?.policy?.digest : undefined;
  const coding = useRunCoding(
    location.runId,
    policyDigest,
    location.section === "coding" || location.section === "overview" || location.section === "events",
  );
  const currentCoding = coding.data?.policy_digest === policyDigest ? coding.data : undefined;

  if (location.section === "evidence") return null;
  if (design.isPending) return <p role="status">Loading Design…</p>;
  if (design.error && !design.data) {
    return (
      <div className="space-y-2">
        <ErrorMessage error={design.error} />
        <Button variant="outline" onClick={() => void design.refetch()}>
          Retry Loading Design
        </Button>
      </div>
    );
  }
  const current = design.data;
  if (!current) return null;
  if (location.section === "coding") {
    return <CodingInspector query={coding} policyDigest={policyDigest} />;
  }
  if (location.section === "events") {
    return (
      <RunJournal
        runId={location.runId}
        refresh={[
          current.state,
          current.coverage.reviewed,
          current.policy?.revision,
          currentCoding?.state,
          currentCoding?.candidate?.id,
          location.executionState,
        ].join(":")}
      />
    );
  }
  if (location.section === "policy") {
    const policy = isHistorical ? saved.data?.policy : current.policy;
    return (
      <section className="space-y-3" aria-label="Policy">
        <RevisionLinks design={current} location={location} />
        {isHistorical && saved.isPending ? <p role="status">Loading saved policy…</p> : null}
        {isHistorical && saved.error ? <ErrorMessage error={saved.error} /> : null}
        {isHistorical && saved.data ? (
          <p className="text-sm text-muted-foreground">Historical policy revision</p>
        ) : null}
        {policy ? (
          <PolicyPanel policy={policy} location={location} />
        ) : (
          <p className="text-sm text-muted-foreground">No accepted policy for this run.</p>
        )}
      </section>
    );
  }
  return (
    <section className="min-w-0 space-y-3" aria-label="Design overview">
      <div role="status" className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
          <h3 className="font-semibold">
            {current.disposition
              ? dispositions[current.disposition.kind]
              : stages[current.state]}
          </h3>
          {policyAccepted ? (
            <p className="text-sm text-primary">{codingStatus(currentCoding)}</p>
          ) : null}
        </div>
        {current.state === "evidence_only" ? null : (
          <p className="text-sm text-muted-foreground tabular-nums">
            {current.coverage.reviewed} of {current.coverage.total} columns
            reviewed
          </p>
        )}
      </div>
      {current.disposition ? (
        <div className="space-y-2 rounded border p-3">
          <p className="whitespace-pre-wrap break-words">
            {current.disposition.reason}
          </p>
          <EvidenceLinks
            location={location}
            keys={current.disposition.evidence_keys ?? []}
          />
        </div>
      ) : null}
      {current.policy ? (
        <ul className="divide-y rounded border px-3 text-sm" aria-label="Policy effects">
          {current.policy.scientific_policy.effects.map((effect) => (
            <li key={effect.id} className="space-y-1 break-words py-2">
              <p className="font-medium">{effect.outcome}</p>
              <p className="line-clamp-2 text-muted-foreground sm:line-clamp-none">
                {effect.intervention} vs {effect.comparator} · {effect.horizon}
              </p>
            </li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}
