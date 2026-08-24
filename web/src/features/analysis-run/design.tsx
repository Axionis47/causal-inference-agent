import { useState } from "react";
import { Link } from "@tanstack/react-router";
import { RetryError } from "@/components/feedback";
import { IdentityDetails } from "@/components/identity-details";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api/client";
import type { components } from "@/lib/api/schema";
import { CodingInspector } from "./coding";
import { Definitions, MethodParameters, StepDetails } from "./details";
import { EvidenceLink } from "./evidence";
import { runRoute } from "./runs";

type Design = components["schemas"]["DesignView"];
type Policy = components["schemas"]["PolicyRecord"];
type Science = Policy["scientific_policy"];
export type DesignSection = "overview" | "policy" | "coding";

const dispositions: Record<components["schemas"]["DesignDisposition"]["kind"], string> = {
  scientific_limitation: "Scientific limitation",
  operational_incomplete: "Design incomplete",
  operational_failure: "Design failed",
  data_feasibility_failure: "Data cannot support this design",
};

function EvidenceLinks({ keys }: { keys?: string[] }) {
  if (!keys?.length) return null;
  return (
    <ul className="space-y-1" aria-label="Frozen evidence references">
      {keys.map((key) => (
        <li key={key}>
          <EvidenceLink evidence={key}>{key}</EvidenceLink>
        </li>
      ))}
    </ul>
  );
}

const firstPage = { after: 0, offset: 0 };
const batchSize = 32;
const pageSize = 8;

export function RunJournal({ runId }: { runId: string }) {
  const [{ after, offset }, setPage] = useState(firstPage);
  const journal = api.useQuery(
    "get",
    "/api/analysis-runs/{run_id}/events",
    { params: { path: { run_id: runId }, query: { after } } },
    // A full batch in the append-only journal never changes. Only refresh the tail.
    {
      staleTime: ({ state }) => (state.data?.length === batchSize ? "static" : 0),
    },
  );
  const batch = journal.data ?? [];
  const end = offset + pageSize;
  const last = batch.at(-1);
  const next =
    end < batch.length
      ? { after, offset: end }
      : last && batch.length === batchSize
        ? { after: last.sequence, offset: 0 }
        : null;
  return (
    <section className="min-w-0 space-y-3" aria-label="Run events">
      <h3 className="font-semibold">Run Events</h3>
      {journal.isPending && <p role="status">Loading events…</p>}
      {journal.error && <RetryError query={journal} />}
      <ol className="space-y-2 break-words text-sm" aria-live="polite">
        {batch.slice(offset, end).map(({ sequence, summary }) => (
          <li key={sequence}>
            <span className="mr-2 tabular-nums text-muted-foreground">{sequence}</span> {summary}
          </li>
        ))}
      </ol>
      {journal.data?.length === 0 && <p>No events after this position.</p>}
      <div className="flex gap-2">
        {(after > 0 || offset > 0) && (
          <Button variant="ghost" size="sm" onClick={() => setPage(firstPage)}>
            First Events
          </Button>
        )}
        {next && (
          <Button variant="outline" size="sm" onClick={() => setPage(next)}>
            Next Events
          </Button>
        )}
      </div>
    </section>
  );
}

function RevisionLinks({ history, selected }: { history: Design["history"]; selected?: number }) {
  if (history.every(({ revision }) => revision === selected)) return null;
  return (
    <nav aria-label="Policy revisions" className="flex flex-wrap items-center gap-3 text-sm">
      {history.map(({ revision, is_current }) => (
        <Link
          key={revision}
          from={runRoute}
          to="."
          search={(search) => ({
            ...search,
            section: "policy",
            policyRevision: is_current ? undefined : revision,
          })}
          aria-current={selected === revision ? "page" : undefined}
          className="rounded border px-2 py-1 text-primary hover:bg-secondary"
        >
          Revision {revision}
          {is_current && " (current)"}
        </Link>
      ))}
    </nav>
  );
}

function EffectPolicy({ effect, study }: { effect: Science["effects"][number]; study: Science }) {
  const method = study.steps.find((step) => step.id === effect.primary_step)?.method;
  const results = study.results.filter((result) => effect.result_ids.includes(result.id));
  return (
    <article className="space-y-2 rounded border p-3">
      <h4 className="text-base font-medium">{effect.outcome}</h4>
      <Definitions
        values={{
          Population: effect.target_population,
          Intervention: effect.intervention,
          Comparison: effect.comparator,
          Horizon: effect.horizon,
          Weighting: effect.weighting,
          Method: method?.definition,
          Version: method && (
            <code translate="no">
              {method.id} · v{method.version}
            </code>
          ),
        }}
      />
      <ul className="space-y-2">
        {results.map((result) => {
          const { inference, dimensions, coverage } = result;
          return (
            <li key={result.id} className="space-y-1">
              <p>{result.inference_meaning}</p>
              <Definitions
                values={{
                  Procedure: inference?.procedure,
                  Uncertainty: inference?.uncertainty,
                  "Reference distribution": inference?.reference_distribution,
                  "Null hypothesis": inference?.null_hypothesis,
                  "Test direction": inference?.tails?.replaceAll("_", " "),
                  "Confidence level": inference?.confidence_level,
                  Indices: dimensions?.map((d) => d.indices.join(", ")).join(" · "),
                  "Interval coverage": coverage === "none" ? undefined : coverage,
                  "Joint coverage rule": result.joint_coverage_rule,
                }}
              />
            </li>
          );
        })}
      </ul>
    </article>
  );
}

function Cohort({ study }: { study: Science }) {
  const { data, claims, checks, steps } = study;
  const { anchored_window: anchor, units } = data;
  const check = anchor && checks.find(({ id }) => id === anchor.check_id);
  const step = check && steps.find(({ id }) => id === check.step_id);
  const parameters =
    anchor &&
    step?.method.parameters?.filter(
      ({ name }) => name === anchor.labels_parameter || name === anchor.roster_period_parameter,
    );
  return (
    <details className="space-y-3 rounded border p-3">
      <summary className="cursor-pointer text-base font-medium">Cohort and Evidence</summary>
      <Definitions
        values={{
          Eligibility: data.eligible_records,
          "Time window": data.time_window,
          Missingness: data.missingness,
          "Assignment unit": units.assignment,
          "Observation unit": units.observation,
          "Analysis unit": units.analysis,
          "Inference unit": units.inference,
        }}
      />
      <ul className="space-y-2" aria-label="Bound columns">
        {data.bindings.map(({ id, column_id, meaning }) => (
          <li key={id} title={column_id}>
            <EvidenceLink evidence={`columns.${column_id}.identity`}>{meaning}</EvidenceLink>
          </li>
        ))}
      </ul>
      <ul className="space-y-3">
        {claims.map((claim) => (
          <li key={claim.id} className="space-y-1">
            <p className="text-xs text-muted-foreground first-letter:uppercase">
              {claim.basis.replaceAll("_", " ")}
            </p>
            <p>{claim.statement}</p>
            <EvidenceLinks keys={claim.evidence_keys} />
            {anchor?.claim_id === claim.id && (
              <>
                <p>
                  Timing anchor · Coverage check <code translate="no">{anchor.check_id}</code>
                </p>
                <MethodParameters parameters={parameters ?? []} />
              </>
            )}
          </li>
        ))}
      </ul>
    </details>
  );
}

function PolicyPanel({ policy }: { policy: Policy | null }) {
  if (!policy) return <p className="subtext">No accepted policy for this run.</p>;
  const { scientific_policy: study, material_review: review = [] } = policy;
  return (
    <section
      className="min-w-0 space-y-3 break-words text-sm"
      aria-label="Accepted Experiment Policy"
    >
      <h3 className="text-base font-semibold">Experiment Policy Revision {policy.revision}</h3>
      <IdentityDetails summary="Policy Digest" values={[["SHA-256", policy.digest]]} />
      {study.effects.map((effect) => (
        <EffectPolicy key={effect.id} effect={effect} study={study} />
      ))}
      <details className="space-y-3 rounded border p-3">
        <summary className="cursor-pointer text-base font-medium">Analysis Steps</summary>
        <ol className="space-y-3">
          {study.steps.map((step) => (
            <li key={step.id} className="space-y-1">
              <StepDetails step={step} />
              <details className="space-y-2">
                <summary className="cursor-pointer text-primary">Method Requirements</summary>
                <MethodParameters parameters={step.method.parameters ?? []} />
                <Definitions
                  values={{
                    "Admissible inputs": step.method.admissible_inputs,
                    "Selection rule": step.method.selection_rule,
                    Correctness: step.method.correctness,
                  }}
                />
              </details>
            </li>
          ))}
        </ol>
      </details>
      <Cohort study={study} />
      {review.length > 0 && (
        <details className="space-y-3 rounded border p-3">
          <summary className="cursor-pointer text-base font-medium">
            Independent Design Review
          </summary>
          <ul className="space-y-3">
            {review.map(({ kind, id, status, rationale, claim_ids = [], evidence_keys }) => (
              <li key={`${kind}:${id}`} className="space-y-1">
                <p className="text-xs text-muted-foreground">
                  <code translate="no">{id}</code> · {kind} · {status}
                </p>
                <p>{rationale}</p>
                {claim_ids.length > 0 && (
                  <p className="text-xs text-muted-foreground">
                    Policy claims <code translate="no">{claim_ids.join(", ")}</code>
                  </p>
                )}
                <EvidenceLinks keys={evidence_keys} />
              </li>
            ))}
          </ul>
        </details>
      )}
      {study.checks.length > 0 && (
        <details className="space-y-3 rounded border p-3">
          <summary className="cursor-pointer text-base font-medium">Checks</summary>
          <ul className="space-y-4">
            {study.checks.map((check) => (
              <li key={check.id} className="space-y-1">
                <p className="font-medium">
                  {check.purpose}
                  {check.required && " · Required"}
                </p>
                <Definitions
                  values={{
                    ...(check.partial_release
                      ? {
                          "Withhold only": check.partial_release.withhold.join(", "),
                          "Why others stand alone": check.partial_release.justification,
                        }
                      : {}),
                    "If it fails": check.on_failure,
                    "If missing": check.on_missing,
                    "If inconclusive": check.on_inconclusive,
                  }}
                />
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}

function SavedPolicy({ runId, revision }: { runId: string; revision: number }) {
  const saved = api.useQuery("get", "/api/analysis-runs/{run_id}/design/policies/{revision}", {
    params: { path: { run_id: runId, revision } },
  });
  if (saved.isPending) return <p role="status">Loading saved policy…</p>;
  if (saved.error || !saved.data) return <RetryError query={saved} />;
  return (
    <>
      <p className="subtext">Historical policy revision</p>
      <PolicyPanel policy={saved.data.policy} />
    </>
  );
}

export function DesignInspector({
  runId,
  section,
  policyRevision,
}: {
  runId: string;
  section: DesignSection;
  policyRevision?: number;
}) {
  const design = api.useQuery("get", "/api/analysis-runs/{run_id}/design", {
    params: { path: { run_id: runId } },
  });
  if (design.isPending) return <p role="status">Loading Design…</p>;
  if (!design.data) return <RetryError query={design} label="Retry Design" />;
  const { policy, disposition, history } = design.data;
  if (section === "coding") return <CodingInspector runId={runId} policyDigest={policy?.digest} />;
  if (section === "policy") {
    return (
      <section className="space-y-3" aria-label="Policy">
        <RevisionLinks history={history} selected={policyRevision ?? policy?.revision} />
        {policyRevision !== undefined && policyRevision !== policy?.revision ? (
          <SavedPolicy runId={runId} revision={policyRevision} />
        ) : (
          <PolicyPanel policy={policy} />
        )}
      </section>
    );
  }
  return (
    <section className="min-w-0 space-y-3" aria-label="Design overview">
      {!!design.data.decisions?.length && (
        <details className="rounded border p-3">
          <summary className="cursor-pointer">
            Saved decisions ({design.data.decisions.length})
          </summary>
          {design.data.decisions.map((item) => (
            <div className="mt-3 break-words" key={item.id + "." + item.revision}>
              <p className="font-medium">
                {item.id.replaceAll("_", " ")} · r{item.revision}
              </p>
              <p>{item.statement}</p>
              <EvidenceLinks keys={item.evidence_keys} />
            </div>
          ))}
        </details>
      )}
      {design.data.objections?.map((item, index) => (
        <details key={index} className="rounded border p-3">
          <summary className="cursor-pointer">
            Scientific objection · {item.decision_ids.join(", ")}
          </summary>
          <p>{item.explanation}</p>
          <EvidenceLinks keys={[item.evidence_key]} />
        </details>
      ))}
      {design.data.scientific_challenge && (
        <details className="rounded border p-3">
          <summary className="cursor-pointer">Independent scientific review</summary>
          <p className="my-3">{design.data.scientific_challenge.summary}</p>
          <Definitions
            values={{
              Identification: design.data.scientific_challenge.checks.identification,
              Counterfactual: design.data.scientific_challenge.checks.counterfactual,
              "Outcome model": design.data.scientific_challenge.checks.mean_structure,
              Uncertainty: design.data.scientific_challenge.checks.inference_support,
              Calculation: design.data.scientific_challenge.checks.numerical_contract,
            }}
          />
          {design.data.scientific_challenge.checks.scope_resolutions?.map((item) => (
            <div key={item.effect_id + item.issue} className="mt-2 break-words">
              <p className="font-medium">
                {item.effect_id} · {item.issue.replaceAll("_", " ")}
              </p>
              <p>
                {item.procedure} {item.justification}
              </p>
            </div>
          ))}
        </details>
      )}
      {design.data.coding_reviews?.map(({ review, draft_sha256 }, index) => (
        <div key={draft_sha256 + index} className="space-y-2 rounded border p-3 break-words">
          <h3 className="font-medium">
            Coding review {index + 1} · {review.gaps?.length ? "Clarification needed" : "Passed"}
          </h3>
          <p>{review.summary}</p>
          {!!review.selection_rules?.length && (
            <details>
              <summary className="cursor-pointer">Selection rules</summary>
              {review.selection_rules.map((rule) => (
                <p className="mt-2" key={rule.step_id}>
                  <strong>{rule.step_id.replaceAll("_", " ")}</strong> · {rule.procedure}
                </p>
              ))}
            </details>
          )}
          {review.gaps?.map((gap, i) => (
            <div key={i}>
              <p className="subtext">
                {gap.decision_ids.join(", ")} · {gap.result_ids.join(", ")}
              </p>
              <p>
                {gap.ambiguity} {gap.alternatives}
              </p>
            </div>
          ))}
        </div>
      ))}
      {disposition && (
        <div className="space-y-2 rounded border p-3">
          <h3 className="font-medium">{dispositions[disposition.kind]}</h3>
          <p className="whitespace-pre-wrap break-words">{disposition.reason}</p>
          <EvidenceLinks keys={disposition.evidence_keys} />
        </div>
      )}
      {policy && (
        <ul className="divide-y rounded border px-3 text-sm" aria-label="Policy effects">
          {policy.scientific_policy.effects.map((effect) => (
            <li key={effect.id} className="space-y-1 break-words py-2">
              <p className="font-medium">{effect.outcome}</p>
              <p className="line-clamp-2 text-muted-foreground sm:line-clamp-none">
                {effect.intervention} vs {effect.comparator} · {effect.horizon}
              </p>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
