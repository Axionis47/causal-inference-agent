import { RetryError } from "@/components/feedback";
import { api } from "@/lib/api/client";
import type { components } from "@/lib/api/schema";
import { IdentityDetails } from "@/components/identity-details";
import { MethodParameters, StepDetails } from "./details";

type Coding = components["schemas"]["CodingView"];

const states: Record<Coding["state"], string> = {
  not_enabled: "Synthetic Coding unavailable",
  waiting_for_policy: "Waiting for an accepted policy",
  queued: "Coding queued",
  coding: "Building typed plan",
  verifying: "Verifying on synthetic data",
  verified: "Verified on synthetic data",
  blocked: "Coding blocked",
};

export function CodingInspector({ runId, policyDigest }: { runId: string; policyDigest?: string }) {
  const query = api.useQuery(
    "get",
    "/api/analysis-runs/{run_id}/coding",
    { params: { path: { run_id: runId } } },
    { enabled: !!policyDigest },
  );
  if (!policyDigest) {
    return <p className="text-sm text-muted-foreground">{states.waiting_for_policy}.</p>;
  }
  if (query.isPending) return <p role="status">Loading Coding…</p>;
  if (!query.data && query.error) return <RetryError query={query} label="Retry Coding" />;
  const view = query.data;
  if (!view) return null;
  if (view.policy_digest && view.policy_digest !== policyDigest) {
    return <p role="status">Loading Coding for the current policy…</p>;
  }
  const { candidate, receipt, blocker } = view;
  return (
    <section className="min-w-0 space-y-3" aria-label="Coding and verification">
      <div role="status" className="space-y-1">
        <h3 className="font-semibold">{states[view.state]}</h3>
        {view.policy_revision !== null ? (
          <p className="text-xs text-muted-foreground">Policy revision {view.policy_revision}</p>
        ) : null}
      </div>
      {blocker ? (
        <div className="space-y-1 rounded border p-3 text-sm">
          <p className="whitespace-pre-wrap break-words">{blocker.detail}</p>
          <code className="break-all text-xs text-muted-foreground" translate="no">
            {blocker.code}
          </code>
        </div>
      ) : null}
      {candidate ? (
        <>
          <details className="min-w-0 rounded border p-3 text-sm">
            <summary className="cursor-pointer font-medium">
              Typed Plan ({candidate.plan.steps.length} steps)
            </summary>
            <ol className="mt-2 divide-y">
              {candidate.plan.steps.map((step) => (
                <li key={step.id} className="space-y-1 break-words py-2">
                  <StepDetails step={step} />
                  <MethodParameters parameters={step.parameters} />
                </li>
              ))}
            </ol>
          </details>
          <IdentityDetails
            summary="Candidate Identities"
            values={[
              ["Candidate ID", candidate.id],
              ["Policy SHA-256", candidate.policy_digest],
              ["Plan SHA-256", candidate.plan_sha256],
              ["Dispatch SHA-256", candidate.dispatch_sha256],
              ["Library lock SHA-256", candidate.requirements_sha256],
              ["Program SHA-256", candidate.program_sha256],
              ["Runner SHA-256", candidate.driver_sha256],
            ]}
          />
        </>
      ) : null}
      {receipt ? (
        <>
          <details className="min-w-0 rounded border p-3 text-sm">
            <summary className="cursor-pointer font-medium">
              Verification Checks ({receipt.checks.length})
            </summary>
            <ul className="mt-2 space-y-2">
              {receipt.checks.map((check) => (
                <li key={check.name} className="space-y-1 break-words">
                  <p className="flex flex-wrap gap-x-2">
                    <span className={check.passed ? "text-primary" : "text-destructive"}>
                      {check.passed ? "Passed" : "Failed"}
                    </span>
                    <span>{check.name.replaceAll("_", " ")}</span>
                  </p>
                  <p className="text-xs text-muted-foreground">{check.detail}</p>
                </li>
              ))}
            </ul>
          </details>
          <IdentityDetails
            summary="Verification Receipt"
            values={[
              ["Candidate ID", receipt.candidate_id],
              ["Library lock SHA-256", receipt.requirements_sha256],
              ["Verification profile", receipt.profile.id],
              ["Verification gate SHA-256", receipt.profile.gate_sha256],
              ["Runtime SHA-256", receipt.runtime_sha256],
              ["Fixture SHA-256", receipt.fixture_sha256],
              ["Frozen inputs SHA-256", receipt.frozen_inputs_sha256],
              ["Verifier SHA-256", receipt.verifier_sha256],
              ["Verified at", receipt.verified_at],
            ]}
          />
        </>
      ) : null}
    </section>
  );
}
