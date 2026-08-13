import { ErrorMessage } from "@/components/feedback";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api/client";
import type { paths } from "@/lib/api/schema";
import { MethodParameters } from "./parameters";

const codingEndpoint = "/api/analysis-runs/{run_id}/coding" as const;
type Coding = paths[typeof codingEndpoint]["get"]["responses"][200]["content"]["application/json"];

const states: Record<Coding["state"], string> = {
  not_enabled: "Synthetic Coding unavailable",
  waiting_for_policy: "Waiting for an accepted policy",
  queued: "Coding queued",
  coding: "Building typed plan",
  verifying: "Verifying on synthetic data",
  verified: "Verified on synthetic data",
  blocked: "Coding blocked",
};

export function codingStatus(view: Coding | undefined) {
  return view && view.state !== "not_enabled" ? states[view.state] : "Ready for Coding";
}

export function useRunCoding(runId: string, policyDigest: string | undefined, enabled: boolean) {
  return api.useQuery(
    "get",
    codingEndpoint,
    { params: { path: { run_id: runId } } },
    {
      enabled: enabled && Boolean(policyDigest),
      refetchInterval: (query) => {
        const view = query.state.data;
        const state = view?.state;
        const stale = Boolean(view && view.policy_digest !== policyDigest);
        const pending = state === "queued" || state === "coding" || state === "verifying";
        return stale || pending ? 1500 : false;
      },
    },
  );
}

function IdentityDetails({
  summary,
  values,
}: {
  summary: string;
  values: [string, string | null | undefined][];
}) {
  return (
    <details className="min-w-0 rounded border p-3 text-sm">
      <summary className="cursor-pointer font-medium">{summary}</summary>
      <dl className="mt-2 space-y-2">
        {values.map(([name, value]) => value ? (
          <div key={name}>
            <dt className="text-muted-foreground">{name}</dt>
            <dd className="break-all text-xs" translate="no">
              {value}
            </dd>
          </div>
        ) : null)}
      </dl>
    </details>
  );
}

export function CodingInspector({
  query,
  policyDigest,
}: {
  query: ReturnType<typeof useRunCoding>;
  policyDigest: string | undefined;
}) {
  if (!policyDigest) {
    return <p className="text-sm text-muted-foreground">{states.waiting_for_policy}.</p>;
  }
  if (query.isPending) return <p role="status">Loading Coding…</p>;
  if (!query.data && query.error) {
    return (
      <div className="space-y-2">
        <ErrorMessage error={query.error} />
        <Button variant="outline" onClick={() => void query.refetch()}>
          Retry Loading Coding
        </Button>
      </div>
    );
  }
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
          <p className="text-xs text-muted-foreground">
            Policy revision {view.policy_revision}
          </p>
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
                  <p className="font-medium">
                    <code className="break-all" translate="no">{step.id}</code>
                  </p>
                  <p className="text-xs text-muted-foreground" translate="no">{step.operation}</p>
                  {step.inputs.length ? (
                    <p><span className="text-muted-foreground">Inputs</span>{" "}
                      {step.inputs.map((input) => input.reference).join(", ")}
                    </p>
                  ) : null}
                  {step.outputs.length ? (
                    <p><span className="text-muted-foreground">Outputs</span>{" "}
                      {step.outputs.map((output) => `${output.id} (${output.meaning})`).join(", ")}
                    </p>
                  ) : null}
                  {step.depends_on.length ? (
                    <p><span className="text-muted-foreground">Depends on</span>{" "}
                      {step.depends_on.join(", ")}
                    </p>
                  ) : null}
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
              ["Verification profile", receipt.profile?.id],
              ["Verification gate SHA-256", receipt.profile?.gate_sha256],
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
