import { Link } from "@tanstack/react-router";
import { ErrorMessage } from "@/components/feedback";
import { api } from "@/lib/api/client";
import type { paths } from "@/lib/api/schema";

const endpoint = "/api/analysis-runs/{run_id}/execution" as const;
type Execution = paths[typeof endpoint]["get"]["responses"][200]["content"]["application/json"];

const labels: Record<Execution["state"], string> = {
  not_authorized: "Live execution unavailable",
  waiting_for_verification: "Live execution awaits verification",
  queued: "Live execution queued",
  admitted: "Live execution admitted",
  accepted: "Running the verified plan",
  completed: "Saving verified results",
  published: "Verified result saved",
  blocked: "Live execution blocked",
  revoked: "Live execution revoked",
};

export function useExecution(runId: string, enabled: boolean) {
  return api.useQuery("get", endpoint, { params: { path: { run_id: runId } } }, {
    enabled,
    refetchInterval: (query) => {
      const state = query.state.data?.state;
      return state && ["waiting_for_verification", "queued", "admitted", "accepted", "completed"].includes(state)
        ? 1500
        : false;
    },
  });
}

export function ExecutionStatus({
  query,
  runId,
  datasetId,
  versionId,
  conversation,
}: {
  query: ReturnType<typeof useExecution>;
  runId: string;
  datasetId: string;
  versionId: string;
  conversation: string;
}) {
  if (query.error) return <ErrorMessage error={query.error} />;
  const execution = query.data;
  if (!execution) return <p role="status" className="text-sm">Loading live execution…</p>;
  const { artifact, blocker, state } = execution;
  return (
    <section className="min-w-0 space-y-2 rounded border p-3 text-sm" aria-label="Live execution">
      <h3 className="font-semibold" role="status">{labels[state]}</h3>
      {blocker ? <p className="break-words">{blocker.detail}</p> : null}
      {artifact ? (
        <Link
          className="inline-flex rounded text-primary underline"
          to="/datasets/$datasetId/chat/$versionId"
          params={{ datasetId, versionId }}
          search={{
            conversation,
            view: "chat",
            result: { run: runId, id: artifact.id, version: artifact.version },
          }}
        >
          Open verified result in Chat
        </Link>
      ) : null}
    </section>
  );
}
