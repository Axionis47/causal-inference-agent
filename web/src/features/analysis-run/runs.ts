import { api, conversationQuery, queryClient } from "@/lib/api/client";
import type { components } from "@/lib/api/schema";

export const runRoute = "/datasets/$datasetId/analysis-runs/$versionId";
type Run = components["schemas"]["RunBinding"];
type Selection = components["schemas"]["SelectionPreview"];

export function runQuery(runId: string) {
  return api.queryOptions("get", "/api/analysis-runs/{run_id}", {
    params: { path: { run_id: runId } },
  });
}

export function runListQuery(
  conversation: string | undefined,
  page?: { offset: number },
) {
  return api.queryOptions(
    "get",
    "/api/analysis-runs",
    { params: { query: { conversation_id: conversation ?? "", ...page } } },
    { enabled: Boolean(conversation), staleTime: 0 },
  );
}

export function invalidateRunList(conversation: string) {
  // Omitting the offset matches every cached page for just this conversation.
  return queryClient.invalidateQueries({
    queryKey: runListQuery(conversation).queryKey,
  });
}

export class SelectionChanged extends Error {}

export function refreshSelection(conversation: string) {
  return Promise.all([
    invalidateRunList(conversation),
    queryClient.invalidateQueries({
      queryKey: conversationQuery(conversation).queryKey,
    }),
  ]);
}

export function publishedResultsQuery(
  conversation: string,
  offset?: number,
  search = "",
) {
  // The path alone matches all cached pages belonging to this conversation.
  const path = { conversation_id: conversation };
  return api.queryOptions(
    "get",
    "/api/conversations/{conversation_id}/analysis-results",
    {
      params:
        offset === undefined ? { path } : { path, query: { offset, search } },
    },
  );
}

export function matchesDataset(
  input: Run | Selection,
  datasetId: string,
  versionId: string,
) {
  return input.dataset_id === datasetId && input.version_id === versionId;
}

export function matchesRun(
  run: Run,
  datasetId: string,
  versionId: string,
  conversation?: string,
) {
  return (
    matchesDataset(run, datasetId, versionId) &&
    (!conversation || run.conversation_id === conversation)
  );
}
