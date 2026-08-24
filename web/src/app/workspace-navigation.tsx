import { Link, useSearch } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import { conversationQuery, type Dataset } from "@/lib/api/client";

export function WorkspaceNavigation({ dataset }: { dataset: Dataset }) {
  const search = useSearch({ strict: false });
  const conversationId = search.conversation ?? search.fromConversation;
  const conversation = useQuery({
    ...conversationQuery(conversationId ?? ""),
    enabled: Boolean(conversationId),
  });
  const saved =
    conversation.data?.version_id === dataset.version.id ? conversation.data : undefined;
  const tab = {
    activeOptions: { exact: true, includeSearch: false },
    disabled: !!conversationId && conversation.isPending,
    params: { datasetId: dataset.id, versionId: dataset.version.id },
  };
  const runSearch = { conversation: saved?.id, run: search.run };
  return (
    <nav className="workspace-navigation" aria-label="Dataset workspace">
      <Link to="/datasets/$datasetId" {...tab} search={{ page: 1, fromConversation: saved?.id }}>
        Data
      </Link>
      <Link
        to="/datasets/$datasetId/context/$versionId"
        {...tab}
        search={{
          revision: search.revision ?? saved?.context_revision_id ?? undefined,
          section: "dataset",
          fromConversation: saved?.id,
        }}
      >
        Context
      </Link>
      <Link
        to="/datasets/$datasetId/chat/$versionId"
        {...tab}
        search={runSearch}
        resetScroll={false}
      >
        Chat
      </Link>
      <Link to="/datasets/$datasetId/analysis-runs/$versionId" {...tab} search={runSearch}>
        Analysis
      </Link>
    </nav>
  );
}
