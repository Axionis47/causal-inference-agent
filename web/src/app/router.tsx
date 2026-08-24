import { lazy } from "react";
import {
  createRootRoute,
  createRoute,
  createRouter,
  redirect,
  retainSearchParams,
} from "@tanstack/react-router";
import { z } from "zod";
import { client, queryClient } from "@/lib/api/client";
import { Shell } from "./shell";
import { ErrorMessage, Loading } from "@/components/feedback";

const LoginPage = lazy(() => import("@/features/auth/login"));
const DatasetLibrary = lazy(() => import("@/features/datasets/library"));
const DatasetDetail = lazy(() => import("@/features/datasets/detail"));
const ContextWorkspace = lazy(() => import("@/features/context/workspace"));
const ChatWorkspace = lazy(() => import("@/features/chat/workspace"));
const AnalysisRunWorkspace = lazy(() => import("@/features/analysis-run/workspace"));

const root = createRootRoute({
  notFoundComponent: () => (
    <main className="p-10">
      <h1>Page not found</h1>
      <a href="/datasets" className="text-primary">
        Return to dataset library
      </a>
    </main>
  ),
  errorComponent: ({ error }) => (
    <main className="p-10">
      <ErrorMessage error={error} />
      <a href="/datasets" className="text-primary">
        Return to dataset library
      </a>
    </main>
  ),
});
const index = createRoute({
  getParentRoute: () => root,
  path: "/",
  beforeLoad: () => {
    throw redirect({ to: "/datasets", search: { page: 1, search: "" } });
  },
});
const login = createRoute({
  getParentRoute: () => root,
  path: "/login",
  component: LoginPage,
});
const protectedRoute = createRoute({
  getParentRoute: () => root,
  id: "_authenticated",
  component: Shell,
  beforeLoad: async () => {
    await queryClient.fetchQuery({
      queryKey: ["get", "/api/auth/me"],
      queryFn: async () => {
        const { data, error, response } = await client.GET("/api/auth/me");
        if (response.status === 401) throw redirect({ to: "/login" });
        if (error) throw error;
        return data;
      },
    });
  },
});
const optionalId = z.uuid().optional().catch(undefined);
const pageNumber = z.coerce.number().int().min(1).max(100_000);
const pageSchema = pageNumber.catch(1);
const library = createRoute({
  getParentRoute: () => protectedRoute,
  path: "/datasets",
  validateSearch: z.object({
    page: pageSchema,
    search: z.string().max(200).catch(""),
  }),
  component: () => <DatasetLibrary {...library.useSearch()} />,
});
const detail = createRoute({
  getParentRoute: () => protectedRoute,
  path: "/datasets/$datasetId",
  validateSearch: z.object({
    page: pageSchema,
    fromConversation: optionalId,
  }),
  search: { middlewares: [retainSearchParams(["fromConversation"])] },
  component: () => (
    <DatasetDetail datasetId={detail.useParams().datasetId} page={detail.useSearch().page} />
  ),
});
const context = createRoute({
  getParentRoute: () => protectedRoute,
  path: "/datasets/$datasetId/context/$versionId",
  validateSearch: z.object({
    revision: optionalId,
    fromConversation: optionalId,
    section: z
      .string()
      .regex(/^(dataset|concepts|relationships|columns\.[a-f0-9]{32})$/)
      .catch("dataset"),
  }),
  search: { middlewares: [retainSearchParams(["fromConversation"])] },
  component: () => {
    const params = context.useParams();
    return <ContextWorkspace key={params.versionId} {...params} {...context.useSearch()} />;
  },
});
const chat = createRoute({
  getParentRoute: () => protectedRoute,
  path: "/datasets/$datasetId/chat/$versionId",
  validateSearch: z.object({
    conversation: optionalId,
    run: optionalId,
    revision: optionalId,
    result: z
      .object({
        run: z.string().uuid(),
        id: z.string().uuid(),
        version: z.number().int().positive(),
      })
      .optional()
      .catch(undefined),
  }),
  component: () => <ChatWorkspace {...chat.useParams()} {...chat.useSearch()} />,
});
const analysisRuns = createRoute({
  getParentRoute: () => protectedRoute,
  path: "/datasets/$datasetId/analysis-runs/$versionId",
  validateSearch: z.object({
    conversation: optionalId,
    run: optionalId,
    section: z
      .enum(["overview", "policy", "coding", "evidence", "events"])
      .optional()
      .catch(undefined),
    evidence: z.string().max(250).optional().catch(undefined),
    policyRevision: pageNumber.optional().catch(undefined),
  }),
  component: () => {
    const params = analysisRuns.useParams();
    const search = analysisRuns.useSearch();
    return (
      <AnalysisRunWorkspace
        key={`${params.versionId}:${search.conversation ?? ""}`}
        {...params}
        {...search}
      />
    );
  },
});

export const router = createRouter({
  routeTree: root.addChildren([
    index,
    login,
    protectedRoute.addChildren([library, detail, context, chat, analysisRuns]),
  ]),
  defaultPendingComponent: Loading,
});
declare module "@tanstack/react-router" {
  interface Register {
    router: typeof router;
  }
}
