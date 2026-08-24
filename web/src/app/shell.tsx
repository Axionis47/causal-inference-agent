import { useQuery } from "@tanstack/react-query";
import { Link, Outlet, useNavigate, useParams } from "@tanstack/react-router";
import { ChevronRight, Library, LogOut } from "lucide-react";
import { api, datasetQuery, queryClient } from "@/lib/api/client";
import { Brand } from "@/components/brand";
import { Button } from "@/components/ui/button";
import { ErrorMessage } from "@/components/feedback";
import { datasetName } from "@/features/datasets/name";
import { WorkspaceNavigation } from "./workspace-navigation";

export function Shell() {
  const user = api.useQuery("get", "/api/auth/me");
  const { datasetId } = useParams({ strict: false });
  const dataset = useQuery({
    ...datasetQuery(datasetId ?? ""),
    enabled: !!datasetId,
  });
  const name = dataset.data && datasetName(dataset.data);
  const navigate = useNavigate();
  const logout = api.useMutation("post", "/api/auth/logout", {
    onSuccess: async () => {
      queryClient.clear();
      await navigate({ to: "/login" });
    },
  });
  return (
    <div className="min-h-dvh">
      <a href="#main" className="skip-link">
        Skip to content
      </a>
      <div className="workspace-header">
        <header className="topbar">
          <Brand />
          <nav className="dataset-path" aria-label="Breadcrumb">
            <Link
              to="/datasets"
              search={{ page: 1, search: "" }}
              activeOptions={{ exact: true, includeSearch: false }}
              className="inline-flex shrink-0 items-center gap-2 text-primary underline-offset-4"
            >
              <Library size={17} aria-hidden="true" className="max-sm:hidden" />
              Dataset library
            </Link>
            {datasetId && (
              <>
                <ChevronRight
                  size={16}
                  aria-hidden="true"
                  className="shrink-0 max-sm:hidden"
                />
                <span
                  aria-current="location"
                  className="max-w-full truncate text-base font-semibold text-foreground"
                  title={name}
                >
                  {name ??
                    (dataset.isPending
                      ? "Loading dataset…"
                      : "Dataset unavailable")}
                </span>
              </>
            )}
          </nav>
          <div className="account">
            <span className="account-email">{user.data?.email}</span>
            <Button
              variant="ghost"
              size="sm"
              disabled={logout.isPending}
              onClick={() => logout.mutate({})}
            >
              <LogOut size={14} aria-hidden="true" />
              <span className="max-sm:sr-only">Log out</span>
            </Button>
          </div>
        </header>
        {dataset.data && <WorkspaceNavigation dataset={dataset.data} />}
      </div>
      <main id="main" className="main-content">
        {logout.error ? <ErrorMessage error={logout.error} /> : null}
        <Outlet />
      </main>
    </div>
  );
}
