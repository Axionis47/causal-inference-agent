import { useQuery } from "@tanstack/react-query";
import { Link, Outlet, useNavigate, useParams } from "@tanstack/react-router";
import { LogOut } from "lucide-react";
import { api, datasetQuery, queryClient } from "@/lib/api/client";
import { Brand } from "@/components/brand";
import { Button } from "@/components/ui/button";
import { ErrorMessage } from "@/components/feedback";
import { WorkspaceNavigation } from "./workspace-navigation";

export function Shell() {
  const user = api.useQuery("get", "/api/auth/me");
  const { datasetId } = useParams({ strict: false });
  const dataset = useQuery({
    ...datasetQuery(datasetId ?? ""),
    enabled: !!datasetId,
  });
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
          <div className="flex min-w-0 flex-wrap items-center gap-4">
            <Brand />
            <Link
              to="/datasets"
              search={{ page: 1, search: "" }}
              activeOptions={{ exact: true, includeSearch: false }}
              activeProps={{ className: "text-primary" }}
              className="whitespace-nowrap hover:underline"
            >
              Dataset library
            </Link>
          </div>
          {datasetId && (
            <span
              className="min-w-0 truncate text-foreground max-sm:order-last max-sm:basis-full"
              title={dataset.data?.title}
            >
              {dataset.data?.title ??
                (dataset.isPending
                  ? "Loading dataset…"
                  : "Dataset unavailable")}
            </span>
          )}
          <div className="account">
            <span className="account-email">{user.data?.email}</span>
            <Button
              variant="ghost"
              size="sm"
              disabled={logout.isPending}
              onClick={() => logout.mutate({})}
            >
              <LogOut size={14} aria-hidden="true" />
              <span>Log out</span>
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
