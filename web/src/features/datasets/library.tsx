import { Link, useNavigate } from "@tanstack/react-router";
import { ArrowUpRight, Database, FileSpreadsheet, Search } from "lucide-react";
import { api, fileSize } from "@/lib/api/client";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Loading, RetryError } from "@/components/feedback";
import { datasetName } from "./name";
import { DatasetPaging } from "./paging";
import { UploadDialog } from "./upload-dialog";
import "./datasets.css";

const savedDate = new Intl.DateTimeFormat(undefined, { dateStyle: "medium" });

export default function DatasetLibrary({ page, search }: { page: number; search: string }) {
  const navigate = useNavigate();
  const query = api.useQuery("get", "/api/datasets", {
    params: { query: { page, search } },
  });
  const data = query.data;
  function go(page: number, term = search) {
    void navigate({ to: "/datasets", search: { page, search: term } });
  }
  return (
    <>
      <div className="page-heading">
        <h1>
          Dataset library<span className="text-primary">.</span>
        </h1>
        <UploadDialog />
      </div>
      <section className="panel" aria-labelledby="library-heading">
        <div className="panel-heading">
          <h2 id="library-heading" className="panel-title">
            <Database size={14} aria-hidden="true" />
            {search ? "Search results" : "All datasets"}
          </h2>
          <form
            key={search}
            role="search"
            className="flex items-center gap-2"
            onSubmit={(event) => {
              event.preventDefault();
              const term = new FormData(event.currentTarget).get("search");
              go(1, typeof term === "string" ? term.trim() : "");
            }}
          >
            <Input
              name="search"
              aria-label="Search datasets"
              type="search"
              placeholder="Search by title…"
              defaultValue={search}
              maxLength={200}
              className="h-8 w-44 text-xs"
            />
            <Button type="submit" variant="outline" size="icon-sm" aria-label="Search">
              <Search size={14} aria-hidden="true" />
            </Button>
          </form>
        </div>
        {query.isPending ? (
          <Loading>Loading datasets…</Loading>
        ) : query.error ? (
          <RetryError query={query} />
        ) : data && data.items.length > 0 ? (
          <div className="table-scroll">
            <table className="dataset-table library-table">
              <caption className="sr-only">Saved datasets</caption>
              <thead>
                <tr>
                  <th scope="col">DATASET</th>
                  <th scope="col">ROWS</th>
                  <th scope="col">COLUMNS</th>
                  <th scope="col">SIZE</th>
                  <th scope="col">SAVED</th>
                  <th scope="col">
                    <span className="sr-only">Status</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((dataset) => (
                  <tr key={dataset.id}>
                    <td>
                      <Link
                        to="/datasets/$datasetId"
                        params={{ datasetId: dataset.id }}
                        search={{ page: 1 }}
                        className="dataset-name"
                      >
                        <FileSpreadsheet size={19} className="text-primary" aria-hidden="true" />
                        <span className="line-clamp-2">{datasetName(dataset)}</span>
                        <ArrowUpRight
                          size={14}
                          className="ml-4 text-muted-foreground max-sm:hidden"
                          aria-hidden="true"
                        />
                      </Link>
                    </td>
                    <td className="tabular-nums">{dataset.version.row_count.toLocaleString()}</td>
                    <td className="tabular-nums">{dataset.version.columns.length}</td>
                    <td>{fileSize(dataset.version.size_bytes)}</td>
                    <td>{savedDate.format(new Date(dataset.created_at))}</td>
                    <td>
                      <span className="tag">v{dataset.version.number} / saved</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="library-empty">
            <div className="library-empty-icon">
              <FileSpreadsheet size={25} aria-hidden="true" />
            </div>
            <h2>
              {page > 1
                ? "No datasets on this page"
                : search
                  ? "No matching datasets"
                  : "No saved datasets"}
            </h2>
            <p className="subtext">
              {search
                ? "Try a different title or clear your search."
                : "Upload a CSV to preview its rows and columns."}
            </p>
            {search && (
              <Button variant="outline" onClick={() => go(1, "")}>
                Clear search
              </Button>
            )}
          </div>
        )}
        {data && (
          <DatasetPaging page={data.page} hasNext={data.has_next} name="dataset" onPage={go} />
        )}
      </section>
    </>
  );
}
