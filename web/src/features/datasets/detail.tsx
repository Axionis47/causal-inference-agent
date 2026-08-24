import { useQuery } from "@tanstack/react-query";
import { useNavigate } from "@tanstack/react-router";
import { Download, Table2 } from "lucide-react";
import { api, datasetQuery, fileSize } from "@/lib/api/client";
import { Button } from "@/components/ui/button";
import { Loading, RetryError } from "@/components/feedback";
import type { components } from "@/lib/api/schema";
import { IdentityDetails } from "@/components/identity-details";
import { datasetName } from "./name";
import { DatasetPaging } from "./paging";
import "./datasets.css";

function PreviewTable({
  preview,
  onPage,
}: {
  preview: components["schemas"]["Preview"];
  onPage: (page: number) => void;
}) {
  const { page, page_size, total_rows, columns, rows } = preview;
  const offset = (page - 1) * page_size;
  const range = rows.length
    ? `Rows ${offset + 1}–${offset + rows.length} of ${total_rows.toLocaleString()}`
    : "No rows on this page";
  return (
    <>
      <div
        className="table-scroll"
        tabIndex={0}
        role="region"
        aria-label="Scrollable dataset preview"
      >
        <table className="dataset-table preview-table">
          <caption className="sr-only">Original CSV values</caption>
          <thead>
            <tr>
              <th scope="col">#</th>
              {columns.map((name, column) => (
                <th key={column} scope="col">
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={offset + index}>
                <td>{offset + index + 1}</td>
                {columns.map((_, column) => {
                  const value = row[column] ?? "";
                  return (
                    <td key={column} title={value}>
                      {value || (
                        <span aria-label="Empty cell" className="text-muted-foreground">
                          ∅
                        </span>
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <DatasetPaging
        page={page}
        range={range}
        hasNext={page * page_size < total_rows}
        name="preview"
        onPage={onPage}
      />
    </>
  );
}

export default function DatasetDetail({ datasetId, page }: { datasetId: string; page: number }) {
  const navigate = useNavigate();
  const dataset = useQuery(datasetQuery(datasetId));
  const preview = api.useQuery("get", "/api/datasets/{dataset_id}/preview", {
    params: { path: { dataset_id: datasetId }, query: { page, page_size: 25 } },
  });
  if (dataset.isPending) return <Loading>Opening dataset…</Loading>;
  if (dataset.error || !dataset.data) {
    return <RetryError query={dataset} />;
  }
  const { version, title } = dataset.data;
  const name = datasetName(dataset.data);
  return (
    <>
      <div className="eyebrow">SOURCE / VERSION {version.number.toString().padStart(2, "0")}</div>
      <div className="page-heading">
        <h1 className="min-w-0 [overflow-wrap:anywhere]">{name}</h1>
        <Button variant="outline" asChild>
          <a href={`/api/datasets/${datasetId}/file`}>
            <Download size={14} aria-hidden="true" />
            Download original
          </a>
        </Button>
      </div>
      <div className="detail-meta">
        <span>
          ROWS <strong>{version.row_count.toLocaleString()}</strong>
        </span>
        <span>
          COLUMNS <strong>{version.columns.length}</strong>
        </span>
        <span>
          SIZE <strong>{fileSize(version.size_bytes)}</strong>
        </span>
      </div>
      <section className="panel" aria-labelledby="preview-heading">
        <div className="panel-heading">
          <h2 id="preview-heading" className="panel-title">
            <Table2 size={14} aria-hidden="true" />
            Data preview
          </h2>
          <span className="eyebrow">READ ONLY</span>
        </div>
        {preview.isPending ? (
          <Loading>Reading source rows…</Loading>
        ) : preview.error ? (
          <RetryError query={preview} label="Retry preview" />
        ) : (
          <PreviewTable
            preview={preview.data}
            onPage={(page) =>
              void navigate({
                to: "/datasets/$datasetId",
                params: { datasetId },
                search: { page },
              })
            }
          />
        )}
      </section>
      <div className="mt-6">
        <IdentityDetails
          summary="Source identity"
          values={[
            ["Original title", name !== title ? title : null],
            ["Original file", version.filename],
            ["Dataset ID", dataset.data.id],
            ["Version ID", version.id],
            ["SHA-256", version.sha256],
          ]}
        />
      </div>
    </>
  );
}
