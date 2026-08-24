import createFetchClient from "openapi-fetch";
import createClient from "openapi-react-query";
import { QueryClient } from "@tanstack/react-query";
import type { paths, components } from "./schema";

export const client = createFetchClient<paths>({
  baseUrl: "",
  credentials: "same-origin",
  headers: { "X-Causal-Client": "web" },
});
client.use({
  onResponse({ request, response }) {
    if (!response.ok && !response.headers.get("content-type")?.includes("application/json")) {
      throw new Error("The server is temporarily unavailable. Please retry.");
    }
    if (
      response.status === 401 &&
      !request.url.endsWith("/api/auth/login") &&
      window.location.pathname !== "/login"
    ) {
      window.location.assign("/login");
    }
  },
});
export const api = createClient(client);
export const queryClient = new QueryClient({
  defaultOptions: { queries: { staleTime: 30_000, retry: false } },
});
export type Dataset = components["schemas"]["DatasetView"];

// The generated request type represents the binary field with a filename.
export function fileUpload<T extends Record<string, string>>(file: File, fields: T) {
  return {
    body: { ...fields, file: file.name },
    bodySerializer: () => {
      const data = new FormData();
      for (const [key, value] of Object.entries(fields)) data.set(key, value);
      data.set("file", file);
      return data;
    },
  };
}

export function datasetQuery(datasetId: string) {
  return api.queryOptions("get", "/api/datasets/{dataset_id}", {
    params: { path: { dataset_id: datasetId } },
  });
}

export function contextQuery(versionId: string) {
  return api.queryOptions("get", "/api/versions/{version_id}/context", {
    params: { path: { version_id: versionId } },
  });
}

export function invalidateContext(versionId: string) {
  return queryClient.invalidateQueries({ queryKey: contextQuery(versionId).queryKey, exact: true });
}

export function conversationQuery(conversationId: string) {
  return api.queryOptions("get", "/api/conversations/{conversation_id}", {
    params: { path: { conversation_id: conversationId } },
  });
}

export function errorMessage(error: unknown): string {
  if (error && typeof error === "object" && "detail" in error && typeof error.detail === "string")
    return error.detail;
  if (error instanceof Error) return error.message;
  return "The request could not be completed. Please try again.";
}

export function fileSize(bytes: number): string {
  return bytes >= 1024 * 1024
    ? `${(bytes / (1024 * 1024)).toFixed(1)} MB`
    : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}
