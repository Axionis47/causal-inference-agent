import { expect, type APIRequestContext, type Locator, type Page } from "@playwright/test";
import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";

export function controls(page: Page | Locator) {
  return {
    button: (name: string) => page.getByRole("button", { name, exact: true }),
    link: (name: string) => page.getByRole("link", { name, exact: true }),
    dialog: (name: string) => page.getByRole("dialog", { name, exact: true }),
  };
}

export async function download(page: Page, link: Locator, filename?: string) {
  const ready = page.waitForEvent("download");
  await link.click();
  const file = await ready;
  if (filename) expect(file.suggestedFilename()).toBe(filename);
  return readFile(await file.path());
}

export const headers = { "X-Causal-Client": "web" };

export async function getJson(page: Page, path: string) {
  const response = await page.request.get(path);
  expect(response.status(), path).toBe(200);
  return response.json();
}

export function waitForPost(page: Page, path: string) {
  return page.waitForResponse(
    (response) => response.url().endsWith(path) && response.request().method() === "POST",
  );
}

export async function seedDataset(page: Page, title: string, csv: string) {
  const file = { name: "seed.csv", mimeType: "text/csv", buffer: Buffer.from(csv) };
  const response = await page.request.post("/api/datasets", {
    headers,
    multipart: { title, submission_id: randomUUID(), file },
  });
  expect(response.status()).toBe(201);
  return response.json();
}

export async function saveParallelEdit(
  request: APIRequestContext,
  version: string,
  parent: string,
) {
  const response = await request.post(`/api/versions/${version}/context/revisions`, {
    headers,
    data: {
      submission_id: randomUUID(),
      expected_revision_id: parent,
      state: "reviewed",
      edits: [
        {
          action: "add",
          key: "dataset.qualifications",
          statement: { value: "A second reviewer saved a qualification." },
        },
      ],
    },
  });
  expect(response.status()).toBe(201);
  return response.json();
}

export async function applyProposal(page: Page, message: string) {
  const { button, link } = controls(page);
  await button("Update context").click();
  await page.getByLabel("Your message", { exact: true }).fill(message);
  await button("Send message").click();
  await button("Apply changes").click({ timeout: 20_000 });
  await expect(link("Inspect saved revision")).toBeVisible();
}
