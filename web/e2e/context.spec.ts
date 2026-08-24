import { test, expect } from "@playwright/test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { components } from "../src/lib/api/schema";
import { login } from "./login";
import { controls, download, getJson, seedDataset } from "./support";

test.beforeEach(({ page }) => login(page));

test(
  "source notes upload, original download, and reopening",
  { tag: "@sources" },
  async ({ page }) => {
    const { button, link } = controls(page);
    const dataset = await seedDataset(page, "Source notes", "id,score\n01,12\n02,15\n");
    await page.goto(`/datasets/${dataset.id}`);
    await link("Context").click();
    const notes = "Each row is one pupil. Café 🧪.\nThe score is recorded after the exam.";
    await button("Add source").click();
    await page.getByLabel("Source title").fill("Unicode notes");
    await page.getByLabel("Source format").selectOption("note");
    await page.getByLabel("Source notes").fill(notes);
    await button("Save source").click();
    const saved = page.getByRole("button", { name: /Unicode notes notes.txt/ });
    await expect(saved).toBeVisible();
    await page.reload();
    await saved.click();
    await expect(page.getByRole("dialog").locator("pre")).toHaveText(notes);
    await button("Close").click();
    expect(await download(page, link("Original"))).toEqual(Buffer.from(notes));

    const markdown = Buffer.from("# Codebook\r\nScore: marks from 0 to 100. Café 🧪.\r\n");
    await button("Add source").click();
    await page.getByLabel("Source title").fill("Markdown codebook");
    await page.getByLabel("Text or Markdown file").setInputFiles({
      name: "codebook.md",
      mimeType: "text/markdown",
      buffer: markdown,
    });
    await button("Save source").click();
    const item = page.getByRole("listitem").filter({ hasText: "Markdown codebook" });
    expect(await download(page, controls(item).link("Original"))).toEqual(markdown);
  },
);

test("current source membership and historical citations avoid duplicate revision reads", async ({
  page,
}) => {
  const fixture = process.env.E2E_CONTEXT_READ_FIXTURE;
  test.skip(!fixture, "Seed the local Context read fixture first.");
  const { dataset_id, version_id } = JSON.parse(readFileSync(fixture!, "utf8"));
  const { button, link, dialog } = controls(page);
  const reads: URL[] = [];
  page.on("response", (response) => {
    const url = new URL(response.url());
    if (
      response.request().method() === "GET" &&
      url.pathname.startsWith(`/api/versions/${version_id}/context/revisions/`) &&
      url.pathname.endsWith("/read")
    )
      reads.push(url);
  });
  await page.goto(`/datasets/${dataset_id}/context/${version_id}?section=dataset`);
  await page.getByText("Sources & preparation", { exact: true }).click();
  const pending = page.getByRole("checkbox", { name: "Pending notes" });
  const current = page.getByRole("listitem").filter({ hasText: "Current notes" });
  const member = current.getByText("IN CURRENT REVISION", { exact: true });
  await expect(member).toBeVisible();
  await expect(pending).toBeEnabled();
  await expect(page.getByRole("checkbox", { name: "Current notes" })).toHaveCount(0);

  const observations = button("Inspect Observations");
  const citation = button("Current notes: line 1");
  await observations.click();
  await citation.click();
  const source = dialog("Current notes");
  await expect(source.locator("mark")).toHaveText("Scores were recorded after the exam.");
  await controls(source).button("Close").click();
  await controls(dialog("Observations")).button("Close").click();

  await page.getByText("History", { exact: true }).click();
  await link("Revision 1 · draft").click();
  await expect(link("Open current revision")).toBeVisible();
  await observations.click();
  await expect(button("Historical notes: line 1")).toBeVisible();
  await expect(citation).toHaveCount(0);
  await button("Close").click();
  await expect(member).toBeVisible();
  await expect(pending).toBeEnabled();

  expect(reads.flatMap((url) => url.searchParams.getAll("key"))).not.toContain("sources");
  expect(reads).toHaveLength(2);
  expect(new Set(reads.map((url) => url.pathname)).size).toBe(2);
});

const fixture =
  process.env.E2E_CONTEXT_MANIFEST ??
  resolve(import.meta.dirname, "../../.runtime/context-acceptance.json");
const records = existsSync(fixture) ? JSON.parse(readFileSync(fixture, "utf8")) : [];
const record = records.find((r: { title: string }) => r.title === "Students Performance");

test("real prepared revision, citation, failed save, correction, history and mobile", async ({
  page,
}) => {
  test.skip(!record, "Provide the Students Performance Context acceptance fixture.");
  const { dataset } = record;
  const { button, link, dialog } = controls(page);
  const base = `/api/versions/${dataset.version.id}/context/revisions/`;
  const revision = () => new URL(page.url()).searchParams.get("revision");
  const readRevision = (): Promise<components["schemas"]["RevisionView"]> =>
    getJson(page, base + revision());
  const save = button("Save reviewed revision");
  async function saveRevision() {
    const parent = revision();
    await save.click();
    await expect(page).toHaveURL((url) => url.searchParams.get("revision") !== parent);
    await expect(page.getByText("All displayed changes are saved.")).toBeVisible();
  }
  async function stageCorrection(reason: string) {
    await page.getByLabel("Reason for correction").fill(reason);
    await page.getByLabel("These original passages also support my correction.").check();
    await button("Stage change").click();
  }

  await page.goto(`/datasets/${dataset.id}/context/${dataset.version.id}?section=dataset`);
  await page.getByText("History", { exact: true }).click();
  await page.getByRole("link", { name: /Revision \d+ · .* · current/ }).click();
  await expect(page).toHaveURL((url) => !!url.searchParams.get("revision"));
  const originalUrl = page.url();
  const original = await readRevision();
  await button("Inspect Observations").click();
  const cards = page.getByTestId("claim-card");
  const first = cards.filter({ hasText: "Observations" }).first();
  await first
    .getByRole("button", { name: /study account: line/ })
    .first()
    .click();
  await expect(page.getByRole("dialog").locator("mark")).toContainText("row");
  await button("Close").click();
  await controls(first).button("Correct").click();
  const statement = "Each row records one student who sat the May 2026 exam at one school.";
  await page.getByLabel("Statement", { exact: true }).fill(statement);
  await stageCorrection("Clarify the supplied observational unit during browser review.");
  await controls(dialog("Observations")).button("Close").click();

  const draft = page.getByText("1 unsaved statement changes.", { exact: true });
  await expect(draft).toBeVisible();
  page.once("dialog", (event) => event.dismiss());
  await link("Dataset preview").click();
  await expect(page).toHaveURL(originalUrl);
  await expect(draft).toBeVisible();
  await page.route(
    "**/context/revisions",
    (route) => route.fulfill({ status: 503, json: { detail: "Temporary save failure" } }),
    { times: 1 },
  );
  await button("Save draft").click();
  await expect(page.getByRole("alert")).toContainText("Temporary save failure");
  await expect(draft).toBeVisible();
  await page.getByLabel("Leave all remaining proposals unresolved").check();
  await saveRevision();
  await expect(page.getByRole("link", { name: /Revision \d+ · reviewed · current/ })).toBeVisible();
  await page.reload();
  await expect(page.getByText(statement, { exact: true }).first()).toBeVisible();
  const reviewedUrl = page.url();
  const reviewed = await readRevision();
  await page.goto(originalUrl);
  await expect(
    page.getByText("Historical revision. Open the current revision to make changes."),
  ).toBeVisible();
  expect(await readRevision()).toEqual(original);

  // Correcting the review note must preserve the underlying relationship.
  await page.goto(reviewedUrl);
  await link("Relationships").click();
  await button("Inspect Relationship 1").click();
  const relationship = dialog("Relationship details").getByTestId("claim-card");
  const key = await relationship.locator(".context-key").innerText();
  const id = key.trim().split(".").at(-1)!;
  const source = reviewed.content.relationships![id]!;
  await controls(relationship).button("Correct").click();
  await stageCorrection(
    "Reviewed participants and relationship details against the cited account.",
  );
  await button("Close").click();
  await saveRevision();
  const after = await readRevision();
  const replacement = Object.values(after.content.relationships!).find(
    (row) => row.replaces === id,
  );
  for (const field of [
    "value",
    "kind",
    "participants",
    "qualifications",
    "timing",
    "conditions",
    "directness",
    "absence_scope",
    "citations",
  ] as const) {
    expect(replacement?.[field], field).toEqual(source[field]);
  }

  const column = "test preparation course";
  await link("Columns").click();
  await page.getByLabel("Column", { exact: true }).selectOption({ label: column });
  await expect(page.getByRole("heading", { name: column, exact: true })).toBeVisible();
  for (const name of [
    "Meaning",
    "Values",
    "Measurement",
    "Construction",
    "Missingness",
    "Qualifications",
  ])
    await expect(page.getByRole("region", { name, exact: true })).toBeVisible();
  await expect(cards).toHaveCount(0);
  await button("Inspect Meaning").press("Enter");
  await expect(dialog("Meaning")).toBeVisible();
  await button("Close").click();
  await button("Inspect").click();
  await expect(cards.first()).toBeVisible();
  await button("Close").click();
  const related = page.getByRole("region", { name: "Related to", exact: true });
  await expect(related.getByRole("link").first()).toBeVisible();
  await button("Participant definitions").click();
  await expect(dialog("Participant definitions")).toBeVisible();
  await button("Close").click();
  await expect(save).toBeDisabled();

  // Remove classification from the column view without changing column metadata.
  await button("Inspect relationship 1").click();
  const value = (await relationship.locator(".claim-value").innerText()).trim();
  const qualification = "Preserve this account without resolving its classification.";
  await controls(relationship).button("Correct").click();
  await page.getByLabel("Relationship kind (optional)").selectOption("");
  await page.getByRole("textbox", { name: "Qualifications", exact: true }).fill(qualification);
  await stageCorrection("Keep the source description and leave classification open.");
  await expect(relationship).toContainText(qualification);
  await expect(relationship.getByText("Relationship", { exact: true })).toBeVisible();
  await button("Close").click();
  await saveRevision();
  await page.reload();
  await related.getByRole("button").filter({ hasText: value }).click();
  await expect(relationship).toContainText(qualification);
  await expect(relationship.locator(".claim-value")).toHaveText(value);
  const saved = await readRevision();
  expect(saved.content.columns).toEqual(after.content.columns);
  expect(Object.values(saved.content.relationships!)).toContainEqual(
    expect.objectContaining({ kind: null, qualifications: qualification }),
  );

  await page.setViewportSize({ width: 390, height: 844 });
  const participant = relationship.locator(".relationship-participants a").first();
  const destination = new URL((await participant.getAttribute("href"))!, page.url());
  await participant.press("Enter");
  await expect(page).toHaveURL(destination.href);
  await expect(relationship).toBeHidden();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});
