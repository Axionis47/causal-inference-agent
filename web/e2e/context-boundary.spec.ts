import { expect, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import { randomUUID } from "node:crypto";
import { login } from "./login";
import {
  applyProposal,
  controls,
  getJson,
  headers,
  saveParallelEdit,
  seedDataset,
  waitForPost,
} from "./support";

const manifest = process.env.E2E_CONTEXT_BOUNDARY_BASELINE;
const prior = manifest ? JSON.parse(readFileSync(manifest, "utf8")) : null;
test.skip(!prior, "Provide the isolated pre-refactor Context baseline and fixture worker.");

test.beforeEach(({ page }) => login(page));

test("reopens saved Context and Chat evidence and starts a run against the selected revision", async ({
  page,
}) => {
  const { button, link } = controls(page);
  const { dataset, revision, chat } = prior;
  const version = dataset.version.id;
  const base = `/api/versions/${version}/context`;
  const revisionPath = `${base}/revisions/${revision.id}`;
  expect((await getJson(page, base)).current_revision_id).not.toBe(revision.id);
  const resumed = await getJson(page, `${base}/preparations/${prior.interrupted.id}`);
  expect(resumed).toMatchObject({ status: "succeeded", calls: 2 });

  await page.goto(
    `/datasets/${dataset.id}/context/${version}?revision=${revision.id}&section=dataset`,
  );
  await expect(link("Open current revision")).toBeVisible();
  await button("Inspect Observations").click();
  await page.getByRole("button", { name: /study account: line/i }).click();
  await expect(page.getByRole("dialog").locator("mark")).toContainText("Each row is a pupil");
  expect(await getJson(page, revisionPath)).toEqual(revision);
  expect(await getJson(page, revisionPath + "/read")).toEqual(prior.read);

  await page.goto(`/datasets/${dataset.id}/chat/${version}?conversation=${chat.id}`);
  await expect(page.getByText("A newer context revision exists.")).toBeVisible();
  const messages = page.getByRole("region", { name: "Conversation messages" });
  await expect(messages.getByText("Each row is one pupil.", { exact: true })).toBeVisible();
  await button("Context Pack").click();
  await expect(link("Inspect selected context")).toHaveAttribute("href", new RegExp(revision.id));
  const saved = await getJson(page, `/api/conversations/${chat.id}`);
  expect(saved.turns[0]).toMatchObject({ context_revision_id: revision.id, status: "succeeded" });
  expect(saved.turns[0].reply.context_keys).toHaveLength(1);

  const { selection } = await getJson(page, `/api/analysis-runs?conversation_id=${chat.id}`);
  expect(selection.context_revision_number).toBe(revision.number);
  const run = await page.request.post("/api/analysis-runs", {
    headers,
    data: {
      conversation_id: chat.id,
      submission_id: randomUUID(),
      expected_selection_fingerprint: selection.fingerprint,
    },
  });
  expect(run.status()).toBe(201);
  const frozen = await run.json();
  expect(frozen.context_revision_id).toBe(revision.id);
  const path = `/api/analysis-runs/${frozen.id}`;
  const progress = page.waitForResponse(path + "/progress");
  await page.goto(
    `/datasets/${dataset.id}/analysis-runs/${version}?conversation=${chat.id}&run=${frozen.id}`,
  );
  expect((await progress).headers()["content-type"]).toContain("text/event-stream");
  const stages = page.getByRole("list", { name: "Analysis stages" });
  await expect(stages).toBeVisible();
  await expect(page.getByText("Frozen Context Pack")).toBeVisible();
  await page.reload();
  await expect(stages).toBeVisible();
  const inspector = page.getByRole("region", { name: "Analysis Run inspector" });
  await expect(
    inspector.getByText(frozen.question, { exact: true }).filter({ visible: true }).first(),
  ).toBeVisible();
  expect(await getJson(page, path)).toEqual(frozen);
});

test("publishes and retries preparation in the worker, then preserves a stale browser edit", async ({
  page,
}) => {
  const { button, link } = controls(page);
  const dataset = await seedDataset(page, "Source recovery", "course,score\nyes,90\nno,70\n");
  const version = dataset.version.id;
  const base = `/api/versions/${version}/context`;
  const path = `/datasets/${dataset.id}/context/${version}?section=dataset`;
  await page.goto(path);
  // This title asks the fixture worker to interrupt the first preparation.
  const title = "Phase 2 recoverable source";
  await button("Add source").click();
  await page.getByLabel("Source title").fill(title);
  await page.getByLabel("Text or Markdown file").setInputFiles({
    name: "account.md",
    mimeType: "text/markdown",
    buffer: Buffer.from(
      "Each row is a pupil. Café 🧪.\r\nCourse completion was voluntary before the exam.\r\nScore is the exam mark.\r\n",
    ),
  });
  await button("Save source").click();
  await page.getByRole("checkbox", { name: title }).check();
  await button("Prepare selected sources").click();
  await button("Retry preparation").click({ timeout: 20_000 });
  const published = page.getByText(/succeeded · published · 3 of 4 model calls/i);
  await expect(published).toBeAttached({ timeout: 20_000 });
  if (!(await published.isVisible())) await page.getByText("Sources & preparation").click();
  await expect(published).toBeVisible();
  await page.getByLabel("Leave all remaining proposals unresolved").check();
  await button("Save reviewed revision").click();
  await expect(page).toHaveURL((url) => !!url.searchParams.get("revision"));
  const parent = new URL(page.url()).searchParams.get("revision")!;

  // An unpinned editor follows the head until the user starts a draft.
  await page.goto(path);
  await button("Inspect Observations").click();
  await button("Correct").click();
  await page.getByLabel("Statement", { exact: true }).fill("Each row represents a pupil.");
  await page.getByLabel("Reason for correction").fill("Clarify the study unit.");
  await button("Stage change").click();
  await button("Close").click();

  const newer = await saveParallelEdit(page.request, version, parent);
  const conflict = waitForPost(page, base + "/revisions");
  await button("Save draft").click();
  expect((await conflict).status()).toBe(409);
  await expect(page.getByRole("alert")).toContainText("Context changed");
  const draft = page.getByText("1 unsaved statement changes.", { exact: true });
  await page.route(base, (route) => route.fulfill({ status: 503 }), { times: 1 });
  await page.evaluate(() => window.dispatchEvent(new Event("visibilitychange")));
  const refresh = button("Retry refresh");
  await expect(refresh).toBeVisible();
  await expect(draft).toBeVisible();
  await refresh.click();
  const current = link("Open current revision");
  await expect(current).toBeVisible();
  await expect(draft).toBeVisible();
  await expect(button("Save draft")).toBeDisabled();
  page.once("dialog", (dialog) => dialog.accept());
  await current.click();
  await expect(page).toHaveURL((url) => url.searchParams.get("revision") === newer.id);
  await expect(draft).toHaveCount(0);
});

test("applies a Chat proposal and selects its question for analysis", async ({ page }) => {
  const { dataset } = prior;
  const version = dataset.version.id;
  const base = `/api/versions/${version}`;
  const current = (await getJson(page, base + "/context")).current_revision_id;
  const created = await page.request.post(base + "/conversations", {
    headers,
    data: {
      title: "Review the newest context",
      submission_id: randomUUID(),
      context_revision_id: current,
    },
  });
  expect(created.status()).toBe(201);
  const chat = await created.json();
  await page.goto(`/datasets/${dataset.id}/chat/${version}?conversation=${chat.id}`);
  await applyProposal(page, "Record this qualification and update the analysis brief.");
  const selected = await getJson(page, `/api/conversations/${chat.id}`);
  expect(selected.context_revision_id).not.toBe(current);
  const applied = selected.turns.at(-1);
  expect(applied).toMatchObject({
    context_revision_id: current,
    applied_revision_id: selected.context_revision_id,
  });
  const next = await getJson(page, `/api/analysis-runs?conversation_id=${chat.id}`);
  expect(next.selection).toMatchObject({
    context_revision_id: selected.context_revision_id,
    question: applied.reply.analysis_brief.question,
  });
});
