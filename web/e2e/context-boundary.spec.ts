import { expect, test, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { randomUUID } from "node:crypto";

const manifest = process.env.E2E_CONTEXT_BOUNDARY_BASELINE;
const prior = manifest ? JSON.parse(readFileSync(manifest, "utf8")) : null;
test.skip(
  !prior,
  "Provide the isolated pre-refactor Context baseline and fixture worker.",
);

const headers = { "X-Causal-Client": "web" };

async function saveParallelEdit(page: Page, base: string, parent: string) {
  const response = await page.request.post(base + "/revisions", {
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

test.beforeEach(async ({ page }) => {
  await page.goto("/login");
  await page
    .getByLabel("Email address", { exact: true })
    .fill(process.env.BOOTSTRAP_EMAIL!);
  await page
    .getByLabel("Password", { exact: true })
    .fill(process.env.BOOTSTRAP_PASSWORD!);
  await page.getByRole("button", { name: "Log in", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Dataset library." }),
  ).toBeVisible();
});

test("reopens saved Context and Chat evidence and starts a run against the selected revision", async ({
  page,
}) => {
  const {
    id: dataset,
    version: { id: version },
  } = prior.dataset;
  const base = `/api/versions/${version}/context`;
  const pack = await (await page.request.get(base)).json();
  expect(pack.current_revision_id).not.toBe(prior.revision.id);
  const resumed = await (
    await page.request.get(base + "/preparations/" + prior.interrupted.id)
  ).json();
  expect(resumed).toMatchObject({ status: "succeeded", calls: 2 });
  await page.goto(
    `/datasets/${dataset}/context/${version}?revision=${prior.revision.id}&section=dataset`,
  );
  await expect(
    page.getByText(
      "Historical revision. Open the current revision to make changes.",
    ),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Inspect Observations", exact: true })
    .click();
  await page.getByRole("button", { name: /study account: line/i }).click();
  await expect(page.getByRole("dialog").locator("mark")).toContainText(
    "Each row is a pupil",
  );
  await page.getByRole("button", { name: "Close", exact: true }).click();
  expect(
    await (
      await page.request.get(base + "/revisions/" + prior.revision.id)
    ).json(),
  ).toEqual(prior.revision);
  expect(
    await (
      await page.request.get(base + "/revisions/" + prior.revision.id + "/read")
    ).json(),
  ).toEqual(prior.read);

  const conversation = `/api/conversations/${prior.chat.id}`;
  const chatPage = `/datasets/${dataset}/chat/${version}`;
  await page.goto(`${chatPage}?conversation=${prior.chat.id}`);
  await expect(
    page.getByText("A newer context revision exists.", { exact: false }),
  ).toBeVisible();
  await expect(
    page.getByText("Each row is one pupil.", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("link", { name: "Inspect selected context" }),
  ).toHaveAttribute("href", new RegExp(prior.revision.id));
  const savedChat = await (await page.request.get(conversation)).json();
  expect(savedChat.turns[0]).toMatchObject({
    context_revision_id: prior.revision.id,
    status: "succeeded",
  });
  expect(savedChat.turns[0].reply.context_keys).toHaveLength(1);
  const selection = await page.request.get(
    `/api/analysis-runs?conversation_id=${prior.chat.id}`,
  );
  expect(selection.ok()).toBeTruthy();
  const { selection: applied } = await selection.json();
  expect(applied.context_revision_number).toBe(prior.revision.number);
  const run = await page.request.post("/api/analysis-runs", {
    headers,
    data: {
      conversation_id: prior.chat.id,
      submission_id: randomUUID(),
      expected_selection_fingerprint: applied.fingerprint,
    },
  });
  expect(run.status()).toBe(201);
  const frozen = await run.json();
  expect(frozen.context_revision_id).toBe(prior.revision.id);
  await page.goto(
    `/datasets/${dataset}/analysis-runs/${version}?conversation=${prior.chat.id}&run=${frozen.id}`,
  );
  await expect(
    page
      .getByRole("region", { name: "Analysis Run inspector" })
      .getByText(frozen.question, { exact: true })
      .filter({ visible: true })
      .first(),
  ).toBeVisible();
  expect(
    await (await page.request.get(`/api/analysis-runs/${frozen.id}`)).json(),
  ).toEqual(frozen);
});

test("publishes and retries preparation in the worker, then preserves a stale browser edit", async ({
  page,
}) => {
  const csv = await page.request.post("/api/datasets", {
    headers,
    multipart: {
      title: "Phase 2 source recovery",
      submission_id: randomUUID(),
      file: {
        name: "recovery.csv",
        mimeType: "text/csv",
        buffer: Buffer.from("course,score\nyes,90\nno,70\n"),
      },
    },
  });
  expect(csv.status()).toBe(201);
  const {
    id: dataset,
    version: { id: version },
  } = await csv.json();
  const base = `/api/versions/${version}/context`;
  await page.goto(`/datasets/${dataset}/context/${version}?section=dataset`);
  await page.getByRole("button", { name: "Add source", exact: true }).click();
  await page.getByLabel("Source title").fill("Phase 2 recoverable source");
  await page.getByLabel("Text or Markdown file").setInputFiles({
    name: "account.md",
    mimeType: "text/markdown",
    buffer: Buffer.from(
      "Each row is a pupil. Café 🧪.\r\nCourse completion was voluntary before the exam.\r\nScore is the exam mark.\r\n",
    ),
  });
  await page.getByRole("button", { name: "Save source", exact: true }).click();
  await page
    .getByRole("checkbox", { name: "Phase 2 recoverable source" })
    .check();
  await page.getByRole("button", { name: "Prepare selected sources" }).click();
  await page
    .getByRole("button", { name: "Retry preparation" })
    .click({ timeout: 20000 });
  const published = page.getByText(
    /succeeded · published · 3 of 4 model calls/i,
  );
  await expect(published).toBeAttached({ timeout: 20000 });
  const preparation = page
    .locator("details.context-tool")
    .filter({ hasText: "Sources & preparation" });
  if (
    !(await preparation.evaluate(
      (element) => (element as HTMLDetailsElement).open,
    ))
  ) {
    await preparation.locator("summary").first().click();
  }
  await expect(published).toBeVisible();
  await page.getByLabel("Leave all remaining proposals unresolved").check();
  await page.getByRole("button", { name: "Save reviewed revision" }).click();
  await expect(
    page.getByText("All displayed changes are saved.", { exact: true }),
  ).toBeVisible();
  const parent = new URL(page.url()).searchParams.get("revision")!;
  expect(parent).toBeTruthy();

  await page
    .getByRole("button", { name: "Inspect Observations", exact: true })
    .click();
  await page.getByRole("button", { name: "Correct", exact: true }).click();
  await page
    .getByLabel("Statement", { exact: true })
    .fill("Each row represents a pupil.");
  await page
    .getByLabel("Reason for correction")
    .fill("Clarify the study unit.");
  await page.getByRole("button", { name: "Stage change", exact: true }).click();
  await page
    .getByRole("dialog", { name: "Observations", exact: true })
    .getByRole("button", { name: "Close", exact: true })
    .click();

  const newer = await saveParallelEdit(page, base, parent);
  const conflict = page.waitForResponse(
    (response) =>
      response.url().endsWith("/revisions") &&
      response.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Save draft", exact: true }).click();
  expect((await conflict).status()).toBe(409);
  await expect(page.getByRole("alert")).toContainText("Context changed");
  await expect(
    page.getByText("1 unsaved statement changes.", { exact: true }),
  ).toBeVisible();
  expect(
    (await (await page.request.get(base)).json()).current_revision_id,
  ).toBe(newer.id);
});

test("applies a Chat proposal once while the pre-refactor run keeps its binding", async ({
  page,
}) => {
  const {
    id: dataset,
    version: { id: version },
  } = prior.dataset;
  const base = `/api/versions/${version}`;
  const current = (await (await page.request.get(base + "/context")).json())
    .current_revision_id;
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
  await page.goto(
    `/datasets/${dataset}/chat/${version}?conversation=${chat.id}`,
  );
  await page
    .getByRole("button", { name: "Update context", exact: true })
    .click();
  await page
    .getByPlaceholder(
      "Ask about the data, request a visualization, or follow up…",
    )
    .fill("Record this qualification and update the analysis brief.");
  await page.getByRole("button", { name: "Send message", exact: true }).click();
  await page
    .getByRole("button", { name: "Apply changes", exact: true })
    .click({ timeout: 20000 });
  await expect(
    page.getByRole("link", { name: "Inspect saved revision" }),
  ).toBeVisible();
  const conversation = `/api/conversations/${chat.id}`;
  const selected = await (await page.request.get(conversation)).json();
  expect(selected.context_revision_id).not.toBe(current);
  const applied = selected.turns.at(-1);
  expect(applied).toMatchObject({
    context_revision_id: current,
    applied_revision_id: selected.context_revision_id,
  });
  const repeat = await page.request.post(
    conversation + "/turns/" + applied.id + "/apply-context",
    { headers, data: {} },
  );
  expect(repeat.status()).toBe(200);
  expect((await repeat.json()).context_revision_id).toBe(
    selected.context_revision_id,
  );
  const next = await page.request.get(
    `/api/analysis-runs?conversation_id=${prior.chat.id}`,
  );
  expect(next.ok()).toBeTruthy();
  expect((await next.json()).selection.question).toBeTruthy();
});
