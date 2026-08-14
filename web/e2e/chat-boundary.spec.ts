import { expect, test } from "@playwright/test";
import { createHash, randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";

const manifest = process.env.E2E_CHAT_BOUNDARY_BASELINE;
const baseline = manifest ? JSON.parse(readFileSync(manifest, "utf8")) : null;
const headers = { "X-Causal-Client": "web" };

test.skip(!baseline, "Provide the isolated Chat baseline and fixture worker.");

test("reopens an artifact and recovers the same turn through the Chat UI", async ({
  page,
  browser,
}) => {
  const email = process.env.E2E_CHAT_REVIEW_EMAIL!;
  const password = process.env.E2E_CHAT_REVIEW_PASSWORD!;
  await page.goto("/login");
  await page.getByLabel("Email address", { exact: true }).fill(email);
  await page.getByLabel("Password", { exact: true }).fill(password);
  await page.getByRole("button", { name: "Log in", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Dataset library." }),
  ).toBeVisible();

  const version = baseline.dataset.version.id;
  const path = `/datasets/${baseline.dataset.id}/chat/${version}`;
  await page.goto(`${path}?conversation=${baseline.completed.id}`);
  await expect(page.getByText("The group summary is available.")).toBeVisible();
  await page.getByText("Computed facts & files", { exact: true }).click();
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("link", { name: "means.csv", exact: true }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe("means.csv");
  expect(
    createHash("sha256")
      .update(readFileSync((await download.path())!))
      .digest("hex"),
  ).toBe(baseline.downloads["means.csv"].sha256);

  await page
    .getByRole("link", { name: "New conversation", exact: true })
    .click();
  const title = `Browser retry review ${randomUUID().slice(0, 8)}`;
  await page.getByLabel("Conversation title").fill(title);
  await page
    .getByLabel("Context revision")
    .selectOption(baseline.completed.context_revision_id);
  await page.getByRole("button", { name: "Create conversation" }).click();
  await expect(page).toHaveURL(/conversation=/);
  const id = new URL(page.url()).searchParams.get("conversation");
  expect(id).toBeTruthy();
  const base = `/api/conversations/${id}`;
  const message = page.getByLabel("Your message", { exact: true });
  await message.fill(
    `Exercise browser retry for the score column. ${randomUUID()}`,
  );
  const sending = page.waitForResponse(
    (response) =>
      response.url().endsWith(base + "/turns") &&
      response.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Send message" }).click();
  const accepted = await sending;
  expect(accepted.status()).toBe(202);
  const submitted = accepted.request().postDataJSON();
  const turn = await accepted.json();
  await expect(page.getByRole("alert")).toContainText(
    "Controlled browser provider interruption",
  );
  const replay = await page.request.post(base + "/turns", {
    headers,
    data: submitted,
  });
  expect(replay.status()).toBe(202);
  expect(await replay.json()).toMatchObject({
    id: turn.id,
    status: "failed",
    calls: 2,
  });

  await page.getByRole("button", { name: "Retry this turn" }).click();
  await expect(
    page.getByText("Recovered the saved interpretation.", { exact: true }),
  ).toBeVisible();
  const get = async () => {
    const response = await page.request.get(base);
    expect(response.status()).toBe(200);
    return response.json();
  };
  expect((await get()).turns).toMatchObject([
    { id: turn.id, status: "succeeded", calls: 3 },
  ]);

  await page
    .getByRole("navigation", { name: "Dataset workspace" })
    .getByRole("link", { name: "Analysis", exact: true })
    .click();
  const started = page.waitForResponse(
    (response) =>
      response.url().endsWith("/api/analysis-runs") &&
      response.request().method() === "POST",
  );
  await page
    .getByRole("button", { name: "Start Analysis", exact: true })
    .click();
  const launch = await started;
  expect(launch.status()).toBe(201);
  const frozen = await launch.json();
  expect(frozen.context_revision_id).toBe(
    baseline.completed.context_revision_id,
  );
  await expect(page).toHaveURL(new RegExp(frozen.id));
  await page
    .getByRole("navigation", { name: "Dataset workspace" })
    .getByRole("link", { name: "Chat", exact: true })
    .click();

  await page
    .getByRole("button", { name: "Update context", exact: true })
    .click();
  await message.fill("Record this qualification: the score is descriptive.");
  await page.getByRole("button", { name: "Send message" }).click();
  await page
    .getByRole("button", { name: "Apply changes", exact: true })
    .click();
  await expect(
    page.getByRole("link", { name: "Inspect saved revision", exact: true }),
  ).toBeVisible();
  const selected = await get();
  const proposal = selected.turns[1];
  expect(proposal.applied_revision_id).toBe(selected.context_revision_id);
  expect(proposal.applied_revision_id).not.toBe(
    baseline.completed.context_revision_id,
  );
  const repeated = await page.request.post(
    base + `/turns/${proposal.id}/apply-context`,
    { headers, data: {} },
  );
  expect(repeated.status()).toBe(200);
  expect(await repeated.json()).toEqual(selected);

  const reviewer = await browser.newContext();
  try {
    const login = await reviewer.request.post("/api/auth/login", {
      headers,
      data: { email, password },
    });
    expect(login.status()).toBe(200);
    const advance = await reviewer.request.post(
      `/api/versions/${version}/context/revisions`,
      {
        headers,
        data: {
          submission_id: randomUUID(),
          expected_revision_id: selected.context_revision_id,
          state: "reviewed",
          edits: [
            {
              action: "add",
              key: "dataset.qualifications",
              statement: {
                value: "A second browser session added a qualification.",
              },
            },
          ],
        },
      },
    );
    expect(advance.status()).toBe(201);
  } finally {
    await reviewer.close();
  }
  await page.goto(path);
  await page.getByRole("link", { name: new RegExp(title) }).click();
  await expect(
    page.getByText("A newer context revision exists.", { exact: false }),
  ).toBeVisible();
  await expect(
    page.getByText("Recovered the saved interpretation.", { exact: true }),
  ).toBeVisible();
  const reopened = await get();
  expect(reopened.context_revision_id).toBe(selected.context_revision_id);
  expect(reopened.turns[0].context_revision_id).toBe(
    baseline.completed.context_revision_id,
  );
  const run = await page.request.get(`/api/analysis-runs/${frozen.id}`);
  expect(run.status()).toBe(200);
  expect(await run.json()).toEqual(frozen);
  expect(reopened.turns[1].applied_revision_id).toBe(
    proposal.applied_revision_id,
  );
});
