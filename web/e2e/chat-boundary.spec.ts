import { expect, test } from "@playwright/test";
import { createHash, randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { login } from "./login";
import {
  applyProposal,
  controls,
  download,
  getJson,
  headers,
  saveParallelEdit,
  waitForPost,
} from "./support";

const manifest = process.env.E2E_CHAT_BOUNDARY_BASELINE;
const baseline = manifest ? JSON.parse(readFileSync(manifest, "utf8")) : null;
test.skip(!baseline, "Provide the isolated Chat baseline and fixture worker.");

test("reopens an artifact and recovers the same turn through the Chat UI", async ({
  page,
  browser,
}) => {
  const account = {
    email: process.env.E2E_CHAT_REVIEW_EMAIL!,
    password: process.env.E2E_CHAT_REVIEW_PASSWORD!,
  };
  await login(page, account);
  const { button, link } = controls(page);
  const version = baseline.dataset.version.id;
  const revision = baseline.completed.context_revision_id;
  const path = `/datasets/${baseline.dataset.id}/chat/${version}`;
  await page.goto(`${path}?conversation=${baseline.completed.id}`);
  await expect(page.getByText("The group summary is available.")).toBeVisible();
  await page.getByText("Computed facts & files", { exact: true }).click();
  const bytes = await download(page, link("means.csv"), "means.csv");
  expect(createHash("sha256").update(bytes).digest("hex")).toBe(
    baseline.downloads["means.csv"].sha256,
  );

  await link("New conversation").click();
  const title = `Browser retry review ${randomUUID().slice(0, 8)}`;
  await page.getByLabel("Conversation title").fill(title);
  await page.getByLabel("Context revision").selectOption(revision);
  await button("Create conversation").click();
  await expect(page).toHaveURL((url) => !!url.searchParams.get("conversation"));
  const id = new URL(page.url()).searchParams.get("conversation");
  const base = `/api/conversations/${id}`;
  const message = page.getByLabel("Your message", { exact: true });
  await message.fill(`Exercise browser retry for the score column. ${randomUUID()}`);
  const sending = waitForPost(page, base + "/turns");
  await button("Send message").click();
  const accepted = await sending;
  expect(accepted.status()).toBe(202);
  const turn = await accepted.json();
  await expect(page.getByRole("alert")).toContainText("Controlled browser provider interruption");
  const replay = await page.request.post(base + "/turns", {
    headers,
    data: accepted.request().postDataJSON(),
  });
  expect(replay.status()).toBe(202);
  expect(await replay.json()).toMatchObject({ id: turn.id, status: "failed", calls: 2 });

  await button("Retry this turn").click();
  const recovered = page.getByText("Recovered the saved interpretation.", { exact: true });
  await expect(recovered).toBeVisible();
  expect((await getJson(page, base)).turns).toMatchObject([
    { id: turn.id, status: "succeeded", calls: 3 },
  ]);

  const draft = "Keep this draft when the run starts.";
  await message.fill(draft);
  await button("Context Pack").click();
  // The first launch commits, but the browser never receives its response.
  let committedRun = "";
  await page.route(
    "**/api/analysis-runs",
    async (route) => {
      const response = await route.fetch();
      expect(response.status()).toBe(201);
      committedRun = (await response.json()).id;
      await route.abort("connectionreset");
    },
    { times: 1 },
  );
  await button("Start Analysis").click();
  const started = waitForPost(page, "/api/analysis-runs");
  await button("Retry start").click();
  const launch = await started;
  expect(launch.status()).toBe(201);
  const frozen = await launch.json();
  expect(frozen).toMatchObject({ id: committedRun, context_revision_id: revision });
  await expect(page).toHaveURL(
    (url) => url.pathname === path && url.searchParams.get("run") === frozen.id,
  );
  await expect(message).toHaveValue(draft);
  const panel = page.getByRole("complementary", { name: "Analysis progress" });
  await expect(panel.getByRole("list", { name: "Analysis stages" })).toBeVisible();
  await expect(
    panel.getByText(frozen.question, { exact: true }).filter({ visible: true }),
  ).toBeVisible();

  await applyProposal(page, "Record this qualification: the score is descriptive.");
  const selected = await getJson(page, base);
  await expect(button("Start Analysis")).toBeVisible();
  const proposal = selected.turns[1];
  expect(proposal.applied_revision_id).toBe(selected.context_revision_id);
  expect(proposal.applied_revision_id).not.toBe(revision);
  const repeated = await page.request.post(base + `/turns/${proposal.id}/apply-context`, {
    headers,
    data: {},
  });
  expect(repeated.status()).toBe(200);
  expect(await repeated.json()).toEqual(selected);

  const inspected = link("Inspect selected context");
  await button("Context Pack").click();
  await expect(inspected).toHaveAttribute("href", new RegExp(selected.context_revision_id));
  await button("Run progress").click();
  await controls(panel).link("Inspect run").click();
  await expect(inspected).toHaveAttribute("href", new RegExp(frozen.context_revision_id));

  const reviewer = await browser.newContext();
  try {
    const signedIn = await reviewer.request.post("/api/auth/login", { headers, data: account });
    expect(signedIn.status()).toBe(200);
    await saveParallelEdit(reviewer.request, version, selected.context_revision_id);
  } finally {
    await reviewer.close();
  }
  await page.goto(path);
  await page.getByRole("link", { name: title }).click();
  await expect(page.getByText("A newer context revision exists.")).toBeVisible();
  await expect(recovered).toBeVisible();
  const reopened = await getJson(page, base);
  expect(reopened.context_revision_id).toBe(selected.context_revision_id);
  expect(reopened.turns[0].context_revision_id).toBe(revision);
  expect(reopened.turns[1].applied_revision_id).toBe(proposal.applied_revision_id);
  expect(await getJson(page, `/api/analysis-runs/${frozen.id}`)).toEqual(frozen);
});
