import { expect, test } from "@playwright/test";
import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { login } from "./login";
import { controls, getJson, headers, waitForPost } from "./support";

const manifest = process.env.E2E_QUESTION_RUN;
test("changes a Chat question and reopens the first launch on the same reviewed pack", async ({
  page,
}) => {
  test.skip(
    !manifest,
    "Supply a test run binding on a reviewed pack without a legacy question.",
  );
  const binding = JSON.parse(readFileSync(manifest!, "utf8"));
  await login(page);
  const { button } = controls(page);
  const version = binding.version_id;
  const pack = binding.context_revision_id;
  const base = "/api/versions/" + version;
  const before = await getJson(page, base + "/context");
  const chat = await page.request.post(base + "/conversations", {
    headers,
    data: {
      title: "Question revisions",
      submission_id: randomUUID(),
      context_revision_id: pack,
    },
  });
  expect(chat.status()).toBe(201);
  const { id } = await chat.json();
  await page.goto(
    "/datasets/" +
      binding.dataset_id +
      "/chat/" +
      version +
      "?conversation=" +
      id,
  );
  const apply = async (question: string) => {
    await page
      .getByRole("textbox", { name: "Analysis question", exact: true })
      .fill(question);
    const pending = waitForPost(
      page,
      "/api/conversations/" + id + "/questions",
    );
    await button("Apply question").click();
    const response = await pending;
    expect(response.ok()).toBeTruthy();
    const saved = await response.json();
    expect(saved.context_revision_id).toBe(pack);
    await expect(button("Start Analysis")).toBeVisible();
    return saved.question_id;
  };
  await button("Set analysis question").click();
  const first = await apply(binding.question);
  const launch = waitForPost(page, "/api/analysis-runs");
  await button("Start Analysis").click();
  const run = await (await launch).json();
  expect(run.question_id).toBe(first);
  await page.reload();
  await button("Edit question").click();
  const next = "Which causal effect can we identify from this assignment?";
  const second = await apply(next);
  expect(second).not.toEqual(first);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.reload();
  await expect(page.getByText(next, { exact: true })).toBeVisible();
  await expect(button("Start Analysis")).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  expect(await getJson(page, "/api/analysis-runs/" + run.id)).toEqual(run);
  const latest = await getJson(
    page,
    "/api/analysis-runs?conversation_id=" + id,
  );
  expect(latest.selection).toMatchObject({
    question: next,
    question_id: second,
    context_revision_id: pack,
  });
  expect((await getJson(page, base + "/context")).revisions).toEqual(
    before.revisions,
  );
});

test("reopens a partial result with reasons and no values for withheld effects", async ({
  page,
}) => {
  const partial = process.env.E2E_PARTIAL_RUN;
  test.skip(!partial, "Supply a run binding with a published partial result.");
  const run = JSON.parse(readFileSync(partial!, "utf8"));
  await login(page);
  await page.goto(
    "/datasets/" +
      run.dataset_id +
      "/chat/" +
      run.version_id +
      "?conversation=" +
      run.conversation_id +
      "&run=" +
      run.id,
  );
  const response = page.waitForResponse(
    (r) =>
      r.url().includes("/analysis-runs/" + run.id + "/artifacts/") &&
      r.request().method() === "GET",
  );
  await page
    .getByRole("link", { name: "Open verified result in Chat" })
    .click();
  const { result } = await (await response).json();
  expect(result.schema_version).toBe(3);
  expect(result.results.length).toBeGreaterThan(0);
  expect(result.withheld.length).toBeGreaterThan(0);
  const panel = page.getByRole("region", { name: "Verified analysis result" });
  for (const entry of result.withheld) {
    expect(entry).not.toHaveProperty("cells");
    expect(result.results.map((item: { id: string }) => item.id)).not.toContain(
      entry.id,
    );
    await expect(
      panel.getByText("Withheld · " + entry.id.replaceAll("_", " "), {
        exact: true,
      }),
    ).toBeVisible();
    await expect(panel).toContainText(entry.reason.replaceAll("_", " "));
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await page.reload();
  await expect(panel.getByText(/^Withheld ·/).first()).toBeVisible();
  await expect(
    panel.getByText("Estimate", { exact: true }).first(),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
});
