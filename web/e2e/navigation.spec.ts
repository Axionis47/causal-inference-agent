import { test, expect } from "@playwright/test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { login } from "./login";
import { controls, getJson } from "./support";

const fixture =
  process.env.E2E_CHAT_NAVIGATION_FIXTURE ??
  resolve(import.meta.dirname, "../../.runtime/separation-chat-acceptance.json");
const record = existsSync(fixture) ? JSON.parse(readFileSync(fixture, "utf8")) : null;
test.skip(!record, "Run the saved real-model Chat acceptance journey first.");

test("workspace switching preserves drafts and context returns to the same saved chat", async ({
  page,
}) => {
  await login(page);
  const { button, link, dialog } = controls(page);
  const id = record.conversation.id;
  const base = `/api/conversations/${id}`;
  const before = await getJson(page, base);
  const revision = `/api/versions/${before.version_id}/context/revisions/${before.context_revision_id}`;
  let packReads = 0;
  page.on("response", (response) => {
    if (new URL(response.url()).pathname === revision) packReads++;
  });
  await page.goto(
    `/datasets/${record.dataset.id}/chat/${record.dataset.version.id}?conversation=${id}`,
  );

  const message = page.getByLabel("Your message", { exact: true });
  const draft = "Keep this unsent draft while I inspect analysis.";
  await button("Update context").click();
  await button("Artifact library").click();
  const library = dialog("Artifact library");
  const search = library.getByRole("searchbox", { name: "Search artifacts" });
  await search.fill("no matching chart in this study");
  await expect(library.getByText("No matching explorations.")).toBeVisible();
  const title = before.artifacts[0].record.summary;
  await search.fill(title.slice(0, 30).toUpperCase());
  const match = library.getByRole("listitem").filter({ hasText: title }).first();
  await controls(match).button("Attach").click();
  await button("Done").click();
  const attachments = page.getByRole("list", { name: "Attached artifacts" });
  await expect(attachments).toContainText(title);
  await message.fill(draft);

  const dialogs: string[] = [];
  page.on("dialog", async (event) => {
    dialogs.push(event.message());
    await event.dismiss();
  });
  const tabs = page.getByRole("navigation", { name: "Dataset workspace" });
  const tab = controls(tabs).link;
  const conversation = page.getByRole("region", { name: "Conversation", exact: true });
  await tab("Analysis").click();
  await expect(page.getByRole("heading", { name: "Analysis Runs" })).toBeVisible();
  await expect(button("Start Analysis")).toHaveCount(0);
  await expect(conversation).toBeHidden();
  await tab("Chat").click();
  await expect(message).toHaveValue(draft);
  await expect(button("Update context")).toHaveAttribute("aria-pressed", "true");
  const selected = button("Selected for follow-up");
  await expect(selected).toHaveAttribute("aria-pressed", "true");
  await selected.click();
  await expect(attachments).toBeHidden();

  expect(packReads).toBe(0);
  await button("Context Pack").click();
  await link("Inspect selected context").click();
  expect(packReads).toBe(1);
  await link("Back to conversation").click();
  await expect(message).toHaveValue(draft);
  await tab("Data").click();
  await expect(tab("Data")).toHaveAttribute("aria-current", "page");
  await tab("Chat").click();
  await expect(message).toHaveValue(draft);
  expect(dialogs).toEqual([]);

  // Reload clears in-memory drafts. Check the saved route on its own.
  await message.fill("");
  await tab("Context").click();
  await link("Columns").click();
  await page.getByLabel("Column", { exact: true }).selectOption({ label: "lunch" });
  await page.reload();
  await expect(page).toHaveURL((url) => url.searchParams.get("fromConversation") === id);
  await link("Back to conversation").click();
  await expect(page).toHaveURL((url) => url.searchParams.get("conversation") === id);
  await expect(message).toBeVisible();
  expect(await getJson(page, base)).toEqual(before);

  for (const width of [1440, 1024, 390]) {
    await page.setViewportSize({ width, height: 1000 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    );
    if (width === 1440) expect((await conversation.boundingBox())!.width).toBeGreaterThan(900);
    for (const name of ["Data", "Context", "Chat", "Analysis"])
      await expect(tab(name)).toBeVisible();
  }

  await tab("Context").click();
  await link("Open chat with this context").click();
  await page.reload();
  await expect(button("Create conversation")).toBeEnabled();
  await expect(page.getByLabel("Context revision", { exact: true })).toHaveValue(
    before.context_revision_id,
  );
});
