import { test, expect } from "@playwright/test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

const fixture =
  process.env.E2E_CHAT_NAVIGATION_FIXTURE ??
  resolve(
    import.meta.dirname,
    "../../.runtime/separation-chat-acceptance.json",
  );
const record = existsSync(fixture)
  ? JSON.parse(readFileSync(fixture, "utf8"))
  : null;
test.skip(!record, "Run the saved real-model Chat acceptance journey first.");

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

test("workspace switching preserves drafts and context returns to the same saved chat", async ({
  page,
}) => {
  const path = `/datasets/${record.dataset.id}/chat/${record.dataset.version.id}`;
  const before = await (
    await page.request.get(`/api/conversations/${record.conversation.id}`)
  ).json();
  await page.goto(`${path}?conversation=${record.conversation.id}`);
  await expect(
    page.getByRole("region", { name: "Conversation", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("complementary", { name: "Analysis workspace" }),
  ).toBeHidden();
  const message = page.getByLabel("Your message", { exact: true });
  await message.fill("Keep this unsent draft while I inspect analysis.");
  const dialogs: string[] = [];
  page.on("dialog", async (dialog) => {
    dialogs.push(dialog.message());
    await dialog.dismiss();
  });
  const tabs = page.getByRole("navigation", { name: "Dataset workspace" });
  await tabs.getByRole("link", { name: "Analysis", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Analysis Runs", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("region", { name: "Conversation", exact: true }),
  ).toBeHidden();
  await tabs.getByRole("link", { name: "Chat", exact: true }).click();
  await expect(message).toHaveValue(
    "Keep this unsent draft while I inspect analysis.",
  );
  expect(dialogs).toEqual([]);
  await message.fill("");
  await page
    .getByRole("link", { name: "Inspect selected context", exact: true })
    .click();
  await expect(
    page.getByRole("link", { name: "Back to conversation", exact: true }),
  ).toBeVisible();
  await page.getByRole("link", { name: "Columns", exact: true }).click();
  await page
    .getByLabel("Column", { exact: true })
    .selectOption({ label: "lunch" });
  await page.reload();
  expect(new URL(page.url()).searchParams.get("fromConversation")).toBe(
    record.conversation.id,
  );
  await page
    .getByRole("link", { name: "Back to conversation", exact: true })
    .click();
  await expect(message).toBeVisible();
  expect(new URL(page.url()).searchParams.get("conversation")).toBe(
    record.conversation.id,
  );
  const after = await (
    await page.request.get(`/api/conversations/${record.conversation.id}`)
  ).json();
  expect(after).toEqual(before);
  for (const width of [1440, 1024, 390]) {
    await page.setViewportSize({ width, height: 1000 });
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    ).toBe(true);
    if (width === 1440)
      expect(
        (await page.locator(".chat-thread").boundingBox())!.width,
      ).toBeGreaterThan(900);
    const nav = page.getByRole("navigation", { name: "Dataset workspace" });
    await expect(
      nav.getByRole("link", { name: "Data", exact: true }),
    ).toBeVisible();
    await expect(
      nav.getByRole("link", { name: "Context", exact: true }),
    ).toBeVisible();
    await expect(
      nav.getByRole("link", { name: "Chat", exact: true }),
    ).toBeVisible();
  }
});
