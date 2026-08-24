import { randomInt, randomUUID } from "node:crypto";
import { expect, test } from "@playwright/test";
import { login } from "./login";
import { controls, download, seedDataset } from "./support";

test.beforeEach(({ page }) => login(page));

test("uploads, pages through, and reopens the exact CSV source", async ({ page }) => {
  const title = `Reading notes ${randomInt(10000, 100000)}`;
  const csv = Array.from(
    { length: 24 },
    (_, i) => `${String(i + 3).padStart(3, "0")},reading ${i + 3}\r\n`,
  );
  const original = Buffer.from(
    '\ufeffid,description\r\n001,"Café\r\nsecond line"\r\n002,\r\n' + csv.join(""),
  );
  const { button, link, dialog } = controls(page);
  const upload = button("Upload CSV");
  const modal = dialog("Add a dataset");
  const name = modal.getByLabel("Dataset title");
  const file = modal.getByLabel("CSV file");
  const save = button("Save dataset");

  await upload.click();
  await expect(name).toBeFocused();
  await button("Cancel").click();
  await expect(modal).toBeHidden();
  await expect(upload).toBeFocused();

  await upload.click();
  await file.setInputFiles({
    name: `field_readings_${randomUUID()}.csv`,
    mimeType: "text/csv",
    buffer: Buffer.from('id,description\r\n001,"unterminated\r\n'),
  });
  await expect(name).toHaveValue("Field readings");
  await name.fill(title);
  await save.click();
  await expect(modal.getByRole("alert")).toContainText("Unable to read this file as a UTF-8 CSV.");
  await file.setInputFiles({ name: "corrected.csv", mimeType: "text/csv", buffer: original });
  await expect(name).toHaveValue(title);
  const reads: string[] = [];
  page.on("request", (request) => {
    if (request.method() === "GET") reads.push(new URL(request.url()).pathname);
  });
  await save.click();

  const breadcrumb = page.getByRole("navigation", { name: "Breadcrumb" });
  const preview = page.getByRole("table", { name: "Original CSV values" });
  const cell = (name: string) => preview.getByRole("cell", { name, exact: true });
  await expect(page.getByRole("heading", { name: title })).toBeVisible();
  await expect(breadcrumb.getByText(title, { exact: true })).toBeVisible();
  const savedPath = new URL(page.url()).pathname;
  await expect(preview.getByRole("columnheader")).toHaveText(["#", "id", "description"]);
  await expect(cell("001")).toBeVisible();
  expect(reads).not.toContain("/api/datasets");
  expect(reads).not.toContain(`/api${savedPath}`);
  await expect(cell("Café second line")).toBeVisible();
  await expect(preview.getByText("∅", { exact: true })).toBeVisible();

  await controls(breadcrumb).link("Dataset library").click();
  await link(title).click();
  await expect(page).toHaveURL((url) => url.pathname === savedPath);
  const next = button("Next preview page");
  await next.click();
  await expect(page).toHaveURL((url) => url.searchParams.get("page") === "2");
  await expect(cell("026")).toBeVisible();
  await expect(next).toBeDisabled();
  await page.reload();
  await expect(cell("026")).toBeVisible();
  await button("Previous preview page").click();
  await expect(cell("001")).toBeVisible();
  expect(await download(page, link("Download original"), "corrected.csv")).toEqual(original);

  const tab = controls(page.getByRole("navigation", { name: "Dataset workspace" })).link;
  await tab("Chat").click();
  await page.getByLabel("Conversation title").fill("Dataset review conversation");
  await button("Create conversation").click();
  const conversation = page.getByRole("region", { name: "Conversation", exact: true });
  await expect(conversation).toBeVisible();
  await expect(breadcrumb.getByText(title, { exact: true })).toBeVisible();
  const id = new URL(page.url()).searchParams.get("conversation");
  expect(id).toBeTruthy();
  await tab("Data").click();
  await expect(cell("001")).toBeVisible();

  // A cold load must not let us leave before the saved conversation is known.
  const endpoint = `**/api/conversations/${id}`;
  for (const active of ["Data", "Chat"]) {
    let release!: () => void;
    const blocked = new Promise<void>((resolve) => {
      release = resolve;
    });
    await page.route(endpoint, async (route) => {
      await blocked;
      await route.continue();
    });
    try {
      await page.reload();
      for (const name of ["Data", "Context", "Chat", "Analysis"])
        if (name !== active) await expect(tab(name)).toBeDisabled();
    } finally {
      release();
      await page.unrouteAll({ behavior: "wait" });
    }
    await expect(tab("Context")).toHaveAttribute(
      "href",
      new RegExp(`[?&]fromConversation=${id}(?:&|$)`),
    );
    const target = active === "Data" ? "Chat" : "Analysis";
    await tab(target).click();
    await expect(tab(target)).toHaveAttribute("aria-current", "page");
    await expect(page).toHaveURL((url) => url.searchParams.get("conversation") === id);
  }
});

test("the Dataset library handles search and paging on desktop and mobile", async ({ page }) => {
  const prefix = `Sample series ${randomInt(10000, 100000)}`;
  const oldest = `${prefix} · 01`;
  const newest = `${prefix} · 21`;
  for (let index = 1; index <= 21; index++) {
    const title = `${prefix} · ${String(index).padStart(2, "0")}`;
    await seedDataset(page, title, "id,value\r\n1,2\r\n");
  }
  await page.reload();

  const { button, link } = controls(page.getByRole("main"));
  const search = page.getByLabel("Search datasets", { exact: true });
  await search.fill(`  ${prefix}  `);
  await search.press("Enter");
  await expect(link(newest)).toBeVisible();
  await expect(link(oldest)).toHaveCount(0);
  const previous = button("Previous dataset page");
  const next = button("Next dataset page");
  await expect(previous).toBeDisabled();
  await page.setViewportSize({ width: 390, height: 844 });
  await next.click();
  await expect(page).toHaveURL(
    (url) => url.searchParams.get("search") === prefix && url.searchParams.get("page") === "2",
  );
  await expect(link(oldest)).toBeVisible();
  await expect(next).toBeDisabled();
  await previous.click();
  await expect(link(newest)).toBeVisible();
  await next.click();
  await link(oldest).click();
  await expect(page.getByRole("heading", { name: oldest })).toBeVisible();
  const banner = page.getByRole("banner");
  await expect(banner.getByText(oldest)).toBeVisible();
  await controls(banner).link("Dataset library").click();
  await expect(search).toBeVisible();
});
