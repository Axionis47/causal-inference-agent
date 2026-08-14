import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import { expect, test } from "@playwright/test";

function csvFile(name: string, buffer: Buffer) {
  return { name, mimeType: "text/csv", buffer };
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

test("uploads, pages through, and reopens the exact CSV source", async ({
  page,
}) => {
  const title = `Dataset upload ${randomUUID()}`;
  const original = Buffer.from(
    '\ufeffid,description\r\n001,"Café\r\nsecond line"\r\n002,\r\n' +
      Array.from(
        { length: 24 },
        (_, index) =>
          `${String(index + 3).padStart(3, "0")},reading ${index + 3}\r\n`,
      ).join(""),
  );
  const upload = page.getByRole("button", {
    name: "Upload CSV",
    exact: true,
  });
  await expect(upload).toHaveCount(1);
  await upload.click();
  const dialog = page.getByRole("dialog", { name: "Add a dataset" });
  await expect(dialog.getByLabel("Dataset title")).toBeFocused();
  await dialog.getByRole("button", { name: "Cancel", exact: true }).click();
  await expect(dialog).toBeHidden();
  await expect(upload).toBeFocused();

  await upload.click();
  await dialog.getByLabel("Dataset title").fill(title);
  const file = dialog.getByLabel("CSV file");
  const save = dialog.getByRole("button", {
    name: "Save dataset",
    exact: true,
  });
  const malformed = Buffer.from('id,description\r\n001,"unterminated\r\n');
  await file.setInputFiles(csvFile("broken.csv", malformed));
  await save.click();
  await expect(dialog.getByRole("alert")).toContainText(
    "Unable to read this file as a UTF-8 CSV.",
  );
  await file.setInputFiles(csvFile("original.csv", original));
  const reads: string[] = [];
  page.on("request", (request) => {
    if (request.method() === "GET") reads.push(new URL(request.url()).pathname);
  });
  await save.click();

  const main = page.getByRole("main");
  await expect(main.getByRole("heading", { name: title })).toBeVisible();
  const savedPath = new URL(page.url()).pathname;
  const preview = main.getByRole("table", { name: "Original CSV values" });
  const firstId = preview.getByRole("cell", { name: "001", exact: true });
  const lastId = preview.getByRole("cell", { name: "026", exact: true });
  await expect(preview.getByRole("columnheader")).toHaveText([
    "#",
    "id",
    "description",
  ]);
  await expect(firstId).toBeVisible();
  expect(reads).not.toContain("/api/datasets");
  expect(reads).not.toContain(`/api${savedPath}`);
  await expect(
    preview.getByRole("cell", { name: "Café second line", exact: true }),
  ).toBeVisible();
  await expect(preview.getByText("∅", { exact: true })).toBeVisible();
  const refresh = page.waitForResponse(
    (response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname === "/api/datasets" &&
      response.ok(),
  );
  await page
    .getByRole("banner")
    .getByRole("link", { name: "Dataset library", exact: true })
    .click();
  await refresh;
  await main
    .getByRole("table", { name: "Saved datasets" })
    .getByRole("link", { name: `${title} original.csv`, exact: true })
    .click();
  await expect(page).toHaveURL((url) => url.pathname === savedPath);

  const next = main.getByRole("button", { name: "Next preview page" });
  await next.click();
  await expect(page).toHaveURL((url) => url.searchParams.get("page") === "2");
  await expect(lastId).toBeVisible();
  await expect(next).toBeDisabled();
  await page.reload();
  await expect(lastId).toBeVisible();
  await main.getByRole("button", { name: "Previous preview page" }).click();
  await expect(firstId).toBeVisible();

  const [download] = await Promise.all([
    page.waitForEvent("download"),
    main.getByRole("link", { name: "Download original", exact: true }).click(),
  ]);
  expect(download.suggestedFilename()).toBe("original.csv");
  expect(await readFile(await download.path())).toEqual(original);

  const tabs = page.getByRole("navigation", { name: "Dataset workspace" });
  const chat = tabs.getByRole("link", { name: "Chat", exact: true });
  await chat.click();
  await page
    .getByLabel("Conversation title")
    .fill("Dataset review conversation");
  await page
    .getByRole("button", { name: "Create conversation", exact: true })
    .click();
  const conversation = page.getByRole("region", {
    name: "Conversation",
    exact: true,
  });
  await expect(conversation).toBeVisible();
  const savedConversation = new URL(page.url()).searchParams.get(
    "conversation",
  );
  expect(savedConversation).toBeTruthy();
  await tabs.getByRole("link", { name: "Data", exact: true }).click();
  await expect(firstId).toBeVisible();
  const releaseConversation = Promise.withResolvers<void>();
  await page.route(
    `**/api/conversations/${savedConversation}`,
    async (route) => {
      await releaseConversation.promise;
      await route.continue();
    },
  );
  const context = tabs.getByRole("link", { name: "Context", exact: true });
  try {
    await page.reload();
    await expect(chat).toBeDisabled();
    await expect(context).toBeDisabled();
  } finally {
    releaseConversation.resolve();
  }
  await expect(context).toHaveAttribute(
    "href",
    new RegExp(`[?&]fromConversation=${savedConversation}(?:&|$)`),
  );
  await chat.click();
  await expect(page).toHaveURL(
    (url) => url.searchParams.get("conversation") === savedConversation,
  );
  await expect(conversation).toBeVisible();
});

test("the Dataset library handles search and paging on desktop and mobile", async ({
  page,
}) => {
  const prefix = `Dataset paging ${randomUUID()}`;
  const oldest = `${prefix}-00`;
  const newest = `${prefix}-20`;
  const seed = csvFile("seed.csv", Buffer.from("id,value\r\n1,2\r\n"));
  for (let index = 0; index < 21; index++) {
    const title = `${prefix}-${String(index).padStart(2, "0")}`;
    const response = await page.request.post("/api/datasets", {
      headers: { "X-Causal-Client": "web" },
      multipart: { title, submission_id: randomUUID(), file: seed },
    });
    expect(response.status()).toBe(201);
  }
  await page.reload();

  const library = page.getByRole("main");
  const libraryLink = page
    .getByRole("banner")
    .getByRole("link", { name: "Dataset library", exact: true });
  const search = library.getByLabel("Search datasets", { exact: true });
  const oldestLink = library.getByRole("link", { name: `${oldest} seed.csv` });
  const newestLink = library.getByRole("link", { name: `${newest} seed.csv` });
  await search.fill(`  ${prefix}  `);
  await search.press("Enter");
  await expect(newestLink).toBeVisible();
  await expect(oldestLink).toHaveCount(0);
  const previous = library.getByRole("button", {
    name: "Previous dataset page",
  });
  const next = library.getByRole("button", { name: "Next dataset page" });
  await expect(previous).toBeDisabled();
  await page.setViewportSize({ width: 390, height: 844 });
  await next.click();
  await expect(page).toHaveURL(
    (url) =>
      url.searchParams.get("search") === prefix &&
      url.searchParams.get("page") === "2",
  );
  await expect(oldestLink).toBeVisible();
  await expect(next).toBeDisabled();
  await previous.click();
  await expect(newestLink).toBeVisible();
  await next.click();
  await oldestLink.click();
  await expect(library.getByRole("heading", { name: oldest })).toBeVisible();
  await libraryLink.click();
  await expect(search).toBeVisible();
});
