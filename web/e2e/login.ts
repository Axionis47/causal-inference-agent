import { expect, type Page } from "@playwright/test";

export async function login(page: Page, account = {
  email: process.env.BOOTSTRAP_EMAIL!,
  password: process.env.BOOTSTRAP_PASSWORD!,
}) {
  await page.goto("/login");
  await page.getByLabel("Email address", { exact: true }).fill(account.email);
  await page.getByLabel("Password", { exact: true }).fill(account.password);
  await page.getByRole("button", { name: "Log in", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Dataset library." })).toBeVisible();
}
