import ts from "typescript";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const configFile = ts.readConfigFile(resolve(root, "tsconfig.json"), ts.sys.readFile);
if (configFile.error) {
  throw new Error(ts.flattenDiagnosticMessageText(configFile.error.messageText, "\n"));
}
const config = ts.parseJsonConfigFileContent(configFile.config, ts.sys, root);
if (config.errors.length) {
  throw new Error(config.errors.map((error) => ts.flattenDiagnosticMessageText(error.messageText, "\n")).join("\n"));
}
const files = (dir) => readdirSync(dir, { withFileTypes: true }).flatMap((entry) =>
  entry.isDirectory() ? files(resolve(dir, entry.name)) : /\.tsx?$/.test(entry.name) ? [resolve(dir, entry.name)] : []);
const graph = new Map();
const errors = [];
const feature = (path) => /\/features\/(chat|analysis-run|context)\//.exec(path)?.[1];
const contextViews = new Set(["analysis-brief", "pack-inspector"].map((name) =>
  resolve(root, `src/features/context/${name}.tsx`)));
const runExports = new Set(["progress.tsx", "runs.ts"].map((name) =>
  resolve(root, `src/features/analysis-run/${name}`)));
const workspace = resolve(root, "src/features/context/workspace.tsx");
const chatWorkspace = resolve(root, "src/features/chat/workspace.tsx");
const router = resolve(root, "src/app/router.tsx");
for (const path of files(resolve(root, "src"))) {
  const source = ts.createSourceFile(path, readFileSync(path, "utf8"), ts.ScriptTarget.Latest, true);
  const imports = [];
  const visit = (node) => {
    let specifier;
    if (ts.isImportDeclaration(node) || ts.isExportDeclaration(node)) specifier = node.moduleSpecifier;
    if (ts.isImportEqualsDeclaration(node) && ts.isExternalModuleReference(node.moduleReference)) {
      specifier = node.moduleReference.expression;
    }
    if (ts.isImportTypeNode(node) && ts.isLiteralTypeNode(node.argument)) specifier = node.argument.literal;
    if (ts.isCallExpression(node) && (node.expression.kind === ts.SyntaxKind.ImportKeyword || node.expression.getText(source) === "require")) {
      specifier = node.arguments[0];
      if (!specifier || !ts.isStringLiteralLike(specifier)) errors.push(`${relative(root, path)}: nonliteral dynamic import cannot be checked`);
    }
    if (specifier && ts.isStringLiteralLike(specifier)) {
      const target = ts.resolveModuleName(specifier.text, path, config.options, ts.sys).resolvedModule?.resolvedFileName;
      if (target?.startsWith(resolve(root, "src"))) {
        if (
          feature(target) === "context" && feature(path) !== "context"
          && !contextViews.has(target) && !(path === router && target === workspace)
        ) {
          errors.push(`${relative(root, path)}: private Context dependency ${relative(root, target)}`);
        }
        if (
          feature(target) === "chat" && feature(path) !== "chat"
          && !(path === router && target === chatWorkspace)
        ) {
          errors.push(`${relative(root, path)}: private Chat dependency ${relative(root, target)}`);
        }
        imports.push(target);
      }
    }
    ts.forEachChild(node, visit);
  };
  visit(source);
  graph.set(path, imports);
}
for (const path of graph.keys()) {
  const owner = feature(path);
  if (!owner) continue;
  const seen = new Set();
  const pending = [[path, [path]]];
  while (pending.length) {
    const [current, chain] = pending.pop();
    if (seen.has(current)) continue;
    seen.add(current);
    const targetOwner = feature(current);
    const sharedView = contextViews.has(current) || (owner === "chat" && runExports.has(current));
    if (
      (targetOwner && targetOwner !== owner && !sharedView)
      || (contextViews.has(path) && targetOwner === "context" && !contextViews.has(current))
    ) {
      errors.push(`Forbidden dependency: ${chain.map((p) => relative(root, p)).join(" -> ")}`);
      break;
    }
    for (const target of graph.get(current) ?? []) pending.push([target, [...chain, target]]);
  }
}
if (errors.length) {
  console.error(errors.join("\n"));
  process.exitCode = 1;
} else console.log(`TypeScript component boundaries pass (${graph.size} modules).`);
