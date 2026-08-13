import type { components } from "@/lib/api/schema";

export function MethodParameters({
  parameters,
}: {
  parameters: components["schemas"]["Parameter"][];
}) {
  if (!parameters.length) return null;
  return (
    <dl className="space-y-1 text-xs" aria-label="Method parameters" translate="no">
      {parameters.map(({ name, value }) => (
        <div key={name} className="flex min-w-0 flex-wrap gap-x-2">
          <dt className="break-all text-muted-foreground">{name}</dt>
          <dd className="min-w-0">
            <code className="whitespace-pre-wrap break-all">
              {JSON.stringify(value)}
            </code>
          </dd>
        </div>
      ))}
    </dl>
  );
}
