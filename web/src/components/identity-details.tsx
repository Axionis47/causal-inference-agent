export function IdentityDetails({
  summary,
  values,
}: {
  summary: string;
  values: [string, string | null | undefined][];
}) {
  return (
    <details className="min-w-0 rounded border p-3 text-sm">
      <summary className="cursor-pointer font-medium">{summary}</summary>
      <dl className="mt-2 space-y-2">
        {values.map(([name, value]) =>
          value ? (
            <div key={name}>
              <dt className="text-muted-foreground">{name}</dt>
              <dd className="break-all text-xs" translate="no">
                {value}
              </dd>
            </div>
          ) : null,
        )}
      </dl>
    </details>
  );
}
