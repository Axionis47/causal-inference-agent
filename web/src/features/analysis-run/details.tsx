import type { ReactNode } from "react";
import type { components } from "@/lib/api/schema";

type Step = components["schemas"]["AnalysisStep"] | components["schemas"]["CodingStep"];

export function Definitions({ values }: { values: Record<string, ReactNode> }) {
  return (
    <dl className="grid gap-x-3 gap-y-1 break-words sm:grid-cols-[auto_minmax(0,1fr)]">
      {Object.entries(values).map(
        ([name, value]) =>
          value != null &&
          value !== "" && (
            <div key={name} className="sm:contents">
              <dt className="text-muted-foreground">{name}</dt>
              <dd className="min-w-0 whitespace-pre-wrap">{value}</dd>
            </div>
          ),
      )}
    </dl>
  );
}

export function StepDetails({ step }: { step: Step }) {
  return (
    <>
      <code className="break-all font-medium" translate="no">
        {step.id}
      </code>
      {"method" in step ? (
        <p>{step.method.definition}</p>
      ) : (
        <p className="text-xs text-muted-foreground" translate="no">
          {step.operation}
        </p>
      )}
      <Definitions
        values={{
          Inputs: step.inputs.map((input) => input.reference).join(", "),
          Outputs: step.outputs.map((output) => `${output.id} (${output.meaning})`).join(", "),
          "Depends on": step.depends_on?.join(", "),
        }}
      />
    </>
  );
}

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
            <code className="whitespace-pre-wrap break-all">{JSON.stringify(value)}</code>
          </dd>
        </div>
      ))}
    </dl>
  );
}
