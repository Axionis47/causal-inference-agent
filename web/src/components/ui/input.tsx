import * as React from "react";
import { Slot } from "radix-ui";
import { cn } from "@/lib/utils";
import { Label } from "./label";

export function Input({ className, type, ...props }: React.ComponentProps<"input">) {
  return (
    <input
      type={type}
      data-slot="input"
      className={cn(
        "h-9 w-full min-w-0 rounded-md border border-input bg-transparent px-3 py-1 text-base shadow-xs transition-[color,box-shadow] outline-none selection:bg-primary selection:text-primary-foreground file:inline-flex file:h-7 file:border-0 file:bg-transparent file:text-sm file:font-medium file:text-foreground placeholder:text-muted-foreground disabled:pointer-events-none disabled:cursor-not-allowed disabled:opacity-50 md:text-sm dark:bg-input/30",
        "focus-visible:border-ring focus-visible:ring-[3px] focus-visible:ring-ring/50",
        "aria-invalid:border-destructive aria-invalid:ring-destructive/20 dark:aria-invalid:ring-destructive/40",
        className,
      )}
      {...props}
    />
  );
}

type FieldProps = { id: string; label: string; error?: string };

export function Field({
  id,
  label,
  error,
  children,
}: FieldProps & { children: React.ReactElement }) {
  return (
    <div className="form-field">
      <Label htmlFor={id}>{label}</Label>
      <Slot.Root
        id={id}
        aria-invalid={!!error}
        aria-describedby={error ? `${id}-error` : undefined}
      >
        {children}
      </Slot.Root>
      {error && (
        <span id={`${id}-error`} className="field-error" role="alert">
          {error}
        </span>
      )}
    </div>
  );
}

export function InputField({
  id,
  label,
  error,
  ...props
}: FieldProps & React.ComponentProps<"input">) {
  return (
    <Field id={id} label={label} error={error}>
      <Input {...props} />
    </Field>
  );
}

export function TextareaField({
  label,
  error,
  ...props
}: Omit<FieldProps, "id"> & React.ComponentProps<"textarea">) {
  const id = React.useId();
  return (
    <Field id={props.id ?? id} label={label} error={error}>
      <textarea className="context-input" {...props} />
    </Field>
  );
}
