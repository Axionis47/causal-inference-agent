import { useRef } from "react";

// A retry must replay the original submission. Changed inputs start a new one.
export function useSubmissionId() {
  const last = useRef<{ signature: string; id: string } | null>(null);
  return (input: object) => {
    const signature = JSON.stringify(input);
    if (last.current?.signature !== signature)
      last.current = { signature, id: crypto.randomUUID() };
    return last.current.id;
  };
}
