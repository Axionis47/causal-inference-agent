import { Terminal } from "lucide-react";

export function Brand() {
  return (
    <div className="brand">
      <span className="brand-mark">
        <Terminal size={19} aria-hidden="true" />
      </span>
      <span className="brand-name">causal</span>
    </div>
  );
}
