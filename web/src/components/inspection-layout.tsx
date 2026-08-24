import { Activity, useId, useState, type ReactNode } from "react";
import { ActivityIcon, PanelRight } from "lucide-react";
import { Button } from "./ui/button";

export function InspectionLayout({
  children,
  heading,
  context,
  progress,
}: {
  children: ReactNode;
  heading: ReactNode;
  context?: ReactNode;
  progress?: { id: string; content: ReactNode };
}) {
  const id = useId();
  const [choice, setChoice] = useState<{
    run?: string;
    panel: "context" | "progress" | "closed";
  }>();
  const active =
    choice && choice.run === progress?.id ? choice.panel : progress ? "progress" : "closed";
  function toggle(panel: "context" | "progress") {
    setChoice({
      run: progress?.id,
      panel: active === panel ? "closed" : panel,
    });
  }
  const open = active !== "closed";
  return (
    <div className="inspection-layout" data-open={open}>
      <div className="inspection-tools">
        {heading}
        <div className="flex flex-wrap gap-1" role="group" aria-label="Side panel">
          {context && (
            <Button
              size="sm"
              variant={active === "context" ? "secondary" : "ghost"}
              aria-expanded={active === "context"}
              aria-controls={id + "-context"}
              onClick={() => toggle("context")}
            >
              <PanelRight aria-hidden="true" /> Context Pack
            </Button>
          )}
          {progress && (
            <Button
              size="sm"
              variant={active === "progress" ? "secondary" : "ghost"}
              aria-expanded={active === "progress"}
              aria-controls={id + "-progress"}
              onClick={() => toggle("progress")}
            >
              <ActivityIcon aria-hidden="true" /> Run progress
            </Button>
          )}
        </div>
      </div>
      {children}
      <aside
        className="panel inspection-pane"
        data-panel={active}
        hidden={!open}
        aria-label={active === "context" ? "Context Pack" : "Analysis progress"}
      >
        {context && (
          <Activity mode={active === "context" ? "visible" : "hidden"}>
            <div id={id + "-context"}>
              <h2 className="panel-title mb-3">Context Pack</h2>
              {context}
            </div>
          </Activity>
        )}
        {progress && (
          <div id={id + "-progress"} hidden={active !== "progress"}>
            <h2 className="panel-title mb-3">Analysis progress</h2>
            {progress.content}
          </div>
        )}
      </aside>
    </div>
  );
}
