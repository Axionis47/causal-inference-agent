import type { ReactNode } from "react";
import { Link } from "@tanstack/react-router";
import { Check, ChevronDown, CircleAlert, CircleDot, Circle, CornerDownRight } from "lucide-react";
import { Button } from "@/components/ui/button";
import { queryClient } from "@/lib/api/client";
import { publishedResultsQuery } from "./runs";
import { useProgress } from "@/lib/api/progress";
import type { components } from "@/lib/api/schema";
import "./progress.css";

type Run = components["schemas"]["RunBinding"];
type Progress = components["schemas"]["RunProgress"];
type Transition = components["schemas"]["RunTransition"];
const clock = new Intl.DateTimeFormat(undefined, { timeStyle: "medium" });
const labels: Record<string, string> = {
  evidence_ready: "Question and inputs locked",
  coverage: "Review columns",
  skeptic_plan: "Check for gaps in the evidence",
  author_plan: "Plan the study",
  proposal: "Propose a design",
  critique: "Independently review the design",
  reconsider: "Revisit challenged assumptions",
  coding_review: "Check implementation choices",
  seal: "Finalize the design",
  accepted: "Design accepted",
  stopped: "Design stopped",
  coding_queued: "Program queued",
  coding: "Write the analysis program",
  coding_verifying: "Test on synthetic data",
  coding_repair: "Revise after a failed check",
  coding_verified: "Synthetic checks passed",
  coding_blocked: "Coding blocked",
  live_queued: "Queue verified program",
  live_admitted: "Prepare the selected data",
  live_accepted: "Run the verified program",
  live_completed: "Save the result",
  live_published: "Result published",
  live_blocked: "Execution blocked",
  live_revoked: "Execution revoked",
};

type Section = "Design" | "Coding" | "Execution";
type Stage = {
  label: string;
  state: "active" | "waiting" | "done" | "stopped";
};
type StageState = Progress["design"] | Progress["coding"] | Progress["execution"]["state"];

function stageStatus({ design, coding, execution, terminal }: Progress): Record<Section, Stage> {
  const waiting: Stage = {
    label: terminal ? "Skipped" : "Up next",
    state: "waiting",
  };
  const running: Stage = { label: "Running", state: "active" };
  const states: Record<StageState, Stage> = {
    evidence_only: { label: "Evidence only", state: "waiting" },
    queued: { label: "Queued", state: "active" },
    designing: running,
    policy_accepted: { label: "Accepted", state: "done" },
    disposition: { label: "Stopped", state: "stopped" },
    waiting_for_policy: waiting,
    not_enabled: waiting,
    coding: running,
    verifying: { label: "Verifying", state: "active" },
    verified: { label: "Verified", state: "done" },
    blocked: { label: "Blocked", state: "stopped" },
    not_authorized: waiting,
    waiting_for_verification: waiting,
    admitted: running,
    accepted: running,
    completed: { label: "Saving", state: "active" },
    published: { label: "Published", state: "done" },
    revoked: { label: "Revoked", state: "stopped" },
  };
  return {
    Design: states[design],
    Coding: states[coding],
    Execution: states[execution.state],
  };
}

function Timeline({
  title,
  status,
  steps,
  expanded,
  progress,
  live,
}: {
  title: Section;
  status: Stage;
  steps: Transition[];
  expanded: boolean;
  progress: Progress;
  live: boolean;
}) {
  const active = status.state === "active";
  const Marker = {
    active: CircleDot,
    waiting: Circle,
    done: Check,
    stopped: CircleAlert,
  }[status.state];
  const heading = (
    <>
      <Marker size={16} aria-hidden="true" />
      <span className="font-medium">{title}</span>
      {title === "Coding" && progress.attempt != null && (
        <span className="text-xs text-muted-foreground">Attempt {progress.attempt}</span>
      )}
      <span className="ml-auto text-xs">{active && !live ? "Last seen" : status.label}</span>
    </>
  );
  return (
    <li className="run-stage" data-state={status.state}>
      {!steps.length ? (
        <div className="run-stage-title">{heading}</div>
      ) : (
        <details open={expanded}>
          <summary className="run-stage-title">
            {heading}
            <ChevronDown size={14} aria-hidden="true" />
          </summary>
          <ol className="run-path" aria-label={title + " steps"}>
            {steps.map(({ sequence, stage, summary, created_at }, index) => {
              const current =
                active && live && index === steps.length - 1 && stage !== "evidence_ready";
              const revision = stage === "reconsider" || stage === "coding_repair";
              return (
                <li key={sequence} aria-current={current ? "step" : undefined}>
                  <span>
                    {revision && (
                      <CornerDownRight className="mr-1 inline" size={13} aria-hidden="true" />
                    )}
                    {labels[stage] ?? stage.replaceAll("_", " ")}
                    {stage === "coverage" && progress.coverage.total > 0 && (
                      <span className="ml-2 tabular-nums">
                        {progress.coverage.reviewed}/{progress.coverage.total}
                      </span>
                    )}
                    <span className="mt-1 block break-words text-muted-foreground">{summary}</span>
                  </span>
                  {current ? (
                    <span className="text-xs">Now</span>
                  ) : (
                    <time dateTime={created_at}>{clock.format(new Date(created_at))}</time>
                  )}
                </li>
              );
            })}
          </ol>
        </details>
      )}
    </li>
  );
}

function Trajectory({ progress, live }: { progress: Progress; live: boolean }) {
  const stages = stageStatus(progress);
  const groups: { title: Section; steps: Transition[] }[] = [];
  // Preserve return trips to Design, including a new review after Coding.
  for (const step of progress.trajectory) {
    if (step.stage === "prior_live_admission") continue;
    const title = step.stage.startsWith("live_")
      ? "Execution"
      : step.stage !== "coding_review" && step.stage.startsWith("coding")
        ? "Coding"
        : "Design";
    const last = groups.at(-1);
    if (last?.title === title) last.steps.push(step);
    else groups.push({ title, steps: [step] });
  }
  const lastGroup = groups.at(-1);
  if (
    lastGroup?.title === "Design" &&
    progress.design !== "evidence_only" &&
    progress.coding !== "not_enabled" &&
    !progress.terminal
  ) {
    groups.push({ title: "Coding", steps: [] });
  }
  const latest = new Map(groups.map((group) => [group.title, group]));
  return (
    <ol aria-label="Analysis stages" className="divide-y divide-border border-y border-border">
      {groups.map((group) => {
        const { title, steps } = group;
        const status: Stage =
          group !== latest.get(title) ? { label: "Earlier", state: "waiting" } : stages[title];
        return (
          <Timeline
            key={steps[0]?.sequence ?? title}
            title={title}
            status={status}
            expanded={group === lastGroup || status.state === "active"}
            steps={steps}
            progress={progress}
            live={live}
          />
        );
      })}
    </ol>
  );
}

// Refresh the larger inspector documents only at the transitions that change them.
function syncInspector(conversation: string, next: Progress, previous?: Progress) {
  const params = { params: { path: { run_id: next.run_id } } };
  if (
    next.design !== previous?.design &&
    (previous || next.design === "policy_accepted" || next.design === "disposition")
  )
    void queryClient.invalidateQueries({
      queryKey: ["get", "/api/analysis-runs/{run_id}/design", params],
    });
  if (
    next.design === "policy_accepted" &&
    (next.coding !== previous?.coding || next.attempt !== previous?.attempt)
  )
    void queryClient.invalidateQueries({
      queryKey: ["get", "/api/analysis-runs/{run_id}/coding", params],
    });
  if (previous && next.events[0]?.sequence !== previous.events[0]?.sequence)
    void queryClient.invalidateQueries({
      queryKey: ["get", "/api/analysis-runs/{run_id}/events", params],
    });
  if (next.execution.state === "published" && previous?.execution.state !== "published")
    void queryClient.invalidateQueries({
      queryKey: publishedResultsQuery(conversation).queryKey,
    });
}

export function RunProgress({ run, afterRun }: { run: Run; afterRun?: ReactNode }) {
  const { snapshot, connection, reconnect } = useProgress<Progress>(
    `/api/analysis-runs/${run.id}/progress`,
    run.id,
    (next, previous) => syncInspector(run.conversation_id, next, previous),
  );
  const artifact = snapshot?.execution.artifact;
  const current = snapshot?.trajectory.at(-1);
  return (
    <div className="space-y-4 [overflow-wrap:anywhere]">
      <div role="status" className="space-y-1">
        {connection === "lost" ? (
          <div className="space-y-2">
            <p>Updates interrupted. The run may still be active.</p>
            <Button size="sm" variant="outline" onClick={reconnect}>
              Reconnect
            </Button>
          </div>
        ) : connection === "reconnecting" ? (
          <p>Updates interrupted. Reconnecting…</p>
        ) : connection === "connecting" ? (
          <p>Connecting to the run…</p>
        ) : null}
        {current && <span className="sr-only">{labels[current.stage] ?? current.stage}</span>}
      </div>
      {snapshot && (
        <>
          <Trajectory progress={snapshot} live={connection === "live"} />
          {snapshot.reason && (
            <p className="whitespace-pre-wrap" role="alert">
              {snapshot.reason}
            </p>
          )}
          {snapshot.design !== "evidence_only" && snapshot.coding === "not_enabled" ? (
            <p className="subtext">Design only. Coding and execution are disabled.</p>
          ) : snapshot.coding !== "not_enabled" &&
            snapshot.execution.state === "not_authorized" &&
            (!snapshot.terminal || snapshot.coding === "verified") ? (
            <p className="subtext">
              {snapshot.coding === "verified"
                ? "Synthetic checks passed. The original dataset was not used for execution."
                : "This run stops after synthetic verification."}
            </p>
          ) : null}
          {artifact && (
            <Link
              className="context-link"
              to="/datasets/$datasetId/chat/$versionId"
              params={{ datasetId: run.dataset_id, versionId: run.version_id }}
              search={{
                conversation: run.conversation_id,
                result: {
                  run: run.id,
                  id: artifact.id,
                  version: artifact.version,
                },
              }}
            >
              Open verified result in Chat
            </Link>
          )}
          {snapshot.terminal && afterRun && <div className="pt-2">{afterRun}</div>}
        </>
      )}
    </div>
  );
}
