import { Button } from "@/components/ui/button";
import { useProgress } from "@/lib/api/progress";
import type { components } from "@/lib/api/schema";

type Turn = components["schemas"]["TurnView"];
type Progress = components["schemas"]["TurnProgress"];

function activity({ status, stage }: Pick<Turn, "status" | "stage">) {
  if (status === "queued") return "Queued for the worker";
  if (status !== "running") return "Loading saved turn";
  if (stage.startsWith("action:")) return "Exploring the dataset";
  if (stage.startsWith("finish:")) return "Checking the visualization";
  if (stage.startsWith("reply")) return "Preparing the reply";
  return "Reading your request";
}

export function Thinking({
  conversationId,
  turn,
  onComplete,
}: {
  conversationId: string;
  turn: Turn;
  onComplete: () => void;
}) {
  const { snapshot, connection, reconnect } = useProgress<Progress>(
    `/api/conversations/${conversationId}/turns/${turn.id}/progress`,
    turn.id,
    (next) => {
      if (next.terminal) onComplete();
    },
  );
  const current = snapshot ?? turn;
  return (
    <div className="chat-progress" role="status">
      {connection === "lost" ? (
        <>
          Updates interrupted.{" "}
          <Button size="sm" variant="outline" onClick={reconnect}>
            Reconnect
          </Button>
        </>
      ) : connection === "reconnecting" ? (
        "Reconnecting to the saved turn…"
      ) : (
        <>
          {current.status === "running" && "Thinking · "}
          {activity(current)}…
        </>
      )}
    </div>
  );
}
