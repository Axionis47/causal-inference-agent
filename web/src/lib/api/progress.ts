import { useEffect, useEffectEvent, useState } from "react";
import type { components } from "./schema";

type Snapshot = components["schemas"]["RunProgress"] | components["schemas"]["TurnProgress"];

// Each connection starts with the latest saved snapshot, including after a reconnect.
export function useProgress<T extends Snapshot>(
  url: string,
  id: string,
  onChange: (snapshot: T, previous: T | undefined) => void,
) {
  const [snapshot, setSnapshot] = useState<T>();
  const [connection, setConnection] = useState<"connecting" | "live" | "reconnecting" | "lost">(
    "connecting",
  );
  const [attempt, setAttempt] = useState(0);
  const notify = useEffectEvent(onChange);

  useEffect(() => {
    const source = new EventSource(url);
    let previous: T | undefined;
    source.onmessage = (event) => {
      let next: T;
      try {
        next = JSON.parse(event.data);
        if (("run_id" in next ? next.run_id : next.id) !== id || typeof next.terminal !== "boolean")
          throw new Error("Unexpected progress update");
      } catch {
        source.close();
        setConnection("lost");
        return;
      }
      if (next.terminal) source.close();
      setSnapshot(next);
      setConnection("live");
      notify(next, previous);
      previous = next;
    };
    source.onerror = () => {
      setConnection(source.readyState === EventSource.CLOSED ? "lost" : "reconnecting");
    };
    return () => source.close();
  }, [url, id, attempt]);

  function reconnect() {
    setConnection("connecting");
    setAttempt((current) => current + 1);
  }
  return { snapshot, connection, reconnect };
}
