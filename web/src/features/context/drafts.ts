import { useBlocker } from "@tanstack/react-router";

export function useDiscardGuard(dirty: boolean, message: string, close: () => void) {
  const keepEditing = () => dirty && !window.confirm(message);
  useBlocker({ shouldBlockFn: keepEditing, enableBeforeUnload: dirty });
  return () => {
    if (!keepEditing()) close();
  };
}
