import { ChevronLeft, ChevronRight } from "lucide-react";
import { Button } from "@/components/ui/button";

export function DatasetPageButtons({
  page,
  hasNext,
  name,
  onPage,
}: {
  page: number;
  hasNext: boolean;
  name: "dataset" | "preview";
  onPage: (page: number) => void;
}) {
  function button(direction: "Previous" | "Next") {
    const previous = direction === "Previous";
    const Icon = previous ? ChevronLeft : ChevronRight;
    return (
      <Button
        variant="ghost"
        size="icon-sm"
        aria-label={`${direction} ${name} page`}
        disabled={previous ? page <= 1 : !hasNext}
        onClick={() => onPage(page + (previous ? -1 : 1))}
      >
        <Icon size={14} aria-hidden="true" />
      </Button>
    );
  }

  return (
    <>
      {button("Previous")}
      {button("Next")}
    </>
  );
}
