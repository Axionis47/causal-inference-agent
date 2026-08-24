import { ChevronLeft, ChevronRight } from "lucide-react";
import { Button } from "@/components/ui/button";

export function DatasetPaging({
  page,
  hasNext,
  name,
  onPage,
  range,
}: {
  page: number;
  range?: string;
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
    <div className="table-footer">
      <span aria-live="polite">{range ?? `Page ${page}`}</span>
      <div className="flex items-center gap-2">
        {range && <span>Page {page}</span>}
        {button("Previous")}
        {button("Next")}
      </div>
    </div>
  );
}
