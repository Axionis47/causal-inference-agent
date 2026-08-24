import { useEffect, useState, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import { Library, Search } from "lucide-react";
import { Dialog as RadixDialog } from "radix-ui";
import { RetryError } from "@/components/feedback";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { publishedResultsQuery } from "@/features/analysis-run/runs";
import type { components } from "@/lib/api/schema";
import { chatRoute } from "./conversations";
import {
  ArtifactCard,
  AttachButton,
  attachmentLimit,
  explorationAttachment,
  type Attachment,
  type Attachments,
} from "./artifact";

type LibraryProps = {
  chat: components["schemas"]["ConversationDetail"];
  attachments: Attachments;
};
const published = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "medium" });

function LibraryRow({
  item,
  detail,
  attachments,
  children,
}: {
  item: Attachment;
  detail: string;
  attachments: Attachments;
  children: ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-center gap-2 py-3">
      <div className="min-w-0 flex-[1_1_16rem]">
        <p className="text-xs text-muted-foreground">{detail}</p>
        <p className="mt-1 line-clamp-2" title={item.title}>
          {item.title}
        </p>
      </div>
      <div className="flex items-center gap-2">
        {children}
        <AttachButton item={item} attachments={attachments} />
      </div>
    </div>
  );
}

function LibraryResults({ chat, attachments, search }: LibraryProps & { search: string }) {
  const [preview, setPreview] = useState<string>();
  const [visible, setVisible] = useState(5);
  const [offset, setOffset] = useState(0);
  const results = useQuery({
    ...publishedResultsQuery(chat.id, offset, search),
    staleTime: 0,
  });
  const next = results.data?.next_offset;
  const turns = new Map(chat.turns.map((turn) => [turn.id, turn]));
  const term = search.toLowerCase();
  const explorations = chat.artifacts
    .flatMap((artifact) => {
      const { record, filenames } = artifact;
      const turn = turns.get(artifact.turn_id);
      const type =
        [record.figure && "Chart", record.table && "Table"].filter(Boolean).join(" & ") ||
        "Computed facts";
      const detail = [type, turn && `Turn ${turn.number}`, ...filenames]
        .filter(Boolean)
        .join(" · ");
      const fields = [
        detail,
        turn?.text,
        record.summary,
        record.method,
        record.table,
        record.figure ? "exploration figure plot visualization" : "exploration",
      ];
      return !term || fields.some((field) => field?.toLowerCase().includes(term))
        ? [{ artifact, detail }]
        : [];
    })
    .reverse();
  return (
    <div className="min-h-0 space-y-4 overflow-y-auto overscroll-contain pr-1 [overflow-wrap:anywhere]">
      <section aria-label="Explorations">
        <h3 className="eyebrow">Explorations</h3>
        {!explorations.length && (
          <p className="subtext mt-2">
            {search ? "No matching explorations." : "No explorations yet."}
          </p>
        )}
        <ul className="divide-y divide-border">
          {explorations.slice(0, visible).map(({ artifact, detail }) => (
            <li key={artifact.id}>
              <LibraryRow
                item={explorationAttachment(artifact)}
                detail={detail}
                attachments={attachments}
              >
                <Button
                  type="button"
                  size="sm"
                  variant="ghost"
                  aria-expanded={preview === artifact.id}
                  onClick={() => setPreview(preview === artifact.id ? undefined : artifact.id)}
                >
                  {preview === artifact.id ? "Hide preview" : "Preview"}
                </Button>
              </LibraryRow>
              {preview === artifact.id && (
                <ArtifactCard artifact={artifact} conversationId={chat.id} />
              )}
            </li>
          ))}
        </ul>
        {visible < explorations.length && (
          <Button size="sm" variant="outline" onClick={() => setVisible(visible + 5)}>
            More explorations
          </Button>
        )}
      </section>
      <section aria-label="Verified analyses">
        <h3 className="eyebrow">Verified analyses</h3>
        {results.isPending && (
          <p role="status" className="subtext mt-2">
            Loading results…
          </p>
        )}
        {results.error && <RetryError query={results} label="Retry results" />}
        {results.isSuccess && !results.data.artifacts.length && (
          <p className="subtext mt-2">
            {search ? "No matching analyses." : "No verified analyses yet."}
          </p>
        )}
        <ul className="divide-y divide-border">
          {results.isSuccess &&
            results.data.artifacts.map(({ id, title, version, run_id, published_at }) => (
              <li key={id}>
                <LibraryRow
                  item={{ id: run_id, kind: "analysis", title }}
                  detail={`Verified · ${published.format(new Date(published_at))}`}
                  attachments={attachments}
                >
                  <RadixDialog.Close asChild>
                    <Link
                      className="px-2 py-1 text-sm text-primary hover:underline"
                      from={chatRoute}
                      to="."
                      search={{ conversation: chat.id, result: { run: run_id, id, version } }}
                    >
                      Preview
                    </Link>
                  </RadixDialog.Close>
                </LibraryRow>
              </li>
            ))}
        </ul>
        {offset || next != null ? (
          <nav className="flex flex-wrap gap-2" aria-label="Verified result pages">
            {offset > 0 && (
              <Button
                variant="outline"
                size="sm"
                onClick={() => setOffset(Math.max(0, offset - 20))}
              >
                Previous results
              </Button>
            )}
            {next != null && (
              <Button variant="outline" size="sm" onClick={() => setOffset(next)}>
                Next results
              </Button>
            )}
          </nav>
        ) : null}
      </section>
    </div>
  );
}

function LibraryContents(props: LibraryProps) {
  const [input, setInput] = useState("");
  const [search, setSearch] = useState("");
  useEffect(() => {
    const timer = window.setTimeout(() => setSearch(input.trim()), 200);
    return () => window.clearTimeout(timer);
  }, [input]);
  return (
    <>
      <header>
        <DialogTitle>Artifact library</DialogTitle>
        <DialogDescription className="mt-2 text-xs">
          Attach up to {attachmentLimit} items from this conversation.
        </DialogDescription>
      </header>
      <label className="relative">
        <Search
          className="absolute top-2.5 left-3 size-4 text-muted-foreground"
          aria-hidden="true"
        />
        <Input
          type="search"
          aria-label="Search artifacts"
          placeholder="Search artifacts…"
          className="pl-9"
          value={input}
          maxLength={200}
          onChange={(event) => setInput(event.target.value)}
        />
      </label>
      <LibraryResults key={search} {...props} search={search} />
      <footer className="flex items-center justify-between border-t border-border pt-3">
        <span className="subtext" role="status">
          {props.attachments.selected.length} of {attachmentLimit} attached
        </span>
        <RadixDialog.Close asChild>
          <Button size="sm" type="button">
            Done
          </Button>
        </RadixDialog.Close>
      </footer>
    </>
  );
}

export function ArtifactLibrary({ disabled, ...props }: LibraryProps & { disabled: boolean }) {
  return (
    <Dialog>
      <DialogTrigger asChild>
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={disabled}
          aria-label="Artifact library"
          title="Artifact library"
        >
          <Library aria-hidden="true" />
          <span className="@max-lg:sr-only">Artifact library</span>
        </Button>
      </DialogTrigger>
      <DialogContent className="max-h-[88dvh] grid-cols-[minmax(0,1fr)] grid-rows-[auto_auto_minmax(0,1fr)_auto] p-4 sm:max-w-2xl sm:p-6">
        <LibraryContents {...props} />
      </DialogContent>
    </Dialog>
  );
}
