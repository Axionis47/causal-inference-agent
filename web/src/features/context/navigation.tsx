import { Link, useNavigate } from "@tanstack/react-router";
import { label, route } from "./types";
import type { RevisionLocation, Workspace } from "./types";

export function ContextNavigation({
  location,
  section,
  columns,
}: {
  location: RevisionLocation;
  section: string;
  columns: Workspace["columns"];
}) {
  const navigate = useNavigate();
  const { revision } = location;
  const isColumn = section.startsWith("columns.");
  const columnSection = isColumn ? section : columns[0] && `columns.${columns[0].column_id}`;
  return (
    <>
      <nav className="context-nav" aria-label="Context sections">
        {["dataset", "columns", "concepts", "relationships"].map((key) => {
          const target = key === "columns" ? columnSection : key;
          if (!target) return null;
          const active = key === "columns" ? isColumn : section === key;
          return (
            <Link
              key={key}
              resetScroll={false}
              to={route}
              params={location}
              search={{ revision, section: target }}
              className={active ? "active" : ""}
              aria-current={active ? "page" : undefined}
            >
              {label(key)}
            </Link>
          );
        })}
      </nav>
      {isColumn && (
        <div className="flex min-w-0 flex-wrap items-center gap-3">
          <label htmlFor="context-column" className="eyebrow">
            Column
          </label>
          <select
            id="context-column"
            name="column"
            className="context-input max-w-[480px] flex-[1_1_220px]"
            autoComplete="off"
            value={section}
            onChange={(event) => {
              void navigate({
                resetScroll: false,
                to: route,
                params: location,
                search: { revision, section: event.target.value },
              });
            }}
          >
            {columns.map((column) => (
              <option key={column.column_id} value={`columns.${column.column_id}`}>
                {column.name}
              </option>
            ))}
          </select>
        </div>
      )}
    </>
  );
}
