import { Group, Panel, Separator, usePanelRef } from "react-resizable-panels";
import { useState, type ReactNode } from "react";
import { useMediaQuery } from "../lib/useMediaQuery";

// Separator className: v4 uses data-separator for hover/active; no resize-handle-state attr
const handleV =
  "w-1.5 bg-bg hover:bg-accent transition-colors cursor-col-resize data-[disabled]:cursor-default";
const handleH =
  "h-1.5 bg-bg hover:bg-accent transition-colors cursor-row-resize data-[disabled]:cursor-default";

interface ShellProps {
  topBar: ReactNode;
  jobs: ReactNode;
  center: ReactNode;
  right: ReactNode;
  logs: ReactNode;
  player?: ReactNode;
}

type Region = "playlist" | "jobs" | "diag" | "logs";

export function Shell(props: ShellProps) {
  // Single viewport breakpoint: drag-resizable panes only make sense with a pointer
  // and real width. Below it we render a touch-friendly single-column shell.
  const isDesktop = useMediaQuery("(min-width: 1024px)");
  const [region, setRegion] = useState<Region>("playlist");
  const regions = { playlist: props.center, jobs: props.jobs, diag: props.right, logs: props.logs };
  return (
    <div className="h-screen supports-[height:100dvh]:h-dvh flex flex-col bg-bg text-text">
      <header className="flex shrink-0 flex-wrap items-center justify-between gap-2 px-3 py-2 bg-panel border-b border-border lg:px-4 lg:py-2.5">
        {props.topBar}
      </header>
      {isDesktop ? <DesktopBody {...props} /> : (
        <div className="min-h-0 min-w-0 flex-1 overflow-hidden bg-bg">{regions[region]}</div>
      )}
      {props.player}
      {!isDesktop && <MobileTabs region={region} onChange={setRegion} />}
    </div>
  );
}

function DesktopBody(props: ShellProps) {
  const logPane = usePanelRef();
  const [logsOpen, setLogsOpen] = useState(false);
  return (
    <>
    <Group orientation="vertical" className="flex-1 min-h-0" id="pg-vert">
      <Panel defaultSize={100} minSize={40}>
        <Group orientation="horizontal" id="pg-horiz">
          <Panel
            defaultSize={16}
            minSize={10}
            collapsible
            className="bg-panel border-r border-border"
          >
            {props.jobs}
          </Panel>
          <Separator className={handleV} />
          <Panel defaultSize={62} minSize={30} className="bg-bg overflow-hidden">
            {props.center}
          </Panel>
          <Separator className={handleV} />
          <Panel
            defaultSize={22}
            minSize={14}
            collapsible
            className="bg-panel border-l border-border"
          >
            {props.right}
          </Panel>
        </Group>
      </Panel>
      <Separator className={logsOpen ? handleH : "hidden"} disabled={!logsOpen} />
      <Panel
        id="desktop-logs"
        panelRef={logPane}
        defaultSize={0}
        minSize={8}
        collapsible
        onResize={(size) => setLogsOpen(size.asPercentage > 0)}
        className="bg-well border-t border-border"
      >
        {logsOpen && props.logs}
      </Panel>
    </Group>
    <div className="shrink-0 border-t border-border bg-panel px-3">
      <button
        type="button"
        aria-controls="desktop-logs"
        aria-expanded={logsOpen}
        className="min-h-6 pointer-coarse:min-h-11 text-xs text-muted hover:text-text"
        onClick={() => {
          if (logsOpen) logPane.current?.collapse();
          else logPane.current?.resize("22%");
        }}
      >
        {logsOpen ? "Hide logs" : "Show logs"}
      </button>
    </div>
    </>
  );
}

function MobileTabs({ region, onChange }: { region: Region; onChange: (region: Region) => void }) {
  const tabs: Array<{ id: Region; label: string }> = [
    { id: "playlist", label: "Playlist" },
    { id: "jobs", label: "Jobs" },
    { id: "diag", label: "Advanced" },
    { id: "logs", label: "Logs" },
  ];

  return (
    <nav
      data-testid="mobile-tabbar"
      className="flex shrink-0 border-t border-border bg-panel pb-[env(safe-area-inset-bottom)]"
    >
      {tabs.map((t) => (
        <button
          key={t.id}
          type="button"
          data-testid={`tab-mobile-${t.id}`}
          onClick={() => onChange(t.id)}
          aria-current={region === t.id}
          className={[
            "flex-1 py-3 min-h-11 text-xs font-medium transition-colors",
            region === t.id ? "text-accent" : "text-faint hover:text-muted",
          ].join(" ")}
        >
          {t.label}
        </button>
      ))}
    </nav>
  );
}
