import { useMemo, useState } from "react";
import {
  DEFAULT_LAYOUT,
  HEIGHT_MAX,
  LAYOUT_KEY,
  MAP_MIN,
  SEEDS_MIN,
  sanitizeLayout,
  settingsFolded as resolveSettingsFolded,
  type CentreLayout,
  type SectionId,
} from "./centreLayout";
import { useLocalStorage } from "./useLocalStorage";

export function useCentreLayout(hasPlaylist: boolean): {
  layout: CentreLayout;
  settingsFolded: boolean;
  toggleSettings: () => void;
  toggleFold: (id: SectionId) => void;
  setHeight: (id: "seeds" | "map", px: number) => void;
} {
  const [stored, store] = useLocalStorage<unknown>(LAYOUT_KEY, DEFAULT_LAYOUT);
  const [sessionFolded, setSessionFolded] = useState(false); // Settings with no playlist: never stored
  const layout = useMemo(() => sanitizeLayout(stored), [stored]);

  const settingsFolded = resolveSettingsFolded(hasPlaylist, layout.settingsFoldedWithPlaylist, sessionFolded);

  function toggleSettings() {
    if (hasPlaylist) store({ ...layout, settingsFoldedWithPlaylist: !settingsFolded });
    else setSessionFolded(!sessionFolded);
  }

  function toggleFold(id: SectionId) {
    store({ ...layout, folded: { ...layout.folded, [id]: !layout.folded[id] } });
  }

  function setHeight(id: "seeds" | "map", px: number) {
    const min = id === "seeds" ? SEEDS_MIN : MAP_MIN;
    const h = Number.isFinite(px) ? Math.min(HEIGHT_MAX, Math.max(min, Math.round(px))) : min;
    store({ ...layout, [id === "seeds" ? "seedsH" : "mapH"]: h });
  }

  return { layout, settingsFolded, toggleSettings, toggleFold, setHeight };
}
