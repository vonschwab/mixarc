import { useCallback, useEffect, useState } from "react";

export interface PreviewTrack {
  id: string;
  title: string;
  artist: string;
}

/**
 * A second, throwaway audio player for auditioning tracks, separate from the main
 * MiniPlayer queue: previewing must not lose the listener's place in the playlist.
 * `playing` follows the element's own events, so it can't drift from what is heard.
 */
export function useTrackPreview() {
  const [audio] = useState(() => new Audio());
  const [track, setTrack] = useState<PreviewTrack | null>(null);
  const [playing, setPlaying] = useState(false);
  const [failed, setFailed] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [duration, setDuration] = useState(0);

  useEffect(() => {
    const handlers: Record<string, () => void> = {
      play: () => setPlaying(true),
      pause: () => setPlaying(false),
      timeupdate: () => setElapsed(audio.currentTime),
      loadedmetadata: () => setDuration(audio.duration),
      error: () => { setPlaying(false); setFailed(true); },
    };
    for (const [name, handler] of Object.entries(handlers)) audio.addEventListener(name, handler);
    return () => {
      for (const [name, handler] of Object.entries(handlers)) audio.removeEventListener(name, handler);
      if (audio.src) audio.pause();
    };
  }, [audio]);

  const toggle = useCallback((next: PreviewTrack) => {
    if (track?.id === next.id && playing) { audio.pause(); return; }
    if (track?.id !== next.id || failed) {
      setTrack(next); setFailed(false); setElapsed(0); setDuration(0);
      audio.src = `/api/audio/${encodeURIComponent(next.id)}`;
    }
    // Switching tracks rejects the previous play(); real failures arrive as `error`.
    audio.play().catch(() => {});
  }, [audio, track, playing, failed]);

  const seek = useCallback((fraction: number) => {
    if (Number.isFinite(audio.duration)) audio.currentTime = fraction * audio.duration;
  }, [audio]);

  const stop = useCallback(() => {
    if (audio.src) audio.pause();
    setTrack(null);
  }, [audio]);

  return { track, playing, failed, elapsed, duration, toggle, seek, stop };
}
