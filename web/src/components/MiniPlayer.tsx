import { useEffect, useRef, useState } from "react";
import { usePlayer } from "../contexts/PlayerContext";
import { PlayTime, SeekBar } from "./SeekBar";

export function MiniPlayer() {
  const { current, playing, setPlaying, next, prev } = usePlayer();
  const audioRef = useRef<HTMLAudioElement>(null);
  const [elapsed, setElapsed] = useState(0);
  const [duration, setDuration] = useState(0);

  // Load source when the current track changes.
  useEffect(() => {
    const audio = audioRef.current;
    if (!audio || !current) return;
    audio.src = `/api/audio/${encodeURIComponent(current.rating_key ?? "")}`;
    audio.load();
    if (playing) audio.play().catch(() => setPlaying(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [current?.rating_key]);

  // React to play/pause state changes.
  useEffect(() => {
    const audio = audioRef.current;
    if (!audio || !current) return;
    if (playing) audio.play().catch(() => setPlaying(false));
    else audio.pause();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing]);

  if (!current) return null;

  return (
    <div
      data-testid="mini-player"
      className="flex min-w-0 shrink-0 items-center gap-2 border-t border-border bg-panel px-3 py-1 lg:fixed lg:bottom-4 lg:right-4 lg:z-50 lg:min-w-[300px] lg:gap-3 lg:rounded-lg lg:border lg:border-accent lg:px-4 lg:py-2 lg:shadow-2xl"
    >
      <audio
        ref={audioRef}
        onTimeUpdate={(e) => setElapsed(e.currentTarget.currentTime)}
        onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
        onEnded={next}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
      />
      <button
        onClick={prev}
        className="text-faint hover:text-text text-sm inline-flex items-center justify-center pointer-coarse:min-w-11 pointer-coarse:min-h-11"
        title="Previous"
      >
        ⏮
      </button>
      <button
        onClick={() => setPlaying(!playing)}
        className="bg-accent text-bg font-bold text-sm px-2 py-1 rounded inline-flex items-center justify-center pointer-coarse:min-w-11 pointer-coarse:min-h-11"
        title={playing ? "Pause" : "Play"}
      >
        {playing ? "❚❚" : "▶"}
      </button>
      <button
        onClick={next}
        className="text-faint hover:text-text text-sm inline-flex items-center justify-center pointer-coarse:min-w-11 pointer-coarse:min-h-11"
        title="Next"
      >
        ⏭
      </button>
      <div className="flex-1 min-w-0">
        <div className="text-text text-2xs truncate">{current.title} — {current.artist}</div>
        <SeekBar
          testId="seek-bar"
          elapsed={elapsed}
          duration={duration}
          onSeek={(fraction) => { if (audioRef.current) audioRef.current.currentTime = fraction * duration; }}
        />
      </div>
      <PlayTime elapsed={elapsed} duration={duration} />
    </div>
  );
}
