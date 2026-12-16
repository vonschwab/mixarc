import type { PlaylistOut } from "./types";

export function localDateStamp(date = new Date()): string {
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${date.getFullYear()}-${month}-${day}`;
}

/**
 * Default playlist name shared by the M3U8, Plex and TIDAL exports:
 * "<first track artist> — <YYYY-MM-DD>" (em-dash, matching Plex), dated by the local day.
 * Falls back to "Playlist" when there is no playlist or it has no tracks.
 */
export function defaultPlaylistName(playlist: PlaylistOut | null): string {
  const date = localDateStamp();
  const artist = playlist?.tracks[0]?.artist ?? "Playlist";
  return `${artist} — ${date}`;
}

/**
 * Default show title for a Radio export. A playlist generated for a channel is that
 * channel's next episode ("Bummer Camp — Episode 002"); without the episode number
 * it is the channel and the date. A playlist with no channel keeps the shared default.
 */
export function defaultRadioShowName(playlist: PlaylistOut | null): string {
  const channel = playlist?.radio_channel?.name;
  if (!channel) return defaultPlaylistName(playlist);
  const episode = playlist?.radio_programming?.episode_number;
  return episode ? `${channel} — Episode ${String(episode).padStart(3, "0")}` : `${channel} — ${localDateStamp()}`;
}
