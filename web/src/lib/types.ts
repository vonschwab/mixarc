export type Mode = "artist" | "genre" | "seeds" | "history";

export type RangeDial = "home" | "close" | "open" | "wander";
export type FlowDial = "normal" | "smooth";
export type PaceDial = "locked_in" | "natural" | "free";

// GET /api/setup/status shape (Task 4/5). Shared here (rather than kept local
// to SetupPage) so lib/api.ts can wrap the endpoint like every other call.
export interface SetupStatus {
  state: "needs_setup" | "needs_analyze" | "ready";
  config_path: string;
  config_exists: boolean;
  music_directory: string | null;
  db_path: string | null;
  track_count: number | null;
  detail: string;
  checks?: CheckResult[];
}

// Result of a single setup-wizard check (env/DB/service probe).
export interface CheckResult {
  id: string;
  status: "pass" | "warn" | "fail";
  summary: string;
  fix_hint: string | null;
}

// GET /api/setup/browse — one entry in a directory listing.
export interface BrowseEntry {
  name: string;
  path: string;
  audio_count: number;
}

// GET /api/setup/browse response.
export interface BrowseResponse {
  path: string;
  parent: string | null;
  entries: BrowseEntry[];
  is_music_dir: boolean;
}

// POST /api/setup/config body — the wizard's accumulated draft.
export interface SetupConfigDraft {
  music_directory: string;
  lastfm?: { api_key: string; username: string };
  discogs?: { token: string };
  plex?: Record<string, unknown>;
  ai_genre_provider?: string;
  reconfigure?: boolean;
}

export interface GenerateRequestBody {
  mode: Mode;
  radio_channel_id?: string;
  tracks: number;
  artist?: string;
  // Multi-artist blend: when set (2+ entries), `artist` is index 0. Sent only
  // when the user has added at least one extra artist chip — omitted entirely
  // for a plain single-artist request so the wire payload is unchanged.
  artists?: string[];
  genre?: string;
  genre_strategy?: "character" | "related";
  seed_tracks?: string[];
  seed_track_ids?: string[];
  range_dial?: RangeDial;
  flow_dial?: FlowDial;
  pace_dial?: PaceDial;
  include_collaborations?: boolean;
  popular_seeds_mode?: "off" | "on" | "fire";
  popularity_mode?: "off" | "on" | "oops";
  seed_epoch?: number;
  exclude_seed_tracks_from_recency?: boolean;
  recency_enabled?: boolean;
  instrumental?: boolean;
  exclude_live?: boolean;
  recency_days?: number;
  recency_plays_threshold?: number;
  artist_spacing?: string;
  artist_diversity_mode?: string;
  artist_presence?: string;
  steering_tags?: string[];
  // Seeds mode only: seed track id -> 0 (opens the playlist) or -1 (closes it).
  // Omitted when no seed is locked.
  seed_positions?: SeedPositions;
}

export type SeedPositions = Record<string, 0 | -1>;

export interface SeedTrack {
  track_id: string;
  title: string;
  artist: string;
  album: string;
  genres: string[];
  duration_ms: number;
  file_path: string;
}

export interface TrackOut {
  position: number;
  rating_key?: string;
  artist: string;
  artist_key?: string | null;
  title: string;
  album: string;
  duration_ms: number;
  file_path: string;
  sonic_similarity?: number | null;
  genre_similarity?: number | null;
  transition_score?: number | null;
  popularity_rank?: number | null;
  /** Undefined on playlists saved before tracks carried a tempo. */
  bpm?: number | null;
  /** Library-wide z-score. Absent or null: not known (older playlist, or no reading). */
  energy?: number | null;
  /** Whether the generator placed this track as a seed. Absent or null: not recorded. */
  is_seed?: boolean | null;
  genres: string[];
}

export interface MetricsOut {
  mean_transition?: number | null;
  min_transition?: number | null;
  p10_transition?: number | null;
  p90_transition?: number | null;
  distinct_artists?: number | null;
}

export interface RelaxationEntry {
  segment_index?: number;
  bridge: string;
  relaxed: string[];
  severity: string;
}

export interface Receipt {
  range: { pool: number | null; considered: number | null };
  flow: { worst: number | null; mean: number | null };
  pace: { bpm_mean: number | null; bpm_std: number | null; n: number | null; total: number | null };
  notes: string[];
}

export interface PlaylistOut {
  job_id?: string;
  name: string;
  track_count: number;
  tracks: TrackOut[];
  metrics: MetricsOut;
  relaxations?: RelaxationEntry[];
  receipt?: Receipt | null;
  history_status?: { source: string; complete: boolean; stale: boolean } | null;
  radio_channel?: RadioChannel | null;
  /** The Radio channel's programming rules as applied to this candidate. A report
   *  only: generating never writes channel history. */
  radio_programming?: RadioProgramming | null;
  /** Hard-invariant breaches (artist gap, per-artist cap). Distinct from
   *  `relaxations`: a relaxation is the generator bending a guideline on
   *  purpose; `degraded` means a stated guarantee was broken. */
  warnings?: string[];
  degraded?: boolean;
  /** Tracks were replaced, so this differs from the playlist as first generated. */
  edited?: boolean;
}

export interface SavedPlaylistResult {
  job_id: string;
  edited: boolean;
  replacement_count: number;
  updated_at: number;
}

export interface JobOut {
  job_id: string;
  status: "pending" | "running" | "success" | "failed" | "cancelled";
  stage: string;
  error?: string | null;
  playlist?: PlaylistOut | null;
  playlist_summary?: Pick<PlaylistOut, "name" | "track_count" | "metrics" | "edited"> | null;
  tool_result?: Record<string, unknown> | null;
  created_at?: number | null;
  request_params?: Record<string, unknown> | null;
}

export interface WsEvent {
  type: "log" | "progress" | "result" | "error" | "done";
  job_id?: string;
  [k: string]: unknown;
}

export interface CandidateOut {
  track_id: string;
  title: string;
  artist: string;
  artist_key?: string | null;
  album: string;
  genres: string[];
  fit_score: number;
  incoming_transition?: number | null;
  outgoing_transition?: number | null;
  bpm?: number | null;
  /** Library-wide z-score. Absent or null: not known. */
  energy?: number | null;
  // Identity the exporters resolve on — must be stamped onto the replaced track,
  // or Plex/M3U export keeps the old track's file_path.
  file_path: string;
  duration_ms: number;
}

export interface ReplaceSuggestionsResponse {
  position: number;
  candidates: CandidateOut[];
}

export interface BlacklistRequest {
  track_ids?: string[];
  scope?: "album" | "artist";
  value?: string;
  artist?: string;
  enabled?: boolean;
}

export interface EditGenresRequest {
  artist: string;
  album: string;
  genres: string[];
  // What the dialog displayed when opened (graph authority). The backend
  // diffs `genres` against this to compute the add/remove override.
  base_genres: string[];
}

export interface CanonicalGenre {
  genre_id: string;
  name: string;
}

export interface EditGenresResponse {
  ok: boolean;
  resolved: string[];
  unknown: string[];
  added: string[];
  removed: string[];
  no_change: boolean;
}

export interface PlexExportRequest {
  title: string;
  tracks: TrackOut[];
}

export interface PlexExportResponse {
  ok: boolean;
  playlist_key: string;
  // The fields below are absent when an older server (one that has not been
  // restarted since the front end was updated) answers with only ok + playlist_key.
  matched?: number;
  total?: number;
  /** Tracks Plex could not match; they are missing from the exported playlist. */
  unmatched?: { artist: string; title: string }[];
  /** True when an existing playlist of the same name was replaced. */
  replaced?: boolean;
  warnings?: string[];
}

export interface TidalConnection {
  configured: boolean;
  connected: boolean;
  message?: string | null;
}

/** Per-channel programming rules. Each one is independent of the others and of
 *  the personal Last.fm freshness filter. */
export interface RadioRules {
  artist_rotation_enabled: boolean;
  /** Artists of the previous N finalized episodes sit out the next one. */
  artist_cooldown_episodes: number;
  track_cooldown_enabled: boolean;
  track_cooldown_days: number;
  /** A seed you pick yourself may break a rule, with a warning. */
  allow_seed_overrides: boolean;
}

export interface RadioChannel {
  id: string;
  name: string;
  rules?: RadioRules;
}

export interface RadioEpisode {
  id: string;
  title: string;
  aired_on: string | null;
  created_on?: string;
  status: "draft" | "aired" | "pending";
  track_count: number;
  url: string | null;
  has_playlist?: boolean;
  /** Place among the channel's finalized episodes, by air date. Null until finalized. */
  number?: number | null;
  finalized_at?: string | null;
  duration_ms?: number | null;
}

export interface RadioEpisodeRef {
  id: string;
  number: number | null;
  title: string;
  aired_on: string;
}

export interface RadioEpisodeDetail extends RadioEpisodeRef {
  tracks: {
    position: number;
    track_id: string | null;
    artist: string;
    title: string;
    album: string;
    duration_ms: number;
    seed: boolean;
    overrides: string[];
  }[];
}

export type RadioRuleKind = "artist_rotation" | "track_cooldown";

export interface RadioSeedConflict {
  kind: RadioRuleKind;
  /** Null when the conflict is a seed artist (artist mode) and not one track. */
  track_id: string | null;
  artist: string;
  title: string;
  episode: RadioEpisodeRef;
  overridden: boolean;
  message: string;
}

export interface RadioReviewItem {
  kind: RadioRuleKind;
  track_id: string | null;
  position: number;
  message: string;
}

export interface RadioProgramming {
  channel_id: string;
  channel_name: string;
  /** The episode a playlist generated now would become. */
  episode_number: number;
  rules: RadioRules;
  rotation_episodes: RadioEpisodeRef[];
  artists_excluded: number;
  rotation_tracks_excluded: number;
  cooldown_tracks_excluded: number;
  tracks_excluded: number;
  seed_conflicts: RadioSeedConflict[];
  /** Only on a generated playlist: its seeds and the final-tracklist check. */
  seed_track_ids?: string[];
  review?: { artist_overlap: number; track_overlap: number; overrides: RadioReviewItem[]; violations: RadioReviewItem[] };
}

export interface RadioRequest {
  title: string;
  description: string;
  track_ids: (string | null)[];
  audio_format: "flac" | "mp3";
  upload: boolean;
  unlisted: boolean;
  radio_channel_id?: string;
  seed_track_ids?: string[];
  /** Tracks kept although the channel's rotation or cooldown would exclude them. */
  override_track_ids?: string[];
  /** Mixcloud tags chosen for the show; the channel name is always added first. */
  tags?: string[];
  /** Cover art staged with api.stageRadioCover. */
  cover_id?: string;
}

/** A genre carried by the show's tracks, with the number of tracks that carry it. */
export interface RadioGenreTag { name: string; count: number }

/** Last changes to a rendered show before it is uploaded. */
export interface RadioUploadOptions { tags?: string[]; cover_id?: string; remove_cover?: boolean }

export interface RadioPreview {
  issues: string[];
  /** Conflicts you explicitly overrode: shown, recorded, not blocking. */
  notices?: string[];
  conflicts?: { kind: RadioRuleKind; track_id: string; position: number; overridden: boolean; message: string }[];
  can_override?: boolean;
  episode_number?: number | null;
  duration_ms: number;
  render_available: boolean;
  upload_available: boolean;
  genre_tags?: RadioGenreTag[];
}

export interface RadioJob {
  id: string;
  status: "rendering" | "ready" | "uploading" | "uploaded" | "failed" | "upload_uncertain";
  title: string;
  unlisted: boolean;
  position: number;
  count: number;
  error: string | null;
  url: string | null;
  duration_ms: number | null;
  has_audio: boolean;
  track_ids: (string | null)[];
  upload_available: boolean;
  archived?: boolean;
  has_playlist?: boolean;
  channel_id?: string | null;
  channel_name?: string | null;
  /** Tags the show is published with (channel name first). */
  tags?: string[];
  cover?: string | null;
  genre_tags?: RadioGenreTag[];
}

export interface TidalPreviewRequest {
  title: string;
  track_ids: (string | null)[];
}

export interface TidalConfirmRequest extends TidalPreviewRequest {
  preview_id: string;
  choices?: { position: number; recording_id: string }[];
}

export interface TidalRecording {
  id: string;
  title: string;
  artist: string;
  album?: string | null;
  version?: string | null;
  duration_ms?: number | null;
}

export interface TidalPreviewRow {
  position: number;
  track_id: string | null;
  title: string;
  artist: string;
  status: "matched" | "ambiguous" | "missing" | "unavailable";
  match?: TidalRecording | null;
  candidates?: TidalRecording[] | null;
  reason?: string | null;
  local_album?: string;
  local_duration_ms?: number | null;
  chosen_by_user?: boolean;
}

export interface TidalPreview {
  preview_id: string;
  title: string;
  visibility: "unlisted";
  can_choose_versions?: boolean;
  rows: TidalPreviewRow[];
}

export interface TidalResultRow extends TidalPreviewRow {
  export_status: "added" | "excluded" | "skipped" | "pending" | "uncertain";
  export_reason?: string | null;
}

export interface TidalExportResult {
  status: "complete" | "partial" | "pending" | "uncertain" | "in_progress";
  playlist_url?: string | null;
  rows: TidalResultRow[];
  message?: string | null;
  can_retry?: boolean;
}

export interface BlacklistEntry {
  scope: "artist" | "album" | "track";
  display_name: string;
  track_id?: string | null;
  artist?: string | null;
  album?: string | null;
}

export interface BlacklistFetchResponse {
  artists: BlacklistEntry[];
  albums: BlacklistEntry[];
  tracks: BlacklistEntry[];
  total: number;
}

export interface LiveAlbumEntry {
  artist: string;
  album: string;
  source?: string;
  marked?: string;
}

export interface LiveAlbumsResponse {
  entries: LiveAlbumEntry[];
}

export interface AnalyzeToolRequest {
  stages?: string[];
  force?: boolean;
  dry_run?: boolean;
}

export interface EnrichToolRequest {
  scope: "all_unenriched" | "artist" | "release";
  artist?: string;
  album?: string;
}

export interface ProposedGenre {
  term: string;
  confidence: number | null;
}

export interface EscalationOut {
  album_id: string;
  artist: string;
  album: string;
  prior_observed_leaf: string[];
  proposed_genres: ProposedGenre[];
  escalate_reason: string;
  dropped_file_tags: string[];
  status: "pending" | "accepted" | "edited" | "rejected";
  decision_genres: string[] | null;
}

export interface EscalationQueueResponse {
  escalations: EscalationOut[];
  pending_albums: number;
  decided_albums: number;
}

export interface EscalationDecisionRequest {
  album_id: string;
  decision: "accept" | "edit" | "reject" | "revert";
  genres?: string[];
}

// ── Taxonomy term adjudication (vocabulary-level review) ──────────────────────
export interface TaxonomyParentEdge {
  target: string;
  edge_type: string;
  weight: number;
  confidence: number;
}

export interface TaxonomyProposal {
  name?: string;
  kind?: string;
  status?: string;
  specificity_score?: number;
  parent_edges?: TaxonomyParentEdge[];
  similar_to?: string[];
  alias_variants?: string[];
  term_kind_confirm?: string;
  rationale?: string;
  facet_type?: string | null;
  canonical_target?: string | null;
  reject_reason?: string; // present on reject verdicts
}

export interface TaxonomyStagedDecision {
  verdict: "add" | "alias" | "reject";
  status?: string; // pending | applied
}

export interface TaxonomyQueueItem {
  term: string;
  raw_term: string;
  album_frequency: number;
  cooccurring_tags: string[];
  examples: string[];
  variants: string[];
  source: string;
  decision: TaxonomyStagedDecision | null;
}

export interface TaxonomyQueueResponse {
  terms: TaxonomyQueueItem[];
  untriaged_terms: number;
  decided_terms: number;
}

export interface TaxonomyVerdict {
  ok: boolean;
  verdict: "add" | "alias" | "reject";
  term: string;
  proposal: TaxonomyProposal;
}

export interface TaxonomyDecisionRequest {
  term: string;
  raw_term?: string;
  verdict: "add" | "alias" | "reject" | "revert";
  proposal?: TaxonomyProposal | null;
  claude?: TaxonomyProposal | null;
  human_edited?: boolean;
}

export interface Page<T> {
  items: T[];
  has_more: boolean;
}

export interface ArtistLinkGroup {
  type: "alias" | "sibling";
  members: string[];
}
export interface ArtistLinksListResponse {
  groups: ArtistLinkGroup[];
}
export interface ArtistLinksSaveRequest {
  groups: ArtistLinkGroup[];
}
export interface ArtistSearchResponse {
  items: string[];
}
