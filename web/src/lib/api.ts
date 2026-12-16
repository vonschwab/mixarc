import type {
  AnalyzeToolRequest,
  ArtistLinksListResponse,
  ArtistLinksSaveRequest,
  ArtistSearchResponse,
  BlacklistFetchResponse,
  BlacklistRequest,
  BrowseResponse,
  CanonicalGenre,
  CheckResult,
  EditGenresRequest,
  EditGenresResponse,
  EnrichToolRequest,
  GenerateRequestBody,
  JobOut,
  LiveAlbumsResponse,
  Page,
  PlaylistOut,
  PlexExportRequest,
  PlexExportResponse,
  RadioJob,
  RadioChannel,
  RadioEpisode,
  RadioEpisodeDetail,
  RadioPreview,
  RadioProgramming,
  RadioRules,
  RadioRequest,
  RadioUploadOptions,
  EscalationDecisionRequest,
  EscalationQueueResponse,
  ReplaceSuggestionsResponse,
  SavedPlaylistResult,
  SeedTrack,
  SetupConfigDraft,
  SetupStatus,
  TaxonomyDecisionRequest,
  TaxonomyProposal,
  TaxonomyQueueResponse,
  TidalConfirmRequest,
  TidalConnection,
  TidalExportResult,
  TidalPreview,
  TidalPreviewRequest,
} from "./types";

// Thrown by jsonOrThrow on a non-ok response. `status` lets callers branch on
// the HTTP status code (e.g. 409 conflict) instead of substring-matching the
// message text, which couples them to the server's exact wording.
export type ApiError = Error & { status?: number };

// FastAPI sends `detail` as a string for HTTPException but as a list of
// {loc, msg} objects for request-validation (422) errors.
export function formatErrorDetail(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (typeof item === "string") return item;
        const msg = typeof item?.msg === "string" ? item.msg : "";
        const field = Array.isArray(item?.loc)
          ? item.loc.filter((part: unknown) => part !== "body" && part !== "query").join(".")
          : "";
        return field && msg ? `${field}: ${msg}` : msg;
      })
      .filter(Boolean)
      .join("; ");
  }
  if (detail && typeof detail === "object") {
    const { message, msg } = detail as { message?: unknown; msg?: unknown };
    if (typeof message === "string") return message;
    if (typeof msg === "string") return msg;
  }
  return "";
}

async function jsonOrThrow(resp: Response) {
  if (!resp.ok) {
    const body = await resp.json().catch(() => ({}));
    const err: ApiError = new Error(formatErrorDetail(body?.detail) || `HTTP ${resp.status}`);
    err.status = resp.status;
    throw err;
  }
  return resp.json();
}

export const api = {
  async radioChannels(): Promise<{ channels: RadioChannel[] }> {
    return jsonOrThrow(await fetch("/api/export/radio/channels", { cache: "no-store" }));
  },
  async createRadioChannel(name: string): Promise<RadioChannel> {
    return jsonOrThrow(await fetch("/api/export/radio/channels", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }),
    }));
  },
  async radioArchive(channel: string): Promise<{ episodes: RadioEpisode[] }> {
    return jsonOrThrow(await fetch(`/api/export/radio/channels/${encodeURIComponent(channel)}/archive`, { cache: "no-store" }));
  },
  async importRadioEpisode(channel: string, body: { title: string; aired_on: string; tracklist: string }): Promise<{ ok: boolean }> {
    return jsonOrThrow(await fetch(`/api/export/radio/channels/${encodeURIComponent(channel)}/archive`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    }));
  },
  async resolveRadioEpisode(channel: string, id: string, aired: boolean, airedOn?: string): Promise<{ ok: boolean }> {
    return jsonOrThrow(await fetch(`/api/export/radio/channels/${encodeURIComponent(channel)}/archive/${encodeURIComponent(id)}/resolve`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ aired, aired_on: airedOn }),
    }));
  },
  async saveRadioRules(channel: string, rules: RadioRules): Promise<RadioRules> {
    return jsonOrThrow(await fetch(`/api/export/radio/channels/${encodeURIComponent(channel)}/rules`, {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(rules),
    }));
  },
  /** What the channel's history excludes from its next episode. Read-only. */
  async radioProgramming(
    channel: string, body: { seed_track_ids?: string[]; artists?: string[] }, signal?: AbortSignal,
  ): Promise<RadioProgramming> {
    return jsonOrThrow(await fetch(`/api/export/radio/channels/${encodeURIComponent(channel)}/programming`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal,
    }));
  },
  async radioEpisode(channel: string, id: string): Promise<RadioEpisodeDetail> {
    return jsonOrThrow(await fetch(
      `/api/export/radio/channels/${encodeURIComponent(channel)}/archive/${encodeURIComponent(id)}`, { cache: "no-store" }));
  },
  async correctRadioEpisode(channel: string, id: string, airedOn: string): Promise<{ ok: boolean }> {
    return jsonOrThrow(await fetch(`/api/export/radio/channels/${encodeURIComponent(channel)}/archive/${encodeURIComponent(id)}`, {
      method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ aired_on: airedOn }),
    }));
  },
  async removeRadioEpisode(channel: string, id: string): Promise<{ ok: boolean }> {
    return jsonOrThrow(await fetch(
      `/api/export/radio/channels/${encodeURIComponent(channel)}/archive/${encodeURIComponent(id)}`, { method: "DELETE" }));
  },
  async archiveRadioJob(id: string, airedOn: string): Promise<RadioJob> {
    return jsonOrThrow(await fetch(`/api/export/radio/jobs/${encodeURIComponent(id)}/archive`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ aired_on: airedOn }),
    }));
  },
  async previewRadio(body: RadioRequest, signal: AbortSignal): Promise<RadioPreview> {
    return jsonOrThrow(await fetch("/api/export/radio/preview", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal,
    }));
  },
  async startRadio(body: RadioRequest): Promise<RadioJob> {
    return jsonOrThrow(await fetch("/api/export/radio/jobs", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    }));
  },
  async radioJob(id: string): Promise<RadioJob> {
    return jsonOrThrow(await fetch(`/api/export/radio/jobs/${encodeURIComponent(id)}`, { cache: "no-store" }));
  },
  async uploadRadio(id: string, options?: RadioUploadOptions): Promise<RadioJob> {
    return jsonOrThrow(await fetch(`/api/export/radio/jobs/${encodeURIComponent(id)}/upload`, options
      ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(options) }
      : { method: "POST" }));
  },
  /** Hand MixArc a cover image to hold until the show is rendered or uploaded. */
  async stageRadioCover(file: File): Promise<{ id: string; format: "jpg" | "png" }> {
    return jsonOrThrow(await fetch("/api/export/radio/cover", {
      method: "PUT", headers: { "Content-Type": file.type || "application/octet-stream" }, body: file,
    }));
  },
  async restartMixarc(): Promise<{ instance_id: string }> {
    return jsonOrThrow(await fetch("/api/system/restart", { method: "POST" }));
  },
  async quitMixarc(): Promise<{ instance_id: string }> {
    return jsonOrThrow(await fetch("/api/system/quit", { method: "POST" }));
  },
  async mixarcInstance(signal: AbortSignal): Promise<{ instance_id: string }> {
    return jsonOrThrow(await fetch("/api/system/restart", { cache: "no-store", signal }));
  },
  async tidalStatus(): Promise<TidalConnection> {
    return jsonOrThrow(await fetch("/api/export/tidal/status"));
  },
  async connectTidal(): Promise<{ authorization_url: string }> {
    return jsonOrThrow(await fetch("/api/export/tidal/connect", { method: "POST" }));
  },
  async previewTidal(body: TidalPreviewRequest): Promise<TidalPreview> {
    return jsonOrThrow(await fetch("/api/export/tidal/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }));
  },
  async confirmTidal(body: TidalConfirmRequest): Promise<TidalExportResult> {
    return jsonOrThrow(await fetch("/api/export/tidal/confirm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }));
  },
  async getSetupStatus(): Promise<SetupStatus> {
    return jsonOrThrow(await fetch("/api/setup/status"));
  },
  async generate(body: GenerateRequestBody): Promise<{ job_id: string }> {
    return jsonOrThrow(await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }));
  },
  async job(id: string): Promise<JobOut> {
    return jsonOrThrow(await fetch(`/api/jobs/${encodeURIComponent(id)}`));
  },
  async jobLogs(id: string): Promise<{ logs: string[] }> {
    return jsonOrThrow(await fetch(`/api/jobs/${id}/logs`));
  },
  async jobs(): Promise<JobOut[]> {
    return jsonOrThrow(await fetch("/api/jobs?summary=true"));
  },
  async clearJobs(): Promise<{ cleared: number; kept_edited: number }> {
    return jsonOrThrow(await fetch("/api/jobs", { method: "DELETE" }));
  },
  /** Remove one finished job (an edited playlist too). 409 while it is still running. */
  async deleteJob(id: string): Promise<{ deleted: string }> {
    return jsonOrThrow(await fetch(`/api/jobs/${encodeURIComponent(id)}`, { method: "DELETE" }));
  },
  /** Save the displayed playlist as this job's current version. 404 for a job the server no longer has. */
  async savePlaylist(id: string, playlist: PlaylistOut): Promise<SavedPlaylistResult> {
    return jsonOrThrow(await fetch(`/api/jobs/${encodeURIComponent(id)}/playlist`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(playlist),
    }));
  },
  async autocomplete(q: string, offset = 0, limit = 30): Promise<Page<string>> {
    const params = new URLSearchParams({ q, offset: String(offset), limit: String(limit) });
    return jsonOrThrow(await fetch(`/api/autocomplete?${params}`));
  },
  async searchTracks(q: string, offset = 0, limit = 25): Promise<Page<SeedTrack>> {
    const params = new URLSearchParams({ q, offset: String(offset), limit: String(limit) });
    return jsonOrThrow(await fetch(`/api/tracks/search?${params}`));
  },
  async trackGenres(trackIds: string[]): Promise<Record<string, string[]>> {
    return jsonOrThrow(await fetch("/api/tracks/genres", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ track_ids: trackIds }),
    }));
  },
  async replaceSuggestions(
    jobId: string, position: number, topK = 10, playlistTrackIds?: string[],
  ): Promise<ReplaceSuggestionsResponse> {
    return jsonOrThrow(await fetch("/api/replace_suggestions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job_id: jobId, position, top_k: topK, playlist_track_ids: playlistTrackIds }),
    }));
  },
  async blacklist(req: BlacklistRequest): Promise<{ ok: boolean; updated?: number }> {
    return jsonOrThrow(await fetch("/api/blacklist", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    }));
  },
  async getBlacklist(): Promise<BlacklistFetchResponse> {
    return jsonOrThrow(await fetch("/api/blacklist"));
  },
  async liveAlbums(): Promise<LiveAlbumsResponse> {
    return jsonOrThrow(await fetch("/api/live-albums"));
  },
  async setLiveAlbum(req: { artist: string; album: string; enabled: boolean }): Promise<{ ok: boolean }> {
    return jsonOrThrow(await fetch("/api/live-albums", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    }));
  },
  async blacklistArtist(artist: string): Promise<{ ok: boolean }> {
    return jsonOrThrow(await fetch("/api/blacklist/artist", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ artist }),
    }));
  },
  async cancelJob(jobId: string): Promise<{ ok: boolean }> {
    return jsonOrThrow(await fetch(`/api/jobs/${jobId}/cancel`, { method: "POST" }));
  },
  async editGenres(req: EditGenresRequest): Promise<EditGenresResponse> {
    return jsonOrThrow(await fetch("/api/edit_genres", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    }));
  },
  async genresSearch(q: string, limit = 20): Promise<{ items: CanonicalGenre[] }> {
    const params = new URLSearchParams({ q, limit: String(limit) });
    return jsonOrThrow(await fetch(`/api/genres/search?${params}`));
  },
  async albumGenres(artist: string, album: string): Promise<{ genres: string[] }> {
    const params = new URLSearchParams({ artist, album });
    return jsonOrThrow(await fetch(`/api/genres/for_album?${params}`));
  },
  async artistGenres(artist: string): Promise<{ genres: { name: string; release_count: number; confidence: number }[] }> {
    const params = new URLSearchParams({ artist });
    return jsonOrThrow(await fetch(`/api/genres/for_artist?${params}`));
  },
  /** Published genres across the staged seed tracks, most common first. */
  async seedGenres(trackIds: string[]): Promise<{ genres: { name: string; count: number }[] }> {
    return jsonOrThrow(await fetch("/api/genres/for_tracks", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ track_ids: trackIds }),
    }));
  },
  async refreshGenreArtifact(): Promise<{ job_id: string }> {
    return jsonOrThrow(await fetch("/api/refresh_genre_artifact", { method: "POST" }));
  },
  async exportPlex(req: PlexExportRequest): Promise<PlexExportResponse> {
    return jsonOrThrow(await fetch("/api/export/plex", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    }));
  },
  async analyzeLibrary(req: AnalyzeToolRequest): Promise<{ job_id: string }> {
    return jsonOrThrow(await fetch("/api/tools/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    }));
  },
  async enrich(req: EnrichToolRequest): Promise<{ job_id: string }> {
    return jsonOrThrow(await fetch("/api/tools/enrich", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    }));
  },
  async reviewQueue(search = "", limit = 50, offset = 0): Promise<EscalationQueueResponse> {
    const params = new URLSearchParams({ search, limit: String(limit), offset: String(offset) });
    return jsonOrThrow(await fetch(`/api/review/queue?${params}`));
  },
  async reviewCompleted(search = "", limit = 50, offset = 0): Promise<EscalationQueueResponse> {
    const params = new URLSearchParams({ search, limit: String(limit), offset: String(offset) });
    return jsonOrThrow(await fetch(`/api/review/completed?${params}`));
  },
  async reviewDecision(req: EscalationDecisionRequest): Promise<{ ok: boolean; status: string }> {
    return jsonOrThrow(await fetch("/api/review/decision", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    }));
  },
  async reviewPublish(): Promise<{ job_id: string }> {
    return jsonOrThrow(await fetch("/api/review/publish", { method: "POST" }));
  },
  async taxonomyQueue(search = "", limit = 50, offset = 0): Promise<TaxonomyQueueResponse> {
    const params = new URLSearchParams({ search, limit: String(limit), offset: String(offset) });
    return jsonOrThrow(await fetch(`/api/taxonomy/queue?${params}`));
  },
  async taxonomyCompleted(search = "", limit = 50, offset = 0): Promise<TaxonomyQueueResponse> {
    const params = new URLSearchParams({ search, limit: String(limit), offset: String(offset) });
    return jsonOrThrow(await fetch(`/api/taxonomy/completed?${params}`));
  },
  async taxonomyAdjudicate(term: string): Promise<{ job_id: string }> {
    // Tracked job — poll api.job(job_id) for the verdict in tool_result.
    return jsonOrThrow(await fetch("/api/taxonomy/adjudicate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ term }),
    }));
  },
  async taxonomyDecision(req: TaxonomyDecisionRequest): Promise<{ ok: boolean; status: string }> {
    return jsonOrThrow(await fetch("/api/taxonomy/decision", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    }));
  },
  async taxonomyValidate(proposal: TaxonomyProposal): Promise<{ ok: boolean; errors: string[] }> {
    return jsonOrThrow(await fetch("/api/taxonomy/validate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ proposal }),
    }));
  },
  async taxonomyApply(): Promise<{ job_id: string }> {
    return jsonOrThrow(await fetch("/api/taxonomy/apply", { method: "POST" }));
  },
  async artistLinksList(): Promise<ArtistLinksListResponse> {
    return jsonOrThrow(await fetch("/api/artists/links"));
  },
  async artistLinksSave(req: ArtistLinksSaveRequest): Promise<{ ok: boolean; count: number }> {
    return jsonOrThrow(await fetch("/api/artists/links/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    }));
  },
  async artistsSearch(q: string, limit = 20): Promise<ArtistSearchResponse> {
    const params = new URLSearchParams({ q, limit: String(limit) });
    return jsonOrThrow(await fetch(`/api/artists/search?${params}`));
  },
  async browseDir(path?: string): Promise<BrowseResponse> {
    const q = path ? `?path=${encodeURIComponent(path)}` : "";
    return jsonOrThrow(await fetch(`/api/setup/browse${q}`));
  },
  async testService(service: string, config: object): Promise<CheckResult> {
    return jsonOrThrow(await fetch(`/api/setup/test/${service}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ config }),
    }));
  },
  async writeConfig(draft: SetupConfigDraft): Promise<{ ok: boolean; config_path: string }> {
    return jsonOrThrow(await fetch(`/api/setup/config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(draft),
    }));
  },
};
