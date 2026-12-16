# Direct TIDAL export

Open a generated playlist in MixArc and choose **TIDAL** in its export controls.
Connect your account, name the new playlist, and preview the current edited order.
Open **Choose TIDAL version** on an ambiguous track to compare the candidates
with the local album and runtime. Choose an edition to include it at that position.
Unchosen versions, missing tracks, and unavailable lookups are excluded. Choices
apply to the current preview. **Create on TIDAL** confirms the list in the order
shown. The new playlist is unlisted. Anyone with its link may be able to open it.

## Developer app setup

1. Create a TIDAL developer app for MixArc. Register the exact callback
   `http://127.0.0.1:8770/api/export/tidal/callback` for the default local launcher.
   To use a different loopback host or port, register that full callback and set
   `MIXARC_TIDAL_REDIRECT_URI` to it. Open MixArc at that same host and port.
2. Set `MIXARC_TIDAL_CLIENT_ID` and `MIXARC_TIDAL_CLIENT_SECRET` in the environment
   of the MixArc server. Set `MIXARC_TIDAL_COUNTRY_CODE` to the TIDAL account's
   two-letter catalogue country if it differs from the default `US`.
3. Restart MixArc from the configured environment. In this checkout, run
   `py tools/serve_web.py`. Generate or reopen a playlist and open the TIDAL dialog.

MixArc requests `playlists.write` on the user grant, uses PKCE for authorization,
and uses an app-only grant for catalogue searches. Playlist item and visibility
reads for reconciliation use the user grant and require no extra read scope.
The user token response must supply the TIDAL user ID for account binding. On
Windows, MixArc remembers each connected browser for seven days, including across
restarts. Connect once after upgrading to save the connection. MixArc uses Windows
Data Protection to encrypt the refresh token for the Windows account running the
app. The encrypted grant is stored in `data/tidal_connections.db` in the MixArc
home. A browser with its original MixArc cookie can renew its own TIDAL session.
Other browsers connect separately. TIDAL revocation or cookie expiry requires
signing in again. Other platforms keep grants in server memory for the current run.

## Export from a phone

1. Set up password-protected phone access to MixArc with `MIXARC_LAN_ADDRESS`
   and `MIXARC_LAN_PASSWORD`.
2. Register the phone address's callback as a second redirect URI in the same
   TIDAL app. For example, use `http://192.168.1.120:8770/api/export/tidal/callback`
   when that is the PC's private address. Set `MIXARC_TIDAL_LAN_REDIRECT_URI`
   to that exact URI and relaunch MixArc.
3. Open MixArc on the phone using the same address and port, then choose
   **TIDAL → Connect TIDAL** in a playlist. Sign in from the phone once to
   authorize that browser. Review the match preview before creating the playlist.

[TIDAL authorization guide](https://developer.tidal.com/documentation/api-sdk/api-sdk-authorization) ·
[TIDAL Web API contract](https://github.com/tidal-music/tidal-sdk-web/blob/main/packages/api/bin/tidal-api-oas.json) ·
[TIDAL SDK token schema](https://github.com/tidal-music/tidal-sdk-web/blob/main/packages/auth/src/types.ts#L49) ·
[TIDAL design guidelines](https://developer.tidal.com/documentation/guidelines/guidelines-design-guidelines-3_0) ·
[Official TIDAL logo source](https://tidal.com/press)

## Partial results and recovery

The export result accounts for every preview row. A provider failure can leave a
partially filled playlist. Use the link to inspect it and choose **Resume export**
when MixArc offers that action. The export dialog opens on the current playlist.
To return to a pending export, open **Previous exports to review** in the same
browser tab and reconnect the original TIDAL account if prompted. MixArc reuses saved mutation
keys and compares ordered remote items before resuming outside the replay period.
If creation is uncertain and MixArc has no playlist link, check TIDAL for a playlist
with the confirmed name before starting another export.

Confirmed export receipts are kept in `data/tidal_exports.db` in the MixArc home.
Receipts are available for seven days after their last write to the journal.
MixArc reads local track metadata from the library database in read-only mode and
sends catalogue searches using title and artist. Audio files and local paths are
outside the TIDAL request. Generation, M3U8, and Plex work independently of TIDAL.

## How tracks are matched

The preview compares each track with TIDAL's first page of results. If none
matches, it searches once more with the plain song title and the first credited
artist. Searches are paced across the playlist. The rules are in
`src/playlist_web/tidal_match.py`:

- **Title** must be the same words. Case, accents, punctuation, `feat.` credits and
  a dropped g (Gettin' / Getting) are ignored. There is no fuzzy title matching.
- **Version** labels such as live, alternate take, mix, edit or instrumental must
  agree. Remaster, reissue, bonus track and edition labels are ignored.
- **Artist** must be the same names. Order, a leading "The" and suffixes such as Trio
  or Quintet are ignored. If one side lists only some of the names, the release and
  the runtime must both agree.
- **Release or runtime** must support the match. On the same release the runtime can
  differ by 8 seconds. On another release, such as a box set or compilation, it can
  differ by 3.5 seconds. A live or remix album never stands in for a studio one, or
  for a different live or remix album unless both titles name the same venue, date or
  remixer.

When TIDAL lists the recording several times, MixArc takes the closest release, then
the closest runtime, and prefers an explicit listing over a clean one. Anything else
with the same title and artist is offered as **Review match** or **Choose TIDAL
version**, closest runtime first. A differently spelled artist credit is offered the
same way if the runtime is close.

A search result that arrives without its full credits is skipped. The lookup is marked
unavailable only if no complete result shares the title. If TIDAL requests a longer
pause, refresh the preview after the rate limit clears.

## Controlled verification

Run the transport, match, and web API checks from the MixArc checkout:

```powershell
cd C:\Users\Dylan\Desktop\PLAYLIST_GENERATOR_V3
py -m pytest -q tests/unit/test_tidal_client.py tests/unit/test_tidal_match.py tests/integration/test_web_tidal_export.py
```

The controlled catalogue includes alternate recordings and unavailable lookups.
For a real match check, connect an authorized developer app and generate a playlist
with studio, live, remastered, and same-title candidates. Compare the ordered local
rows with the proposed TIDAL recordings in the preview. Previewing performs reads.
Only confirm after checking the proposed versions and order.
