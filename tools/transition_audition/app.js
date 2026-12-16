const element = (id) => document.getElementById(id);
const audio = element("audio");
const seek = element("seek");
const play = element("play");
const replay = element("replay");
const ratings = [...document.querySelectorAll("[data-score]")];
const flagButtons = [...document.querySelectorAll("[data-flag]")];
const scoreLabels = ["", "Jarring", "Rough", "Okay", "Smooth", "Seamless"];
const flagLabels = { silence: "Mostly silence", speech: "Talking or skit" };

let pairs = [];
let scores = {};
let flags = {};
let current = 0;
let pending = false;
let audioRequest;
let audioUrl;
let audioReady = false;

const pairNumber = () => pairs[current].number;
const hasResponse = (number) => Boolean(scores[number] || flags[number]);
const numberLabel = (number) => String(number).padStart(2, "0");
const displayTime = (value) => `${Math.floor(value / 60)}:${String(Math.floor(value % 60)).padStart(2, "0")}`;

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.error || "The listening test is unavailable. Try again.");
  }
  return response;
}

function setStatus(id, message, kind = "") {
  const status = element(id);
  status.textContent = message;
  status.classList.toggle("error", kind === "error");
  status.classList.toggle("saved", kind === "saved");
}

function renderScores() {
  const score = scores[pairNumber()];
  const flag = flags[pairNumber()];
  for (const rating of ratings) {
    rating.setAttribute("aria-pressed", String(Number(rating.dataset.score) === score));
    rating.disabled = pending;
  }
  for (const button of flagButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.flag === flag));
    button.disabled = pending;
  }
  const status = pending ? "Saving…" : flag ? "Flag saved" : score ? "Rating saved" : "Unrated";
  setStatus("save-status", status, !pending && (score || flag) ? "saved" : "");
  let rated = 0;
  let flagged = 0;
  for (const button of element("pair-grid").children) {
    const number = Number(button.dataset.pair);
    const grade = scores[number];
    const issue = flags[number];
    button.classList.toggle("rated", Boolean(grade));
    button.classList.toggle("flagged", Boolean(issue));
    if (grade) rated++;
    if (issue) flagged++;
    const description = issue ? flagLabels[issue] : grade ? `${grade} out of 5` : "unrated";
    button.setAttribute("aria-label", `Transition ${number}, ${description}`);
    if (number === pairNumber()) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
  }
  element("progress-text").textContent = flagged
    ? `${rated} rated, ${flagged} flagged of ${pairs.length}` : `${rated} of ${pairs.length} rated`;
  element("progress").value = rated + flagged;
  element("review").hidden = rated + flagged !== pairs.length;
}

function renderPlayback() {
  const playing = !audio.paused && !audio.ended;
  play.classList.toggle("playing", playing);
  element("play-label").textContent = playing ? "Pause" : "Play transition";
  seek.value = audio.currentTime;
  element("elapsed").textContent = displayTime(audio.currentTime);
  seek.setAttribute("aria-valuetext", `${displayTime(audio.currentTime)} of ${displayTime(Number(seek.max))}`);
}

async function loadAudio(pair) {
  audioRequest?.abort();
  const controller = new AbortController();
  audioRequest = controller;
  audio.pause();
  audio.removeAttribute("src");
  audio.load();
  if (audioUrl) URL.revokeObjectURL(audioUrl);
  audioUrl = undefined;
  audioReady = false;
  play.disabled = replay.disabled = seek.disabled = true;
  seek.max = pair.duration;
  element("outgoing-length").textContent = `Last ${Math.round(pair.seam)} seconds`;
  element("incoming-length").textContent = `First ${Math.round(pair.duration - pair.seam)} seconds`;
  element("duration").textContent = displayTime(Math.round(pair.duration));
  element("handoff-marker").style.left = `${100 * pair.seam / pair.duration}%`;
  renderPlayback();
  element("retry").hidden = true;
  setStatus("audio-status", "Loading audio…");

  try {
    const response = await request(`/api/audio/${pair.number}`, { signal: controller.signal });
    const blob = await response.blob();
    if (controller.signal.aborted) return;
    audioUrl = URL.createObjectURL(blob);
    audio.src = audioUrl;
  } catch (error) {
    if (controller.signal.aborted) return;
    setStatus("audio-status", error.message, "error");
    element("retry").hidden = false;
  }
}

function showPair(index, focus = true) {
  current = index;
  element("summary").hidden = true;
  element("workspace").hidden = false;
  element("pair-number").textContent = `${numberLabel(pairNumber())} / ${numberLabel(pairs.length)}`;
  element("previous").disabled = current === 0;
  element("next").textContent = current + 1 === pairs.length ? "Finish" : "Next transition";
  element("flag-panel").open = Boolean(flags[pairNumber()]);
  renderScores();
  loadAudio(pairs[current]);
  if (focus) element("pair-title").focus();
}

async function saveScore(score) {
  if (pending || scores[pairNumber()] === score || flags[pairNumber()] === score) return;
  const pair = pairNumber();
  pending = true;
  renderScores();
  let failure = "";
  try {
    const response = await request("/api/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pair, score }),
    });
    const saved = await response.json();
    if (typeof saved.score === "number") {
      scores[saved.pair] = saved.score;
      delete flags[saved.pair];
    } else {
      flags[saved.pair] = saved.score;
      delete scores[saved.pair];
    }
  } catch (error) {
    failure = error.message;
  } finally {
    pending = false;
    renderScores();
    if (failure) setStatus("save-status", failure, "error");
  }
}

function showSummary() {
  const missing = pairs.findIndex(({ number }) => !hasResponse(number));
  if (missing !== -1) {
    showPair(missing);
    const instruction = element("flag-panel").hidden ? "Rate this remaining transition." : "Rate or flag this remaining transition.";
    setStatus("save-status", instruction);
    return;
  }
  audio.pause();
  element("workspace").hidden = true;
  element("summary").hidden = false;
  element("summary-scores").replaceChildren(...pairs.map(({ number }) => {
    const row = document.createElement("li");
    const label = document.createElement("span");
    label.textContent = `Transition ${numberLabel(number)}`;
    const grade = document.createElement("strong");
    if (flags[number]) {
      grade.textContent = flagLabels[flags[number]];
      grade.className = "flag-summary";
    } else {
      grade.textContent = scores[number];
      grade.setAttribute("aria-label", `${scores[number]} out of 5, ${scoreLabels[scores[number]]}`);
    }
    row.append(label, grade);
    return row;
  }));
  setStatus("copy-status", "");
  element("copy-fallback").hidden = true;
  element("summary-title").focus();
}

async function startAudio(position) {
  if (!audioReady) return;
  if (position !== undefined) audio.currentTime = position;
  try {
    await audio.play();
    setStatus("audio-status", "");
  } catch (error) {
    if (error.name !== "AbortError") setStatus("audio-status", "Playback could not start. Try Play transition again.", "error");
  }
}

audio.addEventListener("loadedmetadata", () => {
  if (!audioUrl || audio.src !== audioUrl) return;
  audioReady = true;
  play.disabled = replay.disabled = seek.disabled = false;
  setStatus("audio-status", "");
});
audio.addEventListener("error", () => {
  if (!audioUrl || audio.src !== audioUrl) return;
  audioReady = false;
  play.disabled = replay.disabled = seek.disabled = true;
  setStatus("audio-status", "The audio could not be played. Try loading it again.", "error");
  element("retry").hidden = false;
});
for (const event of ["play", "pause", "ended", "timeupdate"]) audio.addEventListener(event, renderPlayback);
play.addEventListener("click", () => {
  if (audio.paused) startAudio(audio.ended ? 0 : undefined);
  else audio.pause();
});
replay.addEventListener("click", () => startAudio(Math.max(0, pairs[current].seam - 4)));
seek.addEventListener("input", () => { if (audioReady) audio.currentTime = Number(seek.value); });
element("retry").addEventListener("click", () => loadAudio(pairs[current]));
element("previous").addEventListener("click", () => showPair(current - 1));
element("next").addEventListener("click", () => current + 1 === pairs.length ? showSummary() : showPair(current + 1));
element("review").addEventListener("click", showSummary);
element("edit").addEventListener("click", () => showPair(current));
for (const rating of ratings) rating.addEventListener("click", () => saveScore(Number(rating.dataset.score)));
for (const button of flagButtons) button.addEventListener("click", () => saveScore(button.dataset.flag));

element("copy").addEventListener("click", async () => {
  const text = pairs.map(({ number }) => flags[number] || scores[number]).join(", ");
  try {
    await navigator.clipboard.writeText(text);
    setStatus("copy-status", "Copied", "saved");
  } catch {
    element("copy-fallback").hidden = false;
    element("copy-text").value = text;
    element("copy-text").select();
  }
});

document.addEventListener("keydown", (event) => {
  if (element("workspace").hidden || event.ctrlKey || event.altKey || event.metaKey || event.repeat) return;
  if (event.target.matches("button, input, textarea") || !/^[1-5]$/.test(event.key)) return;
  saveScore(Number(event.key));
});

async function initialize() {
  try {
    const response = await request("/api/session");
    const session = await response.json();
    ({ pairs, scores } = session);
    flags = session.flags || {};
    element("flag-panel").hidden = !session.flags;
    if (session.round_label) element("round-label").textContent = session.round_label;
    element("progress").max = pairs.length;
    element("pair-grid").replaceChildren(...pairs.map(({ number }, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.pair = number;
      button.textContent = numberLabel(number);
      button.addEventListener("click", () => showPair(index));
      return button;
    }));
    element("startup").hidden = true;
    const firstUnrated = pairs.findIndex(({ number }) => !hasResponse(number));
    if (firstUnrated === -1) showSummary();
    else showPair(firstUnrated, false);
  } catch (error) {
    setStatus("startup", error.message, "error");
  }
}

initialize();
