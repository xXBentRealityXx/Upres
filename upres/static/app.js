import { HdrView, prepare as prepareHdr } from "./hdr.js";

const $ = (id) => document.getElementById(id);
const form = $("settings");
const canvas = $("canvas");
const stage = $("stage");
const ctx = canvas.getContext("2d");

let app;            // what the server can do
let media = null;   // the open video
let defaultFolder = "";
let edits = null;   // what is cut, cropped and turned in the open video, see newEdits
let common = {};    // the settings for all parts that have none of their own
let preview = null; // id of the preview being computed
let shown = null;   // { before, after, stacked, hdr, layers, width, height } currently on the canvas
let holding = false;
let filmed = null;  // a filmed screen: { corners: [[x, y], ...], time, width, height }
let cornering = false; // whether its corners are being placed
let cropping = false;  // whether the crop is being placed
const view = { divider: 0.5, zoom: "fit", x: 0, y: 0 };

// Set when running inside Upres.exe, which supplies Windows' own dialogs and the paths of dropped files.
const program = window.chrome?.webview;

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST", headers: { "X-Upres": "1", "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  let response;
  try {
    response = await fetch("/api/" + path, options);
  } catch {
    throw new Error(program ? "Upres stopped working. Close it and start it again." : "Upres is not running. Start it again, then reload this page.");
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

function notify(message) {
  $("notice-text").textContent = message;
  $("notice").hidden = !message;
}
const attempt = (work) => async (...args) => {
  try { await work(...args); } catch (e) { notify(e.message); }
};
$("notice-close").onclick = () => notify("");

function busy(text) {
  $("busy").hidden = !text;
  $("busy-text").textContent = text || "";
}

// --- Settings -----------------------------------------------------------------

for (const box of document.querySelectorAll("[data-slider]")) {
  const { slider: name, label, low, high } = box.dataset;
  const both = "both" in box.dataset;
  box.className = both ? "slider both" : "slider";
  box.innerHTML = `<label for="s-${name}">${label}</label><output for="s-${name}"></output>
    <input type="range" id="s-${name}" name="${name}" min="${both ? -100 : 0}" max="100" step="5">` +
    (low ? `<span class="ends"><span>${low}</span><span>${high}</span></span>` : "");
}

const matching = { pictures: 0, more: false, trailer: false };   // how many good pictures were matched, and whether the next one adds to them
const colorNames = [...document.querySelectorAll("#color [data-slider]")].map((box) => box.dataset.slider).filter((name) => name !== "match_strength");

const standardOnly = [...colorNames, "faces", "banding", "screen_color", "match", "edges"]; // not available for HDR video

// --- Basic and advanced view ---

const basic = () => document.body.classList.contains("basic");
const names = { match: "Matched colors" };   // what each setting is called
for (const el of form.elements) {
  if (!el.name || el.type === "hidden") continue;
  names[el.name] = (el.closest("[data-slider]")?.dataset.label ?? el.closest("label").querySelector("span")?.textContent ?? el.closest("label").textContent).trim();
}
const folding = new Map();                   // sections that can be folded, with the place for their summary
let unfolded = ["screen", "enhance", "cleanup", "color", "output"];
try { unfolded = JSON.parse(localStorage.getItem("upres.unfolded")) ?? unfolded; } catch { /* use the usual ones */ }

function fold(section, folded) {
  section.classList.toggle("folded", folded);
  section.querySelector(".fold").setAttribute("aria-expanded", !folded);
}
for (const section of form.querySelectorAll("fieldset[data-fold]")) {
  const legend = section.querySelector("legend"), title = legend.firstChild, summary = document.createElement("small");
  const button = Object.assign(document.createElement("button"), { type: "button", className: "fold", textContent: title.textContent.trim() });
  button.append(summary);
  title.replaceWith(button);
  folding.set(section, summary);
  fold(section, !unfolded.includes(section.id));
  button.onclick = () => {
    if (basic() || (section.id === "screen" && !filmed)) return;
    fold(section, !section.classList.contains("folded"));
    refreshSettings();
    localStorage.setItem("upres.unfolded", JSON.stringify([...folding.keys()].filter((s) => !s.classList.contains("folded")).map((s) => s.id)));
  };
}

function useView(name) {
  document.body.classList.toggle("basic", name === "basic");
  for (const button of form.querySelectorAll(".fold")) button.tabIndex = name === "basic" ? -1 : 0;   // nothing folds there
  for (const id of ["basic", "advanced"]) $("view-" + id).setAttribute("aria-pressed", id === name);
}
for (const name of ["basic", "advanced"]) $("view-" + name).onclick = () => {
  localStorage.setItem("upres.view", name);
  showPresetForm(false);
  useView(name);
  form.scrollTop = 0;
  refreshSettings();
};

/** Settings that differ from the usual ones and have an effect on the open video. */
function inUse(settings) {
  const usual = fitting(app.defaults);
  return Object.keys(names).filter((name) => {
    if (name === "match_strength" && !settings.match) return false;
    if (name === "room_light" && !settings.screen_color) return false;
    if (form.elements[name].closest("[data-slider]")?.hidden || form.elements[name].closest("fieldset").disabled) return false;
    const [a, b] = [settings[name], usual[name]];
    return typeof a === "number" && typeof b === "number" ? Math.abs(a - b) > 0.004 : String(a) !== String(b);
  });
}
function describe(name, value) {
  const el = form.elements[name];
  if (el.type === "hidden") return names[name];
  if (el.type === "checkbox") return value ? names[name] : names[name] + ": off";
  if (el.type === "range") return `${names[name]} ${"both" in el.closest("[data-slider]").dataset && value > 0 ? "+" : ""}${Math.round(value * 100)}${"both" in el.closest("[data-slider]").dataset ? "" : "%"}`;
  return `${names[name]}: ${[...el.options].find((o) => o.value === String(value))?.text ?? value}`;
}
/** Whether the basic view has a control for a setting. */
function isBasic(name) {
  if (name === "match") return document.body.classList.contains("matching");
  const place = form.elements[name].closest("[data-basic]:not(fieldset, #screen-body)")?.dataset.basic;
  return place !== undefined && (!place || document.body.classList.contains(place));
}
const fileOnly = ["codec", "depth", "hardware"];  // they change the file, not the picture
const hiddenInUse = () => inUse(readSettings()).filter((name) => !isBasic(name) && !fileOnly.includes(name));

function showViews(settings) {
  const { turn, crop } = frame();
  const classes = document.body.classList;
  classes.toggle("filmed", Boolean(filmed));
  classes.toggle("framed", Boolean(turn || crop || cropping));
  classes.toggle("bright", Boolean(media?.hdr));
  classes.toggle("matching", Boolean(filmed || settings.match));
  classes.toggle("parted", edits?.parts.length > 1);
  if (!filmed) fold($("screen"), false);   // there is nothing to fold yet
  const used = inUse(settings);
  for (const [section, summary] of folding) {
    const here = used.filter((name) => section.contains(form.elements[name])).map((name) => describe(name, settings[name]));
    if (section.id === "frame") here.push(...(turn ? [`Turned ${turn}°`] : []), ...(crop ? ["Cropped"] : []));
    if (section.id === "sound" && edits?.sound && media.audio) here.unshift(`From ${edits.sound.name}`);
    if (section.id === "output") here.unshift(...(here.some((text) => text.startsWith(names.codec)) ? [] : [app.codecs.find((c) => c.id === settings.codec).name]));
    summary.textContent = section.classList.contains("folded") && !basic() ? here.join(", ") : "";
    summary.title = summary.textContent;
  }
  const hidden = basic() ? hiddenInUse() : [];
  $("analyze-note").hidden = !$("findings").hidden;
  $("also").hidden = !hidden.length;
  $("also-text").textContent = hidden.map((name) => describe(name, settings[name])).join(", ") + ".";
}
$("also-show").onclick = () => {
  for (const name of hiddenInUse()) {
    const section = form.elements[name].closest("fieldset");
    if (folding.has(section)) fold(section, false);
  }
  $("view-advanced").click();
};
$("also-off").onclick = () => {
  const off = hiddenInUse();
  if (off.includes("match")) matching.pictures = 0;
  writeSettings(Object.fromEntries(off.map((name) => [name, app.defaults[name]])));
  saveSettings();
  autoPreview();
};

/** What the controls say, whether or not it applies to the open video. */
function formValues() {
  const out = {};
  for (const el of form.elements) {
    if (!el.name) continue;
    out[el.name] = el.type === "range" ? el.value / 100 : el.type === "checkbox" ? el.checked : el.value;
  }
  return out;
}

const cornerText = (screen = filmed) => screen ? [...screen.corners.flat(), screen.time].map((v) => +v.toFixed(5)).join(",") : "";

function readSettings() {
  const out = formValues();
  return { ...fitting(out), corners: cornerText(), sound: edits?.sound?.text ?? "", ...frame() };
}

/** Whether the open video is HDR and is not turned into standard video. */
const staysHdr = () => Boolean(media?.hdr) && form.elements.hdr.value !== "standard";
/** What the server has to know to read the picture as it is worked on. */
const reading = () => ({ ...frame(), standard: Boolean(media?.hdr) && !staysHdr() });

/** Leave out what does not apply to the open video. */
function fitting(values) {
  const out = { ...values };
  if (staysHdr()) {
    for (const name of standardOnly) out[name] = name === "match" ? "" : 0;
    out.hdr = "off";
  } else if (!media?.hdr && out.hdr === "standard") out.hdr = "off";
  if (out.match) out.auto_color = 0;   // measured from a good picture, there is nothing to guess
  if (!filmed) Object.assign(out, { banding: 0, screen_color: 0, room_light: 0, edges: 0, shape: "auto", follow: true });
  else if (out.follow) out.stabilize = 0;
  return out;
}

/** The settings for the export of the open video, with everything that is done to its parts. */
const exportSettings = () => ({ ...fitting(common), corners: cornerText(), ...editsToSend(edits) });

/** Take over what the controls say, for the selected parts if they have settings of their own. */
function absorb() {
  const now = formValues(), own = edits ? selectedParts().filter((p) => p.own) : [];
  for (const [name, value] of Object.entries(now)) {
    if (own.length && app.per_scene.includes(name)) for (const part of own) part.own[name] = value;
    else common[name] = value;
  }
  if (own.length) saveEdits();
}

function writeSettings(values) {
  fillForm(values);
  absorb();
  refreshSettings();
}

function fillForm(values) {
  for (const [name, value] of Object.entries(values)) {
    const el = form.elements[name];
    if (el?.name !== name) continue;   // there is none, or it is a button whose id is the same
    if (el.type === "range") el.value = Math.round(value * 100);
    else if (el.type === "checkbox") el.checked = value;
    else if (el.type === "hidden") el.value = value;
    else if ([...el.options].some((o) => o.value === String(value))) el.value = value;
  }
}

const sourceSize = () => filmed ? [filmed.width, filmed.height] : framedSize();

function outputSize(size) {
  const [w, h] = sourceSize();
  let factor = parseFloat(size);
  if (size.endsWith("p")) factor = Math.min(factor * 16 / 9 / Math.max(w, h), factor / Math.min(w, h));
  return [w, h].map((v) => Math.max(2, 2 * Math.round(v * factor / 2)));
}

function refreshSettings() {
  showPresets();
  const settings = readSettings();
  const model = app.models.find((m) => m.id === settings.model);
  for (const box of document.querySelectorAll("[data-slider]")) {
    const value = Math.round(settings[box.dataset.slider] * 100);
    const both = "both" in box.dataset;
    box.querySelector("output").textContent = both ? (value > 0 ? "+" : "") + value : value ? value + "%" : "Off";
    if (both) {
      const at = 50 + value / 2, style = box.querySelector("input").style;
      style.setProperty("--from", Math.min(50, at) + "%");
      style.setProperty("--to", Math.max(50, at) + "%");
    }
  }
  const slider = (name) => document.querySelector(`[data-slider=${name}]`);
  slider("ai_denoise").querySelector("output").textContent = Math.round(settings.ai_denoise * 100) + "%";
  slider("ai_denoise").hidden = !model?.denoise;
  slider("original").hidden = !model;

  const patience = model?.heavy && app.devices[0].id === "cpu" ? " Very slow without a GPU." : "";
  const download = model && !model.ready ? ` Downloads ${model.megabytes} MB the first time.` : "";
  $("model-remove").hidden = !model?.own;
  $("model-note").textContent = model ? model.summary + patience + download : "Resizes with a standard filter. Clean-up still applies.";

  const codec = app.codecs.find((c) => c.id === settings.codec);
  form.elements.hardware.disabled = !codec.hardware;
  $("hardware-label").textContent = codec.hardware ? "Encode on the GPU" : `No GPU encoder for ${codec.name} here`;
  form.elements.depth.disabled = settings.codec === "prores" || settings.hdr !== "off" && settings.hdr !== "standard";
  for (const option of form.elements.hdr.options) {
    if (option.value === "off") option.text = media?.hdr ? "Keep HDR" : "Off";
    else option.hidden = option.disabled = option.value === "standard" ? !media?.hdr && !batch : Boolean(media?.hdr);
  }
  if (form.elements.hdr.selectedOptions[0]?.disabled) form.elements.hdr.value = "off";
  $("hdr-note").hidden = settings.hdr === "off" && !media?.hdr;
  $("hdr-note").textContent = settings.hdr === "standard" ? "Every color control works, and the result looks right on any screen."
    : media?.hdr ? "The result stays HDR. Restoring blacks, matching and the color controls need standard color."
    : settings.codec === "h264" ? "H.264 cannot hold HDR. Choose another format."
    : hdrScreen.matches ? "Needs an HDR screen, and players show it wrong on others. Previews show it in HDR here."
    : "Needs an HDR screen, and players show it wrong on others. To preview it in HDR, turn on HDR in the display settings of Windows.";
  $("lines-note").hidden = !settings.ai_deinterlace;
  $("lines-note").textContent = "Steadier edges on video from tapes and DVDs. Exports take longer." + (app.extras.lines.ready ? "" : ` Downloads ${app.extras.lines.megabytes} MB the first time.`);
  $("film-note").hidden = !settings.dust && !settings.scratches;
  $("film-note").textContent = "Tiny fast things, such as rain or sparks, can be taken for dust. Check a short clip, and lower this if they vanish.";

  const extra = (name) => app.extras[name].ready ? "" : ` Downloads ${app.extras[name].megabytes} MB the first time.`;
  form.elements.faces.disabled = staysHdr();
  $("faces-note").hidden = !settings.faces;
  $("faces-note").textContent = "Rebuilds small and blurry faces. It can change how someone looks." + extra("faces");
  slider("flicker").hidden = !model && !settings.faces;

  const from = media?.fps ?? 0, slow = +settings.slow;
  const to = settings.fps === "source" ? from : settings.fps.endsWith("x") ? from * parseInt(settings.fps) : +settings.fps;
  const drawn = settings.fps !== "source" || slow > 1;
  $("motion-note").hidden = !(drawn && media) && !settings.stabilize;
  $("motion-note").textContent = [
    drawn && media ? `${+from.toFixed(2)} to ${+to.toFixed(2)} frames per second` + (slow > 1 ? `, ${slow} times slower.` : ".") : "",
    to * slow > from && media ? "AI draws the frames in between." + extra("frames") : "",
    settings.stabilize ? "Stabilizing crops the edges slightly." : "",
  ].filter(Boolean).join(" ");

  $("sound").disabled = media ? !media.audio : false;
  $("sound-note").hidden = !media || Boolean(media.audio);
  $("listen").disabled = !media?.audio;
  const other = edits?.sound;
  $("sound-choose").disabled = !media;
  $("sound-choose").textContent = other ? "Choose another" : "Use a better sound recording";
  $("sound-remove").hidden = !other;
  $("sound-other").hidden = $("sound-other-note").hidden = Boolean(media && !media.audio);
  $("sound-other-note").textContent = !other ? "If you have the film itself or a cleaner recording of the same sound, it can replace this one. It is lined up by itself."
    : media.duration - other.covers < 2 ? `Using the sound of ${other.name}.`
    : `Using the sound of ${other.name} for ${clock(other.covers)} of ${clock(media.duration)}. The rest keeps its own.`;

  const { turn, crop } = frame();
  $("crop").textContent = cropping ? "Done" : "Crop";
  $("crop").className = cropping ? "primary" : "quiet";
  $("crop").disabled = $("bars").disabled = Boolean(filmed);
  $("frame-reset").hidden = !turn && !crop;
  $("frame-note").hidden = !filmed && !cropping;
  $("frame-note").textContent = filmed ? "The filmed screen already decides what is kept." : "Drag the edges or corners.";

  $("screen-toggle").textContent = filmed ? "Remove" : "Set up";
  $("screen-body").hidden = !filmed;
  $("corners-edit").textContent = cornering ? "Done" : "Adjust corners";
  form.elements.banding.disabled = form.elements.screen_color.disabled = form.elements.edges.disabled = staysHdr();
  form.elements.room_light.disabled = staysHdr() || !settings.screen_color;
  form.elements.stabilize.disabled = Boolean(filmed && settings.follow);

  for (const el of $("color").querySelectorAll("[type=range]")) el.disabled = staysHdr();
  $("color-note").hidden = !staysHdr();
  const matched = Boolean(form.elements.match.value);
  $("match-add").disabled = $("match-more").disabled = $("match-trailer").disabled = !media;
  $("match-add").textContent = matched ? "Match again" : "Match a good picture";
  $("match-more").hidden = !matched || !matching.pictures;
  $("match-remove").hidden = slider("match_strength").hidden = !matched;
  $("match-note").textContent = !matched ? "Go to a moment you have a good screenshot of, then choose or paste it. Or choose a trailer or clip, and its scenes are found by themselves."
    : matching.trailer ? `Colors measured from ${matching.pictures === 1 ? "one scene" : matching.pictures + " scenes"} of the trailer.`
    : matching.pictures > 1 ? `Colors measured from ${matching.pictures} good pictures.` : "Colors measured from a good picture. Two or three from different scenes work even better.";
  form.elements.auto_color.disabled = matched || staysHdr();

  if (media) {
    const [w, h] = outputSize(settings.size);
    const [from_w, from_h] = sourceSize();
    $("size-note").innerHTML = `${filmed ? "Screen, " : ""}${from_w} × ${from_h} to <b>${w} × ${h}</b>`;
  } else {
    $("size-note").textContent = "";
  }
  $("export-note").textContent = media ? [outputSize(settings.size).join(" × "), codec.name, settings.hdr === "standard" ? "standard color" : settings.hdr !== "off" || media.hdr ? "HDR" : "", drawn ? `${+to.toFixed(2)} fps` : ""].filter(Boolean).join(", ") : "";
  showViews(settings);
}

// --- Presets ------------------------------------------------------------------

const fileChoices = ["codec", "quality", "depth", "hardware"]; // ready-made presets leave these alone
let lastPreset = localStorage.getItem("upres.kind") ?? "";      // the preset that was applied last
const plainKind = { name: "Something else", own: false, screen: false, settings: {} };
let expectScreen = false; // a preset for filmed screens was chosen before a video was open

function presetValues(preset) {
  const values = { ...app.defaults, ...preset.settings };
  for (const name of fileChoices) if (!(name in preset.settings)) delete values[name];
  return values;
}

function showPresets() {
  const now = formValues(), group = (label, own) => {
    const box = Object.assign(document.createElement("optgroup"), { label });
    box.append(...app.presets.filter((p) => p.own === own).map((p) => new Option(p.name, p.name)));
    return box;
  };
  const same = (preset) => Object.entries(presetValues(preset)).every(([name, value]) =>
    !(name in now) || (name === "hdr" && media?.hdr) || (typeof value === "number" && typeof now[name] === "number" ? Math.abs(value - now[name]) < 0.026 : String(value) === String(now[name])));
  const matching = app.presets.filter(same);
  const current = matching.find((p) => p.name === lastPreset) ?? matching.at(-1);
  const own = group("Saved by you", true);
  $("preset").replaceChildren(new Option(!current && app.presets.some((p) => p.name === lastPreset) ? `${lastPreset}, changed` : "Choose a preset", ""),
    ...(own.children.length ? [own] : []), group("Ready-made", false));
  $("preset").value = current?.name ?? "";
  $("preset-delete").hidden = !current?.own;
  // In the basic view, a preset says what kind of video it is. So it stays chosen when something is changed.
  const kinds = [...app.presets.filter((p) => !p.own), plainKind, ...app.presets.filter((p) => p.own)];
  const chosen = kinds.find((p) => p.name === lastPreset) ?? current ?? plainKind;
  const focused = $("kinds").contains(document.activeElement) ? document.activeElement.textContent : null;
  $("kinds").replaceChildren(...kinds.map((preset) => {
    const button = Object.assign(document.createElement("button"), { type: "button", textContent: preset.name });
    button.setAttribute("aria-pressed", preset === chosen);
    button.onclick = attempt(() => usePreset(preset));
    return button;
  }));
  if (focused) [...$("kinds").children].find((b) => b.textContent === focused)?.focus();
}

async function usePreset(preset) {
  lastPreset = preset.name;
  localStorage.setItem("upres.kind", lastPreset);
  $("findings").hidden = true;
  if (basic() && filmed && !preset.screen) removeScreen();
  writeSettings({ ...presetValues(preset), ...(media?.hdr && { hdr: preset.screen ? "standard" : form.elements.hdr.value }), ...(edits?.sound && noRepairs) });
  saveSettings();
  if (media?.hdr) seek();
  expectScreen = preset.screen && !media;
  if (preset.screen && media && !filmed) await setUpScreen();
  else autoPreview();
}
$("preset").onchange = attempt(async () => {
  const preset = app.presets.find((p) => p.name === $("preset").value);
  if (preset) await usePreset(preset);
});

const showPresetForm = (on) => {
  $("preset-form").hidden = !on;
  if (!on) return;
  $("preset-name").value = app.presets.find((p) => p.own && p.name === lastPreset)?.name ?? "";
  $("preset-name").select();
  $("preset-name").focus();
};
const savePreset = attempt(async () => {
  const name = $("preset-name").value.trim().replace(/\s+/g, " ");
  app.presets = await api("presets", { name, settings: formValues(), screen: Boolean(filmed) });
  lastPreset = name;
  localStorage.setItem("upres.kind", name);
  notify("");
  showPresetForm(false);
  showPresets();
});
$("preset-save").onclick = () => showPresetForm($("preset-form").hidden);
$("preset-cancel").onclick = () => showPresetForm(false);
$("preset-ok").onclick = savePreset;
$("preset-name").onkeydown = (e) => {
  if (e.key === "Enter") { e.preventDefault(); savePreset(); }
  if (e.key === "Escape") showPresetForm(false);
};
$("preset-delete").onclick = attempt(async () => {
  app.presets = await api("presets/delete", { name: $("preset").value });
  lastPreset = "";
  localStorage.removeItem("upres.kind");
  showPresets();
});

const saveSettings = () => {
  localStorage.setItem("upres.settings", JSON.stringify(common));
  if (common.match) localStorage.setItem("upres.matched", media?.path ?? "any");   // a preset can bring one before a video is open
};

form.addEventListener("input", (e) => { if (e.target.name) { absorb(); refreshSettings(); } }); // not for the preset, which is about to change them
form.addEventListener("change", (e) => {
  if (!e.target.name) return;
  absorb();
  refreshSettings();
  saveSettings();
  // These do not show in a still picture.
  const unseen = ["codec", "quality", "depth", "hardware", "fps", "slow", "flicker", "hiss", "hum", "echo", "level"];
  if (["hiss", "hum", "echo", "level"].includes(e.target.name)) stopListening();
  if (e.target.name === "hdr" && media?.hdr) { cancelPreview(); seek(); }
  if (!unseen.includes(e.target.name)) autoPreview();
});

$("color-reset").onclick = () => {
  matching.pictures = 0;
  writeSettings({ ...Object.fromEntries(colorNames.map((name) => [name, 0])), match: "", match_strength: 1 });
  saveSettings();
  autoPreview();
};
for (const input of form.querySelectorAll("input[type=range]")) {
  input.ondblclick = () => {
    writeSettings({ [input.name]: app.defaults[input.name] });
    input.dispatchEvent(new Event("change", { bubbles: true }));
  };
}

// --- Opening ------------------------------------------------------------------

function showMedia(data) {
  const setUp = expectScreen || hasScreens();
  expectScreen = false;
  cancelPreview();
  stopListening();
  stopVideo();
  if (localStorage.getItem("upres.matched") === "any") localStorage.setItem("upres.matched", data.path);
  else if (!batch && localStorage.getItem("upres.matched") !== data.path) form.elements.match.value = common.match = "";   // it was measured for one recording
  matching.pictures = 0;
  media = data;
  filmed = batch?.screens[media.path] ?? null; // corners that were placed before, when going back to a video
  cornering = cropping = false;
  edits = findEdits();
  $("media").textContent = "";
  const name = document.createElement("b");
  name.textContent = media.name;
  const facts = [`${media.width} × ${media.height}`, `${+media.fps.toFixed(3)} fps`, clock(media.duration), media.codec.toUpperCase()];
  if (media.bits > 8) facts.push(`${media.bits}-bit`);
  if (media.hdr) facts.push("HDR");
  if (!media.audio) facts.push("no audio");
  $("media").append(name, "  " + facts.join(", "));
  $("folder").value = localStorage.getItem("upres.folder") || media.folder;
  defaultFolder = media.folder;
  $("empty").hidden = true;
  canvas.hidden = $("transport").hidden = false;
  $("export").disabled = $("analyze").disabled = $("screen-toggle").disabled = $("compare").disabled = $("frame").disabled = false;
  $("findings").hidden = true;
  $("time").max = Math.max(0.001, media.duration - 1 / media.fps);
  $("time").value = Math.min(media.duration / 3, $("time").max);
  Object.assign(view, { zoom: "fit", x: 0, y: 0, divider: 0.5 });
  $("zoom").value = "fit";
  notify("");
  select();
  showBatch();
  seek();
  if (setUp && !filmed) setUpScreen().catch((e) => notify(e.message));
}

/** Open videos and folders. More than one video makes a list that is exported with the same settings. */
const openPaths = attempt(async (paths) => {
  const update = paths.find((path) => /upres-setup[^\\/]*\.(zip|exe)$/i.test(path));
  if (update) return useUpdate(update);
  busy("Looking for videos");
  let found;
  try { found = await api("videos", { paths }); } finally { busy(""); }
  if (!found.videos.length) throw new Error("There are no videos in this folder.");
  batch = found.videos.length > 1 ? { ...found, screens: {} } : null;
  showBatch();
  await openVideo(found.videos[0].path);
});
const openVideo = async (path) => showMedia(await api("open", { path }));

// --- Several videos -------------------------------------------------------------

let batch = null; // { videos: [{ path, name }], skipped, screens: { path: filmed } }

const hasScreens = () => Object.keys(batch?.screens ?? {}).length > 0;

function showBatch() {
  $("batch").hidden = !batch;
  if (media) showParts();
  if (!batch) return;
  $("batch-count").textContent = `${batch.videos.length} videos`;
  const join = $("batch-join").checked;
  $("batch-note").textContent = (join ? "They follow each other in this order. The first one decides the shape and frame rate."
    : "All get the settings on the right. Cuts and crops are kept for each one.") + (hasScreens() ? " The screen is found in each one." : "") +
    (batch.skipped ? ` Left out ${batch.skipped} that Upres made.` : "");
  const rows = batch.videos.map((video, index) => {
    const li = document.createElement("li");
    const button = (text, className, action) => {
      const b = Object.assign(document.createElement("button"), { type: "button", textContent: text, className });
      b.onclick = action;
      li.append(b);
      return b;
    };
    li.className = video.path === media?.path ? "current" : "";
    button(video.name, "", attempt(() => openVideo(video.path))).title = video.path;
    if (join) for (const [text, step] of [["Up", -1], ["Down", 1]]) {
      const b = button(text, "link", () => {
        batch.videos.splice(index + step, 0, ...batch.videos.splice(index, 1));
        showBatch();
      });
      b.disabled = !batch.videos[index + step];
      b.setAttribute("aria-label", `Move ${video.name} ${text.toLowerCase()}`);
    }
    button("Leave out", "link", attempt(async () => {
      batch.videos = batch.videos.filter((v) => v !== video);
      if (batch.videos.length < 2) return closeBatch();
      showBatch();
      if (video.path === media?.path) await openVideo(batch.videos[0].path);
    })).setAttribute("aria-label", "Leave out " + video.name);
    return li;
  });
  const at = $("batch-list").scrollTop;
  $("batch-list").replaceChildren(...rows);
  $("batch-list").scrollTop = at;
}
const closeBatch = attempt(async () => {
  const left = batch?.videos ?? [];
  batch = null;
  showBatch();
  if (left.length === 1 && left[0].path !== media?.path) await openVideo(left[0].path);
});
$("batch-close").onclick = closeBatch;
$("batch-join").onchange = showBatch;

/** Send a file to the server. Resolves to its answer. */
const send = (file, path, about = "") => new Promise((resolve, reject) => {
  const request = new XMLHttpRequest();
  request.open("POST", `/api/${path}?name=${encodeURIComponent(file.name)}&${about}`);
  request.setRequestHeader("X-Upres", "1");
  request.upload.onprogress = (e) => busy(e.loaded < e.total ? `Loading ${file.name}, ${Math.round(100 * e.loaded / e.total)}%` : `Checking ${file.name}`);
  request.onloadend = () => {
    busy("");
    let data = {};
    try { data = JSON.parse(request.responseText); } catch { /* handled below */ }
    if (request.status === 200) resolve(data);
    else reject(new Error(data.error || "The file could not be loaded."));
  };
  busy(`Loading ${file.name}`);
  request.send(file);
});

async function upload(file) {
  const data = await send(file, "upload");
  batch = null;
  showMedia(data);
}

// --- Models that the user adds ---

// --- Matching the colors of a good picture ---

const isPicture = (file) => file.type.startsWith("image/");

/** Turn the open HDR video into standard video, for everything that is not possible in HDR. */
function toStandard() {
  writeSettings({ hdr: "standard" });
  saveSettings();
  seek();
}
$("color-standard").onclick = () => { cancelPreview(); toStandard(); autoPreview(); };

async function matchPicture(file, more, trailer = false) {
  if (!media) throw new Error("Open the video first, and go to the moment that the picture shows.");
  if (staysHdr()) toStandard();
  const current = media, request = {};
  cancelPreview();
  notify("");
  stopPlacing();
  preview = request;
  busy(trailer ? "Reading the trailer" : "Looking for this moment");
  try {
    const about = new URLSearchParams({ id: media.id, time: position(), settings: JSON.stringify(readSettings()), more: more ? 1 : 0 });
    let state = await send(file, trailer ? "match/trailer" : "match", about);
    while (state.state === "running") {
      busy(state.message);
      await new Promise((r) => setTimeout(r, 200));
      if (preview !== request) return;
      state = await api("preview/" + state.id);
    }
    if (preview !== request || media !== current) return;
    if (state.state === "failed") throw new Error(state.error);
    if (state.state !== "done") return;
    matching.pictures = state.found.pictures;
    matching.trailer = trailer || (more && matching.trailer);
    writeSettings({ match: state.found.match });
    saveSettings();
    $("time").value = state.found.time;
    seek();
  } finally {
    if (preview === request) { preview = null; busy(""); }
  }
  startPreview(0);
}
$("match-add").onclick = () => { matching.more = false; $("match-file").click(); };
$("match-more").onclick = () => { matching.more = true; $("match-file").click(); };
$("match-trailer").onclick = () => $("trailer-file").click();
$("trailer-file").onchange = attempt(async () => {
  const [file] = $("trailer-file").files;
  $("trailer-file").value = "";
  if (file) await matchPicture(file, false, true);
});
$("match-remove").onclick = () => {
  matching.pictures = 0;
  writeSettings({ match: "", match_strength: 1 });
  saveSettings();
  autoPreview();
};
$("match-file").onchange = attempt(async () => {
  const [file] = $("match-file").files;
  $("match-file").value = "";
  if (file) await matchPicture(file, matching.more);
});
addEventListener("paste", (e) => {
  const file = [...e.clipboardData?.files ?? []].find(isPicture);
  if (!file || !app) return;
  e.preventDefault();
  attempt(matchPicture)(file, false);
});

const isModel = (file) => /\.(pth|pt|safetensors)$/i.test(file.name);

function showModels(list) {
  const select = form.elements.model, chosen = select.value;
  app.models = list;
  const own = document.createElement("optgroup");
  own.label = "Added by you";
  for (const m of list.filter((m) => m.own)) own.append(new Option(m.name, m.id));
  select.replaceChildren(...list.filter((m) => !m.own).map((m) => new Option(m.name, m.id)),
    ...(own.children.length ? [own] : []), new Option("None (clean up only)", "none"));
  select.value = chosen;
  if (!select.value) select.value = app.defaults.model;
}

async function addModels(files) {
  notify("");
  const failed = [];
  let added;
  for (const file of files) {
    try {
      const answer = await send(file, "models/add");
      showModels(answer.models);
      added = answer.added;
    } catch (e) { failed.push(`${file.name}: ${e.message}`); }
  }
  if (added) {
    writeSettings({ model: added });
    saveSettings();
    autoPreview();
  }
  notify(failed.join(" "));
}
$("model-add").onclick = () => $("model-file").click();
$("model-file").onchange = attempt(async () => {
  const files = [...$("model-file").files];
  $("model-file").value = "";   // so that the same file can be chosen again
  await addModels(files);
});
$("model-remove").onclick = attempt(async () => {
  showModels((await api("models/remove", { id: form.elements.model.value })).models);
  refreshSettings();
  saveSettings();
  autoPreview();
});

addEventListener("dragover", (e) => { e.preventDefault(); stage.classList.add("dropping"); });
addEventListener("dragleave", (e) => { if (!e.relatedTarget) stage.classList.remove("dropping"); });
addEventListener("drop", (e) => {
  e.preventDefault();
  stage.classList.remove("dropping");
  const files = app ? [...e.dataTransfer.files] : [];
  if (!files.length) return;
  if (files.every(isModel)) return attempt(addModels)(files);
  if (files.every(isPicture)) return attempt(matchPicture)(files[0], false);
  if (files.every(isSound)) return program ? program.postMessageWithAdditionalObjects("dropsound", files.slice(0, 1)) : attempt(swapSound)({ file: files[0] });
  if (program) return program.postMessageWithAdditionalObjects("drop", files);
  attempt(upload)(files[0]);
  if (files.length > 1) notify("Only the first video was opened. Use Open folder for more.");
});

// --- File picker --------------------------------------------------------------

let choosing = "video"; // or "videos", a folder of them, or "folder", where to save
async function browse(path) {
  try {
    const data = await api("browse?path=" + encodeURIComponent(path));
    $("picker-error").hidden = true;
    $("picker-path").value = data.path;
    if (choosing !== "folder") localStorage.setItem("upres.browse", data.path);
    const entry = (label, action, className = "", extra = "") => {
      const li = document.createElement("li"), button = document.createElement("button"), text = document.createElement("span");
      button.type = "button";
      button.className = className;
      text.textContent = label;
      button.append(text);
      if (extra) {
        const size = document.createElement("span");
        size.className = "size";
        size.textContent = extra;
        button.append(size);
      }
      button.onclick = action;
      li.append(button);
      return li;
    };
    $("picker-places").replaceChildren(...data.places.map((p) => entry(p.name, () => browse(p.path))));
    const rows = data.folders.map((f) => entry(f.name + "/", () => browse(f.path), "folder"));
    if (data.parent) rows.unshift(entry("Up one folder", () => browse(data.parent), "folder"));
    if (choosing !== "folder") {
      rows.push(...data.files.map((f) => entry(f.name, () => { $("picker").close(); openPaths([f.path]); }, "", bytes(f.size))));
      if (!data.files.length) rows.push(Object.assign(document.createElement("p"), { textContent: "No videos in this folder." }));
    }
    $("picker-list").replaceChildren(...rows);
    $("picker-list").scrollTop = 0;
  } catch (e) {
    $("picker-error").textContent = e.message;
    $("picker-error").hidden = false;
  }
}
function openPicker(what) {
  if (program) return program.postMessage(`${what} ${what === "folder" ? $("folder").value.trim() : media?.folder ?? ""}`);
  choosing = what;
  $("picker-title").textContent = { video: "Open video", videos: "Open a folder of videos", folder: "Choose where to save" }[what];
  $("picker-choose").hidden = what === "video";
  $("picker-choose").textContent = what === "videos" ? "Open all videos in this folder" : "Use this folder";
  $("picker").showModal();
  browse(what === "folder" ? $("folder").value : localStorage.getItem("upres.browse") || "");
}
$("open").onclick = $("open2").onclick = () => openPicker("video");
$("open-folder").onclick = $("open-folder2").onclick = () => openPicker("videos");
$("choose-folder").onclick = () => openPicker("folder");
$("picker-cancel").onclick = () => $("picker").close();
$("picker-go").onsubmit = (e) => { e.preventDefault(); browse($("picker-path").value); };
$("picker-choose").onclick = () => {
  $("picker").close();
  if (choosing === "videos") return openPaths([$("picker-path").value]);
  $("folder").value = $("picker-path").value;
  rememberFolder();
};
function rememberFolder() {
  const folder = $("folder").value.trim();
  if (folder && folder !== defaultFolder) localStorage.setItem("upres.folder", folder);
  else { localStorage.removeItem("upres.folder"); $("folder").value = defaultFolder; }
}
$("folder").onchange = rememberFolder;
program?.addEventListener("message", ({ data }) => {
  if (data.open) openPaths(data.open);
  if (data.folder) { $("folder").value = data.folder; rememberFolder(); }
  if (data.update) useUpdate(data.update);
  if (data.sound) attempt(swapSound)({ path: data.sound });
});

// --- Viewer -------------------------------------------------------------------

const ratio = () => devicePixelRatio || 1;

function layout() {
  // Side by side gives each picture half the stage. Otherwise both share all of it.
  const side = $("view").value === "side" && shown?.after;
  const paneWidth = canvas.width / (side ? 2 : 1);
  const enlarged = outputSize(form.elements.size.value)[0] / sourceSize()[0];
  const [w, h] = shown.after ? [shown.width, shown.height] : framedSize(!cropping).map((v) => v * enlarged);
  const scale = view.zoom === "fit" ? Math.min(paneWidth / w, canvas.height / h) : view.zoom;
  const size = { w: w * scale, h: h * scale };
  const limit = { x: Math.max(0, (size.w - paneWidth) / 2), y: Math.max(0, (size.h - canvas.height) / 2) };
  view.x = Math.max(-limit.x, Math.min(limit.x, view.x));
  view.y = Math.max(-limit.y, Math.min(limit.y, view.y));
  return { side, paneWidth, scale, ...size, x: (paneWidth - size.w) / 2 + view.x, y: (canvas.height - size.h) / 2 + view.y };
}

function draw() {
  const box = stage.getBoundingClientRect();
  const width = Math.round(box.width * ratio()), height = Math.round(box.height * ratio());
  if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
  ctx.clearRect(0, 0, width, height);
  if (!shown) { $("layers").hidden = true; return; }
  const inHdr = [];
  const area = layout();
  ctx.imageSmoothingEnabled = area.scale < 3; // show individual pixels when zoomed far in
  ctx.imageSmoothingQuality = "high";

  $("layers").hidden = !shown.layers;
  if (shown.layers && !shown.hdr) for (const layer of Object.values(shown.layers)) layer.style.visibility = "hidden";
  const picture = (which, offset, from, to) => {
    if (shown.hdr) return inHdr.push({ after: which === "after", x: offset + area.x, y: area.y, w: area.w, h: area.h, from, to });
    if (shown.layers) {
      // The browser shows these itself, because this canvas cannot hold HDR.
      const x = offset + area.x, layer = shown.layers[which], px = (v) => v / ratio() + "px";
      Object.assign(layer.style, { visibility: "visible", left: px(x), top: px(area.y), width: px(area.w), height: px(area.h),
        clipPath: `inset(0 ${px(Math.max(0, x + area.w - to))} 0 ${px(Math.max(0, from - x))})` });
      return;
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(from, 0, to - from, height);
    ctx.clip();
    const x = offset + area.x;
    if (shown.stacked) {
      const v = shown.stacked, half = v.videoHeight / 2;
      ctx.drawImage(v, 0, which === "after" ? half : 0, v.videoWidth, half, x, area.y, area.w, area.h);
    } else {
      ctx.drawImage(shown[which], x, area.y, area.w, area.h);
    }
    ctx.restore();
  };

  const mode = $("view").value;
  const compare = Boolean(shown.after);
  if (!compare || holding) {
    picture("before", 0, 0, area.paneWidth);
    if (area.side) picture("before", area.paneWidth, area.paneWidth, width);
  } else if (area.side) {
    picture("before", 0, 0, area.paneWidth);
    picture("after", area.paneWidth, area.paneWidth, width);
  } else if (mode === "after") {
    picture("after", 0, 0, width);
  } else {
    const cut = Math.round(view.divider * width);
    picture("before", 0, 0, cut);
    picture("after", 0, cut, width);
    ctx.fillStyle = "#fff";
    ctx.fillRect(cut - ratio(), 0, 2 * ratio(), height);
    ctx.beginPath();
    ctx.arc(cut, height / 2, 9 * ratio(), 0, 7);
    ctx.fill();
  }
  if (shown.hdr) shown.hdr.draw(width, height, inHdr);
  if (cornering && !compare) drawCorners(area);
  if (cropping && !compare) drawCrop(area);
  $("tag-before").hidden = !(compare && (holding || mode !== "after"));
  $("tag-after").hidden = !(compare && !holding);
}
new ResizeObserver(() => { draw(); sharpen(); }).observe(stage);

function zoomTo(value, at) {
  const before = shown && layout();
  view.zoom = value;
  if (before && at && value !== "fit") {
    const factor = value / before.scale, pane = before.paneWidth;
    const px = at.x % pane - pane / 2, py = at.y - canvas.height / 2;
    view.x = px - (px - view.x) * factor;
    view.y = py - (py - view.y) * factor;
  }
  const options = [...$("zoom").options];
  options.find((o) => o.dataset.custom)?.remove();
  if (!options.some((o) => !o.dataset.custom && o.value === String(value))) {
    const option = new Option(Math.round(value * 100) + "%", value);
    option.dataset.custom = "1";
    $("zoom").add(option);
  }
  $("zoom").value = String(value);
  draw();
  sharpen();
}
$("zoom").onchange = () => zoomTo($("zoom").value === "fit" ? "fit" : +$("zoom").value);
$("view").onchange = () => { draw(); sharpen(); };

const pointer = (e) => {
  const box = canvas.getBoundingClientRect();
  return { x: (e.clientX - box.left) * ratio(), y: (e.clientY - box.top) * ratio() };
};
const nearDivider = (p) => shown?.after && $("view").value === "split" && Math.abs(p.x - view.divider * canvas.width) < 14 * ratio();

// Corners of a filmed screen, on top of the untouched picture.
const cornerAt = (area, [x, y]) => ({ x: area.x + x * area.w, y: area.y + y * area.h });
function nearCorner(p) {
  if (!cornering || !shown || shown.after) return -1;
  const area = layout(), gaps = filmed.corners.map((c) => { const at = cornerAt(area, c); return Math.hypot(at.x - p.x, at.y - p.y); });
  const best = gaps.indexOf(Math.min(...gaps));
  return gaps[best] < 24 * ratio() ? best : -1;
}
function drawCorners(area) {
  const points = filmed.corners.map((c) => cornerAt(area, c));
  const outline = () => { ctx.beginPath(); points.forEach((p) => ctx.lineTo(p.x, p.y)); ctx.closePath(); };
  ctx.save();
  ctx.fillStyle = "rgb(0 0 0 / .55)";
  outline();
  ctx.rect(0, 0, canvas.width, canvas.height);
  ctx.fill("evenodd");
  ctx.strokeStyle = "#e9a23b";
  ctx.lineWidth = 2 * ratio();
  outline();
  ctx.stroke();
  points.forEach((p) => {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 8 * ratio(), 0, 7);
    ctx.fillStyle = "rgb(0 0 0 / .35)";
    ctx.fill();
    ctx.stroke();
  });
  if (drag?.corner >= 0) {
    // A magnifier beside the corner, on whichever side has room.
    const p = points[drag.corner], size = 80 * ratio(), power = 4;
    const x = p.x + (p.x > canvas.width / 2 ? -1.6 : 1.6) * size, y = Math.max(size, Math.min(canvas.height - size, p.y));
    const circle = () => { ctx.beginPath(); ctx.arc(x, y, size, 0, 7); };
    ctx.save();
    circle();
    ctx.clip();
    ctx.fillStyle = "#161616";
    ctx.fillRect(x - size, y - size, 2 * size, 2 * size);
    ctx.drawImage(shown.before, x + (area.x - p.x) * power, y + (area.y - p.y) * power, area.w * power, area.h * power);
    ctx.lineWidth = ratio();
    ctx.beginPath();
    points.forEach((q) => ctx.lineTo(x + (q.x - p.x) * power, y + (q.y - p.y) * power));
    ctx.closePath();
    ctx.stroke();
    ctx.restore();
    circle();
    ctx.stroke();
  }
  ctx.restore();
}

// The crop, on top of the whole picture.
function cropArea(area) {
  const [left, top, right, bottom] = edits.crop ?? [0, 0, 1, 1];
  return { left: area.x + left * area.w, top: area.y + top * area.h, right: area.x + right * area.w, bottom: area.y + bottom * area.h };
}
/** Which of left, top, right and bottom can be dragged from here. All of them move the crop as a whole. */
function cropGrip(p) {
  if (!cropping || !shown || shown.after) return null;
  const box = cropArea(layout()), near = 14 * ratio();
  if (p.x < box.left - near || p.x > box.right + near || p.y < box.top - near || p.y > box.bottom + near) return null;
  const grip = [Math.abs(p.x - box.left) < near, Math.abs(p.y - box.top) < near, Math.abs(p.x - box.right) < near, Math.abs(p.y - box.bottom) < near];
  return grip.some(Boolean) ? grip : [true, true, true, true];
}
function dragCrop(grip, before, dx, dy) {
  const moves = [dx, dy, dx, dy], least = 0.1;
  const out = before.map((v, i) => grip[i] ? v + moves[i] : v);
  if (grip.every(Boolean)) for (const i of [0, 1]) {
    const shift = Math.max(0, -out[i]) - Math.max(0, out[i + 2] - 1);
    out[i] += shift; out[i + 2] += shift;
  }
  for (const i of [0, 1]) {
    out[i] = Math.max(0, grip[i] ? Math.min(out[i], out[i + 2] - least) : out[i]);
    out[i + 2] = Math.min(1, grip[i + 2] ? Math.max(out[i + 2], out[i] + least) : out[i + 2]);
  }
  return out;
}
function drawCrop(area) {
  const { left, top, right, bottom } = cropArea(area), r = ratio();
  ctx.save();
  ctx.fillStyle = "rgb(0 0 0 / .6)";
  ctx.beginPath();
  ctx.rect(left, top, right - left, bottom - top);
  ctx.rect(0, 0, canvas.width, canvas.height);
  ctx.fill("evenodd");
  ctx.strokeStyle = ctx.fillStyle = "#e9a23b";
  ctx.lineWidth = 2 * r;
  ctx.strokeRect(left, top, right - left, bottom - top);
  const middle = (left + right) / 2, center = (top + bottom) / 2, size = 10 * r;
  for (const [x, y] of [[left, top], [middle, top], [right, top], [left, center], [right, center], [left, bottom], [middle, bottom], [right, bottom]])
    ctx.fillRect(x - size / 2, y - size / 2, size, size);
  ctx.restore();
}
const gripCursor = (grip) => {
  if (!grip) return "";
  const [left, top, right, bottom] = grip;
  if (grip.every(Boolean)) return "move";
  if ((left && top) || (right && bottom)) return "nwse-resize";
  if ((right && top) || (left && bottom)) return "nesw-resize";
  return left || right ? "ew-resize" : "ns-resize";
};

let drag = null;
canvas.onpointerdown = (e) => {
  const p = pointer(e), corner = nearCorner(p), grip = cropGrip(p);
  drag = { corner, grip, start: p, crop: edits?.crop ?? [0, 0, 1, 1], before: filmed && structuredClone(filmed), divider: corner < 0 && nearDivider(p), last: p };
  canvas.setPointerCapture(e.pointerId);
};
canvas.onpointermove = (e) => {
  const p = pointer(e);
  canvas.classList.toggle("dividing", drag ? drag.divider : nearDivider(p));
  canvas.classList.toggle("panning", Boolean(drag && !drag.divider && !drag.grip && drag.corner < 0));
  canvas.style.cursor = gripCursor(drag ? drag.grip : cropGrip(p));
  canvas.classList.toggle("cornering", (drag ? drag.corner : nearCorner(p)) >= 0);
  if (!drag) return;
  if (drag.corner >= 0) {
    const area = layout(), within = (v) => Math.max(0, Math.min(1, v));
    filmed.corners[drag.corner] = [within((p.x - area.x) / area.w), within((p.y - area.y) / area.h)];
  } else if (drag.grip) {
    const area = layout();
    edits.crop = dragCrop(drag.grip, drag.crop, (p.x - drag.start.x) / area.w, (p.y - drag.start.y) / area.h);
    refreshSettings();
  } else if (drag.divider) view.divider = Math.max(0, Math.min(1, p.x / canvas.width));
  else { view.x += p.x - drag.last.x; view.y += p.y - drag.last.y; }
  drag.last = p;
  draw();
};
canvas.onpointerup = canvas.onpointercancel = () => {
  const { corner, before, grip } = drag ?? {};
  if (grip) saveEdits();
  drag = null;
  canvas.classList.remove("panning");
  if (corner >= 0) {
    filmed.time = position();
    measureScreen(before);
  }
  draw();
};
canvas.addEventListener("wheel", (e) => {
  if (!shown) return;
  e.preventDefault();
  const scale = layout().scale * Math.exp(-e.deltaY * 0.0015);
  zoomTo(Math.max(0.1, Math.min(8, scale)), pointer(e));
}, { passive: false });

async function loadImage(url) {
  const image = new Image();
  image.src = url;
  await image.decode();
  return image;
}

// --- Filmed screen --------------------------------------------------------------

function useScreen(data) {
  const numbers = data.corners.split(",").map(Number);
  filmed = { corners: [0, 2, 4, 6].map((i) => numbers.slice(i, i + 2)), time: numbers[8], width: data.width, height: data.height };
  if (batch) { batch.screens[media.path] = filmed; showBatch(); }
  refreshSettings();
  draw();
}

/** Ask how large the screen is when flattened. Corners that make no sense go back to ``before``. */
async function measureScreen(before) {
  const current = media;
  try {
    const data = await api("screen", { id: media.id, time: position(), corners: cornerText(), shape: form.elements.shape.value, ...reading() });
    if (media === current && filmed) useScreen(data);
  } catch (e) {
    if (media === current && before) filmed = before;
    draw();
    notify(e.message);
  }
}

const findScreen = attempt(async () => {
  const current = media, button = $("screen-toggle");
  if (cropping) editCrop(false);
  cancelPreview();
  button.disabled = $("corners-find").disabled = true;
  busy("Looking for the screen");
  try {
    const data = await api("screen", { id: media.id, time: position(), shape: form.elements.shape.value, ...reading() });
    if (media !== current) return;
    useScreen(data);
    $("screen-note").textContent = data.found ? "Check that the corners sit on the picture, and drag any that do not."
      : "No screen was found here. Drag the corners into place, or try a brighter moment.";
    editCorners(true);
  } finally {
    if (media === current) busy("");
    button.disabled = $("corners-find").disabled = false;
  }
});

function editCorners(on) {
  cornering = on && Boolean(filmed);
  refreshSettings();
  if (cornering) {
    cancelPreview();
    zoomTo("fit");
    seek();
  } else {
    if (filmed) $("screen-note").textContent = "The screen is straightened to fill the picture.";
    draw();
  }
}

async function setUpScreen() {
  await findScreen();
  if (!filmed) return;
  if (staysHdr()) toStandard();   // its blacks and colors can only be restored that way
  // Starting points for what almost every recording of a screen suffers from.
  const now = formValues();
  writeSettings({ banding: now.banding || 0.6, screen_color: now.screen_color || 1, echo: now.echo || (edits?.sound ? 0 : 0.3) });
  saveSettings();
}
function removeScreen() {
  filmed = null;
  if (batch) batch.screens = {};
  showBatch();
  editCorners(false);
  cancelPreview();
  seek();
}
$("screen-toggle").onclick = () => {
  if (!filmed) return setUpScreen();
  removeScreen();
  autoPreview();
};
$("corners-find").onclick = findScreen;
$("corners-edit").onclick = () => {
  editCorners(!cornering);
  if (!cornering) autoPreview();
};
form.elements.shape.addEventListener("change", () => filmed && measureScreen());

// --- Timeline -----------------------------------------------------------------

function clock(seconds, frames = false) {
  const whole = Math.floor(seconds + 1e-6), h = Math.floor(whole / 3600);
  const text = [Math.floor(whole / 60) % 60, whole % 60].map((v) => String(v).padStart(2, "0")).join(":");
  const tail = frames ? "." + String(Math.floor((seconds + 1e-6 - whole) * 100)).padStart(2, "0") : "";
  return (h ? h + ":" : "") + text + tail;
}
const bytes = (n) => n > 1e9 ? (n / 1e9).toFixed(1) + " GB" : n > 1e6 ? Math.round(n / 1e6) + " MB" : Math.max(1, Math.round(n / 1e3)) + " KB";
const position = () => +$("time").value;

const showClock = () => { $("clock").textContent = `${clock(position(), true)} / ${clock(media.duration)}`; };

let seeking = false, seekAgain = false;
async function seek() {
  showClock();
  if (seeking) { seekAgain = true; return; }
  seeking = true;
  const current = media;
  try {
    do {
      seekAgain = false;
      const { turn, crop, standard } = reading(), whole = cropping;
      const before = await loadImage(`/api/still?id=${media.id}&t=${position()}&turn=${turn}&crop=${whole ? "" : crop}&standard=${standard ? 1 : 0}`);
      if (standard !== reading().standard) { seekAgain = true; continue; }
      if (whole !== cropping) { seekAgain = true; continue; }
      if (media !== current || seekAgain || watching) continue;
      stopVideo();
      shown = { before };
      draw();
    } while (seekAgain);
  } catch {
    if (media === current) notify("This frame could not be read. The file may be damaged here.");
  } finally {
    seeking = false;
  }
}
$("time").addEventListener("input", () => { cancelPreview(); followPosition(); seek(); if (!placing()) autoPreview(); });

// --- Parts of the video ---------------------------------------------------------

// Everything that is done to one video stays with it, also when it is opened again later.
let allEdits = {};
try { allEdits = JSON.parse(localStorage.getItem("upres.edits")) || {}; } catch { /* start fresh */ }
let selected = { from: 0, to: 0 };   // parts, by number

const newEdits = () => ({ turn: 0, crop: null, sound: null, parts: [{ start: 0, end: media.duration, out: false, own: null }] });
function findEdits() {
  const found = allEdits[media.path];
  // Another video may have taken its place since.
  return found && Math.abs(found.parts?.at(-1)?.end - media.duration) < 0.01 ? found : newEdits();
}
const untouched = ({ turn, crop, sound, parts }) => !turn && !crop && !sound && parts.length === 1 && !parts[0].out && !parts[0].own;
function saveEdits() {
  delete allEdits[media.path];
  if (!untouched(edits)) allEdits[media.path] = edits;
  for (const path of Object.keys(allEdits).slice(0, -200)) delete allEdits[path];   // the oldest ones
  try { localStorage.setItem("upres.edits", JSON.stringify(allEdits)); } catch { /* it still works until Upres is closed */ }
}

const cropText = (crop) => crop && crop.some((v, i) => Math.abs(v - (i > 1)) > 0.001) ? crop.map((v) => +v.toFixed(5)).join(",") : "";
const frame = () => ({ turn: edits?.turn ?? 0, crop: cropText(edits?.crop) });
/** The size of the picture once it is turned and cropped, worked out as ffmpeg.framed does. */
function framedSize(cropped = true) {
  let { width, height, display_width: shownWidth, display_height: shownHeight } = media;
  if (edits.turn % 180) [width, height, shownWidth, shownHeight] = [height, width, shownHeight, shownWidth];
  if (!cropped || !cropText(edits.crop)) return [shownWidth, shownHeight];
  const [left, top, right, bottom] = edits.crop, even = (part, size) => part > 0.9999 ? size : 2 * Math.round(part * size / 2);
  return [Math.round(shownWidth * (even(right, width) - even(left, width)) / width), Math.round(shownHeight * (even(bottom, height) - even(top, height)) / height)];
}

/** What is kept of a video, in the form of the server's settings. */
function editsToSend({ turn, crop, sound, parts }) {
  const kept = [];
  for (const { start, end, out, own } of parts) {
    const last = kept.at(-1);
    if (out) continue;
    if (last && last.end === start && !last.own && !own) last.end = end;
    else kept.push({ start, end, own });
  }
  const whole = { turn, crop: cropText(crop), sound: sound?.text ?? "", start: 0, end: 0, parts: "" }, length = parts.at(-1).end;
  if (kept.length === 1 && !kept[0].own) return { ...whole, start: kept[0].start, end: kept[0].end === length ? 0 : kept[0].end };
  return { ...whole, parts: JSON.stringify(kept.map(({ start, end, own }) => [start, end, own ? ownToSend(own) : {}])) };
}
const ownToSend = (own) => Object.fromEntries(Object.entries(own).filter(([name]) => app.per_scene.includes(name)));

const keptSeconds = () => edits.parts.reduce((sum, p) => sum + (p.out ? 0 : p.end - p.start), 0);
const selectedParts = () => edits.parts.slice(selected.from, selected.to + 1);
const partAt = (time) => Math.max(0, edits.parts.findLastIndex((p) => p.start <= time + 0.3 / media.fps));

/** Select parts, by default the one that is shown, and show their settings. */
function select(from = partAt(position()), to = from) {
  selected = { from, to };
  fillForm({ ...common, ...(edits.parts[from].own ?? {}) });
  refreshSettings();
  showParts();
}
function followPosition() {
  const now = partAt(position());
  if (now < selected.from || now > selected.to) select(now);
}
function goToPart(number) {
  if (!edits.parts[number]) return;
  $("time").value = edits.parts[number].start;
  select(number);
  $("time").dispatchEvent(new Event("input"));
}

function showParts() {
  const { parts } = edits, many = parts.length > 1, kept = parts.filter((p) => !p.out);
  $("parts").hidden = $("parts-clear").hidden = $("leave-out").hidden = !many;
  $("parts").replaceChildren(...(many ? parts : []).map((part, i) => {
    const b = document.createElement("button");
    const isSelected = i >= selected.from && i <= selected.to;
    b.type = "button";
    b.tabIndex = -1;
    b.className = [part.out && "out", part.own && !part.out && "own", isSelected && "selected"].filter(Boolean).join(" ");
    b.title = `Part ${i + 1}, ${clock(part.start, true)} to ${clock(part.end, true)}` + (part.out ? ", left out" : part.own ? ", own settings" : "") + ". Shift-click selects several.";
    b.setAttribute("aria-label", b.title);
    Object.assign(b.style, { left: 100 * part.start / media.duration + "%", width: 100 * (part.end - part.start) / media.duration + "%" });
    b.onclick = (e) => {
      if (e.shiftKey) select(Math.min(i, selected.from), Math.max(i, selected.to));
      else if (partAt(position()) === i) select(i);
      else goToPart(i);
    };
    return b;
  }));
  const chosen = selectedParts(), count = chosen.length;
  $("leave-out").textContent = chosen.every((p) => p.out) ? "Put back" : "Leave out";
  $("scope").hidden = !many || chosen.every((p) => p.out);
  $("scope-title").textContent = count > 1 ? `${count} parts selected` : `Part ${selected.from + 1} of ${parts.length}`;
  $("scope-own").checked = chosen.every((p) => p.own);
  $("scope-label").textContent = count > 1 ? "Own settings for these parts" : "Own settings for this part";
  $("scope-note").textContent = chosen.every((p) => p.own) ? "Your changes only count here. Size, frame rate, sound and export settings are always shared."
    : "Uses the same settings as the rest of the video.";
  const whole = kept.length === parts.length, length = clock(keptSeconds());
  $("export").disabled = !kept.length;
  $("export").textContent = batch ? `${$("batch-join").checked ? "Join" : "Export all"} ${batch.videos.length} videos`
    : !kept.length ? "Everything is left out" : whole ? "Export video" : `Export ${length} selection`;
}

/** Divide the video at a time, if it is not divided there yet. Returns the number of the part that starts there. */
function splitAt(time) {
  const at = +(Math.round(time * media.fps) / media.fps).toFixed(6), { parts } = edits, half = 0.5 / media.fps;
  if (at < half) return 0;
  if (at > media.duration - half) return parts.length;
  const i = parts.findLastIndex((p) => p.start <= at + half), part = parts[i];
  if (Math.abs(part.start - at) < half) return i;
  if (Math.abs(part.end - at) < half) return i + 1;
  parts.splice(i, 1, { ...part, end: at }, { ...structuredClone(part), start: at });
  return i + 1;
}
/** Remove the division before a part, if both sides are treated the same. */
function mergeAt(i) {
  const { parts } = edits, a = parts[i - 1], b = parts[i];
  if (a && b && a.out === b.out && JSON.stringify(a.own) === JSON.stringify(b.own)) parts.splice(i - 1, 2, { ...a, end: b.end });
}
function changedParts() {
  saveEdits();
  select();
}
$("mark-in").onclick = () => {
  const { parts } = edits, old = parts.find((p) => !p.out)?.start ?? 0, from = splitAt(position());
  parts.forEach((p, i) => { if (i < from) p.out = true; else if (p.end <= old + 1e-4) p.out = false; });
  if (parts[from]) parts[from].out = false;
  mergeAt(parts.findIndex((p) => p.start === old));
  for (let i = parts.findIndex((p) => !p.out) - 1; i > 0; i--) mergeAt(i);   // one piece before the start is enough
  changedParts();
};
$("mark-out").onclick = () => {
  const { parts } = edits, old = parts.findLast((p) => !p.out)?.end ?? media.duration, from = splitAt(position() + 1 / media.fps);
  parts.forEach((p, i) => { if (i >= from) p.out = true; else if (p.start >= old - 1e-4) p.out = false; });
  if (parts[from - 1]) parts[from - 1].out = false;
  mergeAt(parts.findIndex((p) => p.start === old));
  for (let i = parts.length - 1; i > 0 && parts[i].out && parts[i - 1].out; i--) mergeAt(i);
  changedParts();
};
$("split").onclick = () => { splitAt(position()); changedParts(); };
$("leave-out").onclick = () => {
  const chosen = selectedParts(), out = !chosen.every((p) => p.out);
  for (const part of chosen) part.out = out;
  saveEdits();
  select(selected.from, selected.to);
};
$("parts-clear").onclick = () => { edits.parts = newEdits().parts; changedParts(); autoPreview(); };
$("scope-own").onchange = () => {
  const own = $("scope-own").checked, now = formValues();
  for (const part of selectedParts()) {
    if (!own) part.own = null;
    else part.own ??= Object.fromEntries(app.per_scene.map((name) => [name, now[name]]));
  }
  saveEdits();
  select(selected.from, selected.to);
  autoPreview();
};
$("find-scenes").onclick = attempt(async () => {
  const current = media, request = {};
  cancelPreview();
  preview = request;
  notify("");
  busy("Looking for scenes");
  try {
    let state = await api("scenes", { id: media.id });
    while (state.state === "running") {
      busy(state.message);
      await new Promise((r) => setTimeout(r, 200));
      if (preview !== request) return;
      state = await api("preview/" + state.id);
    }
    if (preview !== request || media !== current) return;
    if (state.state === "failed") throw new Error(state.error);
    if (state.state !== "done") return;
    for (const time of state.found) splitAt(time);
    changedParts();
    if (!state.found.length) notify("No cuts were found. This looks like one single scene.");
  } finally {
    if (preview === request) { preview = null; busy(""); }
  }
});

// --- Cropping and turning -------------------------------------------------------

const placing = () => cornering || cropping;
function stopPlacing() {
  if (cornering) editCorners(false);
  if (cropping) editCrop(false);
}
function editCrop(on) {
  cropping = on;
  if (on) {
    if (cornering) editCorners(false);
    cancelPreview();
    edits.crop ??= [0, 0, 1, 1];
    zoomTo("fit");
  } else if (!cropText(edits.crop)) edits.crop = null;
  canvas.style.cursor = "";
  saveEdits();
  refreshSettings();
  seek();
}
function changeFrame(turn, crop) {
  Object.assign(edits, { turn, crop });
  if (filmed) {   // its corners are somewhere else now
    filmed = null;
    if (batch) delete batch.screens[media.path];
  }
  saveEdits();
  cancelPreview();
  Object.assign(view, { x: 0, y: 0 });
  refreshSettings();
  seek();
  autoPreview();
}
function turnBy(degrees) {
  const [left, top, right, bottom] = edits.crop ?? [0, 0, 1, 1];
  const crop = degrees === 90 ? [1 - bottom, left, 1 - top, right] : [top, 1 - right, bottom, 1 - left];
  changeFrame((edits.turn + degrees + 360) % 360, edits.crop && crop);
}
$("turn-left").onclick = () => turnBy(-90);
$("turn-right").onclick = () => turnBy(90);
$("crop").onclick = () => { editCrop(!cropping); if (!cropping) autoPreview(); };
$("frame-reset").onclick = () => { if (cropping) editCrop(false); changeFrame(0, null); };
$("bars").onclick = attempt(async () => {
  const current = media;
  busy("Looking for black bars");
  let found;
  try { found = await api("bars", { id: media.id, turn: edits.turn, standard: reading().standard }); } finally { if (media === current) busy(""); }
  if (media !== current) return;
  if (cropping) editCrop(false);
  if (!found.crop) return notify("There are no black bars around this video.");
  notify("");
  changeFrame(edits.turn, found.crop.split(",").map(Number));
});

// --- Previews -----------------------------------------------------------------

let autoTimer;
function autoPreview() {
  clearTimeout(autoTimer);
  if (media && !placing() && $("live").checked) autoTimer = setTimeout(() => startPreview(0), 350);
}
$("live").onchange = () => { localStorage.setItem("upres.live", $("live").checked ? "1" : "0"); autoPreview(); };

function cancelPreview() {
  clearTimeout(autoTimer);
  unwatch();
  if (!preview) return;
  preview = null;
  busy("");
  api("preview/cancel", {}).catch(() => {});
}
$("busy-cancel").onclick = cancelPreview;

const startPreview = attempt(async (seconds) => {
  clearTimeout(autoTimer);
  notify("");
  stopPlacing();
  unwatch();
  const request = {};
  preview = request;
  busy("Starting");
  try {
    const hdr = await hdrCodec(seconds);
    if (preview !== request) return;
    let state = await api("preview", { id: media.id, settings: readSettings(), time: position(), seconds, hdr });
    while (state.state === "running") {
      if (preview !== request) return;
      busy(state.message);
      await new Promise((r) => setTimeout(r, seconds ? 250 : 60));
      if (preview !== request) return;
      state = await api("preview/" + state.id);
    }
    if (preview !== request) return;
    if (state.state === "failed") throw new Error(state.error);
    if (state.state !== "done") return;
    const base = `/api/preview/${state.id}/`;
    let next;
    if (seconds) {
      const stacked = await loadClip(base + "clip"), view = hdr && new HdrView(stacked, state.hybrid);
      next = { stacked, after: true, ...view && { hdr: view, layers: { view: view.canvas } } };
    } else if (hdr) {
      const [before, after] = await Promise.all([loadImage(base + "before"), loadImage(base + "after")]);
      next = { layers: { before, after }, after: true };
    } else {
      const [before, after] = await Promise.all([loadImage(base + "before"), loadImage(base + "after")]);
      next = { before, after };
    }
    if (preview !== request) return;
    stopVideo();
    if (next.layers) $("layers").replaceChildren(...Object.values(next.layers));
    shown = { ...next, width: state.width, height: state.height };
    if (seconds) playVideo();
    draw();
    markModelReady(seconds);
  } catch (e) {
    if (preview === request) throw e;
  } finally {
    if (preview === request) { preview = null; busy(""); }
  }
});
$("preview-frame").onclick = () => startPreview(0);
$("preview-clip").onclick = () => startPreview(3);

function markModelReady(clip) {
  const settings = readSettings(), model = app.models.find((m) => m.id === settings.model);
  if (model) model.ready = true;
  if (settings.faces) app.extras.faces.ready = true;
  if (settings.ai_deinterlace) app.extras.lines.ready = true;   // or it was not needed, which will not change
  if (clip && (settings.fps !== "source" || +settings.slow > 1)) app.extras.frames.ready = true;
  refreshSettings();
}

async function loadClip(url) {
  const video = document.createElement("video");
  Object.assign(video, { muted: true, loop: true, playsInline: true });
  video.src = URL.createObjectURL(await (await fetch(url)).blob());
  await new Promise((resolve, reject) => {
    video.onloadeddata = resolve;
    video.onerror = () => reject(new Error("Your browser cannot play the preview clip. Try Chrome or Edge."));
  });
  return video;
}
function playVideo() {
  const video = shown.stacked;
  $("play").hidden = false;
  video.play();
  $("play").textContent = "Pause";
  const tick = () => {
    if (shown?.stacked !== video) return;
    draw();
    video.requestVideoFrameCallback ? video.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
  };
  tick();
}
function stopVideo() {
  if (!shown?.stacked && !shown?.layers) return;
  if (shown.stacked) {
    shown.stacked.pause();
    URL.revokeObjectURL(shown.stacked.src);
  }
  shown.hdr?.close();
  $("layers").replaceChildren();
  shown = null;
  $("play").hidden = true;
}
function togglePlay() {
  const video = shown?.stacked;
  if (!video) return;
  const stop = !video.paused;
  stop ? video.pause() : video.play();
  $("play").textContent = stop ? "Play" : "Pause";
}

const hdrScreen = matchMedia("(dynamic-range: high)");
hdrScreen.onchange = () => { if (app) refreshSettings(); };
/** What to ask for so that a preview can be shown in HDR. Empty if it cannot, or need not. */
async function hdrCodec(clip) {
  if (!hdrScreen.matches || !(staysHdr() || !["off", "standard"].includes(readSettings().hdr))) return "";
  if (!clip) return "av1";    // a still has none, any will do
  const types = { av1: "av01.0.13M.10", h265: "hvc1.2.4.L153.B0" }, video = document.createElement("video");
  const codec = Object.keys(types).find((id) => video.canPlayType(`video/mp4; codecs="${types[id]}"`) === "probably");
  return codec && await prepareHdr() ? codec : "";
}
$("play").onclick = togglePlay;

// --- Comparing models -------------------------------------------------------------

let comparing = null; // { request, panes: [{ id, canvas, image, li }], width, height }
const look = { zoom: "fit", x: 0.5, y: 0.5 }; // the part of the picture that all panes show, as fractions

$("compare").onclick = () => {
  cancelPreview();
  stopPlacing();
  const current = formValues().model, likely = ["general", "detail", "video"];
  const start = [...new Set([current, ...likely])].filter((id) => app.models.some((m) => m.id === id)).slice(0, 3);
  let chosen = [];
  try { chosen = JSON.parse(localStorage.getItem("upres.compare")) ?? []; } catch { /* use the usual ones */ }
  if (chosen.length < 2) chosen = start;
  $("comparison-models").replaceChildren(...app.models.map((m) => {
    const label = Object.assign(document.createElement("label"), { className: "check", title: m.summary });
    const box = Object.assign(document.createElement("input"), { type: "checkbox", value: m.id, checked: chosen.includes(m.id), onchange: checkChoices });
    label.append(box, m.name + (m.ready ? "" : ` (downloads ${m.megabytes} MB)`));
    return label;
  }));
  $("panes").replaceChildren();
  comparing = null;
  $("comparison").showModal();
  checkChoices();
};

const chosenModels = () => [...$("comparison-models").querySelectorAll("input:checked")].map((box) => box.value);
function checkChoices() {
  const chosen = chosenModels();
  for (const box of $("comparison-models").querySelectorAll("input")) box.disabled = !box.checked && chosen.length >= 4;
  $("comparison-start").disabled = chosen.length < 2 || Boolean(comparing?.request);
  if (!comparing?.request) $("comparison-note").textContent = comparing ? comparing.hint : "Choose two to four models. Each one processes the frame you are looking at.";
}

function addPane(id, title) {
  const pane = document.createElement("div"), sheet = document.createElement("canvas"), about = document.createElement("div"), text = document.createElement("p");
  pane.className = "pane";
  about.className = "about";
  text.append(Object.assign(document.createElement("b"), { textContent: title }), " ", document.createElement("span"));
  about.append(text);
  pane.append(sheet, about);
  $("panes").append(pane);
  const entry = { id, canvas: sheet, pane, about, status: text.querySelector("span"), image: null };
  let last = null;
  const at = (e) => { const box = sheet.getBoundingClientRect(); return { x: (e.clientX - box.left) * ratio(), y: (e.clientY - box.top) * ratio() }; };
  sheet.onpointerdown = (e) => { last = at(e); sheet.setPointerCapture(e.pointerId); sheet.classList.add("panning"); };
  sheet.onpointermove = (e) => {
    if (!last || !comparing?.width) return;
    const p = at(e), scale = paneScale(sheet);
    look.x -= (p.x - last.x) / (comparing.width * scale);
    look.y -= (p.y - last.y) / (comparing.height * scale);
    last = p;
    drawPanes();
  };
  sheet.onpointerup = sheet.onpointercancel = () => { last = null; sheet.classList.remove("panning"); };
  sheet.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (!comparing?.width) return;
    const p = at(e), before = paneScale(sheet), after = Math.max(0.1, Math.min(8, before * Math.exp(-e.deltaY * 0.0015)));
    // What is under the pointer stays there.
    look.x += (p.x - sheet.width / 2) / comparing.width * (1 / before - 1 / after);
    look.y += (p.y - sheet.height / 2) / comparing.height * (1 / before - 1 / after);
    look.zoom = after;
    drawPanes();
  }, { passive: false });
  return entry;
}

const paneScale = (sheet) => look.zoom === "fit" ? Math.min(sheet.width / comparing.width, sheet.height / comparing.height) : look.zoom;

function drawPanes() {
  if (!comparing) return;
  for (const { canvas: sheet, image } of comparing.panes) {
    const box = sheet.getBoundingClientRect(), width = Math.round(box.width * ratio()), height = Math.round(box.height * ratio());
    if (sheet.width !== width || sheet.height !== height) Object.assign(sheet, { width, height });
    if (!image || !comparing.width) continue;
    const scale = paneScale(sheet), w = comparing.width * scale, h = comparing.height * scale, pen = sheet.getContext("2d");
    const within = (v, size, room) => size <= room ? 0.5 : Math.max(room / 2 / size, Math.min(1 - room / 2 / size, v));
    look.x = within(look.x, w, width);
    look.y = within(look.y, h, height);
    pen.clearRect(0, 0, width, height);
    pen.imageSmoothingEnabled = scale < 3;
    pen.imageSmoothingQuality = "high";
    pen.drawImage(image, width / 2 - look.x * w, height / 2 - look.y * h, w, h);
  }
  const listed = [...$("comparison-zoom").options].find((o) => o.value === String(look.zoom));
  $("comparison-zoom").querySelector("[data-custom]")?.remove();
  if (!listed || listed.dataset.custom) {
    const option = new Option(Math.round(look.zoom * 100) + "%", look.zoom);
    option.dataset.custom = "1";
    $("comparison-zoom").add(option);
  }
  $("comparison-zoom").value = String(look.zoom);
}
$("comparison-zoom").onchange = () => { look.zoom = $("comparison-zoom").value === "fit" ? "fit" : +$("comparison-zoom").value; drawPanes(); };
new ResizeObserver(drawPanes).observe($("panes"));

const long = (seconds) => seconds < 90 ? "a minute" : seconds < 5400 ? `${Math.round(seconds / 60)} minutes`
  : seconds < 36000 ? `${(seconds / 3600).toFixed(1)} hours` : `${Math.round(seconds / 3600)} hours`;

$("comparison-start").onclick = async () => {
  const names = chosenModels(), title = (id) => app.models.find((m) => m.id === id).name;
  localStorage.setItem("upres.compare", JSON.stringify(names));
  $("panes").replaceChildren();
  const current = comparing = { request: true, panes: [addPane("before", "Original"), ...names.map((id) => addPane(id, title(id)))], width: 0, height: 0, hint: "" };
  const columns = current.panes.length === 4 ? 2 : 3;
  Object.assign($("panes").style, { gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))`, gridAutoRows: "minmax(0, 1fr)" });
  const frames = keptSeconds() * media.fps;
  $("comparison-cancel").hidden = false;
  checkChoices();
  try {
    let state = await api("compare", { id: media.id, settings: readSettings(), time: position(), models: names });
    for (;;) {
      if (comparing !== current) return;
      $("comparison-note").textContent = state.state === "running" ? state.message : "";
      if (state.width) Object.assign(current, { width: state.width, height: state.height });
      for (const pane of current.panes) {
        const about = state.models.find((m) => m.id === pane.id);
        if (about?.error && !pane.failed) {
          pane.failed = true;
          pane.pane.classList.add("failed");
          pane.status.textContent = about.error;
        }
        if (pane.image || !state.files.includes(pane.id)) continue;
        pane.image = await loadImage(`/api/preview/${state.id}/${pane.id}`);
        if (comparing !== current) return;
        if (about) {
          app.models.find((m) => m.id === pane.id).ready = true;
          pane.status.textContent = `${about.fps < 10 ? about.fps.toFixed(about.fps < 1 ? 2 : 1) : Math.round(about.fps)} frames per second, about ${long(frames / about.fps)}` + (batch ? " for this video" : "");
          const use = Object.assign(document.createElement("button"), { type: "button", className: "primary", textContent: "Use this model" });
          use.onclick = () => {
            $("comparison").close();
            writeSettings({ model: pane.id });
            saveSettings();
            autoPreview();
          };
          pane.about.append(use);
        }
        drawPanes();
      }
      if (state.state !== "running") break;
      await new Promise((r) => setTimeout(r, 200));
      if (comparing !== current) return;
      state = await api("preview/" + state.id);
    }
    if (state.state === "failed") throw new Error(state.error);
    current.hint = "Scroll to zoom, drag to move. Times are estimates." + ([...rows.values()].some((r) => r.active) ? " They are longer now because an export is running." : "");
  } catch (e) {
    current.hint = e.message;
  } finally {
    if (comparing === current) {
      current.request = null;
      $("comparison-cancel").hidden = true;
      checkChoices();
    }
  }
};
function stopComparing() {
  if (!comparing?.request) return;
  api("preview/cancel", {}).catch(() => {});
}
$("comparison-cancel").onclick = stopComparing;
$("comparison-close").onclick = () => $("comparison").close();
$("comparison").onclose = () => {
  stopComparing();
  comparing = null;
  $("panes").replaceChildren();
  refreshSettings();
};

// --- Watching an export ----------------------------------------------------------

let watching = null; // { id, path, number, width, over, nudge }: the export in the viewer
const LIVE_GAP = 40; // milliseconds between pictures, so a fast export does not spend its time drawing

/** How many pixels across the viewer can show, in steps so that zooming does not ask again at every notch. */
function usefulWidth() {
  if (!shown?.live) return canvas.width;
  return Math.min(shown.width, 320 * Math.ceil(layout().w / 320));
}

/** Ask for the current picture again when it is now shown larger than it was sent. */
function sharpen() {
  if (watching?.number && shown?.live && usefulWidth() > watching.width) watching.nudge();
}

function unwatch() {
  if (!watching) return;
  const { nudge } = watching;
  watching = null;
  nudge();
  $("watch").hidden = true;
  refreshJobs().catch(() => {});
}
$("watch-stop").onclick = () => { unwatch(); seek(); };

async function watch(job) {
  stopPlacing();
  cancelPreview();
  const current = watching = { id: job.id, path: job.path, number: 0, width: 0, over: false, nudge() {} };
  showWatched(job);
  while (watching === current) {
    if (document.hidden) {
      await new Promise((go) => { current.nudge = go; document.addEventListener("visibilitychange", go, { once: true }); });
      continue;
    }
    const began = performance.now(), width = usefulWidth();
    const after = width > current.width ? 0 : current.number;
    const stop = new AbortController();
    current.nudge = () => stop.abort();
    let next;
    try {
      const response = await fetch(`/api/jobs/${job.id}/live?after=${after}&width=${width}`, { signal: stop.signal });
      const value = (name) => +response.headers.get("X-" + name);
      if (!response.ok) current.over = true;
      else if (!value("Number")) current.over = Boolean(value("Over"));
      else {
        const body = await response.blob(), split = value("Split");
        const [before, picture] = await Promise.all([body.slice(0, split, "image/jpeg"), body.slice(split, body.size, "image/jpeg")].map((b) => createImageBitmap(b)));
        next = { live: true, before, after: picture, width: value("Width"), height: value("Height"), number: value("Number"), time: value("Time") };
      }
    } catch (e) {
      if (e.name === "AbortError") continue;
      current.over = true;
    }
    if (watching !== current) { next?.before.close(); next?.after.close(); return; }
    if (next) {
      stopVideo();
      const old = shown;
      shown = next;
      Object.assign(current, { number: next.number, width });
      if (media.path === current.path && next.time >= 0) { $("time").value = next.time; showClock(); }
      draw();
      if (old?.live) { old.before.close(); old.after.close(); }
      await new Promise((go) => setTimeout(go, LIVE_GAP - (performance.now() - began)));
    } else if (current.over) {
      // The last picture stays, and can still be zoomed into.
      await new Promise((go) => { current.nudge = go; });
    }
  }
}

function showWatched(job) {
  const active = job.state === "waiting" || job.state === "running";
  $("watch").hidden = !active;
  $("watch-text").textContent = (job.path === media.path && !job.joined ? "" : (job.joined ? job.name : job.source) + ": ") + (job.state === "waiting" && !job.paused ? "Starting" : jobStatus(job));
}

/** Keep up with the queue: move on to the next export, or go back to the video if this one stopped. */
function followJobs(jobs) {
  const job = watching && jobs.find((j) => j.id === watching.id);
  if (!watching) return;
  if (job) showWatched(job);
  if (job?.state === "waiting" || job?.state === "running") return;
  const next = jobs.find((j) => j.state === "running");
  if (next) watch(next);
  else if (job?.state === "cancelled" || job?.state === "failed") { unwatch(); seek(); }
}

// --- Sound --------------------------------------------------------------------

let playing = null; // { context, gains }
const SOUND_SECONDS = 8;

function stopListening() {
  playing?.context.close();
  playing = null;
  $("listen").textContent = "Listen";
  $("hear-original").hidden = true;
}
function mixSound() {
  const original = $("hear-original").querySelector("input").checked;
  playing?.gains.forEach((gain, i) => gain.gain.setTargetAtTime((i === 0) === original ? 1 : 0, playing.context.currentTime, 0.01));
}
$("hear-original").onchange = mixSound;

// --- Sound from another file ---

const noRepairs = { hiss: 0, hum: false, echo: 0, level: 0 };
const isSound = (file) => file.type.startsWith("audio/") || /\.(m4a|mp3|wav|flac|aac|ogg|opus|wma|ac3|eac3|dts|mka)$/i.test(file.name);

/** Use the sound of another file, given by its ``path``, or as a ``file`` from the browser. */
async function swapSound({ path, file }) {
  if (!media) throw new Error("Open the video first, and then the better recording of its sound.");
  if (!media.audio) throw new Error("This video has no sound, so there is nothing to compare with.");
  const current = media, request = {};
  cancelPreview();
  stopListening();
  notify("");
  preview = request;
  busy("Reading the sound");
  try {
    let state = await (file ? send(file, "sound/upload", new URLSearchParams({ id: media.id })) : api("sound", { id: media.id, path }));
    while (state.state === "running") {
      busy(state.message);
      await new Promise((r) => setTimeout(r, 200));
      if (preview !== request) return;
      state = await api("preview/" + state.id);
    }
    if (preview !== request || media !== current) return;
    if (state.state === "failed") throw new Error(state.error);
    if (state.state !== "done") return;
    edits.sound = { text: state.found.sound, name: state.found.name, covers: state.found.covers };
    saveEdits();
    writeSettings(noRepairs);     // they were for the old sound
    saveSettings();
  } finally {
    if (preview === request) { preview = null; busy(""); }
  }
}
$("sound-choose").onclick = () => program ? program.postMessage(`sound ${media?.folder ?? ""}`) : $("sound-file").click();
$("sound-file").onchange = attempt(async () => {
  const [file] = $("sound-file").files;
  $("sound-file").value = "";
  if (file) await swapSound({ file });
});
$("sound-remove").onclick = () => {
  edits.sound = null;
  stopListening();
  saveEdits();
  refreshSettings();
};

$("listen").onclick = attempt(async () => {
  if (playing) return stopListening();
  const current = playing = { context: new AudioContext(), gains: [] };
  $("listen").textContent = "Preparing";
  try {
    let state = await api("preview", { id: media.id, settings: readSettings(), time: position(), seconds: SOUND_SECONDS, sound: true });
    while (state.state === "running") {
      await new Promise((r) => setTimeout(r, 100));
      if (playing !== current) return;
      state = await api("preview/" + state.id);
    }
    if (state.state !== "done") throw new Error(state.error || "The sound preview was cancelled.");
    const tracks = await Promise.all(["before", "after"].map(async (name) =>
      current.context.decodeAudioData(await (await fetch(`/api/preview/${state.id}/${name}`)).arrayBuffer())));
    if (playing !== current) return;
    // Both play together and only their volumes change, so switching never loses the place.
    const start = current.context.currentTime + 0.05;
    current.gains = tracks.map((buffer, i) => {
      const source = new AudioBufferSourceNode(current.context, { buffer, loop: true });
      const gain = new GainNode(current.context, { gain: i });
      source.connect(gain).connect(current.context.destination);
      source.start(start);
      return gain;
    });
    $("hear-original").querySelector("input").checked = false;
    $("hear-original").hidden = false;
    $("listen").textContent = "Stop";
  } catch (e) {
    if (playing === current) { stopListening(); throw e; }
  }
});

$("analyze").onclick = attempt(async () => {
  const button = $("analyze"), current = media;
  button.disabled = true;
  button.textContent = "Measuring";
  try {
    const [part] = selectedParts(), only = part.own ? { start: part.start, end: part.end } : {};   // a part with its own settings is judged by itself
    const result = await api("analyze", { id: media.id, corners: cornerText(), shape: form.elements.shape.value, ...reading(), ...only });
    if (media !== current) return;
    $("findings").textContent = "Found: " + result.findings.join(", ").toLowerCase() + ".";
    $("findings").hidden = false;
    writeSettings({ ...result.settings, ...(edits.sound && noRepairs) });
    saveSettings();
    autoPreview();
  } finally {
    button.disabled = false;
    button.textContent = "Suggest settings";
  }
});

// --- Exports ------------------------------------------------------------------

form.onsubmit = attempt(async (e) => {
  e.preventDefault();
  if (!media) return;
  const waiting = [...rows.values()].some((row) => row.active);
  let job;
  if (batch) {
    // Each video goes next to its original unless another folder was chosen.
    const folder = $("folder").value.trim(), corners = {}, changes = {};
    for (const { path } of batch.videos) if (allEdits[path]) changes[path] = editsToSend(allEdits[path]);
    for (const [path, screen] of Object.entries(batch.screens)) corners[path] = cornerText(screen);
    [job] = await api("jobs/batch", {
      paths: batch.videos.map((v) => v.path), folder: folder === defaultFolder ? "" : folder,
      settings: { ...common, ...(hasScreens() ? {} : { banding: 0, screen_color: 0, room_light: 0, edges: 0, shape: "auto", follow: true }) },
      corners, filmed: hasScreens(), suggest: $("batch-suggest").checked, edits: changes, join: $("batch-join").checked,
    });
    batch = null;
    showBatch();
  } else {
    job = await api("jobs", { id: media.id, settings: exportSettings(), folder: $("folder").value.trim() });
  }
  notify("");
  if (!waiting) watch(job);
  await refreshJobs();
  if (rows.get(job.id)?.paused) notify("Exports are paused, so this one waits. Press Resume in the list below to start.");
});

function jobStatus(job) {
  switch (job.state) {
    case "waiting": {
      const done = job.done && job.total ? `${Math.floor(100 * job.done / job.total)}%` : "";
      return job.paused ? (done ? `Paused at ${done}` : "Paused") : "Waiting for earlier exports" + (done && `, ${done} done`);
    }
    case "running": {
      if (job.pausing) return "Pausing";
      if (job.message !== "Processing") return job.message;
      const left = job.eta == null ? "" : `, ${clock(job.eta)} left`;
      return `${Math.floor(100 * job.done / job.total)}%, ${job.fps.toFixed(1)} frames per second${left}`;
    }
    case "done": return `Saved to ${job.target}`;
    case "cancelled": return "Cancelled";
    default: return job.error;
  }
}

const rows = new Map();
function jobRow(id) {
  const li = document.createElement("li");
  li.innerHTML = `<img class="thumb" alt=""><div><p class="name"></p><progress max="1"></progress><p class="status"></p></div><div class="group"></div>`;
  const button = (label, action) => {
    const b = Object.assign(document.createElement("button"), { className: "quiet", textContent: label, type: "button" });
    b.onclick = attempt(async () => { await api(`jobs/${id}/${action}`, {}); await refreshJobs(); });
    li.lastElementChild.append(b);
    return b;
  };
  const live = Object.assign(document.createElement("button"), { className: "quiet", textContent: "Watch", type: "button" });
  li.lastElementChild.append(live);
  return { li, live, buttons: { retry: button("Try again", "retry"), cancel: button("Cancel", "cancel"), play: button("Play", "play"), show: button("Show in folder", "show"), remove: button("Remove", "remove") } };
}

let wasWorking = false;

/** What is running first, then what comes next, then what is finished, newest first. */
function arrangeJobs(jobs) {
  const running = jobs.filter((j) => j.state === "running"), waiting = jobs.filter((j) => j.state === "waiting");
  const over = jobs.filter((j) => !running.includes(j) && !waiting.includes(j)), left = running.length + waiting.length;
  const wanted = [...running, ...waiting, ...over.reverse()].map((j) => rows.get(j.id).li);
  if (wanted.some((li, i) => $("jobs").children[i] !== li)) $("jobs").replaceChildren(...wanted);
  const count = (state) => over.filter((j) => j.state === state).length;
  $("queue-text").textContent = [`${count("done")} of ${jobs.length} exported`,
    count("failed") && `${count("failed")} failed`, count("cancelled") && `${count("cancelled")} cancelled`].filter(Boolean).join(", ");
  $("cancel-all").hidden = left < 2;
  const paused = [...running, ...waiting].some((j) => j.paused);
  $("pause").hidden = !left;
  $("pause").textContent = paused ? "Resume" : "Pause";
  $("pause").className = paused ? "primary" : "quiet";
  $("pause").onclick = attempt(async () => { await api(paused ? "jobs/resume" : "jobs/pause", {}); await refreshJobs(); });
  $("clear-finished").hidden = over.length < 2;
  $("sleep-row").hidden = !program || !left;
}
$("cancel-all").onclick = attempt(async () => { await api("jobs/clear", { finished: false }); await refreshJobs(); });
$("clear-finished").onclick = attempt(async () => { await api("jobs/clear", { finished: true }); await refreshJobs(); });

// Sleeping afterwards. The time is checked against the clock because hidden windows get slow timers.
let sleepTimer;
function finishedAll(jobs) {
  $("sleep").checked = false;
  if (!jobs.some((j) => j.state === "done")) return; // everything was cancelled or failed, so someone should look
  const until = Date.now() + 60_000;
  const tick = () => {
    const left = Math.ceil((until - Date.now()) / 1000);
    $("sleeping-time").textContent = Math.max(0, left);
    if (left <= 0) sleepNow();
  };
  tick();
  $("sleeping").showModal();
  sleepTimer = setInterval(tick, 500);
}
const sleepNow = () => { $("sleeping").close(); program.postMessage("sleep"); };
$("sleeping").onclose = () => clearInterval(sleepTimer);
$("sleep-now").onclick = sleepNow;
$("stay-awake").onclick = () => $("sleeping").close();

let jobTimer;
async function refreshJobs() {
  clearTimeout(jobTimer);
  const jobs = await api("jobs");
  $("queue").hidden = !jobs.length;
  for (const [id, row] of rows) if (!jobs.some((j) => j.id === id)) { row.li.remove(); rows.delete(id); }
  for (const job of jobs) {
    let row = rows.get(job.id);
    if (!row) { row = jobRow(job.id); rows.set(job.id, row); }
    const { li, live, buttons } = row, active = job.state === "waiting" || job.state === "running";
    row.active = active;
    row.paused = job.paused;
    live.hidden = job.state !== "running" || !media || watching?.id === job.id;
    live.onclick = () => watch(job).catch((e) => notify(e.message));
    li.className = job.state;
    li.querySelector(".name").textContent = job.name;
    const slowest = job.state === "running" && job.message === "Processing" && !job.pausing && job.steps.length && job.done > 50;
    li.querySelector(".status").textContent = jobStatus(job) + (slowest ? `. Slowest step: ${job.steps[0][0]}` : "");
    li.querySelector(".status").title = job.steps?.length ? "Time per frame. All steps work at the same time, and the first one holds the others up.\n" + job.steps.filter(([, time]) => time >= 1).map(([name, time]) => `${name}: ${Math.round(time)} ms`).join("\n") : "";
    const bar = li.querySelector("progress");
    bar.hidden = job.state !== "running" && !(job.state === "waiting" && job.done);
    bar.value = job.total ? job.done / job.total : 0;
    if (job.thumbnail && (job.state === "running" || !li.querySelector("img").src)) {
      li.querySelector("img").src = `/api/jobs/${job.id}/thumbnail?${job.done}`;
    }
    buttons.cancel.hidden = !active;
    buttons.retry.hidden = job.state !== "failed";
    buttons.play.hidden = buttons.show.hidden = job.state !== "done";
    buttons.remove.hidden = active;
  }
  arrangeJobs(jobs);
  followJobs(jobs);
  // Paused exports do not hold up the computer's sleep, and pausing is not the same as being finished.
  const paused = jobs.some((j) => j.paused);
  const working = jobs.some((j) => j.state === "running" || j.state === "waiting" && !j.paused);
  if (!working && !paused && wasWorking && $("sleep").checked) finishedAll(jobs);
  wasWorking = working || paused && wasWorking;
  program?.postMessage("busy " + Number(working)); // ask before closing, and keep the computer awake
  if (working) {
    jobTimer = setTimeout(() => refreshJobs().catch((e) => notify(e.message)), 500);
  }
}

// --- Updates --------------------------------------------------------------------

const DAY = 86_400_000;
let updating = false;   // whether its state is being followed

function showUpdate(state) {
  const { found, repository, version } = state, working = state.state === "checking" || state.state === "downloading";
  $("version").hidden = !state.possible;
  $("version").textContent = found ? `Update to ${found.version}` : `Version ${version}`;
  $("version").className = found ? "primary" : "quiet";
  $("update-text").textContent = state.state === "checking" ? "Looking for updates"
    : state.state === "downloading" ? state.message || "Downloading"
    : state.state === "ready" ? `Version ${found.version} is ready. Upres closes, installs it and starts again. Unfinished exports pause and can carry on afterwards.`
    : found ? `Version ${found.version} is available. You have ${version}.`
    : state.checked && repository && !state.error ? `You have version ${version}, which is the newest.`
    : `You have version ${version}.`;
  $("update-notes").hidden = !found?.notes;
  $("update-notes").textContent = found?.notes ?? "";
  $("update-error").hidden = !state.error;
  $("update-error").textContent = state.error;
  $("update-go").hidden = !found || working;
  $("update-go").textContent = state.state === "ready" ? "Install and restart" : found ? `Download, ${bytes(found.size)}` : "";
  $("update-go").onclick = () => tellUpdate(state.state === "ready" ? "install" : "download");
  $("update-cancel").hidden = state.state !== "downloading";
  $("update-file").disabled = working;
  if (document.activeElement !== $("update-page")) $("update-page").value = repository && "github.com/" + repository;
  if (!working || updating) return;
  updating = true;
  setTimeout(async () => { updating = false; showUpdate(await api("update")); }, 300);
}
async function tellUpdate(action, body = {}) {
  try {
    showUpdate(await api("update/" + action, body));
    return true;
  } catch (e) {
    $("update-error").textContent = e.message;
    $("update-error").hidden = false;
  }
}
async function useUpdate(path) {
  if (!$("update").open) $("update").showModal();
  $("update-text").textContent = "Checking the file";
  $("update-error").hidden = true;
  if (!await tellUpdate("use", { path })) $("update-text").textContent = `You have version ${app.version}.`;
}
async function showVersion() {
  if (!program) return;
  const state = await api("update");
  showUpdate(state);
  if (state.repository && Date.now() - (localStorage.getItem("upres.checked") ?? 0) > DAY) {
    localStorage.setItem("upres.checked", Date.now());
    showUpdate(await api("update/check", {}));
  }
}
$("version").onclick = () => $("update").showModal();
$("update-close").onclick = () => $("update").close();
$("update-cancel").onclick = () => tellUpdate("cancel");
$("update-file").onclick = () => program.postMessage("update");
$("update-form").onsubmit = async (e) => {
  e.preventDefault();
  if (await tellUpdate("repository", { repository: $("update-page").value }) && $("update-page").value.trim()) tellUpdate("check");
};

// --- Keyboard -----------------------------------------------------------------

addEventListener("keydown", (e) => {
  if (!media || document.querySelector("dialog[open]") || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target.matches("input[type=text], select, button") || (e.target.matches("input[type=range]") && e.target.id !== "time")) return;
  const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
  if (step) {
    e.preventDefault();
    $("time").value = position() + step * (e.shiftKey ? 1 : 1 / media.fps);
    $("time").dispatchEvent(new Event("input"));
  } else if (e.key === " ") { e.preventDefault(); togglePlay(); }
  else if (e.key === "p") startPreview(0);
  else if (e.key === "s") { if ($("split").offsetParent) $("split").click(); }
  else if (e.key === "Delete") { if (!$("leave-out").hidden) $("leave-out").click(); }
  else if (e.key === "PageUp" || e.key === "PageDown") { e.preventDefault(); goToPart(selected.from + (e.key === "PageUp" ? -1 : 1)); }
  else if (e.key === "b" && !holding) { holding = true; draw(); }
});
addEventListener("keyup", (e) => { if (e.key === "b") { holding = false; draw(); } });

// --- Start --------------------------------------------------------------------

attempt(async () => {
  try {
    app = await api("state");
  } catch (e) {
    $("empty-text").textContent = "Upres could not start";
    throw e;
  }
  const gpu = app.devices[0].id !== "cpu";
  $("device").textContent = gpu ? app.devices[0].name : "Running on CPU";
  showModels(app.models);
  for (const c of app.codecs) form.elements.codec.add(new Option(c.name, c.id));
  $("live").checked = (localStorage.getItem("upres.live") ?? (gpu ? "1" : "0")) === "1";
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem("upres.settings")) || {}; } catch { /* start fresh */ }
  // Who has used Upres before keeps seeing everything.
  useView(localStorage.getItem("upres.view") ?? (Object.keys(saved).length ? "advanced" : "basic"));
  writeSettings({ ...app.defaults, ...saved });
  if (app.problem) notify(app.problem);
  $("empty-text").textContent = program ? "Drop videos or a folder here" : "Drop a video here";
  for (const id of ["open", "open2", "open-folder", "open-folder2"]) $(id).disabled = false;
  await refreshJobs();
  program?.postMessage("ready");
  showVersion().catch(() => {});
})();
