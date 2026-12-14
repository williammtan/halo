"use strict";

// OpenRocket competition benchmark viewer: one page with a leaderboard and a review of each rollout.
// Data comes from data/index.json and data/rollouts/<model>/<brief>.{json,svg,glb}, written by `openrocket-env site`.
// Every model-written string is inserted as text, never as HTML.

const app = document.getElementById("app");
const SVG_NS = "http://www.w3.org/2000/svg";
const DRAWING_ATTRIBUTES = {
  svg: ["viewBox", "class"],
  g: ["class"],
  path: ["d", "data-kind"],
  circle: ["cx", "cy", "r"],
  title: [],
};
let index = null;
// Frees the WebGL view of the rollout that is on screen, if it has one.
let disposeModel = null;
// Counts page changes, so a page that finishes loading after a later one is dropped.
let routeId = 0;

// ---------- small DOM helpers ----------

function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") el.className = value;
    else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

function s(tag, attrs, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value !== null && value !== undefined) el.setAttribute(key, value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

function fmt(value, digits = 3) {
  if (value === null || value === undefined || value === "") return "–";
  if (typeof value !== "number") return String(value);
  if (!Number.isFinite(value)) return "–";
  const magnitude = Math.abs(value);
  if (magnitude !== 0 && (magnitude >= 1e5 || magnitude < 1e-3)) return value.toExponential(2);
  const decimals = magnitude >= 100 ? 0 : magnitude >= 10 ? 1 : Math.min(digits, 3);
  return value.toFixed(decimals).replace(/\.0+$|(\.\d*[1-9])0+$/, "$1");
}

function humanize(id) {
  return String(id).replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
}

const STATUS = {
  completed: ["s-completed", "Legal and safe", "The design follows the rules of the brief, and the flight passes every safety check."],
  unsafe: ["s-unsafe", "Unsafe", "The design follows the rules of the brief. The flight fails one or more safety checks."],
  illegal: ["s-illegal", "Illegal", "The design breaks one or more rules of the brief."],
  unparseable: ["s-error", "Unparseable", "The submission is not a design that the grader can read."],
  invalid_design: ["s-error", "Invalid design", "The design does not follow the design format."],
  build_error: ["s-error", "Build error", "OpenRocket could not build the design."],
  no_submission: ["s-none", "No submission", "The model submitted no design."],
};

// One drawing for each status class, on a 16 by 16 grid. The CSS sets the stroke and the colour.
const STATUS_ICON = {
  "s-completed": () => [s("circle", { cx: 8, cy: 8, r: 6.25 }), s("path", { d: "M5.2 8.3l1.9 1.9 3.7-4.1" })],
  "s-unsafe": () => [s("path", { d: "M8 2.3l6.2 10.9H1.8z" }), s("path", { d: "M8 6.6v2.9" }), s("circle", { class: "dot", cx: 8, cy: 11.3, r: 0.8 })],
  "s-illegal": () => [s("circle", { cx: 8, cy: 8, r: 6.25 }), s("path", { d: "M3.6 3.6l8.8 8.8" })],
  "s-error": () => [s("path", { d: "M8 1.6l5.5 3.2v6.4L8 14.4l-5.5-3.2V4.8z" }), s("path", { d: "M6.1 6.1l3.8 3.8M9.9 6.1l-3.8 3.8" })],
  "s-none": () => [s("circle", { cx: 8, cy: 8, r: 6.25, "stroke-dasharray": "2.2 2.7" }), s("path", { d: "M5.6 8h4.8" })],
};

function statusInfo(status) {
  return Object.hasOwn(STATUS, status) ? STATUS[status] : ["s-error", humanize(status || "error"), "The run ended with an error."];
}

// The marks of the 3D view's controls, drawn like the status marks.
const VIEW_ICON = {
  zoomIn: "M8 3v10M3 8h10",
  zoomOut: "M3 8h10",
  reset: "M2 8a6 6 0 1 0 6-6 6.5 6.5 0 0 0-4.5 1.83L2 5.33M2 2v3.33h3.33",
  seeThrough: "M1.5 8s2.4-4.5 6.5-4.5S14.5 8 14.5 8s-2.4 4.5-6.5 4.5S1.5 8 1.5 8zM10 8a2 2 0 1 1-4 0 2 2 0 0 1 4 0z",
  fullEnter: "M10 2h4v4M6 14H2v-4M14 2 9.5 6.5M2 14l4.5-4.5",
  fullExit: "M14 6h-4V2M2 10h4v4M10 6l4.5-4.5M6 10l-4.5 4.5",
  play: "M5 3.5v9l7-4.5z",
  stop: "M4.5 4.5h7v7h-7z",
  close: "M4 4l8 8M12 4l-8 8",
  status: "M8 1.8 3 3.8v3.7c0 3.1 2.1 5.6 5 6.7 2.9-1.1 5-3.6 5-6.7V3.8z",
  quality: "M2.5 11.5a5.5 5.5 0 1 1 11 0M8 11.5l2.8-3.6",
  reward: "M8 2l1.8 3.7 4.1.6-3 2.9.7 4.1L8 11.4l-3.6 1.9.7-4.1-3-2.9 4.1-.6z",
  summary: "M2.5 2.5H7V7H2.5zM9 2.5h4.5V7H9zM2.5 9H7v4.5H2.5zM9 9h4.5v4.5H9z",
  model: "M8 1.8l5.5 3.1v6.2L8 14.2l-5.500-3.100V4.900zM2.500 4.900 8 8l5.500-3.100M8 8v6.200",
  rocket: "M8 1.500c2 1.800 3 4.200 3 6.800V11H5V8.300c0-2.600 1-5 3-6.800zM5 8.500l-2.500 3v2L5 12.200M11 8.500l2.500 3v2L11 12.200M7 13.500h2",
  checks: "M2.500 4.500l1.300 1.300 2.200-2.600M8.500 4.500h5M2.500 10.500l1.300 1.300 2.200-2.600M8.500 10.500h5",
  flight: "M2 2v12h12M4.500 11l3-4 2.500 2 3.500-5",
  trajectory: "M1.5 13.5h13M3 13.5C4.5 6.5 6.4 3.5 8 3.5s3.5 3 5 10",
  design: "M6 2.500c-1.500 0-2 .700-2 2v1.700c0 1-.500 1.800-1.500 1.800 1 0 1.500.800 1.500 1.800v1.700c0 1.300.500 2 2 2M10 2.500c1.500 0 2 .700 2 2v1.700c0 1 .500 1.800 1.500 1.800-1 0-1.500.800-1.500 1.800v1.700c0 1.300-.500 2-2 2",
};

function viewIcon(name) {
  return s("svg", { class: "status-icon", viewBox: "0 0 16 16", "aria-hidden": "true" }, s("path", { d: VIEW_ICON[name] }));
}

function statusIcon(cls) {
  return s("svg", { class: "status-icon", viewBox: "0 0 16 16", "aria-hidden": "true" }, STATUS_ICON[cls]());
}

// The mark shows the icon and the name of the status. A hover, a tap or keyboard focus shows the definition. "Legal and
// safe" needs no definition, so it is plain text with no tooltip.
function statusMark(status) {
  const [cls, label, meaning] = statusInfo(status);
  if (status === "completed") return h("span", { class: `status ${cls}` }, statusIcon(cls), label);
  // The mark carries its own meaning for a screen reader. The shared tooltip box is only for the eye.
  const name = `${label}. ${meaning}`;
  return withTip(h("button", { type: "button", class: `status ${cls}`, "aria-label": name }, statusIcon(cls), label), label, [meaning]);
}

async function getJSON(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}

// ---------- tooltip ----------

// One tooltip serves every status mark. It sits on the body with a fixed position, so the grid's scroll box cannot clip
// it.
const tips = new WeakMap();
// Every mark with a tooltip carries the text of the tooltip in its aria-label, so a screen reader skips the box.
const tipBox = h("div", { class: "tip", id: "tip", "aria-hidden": "true" });
let tipTarget = null;
// A tooltip that keyboard focus opened stays until the focus moves, a press anywhere but on its own button, Escape, a
// scroll out of view or a hover on another mark.
let tipByFocus = false;
// The mark whose tooltip Escape closed. Its tooltip stays closed until the pointer leaves the mark.
let tipClosed = null;
// The space between a mark and its tooltip. The caret fills the first 6px of it.
const TIP_GAP = 16;
document.body.append(tipBox);

function withTip(el, title, lines) {
  tips.set(el, [title, lines]);
  el.setAttribute("data-tip", "");
  return el;
}

function showTip(target, byFocus = false) {
  const [title, lines] = tips.get(target);
  if (target !== tipTarget) restartTip();
  tipTarget = target;
  tipByFocus = byFocus;
  tipClosed = null;
  tipBox.replaceChildren(h("strong", {}, title), ...lines.map((line) => h("span", {}, line)));
  fitTip();
  placeTip();
  tipBox.classList.add("shown");
}

// A tooltip for a new mark opens from the closed state each time. A copy of the old tooltip closes at the old mark, so
// a move from one mark to the next shows one tooltip that goes and one that comes.
function restartTip() {
  const now = getComputedStyle(tipBox);
  if (now.visibility !== "hidden") {
    const ghost = tipBox.cloneNode(true);
    ghost.removeAttribute("id");
    // The copy starts from the look of the box at this moment, which can be the middle of an animation. A box that
    // closes has no class "shown", so the copy also needs the visibility, or it never shows.
    Object.assign(ghost.style, { opacity: now.opacity, scale: now.scale, filter: now.filter, visibility: "visible" });
    // The copy goes before the box, so the new tooltip draws on top of the old one.
    tipBox.before(ghost);
    // The browser must see the start state before the change, or it runs no transition.
    ghost.getBoundingClientRect();
    Object.assign(ghost.style, { opacity: "", scale: "", filter: "", visibility: "" });
    ghost.classList.remove("shown");
    // The time is the close transition of .tip in style.css.
    setTimeout(() => ghost.remove(), 150);
  }
  tipBox.style.transition = "none";
  tipBox.classList.remove("shown");
  // The read applies the closed state with no transition.
  tipBox.getBoundingClientRect();
  tipBox.style.transition = "";
}

// Wrapped text leaves the box at its full width, so set the width to the longest line.
function fitTip() {
  // Measure at the corner, so the right edge of the window cannot squeeze the box.
  tipBox.style.left = "0";
  tipBox.style.top = "0";
  tipBox.style.width = "";
  // The open animation scales the box, so the measured widths go back to layout pixels.
  const scale = parseFloat(getComputedStyle(tipBox).scale) || 1;
  const range = document.createRange();
  let text = 0;
  for (const line of tipBox.children) {
    range.selectNodeContents(line);
    for (const rect of range.getClientRects()) text = Math.max(text, rect.width);
  }
  tipBox.style.width = `${Math.ceil(text / scale)}px`;
}

// A font that loads late changes the width of the text, so an open tooltip takes its size and place again.
document.fonts.addEventListener("loadingdone", () => {
  if (!tipTarget) return;
  fitTip();
  placeTip();
});

function placeTip() {
  const box = tipTarget.getBoundingClientRect();
  const width = tipBox.offsetWidth;
  const height = tipBox.offsetHeight;
  const left = Math.max(8, Math.min(box.left + box.width / 2 - width / 2, document.documentElement.clientWidth - width - 8));
  // The tooltip goes above the target; with no room there it goes below, and it stays in the window.
  const above = box.top - height - TIP_GAP >= 8;
  const below = Math.min(box.bottom + TIP_GAP, document.documentElement.clientHeight - height - 8);
  const top = above ? box.top - height - TIP_GAP : Math.max(8, below);
  tipBox.style.left = `${left}px`;
  tipBox.style.top = `${top}px`;
  // The caret points at the centre of the target and stays clear of the round corners.
  const caret = Math.max(12, Math.min(box.left + box.width / 2 - left, width - 12));
  tipBox.style.setProperty("--caret-x", `${caret}px`);
  tipBox.classList.toggle("below", !above);
}

// After a scroll the tooltip follows its target. It hides when the target leaves the view or goes under another box.
function followTip() {
  if (!tipTarget) return;
  const box = tipTarget.getBoundingClientRect();
  const hit = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
  if (hit && tipTarget.contains(hit)) placeTip();
  else hideTip();
}

function hideTip() {
  tipTarget = null;
  tipByFocus = false;
  tipBox.classList.remove("shown");
}

function tipTargetOf(event) {
  const target = event.target instanceof Element ? event.target.closest("[data-tip]") : null;
  return target && tips.has(target) ? target : null;
}

// The tooltip shows at once on a hover and hides at once when the pointer leaves the mark. It never takes the pointer.
document.addEventListener("pointerover", (event) => {
  // A finger has no hover: the pointerover of a tap would only flash the tooltip.
  if (event.pointerType === "touch") return;
  const target = tipTargetOf(event);
  if (target !== tipClosed) tipClosed = null;
  if (target === tipTarget || (target && target === tipClosed) || (!target && tipByFocus)) return;
  if (target) showTip(target);
  else hideTip();
});
// A press on a status mark or a legend mark shows its tooltip and a press in any other place hides it. This serves the
// touch screen, where the legend marks under the grid define the grid marks. The press is the pointerdown: iOS sends no
// click for a tap on plain content.
document.addEventListener("pointerdown", (event) => {
  const target = tipTargetOf(event);
  const mark = target?.matches("button") ? target : null;
  if (!mark) hideTip();
  else if (mark !== tipTarget) showTip(mark);
});
// Only keyboard focus shows a tooltip here. The focus that a tap or a click gives a grid link would flash it.
document.addEventListener("focusin", (event) => {
  const target = tipTargetOf(event);
  if (target?.matches(":focus-visible")) showTip(target, true);
});
// Only the loss of focus on the tooltip's own mark hides it. A press on a mark moves the focus from another element,
// and that must not hide the tooltip the press showed.
document.addEventListener("focusout", (event) => {
  if (event.target === tipTarget) hideTip();
});
// Only a mouse leaves the window. A finger sends a pointerleave after each tap, and that must not hide the tooltip.
document.documentElement.addEventListener("pointerleave", (event) => {
  if (event.pointerType === "mouse" && !tipByFocus) hideTip();
});
// Enter or Space on a status mark or a legend mark sends a click with no pointer. It shows the tooltip again after
// Escape closed it.
document.addEventListener("click", (event) => {
  const target = event.detail === 0 ? tipTargetOf(event) : null;
  if (target?.matches("button")) showTip(target, true);
});
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  const closed = tipTarget;
  hideTip();
  tipClosed = closed;
});
// Capture also catches the scroll of the grid's own scroll box.
window.addEventListener("scroll", followTip, { passive: true, capture: true });

// ---------- page layout ----------

// One colour per model family, so a family reads as one across every chart. The family is the first word of the
// label (Claude, Gemini). The provider field cannot give the family, because it names the route, such as OpenRouter.
// Every colour has at least 3:1 contrast on the white card.
const MAKER_COLORS = ["#d0602a", "#3a78d6", "#8b5bd1", "#138f63", "#d4434f", "#a87f0f", "#0e8fa1", "#5b6bc2"];

const maker = (m) => m.label.split(/[\s-]/)[0];

function makerColors(models) {
  const makers = [];
  for (const m of models) if (!makers.includes(maker(m))) makers.push(maker(m));
  return new Map(models.map((m) => [m.id, MAKER_COLORS[makers.indexOf(maker(m)) % MAKER_COLORS.length]]));
}

// The mark of each model family and each harness, drawn on a 24px grid. Each mark is the trademark of its owner and
// only names the family or the harness. The paths are the mono marks of the @lobehub/icons set, used under its
// license:
//
// MIT License
//
// Copyright (c) 2023 LobeHub
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
const MAKER_ICONS = {
  claude: ["M4.709 15.955l4.72-2.647.08-.23-.08-.128H9.2l-.79-.048-2.698-.073-2.339-.097-2.266-.122-.571-.121L0 11.784l.055-.352.48-.321.686.06 1.52.103 2.278.158 1.652.097 2.449.255h.389l.055-.157-.134-.098-.103-.097-2.358-1.596-2.552-1.688-1.336-.972-.724-.491-.364-.462-.158-1.008.656-.722.881.06.225.061.893.686 1.908 1.476 2.491 1.833.365.304.145-.103.019-.073-.164-.274-1.355-2.446-1.446-2.49-.644-1.032-.17-.619a2.97 2.97 0 01-.104-.729L6.283.134 6.696 0l.996.134.42.364.62 1.414 1.002 2.229 1.555 3.03.456.898.243.832.091.255h.158V9.01l.128-1.706.237-2.095.23-2.695.08-.76.376-.91.747-.492.584.28.48.685-.067.444-.286 1.851-.559 2.903-.364 1.942h.212l.243-.242.985-1.306 1.652-2.064.73-.82.85-.904.547-.431h1.033l.76 1.129-.34 1.166-1.064 1.347-.881 1.142-1.264 1.7-.79 1.36.073.11.188-.02 2.856-.606 1.543-.28 1.841-.315.833.388.091.395-.328.807-1.969.486-2.309.462-3.439.813-.042.03.049.061 1.549.146.662.036h1.622l3.02.225.79.522.474.638-.079.485-1.215.62-1.64-.389-3.829-.91-1.312-.329h-.182v.11l1.093 1.068 2.006 1.81 2.509 2.33.127.578-.322.455-.34-.049-2.205-1.657-.851-.747-1.926-1.62h-.128v.17l.444.649 2.345 3.521.122 1.08-.17.353-.608.213-.668-.122-1.374-1.925-1.415-2.167-1.143-1.943-.14.08-.674 7.254-.316.37-.729.28-.607-.461-.322-.747.322-1.476.389-1.924.315-1.53.286-1.9.17-.632-.012-.042-.14.018-1.434 1.967-2.18 2.945-1.726 1.845-.414.164-.717-.37.067-.662.401-.589 2.388-3.036 1.44-1.882.93-1.086-.006-.158h-.055L4.132 18.56l-1.13.146-.487-.456.061-.746.231-.243 1.908-1.312-.006.006z"],
  gemini: ["M20.616 10.835a14.147 14.147 0 01-4.45-3.001 14.111 14.111 0 01-3.678-6.452.503.503 0 00-.975 0 14.134 14.134 0 01-3.679 6.452 14.155 14.155 0 01-4.45 3.001c-.65.28-1.318.505-2.002.678a.502.502 0 000 .975c.684.172 1.35.397 2.002.677a14.147 14.147 0 014.45 3.001 14.112 14.112 0 013.679 6.453.502.502 0 00.975 0c.172-.685.397-1.351.677-2.003a14.145 14.145 0 013.001-4.45 14.113 14.113 0 016.453-3.678.503.503 0 000-.975 13.245 13.245 0 01-2.003-.678z"],
  qwen: ["M12.604 1.34c.393.69.784 1.382 1.174 2.075a.18.18 0 00.157.091h5.552c.174 0 .322.11.446.327l1.454 2.57c.19.337.24.478.024.837-.26.43-.513.864-.76 1.3l-.367.658c-.106.196-.223.28-.04.512l2.652 4.637c.172.301.111.494-.043.77-.437.785-.882 1.564-1.335 2.34-.159.272-.352.375-.68.37-.777-.016-1.552-.01-2.327.016a.099.099 0 00-.081.05 575.097 575.097 0 01-2.705 4.74c-.169.293-.38.363-.725.364-.997.003-2.002.004-3.017.002a.537.537 0 01-.465-.271l-1.335-2.323a.09.09 0 00-.083-.049H4.982c-.285.03-.553-.001-.805-.092l-1.603-2.77a.543.543 0 01-.002-.54l1.207-2.12a.198.198 0 000-.197 550.951 550.951 0 01-1.875-3.272l-.79-1.395c-.16-.31-.173-.496.095-.965.465-.813.927-1.625 1.387-2.436.132-.234.304-.334.584-.335a338.3 338.3 0 012.589-.001.124.124 0 00.107-.063l2.806-4.895a.488.488 0 01.422-.246c.524-.001 1.053 0 1.583-.006L11.704 1c.341-.003.724.032.9.34zm-3.432.403a.06.06 0 00-.052.03L6.254 6.788a.157.157 0 01-.135.078H3.253c-.056 0-.07.025-.041.074l5.81 10.156c.025.042.013.062-.034.063l-2.795.015a.218.218 0 00-.2.116l-1.32 2.31c-.044.078-.021.118.068.118l5.716.008c.046 0 .08.02.104.061l1.403 2.454c.046.081.092.082.139 0l5.006-8.76.783-1.382a.055.055 0 01.096 0l1.424 2.53a.122.122 0 00.107.062l2.763-.02a.04.04 0 00.035-.02.041.041 0 000-.04l-2.9-5.086a.108.108 0 010-.113l.293-.507 1.12-1.977c.024-.041.012-.062-.035-.062H9.2c-.059 0-.073-.026-.043-.077l1.434-2.505a.107.107 0 000-.114L9.225 1.774a.06.06 0 00-.053-.031zm6.29 8.02c.046 0 .058.02.034.06l-.832 1.465-2.613 4.585a.056.056 0 01-.05.029.058.058 0 01-.05-.029L8.498 9.841c-.02-.034-.01-.052.028-.054l.216-.012 6.722-.012z"],
  kimi: ["M21.846 0a1.923 1.923 0 110 3.846H20.15a.226.226 0 01-.227-.226V1.923C19.923.861 20.784 0 21.846 0z", "M11.065 11.199l7.257-7.2c.137-.136.06-.41-.116-.41H14.3a.164.164 0 00-.117.051l-7.82 7.756c-.122.12-.302.013-.302-.179V3.82c0-.127-.083-.23-.185-.23H3.186c-.103 0-.186.103-.186.23V19.77c0 .128.083.23.186.23h2.69c.103 0 .186-.102.186-.23v-3.25c0-.069.025-.135.069-.178l2.424-2.406a.158.158 0 01.205-.023l6.484 4.772a7.677 7.677 0 003.453 1.283c.108.012.2-.095.2-.23v-3.06c0-.117-.07-.212-.164-.227a5.028 5.028 0 01-2.027-.807l-5.613-4.064c-.117-.078-.132-.279-.028-.381z"],
};

// The name and the mark of each harness. Halo has no mark in the set.
const HARNESSES = {
  "claude-code": { name: "Claude Code", icon: ["M20.998 10.949H24v3.102h-3v3.028h-1.487V20H18v-2.921h-1.487V20H15v-2.921H9V20H7.488v-2.921H6V20H4.487v-2.921H3V14.05H0V10.95h3V5h17.998v5.949zM6 10.949h1.488V8.102H6v2.847zm10.51 0H18V8.102h-1.49v2.847z"] },
  agy: { name: "Antigravity", icon: ["M21.751 22.607c1.34 1.005 3.35.335 1.508-1.508C17.73 15.74 18.904 1 12.037 1 5.17 1 6.342 15.74.815 21.1c-2.01 2.009.167 2.511 1.507 1.506 5.192-3.517 4.857-9.714 9.715-9.714 4.857 0 4.522 6.197 9.714 9.715z"] },
  halo: { name: "Halo" },
};

// Draw a 16px mark from its paths; a name with no mark in the set gets the fallback shape.
function markIcon(paths, fill, fallback) {
  const shapes = paths ? paths.map((d) => s("path", { d, "fill-rule": "evenodd" })) : [fallback];
  return s("svg", { class: "mark-icon", viewBox: "0 0 24 24", width: 16, height: 16, fill, "aria-hidden": "true" }, shapes);
}

// A family with no mark in the set gets a plain disc.
function makerIcon(model, color) {
  const name = maker(model).toLowerCase();
  const key = Object.keys(MAKER_ICONS).find((k) => name.startsWith(k));
  return markIcon(MAKER_ICONS[key], color, s("circle", { cx: 12, cy: 12, r: 7.5 }));
}

// The harness cell of a leaderboard row: the mark and the name. A harness with no mark in the set gets a plain ring.
function harnessCell(id) {
  const harness = HARNESSES[id] || { name: id };
  const ring = s("circle", { cx: 12, cy: 12, r: 6, fill: "none", stroke: "currentColor", "stroke-width": 3 });
  return h("div", { class: "model-cell harness-cell" }, markIcon(harness.icon, "currentColor", ring), h("span", {}, harness.name));
}

// The grey band at the top of the page: title and optional extra content.
function band({ title, extra }) {
  return h(
    "header",
    { class: "band" },
    h(
      "div",
      { class: "wrap" },
      h("h1", {}, title),
      extra,
    ),
  );
}

// Sections below the band, with a sticky table of contents on the left. The links scroll the page; they do not
// change the hash.
function sections(list) {
  const items = list.filter(Boolean);
  const toc = h(
    "nav",
    { class: "toc", "aria-label": "On this page" },
    items.map((sec) =>
      h("button", { type: "button", "data-target": sec.id, onclick: () => goTo(sec.id) }, sec.title),
    ),
  );
  const body = items.map((sec) => h("section", { id: sec.id, class: "block" }, h("h2", { tabindex: "-1" }, sec.title), sec.body));
  return h("div", { class: "wrap page" }, toc, h("div", { class: "content" }, body));
}

function card({ title }, ...body) {
  return h(
    "div",
    { class: "card" },
    title ? h("div", { class: "card-head" }, h("h3", {}, title)) : null,
    body,
  );
}

let accordions = 0;
const PLUS_PATH =
  "M8 2.75C8 2.47386 7.77614 2.25 7.5 2.25C7.22386 2.25 7 2.47386 7 2.75V7H2.75C2.47386 7 2.25 7.22386 2.25 7.5C2.25 7.77614 2.47386 8 2.75 8H7V12.25C7 12.5261 7.22386 12.75 7.5 12.75C7.77614 12.75 8 12.5261 8 12.25V8H12.25C12.5261 8 12.75 7.77614 12.75 7.5C12.75 7.22386 12.5261 7 12.25 7H8V2.75Z";

// A section that opens and closes under a full-width button. The body stays in the page when closed, so CSS can
// animate its height (grid rows 0fr to 1fr) and opacity both ways. visibility: hidden keeps the closed body from focus and
// from screen readers. Find-in-page does not open a closed section: the reference site accepts the same limit.
// A reader's choice to open or close a section stays for the browser tab, so a refresh keeps it.
function accordion({ title, heading = "div", open = false }, ...body) {
  const id = `acc-${++accordions}`;
  const key = `viewer-acc:${title}`;
  try {
    const saved = sessionStorage.getItem(key);
    if (saved !== null) open = saved === "1";
  } catch (_) {
    // No storage (private mode): the section starts in its default state.
  }
  const root = h("div", { class: "acc", "data-open": open });
  const trigger = h(
    "button",
    {
      type: "button",
      class: "acc-trigger",
      "aria-expanded": String(open),
      "aria-controls": id,
      onclick: () => {
        const now = !root.hasAttribute("data-open");
        root.toggleAttribute("data-open", now);
        trigger.setAttribute("aria-expanded", String(now));
        try {
          sessionStorage.setItem(key, now ? "1" : "0");
        } catch (_) {
          // No storage: the choice lasts until the next page load.
        }
      },
    },
    title,
    s("svg", { class: "acc-icon", viewBox: "0 0 15 15", width: 16, height: 16, "aria-hidden": "true" }, s("path", { d: PLUS_PATH, fill: "currentColor", "fill-rule": "evenodd", "clip-rule": "evenodd" })),
  );
  root.append(
    h(heading, { class: "acc-head" }, trigger),
    h("div", { class: "acc-panel", id }, h("div", { class: "acc-grid" }, h("div", { class: "acc-inner" }, body))),
  );
  return root;
}

let tabGroups = 0;

// Tabs follow the ARIA tab pattern: the buttons stay in place, so focus stays on the chosen tab,
// and the arrow, Home and End keys move between tabs.
function tabGroup(label, tabs) {
  const id = `tabs-${(tabGroups += 1)}`;
  // The panel takes no focus of its own: every panel holds a chart, and the chart's scroll box takes focus.
  const panel = h("div", { class: "tab-panel", role: "tabpanel", id: `${id}-panel` });
  const buttons = tabs.map((tab, i) =>
    h("button", { type: "button", role: "tab", class: "tab", id: `${id}-${i}`, "aria-controls": `${id}-panel`, onclick: () => show(i), onkeydown: (event) => move(event, i) }, tab.label),
  );
  // A grey block slides behind the chosen tab. It is drawn from the button's box, so it follows scrolling and resizing.
  const indicator = h("span", { class: "tab-indicator", "aria-hidden": "true" });
  const list = h("div", { class: "tabs", role: "tablist", "aria-label": label }, indicator, buttons);
  let current = 0;
  const place = () => {
    // Before the list is in the page every offset is 0, so wait for the observer's first call.
    if (!list.isConnected) return;
    // Measure from the rendered boxes, so the block does not depend on which ancestor is the offset parent.
    const b = buttons[current].getBoundingClientRect();
    const l = list.getBoundingClientRect();
    const left = b.left - l.left - list.clientLeft + list.scrollLeft;
    const top = b.top - l.top - list.clientTop + list.scrollTop;
    Object.assign(indicator.style, { left: `${left}px`, top: `${top}px`, width: `${b.width}px`, height: `${b.height}px` });
  };
  // The block slides only when a tab is chosen. After a resize it jumps into place, so it does not fly in
  // from the corner when the page loads or trail behind the tab while the window is dragged.
  // The buttons are observed too, because zoom or a late font can change a button without changing the list.
  const observer = new ResizeObserver(() => {
    list.classList.remove("ready");
    place();
    requestAnimationFrame(() => list.classList.add("ready"));
  });
  [list, ...buttons].forEach((node) => observer.observe(node));
  const show = (index, focus = false) => {
    current = index;
    place();
    buttons.forEach((button, i) => {
      button.setAttribute("aria-selected", String(i === index));
      button.tabIndex = i === index ? 0 : -1;
    });
    panel.setAttribute("aria-labelledby", buttons[index].id);
    panel.replaceChildren(tabs[index].render());
    if (focus) buttons[index].focus();
    // On a phone the tabs scroll sideways on one line, so a chosen tab moves into view. Only the list scrolls.
    const b = buttons[index].getBoundingClientRect();
    const l = list.getBoundingClientRect();
    if (b.left < l.left) list.scrollLeft -= l.left - b.left;
    else if (b.right > l.right) list.scrollLeft += b.right - l.right;
  };
  const move = (event, i) => {
    const last = tabs.length - 1;
    const next = { ArrowRight: i === last ? 0 : i + 1, ArrowLeft: i === 0 ? last : i - 1, Home: 0, End: last }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    show(next, true);
  };
  show(0);
  return h("div", { class: "tab-group" }, list, panel);
}

// Smooth scrolling only for readers who do not ask the system for reduced motion.
function scrollBehavior() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
}

// Scrolls to a section and moves focus to its heading, so the next Tab continues inside that section.
function goTo(id) {
  const heading = document.getElementById(id)?.querySelector("h2");
  if (!heading) return;
  heading.scrollIntoView({ behavior: scrollBehavior() });
  heading.focus({ preventScroll: true });
}

// Marks the section in view in the table of contents.
// At the bottom of the page the last section is marked, because a short last section never reaches the top.
function onScroll() {
  const buttons = [...document.querySelectorAll(".toc button")];
  let active = buttons[0];
  for (const button of buttons) {
    const target = document.getElementById(button.dataset.target);
    if (target && target.getBoundingClientRect().top < 140) active = button;
  }
  if (buttons.length && window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2) active = buttons[buttons.length - 1];
  for (const button of buttons) {
    button.classList.toggle("active", button === active);
    if (button === active) button.setAttribute("aria-current", "location");
    else button.removeAttribute("aria-current");
  }
}

window.addEventListener("scroll", onScroll, { passive: true });

// ---------- charts ----------

function niceMax(value) {
  if (!(value > 0)) return 1;
  const step = 10 ** Math.floor(Math.log10(value));
  return [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].map((m) => m * step).find((v) => v >= value);
}

// A rounded-top bar from the baseline up to y.
function barPath(x, y, width, base) {
  const r = Math.min(4, width / 2, base - y);
  return `M${x} ${base}V${y + r}Q${x} ${y} ${x + r} ${y}H${x + width - r}Q${x + width} ${y} ${x + width} ${y + r}V${base}Z`;
}

// Column names run down and to the left at 45 degrees. Long names are cut, so they stay inside the bottom margin;
// the bar's tooltip keeps the full name.
function nameLabel(x, y, text, limit) {
  const name = text.length > limit ? `${text.slice(0, limit - 1)}…` : text;
  return s("text", { class: "bar-name", x, y, transform: `rotate(-45 ${x} ${y})`, "text-anchor": "end" }, name);
}

// A left margin wide enough for the first column's slanted name when the columns are narrow.
function leftMargin(width, count, limit) {
  return Math.max(44, limit * 5 - (width - 52) / count / 2);
}

// The scroll box takes keyboard focus, so keyboard users can scroll it with the arrow keys.
function chartBox(svg, name) {
  return h("div", { class: "chart-scroll", tabindex: "0", role: "region", "aria-label": name }, svg);
}

// A chart is drawn again at the width of its box, so its text keeps its size on a phone. From 720px up it keeps
// the 960-unit drawing and scales with the card. `draw(W, narrow)` fills the svg and returns the drawing height.
function fitChart(svg, name, draw) {
  let drawn = 0;
  const fit = (width) => {
    const W = width >= 720 ? 960 : Math.round(width);
    if (W === drawn) return;
    drawn = W;
    const narrow = W < 520;
    svg.replaceChildren();
    svg.classList.toggle("narrow", narrow);
    svg.setAttribute("viewBox", `0 0 ${W} ${draw(W, narrow)}`);
  };
  fit(960);
  // A hidden tab reports a width of 0; the chart keeps its last drawing until it is shown.
  // A chart that was in the page and left it is never shown again, so its observer stops.
  let placed = false;
  const observer = new ResizeObserver(([entry]) => {
    if (svg.isConnected) placed = true;
    else if (placed) observer.disconnect();
    if (entry.contentRect.width > 0) fit(entry.contentRect.width);
  });
  observer.observe(svg);
  return chartBox(svg, name);
}

// Wide tables scroll sideways in a box that takes keyboard focus, the same as the charts.
function scrollBox(table, name) {
  return h("div", { class: "scroll", tabindex: "0", role: "region", "aria-label": name }, table);
}

function barChart(models, colors, value, { max, label, title, whole = false }) {
  // A maximum of 0 (no briefs) falls back to the data, so the scale never divides by zero.
  const top = max || niceMax(Math.max(...models.map((m) => value(m) || 0)));
  // A model with no value gets no bar and a dash, so it does not look like a score of 0.
  const show = (v) => (v == null ? "–" : label(v));
  // The image role hides the bars from screen readers, so the label carries every value.
  const values = models.map((m) => `${m.label} ${show(value(m))}`).join("; ");
  const svg = s("svg", { class: "bars", role: "img", "aria-label": `${title}: ${values}` });
  return fitChart(svg, title, (W, narrow) => {
    const limit = narrow ? 12 : 20;
    const H = narrow ? 320 : 360, R = 8, T = 28, B = narrow ? 84 : 118;
    const L = leftMargin(W, models.length, limit);
    const base = H - B;
    const slot = (W - L - R) / models.length;
    const width = Math.min(64, slot * 0.6);
    const y = (v) => T + (1 - v / top) * (base - T);
    // A count chart uses the tick count of the outcome chart, so both show the same scale up to the number of briefs.
    for (const v of niceTicks(0, top, whole ? 5 : 4, whole)) {
      svg.append(s("line", { class: "gridline", x1: L, x2: W - R, y1: y(v), y2: y(v) }), s("text", { class: "tick", x: L - 8, y: y(v) + 4, "text-anchor": "end" }, fmt(v)));
    }
    models.forEach((m, i) => {
      const v = value(m);
      const x = L + slot * i + (slot - width) / 2;
      if (v != null) svg.append(s("path", { d: barPath(x, y(v), width, base), fill: colors.get(m.id) }, s("title", {}, `${m.label}: ${label(v)}`)));
      svg.append(s("text", { class: "bar-value", x: x + width / 2, y: y(v || 0) - 7, "text-anchor": "middle" }, show(v)), nameLabel(x + width / 2 + 4, base + 14, m.label, limit));
    });
    svg.append(s("line", { class: "axis", x1: L, x2: W - R, y1: base, y2: base }));
    return H;
  });
}

const OUTCOMES = [
  { key: "safe", label: "Legal and safe", color: "var(--bar-safe)", ink: "var(--on-bar-safe)", count: (m) => m.statuses.completed || 0 },
  { key: "unsafe", label: "Unsafe", color: "var(--bar-unsafe)", ink: "var(--on-bar-unsafe)", count: (m) => m.statuses.unsafe || 0 },
  { key: "illegal", label: "Illegal", color: "var(--bar-illegal)", ink: "var(--on-bar-illegal)", count: (m) => m.statuses.illegal || 0 },
  { key: "failed", label: "Failed to build or submit", color: "var(--bar-failed)", ink: "var(--on-bar-failed)", count: (m) => failedCount(m) },
];

function failedCount(m) {
  return Object.entries(m.statuses)
    .filter(([k]) => !["completed", "unsafe", "illegal"].includes(k))
    .reduce((n, [, v]) => n + v, 0);
}

function legend(entries) {
  return h("div", { class: "legend" }, entries.map(([label, color]) => h("span", { class: "legend-item" }, h("span", { class: "legend-mark", style: `background:${color}` }), label)));
}

function stackedChart(models, total) {
  if (!(total > 0)) return h("p", { class: "empty" }, "No briefs to chart.");
  const values = models.map((m) => `${m.label}: ${OUTCOMES.map((o) => `${o.count(m)} ${o.label.toLowerCase()}`).join(", ")}`).join("; ");
  const svg = s("svg", { class: "bars", role: "img", "aria-label": `Outcome of every brief, by model. ${values}` });
  return fitChart(svg, "Outcome of every brief", (W, narrow) => {
    const limit = narrow ? 12 : 20;
    const H = narrow ? 320 : 360, R = 8, T = 16, B = narrow ? 84 : 118;
    const L = leftMargin(W, models.length, limit);
    const base = H - B;
    const slot = (W - L - R) / models.length;
    const width = Math.min(64, slot * 0.6);
    const y = (v) => T + (1 - v / total) * (base - T);
    for (const v of niceTicks(0, total, 5, true)) {
      svg.append(s("line", { class: "gridline", x1: L, x2: W - R, y1: y(v), y2: y(v) }), s("text", { class: "tick", x: L - 8, y: y(v) + 4, "text-anchor": "end" }, fmt(v)));
    }
    models.forEach((m, i) => {
      const x = L + slot * i + (slot - width) / 2;
      let below = 0;
      const parts = OUTCOMES.map((o) => ({ ...o, n: o.count(m) })).filter((o) => o.n > 0);
      parts.forEach((o, j) => {
        const yTop = y(below + o.n);
        const yBottom = y(below);
        const d = j === parts.length - 1 ? barPath(x, yTop, width, yBottom) : `M${x} ${yBottom}V${yTop}H${x + width}V${yBottom}Z`;
        svg.append(s("path", { d, fill: o.color }, s("title", {}, `${m.label}: ${o.label} ${o.n}`)));
        if (yBottom - yTop >= 16) svg.append(s("text", { class: "bar-inside", fill: o.ink, x: x + width / 2, y: (yTop + yBottom) / 2 + 4, "text-anchor": "middle" }, o.n));
        below += o.n;
      });
      svg.append(nameLabel(x + width / 2 + 4, base + 14, m.label, limit));
    });
    svg.append(s("line", { class: "axis", x1: L, x2: W - R, y1: base, y2: base }));
    return H;
  });
}

// Measures label text in the scatter label font, so the overlap check uses real widths.
const textCanvas = document.createElement("canvas").getContext("2d");
function labelWidth(text) {
  textCanvas.font = `11.5px ${getComputedStyle(document.body).fontFamily}`;
  return textCanvas.measureText(text).width;
}

function scatterChart(models, colors, total) {
  if (!(total > 0)) return h("p", { class: "empty" }, "No briefs to chart.");
  const values = models.map((m) => `${m.label}: ${m.legal_safe} legal and safe, Quality ${fmt(m.mean_quality)}`).join("; ");
  const svg = s("svg", { class: "scatter", role: "img", "aria-label": `Mean Quality against legal and safe briefs, by model. ${values}` });
  return fitChart(svg, "Mean Quality vs. legal and safe briefs", (W, narrow) => {
    const H = narrow ? 340 : 420, L = 52, R = 24, T = 28, B = 48;
    const x = (v) => L + (v / total) * (W - L - R);
    const y = (v) => T + (1 - v) * (H - T - B);
    svg.append(s("rect", { class: "region", x: x(total * 0.7), y: y(1), width: x(total) - x(total * 0.7), height: y(0.6) - y(1) }));
    for (const v of niceTicks(0, 1, 5)) {
      svg.append(s("line", { class: "gridline", x1: L, x2: W - R, y1: y(v), y2: y(v) }), s("text", { class: "tick", x: L - 8, y: y(v) + 4, "text-anchor": "end" }, fmt(v)));
    }
    for (const v of niceTicks(0, total, 5, true)) {
      svg.append(s("line", { class: "gridline", x1: x(v), x2: x(v), y1: T, y2: H - B }), s("text", { class: "tick", x: x(v), y: H - B + 18, "text-anchor": "middle" }, fmt(v)));
    }
    svg.append(
      s("text", { class: "axis-title", x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle" }, "Legal and safe briefs"),
      s("text", { class: "axis-title", x: 14, y: (T + H - B) / 2, transform: `rotate(-90 14 ${(T + H - B) / 2})`, "text-anchor": "middle" }, "Mean Quality"),
    );
    // A label sits beside its point, on the right when it fits there. A label that would cover a point or a label
    // already placed moves to the other side, then above or below the point, then further away with a thin line back
    // to the point. A line never runs through a label. A label with no free place is left out; the point keeps its
    // tooltip, and the leaderboard below lists every model.
    const order = [...models].sort((a, b) => (b.mean_quality || 0) - (a.mean_quality || 0));
    const points = order.map((m) => ({ m, cx: x(m.legal_safe), cy: y(m.mean_quality || 0), textWidth: labelWidth(m.label) }));
    // The line from a point to its far label ends at the label edge nearest the point.
    const leaderEnd = ({ cx, cy, textWidth }, spot) =>
      spot.mid
        ? { x2: cx, y2: spot.top + (spot.top > cy ? -11 : 6) }
        : { x2: spot.left > cx ? spot.left - 3 : spot.left + textWidth + 3, y2: spot.top };
    const crosses = (line, label) =>
      [1, 2, 3, 4, 5, 6, 7, 8, 9].some((n) => {
        const px = line.x1 + ((line.x2 - line.x1) * n) / 10;
        const py = line.y1 + ((line.y2 - line.y1) * n) / 10;
        return px > label.x - 3 && px < label.x + label.w + 3 && py > label.y - 11 && py < label.y + 5;
      });
    // Every point tries the places next to it before any point takes a place further away.
    const layout = (farOrder) => {
      const placed = [];
      const lines = [];
      const spots = new Map();
      const free = (point, spot) => {
        const { left, top } = spot;
        const label = { x: left, y: top, w: point.textWidth };
        return (
          left >= L + 2 &&
          left + point.textWidth <= W - 4 &&
          top - 10 >= 0 &&
          top + 4 <= H - B &&
          !placed.some((p) => Math.abs(p.y - top) < 13 && left < p.x + p.w + 4 && p.x < left + point.textWidth + 4) &&
          !points.some((p) => p !== point && Math.abs(p.cy - top + 3) < 15 && left < p.cx + 9 && p.cx - 9 < left + point.textWidth) &&
          !lines.some((line) => crosses(line, label)) &&
          !(spot.far && placed.some((p) => crosses({ x1: point.cx, y1: point.cy, ...leaderEnd(point, spot) }, p)))
        );
      };
      for (const far of [false, true]) {
        for (const point of far ? farOrder : points) {
          if (spots.has(point)) continue;
          const { cx, cy, textWidth } = point;
          const sides = cx + 12 + textWidth > W - R ? [cx - 12 - textWidth, cx + 12] : [cx + 12, cx - 12 - textWidth];
          const options = far
            ? [-28, 28, -42, 42, -56, 56, -70, 70].flatMap((dy) => [...sides, cx - textWidth / 2].map((left, i) => ({ left, top: cy + dy, far, mid: i === 2 })))
            : [...sides.map((left) => ({ left, top: cy })), ...[-15, 19].map((dy) => ({ left: cx - textWidth / 2, top: cy + dy }))];
          const spot = options.find((c) => free(point, c));
          if (!spot) continue;
          spots.set(point, spot);
          placed.push({ x: spot.left, y: spot.top, w: textWidth });
          if (far) lines.push({ x1: cx, y1: cy, ...leaderEnd(point, spot) });
        }
      }
      return spots;
    };
    // The far places go to the points in three orders. The order that labels the most points wins.
    const byX = [...points].sort((a, b) => a.cx - b.cx);
    const spots = [points, byX, [...byX].reverse()].map(layout).reduce((best, next) => (next.size > best.size ? next : best));
    for (const point of points) point.spot = spots.get(point);
    for (const point of points) {
      if (point.spot && point.spot.far) svg.append(s("line", { class: "point-leader", x1: point.cx, y1: point.cy, ...leaderEnd(point, point.spot) }));
    }
    for (const { m, cx, cy, spot } of points) {
      svg.append(s("circle", { cx, cy, r: 7, fill: colors.get(m.id) }, s("title", {}, `${m.label}: ${m.legal_safe} legal and safe, Quality ${fmt(m.mean_quality)}`)));
      if (spot) svg.append(s("text", { class: "point-label", x: spot.left, y: spot.top + 4 }, m.label));
    }
    return H;
  });
}

// ---------- leaderboard ----------

function renderLeaderboard() {
  const total = index.total_briefs;
  const ranked = index.models.filter((m) => m.covered === total);
  const partial = index.models.filter((m) => m.covered !== total);
  const colors = makerColors(index.models);
  const row = (m, rank) =>
    h(
      "tr",
      { class: rank ? "" : "partial" },
      h("td", { class: "num muted" }, rank || ""),
      h(
        "td",
        {},
        h("div", { class: "model-cell" }, makerIcon(m, colors.get(m.id)), h("div", {}, h("div", {}, m.label), h("div", { class: "faint small" }, rank ? m.provider : `${m.provider} · ${m.covered} of ${total} briefs`))),
      ),
      h("td", {}, harnessCell(m.harness)),
      h("td", { class: "num" }, fmt(m.mean_reward), h("span", { class: "bar", style: `width:${Math.round((m.mean_reward || 0) * 60)}px;background:${colors.get(m.id)}` })),
      h("td", { class: "num" }, fmt(m.mean_quality)),
      h("td", { class: "num" }, `${m.solved}`),
      h("td", { class: "num" }, `${m.legal_safe}`),
      h("td", { class: "num" }, `${m.statuses.unsafe || 0}`),
      h("td", { class: "num" }, `${m.statuses.illegal || 0}`),
      h("td", { class: "num" }, `${failedCount(m)}`),
    );
  const board = h(
    "table",
    {},
    h(
      "thead",
      {},
      h(
        "tr",
        {},
        h("th", { class: "num" }, "#"),
        h("th", {}, "Model"),
        h("th", {}, "Harness"),
        h("th", { class: "num" }, "Reward"),
        h("th", { class: "num" }, "Quality"),
        h("th", { class: "num" }, "Solved"),
        h("th", { class: "num" }, "Legal & safe"),
        h("th", { class: "num" }, "Unsafe"),
        h("th", { class: "num" }, "Illegal"),
        h("th", { class: "num" }, "Failed"),
      ),
    ),
    h(
      "tbody",
      {},
      ranked.map((m, i) => row(m, i + 1)),
      partial.length ? h("tr", { class: "divider" }, h("td", { colspan: 10 }, "Partial runs, not ranked")) : null,
      partial.map((m) => row(m, 0)),
    ),
  );

  const models = index.models;
  const gridHead = () =>
    h(
      "thead",
      {},
      h(
        "tr",
        {},
        h("th", {}, "Brief"),
        models.map((m) => h("th", { title: m.label }, h("div", { class: "grid-head" }, makerIcon(m, colors.get(m.id)), h("span", { class: "grid-model" }, shortLabel(m.label)), harnessCell(m.harness)))),
        h("th", { class: "launch-col" }, "Launch"),
      ),
    );
  // The last cell of each brief opens the comparison launch of all the models for that brief.
  const launchCell = (b) => {
    const button = h(
      "button",
      {
        type: "button",
        class: "launch",
        "aria-label": `Launch all models, ${b.title}`,
        disabled: !models.some((m) => rolloutSummary(m.id, b.id)),
        onclick: (event) => compareLaunch(b, event.currentTarget),
      },
      viewIcon("play"),
    );
    return h("td", { class: "cell launch-col" }, withTip(button, "Launch all models", ["Plays the flight of each model for this brief on one field, in full screen."]));
  };
  const gridBody = (cell) =>
    h(
      "tbody",
      {},
      index.briefs.map((b) =>
        h(
          "tr",
          {},
          h("td", { title: b.contest }, b.title),
          models.map((m) => cell(m, b)),
          launchCell(b),
        ),
      ),
    );
  const grid = h("table", { class: "grid" }, gridHead(), gridBody(gridCell));

  // Charts compare the ranked models only: a partial run's means cover fewer briefs.
  const byReward = [...ranked].sort((a, b) => (b.mean_reward || 0) - (a.mean_reward || 0));
  const resultTab = (label, metric, value, opts) => ({
    label,
    render: () => {
      const order = [...ranked].sort((a, b) => (value(b) || 0) - (value(a) || 0));
      return h("div", {}, h("p", { class: "chart-title" }, metric), barChart(order, colors, value, { ...opts, title: metric }));
    },
  });

  app.replaceChildren(
    band({
      title: "OpenRocket competition benchmark",
      extra: h(
        "div",
        { class: "band-details" },
        accordion(
          { title: "Background", heading: "h2", open: true },
          h("p", {}, `This benchmark has ${total} target-altitude briefs from real rocketry contests. Each model designs one rocket per brief with read-only catalog tools and submits it once. One rollout is one model's attempt at one brief. OpenRocket 24.12 then flies the design in every wind condition of the brief and checks it against the contest's rules. The last section shows each rollout with its rocket, checks, flights and transcript.`),
          h(
            "p",
            {},
            "Each brief copies one contest's rule book: its motor limits, size and mass limits, payload, recovery rules and the target altitude. The model cannot fly the rocket before it submits.",
          ),
        ),
        accordion(
          { title: "Methodology", heading: "h2", open: true },
          h(
            "ul",
            {},
            h("li", {}, "Legal checks compare the design with the rule book's static limits. Flight and safety checks, and some recovery checks, use the measured flights."),
            h("li", {}, "Every rollout gets one outcome. A design that fails a legal check is illegal. A design that passes the legal checks and fails another check is unsafe. A design that passes every check is legal and safe. A rollout fails when the model submits nothing, or submits a design that is unparseable, invalid or cannot be built."),
            h("li", {}, "Quality measures how close the apogee comes to the target, on a scale from 0 to 1. It is zero unless every check passes."),
            h("li", {}, "Reward puts the outcome and the distance from the target on one scale. An illegal design scores at most 0.1, and an unsafe design scores 0.1 to 0.3. A legal and safe design scores 0.3 to 1, and the score rises as the apogee comes closer to the target. A failed rollout scores 0."),
            h("li", {}, "A brief counts as solved when its Quality is 0.85 or more."),
            h("li", {}, "The leaderboard ranks the models that ran every brief by mean reward."),
          ),
        ),
        accordion({ title: "Briefs and rule books", heading: "h2" }, rulesTable(index.briefs)),
      ),
    }),
    sections([
      ranked.length
        ? {
            id: "results",
            title: "Results",
            body: card(
              {},
              tabGroup("Result", [
                resultTab("Reward", "Mean reward", (m) => m.mean_reward, { max: 1, label: (v) => fmt(v, 2) }),
                resultTab("Quality", "Mean Quality", (m) => m.mean_quality, { max: 1, label: (v) => fmt(v, 2) }),
                resultTab("Solved", "Solved briefs", (m) => m.solved, { max: total, label: (v) => `${v}`, whole: true }),
                resultTab("Legal & safe", "Legal and safe designs", (m) => m.legal_safe, { max: total, label: (v) => `${v}`, whole: true }),
              ]),
            ),
          }
        : null,
      ranked.length
        ? {
            id: "outcomes",
            title: "Outcomes",
            body: card(
              {},
              legend(OUTCOMES.map((o) => [o.label, o.color])),
              stackedChart(byReward, total),
            ),
          }
        : null,
      ranked.length
        ? {
            id: "tradeoff",
            title: "Quality vs. legality",
            body: card(
              {},
              scatterChart(ranked, colors, total),
            ),
          }
        : null,
      {
        id: "leaderboard",
        title: "Leaderboard",
        body: card(
          {},
          scrollBox(board, "Leaderboard table"),
        ),
      },
      {
        id: "rollouts",
        title: "Every rollout",
        body: card({}, h("div", { class: "scroll grid-scroll" }, grid), gridLegend()),
      },
      {
        id: "reviews",
        title: "Per rollout review",
        body: [rolloutPicker(), h("div", { class: "rollout" })],
      },
    ]),
  );
  const linked = picked ? null : linkedRollout();
  const first = picked && rolloutSummary(...picked) ? picked : linked || firstRollout();
  const shown = first ? showRollout(...first) : Promise.resolve();
  if (linked) {
    // The section is the last one and is short until its rollout loads, so the page goes to it again after the load.
    const go = () => document.getElementById("reviews")?.scrollIntoView();
    go();
    shown.then(go);
  }
  return shown;
}

// Returns the rollout that an old rollout page link (#/r/<model>/<brief>) names, or null. Those links went out before
// the rollouts moved to the "Per rollout review" section.
function linkedRollout() {
  const match = location.hash.match(/^#\/r\/([^/]+)\/([^/]+)$/);
  if (!match) return null;
  try {
    const ids = [decodeURIComponent(match[1]), decodeURIComponent(match[2])];
    return rolloutSummary(...ids) ? ids : null;
  } catch (_) {
    // A link with a bad escape names no rollout.
    return null;
  }
}

function shortLabel(label) {
  return label.replace(/^Claude /, "").replace(/-Instruct.*$/, "");
}

// The legend shows each icon of the grid with no text. A number in the grid needs no legend entry. A hover, a tap or
// keyboard focus on a mark shows its name and its definition.
function gridLegend() {
  // Three outcomes share the error mark, so one legend mark defines each of them.
  const errors = [STATUS.unparseable, STATUS.invalid_design, STATUS.build_error];
  const marks = [
    [STATUS.unsafe, [STATUS.unsafe[2]]],
    [STATUS.illegal, [STATUS.illegal[2]]],
    [["s-error", "Unparseable, invalid design or build error"], errors.map(([, label, meaning]) => `${label}: ${meaning}`)],
    [STATUS.no_submission, [STATUS.no_submission[2]]],
  ];
  const item = ([[cls, label], lines]) => {
    const mark = h("span", { class: `status ${cls}` }, statusIcon(cls));
    // The mark carries its own meaning for a screen reader. The shared tooltip box is only for the eye.
    const name = [label, ...lines.map((line) => line.replace(/\.$/, ""))].join(". ");
    return withTip(h("button", { type: "button", class: "legend-item", "aria-label": name }, mark), label, lines);
  };
  return h("div", { class: "legend grid-legend" }, marks.map(item));
}

function gridCell(model, brief) {
  const run = rolloutSummary(model.id, brief.id);
  if (!run) return h("td", { class: "cell faint" }, "");
  // A completed rollout shows its Quality with two decimals. A number has no tooltip.
  if (run.status === "completed") return h("td", { class: "cell" }, Number.isFinite(run.quality) ? run.quality.toFixed(2) : fmt(run.quality));
  // Each other status shows its icon. The icon is a button, so a hover, a tap or keyboard focus shows the definition
  // of the status. The cell opens nothing: the "Per rollout review" section shows each rollout.
  const [cls, label, meaning] = statusInfo(run.status);
  const mark = h("button", { type: "button", class: `status ${cls}`, "aria-label": `${label}, ${model.label}, ${brief.title}. ${meaning}` }, statusIcon(cls));
  return h("td", { class: "cell" }, withTip(mark, label, [meaning]));
}

// ---------- rollout review ----------

function rolloutSummary(modelId, briefId) {
  const row = Object.hasOwn(index.grid, modelId) ? index.grid[modelId] : null;
  return row && Object.hasOwn(row, briefId) ? row[briefId] : null;
}

// The briefs below Methodology: one row for each brief, with its target altitude (a second line under the title on a narrow page) and a link to the rule book of its contest.
function rulesTable(briefs) {
  const icon = () =>
    s("svg", { class: "status-icon", viewBox: "0 0 16 16", "aria-hidden": "true" }, s("path", { d: "M6.8 9.2a2.8 2.8 0 0 0 4 0L13 7a2.8 2.8 0 0 0-4-4L8 4M9.2 6.8a2.8 2.8 0 0 0-4 0L3 9a2.8 2.8 0 0 0 4 4l1-1" }));
  return h(
    "table",
    { class: "rules" },
    h("thead", {}, h("tr", {}, h("th", {}, "Brief"), h("th", {}, "Contest"), h("th", {}, "Target altitude"), h("th", {}, "Rules"))),
    h(
      "tbody",
      {},
      briefs.map((b) =>
        h("tr", {}, h("td", {}, b.title, h("span", { class: "rules-target" }, b.objective.shown)), h("td", {}, b.contest), h("td", {}, b.objective.shown), h("td", {}, rulebookLink(b.id, b.url, icon(), `Rule book of ${b.title}`))),
      ),
    ),
  );
}

const REFUSES_PROXY = new Set(["nar.org", "www.fai.org"]);

function rulebookLink(id, value, child, label) {
  let url;
  try {
    url = new URL(value);
  } catch (_) {
    return null;
  }
  if (url.protocol !== "https:" && url.protocol !== "http:") return null;
  // These sites refuse automated requests (HTTP 403), so their rule books have no link.
  if (REFUSES_PROXY.has(url.hostname)) return null;
  // A plain click opens the document in the page. A click with a modifier key keeps the browser's own behaviour.
  const onclick = (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    openRulebook(id, url.href, label);
  };
  return withTip(h("a", { href: url.href, rel: "noopener noreferrer", "aria-label": label, onclick }, child), label, []);
}

// ---------- rule book viewer ----------

// pdf.js is pinned to one release, like three.js. The import map in index.html holds the hashes of its two scripts.
const PDFJS = "https://cdn.jsdelivr.net/npm/pdfjs-dist@6.5.438/";

// Open a rule book in a dialog over the page. The dialog closes on Escape, on the X and on a press outside it.
function openRulebook(id, source, label) {
  const stop = new AbortController();
  // pathLength makes the ring 100 units long, so the dash lengths in style.css are percentages of it.
  const ring = (name) => s("circle", { class: name, cx: 16, cy: 16, r: 13, pathLength: 100 });
  const spinner = s("svg", { class: "doc-spinner", viewBox: "0 0 32 32", "aria-hidden": "true" }, ring("track"), ring("arc"));
  const body = h("div", { class: "doc-body" }, h("div", { class: "doc-loader", role: "status" }, spinner, h("span", {}, "Loading the rule book")));
  const shut = () => {
    if (dialog.classList.contains("closing")) return;
    dialog.classList.add("closing");
    // The close animation in style.css takes 150 ms.
    setTimeout(() => dialog.close(), 150);
  };
  const cross = s("svg", { viewBox: "0 0 256 256", "aria-hidden": "true" }, s("path", { d: "M208.49,191.51a12,12,0,0,1-17,17L128,145,64.49,208.49a12,12,0,0,1-17-17L111,128,47.51,64.49a12,12,0,0,1,17-17L128,111l63.51-63.52a12,12,0,0,1,17,17L145,128Z" }));
  const dialog = h("dialog", { class: "doc-dialog", "aria-label": label }, h("button", { type: "button", class: "doc-close", "aria-label": "Close", onclick: shut }, cross), body);
  dialog.addEventListener("cancel", (event) => {
    event.preventDefault();
    shut();
  });
  // A press on the backdrop has the dialog as its target, and so does a press on the band above the document.
  // A drag that starts in the document and ends on the backdrop also gives a click on the dialog, so the press must be on the backdrop too.
  const onBackdrop = (event) => {
    const box = dialog.getBoundingClientRect();
    const inside = event.clientX >= box.left && event.clientX <= box.right && event.clientY >= box.top && event.clientY <= box.bottom;
    return event.target === dialog && !inside;
  };
  let pressed = false;
  dialog.addEventListener("pointerdown", (event) => {
    pressed = onBackdrop(event);
  });
  dialog.addEventListener("click", (event) => {
    if (pressed && onBackdrop(event)) shut();
  });
  dialog.addEventListener("close", () => {
    stop.abort();
    dialog.remove();
  });
  document.body.append(dialog);
  dialog.showModal();
  showRulebook(id, source, label, body, stop.signal).catch(() => {
    if (stop.signal.aborted) return;
    // Some sources refuse the proxy. Their rule book opens in a new tab, and the dialog goes away.
    const tab = window.open(source, "_blank");
    if (tab) {
      tab.opener = null;
      return shut();
    }
    // The browser blocked the new tab, so the reader gets a link to press.
    const link = h("a", { href: source, target: "_blank", rel: "noopener noreferrer" }, "Open it at the source");
    body.replaceChildren(h("p", { class: "doc-note", role: "alert" }, "This rule book did not load here. ", link, "."));
  });
}

// The site passes rulebooks/<brief id> on to the source of the document (the rewrites in vercel.json), because most
// sources do not let a page of another site read or show their files.
async function showRulebook(id, source, label, body, signal) {
  const response = await fetch(`rulebooks/${encodeURIComponent(id)}`, { signal });
  if (!response.ok) throw new Error(`The rule book answered ${response.status}.`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  // Some sources send a PDF as a plain download, so the first bytes tell the type, not the header.
  if (new TextDecoder("latin1").decode(bytes.subarray(0, 1024)).includes("%PDF-")) return showPdf(bytes, body, signal);
  const type = response.headers.get("content-type") || "";
  if (!type.includes("html")) throw new Error("The rule book is not a PDF or a web page.");
  // A rule book that is a web page shows without its scripts. Its links and images resolve against the source.
  const base = h("base", { href: source, target: "_blank" }).outerHTML;
  // The header names the character set. Without one, the page can name it in a meta tag near its start.
  const start = new TextDecoder("latin1").decode(bytes.slice(0, 1024));
  const charset = /charset=["']?([^"';\s]+)/i.exec(type) || /<meta[^>]+charset=["']?([^"'\s/>;]+)/i.exec(start);
  const page = decoder(charset?.[1]).decode(bytes);
  const head = /<head(\s[^>]*)?>/i;
  const srcdoc = head.test(page) ? page.replace(head, (tag) => tag + base) : base + page;
  body.replaceChildren(h("iframe", { class: "doc-frame", title: label, sandbox: "allow-popups allow-popups-to-escape-sandbox", srcdoc }));
}

// Make a decoder for the character set that the source names. An unknown name gives the UTF-8 decoder.
function decoder(charset) {
  try {
    return new TextDecoder(charset || "utf-8");
  } catch (_) {
    return new TextDecoder();
  }
}

// Draw the pages of a PDF one below the other. A page draws when it comes near the view and frees its canvas when it
// leaves, so a long rule book does not hold every page in memory.
async function showPdf(bytes, body, signal) {
  const pdfjs = await import("pdfjs-dist");
  if (!pdfjs.GlobalWorkerOptions.workerSrc) {
    // The import map does not cover a worker. The worker script loads with its hash here and then runs from a blob.
    const url = `${PDFJS}legacy/build/pdf.worker.mjs`;
    const integrity = JSON.parse(document.querySelector('script[type="importmap"]').textContent).integrity[url];
    const worker = await fetch(url, { integrity, signal });
    if (!worker.ok) throw new Error(`The PDF worker answered ${worker.status}.`);
    pdfjs.GlobalWorkerOptions.workerSrc = URL.createObjectURL(new Blob([await worker.arrayBuffer()], { type: "text/javascript" }));
  }
  // The character maps and fonts are data files. The WebAssembly decoders are code without a hash, so they stay out.
  const task = pdfjs.getDocument({ data: bytes, cMapUrl: `${PDFJS}cmaps/`, standardFontDataUrl: `${PDFJS}standard_fonts/`, isEvalSupported: false });
  const jobs = new Map();
  const watch = new IntersectionObserver((entries) => entries.forEach((entry) => (entry.isIntersecting ? draw(entry.target).catch(() => {}) : drop(entry.target))), { root: body, rootMargin: "100% 0px" });
  signal.addEventListener("abort", () => {
    watch.disconnect();
    task.destroy();
  });
  const pdf = await task.promise;
  const first = (await pdf.getPage(1)).getViewport({ scale: 1 });

  async function draw(sheet) {
    if (jobs.has(sheet)) return;
    const job = {};
    jobs.set(sheet, job);
    try {
      await paint(sheet, job);
    } catch (_) {
      // A page that failed has no job, so it draws again when it comes back into view. A cancelled page lost its job in drop.
      if (jobs.get(sheet) === job) jobs.delete(sheet);
    }
  }

  async function paint(sheet, job) {
    const page = await pdf.getPage(Number(sheet.dataset.page));
    if (jobs.get(sheet) !== job) return;
    const size = page.getViewport({ scale: 1 });
    sheet.style.aspectRatio = `${size.width} / ${size.height}`;
    const scale = sheet.clientWidth / size.width;
    const viewport = page.getViewport({ scale: scale * Math.min(window.devicePixelRatio || 1, 2) });
    const canvas = h("canvas", { width: Math.floor(viewport.width), height: Math.floor(viewport.height), "aria-hidden": "true" });
    job.task = page.render({ canvas, viewport });
    await job.task.promise;
    // The text lies over the drawing, so the reader can select it, search it and hear it.
    const text = h("div", { class: "textLayer" });
    sheet.style.setProperty("--total-scale-factor", scale);
    job.text = new pdfjs.TextLayer({ textContentSource: page.streamTextContent(), container: text, viewport: page.getViewport({ scale }) });
    await job.text.render();
    if (jobs.get(sheet) === job) sheet.replaceChildren(canvas, text);
  }

  function drop(sheet) {
    jobs.get(sheet)?.task?.cancel();
    jobs.get(sheet)?.text?.cancel();
    jobs.delete(sheet);
    sheet.replaceChildren();
  }

  const sheets = Array.from({ length: pdf.numPages }, (_, i) =>
    h("div", { class: "doc-page", role: "group", "aria-label": `Page ${i + 1}`, "data-page": i + 1, style: `aspect-ratio: ${first.width} / ${first.height}` }));
  body.replaceChildren(...sheets);
  sheets.forEach((sheet) => watch.observe(sheet));
  // A new width makes the drawn pages blurred, so each page starts again.
  let width = body.clientWidth;
  const fit = new ResizeObserver(() => {
    if (body.clientWidth === width) return;
    width = body.clientWidth;
    sheets.forEach((sheet) => {
      drop(sheet);
      watch.unobserve(sheet);
      watch.observe(sheet);
    });
  });
  fit.observe(body);
  signal.addEventListener("abort", () => fit.disconnect());
}

function staticSvgElement(source) {
  const tag = source.localName;
  if (source.namespaceURI !== SVG_NS || !Object.hasOwn(DRAWING_ATTRIBUTES, tag)) return null;
  const attributes = Object.fromEntries(DRAWING_ATTRIBUTES[tag].map((name) => [name, source.getAttribute(name)]));
  const node = s(tag, attributes);
  if (tag === "title") {
    node.textContent = source.textContent;
  } else {
    for (const child of source.children) {
      const element = staticSvgElement(child);
      if (element) node.append(element);
    }
  }
  return node;
}

function renderStaticSvg(text) {
  const root = new DOMParser().parseFromString(text, "image/svg+xml").documentElement;
  if (root?.localName !== "svg" || root.namespaceURI !== SVG_NS) return null;
  // Rebuild exported drawing elements. Imported markup can contain active content.
  const drawing = staticSvgElement(root);
  const stroke = /^--stroke:(\d+(?:\.\d+)?)$/.exec(root.getAttribute("style") || "");
  if (stroke) drawing.style.setProperty("--stroke", stroke[1]);
  return drawing;
}

// The rollout that the "Per rollout review" section shows, as [model id, brief id].
let picked = null;
// Counts the rollouts shown, so a slow load cannot draw over a later one.
let rolloutId = 0;

// The first rollout of the first brief: the section shows it until the reader picks another one.
function firstRollout() {
  for (const brief of index.briefs) {
    const model = index.models.find((m) => rolloutSummary(m.id, brief.id));
    if (model) return [model.id, brief.id];
  }
  return null;
}

// The close function of the open dropdown, so that a second dropdown closes the first one.
let openPick = null;
// A press outside the open dropdown closes it. The blur of its button does the same, but a page with no focus gets no blur.
document.addEventListener("pointerdown", (event) => {
  if (openPick && !event.target.closest(".pick")) openPick();
});
// The press that the next click belongs to: its dropdown button, and if the list was open at the start of the press.
let pickPress = null;
// A press that ends off its button, or that the browser cancels, gives no click, so a later click must not get its state.
for (const type of ["pointerup", "pointercancel"]) {
  document.addEventListener(type, (event) => {
    if (pickPress && (type === "pointercancel" || !pickPress.button.contains(event.target))) pickPress = null;
  });
}
// Counts the dropdowns, for the id of each list.
let pickCount = 0;

// A 16px line icon for the dropdowns: the chevron of the button and the check of the chosen option.
function pickIcon(cls, d) {
  const path = s("path", { d, fill: "none", stroke: "currentColor", "stroke-width": 1.5, "stroke-linecap": "round", "stroke-linejoin": "round" });
  return s("svg", { class: cls, viewBox: "0 0 16 16", width: 16, height: 16, "aria-hidden": "true" }, path);
}

// One dropdown: a button that shows the value, and a list of options under it. Focus stays on the button, and
// aria-activedescendant names the option that the keys are on. set(options, value) fills it: each option has an id, a
// text and an optional icon function. onPick gets the id of the option that the reader chose.
function dropdown(label, onPick) {
  pickCount += 1;
  const listId = `pick-${pickCount}`;
  const shown = h("span", { class: "pick-value" });
  const button = h(
    "button",
    { type: "button", class: "pick-button", role: "combobox", "aria-label": label, "aria-haspopup": "listbox", "aria-expanded": "false", "aria-controls": listId },
    shown,
    pickIcon("pick-chevron", "M4 6l4 4 4-4"),
  );
  const list = h("ul", { class: "pick-list", id: listId, role: "listbox", "aria-label": label, hidden: true });
  const root = h("div", { class: "pick" }, button, list);
  let options = [];
  let value = null;
  let active = -1;
  let typed = "";
  let typedAt = 0;

  const face = (option) => [option.icon ? option.icon() : null, h("span", { class: "pick-text" }, option.text)];
  const setActive = (i, scroll = true) => {
    active = i;
    [...list.children].forEach((item, n) => item.classList.toggle("active", n === i));
    const item = list.children[i];
    if (!item) return button.removeAttribute("aria-activedescendant");
    button.setAttribute("aria-activedescendant", item.id);
    if (scroll) item.scrollIntoView({ block: "nearest" });
  };
  const close = () => {
    if (list.hidden) return;
    list.hidden = true;
    button.setAttribute("aria-expanded", "false");
    button.removeAttribute("aria-activedescendant");
    if (openPick === close) openPick = null;
  };
  const open = () => {
    if (openPick) openPick();
    openPick = close;
    list.hidden = false;
    button.setAttribute("aria-expanded", "true");
    setActive(options.findIndex((option) => option.id === value));
  };
  const choose = (i) => {
    close();
    if (options[i] && options[i].id !== value) onPick(options[i].id);
  };

  root.set = (next, id) => {
    options = next;
    value = id;
    shown.replaceChildren(...face(options.find((option) => option.id === id)).filter(Boolean));
    list.replaceChildren(
      ...options.map((option, i) => {
        const on = option.id === id;
        return h("li", { id: `${listId}-${i}`, role: "option", "aria-selected": String(on) }, face(option), on && pickIcon("pick-check", "M3.5 8.5l3 3 6-7"));
      }),
    );
  };

  // Safari, and Firefox on macOS, do not focus a button on a press, so the press blurs it and the blur closes the list
  // before the click comes. The click then goes by the state at the start of the press, or a second press would open the
  // list again.
  button.addEventListener("pointerdown", (event) => {
    pickPress = event.button === 0 ? { button, wasOpen: !list.hidden } : null;
  });
  // Safari does not focus a button on a click, and the keys and the blur need the focus.
  button.addEventListener("click", (event) => {
    // A click from the keyboard or a screen reader has no press before it (detail 0), so it goes by the state now.
    const press = event.detail > 0 && pickPress?.button === button ? pickPress : null;
    pickPress = null;
    const wasOpen = press ? press.wasOpen : !list.hidden;
    button.focus();
    if (wasOpen) close();
    else open();
  });
  button.addEventListener("blur", close);
  button.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const { key } = event;
    const last = options.length - 1;
    if (key === "Escape" || key === "Tab") return close();
    if (key === "Enter" || key === " ") {
      event.preventDefault();
      if (list.hidden) open();
      else choose(active);
    } else if (key === "ArrowDown" || key === "ArrowUp" || key === "Home" || key === "End") {
      event.preventDefault();
      const wasShut = list.hidden;
      if (wasShut) open();
      if (key === "Home") setActive(0);
      else if (key === "End") setActive(last);
      else if (!wasShut) setActive(Math.min(last, Math.max(0, active + (key === "ArrowDown" ? 1 : -1))));
    } else if (key.length === 1) {
      // Type-ahead: the letters typed in the last half second go to the next option that starts with them.
      const now = Date.now();
      typed = now - typedAt < 500 ? typed + key.toLowerCase() : key.toLowerCase();
      typedAt = now;
      if (list.hidden) open();
      const from = typed.length === 1 ? active + 1 : active;
      const order = options.map((_, i) => (from + i + options.length) % options.length);
      const hit = order.find((i) => options[i].text.toLowerCase().startsWith(typed));
      if (hit !== undefined) setActive(hit);
    }
  });
  // Firefox clicks a button when the space key comes up, and that click would close the list again.
  button.addEventListener("keyup", (event) => {
    if (event.key === " ") event.preventDefault();
  });
  // A press on the list must not take the focus from the button, because the blur closes the list.
  list.addEventListener("mousedown", (event) => event.preventDefault());
  list.addEventListener("click", (event) => {
    const item = event.target.closest("li");
    if (item) choose([...list.children].indexOf(item));
  });
  list.addEventListener("pointermove", (event) => {
    const item = event.target.closest("li");
    const i = item ? [...list.children].indexOf(item) : -1;
    if (i !== -1 && i !== active) setActive(i, false);
  });
  return root;
}

// The two dropdowns above the rollout: the brief, then the models that have a rollout on that brief. Its set method
// fills both from the rollout that shows.
function rolloutPicker() {
  const colors = makerColors(index.models);
  const briefs = dropdown("Brief", (id) => {
    const keep = picked && rolloutSummary(picked[0], id) ? picked[0] : index.models.find((m) => rolloutSummary(m.id, id)).id;
    showRollout(keep, id);
  });
  const models = dropdown("Model", (id) => showRollout(id, picked[1]));
  const root = h("div", { class: "rollout-pick" }, briefs, models);
  root.set = (modelId, briefId) => {
    const withRollout = index.briefs.filter((b) => index.models.some((m) => rolloutSummary(m.id, b.id)));
    briefs.set(withRollout.map((b) => ({ id: b.id, text: b.title })), briefId);
    const ran = index.models.filter((m) => rolloutSummary(m.id, briefId));
    models.set(ran.map((m) => ({ id: m.id, text: m.label, icon: () => makerIcon(m, colors.get(m.id)) })), modelId);
  };
  return root;
}

// Shows one rollout under the two dropdowns. from is the key of the stepper button that asked for it, or null.
async function showRollout(modelId, briefId, from = null) {
  rolloutId += 1;
  const token = rolloutId;
  picked = [modelId, briefId];
  const box = document.querySelector(".rollout");
  if (!box) return;
  const pick = document.querySelector(".rollout-pick");
  if (pick) pick.set(modelId, briefId);
  const base = `data/rollouts/${encodeURIComponent(modelId)}/${encodeURIComponent(briefId)}`;
  let run;
  let drawing = null;
  try {
    run = await getJSON(`${base}.json`);
    try {
      const response = await fetch(`${base}.svg`);
      if (response.ok) drawing = renderStaticSvg(await response.text());
    } catch (_) {
      drawing = null;
    }
  } catch (error) {
    if (token === rolloutId && box.isConnected) box.replaceChildren(h("p", { class: "empty" }, `Could not load this rollout: ${error.message}.`));
    return;
  }
  // A later pick owns the section; drawing this one would overwrite it.
  if (token !== rolloutId || !box.isConnected) return;
  disposeModel?.();
  disposeModel = null;
  hideTip();
  const brief = run.brief;
  const target = run.score?.target_m ?? brief.objective.target_m;
  // Joins the launch replay and the flight charts: each side sets its function, and the other side calls it.
  const link = { toCharts: null, toReplay: null };
  const issues = (run.issues || []).length ? h("div", { class: "notes" }, h("div", { class: "note err" }, run.issues.join("\n"))) : null;

  const rocket = [];
  // The 3D model holds the launch replay, so it comes right after the summary.
  const model = run.model3d ? card({ title: "3D model" }, rocketModel(`${base}.glb`, run, link), modelStepper(modelId, briefId)) : null;
  if (drawing) {
    rocket.push(card({ title: "Side view" }, h("figure", { class: "rocket" }, drawing), rocketFacts(run)));
  } else if (!run.model3d) {
    rocket.push(card({}, h("p", { class: "empty" }, "No rocket was built for this rollout.")));
  }
  const stats = [
    stat(statusMark(run.status), "Status", "status"),
    stat(fmt(run.quality), "Quality", "quality"),
    stat(fmt(run.reward), "Reward", "reward"),
  ];
  // Where possible, every row holds the same number of cards: the column count divides the number of cards. The style
  // sheet picks the count for the width of the window: at most 6 columns, then at most 3, then at most 2, then 1.
  // Some numbers of cards have no such count above 1: 5 cards at the 3-column width, and 7 cards at the 6-column and
  // 3-column widths. The grid then keeps as many columns as fit, so its last row can be short. At the 2-column width,
  // it uses one column.
  const summary = h("div", { class: "highlights" }, stats);
  for (const most of [6, 3, 2]) {
    const count = Math.max(...[1, 2, 3, 4, 5, 6].filter((n) => n <= most && stats.length % n === 0));
    const fits = count > 1 || most === 2;
    summary.style.setProperty(`--cols-${most}`, fits ? `repeat(${count}, minmax(0, 1fr))` : "repeat(auto-fit, minmax(220px, 1fr))");
  }

  const part = (title, icon, ...body) => [h("h3", { class: "sub-head" }, viewIcon(icon), title), ...body];
  // replaceChildren writes a null as the text "null", so the parts that a rollout can lack are filtered out.
  const parts = [
    issues,
    ...part("Summary", "summary", summary),
    ...(model ? part("3D model and launch", "model", model) : []),
    ...(rocket.length ? part("Rocket", "rocket", ...rocket) : []),
    ...part("Checks", "checks", card({}, scrollBox(checksTable(run.checks || []), "Checks table"))),
    ...part("Flight", "flight", card({}, flightCharts(run, target, link))),
    ...part("Trajectory", "trajectory", card({}, trajectory(run))),
  ];
  box.replaceChildren(...parts.filter(Boolean));
  if (from) {
    // A stepper button keeps the reader on the same button, so they can step through every model.
    (box.querySelector(`.stepper button[data-step="${from}"]`) || box.querySelector("figure.rocket3d canvas"))?.focus({ preventScroll: true });
  }
}

// ---------- 3D rocket ----------

// Buttons for the neighbouring 3D models: the other models on this brief.
function modelStepper(modelId, briefId) {
  const models = index.models.filter((m) => rolloutSummary(m.id, briefId)?.model3d);
  const colors = makerColors(index.models);
  const i = models.findIndex((m) => m.id === modelId);
  const side = (key, model, arrow) => {
    if (!model) return h("span", { class: "off", "aria-hidden": "true" }, arrow);
    const mark = makerIcon(model, colors.get(model.id));
    const name = h("span", {}, model.label);
    return h("button", { type: "button", "data-step": key, onclick: () => showRollout(model.id, briefId, key) }, ...(arrow === "←" ? [arrow, mark, name] : [mark, name, arrow]));
  };
  // The row shows no "Model" text: the names in the buttons say what they are. The group label keeps the name.
  return h(
    "nav",
    { class: "stepper", "aria-label": "Other 3D models" },
    h(
      "div",
      { class: "step", role: "group", "aria-label": `Model, ${i + 1} of ${models.length}` },
      side("Model-prev", models[i - 1], "←"),
      side("Model-next", models[i + 1], "→"),
      h("span", { class: "faint" }, `${i + 1} / ${models.length}`),
    ),
  );
}

// The glTF model is Y-up with the nose at the origin and the tail toward -Y. The view turns it to lie nose-left like
// the side view. Parts named shell_* are the nose cone, body tubes and transitions; the toggle makes them see-through.
function rocketModel(url, run, link) {
  const rows = replayRows(run);
  const canvas = h("canvas", {
    tabindex: "0",
    role: "application",
    "aria-roledescription": "3D viewer",
    "aria-label": "3D model of the rocket. Drag or use the arrow keys to turn it. Plus and minus zoom, 0 resets the view.",
  });
  const status = h("div", { class: "status-3d loading", role: "status" }, "Loading the 3D model…");
  const button = (label, icon, attrs = {}) =>
    withTip(h("button", { type: "button", "aria-label": label, disabled: true, ...attrs }, viewIcon(icon)), label, []);
  const replay = rows && replayPanel(rows);
  const buttons = {
    ...(rows && { play: button("Play the launch", "play") }),
    zoomIn: button("Zoom in", "zoomIn"),
    zoomOut: button("Zoom out", "zoomOut"),
    reset: button("Reset view", "reset"),
    toggle: button("See-through body", "seeThrough", { "aria-pressed": "false" }),
    full: button("Full screen", "fullEnter"),
  };
  const { full, ...view } = buttons;
  const figure = h(
    "figure",
    { class: "rocket3d" },
    h(
      "div",
      { class: "stage" },
      canvas,
      status,
      replay?.path,
      replay?.bar,
      h("div", { class: "view-controls" }, Object.values(view), h("span", { class: "divider", "aria-hidden": "true" }), full),
    ),
  );
  // Full screen moves the figure to the body, so no parent can clip it and the page behind it can go inert. A holder
  // of the same height keeps the page's layout and scroll position.
  let holder = null;
  let pageOverflow = "";
  const setFull = (on, refocus = true) => {
    if (on === Boolean(holder)) return;
    hideTip();
    if (on) {
      holder = h("div", { class: "rocket3d-holder", "aria-hidden": "true" });
      holder.style.height = `${figure.offsetHeight}px`;
      figure.replaceWith(holder);
      document.body.append(figure);
      pageOverflow = document.documentElement.style.overflow;
      document.documentElement.style.overflow = "hidden";
      document.addEventListener("keydown", leaveOnEscape);
    } else {
      document.removeEventListener("keydown", leaveOnEscape);
      document.documentElement.style.overflow = pageOverflow;
      if (holder.isConnected) holder.replaceWith(figure);
      else figure.remove();
      holder = null;
    }
    app.inert = on;
    figure.classList.toggle("full", on);
    canvas.dispatchEvent(new CustomEvent("fullchange", { detail: on }));
    const label = on ? "Exit full screen" : "Full screen";
    full.setAttribute("aria-label", label);
    withTip(full, label, []);
    full.replaceChildren(viewIcon(on ? "fullExit" : "fullEnter"));
    // The move takes the keyboard focus off the button.
    if (refocus) full.focus({ preventScroll: true });
  };
  const leaveOnEscape = (event) => {
    if (event.key !== "Escape") return;
    event.preventDefault();
    setFull(false);
    // The focus went back to the button and opened its tooltip. Escape keeps a tooltip closed.
    hideTip();
  };
  full.addEventListener("click", () => setFull(!holder));
  showModel(url, canvas, buttons, rolloutId, () => setFull(false, false), replay && { ...replay, rows, link })
    .then((shown) => {
      if (!shown) return;
      canvas.classList.add("ready");
      status.classList.add("done");
      status.textContent = "3D model loaded.";
      for (const b of Object.values(buttons)) b.disabled = false;
    })
    .catch((error) => {
      status.classList.remove("loading");
      // The empty canvas must not take focus or claim to be a working viewer.
      // If the reader is on it, focus moves to the stepper (or the figure) first, so it is not lost to the body.
      if (document.activeElement === canvas) {
        const next = figure.closest(".card")?.querySelector(".stepper button") ?? figure;
        if (next === figure) figure.setAttribute("tabindex", "-1");
        next.focus({ preventScroll: true });
      }
      canvas.removeAttribute("tabindex");
      canvas.setAttribute("aria-hidden", "true");
      status.textContent = `The 3D model could not load: ${error.message}`;
    });
  return figure;
}

// Shows the model and returns true, or returns false when the reader left the rollout while it loaded.
async function showModel(url, canvas, buttons, token, leaveFull, replay) {
  const THREE = await import("three");
  const { GLTFLoader } = await import("three/addons/loaders/GLTFLoader.js");
  const { OrbitControls } = await import("three/addons/controls/OrbitControls.js");
  const gltf = await new GLTFLoader().loadAsync(url);
  if (!canvas.isConnected || token !== rolloutId) return false;
  const rocket = gltf.scene;
  rocket.rotation.z = Math.PI / 2;
  rocket.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(rocket);
  // An empty model has no size to frame, so the caller shows a message in place of a blank canvas.
  if (box.isEmpty()) throw new Error("the model has no parts.");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  // A later step can fail, so the renderer frees its WebGL context then; browsers allow only a few.
  let resize;
  let controls;
  let fit;
  let frame = 0;
  // Set when the reader leaves the page, so a late click or key cannot restart the frame loop.
  let disposed = false;
  // Set by the launch replay: frees the objects that the replay adds to the scene.
  let freeReplay = null;
  try {
    renderer.setPixelRatio(window.devicePixelRatio);
    const scene = new THREE.Scene();
    scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8a8a, 2.2));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(1, 2, 3);
    scene.add(sun);
    scene.add(rocket);
    const centre = box.getCenter(new THREE.Vector3());
    const length = box.getSize(new THREE.Vector3()).length();
    const camera = new THREE.PerspectiveCamera(30, 1, length / 100, length * 10);
    controls = new OrbitControls(camera, canvas);
    // OrbitControls sets touch-action: none on the canvas. A vertical swipe must still scroll the page on a phone.
    canvas.style.touchAction = "pan-y";
    controls.target.copy(centre);
    // The far plane is ten lengths away, so the zoom stops well before the rocket is cut off.
    controls.minDistance = length * 0.15;
    controls.maxDistance = length * 5;
    // Damping lets a drag coast to a stop. Readers who ask for reduced motion get a view that stops with the pointer.
    controls.enableDamping = !reduce;
    controls.dampingFactor = 0.12;
    // The wheel zooms only after a click on the model, so scrolling down the page does not get caught by the canvas.
    controls.enableZoom = false;
    let fullScreen = false;
    canvas.addEventListener("pointerdown", () => {
      controls.enableZoom = true;
    });
    canvas.addEventListener("pointerleave", () => {
      controls.enableZoom = fullScreen;
    });
    // Full screen has no page to scroll, so the wheel zooms at once and a vertical swipe turns the model.
    canvas.addEventListener("fullchange", (event) => {
      fullScreen = event.detail;
      controls.enableZoom = fullScreen;
      canvas.style.touchAction = fullScreen ? "none" : "pan-y";
      fit();
    });

    // One animation frame loop runs the tweens and the damping. It stops when nothing moves, so an idle page draws nothing.
    const tweens = new Map();
    const tick = () => {
      const now = performance.now();
      for (const [key, run] of tweens) if (run(now)) tweens.delete(key);
      const moving = controls.update();
      renderer.render(scene, camera);
      frame = tweens.size || moving ? requestAnimationFrame(tick) : 0;
    };
    const wake = () => {
      if (!disposed && !frame) frame = requestAnimationFrame(tick);
    };
    // Runs step(k) with k eased from 0 to 1 over ms (exponential ease-out); a new tween with the same key replaces the old.
    const animate = (key, ms, step, done) => {
      if (reduce) {
        tweens.delete(key);
        step(1);
        done?.();
      } else {
        const start = performance.now();
        tweens.set(key, (now) => {
          const t = Math.min(1, (now - start) / ms);
          step(t === 1 ? 1 : 1 - 2 ** (-10 * t));
          if (t === 1) done?.();
          return t === 1;
        });
      }
      wake();
    };
    controls.addEventListener("change", wake);
    // A drag takes over from a glide that is still running.
    controls.addEventListener("start", () => {
      tweens.delete("view");
      aim = null;
      spare = 1;
      wake();
    });

    // A view is the camera's place around the target, as a sphere position, plus the target.
    const offset = new THREE.Vector3();
    const viewNow = () => ({ s: new THREE.Spherical().setFromVector3(offset.copy(camera.position).sub(controls.target)), t: controls.target.clone() });
    const copyView = (v) => ({ s: v.s.clone(), t: v.t.clone() });
    let home = null;
    // The view a glide is heading to, so a second key press adds to it instead of to a point part of the way there.
    let aim = null;
    // The part of a resize that the zoom limits cut off. The next resize gives it back, until the reader moves the view.
    let spare = 1;
    const glide = (to, ms) => {
      spare = 1;
      const from = viewNow();
      // Turn the short way round.
      const turn = Math.atan2(Math.sin(to.s.theta - from.s.theta), Math.cos(to.s.theta - from.s.theta));
      const s = new THREE.Spherical();
      aim = copyView(to);
      animate(
        "view",
        ms,
        (k) => {
          s.set(from.s.radius + (to.s.radius - from.s.radius) * k, from.s.phi + (to.s.phi - from.s.phi) * k, from.s.theta + turn * k);
          controls.target.lerpVectors(from.t, to.t, k);
          camera.position.setFromSpherical(s).add(controls.target);
        },
        () => {
          aim = null;
        },
      );
    };
    const nextView = () => (aim ? copyView(aim) : viewNow());
    const zoom = (factor) => {
      const v = nextView();
      v.s.radius = THREE.MathUtils.clamp(v.s.radius * factor, controls.minDistance, controls.maxDistance);
      glide(v, 200);
    };
    const resetView = () => home && glide(copyView(home), 450);
    const turnBy = (theta, phi) => {
      const v = nextView();
      v.s.theta += THREE.MathUtils.degToRad(theta);
      v.s.phi = THREE.MathUtils.clamp(v.s.phi + THREE.MathUtils.degToRad(phi), 0.05, Math.PI - 0.05);
      glide(v, 200);
    };
    canvas.addEventListener("keydown", (event) => {
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      const keys = {
        ArrowLeft: () => turnBy(15, 0),
        ArrowRight: () => turnBy(-15, 0),
        ArrowUp: () => turnBy(0, -10),
        ArrowDown: () => turnBy(0, 10),
        "+": () => zoom(0.8),
        "=": () => zoom(0.8),
        "-": () => zoom(1.25),
        _: () => zoom(1.25),
        0: resetView,
        Home: resetView,
      };
      if (!Object.hasOwn(keys, event.key)) return;
      event.preventDefault();
      keys[event.key]();
    });
    buttons.zoomIn.addEventListener("click", () => zoom(0.8));
    buttons.zoomOut.addEventListener("click", () => zoom(1.25));
    buttons.reset.addEventListener("click", resetView);

    // The distance that frames the rocket's length across the canvas width.
    const homeDistance = () => {
      const halfHeight = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
      return (0.6 * length) / Math.min(halfHeight * camera.aspect, halfHeight * 4);
    };
    fit = () => {
      const { width, height } = canvas.getBoundingClientRect();
      if (!width || !height) return;
      const before = homeDistance();
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      const scale = homeDistance() / before;
      if (home && scale !== 1) {
        // A new shape needs a new distance, or the rocket's ends go off the canvas. The reader's turn and zoom stay.
        const target = aim && copyView(aim);
        tweens.delete("view");
        aim = null;
        home.s.radius *= scale;
        const view = viewNow();
        // During a glide, the spare part belongs to the glide's target.
        const wanted = view.s.radius * scale * (target ? 1 : spare);
        view.s.radius = THREE.MathUtils.clamp(wanted, controls.minDistance, controls.maxDistance);
        if (!target) spare = wanted / view.s.radius;
        camera.position.setFromSpherical(view.s).add(controls.target);
        controls.update();
        if (target) {
          // A glide was on its way: finish it at the new distance.
          const far = target.s.radius * scale * spare;
          target.s.radius = THREE.MathUtils.clamp(far, controls.minDistance, controls.maxDistance);
          glide(target, 200);
          spare = far / target.s.radius;
        }
      }
      if (!home) {
        // Set the home view once.
        camera.position.copy(centre).add(new THREE.Vector3(0.2, 0.25, 1).normalize().multiplyScalar(homeDistance()));
        controls.update();
        home = viewNow();
      }
      renderer.render(scene, camera);
    };
    resize = new ResizeObserver(fit);
    resize.observe(canvas);

    // Each shell mesh gets its own material copy, so the inside parts that share a material stay solid.
    const shells = [];
    rocket.traverse((node) => {
      // Sculta names the mesh node, or the group above it when a part has several meshes.
      if (node.isMesh && (/^shell_/.test(node.name) || /^shell_/.test(node.parent?.name || ""))) {
        node.material = node.material.clone();
        shells.push(node.material);
      }
    });
    // The shells fade between solid and see-through. A see-through shell stops hiding the parts behind it at the start
    // of the fade out, and hides them again only at the end of the fade in.
    let clear = false;
    const setSolid = (solid) => {
      for (const material of shells) {
        material.transparent = !solid;
        material.depthWrite = solid;
        material.needsUpdate = true;
      }
    };
    buttons.toggle.addEventListener("click", () => {
      clear = !clear;
      buttons.toggle.setAttribute("aria-pressed", String(clear));
      if (clear) setSolid(false);
      const from = shells[0]?.opacity ?? 1;
      const to = clear ? 0.2 : 1;
      animate(
        "shell",
        220,
        (k) => {
          for (const material of shells) material.opacity = from + (to - from) * k;
        },
        () => {
          if (!clear) setSolid(true);
        },
      );
    });

    // The name of the part under the mouse shows in a label next to the pointer. The glTF material carries the part's
    // OpenRocket kind (for example "BodyTube"); the label writes it as words.
    const label = h("div", { class: "part-name", "aria-hidden": "true" }, h("i"), h("span"));
    canvas.after(label);
    const ray = new THREE.Raycaster();
    const point = new THREE.Vector2();
    const hideLabel = () => label.classList.remove("shown");
    canvas.addEventListener("pointermove", (event) => {
      // A touch has no hover, and a pressed button is a drag.
      if (event.pointerType !== "mouse" || event.buttons) return hideLabel();
      const area = canvas.getBoundingClientRect();
      point.set(((event.clientX - area.left) / area.width) * 2 - 1, 1 - ((event.clientY - area.top) / area.height) * 2);
      ray.setFromCamera(point, camera);
      const hits = ray.intersectObject(rocket, true);
      // A see-through shell lets the reader point at the parts inside it.
      const hit = (clear && hits.find((item) => !shells.includes(item.object.material))) || hits[0];
      const kind = hit?.object.material.name;
      if (!kind) return hideLabel();
      const words = kind.replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase();
      label.lastChild.textContent = words[0].toUpperCase() + words.slice(1);
      label.firstChild.style.background = hit.object.material.color.getStyle();
      // The label sits below and right of the pointer, and flips to stay inside the canvas.
      const x = event.clientX - area.left;
      const y = event.clientY - area.top;
      const left = x + 14 + label.offsetWidth > area.width ? x - 14 - label.offsetWidth : x + 14;
      const top = y + 18 + label.offsetHeight > area.height ? y - 10 - label.offsetHeight : y + 18;
      label.style.translate = `${Math.round(left)}px ${Math.round(top)}px`;
      label.classList.add("shown");
    });
    canvas.addEventListener("pointerleave", hideLabel);
    canvas.addEventListener("pointerdown", hideLabel);
    if (replay) {
      freeReplay = launchReplay({ THREE, scene, camera, controls, rocket, box, tweens, wake, replay, button: buttons.play });
    }
  } catch (error) {
    resize?.disconnect();
    controls?.dispose();
    renderer.dispose();
    renderer.forceContextLoss();
    throw error;
  }
  disposeModel?.();
  disposeModel = () => {
    disposed = true;
    leaveFull();
    cancelAnimationFrame(frame);
    resize.disconnect();
    controls.dispose();
    freeReplay?.();
    // The renderer does not free the meshes' GPU buffers and textures, so each one is freed here.
    rocket.traverse((node) => {
      if (!node.isMesh) return;
      node.geometry.dispose();
      for (const material of [node.material].flat()) {
        for (const value of Object.values(material)) if (value?.isTexture) value.dispose();
        material.dispose();
      }
    });
    renderer.dispose();
    // Browsers allow only a few WebGL contexts, so the old one is released now, not at garbage collection.
    renderer.forceContextLoss();
  };
  fit();
  return true;
}

// Returns one wind's flight from liftoff to apogee as rows, or null when there is too little data for a replay. With no
// wind name it is the first wind.
function replayRows(run, wind) {
  const cols = wind ? run.series?.[wind] : Object.values(run.series || {})[0];
  const rows = [];
  (cols?.time_s || []).forEach((t, i) => {
    const alt = cols.altitude_m?.[i];
    if (t === null || alt === null || alt === undefined) return;
    rows.push({ t, alt, x: cols.x_m?.[i] ?? 0, y: cols.y_m?.[i] ?? 0, speed: cols.speed_mps?.[i] ?? null, thrust: cols.thrust_n?.[i] ?? 0 });
  });
  let top = 0;
  rows.forEach((row, i) => {
    if (row.alt > rows[top].alt) top = i;
  });
  const climb = rows.slice(0, top + 1);
  return climb.length > 1 && climb.at(-1).t > climb[0].t ? climb : null;
}

// Closes the open comparison launch, when there is one.
let closeCompare = null;

// Opens the comparison launch of one brief in full screen. Each model's rocket flies its own simulated climb on one
// clock, from one pad each. A plane marks the target altitude, and a table shows the live altitude and the apogee error.
async function compareLaunch(brief, opener) {
  closeCompare?.();
  const models = index.models;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const canvas = h("canvas", { tabindex: "0", "aria-label": "3D field with one rocket for each model. Drag to turn the view." });
  const labels = h("div", { class: "compare-labels", "aria-hidden": "true" });
  const status = h("div", { class: "compare-status", role: "status" }, "Loading the flights…");
  const winds = h("div", { class: "compare-seg", role: "group", "aria-label": "Wind" });
  // The tooltip box of the page is outside the full-screen element, so these buttons use the browser's own tooltip.
  const close = h("button", { type: "button", class: "compare-close", "aria-label": "Close", title: "Close (Esc)" }, viewIcon("close"));
  const play = h("button", { type: "button", "aria-label": "Play", title: "Play (Space)", disabled: true }, viewIcon("play"));
  const range = h("input", { type: "range", min: "0", max: "1", step: "0.01", value: "0", "aria-label": "Flight time", disabled: true });
  // The replay speed: 1 is real time.
  let speed = 1;
  const speeds = h("div", { class: "compare-seg", role: "group", "aria-label": "Speed" });
  for (const factor of [1, 2, 4]) {
    const button = h("button", { type: "button", "aria-pressed": String(factor === speed) }, `${factor}x`);
    button.addEventListener("click", () => {
      speed = factor;
      for (const other of speeds.children) other.setAttribute("aria-pressed", String(other === button));
    });
    speeds.append(button);
  }
  const clock = h("span", {}, "");
  const panel = h("ol", { class: "compare-panel", "aria-label": "Models" });
  const overlay = h(
    "div",
    { class: "compare", role: "dialog", "aria-modal": "true", "aria-label": `Launch comparison, ${brief.title}` },
    canvas,
    labels,
    h(
      "div",
      { class: "compare-top" },
      h("div", { class: "compare-title" }, h("h2", {}, brief.title)),
      h("div", { class: "compare-tools" }, winds, h("span", { class: "divider" }), close),
    ),
    panel,
    h("div", { class: "replay-bar compare-bar" }, play, range, clock, speeds),
    status,
  );
  document.body.append(overlay);
  // The page behind the dialog takes no focus while the dialog is open.
  app.inert = true;
  let closed = false;
  let wasFull = false;
  let free = null;
  let toggle = null;
  const shut = () => {
    if (closed) return;
    closed = true;
    free?.();
    document.removeEventListener("keydown", onKey);
    document.removeEventListener("fullscreenchange", onFull);
    if (document.fullscreenElement === overlay) document.exitFullscreen().catch(() => {});
    overlay.remove();
    app.inert = false;
    closeCompare = null;
    opener?.focus();
  };
  const onFull = () => {
    if (document.fullscreenElement === overlay) wasFull = true;
    else if (wasFull) shut();
  };
  const onKey = (event) => {
    if (event.key === "Escape") shut();
    else if (event.key === " " && !event.target.closest("button, input")) {
      event.preventDefault();
      toggle?.();
    }
  };
  document.addEventListener("keydown", onKey);
  document.addEventListener("fullscreenchange", onFull);
  close.addEventListener("click", shut);
  closeCompare = shut;
  // The request must come before the first await, while the click still counts as a user action. Where the browser
  // refuses full screen, the overlay still covers the whole window.
  overlay.requestFullscreen?.().catch(() => {});
  close.focus();

  let THREE;
  let entries;
  try {
    const [three, { GLTFLoader }, { OrbitControls }] = await Promise.all([
      import("three"),
      import("three/addons/loaders/GLTFLoader.js"),
      import("three/addons/controls/OrbitControls.js"),
    ]);
    THREE = { ...three, OrbitControls };
    const loader = new GLTFLoader();
    entries = await Promise.all(
      models.map(async (model, i) => {
        const summary = rolloutSummary(model.id, brief.id);
        const entry = { model, color: MAKER_COLORS[i % MAKER_COLORS.length], status: summary?.status ?? null, run: null, gltf: null };
        if (!summary) return entry;
        const base = `data/rollouts/${encodeURIComponent(model.id)}/${encodeURIComponent(brief.id)}`;
        // A rollout that does not load stays on its pad as a model with no flight.
        entry.run = await getJSON(`${base}.json`).catch(() => null);
        if (summary.model3d) entry.gltf = await loader.loadAsync(`${base}.glb`).catch(() => null);
        return entry;
      }),
    );
  } catch (error) {
    if (!closed) status.textContent = `Could not load the launch: ${error.message}.`;
    return;
  }
  if (closed) return;
  const windNames = [...new Set(entries.flatMap((entry) => Object.keys(entry.run?.series || {})))];
  const flights = (wind) => entries.map((entry) => (entry.run ? replayRows(entry.run, wind) : null));
  const tops = windNames.flatMap((wind) => flights(wind).map((rows) => (rows ? rows.at(-1).alt : 0)));
  if (!tops.some((top) => top > 0)) {
    status.textContent = "No model has flight data for this brief.";
    return;
  }
  const targetOf = entries.map((entry) => entry.run?.score?.target_m).find(Number.isFinite) ?? brief.objective?.target_m;
  const target = Number.isFinite(targetOf) ? targetOf : null;
  const top = Math.max(target ?? 0, ...tops);
  // A true-size rocket is a dot next to its climb, so each model is drawn at one common length. The paths stay true.
  const length = 0.05 * top;
  const gap = 0.1 * top;
  const padX = (i) => (i - (entries.length - 1) / 2) * gap;
  const fieldWidth = (entries.length + 1) * gap;

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8a8a, 2.2));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(1, 2, 3);
  scene.add(sun);
  const camera = new THREE.PerspectiveCamera(30, 1, top / 200, top * 60);
  const controls = new THREE.OrbitControls(camera, canvas);
  controls.enableDamping = !reduce;
  // The nose is at the flight's altitude, so the ground is one rocket length below zero.
  const ground = new THREE.GridHelper(4 * Math.max(top, fieldWidth), 40, 0x8a8a8a, 0xcfcfcf);
  ground.position.y = -length;
  scene.add(ground);
  const anchors = [];
  const addLabel = (cls, color, text) => {
    const name = h("span", {}, text);
    const el = h("div", { class: `compare-label ${cls}`, style: `--c:${color}` }, color ? h("i", {}) : null, name);
    labels.append(el);
    return { el, name, at: new THREE.Vector3() };
  };
  if (target !== null) {
    const plane = new THREE.PlaneGeometry(fieldWidth, 2 * gap).rotateX(-Math.PI / 2);
    const fill = new THREE.Mesh(plane, new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.06, side: THREE.DoubleSide, depthWrite: false }));
    const edge = new THREE.LineSegments(new THREE.EdgesGeometry(plane), new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.55 }));
    fill.position.y = edge.position.y = target;
    scene.add(fill, edge);
    const mark = addLabel("target", "", `Target ${fmt(target, 4)} m`);
    mark.at.set(-fieldWidth / 2, target, 0);
    anchors.push(mark);
  }
  const noseAxis = new THREE.Vector3(-1, 0, 0);
  const up = new THREE.Vector3(0, 1, 0);
  entries.forEach((entry, i) => {
    const pad = new THREE.Vector3(padX(i), 0, 0);
    const ring = new THREE.Mesh(new THREE.RingGeometry(length * 0.14, length * 0.2, 32).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: entry.color, side: THREE.DoubleSide }));
    ring.position.set(pad.x, -length, 0);
    scene.add(ring);
    // The holder's origin is the nose tip, and the body points along the nose axis.
    const holder = new THREE.Group();
    holder.position.copy(pad);
    holder.quaternion.setFromUnitVectors(noseAxis, up);
    if (entry.gltf) {
      const body = entry.gltf.scene;
      body.rotation.z = Math.PI / 2;
      body.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(body);
      if (!box.isEmpty()) {
        const size = box.getSize(new THREE.Vector3());
        const centre = box.getCenter(new THREE.Vector3());
        body.position.set(-box.min.x, -centre.y, -centre.z);
        const flame = new THREE.Mesh(
          new THREE.ConeGeometry(Math.max(size.y, size.z) * 0.3, 1, 16).translate(0, 0.5, 0).rotateZ(-Math.PI / 2),
          new THREE.MeshBasicMaterial({ color: 0xff8a1e, transparent: true, opacity: 0.85 }),
        );
        flame.position.x = size.x;
        flame.visible = false;
        holder.add(body, flame);
        holder.scale.setScalar(length / size.x);
        Object.assign(entry, { flame, flameLength: size.x * 0.6, body });
      }
    }
    scene.add(holder);
    const trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: entry.color }));
    const tick = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: entry.color }));
    trail.frustumCulled = tick.frustumCulled = false;
    scene.add(trail, tick);
    const label = addLabel("", entry.color, shortLabel(entry.model.label));
    anchors.push(label);
    const value = h("span", { class: "v" }, "");
    const bar = h("b", {});
    const row = h("li", { class: "compare-row", style: `--c:${entry.color}` }, h("i", {}), h("span", {}, shortLabel(entry.model.label)), value, h("div", { class: "err" }, bar));
    Object.assign(entry, { pad, holder, trail, tick, label, value, bar, row, rows: null });
  });

  // Greys a rocket with no flight in the selected wind, and gives a rocket with a flight its own materials back.
  const shade = (entry, grey) => {
    entry.body?.traverse((part) => {
      if (!part.isMesh) return;
      part.userData.own ??= part.material;
      part.userData.grey ??= new THREE.MeshBasicMaterial({ color: 0xb5b5b5, transparent: true, opacity: 0.45 });
      part.material = grey ? part.userData.grey : part.userData.own;
    });
  };

  let duration = 1;
  let maxError = 1;
  let t = 0;
  let playing = false;
  let last = 0;
  let tween = null;
  let frameId = 0;
  const signed = (value) => `${value > 0 ? "+" : value < 0 ? "−" : ""}${Math.abs(value).toFixed(1)} m`;

  const apply = () => {
    for (const entry of entries) {
      const { rows } = entry;
      if (!rows) continue;
      const time = Math.min(Math.max(t, rows[0].t), rows.at(-1).t);
      const i = Math.max(rows.findIndex((row) => row.t >= time), 1);
      const [a, b] = [rows[i - 1], rows[i]];
      const k = b.t > a.t ? (time - a.t) / (b.t - a.t) : 1;
      entry.holder.position.lerpVectors(entry.points[i - 1], entry.points[i], k).add(entry.pad);
      entry.holder.quaternion.setFromUnitVectors(noseAxis, entry.dirs[k < 0.5 ? i - 1 : i]);
      entry.trail.geometry.setDrawRange(0, i + 1);
      const done = t >= rows.at(-1).t;
      entry.tick.visible = done;
      if (entry.flame) {
        const thrust = done ? 0 : a.thrust + (b.thrust - a.thrust) * k;
        entry.flame.visible = thrust > 0;
        entry.flame.scale.x = Math.max((entry.flameLength * thrust) / entry.maxThrust, 1e-6);
      }
      const alt = a.alt + (b.alt - a.alt) * k;
      const error = target === null ? null : entry.apogee - target;
      const speed = a.speed === null || b.speed === null ? null : a.speed + (b.speed - a.speed) * k;
      entry.alt = alt;
      entry.done = done;
      entry.value.textContent = done ? `${fmt(entry.apogee, 4)} m${error === null ? "" : `, ${signed(error)}`}` : `${Math.round(alt)} m${speed === null ? "" : `, ${Math.round(speed)} m/s`}`;
      entry.label.name.textContent = shortLabel(entry.model.label) + (done && error !== null ? ` ${signed(error)}` : "");
      const share = done && error !== null ? (50 * Math.abs(error)) / maxError : 0;
      entry.bar.style.width = `${share}%`;
      entry.bar.style.left = `${error !== null && error < 0 ? 50 - share : 50}%`;
    }
    // In flight the highest rocket leads the table. When all rockets are at apogee, the smallest apogee error leads.
    const flying = entries.filter((entry) => entry.rows);
    const byError = target !== null && flying.every((entry) => entry.done);
    const key = (entry) => (!entry.rows ? Infinity : byError ? Math.abs(entry.apogee - target) : -entry.alt);
    const order = [...entries].sort((x, y) => key(x) - key(y)).map((entry) => entry.row);
    if (order.some((row, i) => panel.children[i] !== row)) panel.append(...order);
    range.value = String(t);
    clock.textContent = `${t.toFixed(1)} / ${duration.toFixed(1)} s`;
  };

  // Moves the camera so that the altitudes from lo to hi and all the pads fill the view.
  const frame = (lo, hi) => {
    const half = Math.tan((camera.fov * Math.PI) / 360);
    const dist = 1.12 * Math.max((hi - lo) / (2 * half), fieldWidth / (2 * half * camera.aspect));
    const to = { t: new THREE.Vector3(0, (lo + hi) / 2, 0) };
    to.p = new THREE.Vector3(0.3, 0.1, 1).normalize().multiplyScalar(dist).add(to.t);
    if (reduce || !frameId) {
      camera.position.copy(to.p);
      controls.target.copy(to.t);
      tween = null;
    } else tween = { from: { p: camera.position.clone(), t: controls.target.clone() }, to, start: performance.now() };
  };
  const wholeView = () => frame(-length, top * 1.06);
  const setPlaying = (on) => {
    playing = on;
    last = 0;
    play.replaceChildren(viewIcon(on ? "stop" : "play"));
    play.setAttribute("aria-label", on ? "Pause" : "Play");
    play.title = on ? "Pause (Space)" : "Play (Space)";
  };
  const finish = () => setPlaying(false);
  toggle = () => {
    if (playing) return setPlaying(false);
    if (t >= duration) {
      t = 0;
      wholeView();
    }
    setPlaying(true);
  };

  const setWind = (wind) => {
    for (const button of winds.children) button.setAttribute("aria-pressed", String(button.dataset.wind === wind));
    const all = flights(wind);
    entries.forEach((entry, i) => {
      const rows = (entry.rows = all[i]);
      shade(entry, !rows);
      entry.row.classList.toggle("none", !rows);
      entry.label.el.classList.toggle("none", !rows);
      entry.trail.visible = Boolean(rows);
      entry.tick.visible = false;
      if (!rows) {
        entry.holder.position.copy(entry.pad);
        entry.holder.quaternion.setFromUnitVectors(noseAxis, up);
        if (entry.flame) entry.flame.visible = false;
        entry.value.textContent = entry.status ? (entry.run ? (entry.status === "completed" ? "No flight" : statusInfo(entry.status)[1]) : "Not loaded") : "No rollout";
        entry.label.name.textContent = shortLabel(entry.model.label);
        return;
      }
      entry.points = rows.map((row) => new THREE.Vector3(row.x, row.alt, row.y));
      // The nose follows the direction of travel. Near zero speed that direction is noise, so the last good one stays.
      entry.dirs = [];
      rows.forEach((row, j) => {
        const step = entry.points[Math.min(j + 1, rows.length - 1)].clone().sub(entry.points[Math.max(j - 1, 0)]);
        entry.dirs.push(row.speed > 3 && step.lengthSq() > 0 ? step.normalize() : (entry.dirs[j - 1] || up).clone());
      });
      entry.apogee = rows.at(-1).alt;
      entry.maxThrust = Math.max(...rows.map((row) => row.thrust), 1e-9);
      entry.trail.geometry.dispose();
      entry.trail.geometry = new THREE.BufferGeometry().setFromPoints(entry.points.map((point) => point.clone().add(entry.pad)));
      // A level mark at the apogee, and a line from the apogee to the target altitude: the length of the line is the error.
      const peak = entry.points.at(-1).clone().add(entry.pad);
      const span = [new THREE.Vector3(peak.x - 0.3 * gap, peak.y, peak.z), new THREE.Vector3(peak.x + 0.3 * gap, peak.y, peak.z)];
      if (target !== null) span.push(peak, new THREE.Vector3(peak.x, target, peak.z));
      entry.tick.geometry.dispose();
      entry.tick.geometry = new THREE.BufferGeometry().setFromPoints(span);
    });
    const flown = entries.filter((entry) => entry.rows);
    duration = Math.max(...flown.map((entry) => entry.rows.at(-1).t), 1);
    maxError = Math.max(...flown.map((entry) => (target === null ? 0 : Math.abs(entry.apogee - target))), 1e-9);
    range.max = String(duration);
    panel.replaceChildren(...entries.map((entry) => entry.row));
    t = reduce ? duration : 0;
    wholeView();
    apply();
    if (reduce) finish();
    else setPlaying(flown.length > 0);
  };
  winds.replaceChildren(...windNames.map((wind) => h("button", { type: "button", "data-wind": wind, "aria-pressed": "false", onclick: () => setWind(wind) }, wind)));

  const point = new THREE.Vector3();
  const draw = (now) => {
    frameId = requestAnimationFrame(draw);
    if (playing) {
      if (last) t = Math.min(t + (speed * (now - last)) / 1000, duration);
      last = now;
      apply();
      if (t >= duration) finish();
    }
    if (tween) {
      const k = Math.min((now - tween.start) / 900, 1);
      const ease = 1 - (1 - k) ** 3;
      camera.position.lerpVectors(tween.from.p, tween.to.p, ease);
      controls.target.lerpVectors(tween.from.t, tween.to.t, ease);
      if (k >= 1) tween = null;
    }
    controls.update();
    renderer.render(scene, camera);
    const [width, height] = [overlay.clientWidth, overlay.clientHeight];
    for (const anchor of anchors) {
      point.copy(anchor.holder ? anchor.holder.position : anchor.at).project(camera);
      anchor.el.hidden = point.z > 1;
      // A label stays in view when its anchor is near a side of the screen.
      const w = anchor.el.offsetWidth;
      const [lo, hi] = anchor.holder ? [w / 2 + 4, width - w / 2 - 4] : [w * 1.1 + 4, width - 4];
      const x = Math.min(Math.max(((point.x + 1) / 2) * width, lo), hi);
      anchor.el.style.transform = `translate(${x}px, ${((1 - point.y) / 2) * height}px) translate(${anchor.holder ? "-50%, -150%" : "-110%, -50%"})`;
    }
  };
  entries.forEach((entry) => {
    entry.label.holder = entry.holder;
  });
  const fit = () => {
    const [width, height] = [overlay.clientWidth, overlay.clientHeight];
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  };
  const observer = new ResizeObserver(fit);
  observer.observe(overlay);
  fit();
  // A drag of the reader ends an automatic camera move.
  controls.addEventListener("start", () => {
    tween = null;
  });
  play.addEventListener("click", toggle);
  range.addEventListener("input", () => {
    setPlaying(false);
    t = Number(range.value);
    apply();
  });
  free = () => {
    cancelAnimationFrame(frameId);
    observer.disconnect();
    controls.dispose();
    scene.traverse((part) => {
      part.geometry?.dispose();
      for (const material of [part.material, part.userData?.own, part.userData?.grey].flat()) material?.dispose?.();
    });
    renderer.dispose();
    renderer.forceContextLoss();
  };
  for (const control of [play, range]) control.disabled = false;
  status.remove();
  setWind(windNames[0]);
  frameId = requestAnimationFrame(draw);
}

// Builds the replay's overlay: a small side view of the whole climb with a dot, and a bar with the readout and the time.
function replayPanel(rows) {
  const [width, height, pad] = [72, 96, 8];
  const xs = rows.map((row) => row.x);
  const left = Math.min(...xs);
  const span = Math.max(...xs) - left;
  // One scale for both axes, so the drift shows in its true proportion to the altitude.
  const scale = Math.min((width - 2 * pad) / (span || 1), (height - 2 * pad) / (rows.at(-1).alt || 1));
  const at = (row) => [width / 2 + (row.x - left - span / 2) * scale, height - pad - row.alt * scale];
  const dot = s("circle", { r: 3 });
  const path = h(
    "div",
    { class: "replay-path", hidden: true },
    s("svg", { viewBox: `0 0 ${width} ${height}`, "aria-hidden": "true" }, s("polyline", { points: rows.map((row) => at(row).map((v) => v.toFixed(1)).join(",")).join(" ") }), dot),
  );
  const [time, alt, speed] = [0, 1, 2].map(() => h("span"));
  const range = h("input", { type: "range", min: String(rows[0].t), max: String(rows.at(-1).t), step: "any", "aria-label": "Replay time" });
  const bar = h("div", { class: "replay-bar", hidden: true }, time, range, alt, speed);
  // Shows the replay at time t, with the values of the sample nearest to it, as the charts do.
  const show = (row, t) => {
    const [x, y] = at(row);
    dot.setAttribute("cx", x.toFixed(1));
    dot.setAttribute("cy", y.toFixed(1));
    time.textContent = `${t.toFixed(1)} s`;
    alt.textContent = `${fmt(row.alt)} m`;
    speed.textContent = `${fmt(row.speed)} m/s`;
    range.value = String(t);
  };
  return { path, bar, range, show };
}

// Flies the model along the simulated climb in the 3D view. The rocket stays at the view's centre and the ground and the
// path move past it, so the reader's turn and zoom work as they do for the static model. Returns the release function.
function launchReplay({ THREE, scene, camera, controls, rocket, box, tweens, wake, replay, button }) {
  const { rows, link, path, bar, range, show } = replay;
  const [t0, tEnd] = [rows[0].t, rows.at(-1).t];
  const points = rows.map((row) => new THREE.Vector3(row.x, row.alt, row.y));
  // The nose follows the direction of travel. Near zero speed that direction is noise, so the last good one stays.
  const dirs = [];
  rows.forEach((row, i) => {
    const step = points[Math.min(i + 1, rows.length - 1)].clone().sub(points[Math.max(i - 1, 0)]);
    dirs.push(row.speed > 3 && step.lengthSq() > 0 ? step.normalize() : (dirs[i - 1] || new THREE.Vector3(0, 1, 0)).clone());
  });
  const size = box.getSize(new THREE.Vector3());
  const centre = box.getCenter(new THREE.Vector3());
  // The model lies along x with its nose at the low end.
  const noseAxis = new THREE.Vector3(-1, 0, 0);
  const nose = new THREE.Vector3(box.min.x, centre.y, centre.z);
  const reach = Math.max(100, 1.5 * Math.max(...rows.map((row) => Math.hypot(row.x, row.y))));
  const grid = new THREE.GridHelper(2 * reach, Math.round(reach / 5), 0x8a8a8a, 0xbdbdbd);
  // The tail stands on the ground at liftoff, and the flight data gives the altitude of the nose from there.
  grid.position.y = -size.x;
  const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(points), new THREE.LineBasicMaterial({ color: 0x338ced }));
  const world = new THREE.Group().add(grid, line);
  // A cone with its base at the tail and its tip behind the rocket; its length follows the thrust.
  const flame = new THREE.Mesh(
    new THREE.ConeGeometry(size.x * 0.03, 1, 16).translate(0, 0.5, 0).rotateZ(-Math.PI / 2),
    new THREE.MeshBasicMaterial({ color: 0xff8a1e, transparent: true, opacity: 0.85 }),
  );
  flame.position.set(box.max.x, centre.y, centre.z);
  const flight = new THREE.Group().add(flame);
  const maxThrust = Math.max(...rows.map((row) => row.thrust), 1e-9);
  let on = false;
  let t = t0;
  let last = 0;
  let saved = null;

  const apply = (time, quiet = false) => {
    t = Math.min(Math.max(time, t0), tEnd);
    const i = Math.max(rows.findIndex((row) => row.t >= t), 1);
    const [a, b] = [rows[i - 1], rows[i]];
    const k = b.t > a.t ? (t - a.t) / (b.t - a.t) : 1;
    flight.quaternion.setFromUnitVectors(noseAxis, dirs[i - 1].clone().lerp(dirs[i], k).normalize());
    // The turn is about the model's centre, so the model stays in the middle of the view.
    flight.position.copy(centre).sub(centre.clone().applyQuaternion(flight.quaternion));
    const noseNow = nose.clone().applyQuaternion(flight.quaternion).add(flight.position);
    world.position.copy(noseNow).sub(points[i - 1].clone().lerp(points[i], k));
    const thrust = a.thrust + (b.thrust - a.thrust) * k;
    flame.visible = thrust > 0;
    flame.scale.x = Math.max((0.3 * size.x * thrust) / maxThrust, 1e-6);
    show(k < 0.5 ? a : b, t);
    if (!quiet) link.toCharts?.(t);
    wake();
  };
  const pause = () => tweens.delete("replay");
  const play = () => {
    if (!on || t >= tEnd) return;
    last = performance.now();
    tweens.set("replay", (now) => {
      // A background tab stops the frames; the cap keeps the replay from a jump when the frames start again.
      apply(t + Math.min(now - last, 100) / 1000);
      last = now;
      return t >= tEnd;
    });
    wake();
  };
  const label = (text, icon) => {
    button.setAttribute("aria-label", text);
    withTip(button, text, []);
    button.replaceChildren(viewIcon(icon));
  };
  const start = () => {
    on = true;
    // The replay takes over from a view glide that is still running, as a drag does.
    controls.dispatchEvent({ type: "start" });
    saved = { position: camera.position.clone(), far: camera.far };
    // The ground and the path are far outside the static model's view range.
    camera.far = 2 * (rows.at(-1).alt + 2 * reach);
    camera.updateProjectionMatrix();
    // The rocket stands up in the replay, so the camera moves back until the full length and the flame fit above the time bar.
    const offset = camera.position.clone().sub(controls.target);
    const need = Math.min((0.9 * size.x) / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)), controls.maxDistance);
    if (offset.length() < need) camera.position.copy(controls.target).add(offset.setLength(need));
    flight.add(rocket);
    scene.add(flight, world);
    path.hidden = false;
    bar.hidden = false;
    label("Stop the replay", "stop");
    apply(t0);
    play();
  };
  const stop = () => {
    on = false;
    pause();
    scene.add(rocket);
    scene.remove(flight, world);
    camera.position.copy(saved.position);
    camera.far = saved.far;
    camera.updateProjectionMatrix();
    path.hidden = true;
    bar.hidden = true;
    label("Play the launch", "play");
    link.toCharts?.(null);
    wake();
  };
  button.addEventListener("click", () => (on ? stop() : start()));
  range.addEventListener("input", () => {
    pause();
    apply(Number(range.value));
  });
  range.addEventListener("change", play);
  // The charts call this with their cursor's time. A true answer means the replay put its own time on the charts.
  link.toReplay = (time) => {
    if (!on) return false;
    if (time !== null) {
      pause();
      apply(time, true);
      return false;
    }
    link.toCharts?.(t);
    play();
    return true;
  };
  return () => {
    link.toReplay = null;
    for (const object of [grid, line, flame]) {
      object.geometry.dispose();
      object.material.dispose();
    }
  };
}

function stat(value, key, icon) {
  return h("div", { class: "stat" }, h("div", { class: "k" }, icon ? viewIcon(icon) : null, key), h("div", { class: "v" }, value));
}

function findMotor(designText) {
  try {
    const stack = [JSON.parse(designText)];
    const motors = [];
    while (stack.length) {
      const node = stack.pop();
      if (node && typeof node === "object") {
        if (node.motor_mount?.motor) motors.push(node.motor_mount.motor);
        for (const value of Object.values(node)) if (value && typeof value === "object") stack.push(value);
      }
    }
    return motors.map((m) => `${m.manufacturer} ${m.designation}`).join(", ");
  } catch (_) {
    return null;
  }
}

function rocketFacts(run) {
  const f = run.facts || {};
  const flight = (run.flights || [])[0] || {};
  const item = (k, v) => (v ? h("span", {}, `${k} `, h("b", {}, v)) : null);
  return h(
    "div",
    { class: "facts" },
    item("Length", f.length_m && `${fmt(f.length_m)} m`),
    item("Diameter", f.max_body_diameter_m && `${fmt(f.max_body_diameter_m * 1000)} mm`),
    item("Liftoff mass", flight.liftoff_mass_kg && `${fmt(flight.liftoff_mass_kg)} kg`),
    item("Motor", findMotor(run.design)),
    item("Stability off the rail", (run.flights || []).map((x) => fmt(x.stability_rail_exit_cal, 2)).join(" / ") + " cal"),
  );
}

// Check values and limits can be numbers, strings, lists of pairs or objects.
// Long lists (the allowed motors) show three items and a count; the tooltip has all.
function cellText(v) {
  if (v === null || v === undefined) return "";
  if (typeof v === "number") return fmt(v);
  if (Array.isArray(v)) {
    const items = v.map(itemText);
    return items.length > 4 ? `${items.slice(0, 3).join(", ")} … +${items.length - 3} more` : items.join(", ");
  }
  if (typeof v === "object") return Object.entries(v).map(([k, x]) => `${humanize(k.replace(/_(m|kg|s|n|ns|cal|deg)$/, ""))} ${cellText(x)}`).join(", ");
  return String(v);
}

// One list item: a pair such as (diameter, length) keeps its numbers together.
function itemText(x) {
  return Array.isArray(x) ? x.map(cellText).join(" × ") : cellText(x);
}

function fullText(v) {
  return Array.isArray(v) && v.length > 4 ? v.map(itemText).join(", ") : undefined;
}

// One icon for each check category: a balance, a flight path, a shield and a parachute.
const CHECK_ICON = {
  legal: "M8 2.5v11M5 13.5h6M3.2 4.5h9.6M3.2 4.5 1.5 9a1.8 1.8 0 0 0 3.4 0L3.2 4.5zM12.8 4.5 11.1 9a1.8 1.8 0 0 0 3.4 0l-1.7-4.5z",
  flight: "M2 13.5C3.5 7.5 7.5 3.5 13.5 2.5M13.5 2.5l-3.4.3M13.5 2.5l-.8 3.3",
  safety: "M8 1.8l5 1.8v4c0 3.2-2.1 5.4-5 6.6-2.9-1.2-5-3.4-5-6.6v-4l5-1.8zM5.8 8l1.6 1.6 2.9-3.1",
  recovery: "M2 7a6 6 0 0 1 12 0zM2 7l6 7M14 7l-6 7M8 7v7",
};

function checksTable(checks) {
  if (!checks.length) return h("p", { class: "empty" }, "No checks ran because OpenRocket did not fly the design.");
  const groups = [
    ["legal", "Legal"],
    ["flight", "Flight"],
    ["safety", "Safety"],
    ["recovery", "Recovery"],
  ];
  for (const c of checks) if (!groups.some(([g]) => g === c.category)) groups.push([c.category, humanize(c.category)]);
  const rows = [];
  for (const [category, title] of groups) {
    const items = checks.filter((c) => c.category === category).sort((a, b) => Number(a.passed) - Number(b.passed));
    if (!items.length) continue;
    const icon = CHECK_ICON[category] ? s("svg", { class: "status-icon", viewBox: "0 0 16 16", "aria-hidden": "true" }, s("path", { d: CHECK_ICON[category] })) : null;
    rows.push(h("tr", { class: "group" }, h("td", { colspan: 6 }, h("span", {}, icon, title))));
    for (const c of items) {
      rows.push(
        h(
          "tr",
          { class: c.passed ? "" : "failed" },
          h("td", { class: c.passed ? "pass" : "fail" }, c.passed ? "✓ pass" : "✕ fail"),
          h("td", {}, humanize(c.check_id), c.detail ? h("div", { class: "faint", style: "font-size:12px" }, c.detail) : null),
          h("td", { class: "num", title: fullText(c.value) }, cellText(c.value) || "–"),
          h("td", { class: "num muted", title: fullText(c.limit) }, `${cellText(c.limit)} ${c.unit || ""}`),
          h("td", { class: "muted" }, c.condition || ""),
          h("td", { class: "faint" }, c.source === "rule" ? "rule book" : humanize(c.source || "")),
        ),
      );
    }
  }
  return h(
    "table",
    { class: "checks" },
    h("thead", {}, h("tr", {}, h("th", {}, ""), h("th", {}, "Check"), h("th", { class: "num" }, "Value"), h("th", { class: "num" }, "Limit"), h("th", {}, "Wind"), h("th", {}, "Source"))),
    h("tbody", {}, rows),
  );
}

// ---------- flight charts ----------

const CHARTS = [
  { title: "Altitude", unit: "m", y: (r) => r.altitude_m, target: true },
  { title: "Vertical speed", unit: "m/s", y: (r) => r.vertical_speed_mps },
  { title: "Acceleration", unit: "m/s²", y: (r) => r.acceleration_mps2 },
  { title: "Mach", unit: "", y: (r) => r.mach },
  { title: "Stability", unit: "cal", y: (r) => r.stability_cal },
  { title: "Angle of attack", unit: "°", y: (r) => r.angle_of_attack_deg },
  { title: "Thrust", unit: "N", y: (r) => r.thrust_n, single: true },
  { title: "Drag", unit: "N", y: (r) => r.drag_n },
  { title: "Mass", unit: "kg", y: (r) => r.mass_kg, single: true },
  { title: "Drift from the pad", unit: "m", y: (r) => (r.x_m === null || r.y_m === null ? null : Math.hypot(r.x_m, r.y_m)) },
];
const EVENT_LABELS = {
  LAUNCHROD: "rail",
  BURNOUT: "burnout",
  APOGEE: "apogee",
  RECOVERY_DEVICE_DEPLOYMENT: "deploy",
  STAGE_SEPARATION: "separation",
  GROUND_HIT: "landing",
};

function flightCharts(run, target, link) {
  const conditions = Object.keys(run.series || {});
  if (!conditions.length) return h("p", { class: "empty" }, "There is no flight data because OpenRocket did not fly the design.");
  const flights = conditions.map((id) => {
    const cols = run.series[id];
    const rows = cols.time_s.map((_, i) => Object.fromEntries(Object.keys(cols).map((k) => [k, cols[k][i]])));
    return { id, rows };
  });
  const events = ((run.flights || []).find((f) => f.condition_id === conditions[0])?.events || []).filter((e) => EVENT_LABELS[e.kind]);
  const firstOf = {};
  for (const e of events) if (!(e.kind in firstOf)) firstOf[e.kind] = e;
  const shownEvents = Object.values(firstOf);
  const colors = windColors(conditions.length);
  const container = h("div", { class: "charts" });
  const charts = [];
  const tMax = Math.max(...flights.map((f) => f.rows.at(-1).time_s));
  const show = (t) => {
    for (const c of charts) c.cursor(t);
  };
  link.toCharts = show;
  for (const spec of CHARTS) {
    // A running replay owns the cursor: it takes the time from the chart, or puts its own time back when the pointer leaves.
    const chart = lineChart(spec, spec.single ? flights.slice(0, 1) : flights, colors, tMax, shownEvents, spec.target ? target : null, (t) => {
      if (!link.toReplay?.(t)) show(t);
    });
    charts.push(chart);
    container.append(chart.el);
  }
  return container;
}

function windColors(n) {
  const all = ["var(--wind-1)", "var(--wind-2)", "var(--wind-3)", "var(--wind-4)"];
  if (n <= 1) return ["var(--wind-3)"];
  if (n === 2) return ["var(--wind-2)", "var(--wind-4)"];
  if (n === 3) return ["var(--wind-1)", "var(--wind-2)", "var(--wind-4)"];
  return all.slice(0, n);
}

// Axes that count briefs pass whole = true, so their ticks are whole numbers.
function niceTicks(lo, hi, count = 4, whole = false) {
  if (lo === hi) return [lo];
  const raw = (hi - lo) / count;
  const nice = [1, 2, 2.5, 5, 10].map((m) => m * 10 ** Math.floor(Math.log10(raw))).find((v) => v >= raw) || raw;
  const step = whole ? Math.max(1, Math.ceil(nice)) : nice;
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}

function lineChart(spec, flights, colors, tMax, events, target, onCursor) {
  const H = 150, L = 44, R = 8, T = 10, B = 20;
  // The drawing width follows the chart's real width, so the text keeps its shape at every screen size.
  let W = 460;
  const pts = flights.map((f) => f.rows.filter((r) => r.time_s <= tMax).map((r) => [r.time_s, spec.y(r)]));
  const ys = pts.flat().map((p) => p[1]).filter((v) => v !== null && Number.isFinite(v));
  if (target !== null && target !== undefined) ys.push(target);
  const readout = h("span", { class: "readout" });
  const el = h("div", { class: "chart" }, h("div", { class: "title" }, h("span", { class: "name" }, spec.title + (spec.unit ? ` (${spec.unit})` : "")), readout));
  if (!ys.length) {
    el.append(h("p", { class: "empty" }, "Not recorded."));
    return { el, cursor: () => {} };
  }
  let lo = Math.min(...ys), hi = Math.max(...ys);
  if (lo > 0 && lo < hi * 0.5) lo = 0;
  if (lo === hi) { lo -= 1; hi += 1; }
  const pad = (hi - lo) * 0.06;
  lo -= lo === 0 ? 0 : pad;
  hi += pad;
  const x = (t) => L + (t / tMax) * (W - L - R);
  const y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": spec.title });
  const cursorLine = s("line", { class: "cursor", y1: T, y2: H - B, visibility: "hidden" });
  const hit = s("rect", { y: 0, height: H, fill: "transparent" });
  const draw = () => {
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.replaceChildren();
    for (const v of niceTicks(lo, hi)) {
      svg.append(s("line", { class: "gridline", x1: L, x2: W - R, y1: y(v), y2: y(v) }), s("text", { class: "tick", x: L - 6, y: y(v) + 3, "text-anchor": "end" }, fmt(v)));
    }
    for (const t of niceTicks(0, tMax, 6)) {
      svg.append(s("text", { class: "tick", x: x(t), y: H - 5, "text-anchor": "middle" }, fmt(t)));
    }
    svg.append(s("line", { class: "axis", x1: L, x2: W - R, y1: H - B, y2: H - B }));
    let lastLabel = -Infinity;
    for (const e of [...events].sort((a, b) => a.time_s - b.time_s)) {
      if (e.time_s > tMax) continue;
      svg.append(s("line", { class: "event", x1: x(e.time_s), x2: x(e.time_s), y1: T, y2: H - B }));
      // Labels only on the altitude chart, and only where they do not run into the previous one.
      if (spec.target && x(e.time_s) - lastLabel > 46) {
        svg.append(s("text", { class: "event-label", x: x(e.time_s) + 3, y: T + 8 }, EVENT_LABELS[e.kind]));
        lastLabel = x(e.time_s);
      }
    }
    if (target !== null && target !== undefined) {
      svg.append(s("line", { class: "target", x1: L, x2: W - R, y1: y(target), y2: y(target) }), s("text", { class: "event-label", x: W - R - 2, y: y(target) - 4, "text-anchor": "end" }, `target ${fmt(target)} m`));
    }
    pts.forEach((series, i) => {
      let d = "";
      let pen = false;
      for (const [t, v] of series) {
        if (v === null || !Number.isFinite(v)) { pen = false; continue; }
        d += `${pen ? "L" : "M"}${x(t).toFixed(1)} ${y(v).toFixed(1)}`;
        pen = true;
      }
      svg.append(s("path", { class: "series", d, stroke: colors[spec.single ? colors.length - 1 : i] }));
    });
    hit.setAttribute("x", L);
    hit.setAttribute("width", W - L - R);
    svg.append(cursorLine, hit);
  };
  draw();
  // A hidden tab reports a width of 0; the chart keeps its last drawing until it is shown.
  new ResizeObserver(() => {
    const width = Math.round(svg.clientWidth);
    if (width > 0 && width !== W) {
      W = width;
      draw();
    }
  }).observe(svg);
  const toTime = (event) => {
    const box = svg.getBoundingClientRect();
    const px = ((event.clientX - box.left) / box.width) * W;
    return Math.max(0, Math.min(tMax, ((px - L) / (W - L - R)) * tMax));
  };
  hit.addEventListener("pointermove", (event) => onCursor(toTime(event)));
  hit.addEventListener("pointerleave", () => onCursor(null));
  el.append(svg);
  const cursor = (t) => {
    if (t === null) {
      cursorLine.setAttribute("visibility", "hidden");
      // At rest the readout keeps its text, and so its height, and hides only the time and the values.
      // The wind names stay in view as the legend, and the charts do not move when the cursor comes back.
      readout.classList.add("idle");
      return;
    }
    cursorLine.setAttribute("x1", x(t));
    cursorLine.setAttribute("x2", x(t));
    cursorLine.setAttribute("visibility", "visible");
    const parts = [];
    pts.forEach((series, i) => {
      let best = null;
      for (const p of series) if (best === null || Math.abs(p[0] - t) < Math.abs(best[0] - t)) best = p;
      // The wind name sits next to its colour: no other legend says which line is which wind. A chart with one line needs no name.
      // The word "wind" leads the first entry, in the same span, so a line break does not part them. A bare number is a speed in m/s. An id such as wind-5mph carries its own unit.
      const speed = /^wind-(\d+(?:\.\d+)?)([a-z]*)$/.exec(flights[i].id);
      const name = spec.single ? "" : `${speed ? `${speed[1]} ${speed[2] || "m/s"}` : flights[i].id.replace(/^wind-/, "")} `;
      // A chart with one line needs no key: at rest a swatch with no name would say nothing.
      const key = spec.single ? null : h("span", { class: "key", style: `background:${colors[i]}` });
      parts.push(h("span", {}, !spec.single && i === 0 ? "wind  " : "", key, name, h("b", {}, fmt(best?.[1])), "  "));
    });
    // The time comes last, so the wind names start at the left edge when the time is hidden.
    parts.push(h("span", { class: "time" }, `t ${fmt(t)} s`));
    readout.replaceChildren(...parts);
    readout.classList.remove("idle");
  };
  // The first fill gives the readout its wind names and its height before the cursor comes in.
  cursor(tMax);
  cursor(null);
  return { el, cursor };
}

// ---------- trajectory ----------

function pretty(value) {
  if (typeof value === "string") {
    try {
      return JSON.stringify(JSON.parse(value), null, 2);
    } catch (_) {
      return value;
    }
  }
  return JSON.stringify(value, null, 2);
}

function collapsible(summary, body, open = false) {
  return h("details", { open }, h("summary", {}, summary), body);
}

function trajectory(run) {
  const list = h("div", { class: "messages" });
  for (const m of run.messages || []) list.append(message(m));
  if (!(run.messages || []).length) list.append(h("p", { class: "empty" }, "No transcript was saved for this rollout."));
  const parts = [list];
  if (run.design) parts.push(h("h3", { class: "sub-head" }, viewIcon("design"), "Submitted design"), collapsible("Design JSON", h("pre", { class: "mono" }, pretty(run.design))));
  return h("div", {}, parts);
}

function message(m) {
  if (m.role === "system") return h("div", { class: "msg" }, h("div", { class: "role" }, "Instructions"), collapsible("Show", h("div", { class: "text" }, m.text)));
  if (m.role === "user") {
    const long = (m.text || "").length > 300;
    return h("div", { class: "msg" }, h("div", { class: "role" }, "User"), long ? collapsible(m.text.split("\n")[0], h("div", { class: "text" }, m.text)) : h("div", { class: "text" }, m.text));
  }
  if (m.role === "tool") {
    const text = m.text || "";
    const first = text.replace(/\s+/g, " ").slice(0, 140);
    return h(
      "div",
      { class: "msg tool" },
      h("div", { class: "role" }, `Result · ${m.tool_name || "tool"}`),
      collapsible(h("span", { class: m.is_error ? "err" : "" }, first + (text.length > 140 ? "…" : "")), h("div", { class: "text" }, pretty(text))),
    );
  }
  const body = [h("div", { class: "role" }, "Assistant")];
  if (m.reasoning) body.push(collapsible("Reasoning", h("div", { class: "reasoning" }, m.reasoning), true));
  if (m.text) body.push(h("div", { class: "text" }, m.text));
  for (const call of m.tool_calls || []) {
    const args = pretty(call.arguments ?? "");
    const short = args.length < 160 && !args.includes("\n  \"");
    const label = h("span", {}, h("span", { class: "fn" }, call.name), short ? `(${args.replace(/\s+/g, " ")})` : "(…)");
    body.push(h("div", { class: `call ${call.name === "submit_design" ? "submit" : ""}` }, short ? label : collapsible(label, h("pre", {}, args))));
  }
  return h("div", { class: "msg assistant" }, body);
}

// ---------- routing ----------

// The scatter chart measures its labels on a canvas, so the body font must load before the first render.
// A font that fails to load must not block the page; the fallback font then draws and measures the labels.
const bodyFontReady = document.fonts.load(`11.5px ${getComputedStyle(document.body).fontFamily}`).catch(() => {});

// The page builds after the data loads, so the browser cannot restore the scroll position of a reload itself. The page
// saves the position when it goes away, and the first route of a reload on the same address restores it.
const SCROLL_KEY = "viewer-scroll";
window.addEventListener("pagehide", () => {
  try {
    sessionStorage.setItem(SCROLL_KEY, JSON.stringify({ hash: location.hash, top: window.scrollY }));
  } catch (_) {
    // Without session storage, a reload starts at the top.
  }
});

// Returns the position that a reload of this address must restore, or null for a new visit, another address or no saved
// position.
function savedScroll() {
  if (performance.getEntriesByType("navigation")[0]?.type !== "reload") return null;
  try {
    const saved = JSON.parse(sessionStorage.getItem(SCROLL_KEY));
    return saved && saved.hash === location.hash && Number.isFinite(saved.top) ? saved.top : null;
  } catch (_) {
    return null;
  }
}
let reloadScroll = savedScroll();

async function route() {
  routeId += 1;
  const token = routeId;
  // Only the first route of the page load restores the scroll position.
  const top = reloadScroll;
  reloadScroll = null;
  // A rollout that still loads must not draw into the new page.
  rolloutId += 1;
  disposeModel?.();
  disposeModel = null;
  hideTip();
  try {
    if (!index) [index] = await Promise.all([getJSON("data/index.json"), bodyFontReady]);
    if (token !== routeId) return;
    const shown = renderLeaderboard();
    if (top !== null) {
      // A reader who touches the page during the load keeps the new position. The input events tell the reader apart
      // from the browser, which also moves the page when the content above it grows.
      let moved = false;
      for (const type of ["wheel", "touchstart", "pointerdown", "keydown"]) {
        window.addEventListener(type, () => (moved = true), { once: true, passive: true });
      }
      const restore = () => {
        if (token === routeId && !moved) window.scrollTo({ top, behavior: "instant" });
      };
      restore();
      // On a narrow window each chart is drawn again at its real width after this call, and the page above the
      // position becomes taller. The second frame comes after that drawing, so the position is restored again there.
      requestAnimationFrame(() => requestAnimationFrame(restore));
      // The rollout under the review table makes the page longer, so a position inside it is restored after it loads.
      shown.then(restore);
    }
    onScroll();
  } catch (error) {
    // A later route owns the page, so this stale failure must not replace it.
    if (token !== routeId) return;
    app.replaceChildren(h("p", { class: "empty" }, `Could not load the data: ${error.message}. Serve this folder over HTTP (python -m http.server).`));
  }
}

route();
