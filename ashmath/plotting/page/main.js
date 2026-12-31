// The page of a plot: asks Python for points, draws them, and handles the mouse and the panel.

import { colorOf, hex, mapBytes, themes } from "./colors.js";
import { add, round } from "./decimal.js";
import { drawFlat } from "./flat.js";
import { numberAt } from "./domain.js";
import { Gif, SvgPicture, Video } from "./export.js";
import { valueAt } from "./heat.js";
import { copyAt, stepsAt } from "./fractal.js";
import { Space } from "./space.js";
import { ticks, write } from "./ticks.js";
import { bodyAt, frontOf, inSpace, nearest } from "./values.js";

const $ = id => document.getElementById(id);
const stage = $("stage"), flat = $("flat");
let plot = null, space = null;      // what Python said about the plot, and the 3D drawing
let view = null;                    // ranges, and in 3D the angle and the sides of the box
let data = [];                      // the points of each layer
let version = null, shape = null;
const still = $("still") && JSON.parse($("still").textContent);    // a saved page has its numbers in it
const touched = { settings: {}, styles: {}, view: false, sliders: {}, scales: {}, added: [], cuts: false, playing: {} };    // for "Copy as code"

// ---- talking to Python ----

async function ask(what, body = {}) {
  if (still) return stillAnswer(what);
  const answer = await fetch(what, { method: "POST", body: JSON.stringify(body) });
  if (!answer.ok) throw new Error(await answer.text());
  return answer;
}

// A saved page has the plot as it was, and for each slider at some places while the others stay.
let moved = null;
const stillFrame = () => {
  const slider = plot?.sliders.find(s => s.name === moved);
  if (!slider || slider.value === slider.start) return ["", 0];
  const many = still.frames[moved].length;
  return [moved, Math.round((slider.value - slider.low) / (slider.high - slider.low) * (many - 1))];
};
async function stillAnswer(what) {
  if (what === "about") return { text: async () => JSON.stringify(still.about) };
  if (what !== "points") return { json: async () => ({}) };
  const [name, k] = stillFrame(), text = atob(name ? still.frames[name][k] : still.frames[""]);
  const bytes = Uint8Array.from(text, c => c.charCodeAt(0));
  return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate")));
}

const sliderValues = () => Object.fromEntries(plot.sliders.map(s => [s.name, s.value]));
// Only what Python doesn't know yet, because a plot beside this one may have moved the others.
function newValues() {
  const changed = plot.sliders.filter(s => s.value !== s.known);
  changed.forEach(s => { s.known = s.value; });
  return Object.fromEntries(changed.map(s => [s.name, s.value]));
}

let unfinished = false;                     // does some layer need more time? Then the page asks again
async function getPoints(rough) {
  const box = stage.getBoundingClientRect();
  const layers = plot.layers.map((l, k) => k).filter(k => plot.layers[k].style.visible);
  const from = plot, { base } = view;
  if (still) {
    const now = stillFrame().join();
    if (plot.shown === now) { redraw(); return; }
    plot.shown = now;
  }
  for (const [name, value] of news) {         // sliders that the user's function wants to hear about
    news.delete(name);
    const state = await (await ask("event", { event: "slider", name, sliders: { ...newValues(), [name]: value } })).json();
    if (state.shape !== shape && !sliding) { setTimeout(() => load().catch(failed)); return; }     // it asks for the points itself
    await follow(state);
  }
  const answer = await ask("points", {
    styles: touched.styles, ranges: view.ranges, base: view.base, size: [Math.max(box.width, 50), Math.max(box.height, 50)], rough, layers, sliders: newValues(),
  });
  const bytes = await answer.arrayBuffer();
  if (from !== plot || base !== view.base) return;    // it changed in the meantime
  const length = new DataView(bytes).getUint32(0, true);
  const parts = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 4, length)));
  const start = 4 + length;
  const problems = [], far = [];
  unfinished = false;
  const more = parts.pop();                 // about the axes
  plot.ticks = more.ticks;
  if (more.ranges && !touched.view) view.ranges = more.ranges;      // it moves along with a simulation
  if (JSON.stringify(more.cuts) !== plot.given) {
    if (plot.given !== null || !plot.cuts) {      // those of the page stay otherwise
      plot.cuts = more.cuts || null;
      if (present) present = JSON.stringify({ ...JSON.parse(present), cuts: plot.cuts });      // nothing to undo
    }
    plot.given = JSON.stringify(more.cuts);
  }
  for (const part of parts) {
    if (part.problem || part.note) problems.push(`${plot.layers[part.layer].label}: ${part.problem || part.note}`);
    const numbers = ([from, size], type = Float32Array) => new type(bytes, start + from, size / 4);
    for (const name of ["points", "vertices", "values", "spots", "fill", "sticks", "radii", "cells"]) if (part[name]) part[name] = numbers(part[name]);
    for (const name of ["corners", "lines"]) if (part[name]) part[name] = numbers(part[name], Uint32Array);
    for (const one of [...part.pictures || [], ...part.cloud ? [part.cloud] : [], ...part.paint ? [part.paint] : []]) one.values = numbers(one.values);
    if (part.arrows) {
      const one = plot.dimensions * 2 + 1;
      part.arrows = numbers(part.arrows);
      part.values = Float32Array.from({ length: part.arrows.length / one }, (_, k) => part.arrows[one * k + one - 1]);
    }
    if (part.more) unfinished = true;
    if (part.called) plot.layers[part.layer].names = part.called;
    if (part.label) {                       // it has a number that changes with the sliders
      const name = $("layers").children[part.layer]?.querySelector(".name");
      plot.layers[part.layer].label = part.label;
      if (name) name.textContent = part.label;
    }
    if (part.curves) part.curves = part.curves.map(curve => numbers(curve));
    if (part.far) far.push(plot.layers[part.layer].label);
    data[part.layer] = part.problem || part.far ? null : part;
    if (space) space.load(part.layer, part.far ? "" : plot.layers[part.layer].kind, part.far ? null : part);
  }
  if (far.length) say(`Not shown this far in: ${far.join(", ")}`, "far", true); else hush("far");
  if (problems.length) say(problems.join("\n"), "points"); else hush("points");
  redraw();
}

// What Python says after a function of the user ran: new sliders, or something that takes a new start.
const news = new Map();
async function follow(state) {
  version = state.version;
  if (state.wrong) say(state.wrong, "inputs"); else hush("inputs");
  if (state.shape !== shape) {
    if (!sliding) { await load(); return; }
    later = true;
  }
  for (const slider of plot.sliders) {
    const value = state.sliders[slider.name];
    if (value === undefined || (slider.value !== slider.known && slider.value !== value)) continue;    // it has moved on here
    slider.known = value;
    if (value !== slider.value) { slider.value = value; slider.show?.(); }
  }
  for (const slider of plot.sliders) {        // how they play, if that is new in Python
    const now = state.playing?.[slider.name];
    if (!now || JSON.stringify(now) === JSON.stringify(slider.heard)) continue;
    slider.heard = now;
    [slider.speed, slider.end, slider.box] = now;
    slider.choose?.();
  }
}

// The function for each frame runs again and again, until it's paused.
let filming = false, running = false, paused = false, seconds = 0;         // seconds: how long it has been running
const frame = (more = {}) => ask("event", { event: "frame", seconds, sliders: newValues(), ...more }).then(a => a.json()).then(follow);
async function frames() {
  if (running) return;
  running = true;
  try {
    let before = performance.now();
    while (plot.events.includes("frame") && !paused && !filming) {
      await new Promise(requestAnimationFrame);
      const now = performance.now();
      seconds += (now - before) / 1000;
      before = now;
      await frame();
      await refresh(true);
    }
    refresh(false);
  } catch (problem) { say(problem.message, "frame"); paused = true; showPause(); }
  running = false;
}
function showPause() { $("restart").hidden = !plot.events.includes("restart"); $("pause").hidden = !plot.events.includes("frame"); $("pause").textContent = paused ? "Go on" : "Pause"; }

// Only one request at a time: while it runs, later ones wait and only the last counts.
let busy = false, waiting = null, settle = 0;
async function refresh(rough = false) {
  if (busy) { waiting = waiting === null ? rough : waiting && rough; return; }
  busy = true;
  try { await getPoints(rough); } catch (problem) { say(problem.message, "points"); }
  busy = false;
  if (waiting !== null) { const next = waiting; waiting = null; refresh(next); }
  else if (unfinished && !still && !filming) { unfinished = false; setTimeout(() => refresh(false), 20); }
}

// While something moves the points are rough, and they get fine once it stops.
function moving() {
  redraw();
  hover(null);
  if (last) showPlace(last);
  remember();
  refresh(true);
  clearTimeout(settle);
  settle = setTimeout(() => refresh(false), 160);
}

let noticeFrom = null, noticeTimer = 0;
function say(text, from, good = false) {
  noticeFrom = from;
  $("notice").textContent = text;
  $("notice").classList.toggle("good", good);
  $("notice").hidden = false;
  clearTimeout(noticeTimer);
  if (good) noticeTimer = setTimeout(() => { $("notice").hidden = true; }, 2500);
}
function hush(from) { if (noticeFrom === from) $("notice").hidden = true; }

// ---- the view ----

function startView() {
  const box = stage.getBoundingClientRect(), ranges = plot.ranges.map(r => r && [...r]);
  if (plot.dimensions === 2) {
    const shape = box.height / box.width;
    const wide = ranges[0][1] - ranges[0][0];
    if (!ranges[1]) ranges[1] = [-wide * shape / 2, wide * shape / 2];
    if (plot.equal) level(ranges, shape);
    return { ranges, base: plot.base };
  }
  const sizes = ranges.map(([a, b]) => b - a);
  if (plot.equal) {                         // no side less than a tenth of the longest
    const most = Math.max(...sizes);
    ranges.forEach((r, d) => { if (sizes[d] < most / 10) { const m = (r[0] + r[1]) / 2; r[0] = m - most / 20; r[1] = m + most / 20; } });
  }
  return { ranges, angle: [...plot.angle], sides: plot.equal ? ranges.map(([a, b]) => b - a) : [1, 1, 0.75] };
}

// Makes 1 as long up as it is across, by showing more one way.
function level(ranges, shape) {
  const [w, h] = ranges.map(([a, b]) => b - a);
  const d = h < w * shape ? 1 : 0, size = d ? w * shape : h / shape, m = (ranges[d][0] + ranges[d][1]) / 2;
  ranges[d] = [m - size / 2, m + size / 2];
}

// Floats have about 16 digits, so a very small view counts its ranges from a base, which is
// text with as many digits as it takes.
function anchor() {
  if (plot.dimensions !== 2 || plot.scales.some(s => s.f || s.factor !== 1)) return;
  const before = view.base || ["0", "0"], sizes = view.ranges.map(([a, b]) => b - a);
  const middles = view.ranges.map(([a, b]) => (a + b) / 2), whole = middles.map((m, d) => Number(before[d]) + m);
  const small = sizes.map((size, d) => size < 1e-9 * Math.abs(whole[d]));
  const next = before.map((base, d) => {
    if (!small[d]) return "0";
    if (base !== "0" && Math.abs(middles[d]) < 60 * sizes[d]) return base;     // still close
    return add(base, round(middles[d], Math.floor(Math.log10(sizes[d])) - 1));
  });
  if (next.every((base, d) => base === before[d])) return;
  // What is on the screen moves along, until its new points are there.
  const shift = next.map((base, d) => Number(add(base, before[d].startsWith("-") ? before[d].slice(1) : `-${before[d]}`)));
  view.ranges = view.ranges.map(range => [...range]).map(([a, b], d) => [a - shift[d], b - shift[d]]);
  view.base = small.some(Boolean) ? next : null;
  for (const part of data) if (part) {
    if (part.center) part.center = part.center.map((v, d) => v - shift[d]);
    for (const picture of part.pictures || []) picture.box = picture.box.map((ends, d) => ends.map(v => v - shift[d]));
  }
}

// around has, for each direction, which part of the range stays in place.
function zoom(factor, around = [0.5, 0.5, 0.5]) {
  const next = view.ranges.map(([a, b], d) => {
    const fixed = a + (b - a) * around[d];
    return [fixed + (a - fixed) * factor, fixed + (b - fixed) * factor];
  });
  if (!next.every(okay)) return;
  view.ranges = next;
  anchor();
  touched.view = true;
  moving();
}

// Ordinary floats run out of digits when the range gets too small next to where it is.
const okay = ([a, b]) => b - a > 1e-11 * Math.max(Math.abs(a), Math.abs(b)) && b - a > 1e-290 && b - a < 1e290;

function shift(parts) {
  view.ranges = view.ranges.map(([a, b], d) => [a + (b - a) * parts[d], b + (b - a) * parts[d]]);
  anchor();
  touched.view = true;
  moving();
}

function setView(ranges) { view.ranges = ranges; view.base = null; anchor(); touched.view = true; moving(); }

function toOrigin() { setView(view.ranges.map(([a, b]) => [(a - b) / 2, (b - a) / 2])); }

function reset() {
  view = startView();
  touched.view = false;
  moving();
}

async function fit() {
  if (view.base) { reset(); return; }
  try {
    const { ranges, equal } = await (await ask("fit", { ranges: view.ranges, sliders: newValues(), styles: touched.styles })).json();
    if (plot.dimensions === 2 && plot.equal) {
      const box = stage.getBoundingClientRect();
      level(ranges, box.height / box.width);
    }
    if (plot.dimensions === 3) {
      plot.equal = equal || !!touched.settings.equal;
      view.sides = plot.equal ? ranges.map(([a, b]) => b - a) : [1, 1, 0.75];
    }
    setView(ranges);
  } catch (problem) { say(problem.message, "fit"); }
}

// ---- undo ----

// What the page can change by itself. It's written down when nothing has changed for a moment.
const past = [], future = [];
let present = null, remembering = 0;
const copy = v => JSON.parse(JSON.stringify(v));
const snapshot = () => JSON.stringify({ view, equal: plot.equal, settings: plot.settings, styles: plot.layers.map(l => l.style),
  sliders: sliderValues(), pins: plot.pins, cuts: plot.cuts, touched: { cuts: touched.cuts, settings: touched.settings, styles: touched.styles, view: touched.view, sliders: touched.sliders } });
function remember() {
  clearTimeout(remembering);
  remembering = setTimeout(() => {
    const now = snapshot();
    if (now === present || !present) { present = now; return; }
    past.push(present);
    if (past.length > 200) past.shift();
    future.length = 0;
    present = now;
    showUndo();
  }, 350);
}
function showUndo() { $("undo").disabled = !past.length; $("redo").disabled = !future.length; }
function step(from, to) {
  clearTimeout(remembering);
  const now = snapshot();
  if (from === past && now !== present) { past.push(present); present = now; }     // not written down yet
  if (!from.length) return;
  to.push(present);
  present = from.pop();
  const old = JSON.parse(present);
  view = old.view;
  plot.equal = old.equal;
  plot.pins = old.pins;
  plot.cuts = old.cuts;
  Object.assign(plot.settings, old.settings);
  Object.assign(touched, old.touched);
  plot.layers.forEach((layer, k) => {
    layer.style = old.styles[k];
    if (layer.style.colors || layer.style.wheel) layer.ramp = mapBytes(layer.style.colors || layer.style.wheel);
  });
  plot.sliders.forEach(s => { s.value = old.sliders[s.name]; });
  build();
  redraw();
  refresh(false);
  showUndo();
}
$("undo").onclick = () => step(past, future);
$("redo").onclick = () => step(future, past);
document.addEventListener("keydown", e => {
  if (!(e.ctrlKey || e.metaKey) || e.altKey || !plot || e.target.closest?.("textarea, input:not([type=checkbox], [type=range], [type=color])")) return;
  const key = e.key.toLowerCase();
  if (key !== "z" && key !== "y") return;
  e.preventDefault();
  if (key === "y" || e.shiftKey) step(future, past); else step(past, future);
});

// ---- drawing ----

let asked = false, scene = null;
function redraw() {
  if (asked) return;
  asked = true;
  requestAnimationFrame(() => { asked = false; if (plot) draw(); });
}

function draw() {
  const box = stage.getBoundingClientRect(), ratio = window.devicePixelRatio || 1;
  if (!box.width || !box.height) return;
  flat.width = Math.round(box.width * ratio);
  flat.height = Math.round(box.height * ratio);
  paint(flat.getContext("2d"), box.width, box.height, ratio, false);
}

function paint(c, width, height, ratio, clear) {
  c.setTransform(ratio, 0, 0, ratio, 0, 0);
  if (space) {
    scene = space.draw(c, width, height, ratio, view, plot, data, clear);
    return;
  }
  if (!clear) { c.fillStyle = plot.settings.background || themes[plot.settings.theme].paper; c.fillRect(0, 0, width, height); }
  drawFlat(c, width, height, view, plot, data);
}

// The plot as a canvas, ratio times as large as on the screen.
function picture(ratio, clear, even = false) {
  const box = stage.getBoundingClientRect();
  const most = space ? Math.min(space.gl.getParameter(space.gl.MAX_RENDERBUFFER_SIZE), ...space.gl.getParameter(space.gl.MAX_VIEWPORT_DIMS)) : 16000;
  ratio = Math.min(ratio, most / Math.max(box.width, box.height));
  const made = document.createElement("canvas"), words = document.createElement("canvas");
  for (const canvas of [made, words]) {
    canvas.width = Math.round(box.width * ratio); canvas.height = Math.round(box.height * ratio);
    if (even) { canvas.width -= canvas.width % 2; canvas.height -= canvas.height % 2; }      // videos need that
  }
  const c = made.getContext("2d", { willReadFrequently: even });
  if (space) {
    paint(words.getContext("2d"), box.width, box.height, ratio, clear);
    c.drawImage(space.canvas, 0, 0, made.width, made.height);
    c.drawImage(words, 0, 0);
    draw();
  } else paint(c, box.width, box.height, ratio, clear);
  return made;
}

function saveFile(blob, ending) {
  const link = document.createElement("a"), address = URL.createObjectURL(blob);
  link.href = address;
  link.download = `${(plot.settings.title || "plot").replace(/[^\p{L}\p{N} _-]/gu, "").trim() || "plot"}.${ending}`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(address), 10000);
}

async function savePng() {
  const blob = await new Promise(done => picture(Number($("scale").value), $("clear").checked).toBlob(done, "image/png"));
  if (blob) saveFile(blob, "png"); else say("That picture is too large for this browser. Try a smaller size.", "save");
}

function saveSvg() {
  const box = stage.getBoundingClientRect(), made = new SvgPicture(Math.round(box.width), Math.round(box.height));
  paint(made, box.width, box.height, 1, $("clear").checked);
  saveFile(new Blob([made.text()], { type: "image/svg+xml" }), "svg");
}

async function saveHtml() {
  say("Making the page\u2026", "save", true);
  const box = stage.getBoundingClientRect();
  const answer = await ask("html", { ranges: view.ranges, size: [box.width, box.height], sliders: sliderValues(), settings: plot.settings,
    styles: plot.layers.map(l => l.style), equal: plot.equal, angle: view.angle || [0, 0], pins: plot.pins, cuts: plot.cuts });
  saveFile(await answer.blob(), "html");
}

async function savePython() {
  const text = await (await ask("program", { sliders: newValues() })).text(), more = code(true);
  saveFile(new Blob([more ? text.replace("\n\nif __name__", () => `\n${more}\n\nif __name__`) : text], { type: "text/x-python" }), "py");
}

// A video of a slider that goes from low to high, or of a 3D plot that turns around.
async function saveVideo() {
  if (filming) { filming = false; return; }
  const gif = $("kind").value === "gif", long = Math.max(1, Math.min(60, Number($("seconds").value) || 6));
  const perSecond = gif ? 20 : 30, many = Math.round(long * perSecond), what = $("what").value;
  const slider = plot.sliders.find(s => s.name === what), before = slider?.value, angle = view.angle && [...view.angle];
  let ratio = gif ? 1 : Number($("scale").value) > 1 ? 2 : 1;
  const run = what === " run";              // the simulation itself
  let film = null;
  playing.clear();
  filming = true;
  $("video").textContent = "Stop";
  while (running || busy) await new Promise(done => setTimeout(done, 5));
  try {
    for (let k = 0; k < many && filming; k++) {
      if (slider) {
        slider.value = slider.low + (slider.high - slider.low) * k / (slider.end === "loop" ? many : many - 1);
        slider.show();
        moved = slider.name;
        while (busy) await new Promise(done => setTimeout(done, 5));
        do await refresh(false); while (unfinished && filming);
      } else if (run) {
        if (k) { seconds += 1 / perSecond; await frame({ film: true }); }
        while (busy) await new Promise(done => setTimeout(done, 5));
        await refresh(false);
      } else view.angle = [angle[0] + 360 * k / many, angle[1]];
      const canvas = picture(ratio, false, true);
      if (!film) {
        const config = gif ? null : await Video.possible(canvas.width, canvas.height);
        if (!gif && !config) throw new Error("This browser can't make WebM videos. Choose GIF.");
        film = gif ? new Gif(canvas.width, canvas.height, perSecond) : new Video(config, perSecond);
      }
      film.add(canvas);
      say(`Making the video: ${Math.round((k + 1) / many * 100)}%`, "save", true);
      await new Promise(done => setTimeout(done));
    }
    if (filming) saveFile(await film.finish(), gif ? "gif" : "webm");
  } finally {
    filming = false;
    $("video").textContent = "Save video";
    if (slider) { slider.value = before; slider.show(); }
    if (angle) view.angle = angle;
    redraw();
    refresh(false);
    if (plot.events.includes("frame") && !paused) frames();
  }
}

// ---- the mouse, fingers and keys ----

const fingers = new Map();
let last = null;                    // where the mouse is
let pressed = null;                 // where a click may have started
const spot = e => { const box = stage.getBoundingClientRect(); return [e.clientX - box.left, e.clientY - box.top, box.width, box.height]; };

stage.addEventListener("pointerdown", e => {
  if (!plot || e.target.closest("button, #notice")) return;
  stage.setPointerCapture(e.pointerId);
  fingers.set(e.pointerId, spot(e));
  pressed = fingers.size === 1 ? spot(e) : null;
  dragged = fingers.size === 1 && e.button === 0 && !e.shiftKey ? grabbed(spot(e), e.pointerType === "touch" ? 24 : 6) : null;
  hover(null);
  stage.classList.add("dragging");
  if (dragged && (dragged.brush || plot.layers[dragged.k].press)) dragNow(dragged.k).catch(problem => say(problem.message, "drag"));
});

stage.addEventListener("pointermove", e => {
  if (!plot) return;
  const now = spot(e), before = fingers.get(e.pointerId);
  last = now;
  if (!before) { showPlace(now); look(now); return; }
  if (pressed && Math.hypot(now[0] - pressed[0], now[1] - pressed[1]) > 4) pressed = null;
  const dx = now[0] - before[0], dy = now[1] - before[1];
  if (dragged && fingers.size === 1) dragTo(now, dx, dy);
  else if (fingers.size === 1) {
    if (!space) shift([-dx / now[2], dy / now[3]]);
    else if (e.shiftKey || e.buttons === 2 || e.buttons === 4) slide(dx, dy);
    else {
      view.angle = [(view.angle[0] - dx * 0.4) % 360, Math.max(-90, Math.min(90, view.angle[1] + dy * 0.4))];
      touched.view = true;
      redraw();
    }
  } else if (fingers.size === 2) {
    const other = [...fingers].find(([id]) => id !== e.pointerId)[1];
    const apart = p => Math.max(Math.hypot(p[0] - other[0], p[1] - other[1]), 10);
    const middle = [(now[0] + other[0]) / 2, (now[1] + other[1]) / 2];
    if (space) slide(dx / 2, dy / 2); else shift([-dx / 2 / now[2], dy / 2 / now[3]]);
    zoom(apart(before) / apart(now), space ? undefined : [middle[0] / now[2], 1 - middle[1] / now[3]]);
  }
  fingers.set(e.pointerId, now);
});

for (const name of ["pointerup", "pointercancel"]) stage.addEventListener(name, e => {
  fingers.delete(e.pointerId);
  if (!fingers.size) stage.classList.remove("dragging");
  const held = dragged;
  if (dragged && !pressed) { dragged = null; remember(); refresh(false); }
  dragged = null;
  if (held && plot.layers[held.k].grab) letGo(held).catch(problem => say(problem.message, "drag"));
  if (name === "pointerup" && pressed && e.button === 0 && !(held && plot.layers[held.k].press)) click(pressed).catch(problem => say(problem.message, "click"));
  pressed = null;
});

// ---- points that can be dragged ----

let dragged = null;                 // the number of the layer, and where the point is
const placeOf = (k, n = 0) => { const part = data[k]; return part?.points && part.center.map((v, d) => v + part.points[n * part.center.length + d] / part.scale[d]); };

// The point at this spot, or null. room is how far from its edge still counts.
function grabbed([x, y, width, height], room) {
  if (still || view.base) return null;
  let body = null;                  // in space the one in front, of all layers with bodies
  for (let k = plot.layers.length - 1; k >= 0; k--) {
    const layer = plot.layers[k];
    if (layer.grab && paused && !layer.press) continue;
    if (layer.brush && space) {                               // a surface that can be touched, where nothing is in front
      const own = layer.style.visible && data[k] && inSpace(x, y, width, height, view, layer, data[k], k, scene), first = own && pick([x, y, width, height]);
      if (own && (first.k === k || first.place[2] <= own.place[2])) return { k, n: 0, place: own.place, brush: true };
      continue;
    }
    if (layer.brush && layer.style.visible) {       // it can be touched anywhere
      const place = [x / width, 1 - y / height].map((part, d) => view.ranges[d][0] + (view.ranges[d][1] - view.ranges[d][0]) * part);
      if (place.every((v, d) => v >= layer.brush[d][0] && v <= layer.brush[d][1])) return { k, n: 0, place, brush: true };
      continue;
    }
    if (layer.grab && layer.style.visible && data[k]) {       // one of the bodies of a simulation
      const n = bodyAt(x, y, width, height, view, layer, data[k], space && scene, room);
      if (n >= 0 && !space) return { k, n, place: placeOf(k, n) };
      if (n >= 0) {
        const front = frontOf(n, x, y, view, layer, data[k], scene);
        if (!body || front > body.front) body = { k, n, place: placeOf(k, n), front };
      }
      continue;
    }
    const place = layer.drag && layer.style.visible && placeOf(k);
    if (!place || place.some(v => v !== v)) continue;
    if (space && place.some((v, d) => plot.cuts?.[d] && (v < (plot.cuts[d][0] ?? v) || v > (plot.cuts[d][1] ?? v)))) continue;
    const part = place.map((v, d) => (v - view.ranges[d][0]) / (view.ranges[d][1] - view.ranges[d][0]));
    const at = space ? scene.project(...part.map(v => 2 * v - 1)) : [part[0] * width, (1 - part[1]) * height];
    if (Math.hypot(at[0] - x, at[1] - y) < layer.style.size / 2 + room) return { k, place };
  }
  return body;
}

function dragTo([x, y, width, height], dx, dy) {
  const { k, place } = dragged;
  if (space && dragged.brush) {     // where the surface is under the mouse
    const now = inSpace(x, y, width, height, view, plot.layers[k], data[k], k, scene);
    if (now) dragged.place = now.place;
  } else if (space) {               // across the screen
    const across = dx / scene.zoom, up = -dy / scene.zoom;
    dragged.place = place.map((v, d) => {
      const [a, b] = view.ranges[d];
      return Math.max(a, Math.min(b, v + (scene.right[d] * across + scene.top[d] * up) / scene.sides[d] / 2 * (b - a)));
    });
  } else {
    dragged.place = [x / width, 1 - y / height].map((part, d) => view.ranges[d][0] + (view.ranges[d][1] - view.ranges[d][0]) * Math.max(0, Math.min(1, part)));
    if (plot.layers[k].drag?.length === 2) {
      const part = data[k];
      dragged.place.forEach((v, d) => { part.points[d] = (v - part.center[d]) * part.scale[d]; });
      redraw();
    }
  }
  for (const name of plot.layers[k].drag || []) touched.sliders[name] = true;
  dragNow(k).catch(problem => say(problem.message, "drag"));
}

// Python hears about the last place only, once it has answered the one before.
let telling = false;
async function dragNow(k) {
  if (telling) return;
  telling = true;
  try {
    let sent = null;
    while (dragged && dragged.place !== sent) {
      sent = dragged.place;
      const from = plot;
      await follow(await (await ask("event", { event: "drag", point: k, which: dragged.n, place: sent, sliders: newValues() })).json());
      if (from !== plot) break;                // the user's function made something new
      await refresh(true);
    }
  } finally { telling = false; }
  refresh(false);
}

async function letGo({ k, n }) {
  while (telling) await new Promise(done => setTimeout(done, 5));
  await follow(await (await ask("event", { event: "drag", point: k, which: n, place: null, sliders: newValues() })).json());
}

// The values of what is under the mouse, in a small label.
let looking = 0, found = null;
function look(at) {
  cancelAnimationFrame(looking);
  looking = requestAnimationFrame(() => { if (!plot || fingers.size) return; hover(pick(at)); const near = grabbed(at, 6); stage.classList.toggle("near", !!near && !near.brush); stage.classList.toggle("brush", !!near?.brush); });
}
const pick = ([x, y, width, height]) => view.base ? null : nearest(x, y, width, height, view, plot, data, space && scene);
function hover(now) {
  found = now;
  $("here").hidden = !now;
  if (!now) return;
  $("here").style.left = `${now.at[0]}px`;
  $("here").style.top = `${now.at[1]}px`;
  $("here").classList.toggle("left", now.at[0] > stage.clientWidth - 220);
  $("here").firstElementChild.textContent = now.words;
}

// A click runs the user's function. Or if that is switched on, it pins the values that the mouse shows, or takes that pin away.
async function click(at) {
  const here = pick(at);
  if (plot.events.includes("click")) {
    const [x, y, width, height] = at, part = [x / width, 1 - y / height];
    if (space && !here || view.base) return;
    const place = space ? here.place : view.ranges.map(([a, b], d) => a + (b - a) * part[d]);
    await follow(await (await ask("event", { event: "click", place, sliders: newValues() })).json());
    refresh(false);
    return;
  }
  if (!here || !plot.settings.click_points) return;
  const near = pin => pin.k === here.k && pin.place.every((v, d) => Math.abs(v - here.place[d]) < (view.ranges[d][1] - view.ranges[d][0]) * 0.012);
  const old = plot.pins.findIndex(near);
  if (old >= 0) plot.pins.splice(old, 1); else plot.pins.push({ k: here.k, place: here.place, words: here.words });
  remember();
  redraw();
}
stage.addEventListener("contextmenu", e => { if (space) e.preventDefault(); });

// Moves a 3D plot in its box, across the screen: up is z, or away when seen from above.
function slide(dx, dy) {
  if (!scene) return;
  const across = -dx / scene.zoom, up = dy / scene.zoom;
  shift([0, 1, 2].map(d => (scene.right[d] * across + scene.top[d] * up) / scene.sides[d] / 2));
}

stage.addEventListener("wheel", e => {
  if (!plot) return;
  e.preventDefault();
  const [x, y, width, height] = spot(e), lines = e.deltaMode === 1 ? 30 : 1;
  const factor = Math.exp(Math.max(-150, Math.min(150, e.deltaY * lines)) * 0.0016);
  zoom(factor, space ? undefined : [x / width, 1 - y / height]);
}, { passive: false });

// In 2D a double click starts a solution there, if there are differential equations or fields.
stage.addEventListener("dblclick", async e => {
  if (!plot || space || view.base || e.target.closest("button, #notice")) return;
  const kinds = [["solution", "trajectory"], ["field", "slopes"]];
  const layer = kinds.map(some => plot.layers.findLastIndex(l => some.includes(l.kind) && l.style.visible && l.places)).find(k => k >= 0);
  if (layer === undefined) return;
  const [x, y, width, height] = spot(e), part = [x / width, 1 - y / height];
  try {
    const place = await (await ask("add", { layer, place: view.ranges.map(([a, b], d) => a + (b - a) * part[d]) })).json();
    touched.added.push(`p.layers[${layer}].add(${place.map(v => Number(v.toPrecision(6))).join(", ")})`);
    await load();
  } catch (problem) { say(problem.message, "add"); }
});

function showPlace([x, y, width, height]) {
  if (space) return;
  const names = [[x / width, width], [1 - y / height, height]].map(([part, size], d) => {
    const [a, b] = view.ranges[d], near = ticks([a, b], size);
    const v = a + (b - a) * part;
    if (view.base && view.base[d] !== "0") return `${plot.settings[d ? "y_label" : "x_label"] || "xy"[d]} = ${add(view.base[d], round(v, near.digits - 2)).replace("-", "\u2212")}`;
    return `${plot.settings[d ? "y_label" : "x_label"] || "xy"[d]} = ${write(a + (b - a) * part, { size: near.size / 100, digits: near.digits - 2 })}`;
  });
  const place = [[x / width], [1 - y / height]].map(([part], d) => view.ranges[d][0] + (view.ranges[d][1] - view.ranges[d][0]) * part);
  plot.layers.forEach((layer, k) => {
    const value = layer.kind === "heatmap" && layer.style.visible ? valueAt(data[k], ...place) : NaN;
    if (value === value) names.push(`value = ${Number(value.toPrecision(4))}`);
    const number = layer.kind === "domain" && layer.style.visible ? numberAt(data[k], ...place) : "";
    if (number) names.push(`f = ${number}`);
    const steps = layer.kind === "fractal" && layer.style.visible ? stepsAt(data[k], ...place) : "";
    if (steps) names.push(steps);
    const copy = layer.kind === "copies" && layer.style.visible ? copyAt(data[k], ...place) : "";
    if (copy) names.push(copy);
  });
  if (plot.settings.polar_grid && !view.base) {
    const r = Math.hypot(...place), turn = (Math.atan2(place[1], place[0]) / Math.PI + 2) % 2;
    names.push(`r = ${Number(r.toPrecision(4))}`, `\u03b8 = ${turn.toFixed(3)}\u03c0`);
  }
  $("place").textContent = names.join("   ");
}
stage.addEventListener("pointerleave", () => { last = null; $("place").textContent = ""; cancelAnimationFrame(looking); hover(null); });

const keys = {
  "+": () => zoom(0.8), "=": () => zoom(0.8), "-": () => zoom(1.25), "0": reset, o: toOrigin, f: fit,
  ArrowLeft: () => arrow(-1, 0), ArrowRight: () => arrow(1, 0), ArrowUp: () => arrow(0, 1), ArrowDown: () => arrow(0, -1),
};
function arrow(x, y) {
  if (!space) { shift([x * 0.05, y * 0.05]); return; }
  view.angle = [(view.angle[0] + x * 5) % 360, Math.max(-90, Math.min(90, view.angle[1] + y * 5))];
  touched.view = true;
  redraw();
}
stage.addEventListener("keydown", e => {
  const act = keys[e.key.length === 1 ? e.key.toLowerCase() : e.key];
  if (!plot || !act || e.ctrlKey || e.metaKey || e.altKey) return;
  e.preventDefault();
  act();
});

// ---- the panel ----

function make(tag, values = {}, ...inside) {
  const made = Object.assign(document.createElement(tag), values);
  made.append(...inside);
  return made;
}

// A row of the panel with one control: a tick box, a list, a number, a colour or text.
function control(name, value, change, { choices, low, high, step, type } = {}) {
  let input;
  if (choices) {
    input = make("select", {}, ...choices.map(([v, text]) => make("option", { value: v, textContent: text })));
    input.value = value ?? "";
    input.onchange = () => change(input.value || null);
  } else if (typeof value === "boolean") {
    input = make("input", { type: "checkbox", checked: value });
    input.onchange = () => change(input.checked);
  } else if (low !== undefined) {
    input = make("input", { type: "number", min: low, max: high, step, value });
    input.onchange = () => {
      const v = Math.max(low, Math.min(high, Number(input.value)));
      input.value = v;
      change(v);
    };
  } else {
    input = make("input", { type: type || "text", value: value ?? "" });
    input.oninput = () => change(input.value || null);
  }
  return make("label", { className: "row" }, name, input);
}

const playing = new Map();          // the names of the sliders that move by themselves, and which way
const ENDS = [["back", "go back"], ["loop", "loop"], ["stop", "stop"], ["grow", "keep growing"]];
// A saved page has nothing beyond the end, so there it can't keep growing.
const endOf = slider => slider.endless ? "grow" : still && slider.end === "grow" ? "stop" : slider.end;

// While a slider moves, the panel stays as it is, because a new one wouldn't follow the mouse.
let sliding = false, later = false;
const endSliding = () => {
  sliding = false;
  if (later) { later = false; load().catch(failed); }
};
addEventListener("pointerup", endSliding);
addEventListener("pointercancel", endSliding);

function buildSliders() {
  const shown = plot.sliders.filter(s => !s.point);      // points are dragged in the plot
  $("sliders-part").hidden = !shown.length;
  const inputs = shown.filter(s => s.group);             // the numbers that a simulation was made with
  if ($("inputs-part").hidden) $("inputs-part").open = inputs.length <= 12;
  $("inputs-part").hidden = !inputs.length;
  $("inputs").replaceChildren(...inputs.map(buildSlider));
  $("sliders").replaceChildren(...shown.filter(s => !s.group).map(buildSlider));
}

function buildSlider(slider) {
  if (slider.choices) return buildSwitch(slider);
  const range = make("input", { type: "range", min: slider.low, max: slider.high, step: "any", value: slider.value, ariaLabel: slider.name });
  const number = make("input", { type: "number", step: "any", value: Number(slider.value.toPrecision(10)), ariaLabel: `Value of ${slider.name}` });
  const set = value => {
    slider.value = value;
    touched.sliders[slider.name] = true;
    if (still) {                            // it has only some places, and only for one slider at a time
      const many = still.frames[slider.name].length;
      moved = slider.name;
      for (const other of plot.sliders) if (other !== slider && other.value !== other.start) { other.value = other.start; other.show(); }
      slider.value = slider.low + Math.round((value - slider.low) / (slider.high - slider.low) * (many - 1)) / (many - 1) * (slider.high - slider.low);
    }
    if (plot.events.includes("slider")) news.set(slider.name, slider.value);
    moving();
  };
  const steps = plot.layers.findIndex(l => l.at === slider.name);       // the layer with a machine whose steps these are
  slider.show = () => { range.value = slider.value; number.value = Number(slider.value.toPrecision(steps < 0 ? 5 : 15)); };
  if (steps >= 0) number.className = "long";
  slider.wide ??= slider.high - slider.low;            // typing a number outside doesn't make one that grows faster
  range.onpointerdown = () => { sliding = true; };
  range.oninput = () => {
    const steps = Math.round((Number(range.value) - slider.low) / slider.step);
    const value = Math.min(slider.high, Number((slider.low + steps * slider.step).toPrecision(12)));
    number.value = value;
    set(played = value);
  };
  number.readOnly = !!still;
  number.onchange = () => {
    if (number.value === "" || !Number.isFinite(Number(number.value))) { number.value = slider.value; return; }
    const value = Number(number.value);
    range.min = slider.low = Math.min(slider.low, value);
    range.max = slider.high = Math.max(slider.high, value);
    range.value = value;
    set(played = value);                    // if it plays, it goes on from there
  };
  // At speed 1, playing takes 8 seconds from one end to the other, or adds 1 each second if there are no ends.
  const play = make("button", { textContent: "Play", ariaLabel: `Play ${slider.name}` });
  const show = () => { play.textContent = playing.has(slider.name) ? "Stop" : "Play"; };
  let played = slider.value;                // a saved page only shows some of these
  const go = before => now => {
    const way = playing.get(slider.name), whole = steps >= 0;
    if (!way || plot.sliders.every(s => s !== slider)) return;
    const { low, high } = slider, end = endOf(slider);
    const step = slider.speed * (slider.endless ? 1 : (end === "grow" ? slider.wide : high - low) / 8) * Math.min(now - before, 100) / 1000;
    let value = Math.min(played + way * step, 1e300);
    if (end === "loop" && value >= high) value = played < high && step < (high - low) / 4 ? high : low + (value - low) % (high - low);
    else if (end === "stop" && value >= high) { value = high; playing.delete(slider.name); show(); }
    else if (end === "back" && step && (value >= high || value <= low)) {
      value = Math.max(low, Math.min(high, value));
      playing.set(slider.name, value === high ? -1 : 1);
    }
    const over = whole && end === "grow" ? data[steps]?.one?.last ?? null : null;
    if (over !== null && value >= over) { value = over; playing.delete(slider.name); show(); }      // nothing comes after that
    if (end === "grow" && value > high) range.max = slider.high = Math.max(value, 2 * high - low);  // more room, and it goes on in the middle
    played = value;
    if (whole) value = Math.round(value);
    range.value = value;
    number.value = Number(value.toPrecision(whole ? 15 : 4));
    if (value !== slider.value) set(value);
    requestAnimationFrame(go(now));
  };
  play.onclick = () => {
    if (!playing.delete(slider.name)) {
      playing.set(slider.name, 1);
      played = endOf(slider) === "stop" && slider.value >= slider.high ? slider.low : slider.value;
      requestAnimationFrame(go(performance.now()));
    }
    show();
  };
  show();
  if (playing.has(slider.name)) requestAnimationFrame(go(performance.now()));
  // How it plays, and whether it's a slider or only the box. Python hears about it too.
  const change = (what, value) => {
    slider[what] = value;
    (touched.playing[slider.name] ||= {})[what] = value;
    if (what === "end" && playing.has(slider.name)) playing.set(slider.name, 1);
    slider.choose();
    ask("playing", { name: slider.name, speed: slider.speed, end: slider.end, box: slider.box }).catch(problem => say(problem.message, "playing"));
  };
  const speed = make("input", { type: "number", min: 0, step: "any", value: slider.speed, ariaLabel: `Speed of ${slider.name}` });
  speed.onchange = () => {
    const value = Number(speed.value);
    if (speed.value === "" || !Number.isFinite(value) || value < 0) speed.value = slider.speed; else change("speed", value);
  };
  const ends = make("select", { ariaLabel: `What ${slider.name} does at the end`, title: "What Play does at the end" },
    ...ENDS.filter(([v]) => !still || v !== "grow").map(([value, textContent]) => make("option", { value, textContent })));
  ends.onchange = () => change("end", ends.value);
  const swap = make("button", { className: "swap" });
  swap.onclick = () => change("box", !slider.box);
  slider.choose = () => {
    speed.value = slider.speed;
    ends.value = endOf(slider);
    range.hidden = slider.box && !still;
    swap.textContent = slider.box ? "Slider" : "Box";
    swap.title = slider.box ? "Show a slider" : "Show only a box to type the number in";
  };
  slider.choose();
  play.hidden = !!still && slider.endless || !!slider.group;            // a saved page has only one place of it
  ends.hidden = slider.endless;                       // it can only grow
  swap.hidden = !!still || slider.endless;
  return make("div", { className: "slider" }, make("div", { className: "row" }, make("span", { className: "name", textContent: slider.unit ? `${slider.name} (${slider.unit})` : slider.name }), number, play), range,
    make("div", { className: "row playing", hidden: play.hidden }, make("label", {}, "Speed ", speed), ends, swap));
}

// A box to tick for "off" and "on", and otherwise a list to choose from.
function buildSwitch(slider) {
  const two = slider.choices.length === 2 && slider.choices[0] === "off" && slider.choices[1] === "on";
  const input = two ? make("input", { type: "checkbox", ariaLabel: slider.name }) : make("select", { ariaLabel: slider.name });
  if (!two) input.append(...slider.choices.map((text, k) => make("option", { value: k, textContent: text })));
  slider.show = () => { if (two) input.checked = slider.value > 0; else input.value = slider.value; };
  slider.show();
  input.onchange = () => {
    slider.value = two ? Number(input.checked) : Number(input.value);
    touched.sliders[slider.name] = true;
    if (plot.events.includes("slider")) news.set(slider.name, slider.value);
    moving();
  };
  return make("div", { className: "slider" }, make("label", { className: "row" }, make("span", { className: "name", textContent: slider.name }), input));
}

function restyle(layer, name, value) {
  const { style } = layer;
  style[name] = value;
  if (name === "color" && value && style.colors !== undefined) style.colors = null;
  if (name === "wheel") layer.ramp = mapBytes(value);
  if (name === "colors" && value) { if (style.color !== undefined) style.color = null; layer.ramp = mapBytes(value); }
}

function buildLayers() {
  const open = [...$("layers").children].map(row => row.querySelector("details").open);
  $("layers").replaceChildren(...plot.layers.map((layer, k) => {
    const style = layer.style, change = (name, again = false) => value => {
      restyle(layer, name, value);
      const mine = touched.styles[k] ||= {};
      delete mine[name];                    // so that it comes last
      mine[name] = value;
      if (again) refresh(false);
      remember();
      redraw();
    };
    const visible = make("input", { type: "checkbox", checked: style.visible, ariaLabel: `Show ${layer.label}` });
    visible.onchange = () => change("visible", true)(visible.checked);
    const color = make("input", { type: "color", value: hex(colorOf(layer, k, plot.settings.theme)), ariaLabel: `Color of ${layer.label}` });
    color.oninput = () => { change("color")(color.value); if (maps) maps.querySelector("select").value = ""; };
    const more = [], number = (text, name, low, high, step, again) => more.push(control(text, style[name], change(name, again), { low, high, step }));
    let maps = null;
    if (style.colors !== undefined) more.push(maps = control("Colors", style.colors, change("colors"), { choices: [...style.color === undefined ? [] : [["", "one color"]], ...(layer.maps || plot.maps).map(m => [m, m])] }));
    if (style.limits !== undefined && (layer.kind !== "function" && layer.kind !== "surface" || data[k]?.values)) more.push(limitsRow(style, change("limits")));
    if (layer.kind === "fractal") {
      const kinds = [...layer.colorings, ...layer.painted ? ["custom"] : []];
      more.push(control("Show", style.coloring, change("coloring", true), { choices: kinds.map(v => [v, v]) }));
      if (layer.colorings.includes("trap")) more.push(control("Trap", style.trap, change("trap", true), { choices: ["point", "cross", "circle"].map(v => [v, v]) }));
      const settles = layer.maps.includes("roots");
      number(settles ? "Steps until dark" : "Steps for the colors", "cycle", 0.01, 1e6, "any", true);
      if (!settles) number("Shift the colors", "shift", -1e6, 1e6, 0.05, true);
      const most = make("input", { type: "number", min: 1, max: 1000000, step: 1, value: style.max_steps ?? "", placeholder: "auto" });
      most.onchange = () => {
        if (most.value !== "") most.value = Math.max(1, Math.min(1000000, Math.round(Number(most.value))));
        change("max_steps", true)(most.value === "" ? null : Number(most.value));
      };
      more.push(make("label", { className: "row" }, "Most steps", most));
      if (style.inside) more.push(control("Inside", hex(style.inside), change("inside"), { type: "color" }));
      if (data[k]?.points) more.push(control("Path", hex(style.orbit_color), change("orbit_color"), { type: "color" }));
    } else if (style.coloring !== undefined) {
      const kinds = ["phase", "rings", "tiles", "lines", "checkerboard", "brightness", ...layer.painted ? ["custom"] : []];
      more.push(control("Show", style.coloring, change("coloring", layer.painted), { choices: kinds.map(v => [v, v === "phase" ? "angle only" : v]) }));
      more.push(control("Colors", style.wheel, change("wheel"), { choices: ["rainbow", "soft", "blue-orange"].map(v => [v, v]) }));
    }
    if (layer.kind === "copies") {
      const dots = make("input", { type: "number", min: 1, max: 100000000, step: 1, value: style.points ?? "", placeholder: "auto" });
      dots.onchange = () => {
        if (dots.value !== "") dots.value = Math.max(1, Math.min(100000000, Math.round(Number(dots.value))));
        change("points", true)(dots.value === "" ? null : Number(dots.value));
      };
      more.push(make("label", { className: "row" }, "Dots", dots));
    }
    if (layer.kind === "tape" && !layer.all && !still) {        // one step at a time
      const cells = make("input", { type: "number", min: 1, max: 100000, step: 1, value: style.cells ?? "", placeholder: "auto", title: "How many cells to show, with the head in the middle", disabled: style.full });
      cells.onchange = () => {
        if (cells.value !== "") cells.value = Math.max(1, Math.min(100000, Math.round(Number(cells.value))));
        change("cells", true)(cells.value === "" ? null : Number(cells.value));
      };
      more.push(control("Whole tape", style.full, value => { cells.disabled = value; change("full", true)(value); }));
      more.push(make("label", { className: "row" }, "Cells in view", cells));
    }
    if (style.surface !== undefined) {
      const choose = change("surface");
      more.push(control("Height", style.surface, value => { choose(value); fit(); }, { choices: [["size", "size"], ["log", "ln(1 + size)"], ["real", "real part"], ["imag", "imaginary part"], ["flat", "flat"], ["sphere", "on a sphere"]] }));
    }
    if (style.lines !== undefined) number("Lines each way", "lines", 1, 100, 1, true);
    if (style.scale !== undefined) more.push(control("Color scale", style.scale, change("scale"), { choices: ["normal", "log"].map(v => [v, v]) }));
    if (style.show !== undefined) more.push(control("Show", style.show, change("show", true), { choices: ["slices", "cloud"].map(v => [v, v]) }));
    if (style.filled !== undefined) more.push(control("Fill", style.filled, change("filled", true)));
    if (style.labels !== undefined) more.push(control("Values on lines", style.labels, change("labels")));
    if (style.density !== undefined) {
      number(layer.kind === "flow" ? "Lines across" : "Arrows across", "density", 1, 100, 1, true);
      if (style.length !== undefined) number("Length", "length", 0.01, 20, 0.1);
      number("Head", "head", 0, 100, 1);
      if (style.normalize !== undefined) more.push(control("All equally long", style.normalize, change("normalize")));
    }
    if (style.fill !== undefined) number("Fill", "fill", 0, 1, 0.05);
    if (style.size !== undefined) number("Size", "size", 0.5, 200, 1);
    if (style.width !== undefined) number("Width", "width", 0.1, 50, 0.5);
    number("Opacity", "opacity", 0, 1, 0.1);
    if (style.dash !== undefined) more.push(control("Line", style.dash, change("dash"), { choices: ["solid", "dashed", "dotted"].map(v => [v, v]) }));
    if (style.dots !== undefined && !space) more.push(control(["function", "distribution", "curve"].includes(layer.kind) ? "Dots at jumps" : "Dots at the start", style.dots, change("dots")));
    if (style.shape !== undefined) more.push(control("Shape", style.shape, change("shape"), { choices: ["circle", "square", "cross"].map(v => [v, v]) }));
    if (style.dot !== undefined) more.push(control("Dot", style.dot, change("dot")));
    if (style.line !== undefined) more.push(control("Join with a line", style.line, change("line")));
    if (style.mesh !== undefined) {
      more.push(control("Mesh lines", style.mesh > 0, on => change("mesh")(on ? layer.mesh || 16 : 0)));
    }
    if (style.light !== undefined) more.push(control("Light", style.light, change("light")));
    return make("div", { className: "layer" },
      make("div", { className: "top" }, visible, make("span", { className: "name", textContent: layer.label }), ...style.color === undefined ? [] : [color]),
      make("details", { open: open[k] ?? (layer.kind === "tape" && !layer.all) }, make("summary", { textContent: "Style" }), ...more));
  }));
}

// The values for the first and the last colour. Empty means that the plot chooses.
function limitsRow(style, change) {
  const ends = [0, 1].map(i => make("input", { type: "number", step: "any", value: style.limits?.[i] ?? "", placeholder: "auto", ariaLabel: i ? "Value of the last color" : "Value of the first color" }));
  ends.forEach(input => { input.onchange = () => {
    const [a, b] = ends.map(e => e.value === "" ? NaN : Number(e.value));
    if (a < b) change([a, b]); else if (a !== a && b !== b) change(null);
  }; });
  return make("div", { className: "row" }, "Colors from", ends[0], "to", ends[1]);
}

// A row to multiply an axis, or to show a function of it.
function scaleRow(name, d) {
  const now = plot.scales[d], functions = [["", "x"], ...plot.functions.map(f => [f, `${f}(x)`]), ...now.f === "custom" ? [["custom", "f(x)"]] : []];
  const f = make("select", { ariaLabel: `Function for the ${name} axis` }, ...functions.map(([value, text]) => make("option", { value, textContent: text.replace("x)", `${name})`).replace(/^x$/, name) })));
  f.value = now.f || "";
  const factor = make("input", { type: "number", min: 0, step: "any", value: Number(now.factor.toPrecision(6)), ariaLabel: `Factor for the ${name} axis` });
  f.onchange = factor.onchange = async () => {
    if (!(Number(factor.value) > 0)) { factor.value = now.factor; return; }
    try {
      await ask("scale", { axis: d, f: f.value || null, factor: Number(factor.value) });
      touched.scales[name] = f.value === "custom" ? null : [Number(factor.value), f.value || null];
      await load();
    } catch (problem) { say(problem.message, "scale"); f.value = now.f || ""; factor.value = now.factor; }
  };
  return make("div", { className: "row" }, `${name} axis shows`, factor, "\u00d7", f);
}

function buildSettings() {
  const s = plot.settings, change = name => value => {
    s[name] = value;
    touched.settings[name] = value;
    if (name === "theme") { showTheme(); buildLayers(); }
    remember();
    redraw();
  };
  const row = (text, name, options) => control(text, s[name], change(name), options);
  const axes = plot.dimensions === 2 ? ["x", "y"] : ["x", "y", "z"];
  const ranges = axes.map((name, d) => {
    const ends = [0, 1].map(i => make("input", { type: "number", step: "any", ariaLabel: `${name} ${i ? "to" : "from"}` }));
    ends.forEach(input => { input.onchange = () => {
      const next = ends.map(e => Number(e.value));
      if (next[0] < next[1] && okay(next)) setView(view.ranges.map((r, k) => k === d ? next : r));
      else fillRanges();
    }; });
    rangeInputs[d] = ends;
    return make("div", { className: "row" }, `${name} from`, ends[0], "to", ends[1]);
  });
  // Three sliders that cut away what is further along each axis.
  const cuts = axes.map((name, d) => {
    const now = plot.cuts?.[d]?.[1] ?? null, [a, b] = view.ranges[d];
    const input = make("input", { type: "range", min: 0, max: 1, step: 0.005, value: now === null ? 1 : (now - a) / (b - a), ariaLabel: `Show ${name} up to` });
    input.oninput = () => {
      const v = Number(input.value), [low, high] = view.ranges[d];
      plot.cuts = [0, 1, 2].map(k => plot.cuts?.[k] || null);
      plot.cuts[d] = v >= 1 ? plot.cuts[d]?.[0] == null ? null : [plot.cuts[d][0], null] : [plot.cuts[d]?.[0] ?? null, low + (high - low) * v];
      touched.cuts = true;
      remember();
      redraw();
    };
    return make("label", { className: "row cut" }, `Show ${name} up to`, input);
  });
  const equal = make("button", { textContent: "Equal axes", title: "Make 1 as long on each axis" });
  equal.onclick = () => {
    plot.equal = true;
    if (space) { view.sides = view.ranges.map(([a, b]) => b - a); touched.settings.equal = true; remember(); redraw(); return; }
    const box = stage.getBoundingClientRect(), next = view.ranges.map(r => [...r]);
    level(next, box.height / box.width);
    view.ranges = next;
    anchor();
    touched.view = true;
    moving();
  };
  $("settings").replaceChildren(
    row("Title", "title"), row("Theme", "theme", { choices: [["light", "light"], ["dark", "dark"]] }),
    ...axes.map(a => row(`${a} axis`, `${a}_axis`)), ...(still ? [] : axes.map(scaleRow)), row("Numbers", "numbers"),
    row("Grid", "grid"), ...(space ? [row("Box", "box"), row("Perspective", "perspective")] : [row("Small grid", "small_grid"), row("Polar grid", "polar_grid")]),
    row("Legend", "legend"), ...axes.map(a => row(`Name of ${a}`, `${a}_label`)),
    row("Text size", "text_size", { low: 5, high: 60, step: 1 }), row("Clicks add points", "click_points"),
    ...axes.map(a => row(`Numbers on ${a}`, `${a}_ticks`, { choices: [["", "ordinary"], ["pi", "multiples of \u03c0"]] })),
    ...(plot.scales.some(s => s.plain !== undefined) ? [row("True numbers", "true_numbers")] : []), ...ranges, ...(space ? cuts : []), equal);
  fillRanges();
}

const rangeInputs = [];
function fillRanges() {
  rangeInputs.forEach((ends, d) => ends.forEach((input, i) => {
    if (!view.ranges[d]) return;
    const [a, b] = view.ranges[d], deep = view.base && view.base[d] !== "0";
    input.readOnly = !!view.base;           // these ends have more digits than one can type here
    if (document.activeElement !== input) input.value = deep ? add(view.base[d], round(i ? b : a, Math.floor(Math.log10(b - a)) - 2)) : Number((i ? b : a).toPrecision(5));
  }));
}
setInterval(() => { if (view && rangeInputs.length) fillRanges(); }, 400);

function showTheme() { document.documentElement.classList.toggle("dark", plot.settings.theme === "dark"); }

// The Python for what was changed by hand.
function code(whole = false) {
  const write = v => v === true ? "True" : v === false ? "False" : v === null ? "None" : JSON.stringify(v);
  const words = o => Object.entries(o).map(([name, v]) => `${name}=${write(v)}`).join(", ");
  const lines = [];
  if (!whole) for (const s of plot.sliders) if (touched.sliders[s.name]) lines.push(`p.sliders["${s.name}"].value = ${Number(s.value.toPrecision(6))}`);
  if (!whole) for (const [name, how] of Object.entries(touched.playing)) for (const [what, v] of Object.entries(how)) lines.push(`p.sliders["${name}"].${what} = ${write(v)}`);
  // First this, because the ranges are in the numbers of the axes.
  const scales = Object.entries(touched.scales).filter(([, v]) => v)
    .map(([name, [factor, f]]) => `${name}=${!f ? factor : factor === 1 ? f : `(${factor}, ${f})`}`);
  if (scales.length && !whole) lines.push(`p.scale(${scales.join(", ")})`);
  if (touched.view) {
    // No more digits than the picture shows.
    const parts = view.ranges.map(([a, b], d) => {
      if (view.base) return `${"xyz"[d]}=("${[a, b].map(v => add(view.base[d], round(v, Math.floor(Math.log10(b - a)) - 5))).join('", "')}")`;
      const digits = v => Number(v.toPrecision(Math.min(17, 5 + Math.max(0, Math.ceil(Math.log10(Math.max(Math.abs(a), Math.abs(b)) / (b - a)))))));
      return `${"xyz"[d]}=(${digits(a)}, ${digits(b)})`;
    });
    if (space) parts.push(`angle=(${view.angle.map(v => Math.round(v * 10) / 10).join(", ")})`);
    lines.push(`p.view(${parts.join(", ")})`);
  }
  if (Object.keys(touched.settings).length) lines.push(`p.settings(${words(touched.settings)})`);
  for (const [k, style] of Object.entries(touched.styles)) lines.push(`p.layers[${k}].style(${words(style)})`);
  if (touched.cuts) {
    const cuts = (plot.cuts || []).map((c, d) => c && `${"xyz"[d]}=${c[0] === null ? Number(c[1].toPrecision(5)) : `(${c.map(v => v === null ? view.ranges[plot.cuts.indexOf(c)][1] : v).map(v => Number(v.toPrecision(5))).join(", ")})`}`).filter(Boolean);
    lines.push(`p.cut(${cuts.join(", ")})`);
  }
  for (const { place, words } of plot.pins) lines.push(`p.text(${JSON.stringify(words)}, ${place.map(v => Number(v.toPrecision(7))).join(", ")})`);
  return [...whole ? [] : touched.added, ...lines].join("\n");
}

$("code").onclick = async () => {
  const text = code();
  if (!text) { say("Nothing has been changed here yet.", "code", true); return; }
  try {
    await navigator.clipboard.writeText(text);
    say("Copied. Paste it before p.show().", "code", true);
  } catch { say(text, "code"); }
};
for (const [id, save] of [["png", savePng], ["svg", saveSvg], ["html", saveHtml], ["python", savePython], ["video", saveVideo]])
  $(id).onclick = async () => { try { await save(); } catch (problem) { say(problem.message, "save"); } };
$("restart").onclick = async () => {
  try {
    await follow(await (await ask("event", { event: "restart", sliders: newValues() })).json());
    refresh(false);
  } catch (problem) { say(problem.message, "frame"); }
};
$("pause").onclick = () => { paused = !paused; showPause(); if (!paused) frames(); };

async function runCode() {
  const text = $("program").value;
  if (!text.trim()) return;
  $("run").disabled = true;
  try {
    const answer = await (await ask("run", { code: text, sliders: newValues() })).json();
    $("said").hidden = !answer.text;
    $("said").textContent = answer.text;
    $("said").classList.toggle("bad", !answer.good);
    if (answer.good) touched.added.push(text.trim());
    await follow(answer);
    refresh(false);
  } catch (problem) { say(problem.message, "run"); }
  $("run").disabled = false;
}
$("run").onclick = runCode;
$("program").addEventListener("keydown", e => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); runCode(); }
});
for (const button of $("along").children) button.onclick = () => {
  view.angle = { x: [0, 0], y: [-90, 0], z: [-90, 90] }[button.dataset.axis];
  touched.view = true;
  remember();
  redraw();
};
$("closer").onclick = () => zoom(0.7);
$("further").onclick = () => zoom(1 / 0.7);
$("reset").onclick = reset;
$("origin").onclick = toOrigin;
$("fit").onclick = fit;
$("open").onclick = () => {
  $("panel").hidden = !$("panel").hidden;
  $("open").setAttribute("aria-expanded", String(!$("panel").hidden));
};

// ---- starting ----

let said = null;                    // what Python said last

// What was changed in the page stays, unless Python changed the same thing.
function keepChanges(next) {
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  for (const [name, value] of Object.entries(touched.settings))
    if (same(next.settings[name], said.settings[name])) next.settings[name] = value; else delete touched.settings[name];
  for (const [k, style] of Object.entries(touched.styles)) {
    const now = next.layers[k], before = said.layers[k];
    for (const [name, value] of Object.entries(style)) {
      if (now && before && now.kind === before.kind && (same(now.style[name], before.style[name]) || same(now.style[name], value))) restyle(now, name, value);
      else delete style[name];
    }
    if (!Object.keys(style).length) delete touched.styles[k];
  }
}

async function load() {
  const text = await (await ask("about")).text(), next = JSON.parse(text), first = !plot;
  version = next.version;
  shape = next.shape;
  if (said) keepChanges(next);
  // Other axes have other numbers, so the ranges on the screen mean nothing there.
  if (said && JSON.stringify(said.scales) !== JSON.stringify(next.scales)) touched.view = false;
  said = JSON.parse(text);
  for (const layer of next.layers) {
    layer.painted = layer.style.coloring === "custom";
    if (layer.style.colors || layer.style.wheel) layer.ramp = mapBytes(layer.style.colors || layer.style.wheel);
    layer.mesh = layer.style.mesh;
  }
  if (space) space.shapes.forEach((_, k) => space.load(k, "", null));
  next.sliders.forEach(s => { s.start = s.known = s.value; s.heard = [s.speed, s.end, s.box]; });
  next.given = null;                          // what Python says about cuts
  next.cuts = touched.cuts && plot ? plot.cuts : next.cuts || null;     // a saved page brings its own
  // Pins stay where they are as long as the same things are in the plot.
  const same = plot && plot.layers.every((l, k) => next.layers[k]?.kind === l.kind);
  next.pins = same ? plot.pins : next.pins || [];
  plot = next;
  data = [];
  if (plot.dimensions === 3 && !space) space = new Space($("space"));
  if (first && plot.beside) {                 // the first plot has the sliders
    $("panel").hidden = true;
    $("open").setAttribute("aria-expanded", "false");
  }
  if (first) paused = !!plot.paused;
  if (first || !touched.view) view = startView();
  document.title = plot.settings.title || "ashmath plot";
  build();
  past.length = future.length = 0;            // Python has another plot now
  present = snapshot();
  showUndo();
  showPause();
  redraw();
  while (busy) await new Promise(done => setTimeout(done, 5));
  await refresh(false);
  if (plot.events.includes("frame")) frames();
  draw();                                   // now, so that a mistake in it is noticed
  tell({ layers: plot.layers.filter((l, k) => data[k]).length });
}

function build() {
  showTheme();
  buildSliders();
  buildLayers();
  buildSettings();
  $("code-part").hidden = !!still || !plot.settings.code_box;
  for (const id of ["fit", "html", "python", "code"]) $(id).hidden = !!still;
  $("svg").hidden = !!space;
  $("along").hidden = !space;
  const choices = [...plot.events.includes("restart") ? [[" run", "the simulation"]] : [], ...plot.sliders.filter(s => !s.point && !s.choices && !s.endless && !s.group).map(s => [s.name, s.name]), ...space ? [["", "turning"]] : []], before = $("what").value;
  $("what").replaceChildren(...choices.map(([value, text]) => make("option", { value, textContent: text })));
  if (choices.some(([v]) => v === before)) $("what").value = before;
  $("video-row").hidden = !choices.length;
}

// Lets Python know how it went. It prints problems, since nobody may be looking at the page.
const tell = news => ask("shown", news).catch(() => {});
const failed = problem => { say(problem.message, "load"); tell({ problem: problem.message }); };

let size = "";
new ResizeObserver(() => {
  const box = stage.getBoundingClientRect(), now = `${box.width} ${box.height}`;
  if (!plot || now === size || !box.width || !box.height) return;
  // In 2D the scale stays the same, and more or less of the plot shows.
  if (!space && size) {
    const [w, h] = size.split(" ").map(Number);
    view.ranges = view.ranges.map(([a, b], d) => {
      const grow = (b - a) / 2 * ((d ? box.height / h : box.width / w) - 1);
      return [a - grow, b + grow];
    });
  }
  size = now;
  moving();
}).observe(stage);

$("space").addEventListener("webglcontextlost", () => say("The graphics card stopped. Load the page again.", "graphics"));

load().then(() => {
  const box = stage.getBoundingClientRect();
  size = `${box.width} ${box.height}`;
  if (still) return;
  const events = new EventSource("events");
  events.onmessage = e => {
    hush("events");
    const [now, other] = e.data.split(" ").map(Number);
    if (now === version || running) return;
    version = now;
    if (other !== shape && sliding) later = true;
    if (other !== shape && !sliding) load().catch(failed);
    else ask("event", { event: "look" }).then(a => a.json()).then(follow).then(() => refresh(false)).catch(failed);
  };
  events.onerror = () => say("Python has stopped, so the plot can't get new points. You can still save it.", "events");
}).catch(failed);
