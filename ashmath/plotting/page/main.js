// The page of a plot: asks Python for points, draws them, and handles the mouse and the panel.

import { colorOf, hex, mapBytes, themes } from "./colors.js";
import { drawFlat } from "./flat.js";
import { numberAt } from "./domain.js";
import { valueAt } from "./heat.js";
import { Space } from "./space.js";
import { ticks, write } from "./ticks.js";

const $ = id => document.getElementById(id);
const stage = $("stage"), flat = $("flat");
let plot = null, space = null;      // what Python said about the plot, and the 3D drawing
let view = null;                    // ranges, and in 3D the angle and the sides of the box
let data = [];                      // the points of each layer
let version = null;
const touched = { settings: {}, styles: {}, view: false, sliders: {}, scales: {}, added: [] };    // for "Copy as code"

// ---- talking to Python ----

async function ask(what, body = {}) {
  const answer = await fetch(what, { method: "POST", body: JSON.stringify(body) });
  if (!answer.ok) throw new Error(await answer.text());
  return answer;
}

const sliderValues = () => Object.fromEntries(plot.sliders.map(s => [s.name, s.value]));

async function getPoints(rough) {
  const box = stage.getBoundingClientRect();
  const layers = plot.layers.map((l, k) => k).filter(k => plot.layers[k].style.visible);
  const from = plot;
  const answer = await ask("points", {
    styles: touched.styles, ranges: view.ranges, size: [Math.max(box.width, 50), Math.max(box.height, 50)], rough, layers, sliders: sliderValues(),
  });
  const bytes = await answer.arrayBuffer();
  if (from !== plot) return;                // it changed in the meantime
  const length = new DataView(bytes).getUint32(0, true);
  const parts = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 4, length)));
  const start = 4 + length;
  const problems = [];
  for (const part of parts) {
    if (part.problem || part.note) problems.push(`${plot.layers[part.layer].label}: ${part.problem || part.note}`);
    const numbers = ([from, size], type = Float32Array) => new type(bytes, start + from, size / 4);
    for (const name of ["points", "vertices", "values", "spots", "fill", "sticks"]) if (part[name]) part[name] = numbers(part[name]);
    for (const name of ["corners", "lines"]) if (part[name]) part[name] = numbers(part[name], Uint32Array);
    for (const one of [...part.pictures || [], ...part.cloud ? [part.cloud] : [], ...part.paint ? [part.paint] : []]) one.values = numbers(one.values);
    if (part.arrows) {
      const one = plot.dimensions * 2 + 1;
      part.arrows = numbers(part.arrows);
      part.values = Float32Array.from({ length: part.arrows.length / one }, (_, k) => part.arrows[one * k + one - 1]);
    }
    if (part.label) {                       // it has a number that changes with the sliders
      const name = $("layers").children[part.layer]?.querySelector(".name");
      plot.layers[part.layer].label = part.label;
      if (name) name.textContent = part.label;
    }
    if (part.curves) part.curves = part.curves.map(curve => numbers(curve));
    data[part.layer] = part.problem ? null : part;
    if (space) space.load(part.layer, plot.layers[part.layer].kind, part);
  }
  if (problems.length) say(problems.join("\n"), "points"); else hush("points");
  redraw();
}

// Only one request at a time: while it runs, later ones wait and only the last counts.
let busy = false, waiting = null, settle = 0;
async function refresh(rough = false) {
  if (busy) { waiting = waiting === null ? rough : waiting && rough; return; }
  busy = true;
  try { await getPoints(rough); } catch (problem) { say(problem.message, "points"); }
  busy = false;
  if (waiting !== null) { const next = waiting; waiting = null; refresh(next); }
}

// While something moves the points are rough, and they get fine once it stops.
function moving() {
  redraw();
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
    return { ranges };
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

// around has, for each direction, which part of the range stays in place.
function zoom(factor, around = [0.5, 0.5, 0.5]) {
  const next = view.ranges.map(([a, b], d) => {
    const fixed = a + (b - a) * around[d];
    return [fixed + (a - fixed) * factor, fixed + (b - fixed) * factor];
  });
  if (!next.every(okay)) return;
  view.ranges = next;
  touched.view = true;
  moving();
}

// Ordinary floats run out of digits when the range gets too small next to where it is.
const okay = ([a, b]) => b - a > 1e-11 * Math.max(Math.abs(a), Math.abs(b)) && b - a > 1e-290 && b - a < 1e290;

function shift(parts) {
  view.ranges = view.ranges.map(([a, b], d) => [a + (b - a) * parts[d], b + (b - a) * parts[d]]);
  touched.view = true;
  moving();
}

function setView(ranges) { view.ranges = ranges; touched.view = true; moving(); }

function toOrigin() { setView(view.ranges.map(([a, b]) => [(a - b) / 2, (b - a) / 2])); }

function reset() {
  view = startView();
  touched.view = false;
  moving();
}

async function fit() {
  try {
    const { ranges, equal } = await (await ask("fit", { ranges: view.ranges, sliders: sliderValues(), styles: touched.styles })).json();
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

async function savePng() {
  const box = stage.getBoundingClientRect(), clear = $("clear").checked;
  let ratio = Number($("scale").value);
  const most = space ? Math.min(space.gl.getParameter(space.gl.MAX_RENDERBUFFER_SIZE), ...space.gl.getParameter(space.gl.MAX_VIEWPORT_DIMS)) : 16000;
  ratio = Math.min(ratio, most / Math.max(box.width, box.height));
  const picture = document.createElement("canvas"), words = document.createElement("canvas");
  for (const canvas of [picture, words]) { canvas.width = Math.round(box.width * ratio); canvas.height = Math.round(box.height * ratio); }
  const c = picture.getContext("2d");
  if (space) {
    paint(words.getContext("2d"), box.width, box.height, ratio, clear);
    c.drawImage(space.canvas, 0, 0, picture.width, picture.height);
    c.drawImage(words, 0, 0);
    draw();
  } else paint(c, box.width, box.height, ratio, clear);
  const blob = await new Promise(done => picture.toBlob(done, "image/png"));
  if (!blob) { say("That picture is too large for this browser. Try a smaller size.", "png"); return; }
  const link = document.createElement("a"), address = URL.createObjectURL(blob);
  link.href = address;
  link.download = `${(plot.settings.title || "plot").replace(/[^\p{L}\p{N} _-]/gu, "").trim() || "plot"}.png`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(address), 10000);
}

// ---- the mouse, fingers and keys ----

const fingers = new Map();
const spot = e => { const box = stage.getBoundingClientRect(); return [e.clientX - box.left, e.clientY - box.top, box.width, box.height]; };

stage.addEventListener("pointerdown", e => {
  if (!plot || e.target.closest("button, #notice")) return;
  stage.setPointerCapture(e.pointerId);
  fingers.set(e.pointerId, spot(e));
  stage.classList.add("dragging");
});

stage.addEventListener("pointermove", e => {
  if (!plot) return;
  const now = spot(e), before = fingers.get(e.pointerId);
  if (!before) { showPlace(now); return; }
  const dx = now[0] - before[0], dy = now[1] - before[1];
  if (fingers.size === 1) {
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
});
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
  if (!plot || space || e.target.closest("button, #notice")) return;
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
    return `${plot.settings[d ? "y_label" : "x_label"] || "xy"[d]} = ${write(a + (b - a) * part, { size: near.size / 100, digits: near.digits - 2 })}`;
  });
  const place = [[x / width], [1 - y / height]].map(([part], d) => view.ranges[d][0] + (view.ranges[d][1] - view.ranges[d][0]) * part);
  plot.layers.forEach((layer, k) => {
    const value = layer.kind === "heatmap" && layer.style.visible ? valueAt(data[k], ...place) : NaN;
    if (value === value) names.push(`value = ${Number(value.toPrecision(4))}`);
    const number = layer.kind === "domain" && layer.style.visible ? numberAt(data[k], ...place) : "";
    if (number) names.push(`f = ${number}`);
  });
  if (plot.settings.polar_grid) {
    const r = Math.hypot(...place), turn = (Math.atan2(place[1], place[0]) / Math.PI + 2) % 2;
    names.push(`r = ${Number(r.toPrecision(4))}`, `\u03b8 = ${turn.toFixed(3)}\u03c0`);
  }
  $("place").textContent = names.join("   ");
}
stage.addEventListener("pointerleave", () => { $("place").textContent = ""; });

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

function buildSliders() {
  $("sliders-part").hidden = !plot.sliders.length;
  $("sliders").replaceChildren(...plot.sliders.map(slider => {
    const range = make("input", { type: "range", min: slider.low, max: slider.high, step: "any", value: slider.value, ariaLabel: slider.name });
    const number = make("input", { type: "number", step: "any", value: slider.value, ariaLabel: `Value of ${slider.name}` });
    const set = value => {
      slider.value = value;
      touched.sliders[slider.name] = true;
      moving();
    };
    range.oninput = () => {
      const steps = Math.round((Number(range.value) - slider.low) / slider.step);
      const value = Math.min(slider.high, Number((slider.low + steps * slider.step).toPrecision(12)));
      number.value = value;
      set(value);
    };
    number.onchange = () => {
      if (number.value === "" || !Number.isFinite(Number(number.value))) { number.value = slider.value; return; }
      const value = Number(number.value);
      range.min = slider.low = Math.min(slider.low, value);
      range.max = slider.high = Math.max(slider.high, value);
      range.value = value;
      set(value);
    };
    // Playing takes 8 seconds from one end to the other. Then it goes back or starts again.
    const play = make("button", { textContent: "Play", ariaLabel: `Play ${slider.name}` });
    const show = () => { play.textContent = playing.has(slider.name) ? "Stop" : "Play"; };
    const go = before => now => {
      const way = playing.get(slider.name);
      if (!way || plot.sliders.every(s => s !== slider)) return;
      let value = slider.value + way * (slider.high - slider.low) * Math.min(now - before, 100) / 8000;
      if (slider.loop && value >= slider.high) value = slider.value >= slider.high ? slider.low : slider.high;
      else if (value >= slider.high || value <= slider.low) {
        value = Math.max(slider.low, Math.min(slider.high, value));
        playing.set(slider.name, -way);
      }
      range.value = value;
      number.value = Number(value.toPrecision(4));
      set(value);
      requestAnimationFrame(go(now));
    };
    play.onclick = () => {
      if (!playing.delete(slider.name)) { playing.set(slider.name, 1); requestAnimationFrame(go(performance.now())); }
      show();
    };
    show();
    if (playing.has(slider.name)) requestAnimationFrame(go(performance.now()));
    return make("div", { className: "slider" }, make("div", { className: "row" }, make("span", { className: "name", textContent: slider.name }), number, play), range);
  }));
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
      redraw();
    };
    const visible = make("input", { type: "checkbox", checked: style.visible, ariaLabel: `Show ${layer.label}` });
    visible.onchange = () => change("visible", true)(visible.checked);
    const color = make("input", { type: "color", value: hex(colorOf(layer, k, plot.settings.theme)), ariaLabel: `Color of ${layer.label}` });
    color.oninput = () => { change("color")(color.value); if (maps) maps.querySelector("select").value = ""; };
    const more = [], number = (text, name, low, high, step, again) => more.push(control(text, style[name], change(name, again), { low, high, step }));
    let maps = null;
    if (style.colors !== undefined) more.push(maps = control("Colors", style.colors, change("colors"), { choices: [...style.color === undefined ? [] : [["", "one color"]], ...plot.maps.map(m => [m, m])] }));
    if (style.limits !== undefined && (layer.kind !== "function" && layer.kind !== "surface" || data[k]?.values)) more.push(limitsRow(style, change("limits")));
    if (style.coloring !== undefined) {
      const kinds = ["phase", "rings", "tiles", "lines", "checkerboard", "brightness", ...layer.painted ? ["custom"] : []];
      more.push(control("Show", style.coloring, change("coloring", layer.painted), { choices: kinds.map(v => [v, v === "phase" ? "angle only" : v]) }));
      more.push(control("Colors", style.wheel, change("wheel"), { choices: ["rainbow", "soft", "blue-orange"].map(v => [v, v]) }));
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
      number("Arrows across", "density", 1, 100, 1, true);
      number("Length", "length", 0.01, 20, 0.1);
      number("Head", "head", 0, 100, 1);
      more.push(control("All equally long", style.normalize, change("normalize")));
    }
    if (style.fill !== undefined) number("Fill", "fill", 0, 1, 0.05);
    if (style.size !== undefined) number("Size", "size", 0.5, 200, 1);
    if (style.width !== undefined) number("Width", "width", 0.1, 50, 0.5);
    number("Opacity", "opacity", 0, 1, 0.1);
    if (style.dash !== undefined) more.push(control("Line", style.dash, change("dash"), { choices: ["solid", "dashed", "dotted"].map(v => [v, v]) }));
    if (style.dots !== undefined && !space) more.push(control(["function", "distribution", "curve"].includes(layer.kind) ? "Dots at jumps" : "Dots at the start", style.dots, change("dots")));
    if (style.shape !== undefined) more.push(control("Shape", style.shape, change("shape"), { choices: ["circle", "square", "cross"].map(v => [v, v]) }));
    if (style.line !== undefined) more.push(control("Join with a line", style.line, change("line")));
    if (style.mesh !== undefined) {
      more.push(control("Mesh lines", style.mesh > 0, on => change("mesh")(on ? layer.mesh || 16 : 0)));
    }
    if (style.light !== undefined) more.push(control("Light", style.light, change("light")));
    return make("div", { className: "layer" },
      make("div", { className: "top" }, visible, make("span", { className: "name", textContent: layer.label }), ...style.color === undefined ? [] : [color]),
      make("details", { open: !!open[k] }, make("summary", { textContent: "Style" }), ...more));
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
  const equal = make("button", { textContent: "Equal axes", title: "Make 1 as long on each axis" });
  equal.onclick = () => {
    plot.equal = true;
    if (space) { view.sides = view.ranges.map(([a, b]) => b - a); touched.settings.equal = true; redraw(); return; }
    const box = stage.getBoundingClientRect(), next = view.ranges.map(r => [...r]);
    level(next, box.height / box.width);
    setView(next);
  };
  $("settings").replaceChildren(
    row("Title", "title"), row("Theme", "theme", { choices: [["light", "light"], ["dark", "dark"]] }),
    ...axes.map(a => row(`${a} axis`, `${a}_axis`)), ...axes.map(scaleRow), row("Numbers", "numbers"),
    row("Grid", "grid"), ...(space ? [row("Box", "box"), row("Perspective", "perspective")] : [row("Small grid", "small_grid"), row("Polar grid", "polar_grid")]),
    row("Legend", "legend"), ...axes.map(a => row(`Name of ${a}`, `${a}_label`)),
    row("Text size", "text_size", { low: 5, high: 60, step: 1 }), ...ranges, equal);
  fillRanges();
}

const rangeInputs = [];
function fillRanges() {
  rangeInputs.forEach((ends, d) => ends.forEach((input, i) => {
    if (view.ranges[d] && document.activeElement !== input) input.value = Number(view.ranges[d][i].toPrecision(5));
  }));
}
setInterval(() => { if (view && rangeInputs.length) fillRanges(); }, 400);

function showTheme() { document.documentElement.classList.toggle("dark", plot.settings.theme === "dark"); }

// The Python for what was changed by hand.
function code() {
  const write = v => v === true ? "True" : v === false ? "False" : v === null ? "None" : JSON.stringify(v);
  const words = o => Object.entries(o).map(([name, v]) => `${name}=${write(v)}`).join(", ");
  const lines = [];
  for (const s of plot.sliders) if (touched.sliders[s.name]) lines.push(`p.sliders["${s.name}"].value = ${Number(s.value.toPrecision(6))}`);
  // First this, because the ranges are in the numbers of the axes.
  const scales = Object.entries(touched.scales).filter(([, v]) => v)
    .map(([name, [factor, f]]) => `${name}=${!f ? factor : factor === 1 ? f : `(${factor}, ${f})`}`);
  if (scales.length) lines.push(`p.scale(${scales.join(", ")})`);
  if (touched.view) {
    // No more digits than the picture shows.
    const parts = view.ranges.map(([a, b], d) => {
      const digits = v => Number(v.toPrecision(Math.min(17, 5 + Math.max(0, Math.ceil(Math.log10(Math.max(Math.abs(a), Math.abs(b)) / (b - a)))))));
      return `${"xyz"[d]}=(${digits(a)}, ${digits(b)})`;
    });
    if (space) parts.push(`angle=(${view.angle.map(v => Math.round(v * 10) / 10).join(", ")})`);
    lines.push(`p.view(${parts.join(", ")})`);
  }
  if (Object.keys(touched.settings).length) lines.push(`p.settings(${words(touched.settings)})`);
  for (const [k, style] of Object.entries(touched.styles)) lines.push(`p.layers[${k}].style(${words(style)})`);
  return [...lines, ...touched.added].join("\n");
}

$("code").onclick = async () => {
  const text = code();
  if (!text) { say("Nothing has been changed here yet.", "code", true); return; }
  try {
    await navigator.clipboard.writeText(text);
    say("Copied. Paste it before p.show().", "code", true);
  } catch { say(text, "code"); }
};
$("png").onclick = () => savePng().catch(problem => say(problem.message, "png"));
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
  if (said) keepChanges(next);
  // Other axes have other numbers, so the ranges on the screen mean nothing there.
  if (said && JSON.stringify(said.scales) !== JSON.stringify(next.scales)) touched.view = false;
  said = JSON.parse(text);
  for (const layer of next.layers) {
    layer.painted = layer.style.coloring === "custom";
    if (layer.style.colors || layer.style.wheel) layer.ramp = mapBytes(layer.style.colors || layer.style.wheel);
    layer.mesh = layer.style.mesh;
  }
  if (space) space.shapes.forEach((shape, k) => space.load(k, "", null));
  plot = next;
  data = [];
  if (plot.dimensions === 3 && !space) space = new Space($("space"));
  if (first || !touched.view) view = startView();
  document.title = plot.settings.title || "ashmath plot";
  showTheme();
  buildSliders();
  buildLayers();
  buildSettings();
  redraw();
  await refresh(false);
  draw();                                   // now, so that a mistake in it is noticed
  tell({ layers: plot.layers.filter((l, k) => data[k]).length });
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
  const events = new EventSource("events");
  events.onmessage = e => {
    hush("events");
    if (Number(e.data) !== version) { version = Number(e.data); load().catch(failed); }
  };
  events.onerror = () => say("Python has stopped, so the plot can't get new points. You can still save it.", "events");
}).catch(failed);
