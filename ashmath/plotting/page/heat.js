// Colours for values: heat maps, contours and the bars that explain them.

import { rgb, themes } from "./colors.js";
import * as domain from "./domain.js";
import * as fractal from "./fractal.js";
import { ticks, write } from "./ticks.js";

// The values for the first and the last colour. Without limits from the user a few values that
// are far away, as near a pole, don't count.
export function limitsOf(layer, part) {
  const { limits, colors, scale } = layer.style;
  if (limits) return scale === "log" ? limits.map(v => Math.log10(Math.max(v, 1e-300))) : limits;
  const key = `${colors} ${scale}`;
  if (part.limitsFor === key) return part.limits;
  const all = [];
  if (part.span) all.push(...part.span.map(v => scale === "log" ? Math.log10(v) : v).filter(Number.isFinite));   // the same at all times
  else if (part.levels && layer.kind === "contours") {
    const levels = part.levels, step = levels.length > 1 ? levels[1] - levels[0] : 1;
    all.push(levels[0] - step / 2, levels[levels.length - 1] + step / 2);
  } else for (const { values } of part.pictures || [part.cloud || part]) {
    const step = Math.max(1, Math.floor(values.length / 4001));
    for (let i = 0; i < values.length; i += step) {
      const v = scale === "log" ? Math.log10(values[i]) : values[i];
      if (Number.isFinite(v)) all.push(v);
    }
  }
  all.sort((a, b) => a - b);
  let low = all[0] ?? 0, high = all[all.length - 1] ?? 1;
  const cut = Math.floor(all.length / 50), a = all[cut], b = all[all.length - 1 - cut];
  if (all.length > 100 && high - low > 4 * (b - a) && b > a) [low, high] = [a, b];
  // Two colours that meet in the middle should meet at 0.
  if (colors === "coolwarm" && low < 0 && high > 0 && scale !== "log") { high = Math.max(-low, high); low = -high; }
  if (!(high > low)) { low -= 0.5; high += 0.5; }
  part.limitsFor = key;
  return part.limits = [low, high];
}

// How far along the colours each value is, from 0 to 1, or NaN.
export function toneOf(layer, part) {
  const [low, high] = limitsOf(layer, part), log = layer.style.scale === "log";
  const tone = v => Math.min(1, Math.max(0, ((log ? Math.log10(v) : v) - low) / (high - low)));
  if (!layer.style.filled) return tone;
  // One colour between each level and the next.
  const levels = part.levels, bands = [];
  for (let i = 0; i <= levels.length; i++) {
    const a = levels[i - 1], b = levels[i], step = levels.length > 1 ? levels[1] - levels[0] : 1;
    bands.push(tone(a === undefined ? b - step / 2 : b === undefined ? a + step / 2 : (a + b) / 2));
  }
  return v => {
    if (v !== v) return v;
    let i = 0, j = levels.length;
    while (i < j) { const m = (i + j) >> 1; if (levels[m] <= v) i = m + 1; else j = m; }
    return bands[i];
  };
}

export const lookOf = (layer, part) => {
  if (layer.kind === "fractal") return fractal.lookOf(layer, part);
  if (layer.kind === "copies") return fractal.copiesLook(layer);
  if (layer.kind === "domain") return domain.lookOf(layer);
  if (covers(layer)) return layer.shade;
  const { colors, limits, scale, filled } = layer.style;
  return `${colors} ${limits} ${scale} ${filled}`;
};

// How long each arrow of a field is, in the units of its places. Only the longest few are cut.
export function lengthsOf(layer, part) {
  const { values, apart } = part, { length, normalize } = layer.style;
  if (part.longest === undefined) {
    const sorted = Float32Array.from(values).sort();
    part.longest = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.98))] || 1;
  }
  return k => apart * 0.9 * length * (normalize ? 1 : Math.min(1, values[k] / part.longest));
}

// Pictures in one colour: where an inequality holds, or how often a place is visited.
export const covers = layer => layer.kind === "region" || layer.kind === "bifurcation" || layer.kind === "copies";

function coverBytes(layer, { counts: [columns, rows], values }, down) {
  const [r, g, b] = rgb(layer.shade), bytes = new Uint8ClampedArray(columns * rows * 4), region = layer.kind === "region";
  for (let j = 0; j < rows; j++) for (let i = 0; i < columns; i++) {
    const at = j * columns + i, to = ((down ? rows - 1 - j : j) * columns + i) * 4;
    let v = values[at];
    if (region) {                           // above 0 inside, and the edge is a pixel wide
      const across = values[at + (i < columns - 1 ? 1 : -1)] - v, up = values[at + (j < rows - 1 ? columns : -columns)] - v;
      const steep = Math.hypot(across, up);
      v = steep > 0 && steep < Infinity ? 0.5 + v / steep : v > 0 ? 1 : 0;
    }
    bytes[to] = r; bytes[to + 1] = g; bytes[to + 2] = b;
    bytes[to + 3] = v !== v ? 0 : 255 * v;
  }
  return bytes;
}

// The bytes of a picture, from the lowest row to the highest, or the other way up.
export function pictureBytes(layer, part, picture, down = false) {
  if (layer.kind === "domain") return domain.domainBytes(layer, part, picture, down);
  if (layer.kind === "fractal") return fractal.fractalBytes(layer, part, picture, down);
  if (layer.kind === "copies") return fractal.copiesBytes(layer, part, picture, down);
  if (covers(layer)) return coverBytes(layer, picture, down);
  const tone = toneOf(layer, part), [columns, rows] = picture.counts, { values } = picture;
  const colors = new Uint32Array(layer.ramp.slice().buffer);
  const bytes = new Uint8ClampedArray(columns * rows * 4), pixels = new Uint32Array(bytes.buffer);
  for (let j = 0; j < rows; j++) {
    const to = (down ? rows - 1 - j : j) * columns;
    for (let i = 0; i < columns; i++) {
      const t = tone(values[j * columns + i]);
      if (t === t) pixels[to + i] = colors[Math.round(t * 255)];
    }
  }
  return bytes;
}

export function pictureCanvas(layer, part, picture) {
  const look = lookOf(layer, part);
  if (picture.look !== look) {
    const [columns, rows] = picture.counts;
    picture.canvas = Object.assign(document.createElement("canvas"), { width: columns, height: rows });
    picture.canvas.getContext("2d").putImageData(new ImageData(pictureBytes(layer, part, picture, true), columns, rows), 0, 0);
    picture.look = look;
  }
  return picture.canvas;
}

// The CSS colour for a level of contours.
export function levelColor(layer, part, k, single) {
  if (!layer.style.colors) return single;
  const { filled } = layer.style;
  const tone = toneOf({ ...layer, style: { ...layer.style, filled: false } }, part)(part.levels[k]);
  const at = Math.round(tone * 255) * 4;
  return filled ? "rgba(0, 0, 0, 0.45)" : `rgb(${layer.ramp.slice(at, at + 3).join()})`;
}

// The bars at the right that say which colour is which value.
export function drawBars(c, width, height, top, { settings, layers }, data, paper, outlined) {
  const look = themes[settings.theme];
  let tall = Math.min(200, height - top - 60);
  if (!settings.legend || tall < 60) return;
  top = domain.drawWheels(c, width, height, top, { settings, layers }, data, paper, outlined);
  tall = Math.min(200, height - top - 60);
  if (tall < 60) return;
  let right = width - 12;
  layers.forEach((layer, k) => {
    const part = data[k], { style } = layer;
    const has = part && style.visible && style.colors && layer.bar !== false && !["fractal", "copies"].includes(layer.kind) &&
      (part.pictures?.length || part.cloud || (part.values && part.values.length));
    if (!has) return;
    const [low, high] = limitsOf(layer, part), log = style.scale === "log", marks = ticks([low, high], tall, 38);
    const texts = marks.values.map(v => log ? Number((10 ** v).toPrecision(2)).toString().replace("e+", "e") : write(v, marks));
    const wide = Math.max(...texts.map(t => c.measureText(t).width), 0), x = right - wide - 24;
    if (x < 60) return;
    c.globalAlpha = 0.88; c.fillStyle = paper;
    c.fillRect(x - 6, top - 8, wide + 30, tall + 16);
    c.globalAlpha = 1;
    for (let i = 0; i < tall; i++) {
      let t = 1 - i / (tall - 1);
      if (style.filled) t = toneOf(layer, part)(low + (high - low) * t);
      const at = Math.round(t * 255) * 4;
      c.fillStyle = `rgb(${layer.ramp.slice(at, at + 3).join()})`;
      c.fillRect(x, top + i, 14, 1.5);
    }
    c.strokeStyle = look.soft; c.lineWidth = 1;
    c.strokeRect(x + 0.5, top + 0.5, 13, tall);
    marks.values.forEach((v, i) => {
      outlined(c, texts[i], x + 19, top + (high - v) / (high - low) * (tall - 1), "left", "middle", look.soft, paper);
    });
    right = x - 14;
  });
}

// What a heat map has at a place, for the line of text at the mouse.
export function valueAt(part, x, y) {
  for (const { box: [[x0, x1], [y0, y1]], counts: [columns, rows], values } of part?.pictures || []) {
    const i = Math.floor((x - x0) / (x1 - x0) * columns), j = Math.floor((y - y0) / (y1 - y0) * rows);
    if (i >= 0 && j >= 0 && i < columns && j < rows) return values[j * columns + i];
  }
  return NaN;
}
