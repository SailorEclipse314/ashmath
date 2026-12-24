// Domain coloring: a colour for each complex number, by its angle.

import { themes } from "./colors.js";

export const lookOf = ({ style }) => `${style.coloring} ${style.wheel}`;

const whole = v => v - Math.floor(v);

// How much of a pixel a line at each whole number covers, if v changes by `change` in a pixel.
// Where the lines get closer than the pixels, they fade.
const line = (v, change) => {
  const far = Math.abs(v - Math.round(v)), width = Math.max(change * 1.3, 0.012);
  return Math.max(0, 1 - far / width) * Math.max(0, Math.min(1, 1.6 - change * 4));
};

// 1 and -1 by turns from one whole number to the next, with a soft step as wide as a pixel.
const square = (v, change) =>
  (Math.floor(v) & 1 ? -1 : 1) * Math.min(1, Math.abs(v - Math.round(v)) * 2 / Math.max(change, 1e-12));

// Writes red, green and blue for the number (re, im) to bytes at `to`. change is by how much
// the function changes from one pixel to the next.
function paint(ramp, coloring, re, im, change, bytes, to) {
  const size = Math.hypot(re, im), turn = whole(Math.atan2(im, re) / (2 * Math.PI));
  const at = Math.min(255, Math.floor(turn * 256)) * 4;
  let shade = 1, white = 0;
  if (coloring === "rings") shade = 0.68 + 0.32 * whole(Math.log2(size));
  else if (coloring === "tiles") {             // 24 parts of a turn, and just as far outward
    const step = 2 * Math.PI / 24;
    shade = (0.8 + 0.2 * whole(Math.log(size) / step)) * (0.8 + 0.2 * whole(turn * 24));
  } else if (coloring === "lines") {
    white = 0.85 * Math.max(line(re, change), line(im, change));
  } else if (coloring === "brightness") {
    const light = Math.atan(size) * 2 / Math.PI;
    if (light < 0.5) shade = Math.sqrt(2 * light); else white = (2 * light - 1) ** 2;
  } else if (coloring === "checkerboard") {
    const sharp = Math.max(0, Math.min(1, 1.6 - change * 2));
    const gray = 140 + 100 * sharp * square(re, change) * square(im, change);
    bytes[to] = bytes[to + 1] = bytes[to + 2] = gray;
    bytes[to + 3] = 255;
    return;
  }
  if (!(shade <= 1)) shade = 1;                // at 0 and at infinity
  for (let c = 0; c < 3; c++) {
    const v = ramp[at + c] * shade;
    bytes[to + c] = v + (255 - v) * white;
  }
  bytes[to + 3] = 255;
}

// The bytes of a picture, from the lowest row to the highest, or the other way up.
export function domainBytes(layer, part, picture, down = false) {
  const { counts: [columns, rows], values } = picture, { width } = part, { coloring } = layer.style;
  const bytes = new Uint8ClampedArray(columns * rows * 4);
  const lined = coloring === "lines" || coloring === "checkerboard";
  for (let j = 0; j < rows; j++) for (let i = 0; i < columns; i++) {
    const from = (j * columns + i) * width, to = ((down ? rows - 1 - j : j) * columns + i) * 4;
    const re = values[from], im = values[from + 1];
    if (width === 3) {                         // red, green and blue from the user's function
      if (re !== re || im !== im || values[from + 2] !== values[from + 2]) continue;
      for (let c = 0; c < 3; c++) bytes[to + c] = values[from + c] * 255;
      bytes[to + 3] = 255;
      continue;
    }
    if (re !== re || im !== im) continue;
    let change = 0;
    if (lined) for (const next of [i + 1 < columns ? width : -width, (j + 1 < rows ? width : -width) * columns]) {
      const d = Math.hypot(values[from + next] - re, values[from + next + 1] - im);
      if (d > change) change = d;
    }
    paint(layer.ramp, coloring, re, im, change, bytes, to);
  }
  return bytes;
}

// The colours of the numbers around 0, as a round picture.
function wheel(layer, radius, reach) {
  const size = radius * 2, bytes = new Uint8ClampedArray(size * size * 4), one = reach / radius;
  for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) {
    const re = (i + 0.5 - radius) * one, im = (radius - j - 0.5) * one, to = (j * size + i) * 4;
    const inside = radius - Math.hypot(i + 0.5 - radius, j + 0.5 - radius);
    if (inside <= 0) continue;
    paint(layer.ramp, layer.style.coloring, re, im, one, bytes, to);
    bytes[to + 3] = 255 * Math.min(1, inside);
  }
  const canvas = Object.assign(document.createElement("canvas"), { width: size, height: size });
  canvas.getContext("2d").putImageData(new ImageData(bytes, size, size), 0, 0);
  return canvas;
}

// A wheel for each complex function that says which colour is which number. Returns how far down
// they go.
export function drawWheels(c, width, height, top, { settings, layers }, data, paper, outlined) {
  if (!settings.legend) return top;
  const look = themes[settings.theme], text = settings.text_size, seen = new Set();
  layers.forEach((layer, k) => {
    if (layer.kind !== "domain" || !layer.style.visible || !data[k] || data[k].width === 3) return;
    const key = lookOf(layer), radius = 36, reach = 3, room = text + 8;
    if (seen.has(key) || top + 2 * (radius + room) > height - 40) return;
    seen.add(key);
    const x = width - radius - room - 14, y = top + radius + room;
    layer.wheels ||= {};
    layer.wheels[key] ||= wheel(layer, radius * 3, reach);
    c.save();
    c.globalAlpha = 0.88; c.fillStyle = paper;
    c.fillRect(x - radius - room, y - radius - room, 2 * (radius + room), 2 * (radius + room));
    c.globalAlpha = 1;
    c.drawImage(layer.wheels[key], x - radius, y - radius, 2 * radius, 2 * radius);
    for (const [name, a, b, align, line] of [[`${reach}`, 1, 0, "left", "middle"], [`${reach}i`, 0, -1, "center", "bottom"],
      [`\u2212${reach}`, -1, 0, "right", "middle"], [`\u2212${reach}i`, 0, 1, "center", "top"]])
      outlined(c, name, x + a * (radius + 4), y + b * (radius + 3), align, line, look.soft, paper);
    c.restore();
    top = y + radius + room + 8;
  });
  return top;
}

// What the function is at a place of a flat picture, like "1.2 + 0.5i".
export function numberAt(part, x, y) {
  if (part?.width !== 2) return "";
  for (const { box: [[x0, x1], [y0, y1]], counts: [columns, rows], values } of part.pictures || []) {
    const i = Math.floor((x - x0) / (x1 - x0) * columns), j = Math.floor((y - y0) / (y1 - y0) * rows);
    if (i < 0 || j < 0 || i >= columns || j >= rows) continue;
    const [re, im] = values.subarray((j * columns + i) * 2, (j * columns + i) * 2 + 2), show = v => String(Number(v.toPrecision(4))).replace("-", "\u2212");
    if (re === re) return `${show(re)} ${im < 0 ? "\u2212" : "+"} ${show(Math.abs(im))}i`;
  }
  return "";
}
