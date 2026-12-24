// The colours of fractals, from the number of steps that each place takes to leave.

import { ROOTS, rgb } from "./colors.js";

const ROUND = ["fire", "ice", "ember", "rainbow"];      // colours that end as they begin

export const lookOf = ({ style }, { coloring, cycle, shift }) =>
  [style.colors, coloring, style.inside, cycle, shift].join();

// The bytes of a picture, from the lowest row to the highest, or the other way up. For each place the
// values are the steps (-1 inside), and then the steps with a fraction and maybe something else.
export function fractalBytes(layer, part, picture, down = false) {
  const { counts: [columns, rows], values } = picture, { width, coloring, cycle, shift, pixel } = part, { style, ramp } = layer;
  const bytes = new Uint8ClampedArray(columns * rows * 4), inside = style.inside && rgb(style.inside);
  const ends = part.ends?.map((_, k) => {               // a colour for each number where places settle
    if (style.colors === "roots") return rgb(ROOTS[k % ROOTS.length]);
    const at = Math.floor(k * 0.618034 % 1 * 255) * 4;
    return ramp.slice(at, at + 3);
  });
  const round = ROUND.includes(style.colors);
  for (let j = 0; j < rows; j++) for (let i = 0; i < columns; i++) {
    const from = (j * columns + i) * width, to = ((down ? rows - 1 - j : j) * columns + i) * 4, steps = values[from];
    if (steps !== steps) continue;                      // there is no such place
    if (steps < 0 && coloring !== "trap") {
      if (!inside) continue;
      for (let c = 0; c < 3; c++) bytes[to + c] = inside[c];
      bytes[to + 3] = 255;
      continue;
    }
    if (width === 4) {                                  // red, green and blue from the user's function
      if (values[from + 1] !== values[from + 1]) continue;
      for (let c = 0; c < 3; c++) bytes[to + c] = values[from + 1 + c] * 255;
      bytes[to + 3] = 255;
      continue;
    }
    if (ends) {                                         // darker where it takes longer
      const color = ends[values[from + 2]] || inside || [0, 0, 0];
      const light = 0.12 + 0.88 * Math.exp(-Math.max((coloring === "bands" ? steps : values[from + 1]) - 1, 0) / part.usual * 40 / cycle);
      for (let c = 0; c < 3; c++) bytes[to + c] = color[c] * light;
      bytes[to + 3] = 255;
      continue;
    }
    let at = coloring === "trap" ? Math.min(Math.sqrt(values[from + 2]), 1) * 0.999
      : Math.sqrt(Math.max(coloring === "bands" ? steps : values[from + 1] + 1, 0) / cycle);     // slower further in, where steps grow fast
    at += shift;
    at -= Math.floor(at);
    if (!round) at = 1 - Math.abs(2 * at - 1);          // there and back again
    const shade = coloring === "distance" ? Math.min(1, Math.sqrt(values[from + 2] / pixel / 3)) : 1;
    // Between two of the 256 colours, so that slow changes have no edges.
    const place = Math.min(at * 255, 254.999), first = Math.floor(place), rest = place - first;
    for (let c = 0; c < 3; c++) bytes[to + c] = (ramp[first * 4 + c] * (1 - rest) + ramp[first * 4 + 4 + c] * rest) * shade;
    bytes[to + 3] = 255;
  }
  return bytes;
}

// A complex number with few digits, like "1.2 + 0.5i".
function written([re, im]) {
  const show = v => String(Number(v.toPrecision(4))).replace("-", "\u2212"), size = Math.hypot(re, im);
  if (Math.abs(im) <= 1e-5 * size) return show(size ? re : 0);
  if (Math.abs(re) <= 1e-5 * size) return `${show(im)}i`;
  return `${show(re)} ${im < 0 ? "\u2212" : "+"} ${show(Math.abs(im))}i`;
}

// What happens to a place, for the line of text at the mouse.
export function stepsAt(part, x, y) {
  for (const { box: [[x0, x1], [y0, y1]], counts: [columns, rows], values } of part?.pictures || []) {
    const i = Math.floor((x - x0) / (x1 - x0) * columns), j = Math.floor((y - y0) / (y1 - y0) * rows);
    if (i < 0 || j < 0 || i >= columns || j >= rows) continue;
    const steps = values[(j * columns + i) * part.width];
    if (steps < 0) return `inside (${part.most} steps)`;
    const many = `${steps} step${steps === 1 ? "" : "s"}`;
    if (part.settles && steps === steps) {
      const end = part.ends && part.width === 3 && part.ends[values[(j * columns + i) * 3 + 2]];
      return end ? `goes to ${written(end)} in ${many}` : `settles after ${many}`;
    }
    if (steps === steps) return `leaves after ${many}`;
  }
  return "";
}

// Shapes made of copies. The value of a place is the number of the copy that most of its dots are in, from 0,
// plus sqrt(dots / (most + 1)), or -1 without dots.
export const copiesLook = ({ style, shade }) => `${style.colors} ${shade}`;

export function copiesBytes(layer, part, { counts: [columns, rows], values }, down = false) {
  const bytes = new Uint8ClampedArray(columns * rows * 4), { style: { colors }, ramp } = layer, one = !colors && rgb(layer.shade);
  const each = ROOTS.map(rgb), most = Math.log1p(part.most);
  for (let j = 0; j < rows; j++) for (let i = 0; i < columns; i++) {
    const value = values[j * columns + i], to = ((down ? rows - 1 - j : j) * columns + i) * 4;
    if (value < 0) continue;
    const copy = Math.floor(value), dots = (value - copy) ** 2 * (part.most + 1);
    let color = one;
    if (colors === "copies") color = each[copy % each.length];
    else if (colors) {
      const at = Math.round(Math.min(1, Math.log1p(dots) / most) * 255) * 4;
      color = [ramp[at], ramp[at + 1], ramp[at + 2]];
    }
    for (let c = 0; c < 3; c++) bytes[to + c] = color[c];
    bytes[to + 3] = 255 * (1 - Math.exp(-3 * dots / part.usual));      // fainter where there are few
  }
  return bytes;
}

export function copyAt(part, x, y) {
  for (const { box: [[x0, x1], [y0, y1]], counts: [columns, rows], values } of part?.pictures || []) {
    const i = Math.floor((x - x0) / (x1 - x0) * columns), j = Math.floor((y - y0) / (y1 - y0) * rows);
    if (i < 0 || j < 0 || i >= columns || j >= rows) continue;
    const value = values[j * columns + i];
    if (value >= 0) return `in copy ${Math.floor(value) + 1}`;
  }
  return "";
}
