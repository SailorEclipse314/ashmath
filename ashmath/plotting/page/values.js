// Reading values off the plot at the mouse, and the words that stay in it.

import { colorOf, themes } from "./colors.js";
import { ticks, write } from "./ticks.js";

const REACH = 10;                 // pixels

// A number as exact as the mouse can point.
const exact = (v, range, pixels) => {
  const near = ticks(range, pixels);
  return write(v, { size: near.size / 100, digits: near.digits - 2 });
};

// How wide a body of a simulation is, in pixels. wide is how many of those its radius counts for.
export const sizeOfBody = (layer, part, k, wide) =>
  Math.max(layer.style.size * (layer.sizes?.[k] ?? 1), part.radii ? 2 * part.radii[k] * wide : 0);

// Which body is at (x, y), or -1. room is how far from its edge still counts.
export function bodyAt(x, y, width, height, view, layer, part, scene, room) {
  const p = part.points, n = part.center.length;
  let best = -1, least = Infinity;            // in space the ones in front come first
  for (let k = 0; k * n < p.length; k++) {
    const at = part.center.map((v, d) => (v + p[k * n + d] / part.scale[d] - view.ranges[d][0]) / (view.ranges[d][1] - view.ranges[d][0]));
    if (at.some(v => !(v >= -0.2 && v <= 1.2))) continue;
    const [px, py] = scene ? scene.project(...at.map(v => 2 * v - 1)) : [at[0] * width, (1 - at[1]) * height];
    const wide = scene ? scene.zoom * scene.sides[0] * 2 / (view.ranges[0][1] - view.ranges[0][0]) / part.scale[0] : width / (view.ranges[0][1] - view.ranges[0][0]) / part.scale[0];
    const far = Math.hypot(px - x, py - y) - sizeOfBody(layer, part, k, wide) / 2;
    const rank = far >= room ? Infinity : scene ? Math.max(far, 0) / scene.zoom - frontOf(k, x, y, view, layer, part, scene) : far;
    if (rank < least) { best = k; least = rank; }
  }
  return best;
}

// How far a body reaches toward the eye at the spot (x, y).
export function frontOf(n, x, y, view, layer, part, scene) {
  const at = part.center.map((v, d) => scene.sides[d] * (2 * (v + part.points[n * 3 + d] / part.scale[d] - view.ranges[d][0]) / (view.ranges[d][1] - view.ranges[d][0]) - 1));
  const wide = scene.zoom * scene.sides[0] * 2 / (view.ranges[0][1] - view.ranges[0][0]) / part.scale[0];
  const [px, py] = scene.project(...at.map((v, d) => v / scene.sides[d])), radius = sizeOfBody(layer, part, n, wide) / 2;
  return at.reduce((sum, v, d) => sum + v * scene.toEye[d], 0) + Math.sqrt(Math.max(0, radius ** 2 - (px - x) ** 2 - (py - y) ** 2)) / scene.zoom;
}

// What is drawn closest to (x, y), if it's close: the layer k, where it is on the screen (at) and
// in the plot (place), and what to say about it.
export function nearest(x, y, width, height, view, plot, data, scene) {
  let best = null;
  const tell = found => { if (found && (!best || found.far < best.far)) best = found; };
  plot.layers.forEach((layer, k) => {
    const part = data[k];
    if (!layer.style.visible || !part || layer.kind === "text") return;
    tell(scene ? inSpace(x, y, width, height, view, layer, part, k, scene) : inPlane(x, y, width, height, view, layer, part, k));
  });
  if (!best) return null;
  const sizes = scene ? [300, 300, 300] : [width, height];
  best.numbers = `(${best.place.map((v, d) => exact(v, view.ranges[d], sizes[d])).join(", ")})`;
  best.words = [best.what, best.numbers].filter(Boolean).join(" ");
  return best;
}

function inPlane(x, y, width, height, view, layer, part, k) {
  const lines = part.curves || (part.points ? [part.points] : []);
  const [[x0, x1], [y0, y1]] = view.ranges, [sx, sy] = part.scale || [1, 1];
  const kx = width / (x1 - x0) / sx, ky = height / (y1 - y0) / sy;
  let best = null;
  const dx = part.center && (part.center[0] - x0) / (x1 - x0) * width, dy = part.center && (y1 - part.center[1]) / (y1 - y0) * height;
  const take = (px, py, far, extra) => {
    if (far <= REACH && (!best || far < best.far))
      best = { k, far, at: [px, py], place: [x0 + px / width * (x1 - x0), y1 - py / height * (y1 - y0)], ...extra };
  };
  lines.forEach((p, n) => {
    const level = part.levels && part.curves ? { what: `${Number(part.levels[n].toPrecision(6))} at` } : {};
    if (layer.kind === "points" || layer.kind === "bodies") {
      // A mark wins over the line that it's on.
      for (let i = 0; i < p.length; i += 2) {
        const px = dx + p[i] * kx, py = dy - p[i + 1] * ky, place = [part.center[0] + p[i] / sx, part.center[1] + p[i + 1] / sy];
        take(px, py, Math.max(0, Math.hypot(px - x, py - y) - layer.style.size / 2) * 0.5 - 1, { place, what: part.texts?.[i / 2] });
      }
      return;
    }
    let a = NaN, b = NaN;
    for (let i = 0; i < p.length; i += 2) {
      const c = dx + p[i] * kx, d = dy - p[i + 1] * ky;
      if (a === a && c === c && Math.min(a, c) < x + REACH && Math.max(a, c) > x - REACH && Math.min(b, d) < y + REACH && Math.max(b, d) > y - REACH) {
        const long = (c - a) ** 2 + (d - b) ** 2;
        const t = long ? Math.max(0, Math.min(1, ((x - a) * (c - a) + (y - b) * (d - b)) / long)) : 0;
        const px = a + (c - a) * t, py = b + (d - b) * t;
        take(px, py, Math.hypot(px - x, py - y), level);
      }
      a = c; b = d;
    }
  });
  return best;
}

// In 3D this takes the corner of a surface, or the point, that is in front.
export function inSpace(x, y, width, height, view, layer, part, k, scene) {
  const p = part.vertices || part.points, step = part.vertices ? 6 : 3;
  if (!p || !part.scale) return null;
  const { camera: m, sides, low, high } = scene.uniforms, to = scene.toEye, near = [];
  const stretch = [0, 1, 2].map(d => 2 / (view.ranges[d][1] - view.ranges[d][0]) / part.scale[d]);
  const shift = [0, 1, 2].map(d => (2 * part.center[d] - view.ranges[d][0] - view.ranges[d][1]) / (view.ranges[d][1] - view.ranges[d][0]));
  for (let i = 0; i < p.length; i += step) {
    const a = p[i] * stretch[0] + shift[0], b = p[i + 1] * stretch[1] + shift[1], c = p[i + 2] * stretch[2] + shift[2];
    if (![a, b, c].every((v, d) => v >= low[d] && v <= high[d])) continue;
    const u = a * sides[0], v = b * sides[1], w = c * sides[2], deep = m[3] * u + m[7] * v + m[11] * w + m[15];
    const px = ((m[0] * u + m[4] * v + m[8] * w + m[12]) / deep * 0.5 + 0.5) * width;
    const py = (0.5 - (m[1] * u + m[5] * v + m[9] * w + m[13]) / deep * 0.5) * height;
    const far = Math.hypot(px - x, py - y);
    if (far < REACH + 4) near.push([far, u * to[0] + v * to[1] + w * to[2], i, px, py]);
  }
  if (!near.length) return null;
  const front = Math.max(...near.map(n => n[1]));
  const [far, height_, i, px, py] = near.filter(n => n[1] > front - 0.12).sort((q, r) => q[0] - r[0])[0];
  return { k, far: far - (layer.kind === "points" || layer.kind === "bodies" ? 5 : 0) - height_ * 4, at: [px, py], what: layer.kind === "points" ? part.texts?.[i / step] : layer.names?.[i / step],
    place: [0, 1, 2].map(d => part.center[d] + p[i + d] / part.scale[d]) };
}

// The words at each text layer and each pin. where(place) gives the pixels of a place, or null.
export function drawNotes(c, plot, data, where, paper, font, outlined) {
  const look = themes[plot.settings.theme], text = plot.settings.text_size;
  const note = (place, words, size, color, dot, opacity = 1) => {
    const at = where(place);
    if (!at) return;
    c.save();
    c.globalAlpha = opacity;
    c.font = `${size}px ${font}`;
    if (dot) {
      c.beginPath();
      c.arc(at[0], at[1], 3.5, 0, 2 * Math.PI);
      c.fillStyle = color; c.strokeStyle = paper; c.lineWidth = 1.5;
      c.fill(); c.stroke();
    }
    outlined(c, words, at[0] + (dot ? 7 : 0), at[1] - (dot ? 6 : 0), dot ? "left" : "center", dot ? "bottom" : "middle", color === look.ink ? look.ink : color, paper);
    c.restore();
  };
  plot.layers.forEach((layer, k) => {
    const part = data[k], { style } = layer;
    if (!(layer.kind === "text" || (layer.drag && part?.points && plot.dimensions === 3)) || !style.visible || !part) return;
    const place = part.center.map((v, d) => v + part.points[d] / part.scale[d]);
    if (layer.drag) { note(place, layer.name, text, colorOf(layer, k, plot.settings.theme), true); return; }
    note(place, layer.label, style.size, style.color || look.ink, style.dot, style.opacity);
  });
  for (const pin of plot.pins || []) {
    const layer = plot.layers[pin.k];
    note(pin.place, pin.words, text, layer ? colorOf(layer, pin.k, plot.settings.theme) : look.ink, true);
  }
}
