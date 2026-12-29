// Drawing 2D plots, and the text that both kinds share.

import { colorOf, themes } from "./colors.js";
import { covers, drawBars, lengthsOf, levelColor, pictureCanvas, toneOf } from "./heat.js";
import { drawTape, tapeKey } from "./tape.js";
import { marksOf, nameOf, write } from "./ticks.js";
import { drawNotes, sizeOfBody } from "./values.js";

export const FONT = "system-ui, sans-serif";

export function drawFlat(c, width, height, view, plot, data) {
  const { settings, layers } = plot, look = themes[settings.theme];
  const [[x0, x1], [y0, y1]] = view.ranges;
  const X = x => (x - x0) / (x1 - x0) * width, Y = y => (y1 - y) / (y1 - y0) * height;
  const sharp = v => Math.round(v) + 0.5;
  const across = marksOf(plot, 0, [x0, x1], width), up = marksOf(plot, 1, [y0, y1], height, 70);

  c.lineCap = c.lineJoin = "round";
  const lines = (color, xs, ys, thick = 1) => {
    c.beginPath();
    for (const x of xs) { c.moveTo(sharp(X(x)), 0); c.lineTo(sharp(X(x)), height); }
    for (const y of ys) { c.moveTo(0, sharp(Y(y))); c.lineTo(width, sharp(Y(y))); }
    c.strokeStyle = color; c.lineWidth = thick; c.stroke();
  };
  const between = (t, [low, high]) => {
    const all = [];
    for (let k = Math.ceil(low / t.small); k * t.small <= high && all.length < 2000; k++) all.push(k * t.small);
    return all;
  };
  // In a very small view the numbers count from a base, and so do those on the axes.
  const bases = view.base || ["0", "0"], [ox, oy] = bases.map(v => -Number(v)), far = bases.map(v => v !== "0");
  const label = (name, d) => name && far[d] ? `${name} ${bases[d].startsWith("-") ? "+" : "\u2212"} ${short(bases[d].replace("-", ""))}` : name;
  const round = settings.polar_grid && settings.grid && !view.base;
  if (round) drawPolar(c, width, height, X, Y, across, up, view, settings, look);
  else if (settings.grid) {
    if (settings.small_grid) lines(look.small, between(across, [x0, x1]), between(up, [y0, y1]));
    lines(look.grid, across.values, up.values);
  }
  layers.forEach((layer, k) => {
    const part = data[k];
    if (!layer.style.visible || !part?.pictures || !(layer.ramp || covers(layer))) return;
    if (covers(layer)) layer.shade = colorOf(layer, k, settings.theme);
    c.save();
    c.globalAlpha = layer.style.opacity * (layer.style.fill ?? 1);
    c.imageSmoothingEnabled = layer.style.smooth !== false;
    for (const picture of part.pictures) {
      const [[a, b], [low, high]] = picture.box;
      c.drawImage(pictureCanvas(layer, part, picture), X(a), Y(high), X(b) - X(a), Y(low) - Y(high));
    }
    c.restore();
  });
  if (settings.y_axis) lines(look.axis, x0 <= ox && x1 >= ox ? [ox] : [], [], 1.5);
  if (settings.x_axis) lines(look.axis, [], y0 <= oy && y1 >= oy ? [oy] : [], 1.5);

  // What can be dragged comes last, on top of the rest.
  const order = [...layers.keys()].sort((a, b) => !!layers[a].drag - !!layers[b].drag);
  order.forEach(k => {
    const layer = layers[k], part = data[k];
    if (!layer.style.visible || !part || !(part.fill || part.points || part.curves || part.arrows || part.cells)) return;
    // From the view that the points were made for to this one.
    const [sx, sy] = part.scale, kx = width / (x1 - x0) / sx, ky = height / (y1 - y0) / sy;
    const dx = X(part.center[0]), dy = Y(part.center[1]), p = part.points;
    const trace = p => {
      c.beginPath();
      let down = false;
      for (let i = 0; i < p.length; i += 2) {
        const x = p[i], y = p[i + 1];
        if (x !== x) { down = false; continue; }
        // Browsers give up on dashes in very long lines, so nothing goes far off the screen.
        const px = near(dx + x * kx, width), py = near(dy - y * ky, height);
        if (down) c.lineTo(px, py); else c.moveTo(px, py);
        down = true;
      }
      c.stroke();
    };
    c.save();
    if (part.cells) {
      c.globalAlpha = layer.style.opacity;
      drawTape(c, layer, k, part, x => dx + x * kx, y => dy - y * ky, width / (x1 - x0), height / (y1 - y0), width, height, settings, look, FONT, outlined);
      c.restore();
      return;
    }
    c.strokeStyle = c.fillStyle = layer.style.orbit_color || colorOf(layer, k, settings.theme);
    if (part.fill) {                          // shapes with a NaN after each
      c.globalAlpha = layer.style.opacity * layer.style.fill;
      c.beginPath();
      for (let i = 0, open = false; i < part.fill.length; i += 2) {
        const x = part.fill[i], y = part.fill[i + 1];
        if (x !== x) { c.closePath(); open = false; continue; }
        const px = near(dx + x * kx, width), py = near(dy - y * ky, height);
        if (open) c.lineTo(px, py); else c.moveTo(px, py);
        open = true;
      }
      c.fill();
    }
    c.globalAlpha = layer.style.opacity;
    c.lineWidth = layer.style.width ?? 1.5;
    const { dash, width: w } = layer.style;
    if (dash === "dashed") c.setLineDash([w * 3.5, w * 2.5]);
    if (dash === "dotted") c.setLineDash([0.01, w * 2.2]);
    if (part.arrows) {
      drawArrows(c, layer, part, i => dx + i * kx, j => dy - j * ky, kx, width, height);
    } else if (part.curves) {
      const single = c.strokeStyle, taken = [];
      part.curves.forEach((curve, n) => { c.strokeStyle = levelColor(layer, part, n, single); trace(curve); });
      if (layer.style.labels) {
        c.font = `${settings.text_size * 0.9}px ${FONT}`;
        const steps = part.levels.map((v, n) => Math.abs(v - (part.levels[n - 1] ?? part.levels[n + 1] ?? 0))).filter(v => v > 0);
        const size = Math.min(...steps, 1e300), digits = Math.floor(Math.log10(size) + 1e-9);
        const exact = part.levels.some(v => Math.abs(v / 10 ** digits - Math.round(v / 10 ** digits)) > 1e-6);
        part.curves.forEach((curve, n) => {
          const text = write(part.levels[n], { size, digits: digits - (exact ? 1 : 0) });
          for (const [x, y] of middles(curve, dx, dy, kx, ky, width, height)) {
            if (taken.some(([a, b]) => Math.hypot(a - x, b - y) < 45)) continue;
            taken.push([x, y]);
            outlined(c, text, x, y, "center", "middle", look.ink, settings.background || look.paper);
          }
        });
      }
    } else if (layer.kind === "text") { c.restore(); return; }
    else if (layer.kind === "bodies") drawBodies(c, layer, part, i => dx + i * kx, j => dy - j * ky, kx, width, height, settings, look);
    else if (layer.kind !== "points" || layer.style.line) trace(p);
    if (part.dots && layer.style.dots) {
      const r = Math.max(3.5, layer.style.width * 1.5);
      c.setLineDash([]);
      c.lineWidth = Math.max(1.5, layer.style.width * 0.7);
      for (const [x, y, filled] of part.dots) {
        c.beginPath();
        c.arc(near(dx + x * kx, width), near(dy - y * ky, height), r, 0, 2 * Math.PI);
        c.fillStyle = filled ? c.strokeStyle : settings.background || look.paper;
        c.fill();
        c.stroke();
      }
    }
    if (part.sticks) {                        // error bars, with a short line across each end
      const s = part.sticks, end = Math.max(3, layer.style.size * 0.5);
      c.beginPath();
      for (let i = 0; i < s.length; i += 4) {
        const [x, u] = [s[i], s[i + 2]].map(v => near(dx + v * kx, width)), [y, v] = [s[i + 1], s[i + 3]].map(v => near(dy - v * ky, height));
        const long = Math.hypot(u - x, v - y) || 1, ax = (v - y) / long * end, ay = (u - x) / long * end;
        c.moveTo(x, y); c.lineTo(u, v);
        for (const [p, q] of [[x, y], [u, v]]) { c.moveTo(p - ax, q - ay); c.lineTo(p + ax, q + ay); }
      }
      c.stroke();
    }
    if (part.marks) {
      c.beginPath();
      for (const [x, y] of part.marks) mark(c, dx + x * kx, dy - y * ky, { shape: "circle", size: layer.style.size ?? 6 });
      c.fill();
    }
    if (part.words) {                         // names beside points
      c.font = `${settings.text_size}px ${FONT}`;
      for (const [x, y, text, middle] of part.words) outlined(c, text, dx + x * kx + (middle ? 0 : 7), dy - y * ky - (middle ? 0 : 5),
        middle ? "center" : "left", middle ? "middle" : "bottom", look.ink, settings.background || look.paper);
      c.strokeStyle = c.fillStyle = colorOf(layer, k, settings.theme);
    }
    if (layer.drag) {                         // a ring around what can be dragged
      const x = dx + p[0] * kx, y = dy - p[1] * ky;
      if (x > -99 && x < width + 99 && y > -99 && y < height + 99) {
        c.beginPath();
        c.arc(x, y, layer.style.size * 0.5 + 5, 0, 2 * Math.PI);
        c.globalAlpha = layer.style.opacity * 0.25;
        c.fill();
        c.globalAlpha = layer.style.opacity;
        c.font = `600 ${settings.text_size}px ${FONT}`;
        const color = c.fillStyle;
        outlined(c, layer.name, x + layer.style.size * 0.5 + 6, y - layer.style.size * 0.5 - 4, "left", "bottom", color, settings.background || look.paper);
        c.strokeStyle = c.fillStyle = color;
      }
    }
    if (layer.kind === "points") {
      c.beginPath();
      for (let i = 0; i < p.length; i += 2) {
        const x = dx + p[i] * kx, y = dy - p[i + 1] * ky;
        if (x > -99 && x < width + 99 && y > -99 && y < height + 99) mark(c, x, y, layer.style);
      }
      if (layer.style.shape === "cross") { c.lineWidth = Math.max(1.5, layer.style.size / 5); c.stroke(); }
      else c.fill();
      if (part.hollow?.length) {
        c.beginPath();
        for (const i of part.hollow) mark(c, dx + p[2 * i] * kx, dy - p[2 * i + 1] * ky, { shape: "circle", size: layer.style.size * 0.5 });
        c.fillStyle = settings.background || look.paper;
        c.fill();
      }
    }
    c.restore();
  });

  // The numbers stay in sight when the axis itself is off the screen.
  const size = settings.text_size;
  c.font = `${size}px ${FONT}`;
  const paper = settings.background || look.paper;
  const names = layers.flatMap((layer, k) => layer.style.visible && data[k]?.names || []);
  if (settings.x_axis) {
    const y = Math.min(Math.max(Y(oy) + 5, 4), height - size - 6);
    for (const [x, text] of names) outlined(c, text, X(x), y, "center", "top", look.soft, paper);
    if (settings.numbers && !names.length) for (const x of across.values) {
      if (Math.abs(x) < across.size / 2 && settings.y_axis && y0 < 0 && y1 > 0 && !view.base) continue;
      const text = write(x, across), half = c.measureText(text).width / 2;
      if (X(x) > half && X(x) < width - half) outlined(c, text, X(x), y, "center", "top", look.soft, paper);
    }
    if (nameOf(plot, 0) && !(names.length && nameOf(plot, 0) === "x")) outlined(c, label(nameOf(plot, 0), 0), far[0] ? width / 2 : width - 8, Math.max(y - size - 14, 4), far[0] ? "center" : "right", "top", look.ink, paper, "italic ");
  }
  if (settings.y_axis) {
    const widest = Math.max(...up.values.map(y => c.measureText(write(y, up)).width), 0);
    const x = Math.min(Math.max(X(ox) - 6, widest + 6), width - 6);
    if (settings.numbers) for (const y of up.values) {
      if (Math.abs(y) < up.size / 2 && settings.x_axis && x0 < 0 && x1 > 0 && !view.base) continue;
      if (Y(y) > size && Y(y) < height - size) outlined(c, write(y, up), x, Y(y), "right", "middle", look.soft, paper);
    }
    if (nameOf(plot, 1)) outlined(c, label(nameOf(plot, 1), 1), Math.min(Math.max(X(ox) + 10, 10), width - 20), settings.title ? size * 2 + 10 : 6, "left", "top", look.ink, paper, "italic ");
    if (settings.numbers && settings.x_axis && !view.base && across.size && up.size && x0 < 0 && x1 > 0 && y0 < 0 && y1 > 0)
      outlined(c, "0", X(0) - 6, Y(0) + 5, "right", "top", look.soft, paper);
  }
  if (!view.base || !plot.pins?.length) drawNotes(c, plot, data, ([x, y]) => X(x) > -99 && X(x) < width + 99 && Y(y) > -99 && Y(y) < height + 99 ? [X(x), Y(y)] : null, paper, FONT, outlined);
  drawWords(c, width, height, plot, data, paper);
}

// A long number with its middle left out.
const short = text => text.length <= 26 ? text : `${text.slice(0, 14)}\u2026${text.slice(-8)}`;

// Circles around the origin, and lines for the angles, every 15 or 30 degrees.
function drawPolar(c, width, height, X, Y, across, up, view, settings, look) {
  const [[x0, x1], [y0, y1]] = view.ranges, step = Math.max(across.size, up.size);
  const kx = width / (x1 - x0), ky = height / (y1 - y0), ox = X(0), oy = Y(0);
  const corners = [[x0, y0], [x0, y1], [x1, y0], [x1, y1]].map(([x, y]) => Math.hypot(x, y));
  const inside = x0 < 0 && x1 > 0 && y0 < 0 && y1 > 0;
  const far = Math.max(...corners), nearest = inside ? 0 : Math.hypot(Math.max(x0, -x1, 0), Math.max(y0, -y1, 0));
  const circles = (color, by) => {
    if ((far - nearest) / by > 400) return;
    c.beginPath();
    for (let k = Math.max(1, Math.floor(nearest / by)); k * by <= far; k++) {
      c.moveTo(ox + k * by * kx, oy);
      c.ellipse(ox, oy, k * by * kx, k * by * ky, 0, 0, 2 * Math.PI);
    }
    c.strokeStyle = color; c.lineWidth = 1; c.stroke();
  };
  const spokes = (color, count, from) => {
    c.beginPath();
    for (let k = 0; k < count; k++) {
      const a = 2 * Math.PI * k / count;
      c.moveTo(ox + Math.cos(a) * from * kx, oy - Math.sin(a) * from * ky);
      c.lineTo(ox + Math.cos(a) * far * kx, oy - Math.sin(a) * far * ky);
    }
    c.strokeStyle = color; c.lineWidth = 1; c.stroke();
  };
  if (settings.small_grid) { circles(look.small, step / 2); spokes(look.small, 24, step); }
  circles(look.grid, step);
  spokes(look.grid, 12, 0);
  if (!settings.numbers || !inside) return;
  c.font = `${settings.text_size}px ${FONT}`;
  // At the largest circle that fits.
  const room = 16, fits = Math.min((width - ox) / kx, ox / kx, (height - oy) / ky, oy / ky) - room / Math.min(kx, ky);
  const r = Math.max(1, Math.floor(fits / step)) * step;
  if (r > fits * 1.02) return;
  ["", "\u03c0/6", "\u03c0/3", "", "2\u03c0/3", "5\u03c0/6", "", "7\u03c0/6", "4\u03c0/3", "", "5\u03c0/3", "11\u03c0/6"].forEach((text, k) => {
    const a = Math.PI * k / 6;
    if (text) outlined(c, text, ox + Math.cos(a) * r * kx, oy - Math.sin(a) * r * ky, "center", "middle", look.soft, settings.background || look.paper);
  });
}

// The middle of each long line that is on the screen, for its number.
function middles(p, dx, dy, kx, ky, width, height) {
  const found = [];
  let points = [], size = 0;
  for (let i = 0; i <= p.length; i += 2) {
    const x = dx + p[i] * kx, y = dy - p[i + 1] * ky, before = points[points.length - 1];
    if (x > 15 && x < width - 15 && y > 10 && y < height - 10) {
      if (before) size += Math.hypot(x - before[0], y - before[1]);
      points.push([x, y, size]);
      continue;
    }
    if (size > 110) found.push(points.find(q => q[2] >= size / 2));
    points = []; size = 0;
  }
  return found;
}

// One arrow from (x, y), dx across and dy down. Without a head it's a line around (x, y).
function arrow(c, x, y, dx, dy, width, head) {
  const long = Math.hypot(dx, dy), h = Math.min(head, long * 0.6), ux = dx / long, uy = dy / long;
  if (!(long > 0)) return;
  c.lineWidth = width;
  c.beginPath();
  if (!head) { c.moveTo(x - dx / 2, y - dy / 2); c.lineTo(x + dx / 2, y + dy / 2); c.stroke(); return; }
  c.moveTo(x, y); c.lineTo(x + dx - ux * h * 0.8, y + dy - uy * h * 0.8);
  c.stroke();
  c.beginPath();
  c.moveTo(x + dx, y + dy);
  for (const side of [1, -1]) c.lineTo(x + dx - ux * h - side * uy * h * 0.42, y + dy - uy * h + side * ux * h * 0.42);
  c.closePath();
  c.fill();
}

function drawArrows(c, layer, part, X, Y, kx, width, height) {
  const { style } = layer, p = part.arrows, lengths = lengthsOf(layer, part), tone = style.colors && toneOf(layer, part);
  c.lineCap = "butt";
  for (let i = 0, k = 0; i < p.length; i += 5, k++) {
    const x = X(p[i]), y = Y(p[i + 1]), long = lengths(k) * kx;
    if (x < -long || x > width + long || y < -long || y > height + long) continue;
    if (tone) {
      const at = Math.round(tone(p[i + 4]) * 255) * 4;
      c.strokeStyle = c.fillStyle = `rgb(${layer.ramp[at]}, ${layer.ramp[at + 1]}, ${layer.ramp[at + 2]})`;
    }
    arrow(c, x, y, p[i + 2] * long, -p[i + 3] * long, style.width, style.head);
  }
}

// Round bodies, each with its own size and color.
function drawBodies(c, layer, part, X, Y, kx, width, height, settings, look) {
  const p = part.points, { style } = layer, only = c.fillStyle, tone = style.colors && part.values && toneOf(layer, part);
  let last = null;
  const names = [];
  for (let i = 0, k = 0; i < p.length; i += 2, k++) {
    const x = X(p[i]), y = Y(p[i + 1]), r = sizeOfBody(layer, part, k, kx) / 2;
    if (!(x > -r && x < width + r && y > -r && y < height + r)) continue;
    let color = layer.paints && !style.color ? layer.paints[k] : only;
    if (tone) { const at = Math.round((tone(part.values[k]) || 0) * 255) * 4; color = `rgb(${layer.ramp[at]}, ${layer.ramp[at + 1]}, ${layer.ramp[at + 2]})`; }
    if (color !== last) c.fillStyle = last = color;
    if (layer.names && style.names) names.push([layer.names[k], x + r + 3, y - r]);
    if (r < 1.3) { c.fillRect(x - r, y - r, 2 * r, 2 * r); continue; }
    c.beginPath();
    c.arc(x, y, r, 0, 2 * Math.PI);
    c.fill();
    if (r > 5) { c.lineWidth = 1; c.strokeStyle = look.soft; c.stroke(); }
  }
  c.font = `${settings.text_size * 0.95}px ${FONT}`;
  for (const [text, x, y] of names) outlined(c, text, x, y, "left", "bottom", look.ink, settings.background || look.paper);
  c.fillStyle = only;
}

const near = (v, size) => Math.max(-5 * size, Math.min(6 * size, v));

function mark(c, x, y, { shape, size }) {
  const r = size / 2;
  if (shape === "circle") { c.moveTo(x + r, y); c.arc(x, y, r, 0, 2 * Math.PI); }
  else if (shape === "square") c.rect(x - r, y - r, size, size);
  else { c.moveTo(x - r, y - r); c.lineTo(x + r, y + r); c.moveTo(x - r, y + r); c.lineTo(x + r, y - r); }
}

export function outlined(c, text, x, y, align, line, color, paper, style = "") {
  const font = c.font;
  if (style) c.font = style + font;
  c.textAlign = align; c.textBaseline = line;
  c.lineWidth = 4; c.lineJoin = "round"; c.strokeStyle = paper;
  c.strokeText(text, x, y);
  c.fillStyle = color;
  c.fillText(text, x, y);
  c.font = font;
}

// The title, the legend and the colour bars.
export function drawWords(c, width, height, plot, data, paper) {
  const top = drawLegend(c, width, plot, paper);
  c.font = `${plot.settings.text_size * 0.9}px ${FONT}`;
  drawBars(c, width, height, top + 20, plot, data, paper, outlined);
}

// Returns how far down it goes.
function drawLegend(c, width, { settings, layers }, paper) {
  const look = themes[settings.theme], size = settings.text_size;
  if (settings.title) {
    c.font = `600 ${size * 1.4}px ${FONT}`;
    outlined(c, settings.title, width / 2, 10, "center", "top", look.ink, paper);
  }
  c.font = `${size}px ${FONT}`;
  // A tape has a line for each sign, and the others have one.
  const shown = layers.flatMap((layer, k) => !layer.style.visible || layer.kind === "text" ? [] : layer.kind !== "tape" ? [[layer, k]] :
    layer.all ? tapeKey(layer, k, settings.theme, look).map(([label, paint]) => [{ ...layer, label, paint }, k]) : []);
  const top = settings.title ? 18 + size * 1.7 : 12;
  if (!settings.legend || !shown.length) return top;
  const line = size * 1.6, wide = Math.max(...shown.map(([l]) => c.measureText(l.label).width)) + 42;
  if (wide > width - 30) return top;                   // no room
  const x = width - wide - 12;
  c.globalAlpha = 0.88; c.fillStyle = paper;
  c.fillRect(x, top, wide, shown.length * line + 10);
  c.globalAlpha = 1; c.strokeStyle = look.grid; c.lineWidth = 1;
  c.strokeRect(x + 0.5, top + 0.5, wide, shown.length * line + 10);
  shown.forEach(([layer, k], i) => {
    const y = top + 5 + line * (i + 0.5), style = layer.style;
    c.strokeStyle = c.fillStyle = colorOf(layer, k, settings.theme);
    c.globalAlpha = Math.max(style.opacity, 0.25);
    c.beginPath();
    if (layer.kind === "bodies") {
      if (style.colors) c.fillStyle = `rgb(${layer.ramp.slice(600, 603).join()})`;
      else if (layer.paints && !style.color) c.fillStyle = layer.paints[0];
      mark(c, x + 18, y, { shape: "circle", size: Math.max(5, Math.min(style.size, size)) });
      c.fill();
    } else if (layer.paint) {
      c.fillStyle = layer.paint;
      c.fillRect(x + 11, y - size * 0.45, size * 0.9, size * 0.9);
      c.lineWidth = 1; c.strokeStyle = look.soft;
      c.strokeRect(x + 11, y - size * 0.45, size * 0.9, size * 0.9);
    } else if (layer.kind === "points") {
      mark(c, x + 18, y, { ...style, size: Math.min(style.size, size) });
      if (style.shape === "cross") { c.lineWidth = 2; c.stroke(); } else c.fill();
    } else if (style.head !== undefined) {
      if (style.colors) c.strokeStyle = c.fillStyle = `rgb(${layer.ramp.slice(600, 603).join()})`;
      arrow(c, style.head ? x + 8 : x + 18, y, 20, 0, Math.min(style.width, 4), style.head && size * 0.6);
    } else if (style.fill || style.fill === 0 && layer.kind !== "shape") {
      c.globalAlpha *= Math.max(style.fill, 0.1);
      c.fillRect(x + 8, y - size * 0.35, 20, size * 0.7);
      c.globalAlpha = Math.max(style.opacity, 0.25);
      c.lineWidth = Math.min(style.width, 2);
      c.strokeRect(x + 8, y - size * 0.35, 20, size * 0.7);
    } else if (layer.kind === "bifurcation" || layer.kind === "copies" || style.light !== undefined || style.filled || layer.kind === "heatmap" || style.colors || style.wheel) {
      if (style.colors || style.wheel) {
        const ramp = c.createLinearGradient(x + 8, 0, x + 28, 0), map = layer.ramp;
        for (let s = 0; s <= 8; s++) ramp.addColorStop(s / 8, `rgb(${map.slice(Math.round(s * 31.875) * 4).slice(0, 3).join()})`);
        c.fillStyle = ramp;
      }
      c.fillRect(x + 8, y - size * 0.35, 20, size * 0.7);
    } else {
      c.lineWidth = Math.min(style.width, 6);
      if (style.dash === "dashed") c.setLineDash([6, 4]);
      if (style.dash === "dotted") c.setLineDash([0.01, 5]);
      c.lineCap = "round";
      c.moveTo(x + 8, y); c.lineTo(x + 28, y); c.stroke();
      c.setLineDash([]);
    }
    c.globalAlpha = 1; c.fillStyle = look.ink; c.textAlign = "left"; c.textBaseline = "middle";
    c.fillText(layer.label, x + 35, y);
  });
  return top + shown.length * line + 10;
}
