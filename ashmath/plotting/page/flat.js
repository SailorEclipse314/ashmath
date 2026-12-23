// Drawing 2D plots, and the text that both kinds share.

import { colorOf, themes } from "./colors.js";
import { ticks, write } from "./ticks.js";

export const FONT = "system-ui, sans-serif";

export function drawFlat(c, width, height, view, plot, data) {
  const { settings, layers } = plot, look = themes[settings.theme];
  const [[x0, x1], [y0, y1]] = view.ranges;
  const X = x => (x - x0) / (x1 - x0) * width, Y = y => (y1 - y) / (y1 - y0) * height;
  const sharp = v => Math.round(v) + 0.5;
  const across = ticks([x0, x1], width), up = ticks([y0, y1], height, 70);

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
  if (settings.grid) {
    if (settings.small_grid) lines(look.small, between(across, [x0, x1]), between(up, [y0, y1]));
    lines(look.grid, across.values, up.values);
  }
  if (settings.y_axis) lines(look.axis, x0 <= 0 && x1 >= 0 ? [0] : [], [], 1.5);
  if (settings.x_axis) lines(look.axis, [], y0 <= 0 && y1 >= 0 ? [0] : [], 1.5);

  layers.forEach((layer, k) => {
    const part = data[k];
    if (!layer.style.visible || !part || !part.points) return;
    // From the view that the points were made for to this one.
    const [sx, sy] = part.scale, kx = width / (x1 - x0) / sx, ky = height / (y1 - y0) / sy;
    const dx = X(part.center[0]), dy = Y(part.center[1]), p = part.points;
    c.save();
    c.globalAlpha = layer.style.opacity;
    c.strokeStyle = c.fillStyle = colorOf(layer, k, settings.theme);
    c.lineWidth = layer.style.width;
    const { dash, width: w } = layer.style;
    if (dash === "dashed") c.setLineDash([w * 3.5, w * 2.5]);
    if (dash === "dotted") c.setLineDash([0.01, w * 2.2]);
    if (layer.kind !== "points" || layer.style.line) {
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
    }
    if (layer.kind === "points") {
      c.beginPath();
      for (let i = 0; i < p.length; i += 2) {
        const x = dx + p[i] * kx, y = dy - p[i + 1] * ky;
        if (x > -99 && x < width + 99 && y > -99 && y < height + 99) mark(c, x, y, layer.style);
      }
      if (layer.style.shape === "cross") { c.lineWidth = Math.max(1.5, layer.style.size / 5); c.stroke(); }
      else c.fill();
    }
    c.restore();
  });

  // The numbers stay in sight when the axis itself is off the screen.
  const size = settings.text_size;
  c.font = `${size}px ${FONT}`;
  const paper = settings.background || look.paper;
  if (settings.x_axis) {
    const y = Math.min(Math.max(Y(0) + 5, 4), height - size - 6);
    if (settings.numbers) for (const x of across.values) {
      if (Math.abs(x) < across.size / 2 && settings.y_axis && y0 < 0 && y1 > 0) continue;
      const text = write(x, across), half = c.measureText(text).width / 2;
      if (X(x) > half && X(x) < width - half) outlined(c, text, X(x), y, "center", "top", look.soft, paper);
    }
    if (settings.x_label) outlined(c, settings.x_label, width - 8, Math.max(y - size - 14, 4), "right", "top", look.ink, paper, "italic ");
  }
  if (settings.y_axis) {
    const widest = Math.max(...up.values.map(y => c.measureText(write(y, up)).width), 0);
    const x = Math.min(Math.max(X(0) - 6, widest + 6), width - 6);
    if (settings.numbers) for (const y of up.values) {
      if (Math.abs(y) < up.size / 2 && settings.x_axis && x0 < 0 && x1 > 0) continue;
      if (Y(y) > size && Y(y) < height - size) outlined(c, write(y, up), x, Y(y), "right", "middle", look.soft, paper);
    }
    if (settings.y_label) outlined(c, settings.y_label, Math.min(Math.max(X(0) + 10, 10), width - 20), settings.title ? size * 2 + 10 : 6, "left", "top", look.ink, paper, "italic ");
    if (settings.numbers && settings.x_axis && x0 < 0 && x1 > 0 && y0 < 0 && y1 > 0)
      outlined(c, "0", X(0) - 6, Y(0) + 5, "right", "top", look.soft, paper);
  }
  drawWords(c, width, plot, paper);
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

// The title and the legend.
export function drawWords(c, width, { settings, layers }, paper) {
  const look = themes[settings.theme], size = settings.text_size;
  if (settings.title) {
    c.font = `600 ${size * 1.4}px ${FONT}`;
    outlined(c, settings.title, width / 2, 10, "center", "top", look.ink, paper);
  }
  c.font = `${size}px ${FONT}`;
  const shown = layers.map((layer, k) => [layer, k]).filter(([layer]) => layer.style.visible);
  if (!settings.legend || !shown.length) return;
  const line = size * 1.6, wide = Math.max(...shown.map(([l]) => c.measureText(l.label).width)) + 42;
  if (wide > width - 30) return;                       // no room
  const x = width - wide - 12, top = settings.title ? 18 + size * 1.7 : 12;
  c.globalAlpha = 0.88; c.fillStyle = paper;
  c.fillRect(x, top, wide, shown.length * line + 10);
  c.globalAlpha = 1; c.strokeStyle = look.grid; c.lineWidth = 1;
  c.strokeRect(x + 0.5, top + 0.5, wide, shown.length * line + 10);
  shown.forEach(([layer, k], i) => {
    const y = top + 5 + line * (i + 0.5), style = layer.style;
    c.strokeStyle = c.fillStyle = colorOf(layer, k, settings.theme);
    c.globalAlpha = Math.max(style.opacity, 0.25);
    c.beginPath();
    if (layer.kind === "points") {
      mark(c, x + 18, y, { ...style, size: Math.min(style.size, size) });
      if (style.shape === "cross") { c.lineWidth = 2; c.stroke(); } else c.fill();
    } else if (style.mesh !== undefined) {
      if (style.colors) {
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
}
