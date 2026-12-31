// The tape of a Turing machine: cells with signs, the head, and the states of a machine that runs.

import { colorOf } from "./colors.js";

const HEAD = { light: "#d55e00", dark: "#ff8a3d" };
const OTHERS = { light: ["#009e73", "#cc79a7", "#6b4fa0", "#b07d00", "#3a9bd1"], dark: ["#2fcf9f", "#e79ac5", "#b79cf0", "#f0c040", "#8fc7ff"] };

// The color of sign n. The blank is 0.
const paintOf = (layer, k, n, theme, look) => n === 0 ? look.small : n === 1 ? colorOf(layer, layer.style.color ? k : 0, theme) : OTHERS[theme][(n - 2) % 5];

// What the legend says about it: [name, color] for each.
export const tapeKey = (layer, k, theme, look) =>
  [...layer.signs.slice(0, 12).map((sign, n) => [n ? sign : `${sign} (blank)`, paintOf(layer, k, n, theme, look)]), ["head", HEAD[theme]]];

// X and Y turn what Python sent into pixels. wide and high are the size of a cell.
export function drawTape(c, layer, k, part, X, Y, wide, high, width, height, settings, look, font, outlined) {
  const { theme } = settings, head = HEAD[theme], paper = settings.background || look.paper, size = settings.text_size;
  const { cells, rows, every } = part;
  if (part.size) { wide *= part.size[0]; high *= part.size[1]; }       // of one step, all cells that should be there fit in the view
  const half = high * every / 2, least = Math.min(wide, high), large = least >= 13;
  const colors = layer.signs.map((_, n) => paintOf(layer, k, n, theme, look));
  const [left, right] = [X(part.area[0][0]), X(part.area[1][0])], [top, bottom] = [Y(part.area[0][1]), Y(part.area[1][1])];
  // Edges are at whole pixels, so that neighbors meet without a blurred line.
  const box = (x0, x1, y0, y1) => {
    const [a, d, b, e] = [x0, x1, y0, y1].map(v => Math.round(v + 0.003));       // so that x.5 always goes the same way
    c.fillRect(a, b, Math.max(1, d - a), Math.max(1, e - b));
  };
  const seen = y => y > -high * every && y < height + high * every;
  c.fillStyle = colors[0];
  box(left, right, top, bottom);
  for (let i = 0; i < cells.length; i += 4) {
    const y = Y(cells[i + 2]);
    if (!seen(y)) continue;
    c.fillStyle = colors[cells[i + 3]];
    box(X(cells[i]), X(cells[i + 1]), y - high / 2, y - high / 2 + 2 * half);
  }
  if (least >= 7) {                           // lines between the cells
    c.beginPath();
    const from = Math.max(top, -high), to = Math.min(bottom, height + high);
    const start = (edge, size) => edge + Math.max(0, Math.floor(-edge / size) - 1) * size;      // the first one in sight
    for (let x = start(left, wide); x < Math.min(right, width) + wide / 2; x += wide) { c.moveTo(Math.round(x), from); c.lineTo(Math.round(x), to); }
    for (let y = start(top, high); y < Math.min(bottom, height) + high / 2; y += high) if (seen(y)) { c.moveTo(left, Math.round(y)); c.lineTo(right, Math.round(y)); }
    c.lineCap = "butt"; c.lineWidth = 1; c.strokeStyle = theme === "dark" ? look.grid : "#c3cbd6"; c.stroke();
  }
  if (large) drawSigns(c, layer, part, X, Y, wide, high, left, right, seen, look, font);
  for (const [x, y] of rows) {
    const px = X(x), py = Y(y);
    if (!seen(py)) continue;
    c.fillStyle = c.strokeStyle = head;
    if (large) {
      c.lineWidth = Math.max(2, Math.min(5, least * 0.12)); c.lineJoin = "round";
      c.strokeRect(Math.round(px - wide / 2), Math.round(py - high / 2), Math.round(wide), Math.round(high));
    } else {                                  // a mark that can still be seen if the cells are tiny
      const w = Math.max(1, wide * (least < 6 ? 0.5 : 0.28)), h = least < 6 ? high / 2 : high * 0.28;
      box(px - w, px + w, py - h, least < 6 ? py - h + 2 * half : py + h);
    }
  }
  if (part.one) drawOne(c, part.one, rows[0], X, Y, high, size, head, paper, look, font, outlined);
  else drawNumbers(c, rows, part, Y, left, right, top, bottom, high, width, height, size, head, paper, look, font, outlined);
}

function drawSigns(c, layer, part, X, Y, wide, high, left, right, seen, look, font) {
  const names = layer.signs, many = Math.round((right - left) / wide), at = new Map();
  for (let i = 0; i < part.cells.length; i += 4) {
    const y = part.cells[i + 2];
    if (!at.has(y)) at.set(y, []);
    at.get(y).push([Math.round((X(part.cells[i]) - left) / wide), Math.round((X(part.cells[i + 1]) - left) / wide), part.cells[i + 3]]);
  }
  const big = Math.min(high * 0.62, wide * 0.8);
  c.font = `${big}px ${font}`;
  const fonts = names.map(name => `${Math.min(big, big * wide * 0.86 / Math.max(1, c.measureText(name).width))}px ${font}`);
  c.textAlign = "center"; c.textBaseline = "middle";
  for (const [, y] of part.rows) {
    const py = Y(y), signs = new Array(many).fill(0);
    if (!seen(py)) continue;
    for (const [a, b, sign] of at.get(Math.fround(y)) || []) signs.fill(sign, a, b);
    signs.forEach((sign, n) => {
      if (!sign && names[0] === "_") return;  // an empty cell looks empty
      c.font = fonts[sign];
      c.fillStyle = sign ? look.paper : look.soft;
      c.fillText(names[sign], left + (n + 0.5) * wide, py + high * 0.03);
    });
  }
}

// The steps and the states beside the rows, and how it ends.
function drawNumbers(c, rows, part, Y, left, right, top, bottom, high, width, height, size, head, paper, look, font, outlined) {
  const small = Math.min(size, Math.max(9, high * 0.75)), named = high >= 12;
  c.font = `600 ${small}px ${font}`;
  const wide = named ? Math.max(...rows.map(([, , state]) => c.measureText(state).width), 0) : 0;
  const last = rows.length ? rows[rows.length - 1][3] : 0, long = Math.max(c.measureText(String(last)).width, 26);
  const beside = named ? Math.max(wide, small * 2.5) + 12 : 0;
  const edge = Math.max(left - 10, beside + long + 8), aside = edge - beside;      // in sight, also if the tape starts further left
  if (edge > left - 10) {                     // over the cells, so that the numbers can be read
    c.globalAlpha *= 0.85; c.fillStyle = paper;
    c.fillRect(0, 0, edge + 6, height);
    c.globalAlpha /= 0.85;
  }
  let apart = 1;                              // 1, 2, 5, 10, ... steps, so that the numbers have room
  for (let k = 0; apart * high < (named ? small : 28); k++) apart = [1, 2, 5][k % 3] * 10 ** Math.floor(k / 3);
  if (named) {
    c.font = `600 ${small}px ${font}`;
    for (const [, y, state] of rows) if (Y(y) > -size && Y(y) < height + size) outlined(c, state, edge, Y(y), "right", "middle", head, paper);
  }
  c.font = `${small}px ${font}`;
  for (let step = Math.max(0, Math.ceil((-size - top) / high / apart)) * apart; step <= last; step += apart) {
    const y = top + (step + 0.5) * high;
    if (y > height + size) break;
    outlined(c, String(step), aside, y, "right", "middle", look.soft, paper);
  }
  c.font = `${size * 0.85}px ${font}`;
  outlined(c, "step", aside, top - 6, "right", "bottom", look.soft, paper);
  if (named) outlined(c, "state", edge, top - 6, "right", "bottom", look.soft, paper);
  c.font = `${size}px ${font}`;
  if (part.end) outlined(c, part.end, (Math.max(left, 0) + Math.min(right, width)) / 2, bottom + 8, "center", "top", look.ink, paper);
}

// A name in a box with round ends.
function pill(c, text, x, y, size, fill, edge, ink, ring, font) {
  c.font = `600 ${size}px ${font}`;
  const reach = Math.max(0.01, c.measureText(text).width / 2 - size * 0.35);
  c.lineCap = "round";
  for (const [width, color] of [...ring ? [[size * 2.7, edge], [size * 2.7 - 3, ring]] : [], [size * 2.1, edge], [size * 2.1 - 3, fill]]) {
    c.beginPath(); c.moveTo(x - reach, y); c.lineTo(x + reach, y);
    c.lineWidth = width; c.strokeStyle = color; c.stroke();
  }
  c.textAlign = "center"; c.textBaseline = "middle"; c.fillStyle = ink;
  c.fillText(text, x, y + size * 0.05);
}

// One step: the state above the head, the rule in words, and the states with arrows.
function drawOne(c, one, [x, y, state], X, Y, high, size, head, paper, look, font, outlined) {
  const px = X(x), up = Y(y) - high / 2, big = Math.max(size, Math.min(high * 0.42, size * 1.7));
  c.fillStyle = head;
  c.beginPath(); c.moveTo(px, up - 5); c.lineTo(px - big * 0.55, up - 5 - big * 0.8); c.lineTo(px + big * 0.55, up - 5 - big * 0.8); c.closePath(); c.fill();
  pill(c, state, px, up - 5 - big * 1.75, big, head, head, look.paper, null, font);
  const [tx, ty] = [X(one.place[0]), Y(one.place[1])];
  c.font = `${size}px ${font}`;
  outlined(c, one.text[0], tx, ty, "center", "top", look.soft, paper);
  c.font = `${size * 1.25}px ${font}`;
  outlined(c, one.text[1], tx, ty + size * 1.5, "center", "top", look.ink, paper);
  if (!one.states) return;
  const trace = line => { c.beginPath(); line.forEach(([a, b], i) => i ? c.lineTo(X(a), Y(b)) : c.moveTo(X(a), Y(b))); c.stroke(); };
  const order = [...one.edges].sort((a, b) => a[4] - b[4]);      // the one that comes next is on top
  c.lineCap = c.lineJoin = "round";
  for (const [line, tip, , , on] of order) {
    c.strokeStyle = on ? head : look.soft; c.lineWidth = on ? 3.5 : 1.5;
    trace(line); trace(tip);
  }
  for (const [, , words, [a, b], on] of order) {
    c.font = `${on ? "600 " : ""}${size}px ${font}`;
    outlined(c, words, X(a), Y(b), "center", "middle", on ? head : look.ink, paper);
  }
  for (const [a, b, name, on, ends] of one.states) pill(c, name, X(a), Y(b), size * 1.15, on ? head : paper, on ? head : look.soft, on ? look.paper : look.ink, ends && paper, font);
}
