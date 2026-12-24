// Round numbers for the axes, and how to write them.

export function ticks([low, high], pixels, room = 90) {
  const wanted = (high - low) / Math.max(pixels / room, 1);
  const power = Math.floor(Math.log10(wanted));
  let part = wanted / 10 ** power;
  part = part <= 1 ? 1 : part <= 2 ? 2 : part <= 5 ? 5 : 10;
  // Counting in whole steps keeps 0.1 + 0.2 from showing up as 0.30000000000000004.
  const digits = part === 10 ? power + 1 : power, first = part === 10 ? 1 : part;
  const size = first * 10 ** digits;
  const values = [];
  for (let k = Math.ceil(low / size - 1e-9); k * size <= high + size * 1e-9 && values.length < 500; k++)
    values.push(k * size);
  return { values, size, digits, small: size / (first === 2 ? 4 : 5) };
}

// The marks for axis d of a plot: round numbers, multiples of pi, or where an axis with a function
// has its round numbers.
export function marksOf(plot, d, range, pixels, room = 90) {
  const { settings } = plot, places = settings.true_numbers && plot.ticks?.[d];
  if (places) {
    const apart = room * 0.55 * (range[1] - range[0]) / Math.max(pixels, 1), values = [], texts = new Map();
    // 1, 10 and 100 have the first choice of a place, then 5 and 50, 2 and 20, and then the rest.
    const rank = v => { const first = v ? Math.abs(v).toExponential().split("e")[0] : "1"; return { 1: 0, 5: 1, 2: 2 }[first] ?? 2 + first.length; };
    for (const [place, number] of [...places].sort((a, b) => rank(a[1]) - rank(b[1]))) {
      if (place < range[0] || place > range[1] || values.some(v => Math.abs(place - v) < apart)) continue;
      values.push(place);
      texts.set(place, plain(number));
    }
    return { values, size: 0, digits: 0, small: Infinity, texts };
  }
  if (settings[`${"xyz"[d]}_ticks`] !== "pi") return ticks(range, pixels, room);
  const wanted = (range[1] - range[0]) / Math.PI / Math.max(pixels / room, 1);
  let top = 1, below = 1;                   // the step is top/below times pi
  if (wanted > 1) top = ticks([0, wanted * 1.000001], 1, 1).size;
  else {
    below = [12, 6, 4, 2, 1].find(v => 1 / v >= wanted);
    if (wanted < 1 / 12) below = 12 * 2 ** Math.floor(Math.log2(1 / 12 / wanted));
  }
  const size = top / below * Math.PI, values = [], texts = new Map();
  for (let k = Math.ceil(range[0] / size - 1e-9); k * size <= range[1] + size * 1e-9 && values.length < 500; k++) {
    values.push(k * size);
    texts.set(k * size, timesPi(k * top, below));
  }
  return { values, size, digits: Math.floor(Math.log10(size)), small: size / (below === 4 || below === 1 ? 4 : 3), texts };
}

const plain = v => (Math.abs(v) >= 1e6 || (v && Math.abs(v) < 1e-4) ? v.toExponential().replace("e+", "e") : String(v)).replaceAll("-", "\u2212");

function timesPi(top, below) {
  if (!top) return "0";
  const common = (a, b) => b ? common(b, a % b) : a, by = common(Math.abs(top), below);
  const a = Math.abs(top) / by, b = below / by;
  return `${top < 0 ? "\u2212" : ""}${a === 1 ? "" : a}\u03c0${b === 1 ? "" : `/${b}`}`;
}

// The name of axis d. With the numbers themselves along it, log(x) is just x.
export function nameOf({ settings, scales }, d) {
  const name = settings[`${"xyz"[d]}_label`], scale = scales[d];
  return settings.true_numbers && scale?.plain !== undefined && name === scale.name ? scale.plain : name;
}

export function write(value, { size, digits, texts }) {
  if (texts?.has(value)) return texts.get(value);
  if (Math.abs(value) < size / 1000) return "0";
  const top = Math.floor(Math.log10(Math.abs(value)) + 1e-9);
  if (top >= 6 || top <= -5) {
    const text = value.toExponential(Math.max(0, Math.min(15, top - digits)));
    const [front, power] = text.split("e");
    return `${front}e${Number(power)}`.replace("-", "\u2212").replace("e-", "e\u2212");
  }
  return value.toFixed(Math.max(0, Math.min(20, -digits))).replace("-", "\u2212");
}
