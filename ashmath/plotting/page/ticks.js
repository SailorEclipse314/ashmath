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

export function write(value, { size, digits }) {
  if (Math.abs(value) < size / 1000) return "0";
  const top = Math.floor(Math.log10(Math.abs(value)) + 1e-9);
  if (top >= 6 || top <= -5) {
    const text = value.toExponential(Math.max(0, Math.min(15, top - digits)));
    const [front, power] = text.split("e");
    return `${front}e${Number(power)}`.replace("-", "\u2212").replace("e-", "e\u2212");
  }
  return value.toFixed(Math.max(0, Math.min(20, -digits))).replace("-", "\u2212");
}
