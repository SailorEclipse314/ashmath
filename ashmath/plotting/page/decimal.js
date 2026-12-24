// Numbers with more digits than floats have, as text, for views that are very small.

// [a whole number, how many of its digits are after the point]
function read(text) {
  const [front, power] = String(text).toLowerCase().split("e"), [whole, part = ""] = front.split(".");
  const places = part.length - Number(power || 0), digits = BigInt(whole + part);
  return places >= 0 ? [digits, places] : [digits * 10n ** BigInt(-places), 0];
}

function show([digits, places]) {
  const minus = digits < 0n, text = String(minus ? -digits : digits).padStart(places + 1, "0");
  const part = places ? text.slice(-places).replace(/0+$/, "") : "";
  return (minus ? "-" : "") + text.slice(0, text.length - places) + (part && "." + part);
}

// a + b as text, both text or numbers.
export function add(a, b) {
  const [p, i] = read(a), [q, j] = read(b), places = Math.max(i, j);
  return show([p * 10n ** BigInt(places - i) + q * 10n ** BigInt(places - j), places]);
}

// v rounded to a multiple of 10**power, as text.
export function round(v, power) {
  const [digits, places] = read(v), drop = places + power;
  if (drop <= 0) return show([digits, places]);
  const one = 10n ** BigInt(drop), half = digits < 0n ? -one / 2n : one / 2n;
  const kept = (digits + half) / one;
  return show(power > 0 ? [kept * 10n ** BigInt(power), 0] : [kept, -power]);
}
