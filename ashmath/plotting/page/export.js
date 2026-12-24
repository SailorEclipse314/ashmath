// Saving pictures and videos: SVG, GIF and WebM.

// ---- SVG: takes the same drawing commands as a canvas and writes them down ----

const short = v => String(Math.round(v * 100) / 100);
const escape = text => String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const STATE = ["fillStyle", "strokeStyle", "globalAlpha", "lineWidth", "lineCap", "lineJoin", "font", "textAlign", "textBaseline", "imageSmoothingEnabled", "dash"];

export class SvgPicture {
  constructor(width, height) {
    Object.assign(this, { width, height, out: [], defs: [], path: [], kept: [], fillStyle: "#000", strokeStyle: "#000", globalAlpha: 1,
      lineWidth: 1, lineCap: "butt", lineJoin: "miter", font: "10px sans-serif", textAlign: "left", textBaseline: "alphabetic", imageSmoothingEnabled: true, dash: [] });
    this.ruler = document.createElement("canvas").getContext("2d");
  }
  setTransform() {}
  save() { this.kept.push(STATE.map(name => this[name])); }
  restore() { this.kept.pop()?.forEach((v, i) => { this[STATE[i]] = v; }); }
  setLineDash(dash) { this.dash = dash; }
  beginPath() { this.path = []; }
  moveTo(x, y) { this.path.push(`M${short(x)} ${short(y)}`); }
  lineTo(x, y) { this.path.push(`L${short(x)} ${short(y)}`); }
  closePath() { this.path.push("Z"); }
  rect(x, y, w, h) { this.path.push(`M${short(x)} ${short(y)}h${short(w)}v${short(h)}h${short(-w)}Z`); }
  arc(x, y, r) { this.ellipse(x, y, r, r); }          // plots only use whole ones
  ellipse(x, y, a, b) {
    const half = `a${short(a)} ${short(b)} 0 1 0 `;
    this.path.push(`M${short(x + a)} ${short(y)}${half}${short(-2 * a)} 0${half}${short(2 * a)} 0Z`);
  }
  paint(style, what) {
    if (typeof style === "object") {
      this.defs.push(`<linearGradient id="g${this.defs.length}" gradientUnits="userSpaceOnUse" x1="${short(style.x0)}" y1="${short(style.y0)}" x2="${short(style.x1)}" y2="${short(style.y1)}">${style.stops.map(([at, color]) => `<stop offset="${at}" stop-color="${escape(color)}"/>`).join("")}</linearGradient>`);
      style = `url(#g${this.defs.length - 1})`;
    }
    return `${what}="${escape(style)}"${this.globalAlpha < 1 ? ` ${what}-opacity="${short(this.globalAlpha)}"` : ""}`;
  }
  pen() {
    return `${this.paint(this.strokeStyle, "stroke")} stroke-width="${short(this.lineWidth)}" stroke-linecap="${this.lineCap}" stroke-linejoin="${this.lineJoin}"` +
      (this.dash.length ? ` stroke-dasharray="${this.dash.map(short).join(" ")}"` : "");
  }
  stroke() { if (this.path.length) this.out.push(`<path d="${this.path.join("")}" fill="none" ${this.pen()}/>`); }
  fill() { if (this.path.length) this.out.push(`<path d="${this.path.join("")}" ${this.paint(this.fillStyle, "fill")}/>`); }
  box(x, y, w, h) { return `<rect x="${short(x)}" y="${short(y)}" width="${short(w)}" height="${short(h)}"`; }
  fillRect(...at) { this.out.push(`${this.box(...at)} ${this.paint(this.fillStyle, "fill")}/>`); }
  strokeRect(...at) { this.out.push(`${this.box(...at)} fill="none" ${this.pen()}/>`); }
  measureText(text) { this.ruler.font = this.font; return this.ruler.measureText(text); }
  words(text, x, y, how) {
    const [, slant, bold, size] = /^(italic )?(?:(\d+) )?([\d.]+)px/.exec(this.font);
    const down = { top: 0.8, middle: 0.35, bottom: -0.2 }[this.textBaseline] || 0;
    const anchor = { center: "middle", right: "end" }[this.textAlign] || "start";
    this.out.push(`<text x="${short(x)}" y="${short(y + down * size)}" font-family="system-ui, sans-serif" font-size="${size}" text-anchor="${anchor}"` +
      `${slant ? ' font-style="italic"' : ""}${bold ? ` font-weight="${bold}"` : ""} ${how}>${escape(text)}</text>`);
  }
  strokeText(text, x, y) { this.words(text, x, y, `fill="none" ${this.pen()}`); }
  fillText(text, x, y) { this.words(text, x, y, this.paint(this.fillStyle, "fill")); }
  createLinearGradient(x0, y0, x1, y1) {
    const stops = [];
    return { x0, y0, x1, y1, stops, addColorStop: (at, color) => stops.push([at, color]) };
  }
  drawImage(canvas, x, y, w, h) {
    this.out.push(`<image x="${short(x)}" y="${short(y)}" width="${short(w)}" height="${short(h)}" preserveAspectRatio="none" href="${canvas.toDataURL("image/png")}"` +
      `${this.globalAlpha < 1 ? ` opacity="${short(this.globalAlpha)}"` : ""}${this.imageSmoothingEnabled ? "" : ' style="image-rendering: pixelated"'}/>`);
  }
  text() {
    return `<svg xmlns="http://www.w3.org/2000/svg" width="${this.width}" height="${this.height}" viewBox="0 0 ${this.width} ${this.height}">\n` +
      `${this.defs.length ? `<defs>${this.defs.join("")}</defs>\n` : ""}${this.out.join("\n")}\n</svg>\n`;
  }
}

// ---- GIF ----

// At most 255 colours that fit these pixels, by halving the box of colours with the widest spread.
// Returns them, and which one is for each colour with 5 bits of red, green and blue.
function palette(pixels) {
  const count = new Uint32Array(32768);
  for (let i = 0; i < pixels.length; i += 4) count[(pixels[i] >> 3) << 10 | (pixels[i + 1] >> 3) << 5 | pixels[i + 2] >> 3]++;
  const all = [];
  for (let c = 0; c < 32768; c++) if (count[c]) all.push(c);
  const part = (c, d) => c >> (10 - 5 * d) & 31;
  const box = colors => {
    let wide = -1, along = 0;
    for (let d = 0; d < 3; d++) {
      let low = 31, high = 0;
      for (const c of colors) { const v = part(c, d); if (v < low) low = v; if (v > high) high = v; }
      if (high - low > wide) { wide = high - low; along = d; }
    }
    let total = 0;
    for (const c of colors) total += count[c];
    return { colors, wide, along, total };
  };
  const boxes = [box(all)];
  while (boxes.length < 255) {
    let k = -1, most = 0;
    boxes.forEach((b, i) => { const worth = b.wide * Math.sqrt(b.total); if (b.wide > 0 && worth > most) { most = worth; k = i; } });
    if (k < 0) break;
    const { colors, along, total } = boxes[k];
    colors.sort((a, b) => part(a, along) - part(b, along));
    let sum = 0, cut = 1;
    for (let i = 0; i < colors.length - 1; i++) { sum += count[colors[i]]; cut = i + 1; if (sum >= total / 2) break; }
    boxes.splice(k, 1, box(colors.slice(0, cut)), box(colors.slice(cut)));
  }
  const table = new Uint8Array(768), which = new Uint8Array(32768);
  boxes.forEach(({ colors, total }, k) => {
    for (let d = 0; d < 3; d++) {
      let sum = 0;
      for (const c of colors) sum += (part(c, d) * 255 / 31) * count[c];
      table[3 * k + d] = Math.round(sum / total);
    }
    for (const c of colors) which[c] = k;
  });
  return { table, which };
}

// The numbers from 0 to 255 in the way that GIF packs them (LZW).
function pack(numbers) {
  const out = [];
  let bits = 0, held = 0, size = 9, next = 258, block = [];
  const byte = v => { block.push(v); if (block.length === 255) { out.push(255, ...block); block = []; } };
  const put = code => {
    held |= code << bits;
    bits += size;
    while (bits >= 8) { byte(held & 255); held >>>= 8; bits -= 8; }
  };
  const keys = new Int32Array(1 << 14), codes = new Uint16Array(1 << 14);
  const clear = () => { keys.fill(-1); next = 258; size = 9; };
  clear();
  put(256);
  let before = numbers[0];
  for (let i = 1; i < numbers.length; i++) {
    const v = numbers[i], key = before << 8 | v;
    let spot = (key * 40503 >>> 4) & 16383;
    while (keys[spot] !== -1 && keys[spot] !== key) spot = spot + 1 & 16383;
    if (keys[spot] === key) { before = codes[spot]; continue; }
    put(before);
    if (next < 4096) {
      keys[spot] = key;
      codes[spot] = next++;
      if (next - 1 === 1 << size && size < 12) size++;
    } else { put(256); clear(); }
    before = v;
  }
  put(before);
  put(257);
  if (bits) byte(held & 255);
  if (block.length) out.push(block.length, ...block);
  out.push(0);
  return new Uint8Array(out);
}

export class Gif {
  constructor(width, height, perSecond) {
    Object.assign(this, { width, height, last: null });
    this.delay = Math.round(100 / perSecond);
    const two = v => [v & 255, v >> 8];
    this.two = two;
    this.parts = [new Uint8Array([..."GIF89a"].map(c => c.charCodeAt(0)).concat(two(width), two(height), [0x70, 0, 0],
      [0x21, 0xff, 11], [..."NETSCAPE2.0"].map(c => c.charCodeAt(0)), [3, 1, 0, 0, 0]))];
  }
  add(canvas) {
    const { width, height, two } = this, pixels = canvas.getContext("2d").getImageData(0, 0, width, height).data;
    const { table, which } = palette(pixels), numbers = new Uint8Array(width * height);
    const now = new Uint32Array(pixels.buffer), last = this.last;
    // What stays the same is see-through, which takes little room.
    for (let i = 0, j = 0; i < numbers.length; i++, j += 4)
      numbers[i] = last && now[i] === last[i] ? 255 : which[(pixels[j] >> 3) << 10 | (pixels[j + 1] >> 3) << 5 | pixels[j + 2] >> 3];
    this.last = now;
    this.parts.push(new Uint8Array([0x21, 0xf9, 4, 0x05, ...two(this.delay), 255, 0, 0x2c, 0, 0, 0, 0, ...two(width), ...two(height), 0x87]), table, new Uint8Array([8]), pack(numbers));
  }
  async finish() { return new Blob([...this.parts, new Uint8Array([0x3b])], { type: "image/gif" }); }
}

// ---- WebM: the browser packs the pictures, and this puts them in a file ----

export class Video {
  static async possible(width, height) {
    if (!window.VideoEncoder) return null;
    for (const codec of ["vp09.00.41.08", "vp8"]) {
      const config = { codec, width, height, bitrate: Math.max(2e6, width * height * 6), framerate: 30 };
      try { if ((await VideoEncoder.isConfigSupported(config)).supported) return config; } catch { /* the next one */ }
    }
    return null;
  }
  constructor(config, perSecond) {
    Object.assign(this, { config, perSecond, chunks: [], count: 0, problem: null });
    this.encoder = new VideoEncoder({
      output: chunk => { const bytes = new Uint8Array(chunk.byteLength); chunk.copyTo(bytes); this.chunks.push({ bytes, time: Math.round(chunk.timestamp / 1000), key: chunk.type === "key" }); },
      error: problem => { this.problem = problem; },
    });
    this.encoder.configure(config);
  }
  add(canvas) {
    if (this.problem) throw this.problem;
    const frame = new VideoFrame(canvas, { timestamp: Math.round(this.count * 1e6 / this.perSecond), duration: Math.round(1e6 / this.perSecond) });
    this.encoder.encode(frame, { keyFrame: this.count % (2 * this.perSecond) === 0 });
    frame.close();
    this.count++;
  }
  async finish() {
    await this.encoder.flush();
    this.encoder.close();
    if (this.problem) throw this.problem;
    const { width, height, codec } = this.config;
    // Each piece of the file is its name, its length and what is in it.
    const number = v => { const bytes = []; do { bytes.unshift(v % 256); v = Math.floor(v / 256); } while (v); return new Uint8Array(bytes); };
    const words = text => new TextEncoder().encode(text);
    const real = v => { const bytes = new DataView(new ArrayBuffer(8)); bytes.setFloat64(0, v); return new Uint8Array(bytes.buffer); };
    const piece = (name, ...inside) => {
      const size = inside.reduce((sum, b) => sum + b.length, 0), all = new Uint8Array(number(name).length + 8 + size);
      let at = 0;
      const put = bytes => { all.set(bytes, at); at += bytes.length; };
      put(number(name));
      put([1, 0, 0, size / 2 ** 32 & 255, size >>> 24, size >>> 16 & 255, size >>> 8 & 255, size & 255]);
      inside.forEach(put);
      return all;
    };
    const head = piece(0x1a45dfa3, piece(0x4286, number(1)), piece(0x42f7, number(1)), piece(0x42f2, number(4)), piece(0x42f3, number(8)),
      piece(0x4282, words("webm")), piece(0x4287, number(2)), piece(0x4285, number(2)));
    const info = piece(0x1549a966, piece(0x2ad7b1, number(1000000)), piece(0x4489, real(this.count * 1000 / this.perSecond)),
      piece(0x4d80, words("ashmath")), piece(0x5741, words("ashmath")));
    const tracks = piece(0x1654ae6b, piece(0xae, piece(0xd7, number(1)), piece(0x73c5, number(1)), piece(0x83, number(1)),
      piece(0x86, words(codec === "vp8" ? "V_VP8" : "V_VP9")), piece(0xe0, piece(0xb0, number(width)), piece(0xba, number(height)))));
    const clusters = [];
    let some = [], start = 0;
    const close = () => { if (some.length) clusters.push(piece(0x1f43b675, piece(0xe7, number(start)), ...some)); some = []; };
    for (const { bytes, time, key } of this.chunks) {
      if (key) { close(); start = time; }
      const block = new Uint8Array(4 + bytes.length), past = time - start;
      block.set([0x81, past >> 8, past & 255, key ? 0x80 : 0]);
      block.set(bytes, 4);
      some.push(piece(0xa3, block));
    }
    close();
    return new Blob([head, piece(0x18538067, info, tracks, ...clusters)], { type: "video/webm" });
  }
}
