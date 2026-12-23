// Drawing 3D plots with WebGL2. The box around the plot is where each coordinate, scaled
// to go from -1 to 1 over its range, is multiplied by how long the box is that way.

import { colorOf, rgb, themes } from "./colors.js";
import { drawWords, FONT, outlined } from "./flat.js";
import { ticks, write } from "./ticks.js";

const SURFACE = [`#version 300 es
  layout(location = 0) in vec3 place;
  layout(location = 1) in vec3 normal;
  uniform mat4 camera;
  uniform vec3 stretch, shift, sides;
  out vec3 inside, across, spot;
  void main() {
    inside = place * stretch + shift;
    spot = inside * sides;
    across = normal / (stretch * sides);
    gl_Position = camera * vec4(spot, 1.0);
  }`, `#version 300 es
  precision highp float;
  in vec3 inside, across, spot;
  uniform vec3 color, eye, paper;
  uniform bool useMap, light, isLine;
  uniform float opacity;
  uniform sampler2D map;
  out vec4 result;
  void main() {
    if (any(greaterThan(abs(inside), vec3(1.0001)))) discard;
    vec3 c = useMap ? texture(map, vec2(inside.z * 0.498 + 0.5, 0.5)).rgb : color;
    if (light) {
      vec3 n = normalize(across), look = normalize(eye - spot);
      if (dot(n, look) < 0.0) n = -n;
      vec3 lamp = normalize(look + vec3(0.25, -0.15, 0.9));
      float shine = pow(max(dot(n, normalize(lamp + look)), 0.0), 40.0);
      c = c * (0.5 + 0.55 * max(dot(n, lamp), 0.0)) + 0.14 * shine;
    }
    if (isLine) c = mix(c, dot(c, vec3(0.3, 0.6, 0.1)) > 0.45 ? vec3(0.0) : vec3(1.0), 0.35);
    result = vec4(c, 1.0) * opacity;
  }`];

// Each piece of a line is a rectangle that faces the viewer, with round ends.
const LINE = [`#version 300 es
  layout(location = 0) in vec3 start;
  layout(location = 1) in vec3 end;
  layout(location = 2) in float along;
  uniform mat4 camera;
  uniform vec3 sides;
  uniform vec2 size;
  uniform float width, lift;
  out vec2 spot;
  flat out vec2 from, to;
  flat out float before;
  void main() {
    vec4 a = camera * vec4(start * sides, 1.0), b = camera * vec4(end * sides, 1.0);
    from = (a.xy / a.w * 0.5 + 0.5) * size;
    to = (b.xy / b.w * 0.5 + 0.5) * size;
    before = along;
    vec2 way = to - from;
    way = length(way) > 1e-4 ? normalize(way) : vec2(1.0, 0.0);
    vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0;
    float reach = width * 0.5 + 1.0;
    spot = (corner.x < 0.0 ? from : to) + way * corner.x * reach + vec2(-way.y, way.x) * corner.y * reach;
    vec4 p = corner.x < 0.0 ? a : b;
    gl_Position = vec4((spot / size * 2.0 - 1.0) * p.w, p.z - lift * p.w, p.w);
  }`, `#version 300 es
  precision highp float;
  in vec2 spot;
  flat in vec2 from, to;
  flat in float before;
  uniform vec4 color;
  uniform float width, on, off;
  uniform bool edge;
  out vec4 result;
  void main() {
    vec2 way = to - from;
    float size = length(way), part = clamp(dot(spot - from, way) / max(size * size, 1e-8), 0.0, 1.0);
    if (off > 0.0 && mod(before + part * size, on + off) > on) discard;
    float far = distance(spot, from + way * part);
    float cover = clamp(width * 0.5 + 0.5 - far, 0.0, 1.0);
    if (cover <= 0.0 || edge != (cover < 1.0)) discard;
    result = vec4(color.rgb, 1.0) * color.a * cover;
  }`];

const DOT = [`#version 300 es
  layout(location = 0) in vec3 place;
  uniform mat4 camera;
  uniform vec3 stretch, shift, sides;
  uniform float width;
  void main() {
    vec3 inside = place * stretch + shift;
    gl_Position = camera * vec4(inside * sides, 1.0);
    if (any(greaterThan(abs(inside), vec3(1.0001)))) gl_Position = vec4(0.0, 0.0, 9.0, 1.0);
    gl_PointSize = width + 1.0;
  }`, `#version 300 es
  precision highp float;
  uniform vec4 color;
  uniform float width;
  uniform int shape;
  out vec4 result;
  void main() {
    vec2 p = (gl_PointCoord - 0.5) * (width + 1.0);
    float r = width * 0.5;
    float far = shape == 0 ? length(p) - r : max(abs(p.x), abs(p.y)) - r;
    if (shape == 2) far = max(far, (abs(abs(p.x) - abs(p.y)) - max(1.5, width * 0.2)) * 0.707);
    float cover = clamp(0.5 - far, 0.0, 1.0);
    if (cover <= 0.0) discard;
    float edge = shape == 0 ? 1.0 - 0.35 * smoothstep(0.5, 1.0, length(p) / r) : 1.0;
    result = vec4(color.rgb * edge, 1.0) * color.a * cover;
  }`];

export class Space {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = this.gl = canvas.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: true });
    if (!gl) throw new Error("this browser can't draw 3D plots, because WebGL2 is switched off or missing");
    this.programs = Object.fromEntries(Object.entries({ surface: SURFACE, line: LINE, dot: DOT })
      .map(([name, sources]) => [name, this.program(sources)]));
    this.scratch = this.lineShape();
    this.shapes = [];
    this.maps = {};
  }

  program(sources) {
    const gl = this.gl, made = gl.createProgram();
    [gl.VERTEX_SHADER, gl.FRAGMENT_SHADER].forEach((kind, i) => {
      const shader = gl.createShader(kind);
      gl.shaderSource(shader, sources[i]);
      gl.compileShader(shader);
      gl.attachShader(made, shader);
    });
    gl.linkProgram(made);
    if (!gl.getProgramParameter(made, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(made));
    const places = {};
    for (let i = 0; i < gl.getProgramParameter(made, gl.ACTIVE_UNIFORMS); i++) {
      const { name } = gl.getActiveUniform(made, i);
      places[name] = gl.getUniformLocation(made, name);
    }
    return { made, places };
  }

  lineShape() {
    const gl = this.gl, array = gl.createVertexArray(), buffer = gl.createBuffer();
    gl.bindVertexArray(array);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    [[0, 3, 0], [1, 3, 12], [2, 1, 24]].forEach(([place, count, start]) => {
      gl.enableVertexAttribArray(place);
      gl.vertexAttribPointer(place, count, gl.FLOAT, false, 28, start);
      gl.vertexAttribDivisor(place, 1);
    });
    gl.bindVertexArray(null);
    return { array, buffers: [buffer], count: 0 };
  }

  // New points for layer k.
  load(k, kind, part) {
    const gl = this.gl, old = this.shapes[k];
    if (old) { gl.deleteVertexArray(old.array); old.buffers.forEach(b => gl.deleteBuffer(b)); if (old.line) this.drop(old.line); }
    this.shapes[k] = null;
    if (!part || part.problem) return;
    const buffer = (target, data) => {
      const made = gl.createBuffer();
      gl.bindBuffer(target, made);
      gl.bufferData(target, data, gl.STATIC_DRAW);
      return made;
    };
    if (part.points) {
      const array = gl.createVertexArray();
      gl.bindVertexArray(array);
      const buffers = [buffer(gl.ARRAY_BUFFER, part.points)];
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
      gl.bindVertexArray(null);
      this.shapes[k] = { array, buffers, line: this.lineShape(), points: part.points };
    } else {
      const array = gl.createVertexArray();
      gl.bindVertexArray(array);
      const buffers = [buffer(gl.ARRAY_BUFFER, part.vertices), buffer(gl.ELEMENT_ARRAY_BUFFER, part.corners)];
      [0, 1].forEach(i => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 24, 12 * i); });
      gl.bindVertexArray(null);
      const lines = buffer(gl.ELEMENT_ARRAY_BUFFER, part.lines);
      this.shapes[k] = { array, buffers: [...buffers, lines], corners: buffers[1], lines, count: part.corners.length, lineCount: part.lines.length };
    }
  }

  drop(shape) { this.gl.deleteVertexArray(shape.array); shape.buffers.forEach(b => this.gl.deleteBuffer(b)); }

  mapTexture(name, bytes) {
    const gl = this.gl;
    if (!this.maps[name]) {
      this.maps[name] = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.maps[name]);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
      for (const [what, value] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
        [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, what, value);
    }
    return this.maps[name];
  }

  use(name, values) {
    const gl = this.gl, { made, places } = this.programs[name];
    gl.useProgram(made);
    for (const [key, v] of Object.entries(values)) {
      if (!(key in places)) continue;
      if (typeof v === "boolean" || key === "shape" || key === "map") gl.uniform1i(places[key], v);
      else if (typeof v === "number") gl.uniform1f(places[key], v);
      else if (v.length === 16) gl.uniformMatrix4fv(places[key], false, v);
      else gl[`uniform${v.length}fv`](places[key], v);
    }
  }

  // Lines given as numbers: 6 for the two ends of each piece, in the box from -1 to 1.
  strokes(shape, pieces, scene, color, width, { dash = "solid", opacity = 1, lift = 0, upload = true } = {}) {
    const gl = this.gl, ratio = scene.ratio;
    if (upload) {
      const all = new Float32Array(pieces.length / 6 * 7);
      let along = 0;
      for (let i = 0, o = 0; i < pieces.length; i += 6, o += 7) {
        for (let j = 0; j < 6; j++) all[o + j] = pieces[i + j];
        if (dash !== "solid") {
          const p = scene.project(pieces[i], pieces[i + 1], pieces[i + 2]), q = scene.project(pieces[i + 3], pieces[i + 4], pieces[i + 5]);
          all[o + 6] = along * ratio;
          along += Math.hypot(p[0] - q[0], p[1] - q[1]);
        }
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, shape.buffers[0]);
      gl.bufferData(gl.ARRAY_BUFFER, all, gl.DYNAMIC_DRAW);
      shape.count = pieces.length / 6;
    }
    if (!shape.count) return;
    const w = width * ratio, [on, off] = { solid: [1, 0], dashed: [w * 4, w * 2.5], dotted: [w, w] }[dash];
    this.use("line", { ...scene.uniforms, color: [...rgb(color).map(v => v / 255), opacity], width: w, on, off, lift });
    gl.bindVertexArray(shape.array);
    // First the inside, then the soft edges. Those mustn't hide the next piece of the line.
    const mask = gl.getParameter(gl.DEPTH_WRITEMASK);
    for (const edge of [false, true]) {
      this.use("line", { edge });
      gl.depthMask(mask && !edge);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, shape.count);
    }
    gl.depthMask(mask);
  }

  // Draws everything. text is a 2D canvas on top, for the words and numbers.
  draw(text, width, height, ratio, view, plot, data, clear) {
    const gl = this.gl, { settings, layers } = plot, look = themes[settings.theme];
    const paper = settings.background || look.paper;
    const scene = makeScene(width, height, ratio, view, settings.perspective);
    this.canvas.width = Math.round(width * ratio);
    this.canvas.height = Math.round(height * ratio);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    scene.uniforms.size = [this.canvas.width, this.canvas.height];
    const [r, g, b] = rgb(paper).map(v => v / 255);
    gl.clearColor(...(clear ? [0, 0, 0, 0] : [r, g, b, 1]));
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthFunc(gl.LEQUAL);

    this.frame(text, scene, view, settings, look, paper);

    const order = layers.map((layer, k) => k)
      .filter(k => layers[k].style.visible && this.shapes[k] && data[k])
      .sort((i, j) => (layers[i].style.opacity < 1) - (layers[j].style.opacity < 1));
    for (const k of order) {
      const { style, kind, ramp } = layers[k], shape = this.shapes[k], part = data[k], solid = style.opacity >= 1;
      const color = colorOf(layers[k], k, settings.theme);
      // From the ranges that the points were made for to the ones shown now.
      const stretch = [0, 1, 2].map(d => 2 / (view.ranges[d][1] - view.ranges[d][0]) / part.scale[d]);
      const shift = [0, 1, 2].map(d => (part.center[d] - (view.ranges[d][0] + view.ranges[d][1]) / 2) * 2 / (view.ranges[d][1] - view.ranges[d][0]));
      const moved = { ...scene.uniforms, stretch, shift };
      if (shape.points) {
        const isDots = kind === "points";
        if (!isDots || style.line) {
          const key = [...stretch, ...shift].join(), dashed = !isDots && style.dash !== "solid";
          const upload = shape.key !== key || dashed;
          this.strokes(shape.line, upload ? cut(shape.points, stretch, shift) : null, scene, color, style.width,
            { dash: isDots ? "solid" : style.dash, opacity: style.opacity, lift: 0.0005, upload });
          shape.key = dashed ? null : key;
        }
        if (isDots) {
          gl.depthMask(solid);
          this.use("dot", { ...moved, color: [...rgb(color).map(v => v / 255), style.opacity], width: style.size * ratio, shape: ["circle", "square", "cross"].indexOf(style.shape) });
          gl.bindVertexArray(shape.array);
          gl.drawArrays(gl.POINTS, 0, shape.points.length / 3);
        }
        continue;
      }
      if (style.colors) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.mapTexture(style.colors, ramp));
      }
      this.use("surface", { ...moved, color: rgb(color).map(v => v / 255), useMap: !!style.colors, map: 0, light: style.light, isLine: false, opacity: style.opacity, eye: scene.eye });
      gl.bindVertexArray(shape.array);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, shape.corners);
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(1, 1);
      if (!solid) {                       // first how far the nearest part is, then only that
        gl.colorMask(false, false, false, false);
        gl.drawElements(gl.TRIANGLES, shape.count, gl.UNSIGNED_INT, 0);
        gl.colorMask(true, true, true, true);
      }
      gl.drawElements(gl.TRIANGLES, shape.count, gl.UNSIGNED_INT, 0);
      gl.disable(gl.POLYGON_OFFSET_FILL);
      if (style.mesh) {
        this.use("surface", { isLine: true });
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, shape.lines);
        gl.drawElements(gl.LINES, shape.lineCount, gl.UNSIGNED_INT, 0);
      }
    }
    gl.depthMask(true);
    gl.bindVertexArray(null);
    drawWords(text, width, plot, paper);
    return scene;
  }

  // The box, the grids on the three walls behind the plot, the axes and their numbers.
  frame(c, scene, view, settings, look, paper) {
    const strong = [], thin = [], axes = [];
    const marks = view.ranges.map((range, d) => ticks(range, Math.max(scene.sides[d], 0.3) * scene.zoom * 2, 55));
    const at = (d, value) => (2 * value - view.ranges[d][0] - view.ranges[d][1]) / (view.ranges[d][1] - view.ranges[d][0]);
    const back = [0, 1, 2].map(d => scene.toEye[d] > 0 ? -1 : 1);     // the wall further away
    const piece = (d, fixed, list) => {      // a line along d, where fixed has the other two
      const p = [0, 0, 0], q = [0, 0, 0];
      for (const [k, v] of fixed) p[k] = q[k] = v;
      p[d] = -1; q[d] = 1;
      list.push(...p, ...q);
    };
    for (let wall = 0; wall < 3; wall++) {
      const [a, b] = [0, 1, 2].filter(d => d !== wall);
      if (settings.grid) {
        for (const v of marks[a].values) piece(b, [[wall, back[wall]], [a, at(a, v)]], thin);
        for (const v of marks[b].values) piece(a, [[wall, back[wall]], [b, at(b, v)]], thin);
      }
      if (settings.box) for (const s of [-1, 1]) {
        piece(b, [[wall, back[wall]], [a, s]], strong);
        piece(a, [[wall, back[wall]], [b, s]], strong);
      }
    }
    const names = ["x", "y", "z"], shown = names.map(n => settings[`${n}_axis`]);
    names.forEach((n, d) => {
      const others = [0, 1, 2].filter(k => k !== d).map(k => [k, at(k, 0)]);
      if (shown[d] && others.every(([, v]) => Math.abs(v) <= 1)) piece(d, others, axes);
    });
    this.gl.depthMask(false);
    this.strokes(this.scratch, thin, scene, look.grid, 1);
    this.strokes(this.scratch, strong, scene, look.soft, 1.2);
    this.gl.depthMask(true);
    this.strokes(this.scratch, axes, scene, look.axis, 1.8);

    c.font = `${settings.text_size}px ${FONT}`;
    const middle = scene.project(0, 0, 0);
    names.forEach((n, d) => {
      if (!shown[d]) return;
      const [a, b] = [0, 1, 2].filter(k => k !== d);
      // x and y have their numbers along the near edge of the floor, z at the far left.
      let edges = [[-1, -1], [-1, 1], [1, -1], [1, 1]].map(([p, q]) => {
        const spot = [0, 0, 0]; spot[a] = p; spot[b] = q;
        return { spot, p, q, seen: scene.project(...spot) };
      });
      edges = d < 2 ? edges.filter(e => e.q === back[2]) : edges.filter(e => (e.p === back[0]) !== (e.q === back[1]));
      if (d < 2) edges = edges.filter(e => e.p === -back[a]);
      const edge = edges.sort((s, t) => s.seen[0] - t.seen[0])[0];
      if (!edge) return;
      const one = [...edge.spot], two = [...edge.spot];
      one[d] = -1; two[d] = 1;
      const p = scene.project(...one), q = scene.project(...two);
      const size = Math.hypot(q[0] - p[0], q[1] - p[1]);
      if (size < 30) return;
      let out = [(q[1] - p[1]) / size, -(q[0] - p[0]) / size];      // away from the plot
      if (out[0] * (edge.seen[0] - middle[0]) + out[1] * (edge.seen[1] - middle[1]) < 0) out = out.map(v => -v);
      const align = out[0] > 0.4 ? "left" : out[0] < -0.4 ? "right" : "center";
      let last = null, widest = 0;
      if (settings.numbers) for (const v of marks[d].values) {
        const spot = [...edge.spot]; spot[d] = at(d, v);
        const [x, y] = scene.project(...spot), text = write(v, marks[d]), wide = c.measureText(text).width;
        if (last && Math.abs(x - last[0]) < wide + 6 && Math.abs(y - last[1]) < settings.text_size * 1.1) continue;
        last = [x, y]; widest = Math.max(widest, wide);
        outlined(c, text, x + out[0] * 10, y + out[1] * 14, align, "middle", look.soft, paper);
      }
      const away = settings.numbers ? 24 + widest * Math.abs(out[0]) + settings.text_size * Math.abs(out[1]) : 16;
      const label = settings[`${n}_label`];
      if (label) outlined(c, label, edge.seen[0] + out[0] * away, edge.seen[1] + out[1] * away, align, "middle", look.ink, paper, "italic ");
    });
  }
}

// A curve moved to the ranges shown now, and cut off where it leaves the box.
function cut(points, stretch, shift) {
  const out = [];
  let before = null;
  for (let i = 0; i < points.length; i += 3) {
    if (points[i] !== points[i]) { before = null; continue; }
    const now = [0, 1, 2].map(d => points[i + d] * stretch[d] + shift[d]);
    if (before) {
      let from = 0, to = 1;
      for (let d = 0; d < 3; d++) {
        const way = now[d] - before[d];
        for (const side of [-1, 1]) {
          const room = 1 - side * before[d], speed = side * way;
          if (speed > 0) to = Math.min(to, room / speed);
          else if (speed < 0) from = Math.max(from, room / speed);
          else if (room < 0) to = -1;
        }
      }
      if (from < to) for (const part of [from, to]) for (let d = 0; d < 3; d++) out.push(before[d] + (now[d] - before[d]) * part);
    }
    before = now;
  }
  return out;
}

// Where the viewer is, and where things end up on the screen.
function makeScene(width, height, ratio, view, perspective) {
  const longest = Math.max(...view.sides), sides = view.sides.map(v => v / longest);
  const around = view.angle[0] * Math.PI / 180, up = view.angle[1] * Math.PI / 180;
  const toEye = [Math.cos(up) * Math.cos(around), Math.cos(up) * Math.sin(around), Math.sin(up)];
  const right = [-Math.sin(around), Math.cos(around), 0];
  const top = [-Math.sin(up) * Math.cos(around), -Math.sin(up) * Math.sin(around), Math.cos(up)];
  const radius = Math.hypot(...sides), far = perspective ? radius * 3.6 : radius * 4;
  const zoom = Math.min(width, height) * 0.5 / (radius * 1.02);      // pixels for a length of 1
  const near = far - radius * 1.1, back = far + radius * 1.1;
  const eye = toEye.map(v => v * (perspective ? far : 1000));
  const row = (v, move) => [...v, move];
  const sx = 2 * zoom / width, sy = 2 * zoom / height;
  const depth = perspective
    ? [toEye.map(v => -v * (back + near) / (back - near) / far), (far * (back + near) - 2 * back * near) / (back - near) / far]
    : [toEye.map(v => -v * 2 / (back - near)), (2 * far - back - near) / (back - near)];
  const last = perspective ? row(toEye.map(v => -v / far), 1) : [0, 0, 0, 1];
  const rows = [row(right.map(v => v * sx), 0), row(top.map(v => v * sy), 0), row(...depth), last];
  const camera = new Float32Array(16);
  rows.forEach((values, i) => values.forEach((v, j) => { camera[4 * j + i] = v; }));
  const project = (x, y, z) => {
    const p = [x * sides[0], y * sides[1], z * sides[2], 1];
    const [a, b, , w] = rows.map(values => values.reduce((sum, v, j) => sum + v * p[j], 0));
    return [(a / w * 0.5 + 0.5) * width, (0.5 - b / w * 0.5) * height];
  };
  return { sides, toEye, right, top, eye, zoom, project, ratio, uniforms: { camera, sides, size: [width * ratio, height * ratio] } };
}
