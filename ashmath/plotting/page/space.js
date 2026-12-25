// Drawing 3D plots with WebGL2. The box around the plot is where each coordinate, scaled
// to go from -1 to 1 over its range, is multiplied by how long the box is that way.

import { colorOf, rgb, themes } from "./colors.js";
import { drawWords, FONT, outlined } from "./flat.js";
import { lengthsOf, levelColor, lookOf, pictureBytes, toneOf } from "./heat.js";
import { marksOf, nameOf, write } from "./ticks.js";
import { drawNotes } from "./values.js";

const SURFACE = [`#version 300 es
  layout(location = 0) in vec3 place;
  layout(location = 1) in vec3 normal;
  layout(location = 2) in float level;
  layout(location = 3) in vec2 spotted;
  uniform mat4 camera;
  uniform vec3 stretch, shift, sides;
  out vec3 across, spot;
  centroid out vec3 inside;     // so that the edge of a triangle never counts as outside
  out float tone;
  out vec2 at;
  void main() {
    tone = level;
    at = spotted;
    inside = place * stretch + shift;
    spot = inside * sides;
    across = normal / (stretch * sides);
    gl_Position = camera * vec4(spot, 1.0);
  }`, `#version 300 es
  precision highp float;
  in vec3 across, spot;
  centroid in vec3 inside;
  in float tone;
  in vec2 at;
  uniform vec3 color, eye, low, high;
  uniform bool useMap, light, isLine, byLevel, painted;
  uniform float side;
  uniform float opacity;
  uniform sampler2D map;
  out vec4 result;
  void main() {
    if (any(lessThan(inside, low)) || any(greaterThan(inside, high))) discard;
    if (side != 0.0 && dot(across, eye - spot) * side < 0.0) discard;
    float value = byLevel ? tone : inside.z * 0.5 + 0.5;
    if (byLevel && value < -0.5) discard;
    vec3 c = useMap ? texture(map, vec2(clamp(value, 0.0, 1.0) * 0.996 + 0.002, 0.5)).rgb : color;
    if (painted) {                    // a picture that covers the surface
      vec4 found = texture(map, at);
      if (found.a < 0.5) discard;
      c = found.rgb;
    }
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
  uniform vec3 stretch, shift, sides, low, high;
  uniform float width;
  void main() {
    vec3 inside = place * stretch + shift;
    gl_Position = camera * vec4(inside * sides, 1.0);
    if (any(lessThan(inside, low)) || any(greaterThan(inside, high))) gl_Position = vec4(0.0, 0.0, 9.0, 1.0);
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

// Round bodies, each with a size and a color of its own, that look like balls.
const BALL = [`#version 300 es
  layout(location = 0) in vec3 place;
  layout(location = 1) in float across;
  layout(location = 2) in vec3 paint;
  uniform mat4 camera;
  uniform vec3 stretch, shift, sides, low, high;
  uniform float wide, least;
  out vec3 color;
  flat out float width;
  void main() {
    vec3 inside = place * stretch + shift;
    gl_Position = camera * vec4(inside * sides, 1.0);
    if (any(lessThan(inside, low)) || any(greaterThan(inside, high))) gl_Position = vec4(0.0, 0.0, 9.0, 1.0);
    width = across < 0.0 ? -across * least : max(across * wide / gl_Position.w, least);
    gl_PointSize = width + 1.0;
    color = paint;
  }`, `#version 300 es
  precision highp float;
  in vec3 color;
  flat in float width;
  uniform float opacity;
  out vec4 result;
  void main() {
    vec2 p = (gl_PointCoord - 0.5) * (width + 1.0) * vec2(1.0, -1.0);
    float r = width * 0.5, far = length(p) - r, cover = clamp(0.5 - far, 0.0, 1.0);
    if (cover <= 0.0) discard;
    vec3 c = color;
    if (width > 5.0) {
      vec3 n = vec3(p / r, 0.0);
      n.z = sqrt(max(0.0, 1.0 - dot(n.xy, n.xy)));
      float light = max(dot(n, normalize(vec3(-0.35, 0.55, 0.75))), 0.0);
      c = c * (0.45 + 0.65 * light) + 0.2 * pow(light, 24.0);
    }
    result = vec4(c, 1.0) * opacity * cover;
  }`];

// A flat picture across the box: at one corner, with two sides.
const PICTURE = [`#version 300 es
  uniform mat4 camera;
  uniform vec3 corner, first, second, sides;
  centroid out vec3 inside;
  out vec2 at;
  void main() {
    at = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    inside = corner + first * at.x + second * at.y;
    gl_Position = camera * vec4(inside * sides, 1.0);
  }`, `#version 300 es
  precision highp float;
  centroid in vec3 inside;
  in vec2 at;
  uniform sampler2D map;
  uniform float opacity;
  uniform vec3 low, high;
  out vec4 result;
  void main() {
    if (any(lessThan(inside, low)) || any(greaterThan(inside, high))) discard;
    vec4 c = texture(map, at);
    if (c.a < 0.02) discard;
    result = c * opacity;
  }`];

// Arrows of a field: a round shaft and a cone, bent into place for each arrow.
const ARROW = [`#version 300 es
  layout(location = 0) in vec4 shape;     // around, how far out, along the shaft or the head, slant
  layout(location = 1) in vec3 start;
  layout(location = 2) in vec4 way;       // its direction and length
  layout(location = 3) in float level;
  uniform mat4 camera;
  uniform vec3 stretch, shift, sides, low, high;
  uniform float thick, head, sizes;
  out vec3 across, spot;
  out float tone;
  void main() {
    vec3 inside = start * stretch + shift, to = normalize(way.xyz * stretch * sides);
    float size = way.w * sizes, top = min(head, size * 0.6), wide = shape.y > 1.5 ? top * 0.38 : min(thick, top > 0.0 ? top * 0.3 : thick);
    float along = shape.z < 0.5 ? 0.0 : shape.z < 1.5 ? size - top : size;
    float out_ = shape.z > 1.5 ? 0.0 : wide * min(shape.y, 1.0);
    if (head == 0.0) along -= size * 0.5;
    vec3 a = normalize(abs(to.z) < 0.9 ? cross(to, vec3(0, 0, 1)) : cross(to, vec3(1, 0, 0))), b = cross(to, a);
    vec3 round = a * cos(shape.x) + b * sin(shape.x);
    spot = inside * sides + to * along + round * out_;
    across = round + to * shape.w;
    tone = level;
    gl_Position = camera * vec4(spot, 1.0);
    if (any(lessThan(inside, low)) || any(greaterThan(inside, high))) gl_Position = vec4(0.0, 0.0, 9.0, 1.0);
  }`, `#version 300 es
  precision highp float;
  in vec3 across, spot;
  in float tone;
  uniform vec3 color, eye;
  uniform bool useMap;
  uniform float opacity;
  uniform sampler2D map;
  out vec4 result;
  void main() {
    vec3 c = useMap ? texture(map, vec2(clamp(tone, 0.0, 1.0) * 0.996 + 0.002, 0.5)).rgb : color;
    vec3 n = normalize(across), look = normalize(eye - spot);
    result = vec4(c * (0.6 + 0.45 * max(dot(n, normalize(look + vec3(0.25, -0.15, 0.9))), 0.0)), 1.0) * opacity;
  }`];

// The triangles of one arrow, with 10 sides.
function arrowShape() {
  const all = [], sides = 10;
  for (let i = 0; i < sides; i++) {
    const [p, q] = [i, i + 1].map(k => k * 2 * Math.PI / sides);
    // out: 1 on the shaft, 2 on the rim of the head. along: 0 start, 1 where the head starts, 2 tip
    all.push(p, 1, 0, 0, q, 1, 0, 0, q, 1, 1, 0, p, 1, 0, 0, q, 1, 1, 0, p, 1, 1, 0);
    all.push(p, 2, 1, 0.4, q, 2, 1, 0.4, (p + q) / 2, 2, 2, 0.4);
    all.push(p, 2, 1, -9, q, 2, 1, -9, p, 0, 1, -9);
  }
  return new Float32Array(all);
}

// A see-through cloud. Each pixel looks along its line of sight through the box.
const CLOUD = [`#version 300 es
  uniform mat4 camera;
  uniform vec3 sides;
  out vec3 spot;
  void main() {
    int face = gl_VertexID / 6, k = gl_VertexID % 6;
    vec2 p = vec2(k == 1 || k == 2 || k == 4, k == 2 || k == 4 || k == 5) * 2.0 - 1.0;
    float s = face < 3 ? 1.0 : -1.0;
    int d = face % 3;
    vec3 inside = d == 0 ? vec3(s, p) : d == 1 ? vec3(p.y, s, p.x) : vec3(p, s);
    spot = inside * sides;
    gl_Position = camera * vec4(spot, 1.0);
  }`, `#version 300 es
  precision highp float;
  precision highp sampler3D;
  in vec3 spot;
  uniform vec3 eye, sides, toCloud, cloudShift, low, high;
  uniform sampler3D cloud;
  uniform sampler2D map;
  uniform float opacity;
  uniform bool twoWays;
  out vec4 result;
  void main() {
    vec3 way = normalize(spot - eye), slow = 1.0 / (abs(way) + 1e-9) * sign(way + 1e-12);
    vec3 a = (-sides - eye) * slow, b = (sides - eye) * slow;
    vec3 near = min(a, b), far = max(a, b);
    float from = max(max(near.x, near.y), near.z), to = min(min(far.x, far.y), far.z);
    // The box has 6 sides, and one of the two that this line meets draws it.
    if (from >= to || distance(eye, spot) < (from + to) * 0.5) discard;
    float step = (to - from) / 128.0;
    vec4 sum = vec4(0.0);
    for (int i = 0; i < 128; i++) {
      vec3 inside = (eye + way * (from + (float(i) + 0.5) * step)) / sides, p = inside * toCloud + cloudShift;
      if (any(lessThan(inside, low)) || any(greaterThan(inside, high))) continue;
      if (any(lessThan(p, vec3(0.0))) || any(greaterThan(p, vec3(1.0)))) continue;
      vec2 found = texture(cloud, p).rg;
      if (found.g < 0.5) continue;
      float tone = found.r / found.g, much = twoWays ? abs(2.0 * tone - 1.0) : tone;
      float cover = 1.0 - exp(-7.0 * opacity * much * much * step);
      sum += (1.0 - sum.a) * cover * vec4(texture(map, vec2(tone * 0.996 + 0.002, 0.5)).rgb, 1.0);
      if (sum.a > 0.99) break;
    }
    result = sum;
  }`];

export class Space {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = this.gl = canvas.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: true });
    if (!gl) throw new Error("this browser can't draw 3D plots, because WebGL2 is switched off or missing");
    this.programs = Object.fromEntries(Object.entries({ surface: SURFACE, line: LINE, dot: DOT, ball: BALL, picture: PICTURE, cloud: CLOUD, arrow: ARROW })
      .map(([name, sources]) => [name, this.program(sources)]));
    this.scratch = this.lineShape();
    this.arrowShape = gl.createBuffer();
    const arrow = arrowShape();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.arrowShape);
    gl.bufferData(gl.ARRAY_BUFFER, arrow, gl.STATIC_DRAW);
    this.arrowSize = arrow.length / 4;
    this.nothing = gl.createVertexArray();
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
    if (old) {
      if (old.array) gl.deleteVertexArray(old.array);
      (old.buffers || []).forEach(b => gl.deleteBuffer(b));
      (old.lines3 || (old.line ? [old.line] : [])).forEach(line => this.drop(line));
      (old.textures || []).forEach(t => gl.deleteTexture(t));
    }
    this.shapes[k] = null;
    if (!part || part.problem) return;
    const buffer = (target, data) => {
      const made = gl.createBuffer();
      gl.bindBuffer(target, made);
      gl.bufferData(target, data, gl.STATIC_DRAW);
      return made;
    };
    if (part.arrows) {
      const array = gl.createVertexArray(), numbers = gl.createBuffer();
      gl.bindVertexArray(array);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.arrowShape);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, numbers);
      [[1, 3, 0], [2, 4, 12], [3, 1, 28]].forEach(([place, count, start]) => {
        gl.enableVertexAttribArray(place);
        gl.vertexAttribPointer(place, count, gl.FLOAT, false, 32, start);
        gl.vertexAttribDivisor(place, 1);
      });
      gl.bindVertexArray(null);
      this.shapes[k] = { array, buffers: [numbers] };
    } else if (part.curves) {
      this.shapes[k] = { curves: part.curves, lines3: part.curves.map(() => this.lineShape()) };
    } else if (part.pictures || part.cloud) {
      this.shapes[k] = { textures: [part.cloud || part.pictures].flat().map(() => gl.createTexture()) };
    } else if (kind === "bodies") {
      const array = gl.createVertexArray();
      gl.bindVertexArray(array);
      const buffers = [buffer(gl.ARRAY_BUFFER, part.points), gl.createBuffer()];
      gl.bindBuffer(gl.ARRAY_BUFFER, buffers[0]);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, buffers[1]);
      [[1, 1, 0], [2, 3, 4]].forEach(([place, count, start]) => { gl.enableVertexAttribArray(place); gl.vertexAttribPointer(place, count, gl.FLOAT, false, 16, start); });
      gl.bindVertexArray(null);
      this.shapes[k] = { array, buffers, balls: part.points.length / 3 };
    } else if (part.points) {
      const array = gl.createVertexArray();
      gl.bindVertexArray(array);
      const buffers = [buffer(gl.ARRAY_BUFFER, part.points)];
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
      gl.bindVertexArray(null);
      const both = [this.lineShape(), this.lineShape()];
      this.shapes[k] = { array, buffers, line: both[0], bars: both[1], lines3: both, points: part.points, sticks: part.sticks };
    } else {
      const array = gl.createVertexArray();
      gl.bindVertexArray(array);
      const buffers = [buffer(gl.ARRAY_BUFFER, part.vertices), buffer(gl.ELEMENT_ARRAY_BUFFER, part.corners)];
      [0, 1].forEach(i => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 24, 12 * i); });
      if (part.values) {
        buffers.push(buffer(gl.ARRAY_BUFFER, new Float32Array(part.values.length)));
        gl.enableVertexAttribArray(2);
        gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 4, 0);
      }
      if (part.spots) {
        buffers.push(buffer(gl.ARRAY_BUFFER, part.spots));
        gl.enableVertexAttribArray(3);
        gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 8, 0);
      }
      gl.bindVertexArray(null);
      const lines = buffer(gl.ELEMENT_ARRAY_BUFFER, part.lines || new Uint32Array(0));
      this.shapes[k] = { array, buffers: [...buffers, lines], corners: buffers[1], lines, count: part.corners.length, lineCount: part.lines?.length || 0, textures: part.paint && [gl.createTexture()] };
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
      if (typeof v === "boolean" || key === "shape" || key === "map" || key === "cloud") gl.uniform1i(places[key], v);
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
    // What is cut away: from where to where the box is shown, each way.
    const cuts = view.ranges.map(([a, b], d) => (plot.cuts?.[d] || [null, null]).map((v, i) => {
      const at = v === null ? (i ? 1 : -1) : (2 * v - a - b) / (b - a);
      return Math.max(-1, Math.min(1, at)) + (i ? 1e-4 : -1e-4);
    }));
    const low = scene.uniforms.low = cuts.map(c => c[0]), high = scene.uniforms.high = cuts.map(c => c[1]);
    const [r, g, b] = rgb(paper).map(v => v / 255);
    gl.clearColor(...(clear ? [0, 0, 0, 0] : [r, g, b, 1]));
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthFunc(gl.LEQUAL);

    this.frame(text, scene, view, plot, look, paper);

    const depth = layer => layer.kind === "heatmap" && layer.style.show === "cloud" ? 2 : layer.style.opacity < 1 ? 1 : 0;
    const order = layers.map((layer, k) => k)
      .filter(k => layers[k].style.visible && this.shapes[k] && data[k])
      .sort((i, j) => depth(layers[i]) - depth(layers[j]));
    for (const k of order) {
      if (layers[k].kind === "text") continue;
      const { style, kind, ramp } = layers[k], shape = this.shapes[k], part = data[k], solid = style.opacity >= 1;
      const color = colorOf(layers[k], k, settings.theme);
      // From the ranges that the points were made for to the ones shown now.
      const stretch = [0, 1, 2].map(d => 2 / (view.ranges[d][1] - view.ranges[d][0]) / part.scale[d]);
      const shift = [0, 1, 2].map(d => (part.center[d] - (view.ranges[d][0] + view.ranges[d][1]) / 2) * 2 / (view.ranges[d][1] - view.ranges[d][0]));
      const moved = { ...scene.uniforms, stretch, shift };
      if (shape.textures && !part.paint) { this.heat(scene, view, layers[k], shape, part); continue; }
      if (part.arrows) { this.arrows(scene, layers[k], shape, part, moved, color); continue; }
      if (shape.balls !== undefined) { this.balls(text, scene, view, plot, layers[k], shape, part, moved, color); continue; }
      if (shape.curves) {
        const key = [...stretch, ...shift, ...low, ...high].join();
        shape.curves.forEach((curve, n) => this.strokes(shape.lines3[n], shape.key === key ? null : cut(curve, stretch, shift, low, high), scene,
          levelColor(layers[k], part, n, color), style.width, { opacity: style.opacity, lift: 0.0005, upload: shape.key !== key }));
        shape.key = key;
        continue;
      }
      if (shape.points) {
        const isDots = kind === "points";
        if (!isDots || style.line) {
          const key = [...stretch, ...shift, ...low, ...high].join(), dashed = !isDots && style.dash !== "solid";
          const upload = shape.key !== key || dashed;
          this.strokes(shape.line, upload ? cut(shape.points, stretch, shift, low, high) : null, scene, color, style.width,
            { dash: isDots ? "solid" : style.dash, opacity: style.opacity, lift: 0.0005, upload });
          shape.key = dashed ? null : key;
        }
        if (shape.sticks) {                   // error bars
          const all = [];
          for (let i = 0; i < shape.sticks.length; i += 6) all.push(...shape.sticks.subarray(i, i + 6), NaN, NaN, NaN);
          this.strokes(shape.bars, cut(all, stretch, shift, low, high), scene, color, style.width, { opacity: style.opacity, lift: 0.0005 });
        }
        if (isDots) {
          if (layers[k].drag) {               // a ring around what can be dragged
            this.use("dot", { ...moved, color: [...rgb(color).map(v => v / 255), style.opacity * 0.25], width: (style.size + 10) * ratio, shape: 0 });
            gl.bindVertexArray(shape.array);
            gl.depthMask(false);
            gl.drawArrays(gl.POINTS, 0, 1);
          }
          gl.depthMask(solid);
          this.use("dot", { ...moved, color: [...rgb(color).map(v => v / 255), style.opacity], width: style.size * ratio, shape: ["circle", "square", "cross"].indexOf(style.shape) });
          gl.bindVertexArray(shape.array);
          gl.drawArrays(gl.POINTS, 0, shape.points.length / 3);
          if (part.hollow?.length) {
            this.use("dot", { ...moved, color: [...rgb(paper).map(v => v / 255), style.opacity], width: style.size * 0.5 * ratio, shape: 0 });
            gl.bindVertexArray(shape.array);
            for (const i of part.hollow) gl.drawArrays(gl.POINTS, i, 1);
          }
        }
        continue;
      }
      if (style.colors) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.mapTexture(style.colors, ramp));
      }
      if (part.paint) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, shape.textures[0]);
        if (shape.look !== lookOf(layers[k])) {
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, ...part.paint.counts, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(pictureBytes(layers[k], part, part.paint).buffer));
          for (const what of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, what, gl.CLAMP_TO_EDGE);
          gl.generateMipmap(gl.TEXTURE_2D);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
          shape.look = lookOf(layers[k]);
        }
      }
      const byLevel = !!part.values, nested = kind === "contours" && !solid;
      if (byLevel && style.colors && shape.look !== lookOf(layers[k])) {
        const tone = toneOf(layers[k], part), tones = Float32Array.from(part.values, v => { const t = tone(v); return t === t ? t : -9; });
        gl.bindBuffer(gl.ARRAY_BUFFER, shape.buffers[2]);
        gl.bufferData(gl.ARRAY_BUFFER, tones, gl.STATIC_DRAW);
        shape.look = lookOf(layers[k]);
      }
      this.use("surface", { ...moved, byLevel, side: 0, color: rgb(color).map(v => v / 255), useMap: !!style.colors, painted: !!part.paint, map: 0, light: style.light && !(part.paint && style.surface === "flat"), isLine: false, opacity: style.opacity, eye: scene.eye });
      gl.bindVertexArray(shape.array);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, shape.corners);
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(1, 1);
      if (nested) {                       // the far sides first, then the near ones over them
        gl.depthMask(false);
        this.use("surface", { side: -1 });
        gl.drawElements(gl.TRIANGLES, shape.count, gl.UNSIGNED_INT, 0);
        this.use("surface", { side: 1 });
      } else if (!solid) {                // first how far the nearest part is, then only that
        gl.colorMask(false, false, false, false);
        gl.drawElements(gl.TRIANGLES, shape.count, gl.UNSIGNED_INT, 0);
        gl.colorMask(true, true, true, true);
      }
      gl.drawElements(gl.TRIANGLES, shape.count, gl.UNSIGNED_INT, 0);
      gl.disable(gl.POLYGON_OFFSET_FILL);
      gl.depthMask(true);
      if (style.mesh) {
        this.use("surface", { isLine: true });
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, shape.lines);
        gl.drawElements(gl.LINES, shape.lineCount, gl.UNSIGNED_INT, 0);
      }
    }
    gl.depthMask(true);
    gl.bindVertexArray(null);
    drawNotes(text, plot, data, place => {
      const at = place.map((v, d) => (2 * v - view.ranges[d][0] - view.ranges[d][1]) / (view.ranges[d][1] - view.ranges[d][0]));
      return at.every(v => Math.abs(v) <= 1.0001) ? scene.project(...at) : null;
    }, paper, FONT, outlined);
    drawWords(text, width, height, plot, data, paper);
    return scene;
  }

  balls(text, scene, view, plot, layer, shape, part, moved, color) {
    const gl = this.gl, { style } = layer, look = `${lookOf(layer)} ${style.color} ${color}`, solid = style.opacity >= 1;
    if (shape.look !== look) {
      const all = new Float32Array(shape.balls * 4), tone = style.colors && part.values && toneOf(layer, part), only = rgb(color);
      const paints = layer.paints && !style.color && !tone ? (layer.rgbs ||= new Map()) : null;
      for (let i = 0; i < shape.balls; i++) {
        let c = only;
        if (tone) { const at = Math.round((tone(part.values[i]) || 0) * 255) * 4; c = layer.ramp.subarray(at, at + 3); }
        if (paints) { const name = layer.paints[i]; if (!paints.has(name)) paints.set(name, rgb(name)); c = paints.get(name); }
        all[4 * i] = part.radii ? 2 * part.radii[i] : -(layer.sizes?.[i] ?? 1);      // below 0: in pixels
        for (let d = 0; d < 3; d++) all[4 * i + 1 + d] = c[d] / 255;
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, shape.buffers[1]);
      gl.bufferData(gl.ARRAY_BUFFER, all, gl.STATIC_DRAW);
      shape.look = look;
    }
    this.use("ball", { ...moved, opacity: style.opacity, least: style.size * scene.ratio, wide: moved.stretch[0] * scene.sides[0] * scene.zoom * scene.ratio });
    gl.bindVertexArray(shape.array);
    gl.depthMask(solid);
    gl.drawArrays(gl.POINTS, 0, shape.balls);
    gl.depthMask(true);
    if (layer.names && style.names) {
      text.font = `${plot.settings.text_size * 0.95}px ${FONT}`;
      const look = themes[plot.settings.theme];
      layer.names.forEach((name, i) => {
        const at = [0, 1, 2].map(d => part.points[3 * i + d] * moved.stretch[d] + moved.shift[d]);
        if (at.some(v => !(Math.abs(v) <= 1.0001))) return;
        const [x, y] = scene.project(...at);
        outlined(text, name, x + 7, y - 5, "left", "bottom", look.ink, plot.settings.background || look.paper);
      });
    }
  }

  arrows(scene, layer, shape, part, moved, color) {
    const gl = this.gl, { style } = layer, look = `${lookOf(layer)} ${style.length} ${style.normalize}`;
    const count = part.arrows.length / 7;
    // The distance between arrows is in the box from -1 to 1, and its sides differ.
    const small = Math.min(...scene.sides.map((v, d) => v * moved.stretch[d]));
    if (shape.look !== look) {
      const lengths = lengthsOf(layer, part), tone = style.colors ? toneOf(layer, part) : () => 0;
      const all = new Float32Array(count * 8), p = part.arrows;
      for (let k = 0; k < count; k++) {
        all.set(p.subarray(7 * k, 7 * k + 6), 8 * k);
        all[8 * k + 6] = lengths(k);
        all[8 * k + 7] = tone(p[7 * k + 6]);
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, shape.buffers[0]);
      gl.bufferData(gl.ARRAY_BUFFER, all, gl.STATIC_DRAW);
      shape.look = look;
    }
    if (style.colors) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.mapTexture(style.colors, layer.ramp));
    }
    this.use("arrow", { ...moved, map: 0, useMap: !!style.colors, color: rgb(color).map(v => v / 255), eye: scene.eye, opacity: style.opacity,
      sizes: small, thick: style.width / 2 / scene.zoom, head: style.head * 1.3 / scene.zoom });
    gl.bindVertexArray(shape.array);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, this.arrowSize, count);
  }

  // A heat map: pictures across the box, or a cloud.
  heat(scene, view, layer, shape, part) {
    const gl = this.gl, { style } = layer, look = lookOf(layer), fresh = shape.look !== look;
    const place = (d, v) => (2 * v - view.ranges[d][0] - view.ranges[d][1]) / (view.ranges[d][1] - view.ranges[d][0]);
    const settle = (target, how) => [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R, gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]
      .forEach((what, i) => { if (i !== 2 || target === gl.TEXTURE_3D) gl.texParameteri(target, what, i < 3 ? gl.CLAMP_TO_EDGE : how); });
    gl.bindVertexArray(this.nothing);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.activeTexture(gl.TEXTURE0);
    if (part.cloud) {
      const { box, counts, values } = part.cloud;
      const map = this.mapTexture(style.colors, layer.ramp);
      gl.bindTexture(gl.TEXTURE_2D, map);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_3D, shape.textures[0]);
      if (fresh) {
        const tone = toneOf(layer, part), bytes = new Uint8Array(values.length * 2);
        for (let i = 0; i < values.length; i++) {
          const t = tone(values[i]);
          if (t === t) { bytes[2 * i] = Math.round(t * 255); bytes[2 * i + 1] = 255; }
        }
        gl.texImage3D(gl.TEXTURE_3D, 0, gl.RG8, ...counts, 0, gl.RG, gl.UNSIGNED_BYTE, bytes);
        settle(gl.TEXTURE_3D, gl.LINEAR);
      }
      const toCloud = box.map(([a, b], d) => (view.ranges[d][1] - view.ranges[d][0]) / 2 / (b - a));
      const cloudShift = box.map(([a, b], d) => ((view.ranges[d][0] + view.ranges[d][1]) / 2 - a) / (b - a));
      this.use("cloud", { ...scene.uniforms, eye: scene.eye, toCloud, cloudShift, map: 0, cloud: 1, opacity: style.opacity, twoWays: style.colors === "coolwarm" });
      gl.disable(gl.DEPTH_TEST);
      gl.drawArrays(gl.TRIANGLES, 0, 36);
      gl.enable(gl.DEPTH_TEST);
      gl.activeTexture(gl.TEXTURE0);
    } else part.pictures.forEach((picture, n) => {
      gl.bindTexture(gl.TEXTURE_2D, shape.textures[n]);
      if (fresh) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, ...picture.counts, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(pictureBytes(layer, part, picture).buffer));
        settle(gl.TEXTURE_2D, style.smooth === false ? gl.NEAREST : gl.LINEAR);
      }
      const corner = [0, 0, 0], sides = [[0, 0, 0], [0, 0, 0]];
      corner[picture.axis] = place(picture.axis, picture.at);
      [0, 1, 2].filter(d => d !== picture.axis).forEach((d, i) => {
        const [a, b] = picture.box[i];
        corner[d] = place(d, a);
        sides[i][d] = place(d, b) - corner[d];
      });
      this.use("picture", { ...scene.uniforms, corner, first: sides[0], second: sides[1], map: 0, opacity: style.opacity });
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    });
    shape.look = look;
  }

  // The box, the grids on the three walls behind the plot, the axes and their numbers.
  frame(c, scene, view, plot, look, paper) {
    const { settings } = plot;
    const strong = [], thin = [], axes = [];
    const marks = view.ranges.map((range, d) => marksOf(plot, d, range, Math.max(scene.sides[d], 0.3) * scene.zoom * 2, 55));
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
    const edges = [];                        // around each plane that cuts something off
    const [from, to] = [scene.uniforms.low, scene.uniforms.high];
    for (let d = 0; d < 3; d++) for (const v of [from[d], to[d]]) {
      if (Math.abs(v) > 0.999) continue;
      const [a, b] = [0, 1, 2].filter(k => k !== d), spots = [[from[a], from[b]], [to[a], from[b]], [to[a], to[b]], [from[a], to[b]]];
      spots.forEach((spot, i) => { for (const [p, q] of [spot, spots[(i + 1) % 4]]) { const s = [0, 0, 0]; s[d] = v; s[a] = p; s[b] = q; edges.push(...s); } });
    }
    if (edges.length) this.strokes(this.scratch, edges, scene, look.ink, 1.5);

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
      const label = nameOf(plot, d);
      if (label) outlined(c, label, edge.seen[0] + out[0] * away, edge.seen[1] + out[1] * away, align, "middle", look.ink, paper, "italic ");
    });
  }
}

// A curve moved to the ranges shown now, and cut off where it leaves the box.
function cut(points, stretch, shift, low, high) {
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
          const room = (side > 0 ? high[d] : -low[d]) - side * before[d], speed = side * way;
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
