// Colours of the layers, the themes and the colour maps.

// Blue, orange, green, ... that can also be told apart with colour blindness (Okabe and Ito).
const LIGHT = ["#0072b2", "#d55e00", "#009e73", "#cc79a7", "#b07d00", "#3a9bd1", "#6b4fa0"];
const DARK = ["#56b4e9", "#ff8a3d", "#2fcf9f", "#e79ac5", "#f0c040", "#8fc7ff", "#b79cf0"];

export const themes = {
  light: { paper: "#ffffff", ink: "#1c2430", soft: "#5b6675", grid: "#d3d9e1", small: "#edf0f4", axis: "#4a5563" },
  dark: { paper: "#14181f", ink: "#e8ecf2", soft: "#a0abba", grid: "#38414e", small: "#222933", axis: "#aeb8c6" },
};

export const colorOf = (layer, number, theme) =>
  (layer.style.color === "black" || layer.style.color === "#000000") && theme === "dark" ? "#ffffff" :        // it couldn't be seen
    layer.style.color || (theme === "dark" ? DARK : LIGHT)[number % LIGHT.length];

const MAPS = {
  viridis: ["#440154", "#472d7b", "#3b528b", "#2c728e", "#21918c", "#28ae80", "#5ec962", "#addc30", "#fde725"],
  plasma: ["#0d0887", "#4c02a1", "#7e03a8", "#aa2395", "#cc4778", "#e66c5c", "#f89540", "#fdc527", "#f0f921"],
  turbo: ["#30123b", "#4662d7", "#36aaf9", "#1ae4b6", "#72fe5e", "#c8ef34", "#faba39", "#f66b19", "#ca2a04", "#7a0403"],
  coolwarm: ["#3b4cc0", "#6788ee", "#9abbff", "#c9d7f0", "#edd1c2", "#f7a889", "#e26952", "#b40426"],
  gray: ["#202020", "#f0f0f0"],
  glow: ["#4a5058", "#8a6a2c", "#e0a020", "#ffd23c", "#fff2b0"],
  hot: ["#000000", "#5a1002", "#c23b06", "#f79a1c", "#ffe28a", "#ffffff"],
  water: ["#0b3a78", "#1560b0", "#2f8fd8", "#7cc4f0", "#e4f6ff"],
  // One for each root in a fractal, and then again from the first.
  roots: ["#d55e00", "#0072b2", "#009e73", "#cc79a7", "#e0b000", "#56b4e9", "#7a52b3", "#c0392b"],
  // For fractals. They end as they begin, so that they can go around.
  fire: ["#0a1a6b", "#206bcb", "#edffff", "#ffaa00", "#5a1030", "#0a1a6b"],
  ice: ["#0b1030", "#24508f", "#8fd3e8", "#fdfbe4", "#e59a4b", "#6a1f3d", "#0b1030"],
  ember: ["#d1495b", "#8a2f55", "#3a1440", "#14102a", "#7a2348", "#f7b267", "#fff8e8", "#f7b267", "#d1495b"],
};

// Colours for angles, from 0 all the way around. The soft ones look equally bright.
export const WHEELS = {
  rainbow: ["#ff0000", "#ffff00", "#00ff00", "#00ffff", "#0000ff", "#ff00ff", "#ff0000"],
  soft: ["#e9857f", "#cd9a45", "#94ad4b", "#45b68a", "#2bafc6", "#7c9ee4", "#c687c9", "#e9857f"],
  "blue-orange": ["#d55e00", "#f6d7a7", "#4aa3d8", "#0b2f52", "#d55e00"],
};

const tiny = Object.assign(document.createElement("canvas"), { width: 1, height: 1 })
  .getContext("2d", { willReadFrequently: true });

// Any CSS colour as [red, green, blue] from 0 to 255.
export function rgb(color) {
  tiny.fillStyle = "#808080";           // stays if the colour isn't one
  tiny.fillStyle = color;
  tiny.fillRect(0, 0, 1, 1);
  return [...tiny.getImageData(0, 0, 1, 1).data.slice(0, 3)];
}

export const hex = color => "#" + rgb(color).map(v => v.toString(16).padStart(2, "0")).join("");

export const ROOTS = MAPS.copies = MAPS.roots;

// 256 colours, as bytes of red, green, blue and opacity.
export function mapBytes(name) {
  const stops = (MAPS[name] || WHEELS[name]).map(rgb), bytes = new Uint8Array(1024);
  for (let i = 0; i < 256; i++) {
    const at = i / 255 * (stops.length - 1), k = Math.min(Math.floor(at), stops.length - 2);
    for (let c = 0; c < 3; c++) bytes[4 * i + c] = stops[k][c] + (stops[k + 1][c] - stops[k][c]) * (at - k);
    bytes[4 * i + 3] = 255;
  }
  return bytes;
}
