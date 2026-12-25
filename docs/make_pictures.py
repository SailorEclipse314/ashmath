"""Makes the pictures of the gallery from the code in gallery.rst, with the page's own PNG button.

    npm install playwright && npx playwright install chromium      # it needs Node.js
    python docs/make_pictures.py            # all of them
    python docs/make_pictures.py torus      # only these

Run it again after changing the gallery's code or how plots look.
"""

import os
import re
import subprocess
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import ashmath               # noqa: E402


def examples():
    """(name of the picture, its code) for each one in the gallery."""
    with open(os.path.join(HERE, "gallery.rst"), encoding="utf-8") as file:
        text = file.read()
    found = re.findall(r"\.\. image:: _static/gallery/(\w+)\.png\n.*?"
                       r"\.\. code-block:: python\n\n((?:   [^\n]*\n|\n)+)", text, re.S)
    return [(name, textwrap.dedent(code)) for name, code in found]


def plot_of(code):
    """Run the code, but return the plot instead of showing it."""
    shown = []
    names = {name: getattr(ashmath, name) for name in ashmath.__all__}
    usual, ashmath.Plot.show = ashmath.Plot.show, lambda p, *how: shown.append(p)
    try:
        exec(code, names)
    finally:
        ashmath.Plot.show = usual
    return shown[0]


SLOW = {"deep_mandelbrot": "20000"}            # milliseconds for those that take long
SAVE = """
const { chromium } = require("playwright");
(async () => {
  const [address, path, wait] = process.argv.slice(-3);
  const browser = await chromium.launch({ args: ["--enable-unsafe-swiftshader"] });
  const page = await browser.newPage({ viewport: { width: 900, height: 520 } });
  await page.goto(address);
  await page.waitForTimeout(Number(wait));             // for the points and the first drawing
  const download = page.waitForEvent("download");
  await page.evaluate(() => document.getElementById("png").click());
  await (await download).saveAs(path);
  await browser.close();
})();
"""


def main(wanted):
    folder = os.path.join(HERE, "_static", "gallery")
    os.makedirs(folder, exist_ok=True)
    for name, code in examples():
        if wanted and name not in wanted:
            continue
        p = plot_of(code)
        p.show(wait=False, browser=False)
        subprocess.run(["node", "-e", SAVE, "--", p._server.address,
                        os.path.join(folder, name + ".png"), SLOW.get(name, "3000")], check=True)
        p.close()
        print(name)


if __name__ == "__main__":
    main(sys.argv[1:])
