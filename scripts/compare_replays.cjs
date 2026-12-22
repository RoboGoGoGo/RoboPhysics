// Render the two archived trials from each Studio example with a common camera and clock.
"use strict";
const { chromium } = require("playwright-core");
const { execFileSync } = require("node:child_process");
const { mkdirSync, writeFileSync } = require("node:fs");
const { resolve, join } = require("node:path");
const { pathToFileURL } = require("node:url");

const out = resolve(process.argv[2] || "build/comparisons");
const archive = resolve(__dirname, "../docs/replays.zip");
const ffmpeg = process.env.FFMPEG || "ffmpeg";

async function render(page, scene) {
  const dir = join(out, scene);
  mkdirSync(dir, { recursive: true });
  execFileSync(process.env.PYTHON || "python3", ["-c",
    "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extract(sys.argv[2], sys.argv[3])",
    archive, scene + ".html", dir]);
  await page.goto(pathToFileURL(join(dir, scene + ".html")).href);
  const count = await page.evaluate((scene) => {
    if (!display.gl || run.example !== scene) throw Error("Expected a WebGL Studio replay");
    const grip = scene === "forcehold";
    const pair = grip ? [comparison.run, run] : [run, comparison.run];
    const labels = grip ? ["Fixed gap", "Force feedback"] : ["0.60 N·m", "0.15 N·m"];
    const { canvas, base } = display;
    canvas.width = base.width = 640;
    canvas.height = base.height = 460;
    display.model({ ...run, frames: pair.flatMap(r => r.frames) });
    const plate = document.createElement("canvas");
    plate.width = 1280;
    plate.height = 640;
    const ctx = plate.getContext("2d");
    const text = (s, x, y, px, color, align = "center") => {
      ctx.textAlign = align;
      ctx.fillStyle = color;
      ctx.font = "bold " + px + "px sans-serif";
      ctx.fillText(s, x, y);
    };
    window.drawPair = (i) => {
      const { time } = run.frames[i];
      const ms = Math.round(1000 * time);
      const phase = grip ? (ms <= 40 ? "Squeeze" : ms <= 120 ? "Pause" : ms <= 340 ? "Lift" : "Hold")
                         : (ms <= 400 ? "Open" : "Close");
      ctx.fillStyle = "#162c40";
      ctx.fillRect(0, 0, plate.width, plate.height);
      text(grip ? "Lifting a soft pad" : "Reversing the valve drive", 32, 47, 34, "white", "left");
      text(phase + "   /   " + ms + " ms", 1248, 47, 30, "#96e3d7", "right");
      ctx.fillStyle = "#edf2f7";
      ctx.fillRect(0, 70, plate.width, 510);
      pair.forEach((trial, j) => {
        const frame = trial.frames[i];
        if (time !== frame.time) throw Error("Unmatched frame times");
        const read = name => frame.state[trial.names.indexOf(name)].toFixed(2);
        const x = 640 * j;
        display.draw(frame, { preview: true });
        ctx.drawImage(base, x, 120);
        ctx.drawImage(canvas, x, 120);
        text(labels[j], x + 320, 110, 32, "#17384f");
        const value = grip ? read("grip_N") + " N per jaw    •    " + read("clearance_mm") + " mm clear"
                           : "Scale    " + read("volume_ml") + " mL";
        text(value, x + 320, 620, 29, "#ffffff");
      });
      ctx.fillStyle = "#c2cfdb";
      ctx.fillRect(639, 70, 2, 510);
      ctx.fillStyle = "#28bcac";
      ctx.fillRect(0, 66, plate.width * time / run.frames.at(-1).time, 4);
      return plate.toDataURL().split(",")[1];
    };
    return run.frames.length;
  }, scene);
  for (let i = 0; i < count; i++) {
    const png = await page.evaluate(i => window.drawPair(i), i);
    writeFileSync(join(dir, String(i).padStart(3, "0") + ".png"), Buffer.from(png, "base64"));
  }
  const args = ["-loglevel", "error", "-y", "-framerate", "8", "-i", join(dir, "%03d.png"),
                "-frames:v", String(count + 12)];
  const hold = "tpad=stop_mode=clone:stop=12";
  execFileSync(ffmpeg, [...args, "-vf", hold, "-c:v", "libx264", "-pix_fmt", "yuv420p",
    "-crf", "17", "-movflags", "+faststart", join(out, scene + ".mp4")]);
  execFileSync(ffmpeg, [...args, "-vf", hold + ",scale=800:400:flags=lanczos",
    "-c:v", "libwebp_anim", "-quality", "82", "-loop", "0", join(out, scene + ".webp")]);
  console.log(scene, count, "paired frames");
}

async function main() {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
    args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
  });
  try {
    const page = await browser.newPage();
    await page.route(/^https?:/, route => route.abort());
    for (const scene of ["forcehold", "station"]) await render(page, scene);
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
