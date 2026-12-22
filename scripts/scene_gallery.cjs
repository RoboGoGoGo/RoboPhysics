// Build the GitHub gallery from the same titles, groups and frame numbers as Studio.
"use strict";
const { readFileSync, readdirSync, writeFileSync } = require("node:fs");
const { resolve } = require("node:path");
const { runInNewContext } = require("node:vm");
const root = resolve(__dirname, "..");
const view = "robophysics/viewer_data";
const read = file => readFileSync(resolve(root, file), "utf8");
const catalog = runInNewContext(read(view + "/models.js") + "\ninstruments");
const frames = JSON.parse(read(view + "/previews/frames.json"));
const groups = new Map();

function check(names) {
  require("node:assert/strict").deepEqual(names.sort(), Object.keys(catalog).sort());
}
check(Object.keys(frames));
for (const [dir, suffix] of [[view + "/previews", ".jpg"], ["robophysics/tasks_data", ".json"]]) {
  check(readdirSync(resolve(root, dir)).filter(f => f.endsWith(suffix))
    .map(f => f.slice(0, -suffix.length)));
}
for (const [id, [title, group]] of Object.entries(catalog)) {
  if (!groups.has(group)) groups.set(group, []);
  const task = "../robophysics/tasks_data/" + id + ".json";
  const image = "../" + view + "/previews/" + id + ".jpg";
  groups.get(group).push("[![" + title + "](" + image + ")](" + task + ")<br>[" +
    title + "](" + task + ") · Step " + frames[id]);
}

const lines = [
  "# RoboPhysics scene gallery", "",
  "Browse " + Object.keys(catalog).length + " simulations by physical system. " +
  "Select a frame to open the task definition, including its command limits, sensors and goal.", "",
  "Each image shows one step of a recorded run at seed 42. " +
  "[Download the offline replays](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/replays.zip) " +
  "and open the HTML file with the same name as the JSON file to compare the two commands. " +
  "To change a command yourself, [start Studio](../README.md#interactive-3d-viewer).", "",
  [...groups.keys()].map(group => "[" + group + "](#" + group.toLowerCase().replaceAll(" ", "-") + ")").join(" · "),
  "",
];
for (const [group, cells] of groups) {
  lines.push("## " + group, "");
  const width = 3;
  for (let i = 0; i < cells.length; i += width) {
    const row = cells.slice(i, i + width);
    while (row.length < width) row.push("");
    lines.push("| " + row.join(" | ") + " |");
    if (!i) lines.push("|" + " :---: |".repeat(width));
  }
  lines.push("");
}
const file = "docs/gallery.md";
if (process.argv.includes("--check")) {
  if (read(file) !== lines.join("\n")) throw Error("Regenerate with node scripts/scene_gallery.cjs");
} else {
  writeFileSync(resolve(root, file), lines.join("\n"));
}
