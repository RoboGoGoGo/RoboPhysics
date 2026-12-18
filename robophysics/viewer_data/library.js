const $ = (id) => document.getElementById(id);
const library = Studio.data;
const { icon, bookmark, saved } = UI;
const node = (tag, text, cls) =>
  Object.assign(document.createElement(tag), { textContent: text || "", className: cls || "" });
const categoryIcons = {
  "All simulations": "grid",
  Granular: "grains",
  Cables: "cable",
  Vibrations: "vibration",
  "Electric drives": "drive",
  Liquid: "water",
  Fabric: "layers",
  "Elastic solids": "cube",
  Manipulation: "clamp",
  Mechanisms: "settings",
  "Fluid systems": "water",
  Dynamics: "pulse",
  Thermal: "force",
  Other: "cube",
};
const isLoad = (k) =>
  ["load_N", "reaction_N", "peak_N", "anchor_N", "support_N", "guide_N", "tension_N", "peak_tension_N"].includes(k);
const filters = {
  "Contact force": (k) => k.endsWith("_N") && !isLoad(k) && k !== "drive_N" && k !== "coil_N",
  Speed: (k) => k.endsWith("_m_s") || k.endsWith("_rad_s") || k === "speed",
  Stress: (k) => k === "stress_kPa",
  Energy: (k) => k.endsWith("_mJ") || k.endsWith("_J"),
  Load: isLoad,
  Impulse: (k) => k.endsWith("_mNs") || k.endsWith("_uNms"),
  Position: (k) =>
    /(_m|_mm)$/.test(k) ||
    /^(ball|striker|position)\./.test(k) ||
    ["slide", "pose.0", "joints.1"].includes(k),
  Angle: (k) => k.endsWith("_rad") || k.endsWith("_deg") || ["angle", "pose.1", "joints.0"].includes(k),
  "Switch state": (k) => ["pressed", "engaged", "opened"].includes(k),
  Mass: (k) => k.endsWith("_g"),
  Volume: (k) => k.endsWith("_ml"),
  Flow: (k) => k.endsWith("_ml_s") || k === "air_L_s",
  Temperature: (k) => k.endsWith("_K"),
  Torque: (k) => k.endsWith("_Nm"),
  Voltage: (k) => k.endsWith("_V"),
  Current: (k) => k.endsWith("_A"),
};
let category = "All simulations",
  signals = new Set(),
  favorites = location.hash === "#saved",
  list = false;
const entries = Object.entries(Studio.catalog).map(([id, [title, group]]) => {
  const run = library.find((r) => r.example === id);
  const tags = Object.keys(filters).filter((name) => run.names.some(filters[name]));
  return { id, title, group, run, tags, duration: run.steps / run.hz };
});
const previews = new Map();
const model = node("canvas"),
  base = node("canvas");
const renderer = new Studio.View(model, base);
function preview(item) {
  if (!previews.has(item.id)) {
    const canvas = node("canvas");
    canvas.width = model.width = base.width = 680;
    canvas.height = model.height = base.height = 405;
    renderer.model(item.run);
    renderer.draw(item.run.frames[0], { preview: true });
    const paint = canvas.getContext("2d");
    paint.drawImage(base, 0, 0);
    paint.drawImage(model, 0, 0);
    canvas.setAttribute("aria-hidden", "true");
    previews.set(item.id, canvas);
  }
  return previews.get(item.id);
}
function renderFilters() {
  $("categories").replaceChildren();
  for (const [name, symbol] of Object.entries(categoryIcons)) {
    if (name !== "All simulations" && !entries.some((item) => item.group === name)) continue;
    const b = node("button", name);
    b.setAttribute("aria-pressed", name === category);
    b.prepend(icon(symbol));
    b.append(
      node(
        "small",
        String(entries.filter((item) => name === "All simulations" || item.group === name).length),
      ),
    );
    b.onclick = () => {
      category = name;
      render();
    };
    $("categories").append(b);
  }
  $("channels").replaceChildren();
  for (const channel of Object.keys(filters)) {
    const label = node("label", channel),
      input = node("input");
    input.type = "checkbox";
    input.checked = signals.has(channel);
    input.onchange = () => {
      if (input.checked) signals.add(channel);
      else signals.delete(channel);
      render();
    };
    label.prepend(input);
    label.append(node("small", String(entries.filter((t) => t.tags.includes(channel)).length)));
    $("channels").append(label);
  }
}
function card(item) {
  const el = node("article"),
    link = node("a"),
    image = node("div", null, "image");
  link.href = "/scene/" + item.id;
  image.append(preview(item));
  const meta = node("div", null, "meta"),
    name = node("h2", item.title);
  const group = node("span", item.group, "group");
  group.prepend(icon(categoryIcons[item.group]));
  const time = node("span", item.duration + " s", "time");
  time.prepend(icon("clock"));
  meta.append(name, node("p", item.run.instruction), group, time);
  link.append(image, meta);
  const save = node("button", null, "bookmark");
  save.append(icon("save"));
  save.setAttribute("aria-pressed", saved.has(item.id));
  save.title = (saved.has(item.id) ? "Remove from saved" : "Save") + " · " + item.title;
  save.setAttribute("aria-label", save.title);
  save.onclick = () => {
    bookmark(item.id);
    render();
  };
  el.append(link, save);
  return el;
}
function render() {
  const query = $("search").value.trim().toLowerCase();
  const visible = entries.filter((e) => {
    if (favorites && !saved.has(e.id)) return false;
    if (category !== "All simulations" && category !== e.group) return false;
    if (![...signals].every((signal) => e.tags.includes(signal))) return false;
    return [e.id, e.title, e.group, e.run.instruction, ...e.run.names, ...e.tags]
      .join(" ")
      .toLowerCase()
      .includes(query);
  });
  if ($("order").value === "name") visible.sort((a, b) => a.title.localeCompare(b.title));
  if ($("order").value === "duration") visible.sort((a, b) => a.duration - b.duration);
  $("saved").setAttribute("aria-pressed", favorites);
  $("n-saved").textContent = saved.size || "";
  $("all").setAttribute("aria-pressed", !favorites);
  $("title").textContent = favorites ? "Saved simulations" : "Simulation library";
  $("count").replaceChildren(
    node("strong", String(visible.length)),
    document.createTextNode(visible.length === 1 ? " simulation" : " simulations"),
  );
  $("grid-view").setAttribute("aria-pressed", !list);
  $("list-view").setAttribute("aria-pressed", list);
  $("cards").classList.toggle("list", list);
  $("cards").replaceChildren(...visible.map(card));
  $("empty").hidden = visible.length > 0;
  $("empty").querySelector("p").textContent =
    favorites && !saved.size
      ? "Use the bookmark on any simulation to save it here."
      : "Try a different search or clear the filters.";
  $("reset-filters").hidden = !query && category === "All simulations" && !signals.size;
  renderFilters();
}
function reset() {
  signals.clear();
  category = "All simulations";
  $("search").value = "";
  render();
}
function tab(which) {
  favorites = which;
  history.replaceState(null, "", location.pathname + (which ? "#saved" : ""));
  reset();
}
$("all").onclick = $("show-all").onclick = () => tab(false);
$("saved").onclick = () => tab(true);
$("reset-filters").onclick = reset;
$("order").onchange = $("search").oninput = render;
$("grid-view").onclick = () => {
  list = false;
  render();
};
$("list-view").onclick = () => {
  list = true;
  render();
};
document.addEventListener("keydown", (e) => {
  if (e.key === "/" && document.activeElement !== $("search")) {
    e.preventDefault();
    $("search").focus();
  }
});
render();
