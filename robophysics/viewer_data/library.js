const $ = (id) => document.getElementById(id);
const library = Studio.data;
const { icon, bookmark, saved } = UI;
const node = (tag, text, cls) =>
  Object.assign(document.createElement(tag), { textContent: text || "", className: cls || "" });
const categoryIcons = {
  "All simulations": "grid",
  Robots: "drive",
  Granular: "grains",
  Cables: "cable",
  Vibrations: "vibration",
  "Electric drives": "drive",
  Pneumatics: "gauge",
  Liquid: "water",
  Fabric: "layers",
  "Elastic solids": "cube",
  Viscoelasticity: "vibration",
  Manipulation: "clamp",
  Mechanisms: "settings",
  "Fluid systems": "water",
  Dynamics: "pulse",
  Thermal: "force",
  Other: "cube",
};
const isLoad = (k) =>
  ["load_N", "reaction_N", "peak_N", "anchor_N", "support_N", "guide_N", "tension_N", "peak_tension_N",
    "weight_N", "fade_N"].includes(k);
const filters = {
  "Contact force": (k) =>
    k.endsWith("_N") && !isLoad(k) && !["drive_N", "coil_N", "suction_N", "thrust_N"].includes(k),
  Speed: (k) => k.endsWith("_m_s") || k.endsWith("_rad_s") || k === "speed",
  Stress: (k) => k === "stress_kPa",
  Pressure: (k) => k.endsWith("_Pa") || (k.endsWith("_kPa") && k !== "stress_kPa"),
  Energy: (k) => k.endsWith("_mJ") || k.endsWith("_J"),
  Load: isLoad,
  Impulse: (k) => k.endsWith("_mNs") || k.endsWith("_uNms"),
  Position: (k) =>
    /(_m|_mm)$/.test(k) ||
    /^(ball|striker|position)\./.test(k) ||
    ["slide", "pose.0", "joints.1"].includes(k),
  Angle: (k) => k.endsWith("_rad") || k.endsWith("_deg") || ["angle", "pose.1", "joints.0"].includes(k),
  "Switch state": (k) => ["pressed", "engaged", "opened"].includes(k),
  Mass: (k) => k.endsWith("_g") || k.endsWith("_mg"),
  Volume: (k) => k.endsWith("_ml"),
  Flow: (k) => k.endsWith("_ml_s") || k === "air_L_s" || k === "flow_g_s",
  Temperature: (k) => k.endsWith("_K"),
  "Temperature map": (_, run) => !!run.frames[0].temperature,
  Torque: (k) => k.endsWith("_Nm") || k.endsWith("_mNm"),
  Voltage: (k) => k.endsWith("_V"),
  Current: (k) => k.endsWith("_A"),
};
let category = "All simulations",
  signals = new Set(),
  favorites = false,
  list = false;
const entries = Object.entries(Studio.catalog).map(([id, [title, group]]) => {
  const run = library.find((r) => r.example === id);
  const tags = Object.keys(filters).filter((name) => run.names.some((k) => filters[name](k, run)));
  return { id, title, group, run, tags, duration: run.steps / run.hz };
});

// Keep library selections in the fragment so a comparison set can be
// reopened or shared without sending search terms to the local server.
function restoreFilters() {
  const params = new URLSearchParams(location.hash.slice(1));
  const group = params.get("group");
  category = entries.some((e) => e.group === group) ? group : "All simulations";
  signals = new Set(params.getAll("signal").filter((s) => Object.hasOwn(filters, s)));
  favorites = params.has("saved");
  $("search").value = params.get("q") || "";
  list = params.has("list");
  const order = params.get("order");
  $("order").value = ["name", "duration"].includes(order) ? order : "featured";
  render();
}
function saveFilters() {
  const params = new URLSearchParams();
  if (category !== "All simulations") params.set("group", category);
  for (const name of signals) params.append("signal", name);
  if ($("search").value) params.set("q", $("search").value);
  if ($("order").value !== "featured") params.set("order", $("order").value);
  const hash = [favorites && "saved", list && "list", params.toString()].filter(Boolean).join("&");
  if (location.hash.slice(1) !== hash) {
    history.replaceState(null, "", location.pathname + location.search + (hash ? "#" + hash : ""));
  }
}
const model = node("canvas"),
  base = node("canvas");
model.width = base.width = 680;
model.height = base.height = 405;
let renderer;
function preview(image) {
  if (image.firstChild) return;
  const canvas = node("canvas");
  canvas.width = model.width;
  canvas.height = model.height;
  const run = image.previewRun;
  renderer ??= new Studio.View(model, base);
  renderer.model(run);
  renderer.draw(run.frames[0], { preview: true });
  const paint = canvas.getContext("2d");
  paint.drawImage(base, 0, 0);
  paint.drawImage(model, 0, 0);
  canvas.setAttribute("aria-hidden", "true");
  image.append(canvas);
}
// A single preview is over a megabyte of pixels. Retain only cards near
// the viewport, reusing one 3D context for the entire library.
const observer = new IntersectionObserver((changes) => {
  for (const { target, isIntersecting } of changes) {
    if (isIntersecting) preview(target);
    else target.replaceChildren();
  }
}, { rootMargin: "500px 0px" });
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
  link.href = "/scene/" + item.id + location.hash;
  image.previewRun = item.run;
  if (item.run.previewStep != null) {
    const still = node("img");
    still.loading = "lazy";
    still.alt = "";
    still.title = "Path-traced preview · frame " + item.run.previewStep;
    still.onerror = () => {
      still.remove();
      observer.observe(image);
    };
    still.src = "/preview/" + item.id + ".jpg";
    image.append(still);
  } else {
    observer.observe(image);
  }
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
    return [e.id, e.title, e.group, e.run.instruction, ...e.run.names, ...e.run.actions, ...e.tags]
      .join(" ")
      .toLowerCase()
      .replaceAll("_", " ")
      .includes(query.replaceAll("_", " "));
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
  saveFilters();
  $("cards").classList.toggle("list", list);
  observer.disconnect();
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
window.addEventListener("hashchange", restoreFilters);
restoreFilters();
