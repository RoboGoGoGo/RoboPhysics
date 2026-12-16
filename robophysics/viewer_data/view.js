"use strict";
const $ = (id) => document.getElementById(id);
const { run: original, scenes } = JSON.parse($("data").textContent);
const live = scenes.length > 0;
const palette = ["#46d6ba", "#ffae52", "#70adff", "#e384ae", "#b294ff", "#fae17a"];
const clamp = (x, a, b) => Math.max(a, Math.min(x, b));
const fmt = (x) => (Math.abs(x) < 0.00005 ? "0" : Number(x.toFixed(4)).toString());
const text = (id, s) => ($(id).textContent = s);
const node = (tag, s) => Object.assign(document.createElement(tag), { textContent: s });
let baseline,
  run,
  key,
  frame,
  selected,
  playing = false,
  previous,
  busy = false;
let meshes = [],
  center,
  radius,
  floor,
  azimuth,
  elevation,
  zoom,
  xaxis,
  yaxis,
  zaxis,
  scale;
const gl = $("model").getContext("webgl2", { antialias: true });
if (!gl) {
  $("message").hidden = false;
  text("message", "Enable WebGL 2 in your browser for the 3D view.");
  throw new Error("WebGL 2 required");
}

// Rigid model matrices come from the same pose sample as the camera and contact data.
const program = gl.createProgram();
function shader(type, source) {
  const s = gl.createShader(type);
  gl.shaderSource(s, source);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
  gl.attachShader(program, s);
}
shader(
  gl.VERTEX_SHADER,
  `#version 300 es
layout(location=0) in vec3 xyz;
uniform mat3 rotation, projection;
uniform vec3 offset;
out vec3 point;
void main(){
  point=rotation*xyz+offset;
  gl_Position=vec4(projection*point,1.);
}`,
);
shader(
  gl.FRAGMENT_SHADER,
  `#version 300 es
precision highp float;
in vec3 point;
uniform vec3 color,eye;
out vec4 pixel;
void main(){
  vec3 n=normalize(cross(dFdx(point),dFdy(point)));
  vec3 light=normalize(vec3(-0.4,-0.55,1.));
  float diffuse=0.61+0.40*max(dot(n,light),0.)+0.09*n.z;
  float shine=pow(max(dot(n,normalize(light+eye)),0.),24.);
  float rim=1.-abs(dot(eye,n));
  pixel=vec4(color*diffuse+0.26*shine+0.12*rim*rim,1.);
}`,
);
gl.linkProgram(program);
if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
gl.useProgram(program);
gl.enable(gl.DEPTH_TEST);
const uniform = (name) => gl.getUniformLocation(program, name);
const matrix = (a, b, c) => [a[0], b[0], c[0], a[1], b[1], c[1], a[2], b[2], c[2]];
const mul = (v, s) => v.map((x) => x * s);
const sub = (a, b) => a.map((x, i) => x - b[i]);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
function buffer(target, data) {
  const b = gl.createBuffer();
  gl.bindBuffer(target, b);
  gl.bufferData(target, data, gl.STATIC_DRAW);
  return b;
}
function setup() {
  for (const m of meshes) {
    gl.deleteBuffer(m.vertices);
    gl.deleteBuffer(m.indices);
  }
  $("legend").replaceChildren();
  const lo = [Infinity, Infinity, Infinity],
    hi = lo.map((x) => -x);
  meshes = run.mesh.map(({ name, xyz, faces }, i) => {
    const color = palette[i % palette.length];
    const item = node("span", run.aliases[name] || name);
    item.style.setProperty("--color", color);
    $("legend").append(item);
    // Fit the orbit to the swept bounding boxes over the whole trajectory.
    const bounds = [0, 1, 2].map((j) => {
      const v = xyz.filter((_, k) => k % 3 === j);
      return [Math.min(...v), Math.max(...v)];
    });
    const midpoint = bounds.map(([l, h]) => (l + h) / 2),
      half = bounds.map(([l, h]) => (h - l) / 2);
    for (const f of run.frames) {
      const pose = f.poses[i];
      for (let j = 0; j < 3; j++) {
        const axis = pose.slice(3 + 3 * j, 6 + 3 * j);
        const c = pose[j] + dot(axis, midpoint),
          r = dot(axis.map(Math.abs), half);
        lo[j] = Math.min(lo[j], c - r);
        hi[j] = Math.max(hi[j], c + r);
      }
    }
    return {
      vertices: buffer(gl.ARRAY_BUFFER, new Float32Array(xyz)),
      indices: buffer(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(faces)),
      count: faces.length,
      rgb: color
        .slice(1)
        .match(/../g)
        .map((x) => parseInt(x, 16) / 255),
      midpoint,
      half,
    };
  });
  center = hi.map((x, i) => (x + lo[i]) / 2);
  floor = run.floor ?? lo[2];
  radius = Math.hypot(...sub(hi, lo)) / 2;
  home();
}
function home() {
  azimuth = run.task === "drawer" ? -2.25 : -1.08;
  elevation = 0.53;
  zoom = 1;
}
function fit(canvas) {
  const d = Math.min(2, devicePixelRatio);
  const w = Math.round(canvas.clientWidth * d),
    h = Math.round(canvas.clientHeight * d);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  return d;
}
function project(p) {
  const v = sub(p, center);
  return [$("model").width / 2 + scale * dot(xaxis, v), $("model").height / 2 - scale * dot(yaxis, v)];
}
function drawScene() {
  const d = fit($("model"));
  fit($("base"));
  fit($("overlay"));
  const w = $("model").width,
    h = $("model").height;
  scale = (zoom * Math.min(w, h) * 0.45) / radius;
  const a = Math.cos(azimuth),
    b = Math.sin(azimuth),
    c = Math.cos(elevation),
    s = Math.sin(elevation);
  xaxis = [-b, a, 0];
  yaxis = [-a * s, -b * s, c];
  zaxis = [c * a, c * b, s];
  const base = $("base").getContext("2d"),
    ctx = $("overlay").getContext("2d");
  base.clearRect(0, 0, w, h);
  ctx.clearRect(0, 0, w, h);

  const grid = 10 ** Math.floor(Math.log10(radius)) * 0.5;
  const gap = grid * Math.max(1, Math.round(radius / grid / 4));
  base.lineWidth = d;
  for (let i = -36; i <= 36; i++) {
    base.strokeStyle = i % 5 ? "#779abe25" : "#97b9d741";
    base.beginPath();
    for (const j of [0, 1]) {
      const p = [center[0], center[1], floor];
      p[j] += i * gap;
      p[1 - j] -= 36 * gap;
      base.moveTo(...project(p));
      p[1 - j] += 72 * gap;
      base.lineTo(...project(p));
    }
    base.stroke();
  }
  const f = run.frames[frame];
  gl.viewport(0, 0, w, h);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.uniformMatrix3fv(
    uniform("projection"),
    false,
    matrix(mul(xaxis, (2 * scale) / w), mul(yaxis, (2 * scale) / h), mul(zaxis, -0.5 / radius)),
  );
  gl.uniform3fv(uniform("eye"), zaxis);
  meshes.forEach((m, i) => {
    const pose = f.poses[i],
      rot = [3, 6, 9].map((k) => pose.slice(k, k + 3));
    const p = rot.map((axis, k) => pose[k] + dot(axis, m.midpoint));
    p[2] = floor;
    const [x, y] = project(p),
      r = scale * Math.max(...m.half) * 1.6;
    base.save();
    base.translate(x, y);
    base.scale(1, Math.max(0.15, s));
    const shade = base.createRadialGradient(0, 0, 0, 0, 0, r);
    shade.addColorStop(0, "#0308168c");
    shade.addColorStop(1, "#03081600");
    base.fillStyle = shade;
    base.fillRect(-r, -r, 2 * r, 2 * r);
    base.restore();
    gl.bindBuffer(gl.ARRAY_BUFFER, m.vertices);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.enableVertexAttribArray(0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.indices);
    gl.uniformMatrix3fv(uniform("rotation"), false, matrix(...rot));
    gl.uniform3fv(uniform("offset"), sub(pose.slice(0, 3), center));
    gl.uniform3fv(uniform("color"), m.rgb);
    gl.drawElements(gl.TRIANGLES, m.count, gl.UNSIGNED_INT, 0);
  });
  if ($("contacts").ariaPressed === "true")
    for (const hit of f.contacts) {
      const [x, y] = project(hit.point),
        len = Math.hypot(...hit.force);
      const v = mul(hit.force, (50 * d) / len);
      const u = dot(v, xaxis),
        t = -dot(v, yaxis);
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + u, y + t);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2 * d;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(x, y, 5 * d, 0, Math.PI * 2);
      ctx.fillStyle = "#ff674a";
      ctx.fill();
      ctx.stroke();
      if (Math.hypot(u, t) > 10 * d) {
        ctx.save();
        ctx.translate(x + u, y + t);
        ctx.rotate(Math.atan2(t, u));
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(-9 * d, -5 * d);
        ctx.lineTo(-9 * d, 5 * d);
        ctx.fillStyle = "#fff";
        ctx.fill();
        ctx.restore();
      }
    }
}

function chart() {
  const el = $("chart"),
    d = fit(el),
    ctx = el.getContext("2d"),
    w = el.width,
    h = el.height;
  const values = run.frames.map((f) => f.state[selected]);
  const goal = run.goal?.field === run.names[selected] ? run.goal : null;
  const low = Math.min(...values, goal ? goal.target - goal.tolerance : Infinity);
  const high = Math.max(...values, goal ? goal.target + goal.tolerance : -Infinity);
  const y = (v) => (high === low ? h / 2 : h - 6 * d - ((h - 12 * d) * (v - low)) / (high - low));
  const x = (i) => 5 * d + ((w - 10 * d) * i) / (values.length - 1);
  ctx.clearRect(0, 0, w, h);
  if (goal) {
    const top = y(goal.target + goal.tolerance);
    ctx.fillStyle = "#ffc07540";
    ctx.fillRect(0, top, w, Math.max(2 * d, y(goal.target - goal.tolerance) - top));
  }
  ctx.strokeStyle = "#65e1c2";
  ctx.lineWidth = 1.6 * d;
  ctx.beginPath();
  values.forEach((v, i) => ctx.lineTo(x(i), y(v)));
  ctx.stroke();
  ctx.fillStyle = "#fff";
  ctx.fillRect(x(frame), 0, d, h);
  text(
    "target",
    goal ? "Target " + goal.target + " ± " + goal.tolerance : "Range " + fmt(low) + " to " + fmt(high),
  );
}
function show(i) {
  frame = clamp(i, 0, run.frames.length - 1);
  const f = run.frames[frame];
  $("timeline").value = frame;
  $("prev").disabled = frame === 0;
  $("next").disabled = frame === run.frames.length - 1;
  text("clock", f.time.toFixed(3) + " s");
  text("step", "Frame " + frame + " / " + (run.frames.length - 1));
  text("reward", f.reward == null ? "" : "Reward " + fmt(f.reward));
  text("status", !run.goal ? "Unscored" : f.success ? "On target" : frame ? "Off target" : "Initial");
  $("status").classList.toggle("ok", Boolean(f.success));
  [...$("sensors").children].forEach((button, j) => {
    button.ariaPressed = String(selected === j);
    button.lastChild.textContent = fmt(f.state[j]);
  });
  $("forces").replaceChildren();
  if (!f.contacts.length) text("forces", "No active contacts at this sample");
  const alias = (k) => run.aliases[k] || k;
  for (const hit of f.contacts) {
    const row = node("div", "");
    row.className = "row";
    row.append(
      node("span", alias(hit.a) + " ← " + alias(hit.b)),
      node("b", fmt(Math.hypot(...hit.force)) + " N"),
    );
    $("forces").append(row);
  }
  run.actions.forEach((_, j) =>
    text("actual" + j, f.action ? fmt(f.action[j]) + " " + run.units[j] : "—"),
  );
  drawScene();
  chart();
}
function stop() {
  playing = false;
  text("play", frame === run.frames.length - 1 ? "Replay" : "Play");
  cancelAnimationFrame(previous);
}
function seek(i) {
  show(i);
  stop();
}
function play() {
  if (playing) {
    stop();
    return;
  }
  if (frame === run.frames.length - 1) show(0);
  playing = true;
  text("play", "Pause");
  let time = performance.now();
  const tick = (now) => {
    const period = 1000 / (run.hz * Number($("speed").value));
    const n = Math.floor((now - time) / period);
    if (n > 0) {
      show(frame + n);
      time += n * period;
    }
    if (frame === run.frames.length - 1) stop();
    else previous = requestAnimationFrame(tick);
  };
  previous = requestAnimationFrame(tick);
}
const sliders = [];
function load(data, name) {
  if (name !== key) baseline = data;
  run = data;
  key = name;
  $("scene").value = key;
  text("instruction", run.instruction);
  text("task", run.task);
  text("meta", run.device.toUpperCase() + "  ·  " + run.hz + " Hz  ·  Seed " + run.seed);
  $("timeline").max = run.frames.length - 1;
  selected = Math.max(0, run.names.indexOf(run.goal?.field));
  $("sensors").replaceChildren();
  run.names.forEach((name, i) => {
    const b = node("button", "");
    b.append(node("span", name), node("b", ""));
    b.onclick = () => {
      selected = i;
      show(frame);
    };
    $("sensors").append(b);
  });
  $("controls").replaceChildren();
  sliders.length = 0;
  run.actions.forEach((name, j) => {
    const row = node("div", "");
    row.className = "row control";
    const actual = node("output", "");
    actual.id = "actual" + j;
    row.append(node("span", name), actual);
    $("controls").append(row);
    if (!live) return;
    const input = document.createElement("input");
    Object.assign(input, {
      type: "range",
      min: run.low[j],
      max: run.high[j],
      step: "any",
      value: run.frames[1].action[j],
    });
    input.ariaLabel = "Constant " + name;
    const label = node("div", "");
    label.className = "control";
    input.oninput = () => (label.textContent = "Next run   " + fmt(+input.value) + " " + run.units[j]);
    input.oninput();
    sliders.push(input);
    $("controls").append(label, input);
  });
  setup();
  seek(0);
}
async function simulate(name, actions) {
  if (busy) return;
  stop();
  busy = true;
  $("buttons").inert = $("scene").disabled = true;
  $("message").hidden = false;
  text("message", "Running simulation…");
  try {
    const response = await fetch("/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, actions }),
    });
    if (!response.ok) throw Error("Simulation rejected. Check the controls.");
    const data = await response.json();
    if (!actions) baseline = data;
    load(data, name);
    $("message").hidden = true;
    play();
  } catch (e) {
    text("message", e.message);
    $("scene").value = key;
  } finally {
    busy = false;
    $("buttons").inert = $("scene").disabled = false;
  }
}
$("apply").onclick = () =>
  simulate(
    key,
    Array.from({ length: run.frames.length - 1 }, () => sliders.map((i) => Number(i.value))),
  );
$("reset").onclick = () => {
  load(baseline, key);
  play();
};
$("scene").onchange = (e) => simulate(e.target.value);
$("picker").hidden = scenes.length <= 1;
$("buttons").hidden = !live;
$("play").onclick = play;
$("timeline").oninput = (e) => seek(+e.target.value);
$("prev").onclick = () => seek(frame - 1);
$("next").onclick = () => seek(frame + 1);
$("home").onclick = () => {
  home();
  drawScene();
};
$("contacts").onclick = () => {
  const b = $("contacts");
  b.ariaPressed = String(b.ariaPressed !== "true");
  drawScene();
};
$("save").onclick = () => {
  const json = JSON.stringify(run.frames.slice(1).map((f) => f.action));
  const link = document.createElement("a");
  link.download = "actions.json";
  link.href = URL.createObjectURL(new Blob([json], { type: "application/json" }));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
const overlay = $("overlay");
let drag;
overlay.onpointerdown = (e) => {
  overlay.setPointerCapture(e.pointerId);
  drag = [e.clientX, e.clientY, azimuth, elevation];
};
overlay.onpointermove = (e) => {
  if (!overlay.hasPointerCapture(e.pointerId)) return;
  azimuth = drag[2] - (e.clientX - drag[0]) * 0.009;
  elevation = clamp(drag[3] + (e.clientY - drag[1]) * 0.009, 0.04, 1.56);
  drawScene();
};
overlay.onwheel = (e) => {
  e.preventDefault();
  zoom = clamp(zoom * Math.exp(-e.deltaY * 0.001), 0.3, 5);
  drawScene();
};
document.addEventListener("keydown", (e) => {
  if (e.target !== document.body) return;
  if (e.code === "Space") {
    e.preventDefault();
    play();
  }
  if (e.code === "ArrowLeft") seek(frame - 1);
  if (e.code === "ArrowRight") seek(frame + 1);
});
const initial =
  scenes.length === 1
    ? "custom"
    : { "powered-tap": "station", "slide-push": "push" }[original.task] || original.task;
for (const s of scenes) $("scene").add(new Option(s[0].toUpperCase() + s.slice(1), s));
load(original, initial);
new ResizeObserver(() => {
  drawScene();
  chart();
}).observe($("viewport"));
