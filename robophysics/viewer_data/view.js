const $ = (id) => document.getElementById(id);
const text = (id, value) => {
  $(id).textContent = value;
};
const node = (tag, content, cls = "") =>
  Object.assign(document.createElement(tag), { textContent: content, className: cls });
const { run: original, scenes, comparison } = Studio.data;
const { clamp, dot, mul, catalog } = Studio;
const { saved, icon } = UI;
const key = original.example || "custom",
  live = scenes.length > 0,
  library = scenes.length > 1;
const display = new Studio.View($("model"), $("base"));
const overlay = $("overlay");
let run = original,
  frame = 0,
  selected = 0,
  playing = false,
  animation,
  busy = false;
const experiment = !!original.frames[0].vertices;
const elastic = !!original.frames[0].stress;
const thermal = !!original.frames[0].temperature;
let fieldRange;
const illustrated = Object.hasOwn(Studio.featured, original.example);
let mode = illustrated ? "illustrated" : "collision",
  focus = null;
const muted = new Set();
const pressed = (id) => $(id).getAttribute("aria-pressed") === "true";
const press = (id, on) => $(id).setAttribute("aria-pressed", String(on));
const alias = (name) => (Object.hasOwn(run.aliases, name) ? run.aliases[name] : name);
const fmt = (x) => (Math.abs(x) < 1e-8 ? "0" : Number(x.toPrecision(4)).toString());
const label = (name) => name.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
const sensorNames = {
  on_course: "Distance and yaw goal",
  joint_error_pct: "Largest joint error relative to range",
  forward_mm: "Crate advance",
  warm_a_K: "Warm tip A",
  warm_b_K: "Warm tip B",
  second_a_K: "Second tip A",
  second_b_K: "Second tip B",
  warm_gap_K: "Warm tip difference",
  second_gap_K: "Second tip difference",
  start_gap_K: "Initial contrast",
  fraction_a_pct: "Effusivity fraction A",
  fraction_b_pct: "Effusivity fraction B",
  bare_K: "Bare core",
  coated_K: "Coated core",
  bare_skin_K: "Bare surface cell",
  coating_K: "Coating surface cell",
  core_gap_K: "Core difference",
  head_mm: "Heater center",
  track_K: "Sensor at 70 mm",
  hottest_K: "Hottest point",
  first_K: "Sensor at 9 mm",
  passive_K: "Passive tip",
  forced_K: "Front tip",
  cooling_K: "Tip difference",
  center_K: "Trace center",
  peak_K: "Highest temperature",
  trip_s: "Cutoff time",
  heat_J: key === "heatgrip" ? "Heat per finger" : key === "heatbend" ? "Heat per strip" : "Thermal energy change",
  supplied_J: key === "heatgrip" ? "Input per finger" : key === "heatbend" ? "Input per strip" : "Input energy",
  rejected_J: "Heat removed",
  uniform_mm: "Uniform tip lift",
  top_K: "Top cell",
  base_K: "Bottom cell",
  finger_K: "Finger temperature",
  free_mm: "Free tip travel",
  braking_Nm: "Brake torque",
  turns: "Total revolutions",
  kinetic_J: "Rotational energy",
  friction_J: "Friction work",
  rotor_K: "Rotor contact cell",
  lining_K: "Lining contact cell",
  lining_rise_K: "Peak lining rise",
  probe_m_s: "Probe velocity",
  root_uNms: "Impulse about the root",
  diverted_mm: "Water displacement X",
  compression_mm: "Stop compression",
  apparent_g: "40 ms scale reading",
  estimated_g: "Mass from motion",
  observed: "Estimate available",
  water_shift_mm: "Water center rise",
  pad_shift_mm: "Pad center rise",
  plate_mm: "Plate travel",
  apex_mm: "Peak water rise",
  dry_mm: "Dry tip lift",
  wet_mm: "Wet tip lift",
  gap_tip_mm: "Tip height difference",
  blade_mm: "Blade tip travel",
  lag_mm: "Blade tip lag",
  chamber_kPa: "Chamber pressure (abs.)",
  second_kPa: key === "compressor" ? "Tank pressure (abs.)" : "Second pressure (abs.)",
  air_K: "Gas temperature",
  second_K: key === "compressor" ? "Tank temperature" : "Second temperature",
  piston_m_s: "Piston velocity",
  flow_g_s: {
    meterout: "Exhaust flow",
    compressor: "Delivery flow",
    vacuum: "Suction flow",
    tandem: "Transfer flow",
    cushion: "Bleed flow",
    airclamp: "Net flow into chamber",
  }[key] || "Supply flow",
  cooled_mm: "Cooled piston height",
  thrust_N: "Net pressure force",
  suction_N: "Suction force",
  recoil_m_s: "Peak recoil speed",
  impact_mJ: "End stop loss",
  mass_g: "Total air mass",
  follower_mm: "Follower travel",
  pumped_mg: "Air added to tank",
  wall_mJ: "Heat into gas",
  grip_N: key === "airclamp" ? "Pad reaction" : key === "heatgrip" ? "Force per finger" : "Mean load per jaw",
  weight_N: "Pad weight",
  loss_mJ: key === "wetbeam" ? "Wet beam loss" : "Material loss",
  fade_N: "Drop from peak",
  fast_deg: "Fast rod angle",
  slow_deg: "Slow rod angle",
  fast_mNm: "Fast rod torque",
  slow_mNm: "Slow rod torque",
  excess_mNm: "Peak torque difference",
  extension_mm: "Extension",
  elastic_mm: key === "rebound" ? "Blue clearance" : "Blue tip drop",
  relaxing_mm: key === "rebound" ? "Gold clearance" : "Gold tip drop",
  elastic_peak_mm: "Blue rebound height",
  relaxing_peak_mm: "Gold rebound height",
  difference_mm: key === "airspring" ? "Height difference" : "Rebound difference",
  elastic_mJ: "Blue beam energy",
  dent_mm: "Visible dent depth",
  peak_dent_mm: "Deepest dent",
  stored_mJ: "Stored energy",
  conversion_mJ: "Work from current",
  voltage_V: "Supply voltage",
  emf_V: "Back EMF",
  left_A: "Left current",
  right_A: "Right current",
  left_rad_s: "Left wheel speed",
  right_rad_s: "Right wheel speed",
  forward_mm: "Position X",
  side_mm: "Position Y",
  heading_deg: "Heading",
  miss_mm: "Target distance",
  peak_A: "Peak current",
  coil_mJ: "Winding heat",
  load_mJ: "Load energy",
  output_V: "Load voltage",
  capacitor_V: "Capacitor voltage",
  capacitor_mJ: "Capacitor energy",
  recovered_mJ: "Peak recovered energy",
  plunger_mm: "Plunger travel",
  coil_N: "Coil force",
  rise_mm: "Lift height",
  potential_mJ: "Potential change",
  body_deg: "Body rotation",
  body_rad_s: "Body speed",
  link_deg: "Arm angle",
  command_deg: "Command",
  peak_link_deg: "Peak arm angle",
  spring_Nm: "Shaft torque",
  tracking_deg: "Error incl. overshoot",
  drive_N: "Driving force",
  work_mJ: run.names.includes("chamber_kPa") ? "Work by load" : "Input work",
  heat_mJ: "Dissipation",
  output_mm: "Response",
  peak_motion_mm: "Peak amplitude",
  bare_mm: "Bare carriage",
  aux_mm: "Absorber mass",
  bare_rms_mm: "Bare RMS",
  fitted_rms_mm: "Fitted RMS",
  reduction_pct: "RMS reduction",
  first_mm: "First mass",
  mid_mm: "Center mass",
  twist_deg: key === "twistflow" ? "Top twist" : "Relative angle",
  peak_twist_deg: "Peak angle",
  heave_mm: "Center travel",
  peak_acceleration: "Peak acceleration",
  mount_mm: "Mount travel",
  motor_rad_s: "Drive speed",
  wheel_rad_s: "Flywheel speed",
  torque_Nm: "Applied torque",
  wet_N: "Net water force",
  peak_wet_N: "Peak water force",
  transfer_mNs: "Net water impulse",
  dilation_pct: "Volume change",
  striker_m_s: "Striker speed X",
  water_m_s: "Mean water speed X",
  yaw_deg: key === "team_push" ? "Crate yaw" : "Paddle rotation",
  angular_uNms: "Angular impulse",
  turn_rad_s: "Paddle speed",
  film_mm: "Center travel",
  film_m_s: "Center speed",
  solid_mm: "Body height",
  low_mm: "Lowest center",
  upward_N: "Water force Z",
  pitch_deg: "Float pitch",
  max_pitch_deg: "Peak tilt",
  driver_mm: "Driver travel",
  driver_m_s: "Driver speed",
  drag_mNs: "Opposing impulse",
  receiver_mm: "Receiver travel",
  received_mNs: "Receiver impulse X",
  tension_N: "Highest tension",
  peak_tension_N: "Peak tension so far",
  strain_pct: "Largest axial strain",
  anchor_N: "Sum of pin loads",
  support_N: key === "forcehold" ? "Upward jaw force" : "Net upward support",
  guide_N: "Guide load",
  left_mm: "Left height",
  right_mm: "Right height",
  imbalance_mm: "Left minus right",
  sag_mm: "Center drop",
  amplitude_mm: "Peak amplitude",
  minimum_mm: "Lowest right height",
  bend_mm: key === "heatbend" ? "Bonded tip lift" : "Center lag",
  tow_mm: "Load travel",
  payload_mm: "Payload height",
  offset_mm: "Side offset",
  stress_kPa: "Peak von Mises stress",
  compression_pct: "Shortening",
  sliding_N: "Sliding face load",
  bonded_N: "Bonded face load",
  rubber_N: "Rubber load",
  foam_N: "Foam load",
  difference_N: "Load difference",
  shear_N: "Shear force",
  top_shift_mm: "Top face travel",
  slip_mm: "Relative slip",
  bow_mm: "Midpoint deflection",
  probe_mm: "Probe travel",
  clearance_mm: "Bottom clearance",
  gap_mm: "Finger gap",
  carriage_mm: key === "wetpaddle" ? "Carriage travel" : "Carriage lift",
  vertical_m_s: key === "pinch" ? "Carriage speed" : "Vertical speed",
  centroid_mm: "Center of mass X",
  bed_height_mm: "Highest surface",
  peak_N: key === "hammer" ? "Peak stop load" : "Peak tool load",
  total_g: "Grain mass",
  delivered_g: "Mass past mark",
  dispensed_g: "Dispensed mass",
  fines: "Small beads below",
  oversize: "Large beads below",
  depth_mm: "Probe travel",
  runout_mm: "Leading bead X",
  exchanged: "Beads across center",
  right_count: "Right bin count",
  mean_lift_mm: "Mean bead height",
  center_mm: "Water center X",
  center_crest_mm: "Center crest",
  crest_mm: "Highest particle",
  right_ml: "Right half volume",
  speed_m_s: "Peak speed",
  water_ml: "Total water",
  stream_mm: "Stream center X",
  circulation: "Specific angular momentum",
  reaction_N: "Reaction force",
  center_height_mm: "Center height",
  deflection_mm: "Deflection",
  mean_height_mm: "Average height",
  edge_mm: ["liftfilm", "shield"].includes(key) ? "Mean edge travel" : "Moving edge X",
  tip_mm: "End height",
  span_mm: "Span",
  kinetic_mJ: "Kinetic energy",
  energy_mJ: key === "ringdown" ? "Gold beam energy" : "Mechanical energy",
  twist_rad: "Twist",
  smooth_mm: "Smooth sled",
  medium_mm: "Medium sled",
  rough_mm: "Rough sled",
  base_mm: "Base travel",
  top_mm: "Top block height",
  height_mm: "Height",
  position_mm: "Position X",
  fallen: "Tipped past 30°",
  axis_z: "Y axis vertical component",
  beam_deg: "Beam angle",
  driver_rad: "Large gear",
  output_rad: "Small gear",
  dial_rad: "Dial angle",
  heat_W: "Heat transfer",
  fuel_J: "Fuel remaining",
  air_L_s: "Airflow",
  valve_rad: "Valve angle",
  supply_ml: "Supply",
  flow_ml_s: "Water flow",
  pressure_Pa: "Pump pressure rise",
  power_W: "Hydraulic power",
  key_mm: "Key travel",
  engaged: "Catch engaged",
  opened: key === "cutout" ? "Circuit" : "Valve switch",
  "joints.0": "Base angle",
  "joints.1": "Extension",
  "pose.0": "Cart position",
  "pose.1": "Swing angle",
  "rates.0": "Cart speed",
  "rates.1": "Swing rate",
  load_N: key === "soft_landing" ? "Pad force" : key === "softscale" ? "Tared support force" : "Scale load",
  shaft_rad: "Shaft angle",
  stroke_mm: key === "press" ? "Platen travel" : "Piston position",
  tilt_deg: "Pendulum angle",
  swing_rad_s: "Angular velocity",
  roller_rad: "Roller angle",
  spin_rad_s: key === "brakeheat" ? "Flywheel speed" : "Roller speed",
  shaft_rad_s: "Shaft speed",
  "position.0": "Lateral travel",
  "position.1": "Forward travel",
  "striker.0": "Striker X",
  "striker.1": "Striker Y",
  "striker.2": "Striker Z",
  left_N: key === "team_push" ? "Left forward force" : "Left pad",
  right_N: key === "team_push" ? "Right forward force" : "Right pad",
  contact_N: "Contact force",
  closure_m: "Closure",
  angle_rad: "Door angle",
  joint_rad: "Arm angle",
  travel_m: "Travel",
  travel_mm: "Travel",
  current_A: key === "cutout" ? "Trace current" : "Motor current",
  temperature_K: "Temperature",
  volume_ml: "Volume",
  slide_m: "Slide",
  "height.0": "Parcel X",
  "height.1": "Parcel Y",
  "height.2": key === "curved_pick" ? "Ball height" : "Parcel height",
  "joints.0": "Lift travel",
  "joints.1": "Finger 1 travel",
  "joints.2": "Finger 2 travel",
  "joints.3": "Finger 3 travel",
  winding_temperature: "Winding temperature",
  rotor_q: "Rotor angle",
  rotor_v: "Rotor speed",
  "center.0": key === "jaw_center" ? "Block offset" : "Ball X",
  "center.1": key === "jaw_center" ? "Block Y" : "Ball Y",
  "center.2": key === "jaw_center" ? "Block height" : "Ball height",
  "jaw.0": "Left travel",
  "jaw.1": "Right travel",
  "tool_load.0": "Tool force X",
  "tool_load.1": "Tool force Y",
  "tool_load.2": "Tool force Z",
  "tool_load.3": "Tool moment X",
  "tool_load.4": "Tool moment Y",
  "tool_load.5": "Tool moment Z",
  vacuum_Pa: "Vacuum",
  motor_N: "Motor force",
  carriage: "Carriage travel",
  command: "Target travel",
  lift: "Cup travel",
  height: "Ram height",
  "ball.0": "Ball X",
  "ball.1": "Ball Y",
  "ball.2": "Ball Z",
};
const signal = (name) => (run.example ? sensorNames[name] || label(name) : name);
function unit(name) {
  if (!run.example) return "";
  if (name.startsWith("tool_load.")) return Number(name.split(".")[1]) < 3 ? " N" : " N m";
  if (/^(center|jaw|height)\./.test(name) || ["height", "carriage", "command", "lift"].includes(name)) return " m";
  if (/^(ball|striker|position)\./.test(name) || name === "slide") return " m";
  if (name === "joints.0" || name === "pose.1") return " rad";
  if (name === "joints.1" || name === "pose.0") return " m";
  if (name === "peak_acceleration") return " m/s²";
  if (name.endsWith("_Nm")) return " N m";
  if (name.endsWith("_mNm")) return " mN m";
  if (name.endsWith("_mNs")) return " mN s";
  if (name.endsWith("_uNms")) return " µN m s";
  if (name.endsWith("_pct")) return "%";
  if (name.endsWith("_m_s")) return " m/s";
  if (name === "circulation") return " m²/s";
  if (name === "on_course" || name === "axis_z" || name === "right_count") return "";
  if (name === "rates.0") return " m/s";
  if (name === "flow_ml_s") return " mL/s";
  if (name === "flow_g_s") return " g/s";
  if (name === "air_L_s") return " L/s";
  if (name.endsWith("_rad_s") || name === "rates.1") return " rad/s";
  if (name.endsWith("_deg")) return "°";
  if (name === "speed") return ["station", "door"].includes(key) ? " rad/s" : " m/s";
  if (name === "angle") return " rad";
  if (name.endsWith("_ml")) return " mL";
  return name.includes("_") ? " " + name.split("_").at(-1) : "";
}
function readingAt(f, i) {
  if (key === "heatprobe" && run.names[i].startsWith("fraction_") && !f.state[run.names.indexOf("observed")])
    return null;
  if (key === "cutout" && run.names[i] === "trip_s" && !f.state[run.names.indexOf("opened")])
    return null;
  if (key === "softscale" && run.names[i] === "estimated_g" && !f.state[run.names.indexOf("observed")])
    return null;
  return f.state[i];
}
function measured(i, v) {
  if (v == null) return key === "heatprobe" ? "Low contrast" : "Waiting";
  if ((key === "softscale" || key === "heatprobe") && run.names[i] === "observed") return v ? "Yes" : "No";
  if (run.example && run.names[i] === "pressed") return v ? "Closed" : "Open";
  if (run.example && run.names[i] === "engaged") return v ? "Yes" : "No";
  if (run.example && run.names[i] === "opened") return v ? "Open" : "Closed";
  return fmt(v) + unit(run.names[i]);
}
function fit(canvas) {
  const d = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(canvas.clientWidth * d)),
    h = Math.max(1, Math.round(canvas.clientHeight * d));
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  return d;
}
function draw() {
  fit($("base"));
  fit($("model"));
  const d = fit(overlay),
    ctx = overlay.getContext("2d"),
    f = run.frames[frame];
  const collision = experiment || mode === "collision";
  display.draw(f, {
    grid: pressed("grid"),
    field: pressed("stress") ? f.stress || f.temperature : null,
    range: fieldRange,
    muted: collision ? muted : null,
    focus: collision ? focus : null,
  });
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (!pressed("contacts")) return;
  for (const hit of f.contacts) {
    const [x, y] = display.project(hit.point),
      length = Math.hypot(...hit.force);
    if (!length) continue;
    const v = mul(hit.force, (51 * d) / length),
      u = dot(v, display.right),
      t = -dot(v, display.up);
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(Math.atan2(t, u));
    ctx.scale(d, d);
    const end = Math.hypot(u, t) / d;
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = "white";
    ctx.fillStyle = "#de4334";
    if (end > 12) {
      ctx.beginPath();
      ctx.moveTo(0, 2);
      ctx.lineTo(end - 9, 2);
      ctx.lineTo(end - 9, 6);
      ctx.lineTo(end, 0);
      ctx.lineTo(end - 9, -6);
      ctx.lineTo(end - 9, -2);
      ctx.lineTo(0, -2);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(0, 0, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }
}
function model(next = mode) {
  const camera = next !== mode && experiment ? [display.yaw, display.pitch, display.zoom] : null;
  mode = next;
  display.model(run, mode);
  if (camera) [display.yaw, display.pitch, display.zoom] = camera;
  else $("view").value = "orbit";
  press("illustrated", mode === "illustrated");
  press("collision", mode === "collision");
  text(
    "caption",
    experiment && mode === "collision"
      ? "Mesh shows the recorded geometry and individual particles. Model adds illustrative surfaces and hardware."
      : elastic && mode === "field"
      ? "Stress shows von Mises stress in the element under each face. Peak stress also includes interior elements."
      : thermal && mode === "field"
      ? "Temperature maps the simulated cells in kelvin. The scale stays fixed across both trials. Choose Model to see the parts."
      : experiment
      ? "RoboAssets hardware follows recorded motion. Choose Mesh for solver geometry and particles."
      : mode === "illustrated"
      ? "RoboAssets hardware follows recorded poses. Choose Collisions for the simulated shapes."
      : "Collision shapes from the physics model. Select Contacts to inspect individual bodies and forces.",
  );
  draw();
}
function chart() {
  if ($("signals").hidden) return;
  const el = $("chart"),
    d = fit(el),
    ctx = el.getContext("2d");
  const w = el.width / d,
    h = el.height / d;
  const name = run.names[selected],
    goal = run.goal?.field === name ? run.goal : null;
  let lo = goal ? goal.target - goal.tolerance : Infinity,
    hi = goal ? goal.target + goal.tolerance : -Infinity;
  const sample = (f) => {
    const v = readingAt(f, selected);
    if (v == null) return null;
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
    return v;
  };
  const values = run.frames.map(sample);
  // Both recordings share a reset and a control clock. Imported files can
  // end earlier or later, so draw only the overlapping reference samples.
  const reference = run !== original && $("trace").checked
    ? original.frames.slice(0, values.length).map(sample) : [];
  const y = (v) => (hi === lo ? h / 2 : h - 8 - ((h - 16) * (v - lo)) / (hi - lo));
  const x = (i) => 5 + ((w - 10) * i) / (values.length - 1);
  ctx.setTransform(d, 0, 0, d, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = "#dfe6ef";
  ctx.lineWidth = 1;
  for (let i = 0; i < 4; i++) {
    const line = 8 + ((h - 16) * i) / 3;
    ctx.beginPath();
    ctx.moveTo(0, line);
    ctx.lineTo(w, line);
    ctx.stroke();
  }
  if (goal) {
    const top = y(goal.target + goal.tolerance);
    ctx.fillStyle = "#1fa97430";
    ctx.fillRect(0, top, w, Math.max(2, y(goal.target - goal.tolerance) - top));
  }
  ctx.lineJoin = "round";
  if (reference.length) {
    ctx.beginPath();
    ctx.setLineDash([5, 4]);
    reference.forEach((v, i) => {
      if (v != null) ctx.lineTo(x(i), y(v));
    });
    ctx.strokeStyle = "#b54d18";
    ctx.lineWidth = 1.75;
    ctx.stroke();
    ctx.setLineDash([]);
    if (reference[frame] != null) {
      ctx.beginPath();
      ctx.arc(x(frame), y(reference[frame]), 3.5, 0, 2 * Math.PI);
      ctx.fillStyle = "#b54d18";
      ctx.fill();
    }
  }
  ctx.beginPath();
  values.forEach((v, i) => {
    if (v != null) ctx.lineTo(x(i), y(v));
  });
  ctx.strokeStyle = "#2460da";
  ctx.lineWidth = 2;
  ctx.stroke();
  const px = x(frame);
  ctx.fillStyle = "#2561da";
  ctx.fillRect(px - 0.55, 1, 1.1, h - 2);
  if (values[frame] != null) {
    ctx.beginPath();
    ctx.arc(px, y(values[frame]), 4.5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
  text("metric", signal(name));
  text("reading", measured(selected, values[frame]));
  const before = reference[frame];
  text("reference", frame < reference.length ? measured(selected, before) : "");
  const delta = values[frame] - before;
  const deltaUnit = unit(name) === "%" ? " pp" : unit(name);
  text("delta", before == null || values[frame] == null ? "" :
    "Δ " + (delta > 1e-8 ? "+" : "") + fmt(delta) + deltaUnit);
  text(
    "target",
    goal
      ? `Target ${goal.target} ± ${goal.tolerance}${unit(name)}`
      : `${fmt(lo)} to ${fmt(hi)}${unit(name)}`,
  );
  $("target").classList.toggle("target", !!goal);
}
function contactList() {
  const hits = run.frames[frame].contacts;
  $("forces").replaceChildren();
  if (!hits.length) text("forces", "No active contacts at this frame.");
  for (const hit of hits) {
    const row = node("div", "", "reading");
    row.append(
      node("span", alias(hit.a) + " ← " + alias(hit.b)),
      node("strong", fmt(Math.hypot(...hit.force)) + " N"),
    );
    $("forces").append(row);
  }
}
function bodies() {
  for (const [i, m] of run.mesh.entries()) {
    const entry = node("label", ""),
      box = node("input", ""),
      color = node("span", "", "swatch");
    box.type = "checkbox";
    box.checked = true;
    color.style.background = m.color || Studio.palette[i % Studio.palette.length];
    box.onchange = () => {
      if (box.checked) muted.delete(i);
      else muted.add(i);
      if (!experiment && mode !== "collision") model("collision");
      else draw();
    };
    entry.onpointerenter = () => {
      focus = i;
      if (experiment || mode === "collision") draw();
    };
    entry.onpointerleave = () => {
      focus = null;
      if (experiment || mode === "collision") draw();
    };
    entry.append(color, node("span", alias(m.name)), box);
    $("bodies").append(entry);
  }
}
function show(i) {
  const last = run.frames.length - 1;
  frame = clamp(i, 0, last);
  const f = run.frames[frame];
  $("timeline").value = frame;
  $("timeline").style.setProperty("--progress", (100 * frame) / last + "%");
  $("prev").disabled = frame === 0;
  $("next").disabled = frame === last;
  text("clock", f.time.toFixed(run.hz > 100 ? 3 : 2) + " s");
  text("step", `Frame ${frame} / ${last}`);
  const waiting = key === "softscale" && !f.state[run.names.indexOf("observed")];
  text("reward", f.reward == null || waiting ? "" : "Reward " + fmt(f.reward));
  text("status", !run.goal ? "Unscored" : waiting ? "Waiting" : f.success ? "On target" : frame ? "Off target" : "Initial");
  $("status").className = f.success ? "ok" : frame && run.goal && !waiting ? "miss" : "";
  [...$("sensors").children].forEach((btn, j) => {
    btn.setAttribute("aria-pressed", String(selected === j));
    btn.lastChild.textContent = measured(j, readingAt(f, j));
  });
  run.actions.forEach((_, j) => text("actual" + j, f.action ? fmt(f.action[j]) + " " + run.units[j] : "—"));
  if (!$("contact").hidden) contactList();
  draw();
  chart();
}
function playLabel() {
  const name = playing ? "Pause" : frame === run.frames.length - 1 ? "Replay" : "Play";
  $("play").replaceChildren(icon(playing ? "pause" : "play"));
  $("play").setAttribute("aria-label", name);
  $("play").title = name + " (Space)";
}
function stop() {
  playing = false;
  cancelAnimationFrame(animation);
  playLabel();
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
  playLabel();
  let time = performance.now();
  const tick = (now) => {
    const period = 1000 / (run.hz * Number($("speed").value));
    const n = Math.floor((now - time) / period);
    if (n > 0) {
      show(frame + n);
      time += n * period;
    }
    if (frame === run.frames.length - 1) stop();
    else animation = requestAnimationFrame(tick);
  };
  animation = requestAnimationFrame(tick);
}
function fields(container, action, phase) {
  container.replaceChildren();
  return run.actions.map((name, i) => {
    const input = node("input", ""),
      value = node("input", "");
    const step = run.units[i] === "doses" ? 1 : "any";
    const range = { min: run.low[i], max: run.high[i], step, value: action[i] };
    Object.assign(input, { type: "range", ...range });
    Object.assign(value, { type: "number", ...range, required: true });
    input.setAttribute("aria-label", phase + name);
    value.setAttribute("aria-label", phase + name + " in " + run.units[i]);
    input.oninput = () => {
      value.value = clamp(Number(Number(input.value).toPrecision(5)), run.low[i], run.high[i]);
    };
    value.oninput = () => {
      input.value = value.value;
    };
    const line = node("div", "", "row field");
    line.append(node("span", name), value, node("span", run.units[i]));
    container.append(line, input);
    return value;
  });
}
function switchControls() {
  $("cut").disabled = $("later").disabled = $("later").hidden = !$("switch").checked;
}
function controls() {
  $("actual").replaceChildren();
  run.actions.forEach((name, i) => {
    const row = node("div", "", "reading"),
      actual = node("strong", "");
    actual.id = "actual" + i;
    row.append(node("span", name), actual);
    $("actual").append(row);
  });
  if (!live) return;
  const actions = run.frames.slice(1).map((f) => f.action);
  const changes = actions.flatMap((a, i) =>
    i && a.some((v, j) => v !== actions[i - 1][j]) ? [i] : [],
  );
  const n = actions.length;
  // Reproduce any two-stage preset exactly. Don't silently approximate a
  // longer imported schedule when preparing the input editor.
  text("next-run", changes.length > 1
    ? "This recording has multiple changes. The editor starts with just its first input."
    : "Run " + n + (n === 1 ? " step" : " steps") + " from the initial state.");
  $("switch-row").hidden = n === 1;
  $("switch").checked = changes.length === 1;
  $("cut").max = n - 1;
  $("cut").value = changes.length === 1 ? changes[0] : Math.ceil(n / 2);
  switchControls();
  const initial = fields($("fields"), actions[0], "Initial ");
  const later = fields($("later"), actions.at(-1), "Later ");
  return () => {
    const cut = $("switch").checked ? Number($("cut").value) : n;
    return actions.map((_, i) => (i < cut ? initial : later).map((input) => Number(input.value)));
  };
}
let readControls;
function load(data) {
  stop();
  run = data;
  $("baseline").hidden = run === original;
  $("trace").checked = true;
  $("trial").hidden = run === original && !comparison;
  text("trial", run === original ? comparison?.label || "" : "Restore original");
  if (elastic) {
    // Keep the stress scale fixed across both runs and specimens.
    const index = run.names.indexOf("stress_kPa");
    const peak = Math.max(0.01, ...run.frames.map((f) => f.state[index]),
      ...original.frames.map((f) => f.state[index]));
    const step = 10 ** (Math.floor(Math.log10(peak)) - 1);
    fieldRange = [0, Math.ceil(peak / step) * step];
  } else if (thermal) {
    let low = Infinity, high = -Infinity;
    for (const trial of new Set([original, run]))
      for (const f of trial.frames)
        for (const values of Object.values(f.temperature))
          for (const t of values) {
            if (t < low) low = t;
            if (t > high) high = t;
          }
    const step = high - low < 5 ? 0.1 : 1;
    const start = Math.floor(low / step) * step;
    fieldRange = [start, Math.max(start + step, Math.ceil(high / step) * step)];
  }
  if (fieldRange) {
    $("stress-key").querySelector("span").textContent = fmt(fieldRange[0]);
    text("stress-limit", fmt(fieldRange[1]));
  }
  frame = 0;
  $("error").hidden = true;
  $("timeline").max = run.frames.length - 1;
  text("duration", "/ " + run.frames.at(-1).time.toFixed(run.hz > 100 ? 3 : 2) + " s");
  const first = run.frames.findIndex((f) => f.contacts.length > 0);
  $("jump").disabled = first < 0;
  $("jump").onclick = () => seek(first);
  readControls = controls();
  model();
  seek(0);
}
function error(msg) {
  $("error").hidden = false;
  text("error", msg);
}
async function simulate(actions) {
  if (busy) return;
  if (
    !Array.isArray(actions) ||
    actions.length < 1 ||
    actions.length > run.steps ||
    actions.some(
      (row) =>
        !Array.isArray(row) ||
        row.length !== run.actions.length ||
        row.some((v, i) => !Number.isFinite(v) || v < run.low[i] || v > run.high[i]),
    )
  ) {
    return error(`Expected 1–${run.steps} rows of ${run.actions.length} bounded numeric input(s).`);
  }
  stop();
  busy = true;
  $("trial").disabled = $("editor").inert = $("transport").inert = $("scene").disabled = true;
  $("message").hidden = false;
  text("message", "Running simulation…");
  try {
    const response = await fetch("/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: key, actions }),
    });
    if (!response.ok) throw Error("Simulation failed. Check the input ranges.");
    load(await response.json());
    $("signals-tab").click();
    play();
  } catch (e) {
    error(e.message);
  } finally {
    busy = false;
    $("trial").disabled = $("editor").inert = $("transport").inert = $("scene").disabled = false;
    $("message").hidden = true;
  }
}

function savedState() {
  press("bookmark", saved.has(key));
  $("bookmark").lastElementChild.textContent = saved.has(key) ? "Saved" : "Save";
  text("n-saved", saved.size || "");
}
if (library) {
  $("nav").hidden = $("bookmark").hidden = $("picker").hidden = $("back").hidden = false;
  $("kind").hidden = true;
  $("brand").href = "/library";
  $("back").href = "/library" + location.hash;
  $("bookmark").onclick = () => {
    UI.bookmark(key);
    savedState();
  };
  savedState();
  for (const s of scenes) $("scene").add(new Option(catalog[s]?.[0] || s, s));
  $("scene").value = key;
  $("scene").onchange = () => {
    location.href = "/scene/" + encodeURIComponent($("scene").value) + location.hash;
  };
} else {
  text("kind", live ? "Local simulation" : "Offline replay");
  if (!live) $("local").hidden = true;
}
$("editor").hidden = !live;
$("models").hidden = !illustrated || elastic || thermal;
if (experiment && illustrated) {
  $("collision").lastChild.textContent = "Mesh";
  $("collision").title = "Inspect recorded shapes and particles";
  if (elastic || thermal) {
    $("shape").lastChild.textContent = "Model";
    $("stress").before($("collision"));
  }
}
if (!illustrated || experiment) text("geometry", "Check a body to show its geometry.");
function showField(active) {
  press("shape", !active);
  press("stress", active);
  $("stress-key").hidden = !active;
  const next = active ? "field" : "illustrated";
  if (mode !== next) model(next);
}
if (elastic || thermal) {
  $("material-mode").hidden = false;
  $("stress-key").querySelector("i").style.background = "linear-gradient(to right," + Studio.fieldColors.join(",") + ")";
  $("shape").onclick = () => showField(false);
  $("stress").onclick = () => showField(true);
  if (thermal) {
    $("stress").lastChild.textContent = "Temperature";
    $("stress-key").querySelector("strong").textContent = "K";
    $("stress-key").hidden = false;
    press("shape", false);
    press("stress", true);
    mode = "field";
  }
  press("contacts", false);
}
if (experiment) {
  const seconds = run.frames.at(-1).time;
  $("speed").value = seconds < 0.09 ? ".025" : seconds < 0.28 ? ".1" : seconds < 1 ? ".25" : ".5";
  const hasImpacts = original.frames.some((f) => f.contacts.length);
  if (!hasImpacts && !["bowling", "friction", "dominoes", "stack", "ramp"].includes(key)) {
    $("contacts").hidden = true;
    $("contact-tab").lastChild.textContent = "Geometry";
    for (const el of $("contact").querySelectorAll("h2:first-child, p:first-of-type, #forces, #jump, hr"))
      el.hidden = true;
  }
}
const [title, category] = catalog[run.example] || [run.task, "Custom task"];
text("task", title);
text("category", category);
document.title = title + " · RoboPhysics";
text("instruction", run.instruction);
text("meta", `${run.hz} Hz    ·    Seed ${run.seed}    ·    ${run.device.toUpperCase()}`);
selected = Math.max(0, run.names.indexOf(run.goal?.field));
run.names.forEach((name, i) => {
  const b = node("button", "", "reading");
  b.title = name;
  b.append(node("span", signal(name)), node("strong", ""));
  b.onclick = () => {
    selected = i;
    if ((elastic && name === "stress_kPa") || (thermal && name.endsWith("_K"))) showField(true);
    show(frame);
  };
  $("sensors").append(b);
});
bodies();
load(original);

for (const tab of $("tabs").children) {
  tab.onclick = () => {
    for (const b of $("tabs").children) {
      press(b.id, b === tab);
      $(b.getAttribute("aria-controls")).hidden = b !== tab;
    }
    if (!$("contact").hidden) contactList();
    chart();
  };
}
$("illustrated").onclick = () => model("illustrated");
$("collision").onclick = () => {
  if (elastic || thermal) {
    press("shape", false);
    press("stress", false);
    $("stress-key").hidden = true;
  }
  model("collision");
};
$("controls").onsubmit = (e) => {
  e.preventDefault();
  simulate(readControls());
};
$("switch").onchange = switchControls;
$("trace").onchange = chart;
$("trial").onclick = () => {
  if (run !== original) load(original);
  else if (comparison.run) load(comparison.run);
  else return simulate(comparison.actions);
  play();
};
$("reset").onclick = () => {
  load(original);
  play();
};
function download(name, type, content) {
  const link = node("a", "");
  link.download = name;
  link.href = URL.createObjectURL(new Blob([content], { type }));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
$("save").onclick = () => {
  const json = JSON.stringify(run.frames.slice(1).map((f) => f.action));
  download("actions.json", "application/json", json);
};
$("csv").onclick = () => {
  // Only fixed text and numbers are emitted in the rows. Prefix even quoted
  // user-defined column names so spreadsheets always read them as labels.
  const header = ["run", "seed", "step", "time_s", "success", "reward",
    ...run.actions.map((a, i) => "action." + a + " (" + run.units[i] + ")"),
    ...run.names.map((name) => "state." + name)];
  const lines = [header.map((s) => '"' + s.replaceAll('"', '""') + '"').join(",")];
  const add = (recording, label) => {
    for (const f of recording.frames) {
      lines.push([label, recording.seed, f.step, f.time, f.success, f.reward,
        ...(f.action || Array(recording.actions.length)), ...f.state].join(","));
    }
  };
  add(original, "original");
  if (run !== original) add(run, "trial");
  download(key + ".csv", "text/csv;charset=utf-8", lines.join("\r\n") + "\r\n");
};
$("import").onclick = () => {
  $("file").value = "";
  $("file").click();
};
$("file").onchange = async () => {
  const file = $("file").files[0];
  if (!file) return;
  if (file.size > 4000000) return error("Choose an actions file smaller than 4 MB.");
  try {
    await simulate(JSON.parse(await file.text()));
  } catch {
    error("Choose a valid JSON array of action vectors.");
  }
};
$("play").onclick = play;
$("timeline").oninput = (e) => seek(+e.target.value);
$("prev").onclick = () => seek(frame - 1);
$("next").onclick = () => seek(frame + 1);
$("chart").onclick = (e) =>
  seek(Math.round(((e.offsetX - 5) / ($("chart").clientWidth - 10)) * (run.frames.length - 1)));
for (const id of ["grid", "contacts"])
  $(id).onclick = () => {
    press(id, !pressed(id));
    draw();
  };
$("home").onclick = () => {
  display.home();
  $("view").value = "orbit";
  draw();
};
$("view").onchange = () => {
  display.home();
  if ($("view").value === "top") {
    display.yaw = -Math.PI / 2;
    display.pitch = Math.PI / 2;
  }
  if ($("view").value === "front") {
    display.yaw = -Math.PI / 2;
    display.pitch = 0;
  }
  if ($("view").value === "side") {
    display.yaw = 0;
    display.pitch = 0;
  }
  draw();
};
$("full").hidden = !document.fullscreenEnabled;
$("full").onclick = async () => {
  if (document.fullscreenElement) await document.exitFullscreen();
  else await $("stage").requestFullscreen();
};
function zoom(factor) {
  display.zoom = clamp(display.zoom * factor, 0.3, 5);
  draw();
}
$("in").onclick = () => zoom(1.14);
$("out").onclick = () => zoom(1 / 1.14);
let drag;
overlay.onpointerdown = (e) => {
  overlay.setPointerCapture(e.pointerId);
  drag = [e.clientX, e.clientY, display.yaw, display.pitch];
};
overlay.onpointermove = (e) => {
  if (!overlay.hasPointerCapture(e.pointerId)) return;
  display.yaw = drag[2] - (e.clientX - drag[0]) * 0.009;
  display.pitch = clamp(drag[3] + (e.clientY - drag[1]) * 0.009, -1.56, 1.56);
  $("view").value = "orbit";
  draw();
};
overlay.onwheel = (e) => {
  e.preventDefault();
  zoom(Math.exp(-e.deltaY * 0.001));
};
document.addEventListener("keydown", (e) => {
  if (busy || e.target.closest("button,input,select,a") || e.metaKey || e.altKey || e.ctrlKey) return;
  if (e.code === "Space") {
    e.preventDefault();
    play();
  }
  if (e.code === "ArrowLeft") seek(frame - 1);
  if (e.code === "ArrowRight") seek(frame + 1);
});
new ResizeObserver(draw).observe($("viewport"));
new ResizeObserver(chart).observe($("chart"));
