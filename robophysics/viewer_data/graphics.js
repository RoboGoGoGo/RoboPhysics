"use strict";

// All preview geometry is local. The illustrated housings provide context only.
// The collision mode uses exclusively the meshes sampled by WorldCamera.
const Studio = (() => {
  const data = JSON.parse(document.getElementById("data").textContent);
  // Built-ins without artwork still appear with their recorded collision geometry.
  const featured = {
    snap_strip: ["Breakable strip", "Manipulation", -1.35, 0.28],
    tripod_pick: ["Three-finger pickup", "Manipulation", -1.19, 0.38],
    curved_pick: ["Spherical vacuum pickup", "Manipulation", -1.19, 0.32],
    coil_lift: ["Voltage-driven slider", "Manipulation", -1.19, 0.32],
    vacuum_pick: ["Vacuum pickup", "Manipulation", -1.19, 0.32],
    jaw_center: ["Self-centering vise", "Manipulation", -1.15, 0.58],
    motor_lift: ["Motorized lift", "Electric drives", -1.22, 0.29],
    soft_landing: ["Compliant landing", "Dynamics", -1.12, 0.25],
    pinch: ["Soft grasp", "Elastic solids", -1.33, 0.29],
    relay: ["Water relay", "Liquid", -1.28, 0.4],
    differential: ["Differential drive", "Electric drives", -1.33, 1.18],
    sieve: ["Vibrating sieve", "Granular", -1.32, 0.39],
    absorber: ["Tuned mass absorber", "Vibrations", -1.34, 0.92],
    pulley: ["Cable pulley", "Cables", -1.24, 0.28],
    airclamp: ["Soft pad air clamp", "Pneumatics", -1.26, 0.24],
    touchjet: ["Water impact sensor", "Liquid", -1.12, 0.4],
    heatprobe: ["Thermal touch", "Thermal", -1.2, 0.5],
    forcehold: ["Force feedback grip", "Viscoelasticity", -1.25, 0.27],
    wetbeam: ["Wet and dry beams", "Liquid", -1.05, 0.64],
    heatgrip: ["Heated gripper", "Thermal", -1.29, 0.26],
    servo: ["Flexible servo arm", "Electric drives", -1.22, 0.87],
    brakeheat: ["Brake heating", "Thermal", -1.1, 0.62],
    heatbend: ["Reversing strip", "Thermal", -1.17, 0.45],
    scanheat: ["Moving heater", "Thermal", -1.17, 0.62],
    cutout: ["Thermal cutoff", "Thermal", -1.28, 0.4],
    insulation: ["Insulating coat", "Thermal", -1.3, 0.38],
    fin: ["Cooling fins", "Thermal", -1.1, 0.42],
    rebound: ["Rebound loss", "Viscoelasticity", -1.38, 0.28],
    softscale: ["Weighing falling water", "Liquid", -1.22, 0.21],
    deflector: ["Rubber deflector", "Liquid", -1.18, 0.33],
    twistflow: ["Water-driven torsion", "Liquid", -1.01, 0.91],
    hammer: ["Water hammer", "Liquid", -1.26, 0.37],
    splashpad: ["Splash launcher", "Liquid", -1.11, 0.42],
    wetpaddle: ["Flexible paddle", "Liquid", -1.15, 0.37],
    jetspin: ["Opposing water jets", "Liquid", -1.25, 1.12],
    tandem: ["Linked pistons", "Pneumatics", -1.36, 0.26],
    airlift: ["Pneumatic lift", "Pneumatics", -1.28, 0.22],
    meterout: ["Exhaust control", "Pneumatics", -1.29, 0.38],
    vacuum: ["Vacuum lifter", "Pneumatics", -1.29, 0.23],
    airspring: ["Air spring cooling", "Pneumatics", -1.35, 0.25],
    compressor: ["Check-valve pump", "Pneumatics", -1.27, 0.24],
    cushion: ["Air cushion", "Pneumatics", -1.29, 0.22],
    squeeze: ["Sliding vs bonded", "Elastic solids", -1.31, 0.38],
    hopper: ["Hopper dosing", "Granular", -1.27, 0.35],
    relax: ["Stress relaxation", "Viscoelasticity", -1.22, 0.34],
    creep: ["Creep under load", "Viscoelasticity", -1.04, 0.12],
    recovery: ["Indentation recovery", "Viscoelasticity", -1.15, 0.28],
    hysteresis: ["Cyclic shear", "Viscoelasticity", -1.37, 0.24],
    twistrate: ["Fast and slow torsion", "Viscoelasticity", -1.34, 0.48],
    ringdown: ["Beam ringdown", "Viscoelasticity", -0.78, 0.52],
    buckle: ["Column buckling", "Elastic solids", -1.28, 0.31],
    swing: ["Suspended swing", "Cables", -1.26, 0.31],
    reaction: ["Reaction wheel", "Electric drives", -1.34, 0.82],
    winch: ["Electric winch", "Electric drives", -0.75, 0.27],
    voicecoil: ["Voice coil", "Electric drives", -1.25, 0.51],
    motor: ["Motor startup", "Electric drives", -0.83, 0.37],
    generator: ["Loaded generator", "Electric drives", -1.08, 0.41],
    regen: ["Capacitor recovery", "Electric drives", -1.11, 0.46],
    isolation: ["Vibration isolation", "Vibrations", -1.22, 0.36],
    beats: ["Coupled oscillators", "Vibrations", -1.3, 0.55],
    torsion: ["Flexible drive shaft", "Vibrations", -0.79, 0.35],
    resonance: ["Forced resonance", "Vibrations", -1.26, 0.48],
    shock: ["Sensor shock mount", "Vibrations", -1.18, 0.34],
    rocking: ["Uneven supports", "Vibrations", -1.27, 0.29],
    wave: ["Pulse reflection", "Vibrations", -1.44, 0.24],
    entry: ["Water entry", "Liquid", -1.35, 0.47],
    raft: ["Float stability", "Liquid", -1.14, 0.55],
    oar: ["Water resistance", "Liquid", -1.29, 0.38],
    liftfilm: ["Water lifting a film", "Liquid", -1.12, 0.37],
    shield: ["Splash curtain", "Liquid", -1.88, 0.34],
    waterbrake: ["Water brake", "Liquid", -1.32, 0.38],
    sag: ["Suspended load", "Cables", -1.28, 0.36],
    tow: ["Elastic towline", "Cables", -1.34, 0.9],
    pluck: ["String vibration", "Cables", -1.3, 0.32],
    drape: ["Drape over guides", "Cables", -1.31, 0.29],
    hoist: ["Hoist under load", "Cables", -1.02, 0.27],
    route: ["Route around a post", "Cables", -1.4, 1.08],
    indent: ["Foam indentation", "Elastic solids", -1.16, 0.47],
    flexure: ["Three-point bending", "Elastic solids", -1.35, 0.31],
    stiffening: ["Matched stiffness", "Elastic solids", -1.29, 0.42],
    shear: ["Shear and slip", "Elastic solids", -1.27, 0.29],
    strike: ["Elastic impact", "Elastic solids", -1.26, 0.43],
    mixer: ["Counter-moving rakes", "Granular", -1.33, 1.15],
    pins: ["Pegboard", "Granular", -1.46, 0.2],
    plow: ["Grain plow", "Granular", -1.26, 0.68],
    penetration: ["Bed resistance", "Granular", -1.15, 0.59],
    avalanche: ["Granular collapse", "Granular", -1.34, 0.32],
    shaker: ["Vibrating platform", "Granular", -1.28, 0.34],
    dam: ["Dam break", "Liquid", -1.2, 0.37],
    dominoes: ["Domino cascade", "Dynamics", -1.2, 0.39],
    curtain: ["Wind curtain", "Fabric", -1.2, 0.47],
    fountain: ["Vertical fountain", "Liquid", -1.2, 0.37],
    twist: ["Rubber torsion", "Elastic solids", -1.2, 0.39],
    bowling: ["Six-pin bowling", "Dynamics", -2.25, 0.65],
    stir: ["Orbital stirring", "Liquid", -1.2, 0.95],
    foam: ["Foam compression", "Elastic solids", -1.2, 0.39],
    cascade: ["Rock cascade", "Liquid", -1.2, 0.37],
    hammock: ["Loaded hammock", "Fabric", -1.2, 0.69],
    jets: ["Colliding jets", "Liquid", -1.2, 0.37],
    ramp: ["Ramp brake", "Dynamics", -1.32, 0.39],
    paddle: ["Wave paddle", "Liquid", -1.2, 0.37],
    beam: ["Flexible cantilever", "Elastic solids", -1.2, 0.39],
    plunge: ["Plunging sphere", "Liquid", -1.2, 0.37],
    sail: ["Tensioned sail", "Fabric", -1.2, 0.47],
    slosh: ["Tank slosh", "Liquid", -1.2, 0.37],
    friction: ["Friction race", "Dynamics", -1.2, 1.1],
    fold: ["Edge fold", "Fabric", -1.2, 0.69],
    bounce: ["Elastic rebound", "Elastic solids", -1.2, 0.39],
    stack: ["Stack slip", "Dynamics", -1.2, 0.39],
    napkin: ["Corner lift", "Fabric", -1.2, 0.69],
    stretch: ["Tensile test", "Elastic solids", -1.2, 0.39],
    tumble: ["Free tumble", "Dynamics", -1.2, 0.39],
    turret: ["Telescoping arm", "Manipulation", -1.94, 0.66],
    gears: ["Reversing gears", "Mechanisms", -1.42, 0.97],
    fan: ["Cooling fan", "Thermal", -1.21, 0.41],
    cart: ["Swinging cart load", "Dynamics", -1.39, 0.26],
    gantry: ["Two-axis gantry", "Manipulation", -1.92, 0.68],
    pump: ["Uphill pump", "Fluid systems", -1.23, 0.41],
    gripper: ["Parallel gripper", "Manipulation", -1.0, 0.52],
    fridge: ["Refrigerated cabinet", "Thermal", -1.03, 0.37],
    balance: ["Balance beam", "Dynamics", -1.26, 0.33],
    latch: ["Latched drawer", "Mechanisms", -2.59, 0.53],
    station: ["Filling station", "Fluid systems", -1.04, 0.42],
    conveyor: ["Roller conveyor", "Mechanisms", -1.18, 0.36],
    burner: ["Metered burner", "Thermal", -1.28, 0.57],
    press: ["Screw press", "Mechanisms", -1.17, 0.33],
    launch: ["Ball launcher", "Dynamics", -1.08, 0.27],
    door: ["Spring door", "Mechanisms", -1.06, 0.41],
    catch: ["Sliding catch tray", "Manipulation", -1.11, 0.36],
    tap: ["Gravity feed", "Fluid systems", -1.94, 0.38],
    pendulum: ["Driven pendulum", "Dynamics", -1.39, 0.22],
    release: ["Drop onto scale", "Manipulation", -1.18, 0.31],
    impact: ["Ball collision", "Dynamics", -1.28, 0.52],
    drawer: ["Sliding drawer", "Mechanisms", -2.3, 0.52],
    button: ["Spring button", "Mechanisms", -1.96, 0.47],
    push: ["Ball pusher", "Manipulation", -0.98, 0.47],
  };
  const ids = new Set(Array.isArray(data) ? data.map((r) => r.example) : data.scenes);
  if (data.run?.example) ids.add(data.run.example);
  const catalog = Object.create(null);
  for (const [id, entry] of Object.entries(featured)) {
    if (ids.delete(id)) catalog[id] = entry;
  }
  for (const id of ids) catalog[id] = [id.replaceAll("_", " "), "Other"];
  const palette = ["#3281db", "#ed9750", "#26a89b", "#926fe2", "#d76e88", "#526882"];
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const sub = (a, b) => a.map((v, i) => v - b[i]);
  const mul = (a, s) => a.map((v) => v * s);
  const add = (a, b) => a.map((v, i) => v + b[i]);
  const unit = (a) => mul(a, 1 / (Math.hypot(...a) || 1));
  const cross = ([a, b, c], [d, e, f]) => [b * f - c * e, c * d - a * f, a * e - b * d];
  const fixed = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1];
  const translate = (p, pose) => [3, 6, 9].map((i, k) => pose[k] + dot(pose.slice(i, i + 3), p));
  const rgb = (hex) => hex.match(/[a-f0-9]{2}/gi).map((n) => parseInt(n, 16) / 255);

  // Dimensions below are millimetres in each recorded link's neutral frame.
  function housing(example) {
    const parts = [];
    const dark = "#24303e",
      trim = "#415569",
      pad = "#162834",
      rail = "#aebdcb",
      white = "#e0e8ee";
    const blue = "#2260a5",
      teal = "#2f9c9c",
      orange = "#f39936",
      yellow = "#ffc551";
    const f = "fixture.0",
      g = "fixture.1",
      tip = "probe.0";
    function box(color, x, y, z, w, d, h, r = 1, link = null, angle = 0, axis = 2) {
      parts.push({ color, position: [x, y, z], size: [w, d, h], r, link, angle, axis });
    }
    function cyl(color, x, y, z, r, length, axis = 2, link = null, signal = "") {
      parts.push({ color, position: [x, y, z], size: [r, length], axis, link, signal });
    }
    function ball(color, x, y, z, r, link) {
      parts.push({ color, position: [x, y, z], size: [r], link });
    }
    function screw(x, y, z, r = 3, link = null) {
      cyl(pad, x, y, z, r * 1.18, 0.32 * r, 2, link);
      cyl(rail, x, y, z + 0.18 * r, r, 0.28 * r, 2, link);
      cyl("#111925", x, y, z + 0.33 * r, 0.53 * r, 0.04 * r, 2, link);
      parts.at(-1).sides = 6;
    }
    function dial(x, y, r) {
      cyl(dark, x, y, 29, r + 4, 6);
      cyl(rail, x, y, 40, r, 19, 2, f);
      cyl(trim, x, y, 49, r - 4, 4, 2, f);
      box(yellow, x + r / 2, y, 51, r - 3, 4, 2, 0.5, f);
    }
    if (example === "snap_strip") {
      box(dark, 0, 0, -8, 166, 100, 15, 4);
      box(rail, 0, 0, -1, 162, 96, 2);
      for (let side of [-1, 1]) {
        box(trim, side * 55, 0, 54, 14, 30, 108, 3);
        box(teal, side * 48, 0, 100, 16, 30, 18, 2);
        box(rail, side * 55, 0, 8, 30, 54, 16, 3);
      }
      for (let i = 0; i < 5; i++)
        ball(i === 2 ? orange : yellow, 0, 0, 0, 9, "node." + i);
      ball(pad, 0, 0, 0, 11, tip);
      cyl(blue, 0, 0, 15, 11, 30, 2, tip);
      cyl(rail, 0, 0, 49, 6, 38, 2, tip);
    } else if (example === "tripod_pick") {
      box(dark, 0, 0, -10, 224, 224, 19, 6);
      box(rail, 0, 0, -1, 216, 216, 2);
      ball(orange, 0, 0, 0, 30, "body.0");
      box(trim, 0, 0, 90, 140, 140, 12, 4, tip);
      cyl(blue, 0, 0, 102, 32, 12, 2, tip);
      cyl(rail, 0, 0, 155, 15, 96, 2, tip);
      for (let i = 0; i < 3; i++) {
        const link = "probe." + (2 * i + 1);
        ball(pad, 0, 0, 0, 11, link);
        box(rail, 0, 0, 46, 9, 9, 76, 1, link);
        box(teal, 0, 0, 75, 18, 18, 18, 3, link);
        cyl(blue, 0, 0, 16, 7, 6, 2, link);
      }
    } else if (["vacuum_pick", "curved_pick", "coil_lift", "motor_lift", "soft_landing"].includes(example)) {
      const pick = example === "vacuum_pick" || example === "curved_pick";
      const lift = example === "motor_lift" || example === "coil_lift";
      const paint = pick ? teal : lift ? blue : "#bd5e36";
      const top = pick ? 218 : lift ? 175 : 192;
      const deck = pick || lift ? 0 : -12;
      box(dark, 0, 8, deck - 10, 185, 148, 19, 5);
      box(rail, 0, 8, deck - 1, 182, 145, 2, 1);
      for (const s of [-1, 1]) {
        const x = 69 * s;
        for (const y of [-51, 69]) screw(x, y, deck);
        if (deck) box(trim, x, 37, deck / 2, 23, 40, -deck, 2);
        box(trim, x, 48, top / 2, 15, 22, top, 2);
        box(dark, x, 36, top / 2, 5, 2, top - 5, 0);
        cyl(rail, x, 27, top / 2, 4, top);
        for (const z of [7, top - 6]) box(paint, x, 35, z, 21, 38, 12, 2);
        for (let z = 16; z < top - 10; z += 8)
          box(white, x - s * 6, 36, z, z % 32 ? 2 : 5, 1, 0.8, 0);
        const shaft = pick ? 37 : lift ? 0 : 7;
        cyl(trim, x, 27, shaft, 8, 21, 2, tip);
        cyl(rail, x, 27, shaft, 8.5, 14, 2, tip);
        box(paint, x, 13, shaft, 15, 31, 12, 2, tip);
        box(paint, s * 51, 0, shaft, 39, 14, 12, 2, tip);
      }
      box(dark, 0, 43, top, 162, 30, 10, 2);
      for (const s of [-1, 1]) screw(68 * s, 46, top + 5);
      if (pick) {
        box(teal, 0, 0, 37, 80, 19, 12, 2, tip);
        cyl(trim, 0, 0, 28, 13, 27, 2, tip);
        cyl(rail, 0, 0, 9, 7, 14, 2, tip);
        for (let i = 0; i < 4; i++)
          cyl(pad, 0, 0, 3 - i * 5, 10 + 1.6 * i, 4.8, 2, tip);
        cyl(dark, 0, 0, -15, 16, 2, 2, tip);
        cyl(orange, 0, -12, 25, 4, 3, 1, tip, "vacuum_Pa");
        if (example === "curved_pick") {
          ball(orange, 0, 0, 0, 30, "body.0");
        } else {
        box("#cf8e51", 0, 0, 0, 76, 56, 50, 1.5, "body.0");
        box("#f6bb77", 0, 0, 0, 15, 56.4, 50.4, 0.4, "body.0");
        box(white, 21, -28, 3, 22, 0.6, 15, 0.2, "body.0");
        for (let i = 0; i < 8; i++)
          box(pad, 14 + 2 * i, -28.35, 3, i % 3 ? 0.6 : 1.4, 0.3, 10, 0, "body.0");
        }
      } else if (lift) {
        box(blue, 0, 0, 0, 104, 72, 10, 2, tip);
        box(trim, 0, 0, 5, 96, 64, 0.4, 0, tip);
        for (let x = -42; x <= 42; x += 12) box(yellow, x, -36, 0, 6, 1, 8, 0, tip);
        if (example !== "coil_lift") ball(orange, 0, 0, 0, 18, "body.0");
        cyl(trim, 0, 50, top + 17, 17, 25);
        for (let j = 0; j < 4; j++) cyl(dark, 0, 50, top + 11 + 4 * j, 19, 2);
        cyl(rail, 0, 50, top / 2, 4, top);
        box(blue, 0, 45, 0, 20, 21, 11, 1, tip);
        for (const s of [-1, 1]) box(teal, s * 68, 21, 130, 20, 2, 3, 0);
      } else {
        box(paint, 0, 0, 7, 91, 14, 12, 1, tip);
        cyl(trim, 0, 0, 5, 22, 36, 2, tip);
        cyl(rail, 0, 0, -13, 24, 7, 2, tip);
        cyl(pad, 0, 0, -20, 25, 10, 2, tip);
        for (let z = -8; z <= 14; z += 5) cyl(rail, 0, 0, z, 23, 1, 2, tip);
        cyl(orange, 0, 0, 24, 18, 3, 2, tip);
        cyl(teal, 0, 0, -6, 36, 12, 2, null, "landing_pad");
      }
    } else if (example === "jaw_center") {
      box(dark, 0, 0, -12, 187, 110, 23, 5);
      box(rail, 0, 0, -1, 184, 107, 2, 1);
      box(teal, 0, 0, 0, 3, 99, 0.25, 0);
      for (const s of [-1, 1]) {
        const link = s < 0 ? tip : "probe.1";
        box(trim, s * 81, 0, 10, 15, 95, 20, 3);
        for (const y of [-35, 35]) screw(s * 81, y, 20);
        for (const y of [-29, 29]) {
          cyl(rail, s * 47, y, 11, 4, 65, 0);
          cyl(trim, 0, y, -10, 7, 30, 0, link);
        }
        box(blue, s * 8, 0, -8, 20, 66, 19, 3, link);
        box(blue, s * 6, 0, 3, 14, 41, 28, 2, link);
        box(pad, -s * 4, 0, 0, 4, 30, 32, 1, link);
        for (const y of [-12, 12]) screw(s * 6, y, 17, 2, link);
        for (let i = 1; i <= 12; i++)
          box(dark, s * i * 5, -45, 0.3, 0.65, i % 2 ? 4 : 9, 0.3, 0);
      }
      box(orange, 0, 0, 0, 40, 36, 40, 1.4, "body.0");
      box(white, 0, 0, 0, 2.5, 36.25, 40.25, 0.3, "body.0");
    } else if (example === "gears") {
      box(dark, -8, 0, 6, 218, 158, 18, 5);
      box(rail, -8, 0, 16, 210, 150, 4, 2);
      for (const [x, radius, count, link, color] of [
        [-30, 60, 24, f, blue],
        [60, 30, 12, g, orange],
      ]) {
        cyl(trim, x, 0, 40, radius * 0.36, 44);
        cyl(color, x, 0, 75, radius - 5, 26, 2, link);
        cyl(trim, x, 0, 88, radius * 0.52, 3, 2, link);
        cyl(rail, x, 0, 92, 10, 10, 2, link);
        box(white, x + radius * 0.53, 0, 91, radius * 0.6, 4, 2, 1, link);
        for (let i = 0; i < count; i++) {
          const a = ((i + (link === f ? 0 : 0.5)) * 2 * Math.PI) / count;
          box(color, x + radius * Math.cos(a), radius * Math.sin(a), 75, 12, 7, 24, 1, link, a);
        }
      }
      for (const x of [-103, 87]) for (const y of [-65, 65]) screw(x, y, 19, 4);
    } else if (example === "balance") {
      box(dark, 0, 0, 6, 290, 145, 15, 6);
      box(trim, 0, 47, 100, 38, 26, 176, 4);
      box(teal, 0, 0, 180, 360, 50, 20, 3, f);
      for (let x = -160; x <= 160; x += 20) box(white, x, -25, 185, 2, 1, x % 40 ? 5 : 10, 0, f);
      cyl(blue, 0, 0, 180, 20, 78, 1, f);
      cyl(rail, 0, -41, 180, 12, 6, 1, f);
      cyl(trim, 120, 0, 192, 24, 5, 2, f);
      ball(orange, 120, 0, 220, 30, f);
    } else if (example === "fan") {
      box(dark, 0, 0, 13, 304, 185, 26, 6);
      box(trim, 0, 39, 87, 49, 35, 130, 6);
      cyl(trim, 0, 39, 140, 34, 64, 1);
      for (let i = 0; i < 5; i++) {
        const a = (i * 2 * Math.PI) / 5;
        box(teal, 64 * Math.cos(a), 0, 140 + 64 * Math.sin(a), 89, 42, 12, 6, g, a + 0.18, 1);
      }
      cyl(blue, 0, 0, 140, 30, 34, 1, g);
      cyl(rail, 0, -19, 140, 16, 8, 1, g);
      box(orange, 0, -54, 44, 134, 48, 37, 4);
      for (let x = -60; x <= 60; x += 12) box(rail, x, -54, 69, 5, 44, 20);
      dial(-110, -65, 22);
    } else if (example === "burner") {
      box(dark, 0, -25, 13, 265, 295, 28, 6);
      box(rail, 0, -25, 28, 261, 291, 6, 3);
      cyl(trim, 0, 0, 40, 98, 18);
      cyl(dark, 0, 0, 54, 80, 14, 2, null, "heat_W");
      cyl("#b26135", 0, 0, 76, 90, 30);
      cyl(rail, 0, 0, 92, 92, 5);
      cyl(pad, 0, 0, 95, 85, 3);
      box(trim, 139, 0, 82, 107, 19, 12, 4);
      box(dark, 176, 0, 82, 89, 30, 22, 5);
      dial(0, -130, 24);
    } else if (example === "fridge") {
      box(dark, 0, 0, 10, 216, 192, 19, 4);
      box(trim, 0, 94, 160, 212, 14, 300, 3);
      for (const s of [-1, 1]) box(blue, s * 101, 0, 160, 14, 178, 296, 3);
      for (const z of [26, 119, 211, 300]) box(white, 0, 0, z, 202, 178, 12, 3);
      for (const x of [-54, 0, 54]) {
        cyl(teal, x, -38, 156, 19, 62);
        cyl(rail, x, -38, 188, 20, 4);
      }
      box(blue, 0, -100, 160, 200, 20, 280, 4, f);
      box(white, 0, -89, 160, 183, 5, 264, 2, f);
      box(rail, 78, -118, 174, 13, 21, 119, 3, f);
      for (const z of [60, 260]) cyl(trim, -100, -100, z, 9, 45);
    } else if (example === "pump" || example === "tap") {
      const pump = example === "pump";
      box(dark, -15, 0, 3, 345, 168, 14, 5);
      for (const s of [-1, 1]) {
        const x = s * 100,
          z = s === (pump ? 1 : -1) ? 218 : 18;
        if (z > 18) {
          box(trim, x, 44, 112, 54, 23, 206, 5);
          box(rail, x, 0, 204, 108, 114, 12, 3);
        }
        cyl(teal, x, 0, z - 4, 48, 8);
        cyl("#3598d9", x, 0, z, 39.9, 1, 2, null, s < 0 ? "supply_ml" : "volume_ml");
        for (const y of [-25, 25]) for (const dx of [-34, 34]) cyl(rail, x + dx, y, z + 32, 2, 64);
        for (let i = 0; i < 24; i++) {
          const a = (i * Math.PI) / 12;
          cyl(rail, x + 42 * Math.cos(a), 42 * Math.sin(a), z + 64, 6, 4);
        }
      }
      cyl(rail, -100, 0, pump ? 70 : 170, 8, pump ? 100 : 90);
      cyl(rail, 0, 0, 129, 8, 204, 0);
      cyl(rail, 100, 0, pump ? 171 : 102, 8, pump ? 85 : 54);
      if (pump) {
        cyl(blue, -100, 0, 126, 37, 49);
        cyl(trim, -100, 0, 154, 28, 9, 2, f);
        box(orange, -100, 0, 160, 48, 7, 4, 1, f);
      } else {
        cyl(trim, -100, 0, 130, 19, 21);
        box(blue, -70, 0, 142, 66, 11, 11, 3, f);
        ball(orange, -40, 0, 140, 12, f);
      }
    } else if (example === "latch") {
      box(dark, 60, 0, 4, 186, 238, 16, 4);
      for (const s of [-1, 1]) {
        box(blue, 74, s * 111, 72, 160, 14, 125, 3);
        box(rail, 70, s * 94, 53, 137, 10, 72, 2, g);
      }
      box(trim, 70, 0, 29, 137, 184, 10, 1, g);
      box("#c58c58", 0, 0, 65, 20, 200, 100, 3, g);
      box(dark, -16, 0, 76, 15, 101, 13, 3, g);
      box(trim, 74, 0, 136, 160, 235, 13, 3);
      box(yellow, -44, -75, 145, 127, 51, 47, 5);
      cyl(trim, -107, -75, 145, 20, 6, 0);
      cyl("#ee4650", -113, -75, 145, 15, 9, 0, f, "pressed");
    } else if (example === "cart") {
      box(dark, 90, 23, 4, 412, 162, 15, 4);
      for (const x of [-91, 271]) {
        box(trim, x, 48, 150, 23, 28, 285, 4);
        box(blue, x, 37, 270, 30, 56, 54, 4);
      }
      for (const z of [258, 282]) cyl(rail, 90, 38, z, 6, 361, 0);
      box(blue, 0, 29, 0, 76, 57, 58, 4, tip);
      cyl(trim, 0, 0, 0, 20, 24, 1, tip);
      cyl(yellow, 0, -14, 0, 10, 5, 1, "probe.1");
      box(rail, 0, 0, -90, 10, 10, 180, 2, "probe.1");
      ball(orange, 0, 0, -180, 24, "probe.1");
    } else if (example === "turret") {
      box(dark, 75, -27, 6, 389, 263, 17, 5);
      cyl(blue, 0, 0, 51, 51, 74);
      cyl(trim, 0, 0, -21, 45, 15, 2, tip);
      box(teal, 25, 0, 0, 128, 48, 42, 5, tip);
      cyl(rail, -79, 0, 0, 10, 158, 0, "probe.1");
      ball(orange, 0, 0, 0, 15, "probe.1");
      box(trim, 244, 0, 47, 40, 97, 65, 4);
      box(yellow, 220, 0, 110, 24, 80, 80, 4, f);
      for (const s of [-1, 1]) cyl(rail, 230, 36 * s, 61, 5, 77, 0);
    } else if (example === "launch") {
      box(dark, 0, 0, -26, 194, 178, 20, 5);
      cyl(blue, 0, 0, 1, 38, 36);
      cyl(rail, 0, 0, 13, 19, 28, 2, f, "piston");
      box(teal, 0, 0, 35, 100, 100, 20, 4, f);
      box(trim, 0, 67, 144, 28, 12, 340, 3);
      for (let i = 0; i <= 15; i++) box(i === 15 ? yellow : rail, 0, 59, i * 20, i % 5 ? 11 : 26, 3, 3, 0);
      ball(orange, 0, 0, 0, 25, "body.0");
    } else if (example === "catch") {
      box(dark, 64, 0, 3, 291, 164, 13, 5);
      for (const y of [-49, 49]) cyl(rail, 65, y, 19, 7, 260, 0);
      box(trim, 0, 0, 32, 76, 115, 20, 3, f);
      box(blue, 0, 0, 50, 110, 130, 20, 4, f);
      cyl(teal, 0, 0, 60, 35, 1, 2, f);
      ball(orange, 0, 0, 0, 25, "body.0");
    } else if (example === "gripper") {
      box(dark, 0, 0, -17, 219, 105, 27, 6);
      box(trim, 0, 0, -4, 218, 106, 8, 3);
      box(rail, 0, 0, 0, 118, 82, 1, 0);
      for (const s of [-1, 1]) {
        const link = s === -1 ? f : g;
        box(pad, 0, s * 40, 2, 172, 7, 5, 1);
        box(rail, 0, s * 40, 4, 174, 3, 4, 1);
        box(dark, 95 * s, 0, 5, 18, 99, 15, 3);
        for (const y of [-39, 39]) screw(95 * s, y, 13);
        box(blue, 76 * s, 0, 12, 30, 88, 15, 2.5, link);
        box(blue, 71 * s, 0, 38, 19, 75, 52, 3, link);
        box(trim, 84 * s, 0, 34, 9, 65, 37, 2, link);
        box(pad, 62 * s, 0, 34, 4, 70, 58, 0.8, link);
        for (const y of [-26, 26]) screw(71 * s, y, 64, 3, link);
        for (const j of [-1, 1]) {
          box(dark, 71 * s, 38 * j, 39, 16, 1.5, 36, 1, link);
          for (const z of [26, 52]) {
            cyl(rail, 71 * s, 39 * j, z, 3.4, 1.7, 1, link);
            cyl("#111925", 71 * s, 40 * j, z, 1.7, 0.55, 1, link);
            parts.at(-1).sides = 6;
          }
          box(rail, 71 * s, 38.9 * j, 39, 4, 1, 11, 0.5, link);
          cyl(trim, 76 * s, 40 * j, 8, 6, 30, 0, link);
        }
        for (const z of [27, 33, 39, 45]) box(pad, 89 * s, 0, z, 2, 50, 2, 0.3, link);
        box(dark, 71 * s, 0, 64, 6, 31, 0.6, 0.3, link);
        for (let i = -3; i <= 3; i++) box(rail, 71 * s, 3.5 * i, 64.4, 3, 0.65, 0.3, 0, link);
        for (const y of [-18, -9, 0, 9, 18]) box(trim, 59.9 * s, y, 34, 0.35, 2, 53, 0.1, link);
      }
      ball(orange, 0, 0, 0, 25, "body.0");
      box(pad, 0, -52.65, -16, 92, 1, 18, 1);
      for (let i = -20; i <= 20; i++) {
        const h = i % 5 ? 3 : 7;
        box(rail, i * 2, -53.2, -10 - h / 2, 0.46, 0.45, h, 0);
      }
      box(teal, -73, -53, -16, 22, 2, 5, 0.7);

      for (let i = 0; i < 5; i++) box(pad, 54 + 7 * i, -53, -17, 3, 1, 9, 0.4);
    } else if (example === "door") {
      box(dark, 105, 44, -2, 270, 290, 12, 4);
      box(rail, 105, 44, 5, 267, 287, 4, 2);
      box(trim, -9, 0, 105, 30, 34, 201, 3);
      box("#b07b53", 110, 0, 100, 220, 20, 180, 2, f);
      for (const s of [-1, 1]) {
        box("#734b33", 110, s * 10, 100, 185, 2, 148, 1, f);
        box("#cf8e51", 110, s * 11, 100, 177, 3, 140, 2, f);
        for (const z of [30, 170]) box("#b07b53", 110, s * 13, z, 181, 4, 6, 1, f);
        for (const x of [20, 200]) box("#b07b53", x, s * 13, 100, 5, 4, 146, 1, f);
        for (const z of [65, 135]) {
          cyl(dark, 185, s * 14, z, 7, 5, 1, f);
          cyl(rail, 185, s * 22, z, 4.5, 16, 1, f);
        }
        cyl(trim, 185, s * 30, 100, 5.5, 94, 2, f);
        for (const z of [40, 160]) {
          box(rail, 17, s * 14, z, 29, 4, 25, 1, f);
          for (const dz of [-7, 7]) cyl(dark, 26, s * 17, z + dz, 2, 2, 1, f);
        }
      }
      for (const z of [40, 160]) {
        cyl(dark, 0, 0, z, 14, 47);
        cyl(rail, 0, 0, z, 15, 22, 2, f);
        for (const dz of [-19, 19]) cyl(trim, 0, 0, z + dz, 15, 5);
      }
      box(dark, 80, 0, -85, 166, 15, 12, 2, tip);
      cyl(rail, 160, 0, -46, 7, 78, 2, tip);
      ball(orange, 160, 0, 0, 20, tip);
      for (const x of [-12, 222]) for (const y of [-86, 176]) screw(x, y, 8, 5);
    } else if (example === "drawer") {
      box(dark, 207, 0, -7, 482, 380, 18, 6);
      box(trim, 337, 0, 12, 210, 354, 20, 4);
      box(trim, 438, 0, 98, 14, 354, 168, 3);
      for (const s of [-1, 1]) {
        box(blue, 334, s * 170, 98, 218, 15, 168, 4);
        box(rail, 292, s * 159, 81, 295, 7, 16, 1);
        box("#b97642", 180, s * 143, 83, 196, 11, 99, 2, f);
        box(dark, 181, s * 151, 80, 188, 6, 13, 1, f);
      }
      box("#f6bb77", 183, 0, 37, 190, 282, 12, 2, f);
      box("#cf8e51", 277, 0, 83, 12, 290, 99, 1, f);
      box("#df9955", 80, 0, 90, 20, 300, 140, 4, f);
      for (const s of [-1, 1]) box(trim, 60, s * 58, 119, 22, 9, 12, 1, f);
      cyl(dark, 46, 0, 119, 7, 148, 1, f);
      for (const side of [-1, 1]) {
        cyl(rail, 69, side * 58, 119, 9, 4, 0, f);
        for (const x of [103, 134, 227, 257]) screw(x, side * 143, 133, 2.8, f);
        box("#b07b53", 334, side * 170, 181, 219, 16, 6, 1);
        for (const z of [45, 68, 91, 114]) box("#cf8e51", 79, side * 150, z, 15, 1.2, 11, 0.5, f);
        for (const x of [245, 422]) for (const z of [35, 160]) cyl(rail, x, side * 178, z, 5, 2, 1);
      }
      cyl(rail, -10, 0, 0, 7, 20, 0, tip, "rod");
      ball(orange, 0, 0, 0, 20, tip);
      box(trim, -5, 0, 44, 48, 63, 86, 4);
      cyl(blue, -9, 0, 90, 14, 40, 0);
      for (const y of [-170, 170]) screw(-15, y, 3, 5);
    } else if (example === "button") {
      box(dark, 50, 0, 0, 220, 106, 13, 4);
      box(rail, 50, 0, 8, 216, 102, 5, 2);
      box("#e4bd57", 119, 0, 41, 65, 83, 63, 5);
      box(yellow, 119, 0, 74, 68, 86, 8, 2);
      for (const x of [94, 143]) for (const y of [-33, 33]) screw(x, y, 78);
      cyl(dark, 85, 0, 45, 28, 11, 0);
      cyl(rail, 78, 0, 45, 23, 6, 0);
      cyl(trim, 71, 0, 45, 10, 30, 0, f);
      cyl("#be3944", 58, 0, 45, 22, 12, 0, f);
      cyl("#f84946", 52, 0, 45, 21, 6, 0, f);
      cyl(dark, 118, 0, 81, 8, 6);
      cyl("#4c5d6c", 118, 0, 85, 6, 5, 2, null, "pressed");
      box(trim, -34, 0, 34, 33, 54, 49, 3);
      cyl(blue, -32, 0, 45, 18, 44, 0);
      cyl(rail, -12, 0, 0, 6, 24, 0, tip, "rod");
      ball(orange, 0, 0, 0, 12, tip);
      for (const y of [-40, 40]) screw(-47, y, 11);
    } else if (example === "press" || example === "release") {
      const press = example === "press";
      const plate = "fixture.2";
      box(dark, 0, 0, 8, 232, 198, 22, 5);
      box(trim, 0, 0, 24, 137, 137, 12, 4);
      cyl(rail, 0, 0, 46, 32, 50, 2, plate);
      box(teal, 0, 0, 80, 150, 150, 20, 4, plate);
      for (const i of [-1, 1]) {
        for (const j of [-1, 1]) screw(103 * i, 85 * j, 19, 5);
        for (const z of [43, 273]) cyl(dark, i * 98, 0, z, 14, 8);
        box(pad, i * 98, -10, 155, 7, 3, 180, 1);
        for (let j = 0; j <= 20; j++) box(rail, i * 98, -12, 65 + 9 * j, j % 5 ? 3 : 6, 1, 1, 0);
      }
      box(pad, 0, -99, 8, 129, 2, 16, 2);
      for (let i = -4; i <= 4; i++) box(trim, i * 12, -100, 8, 5, 2, 10, 0.5);
      for (const s of [-1, 1]) {
        cyl(rail, 98 * s, 0, 155, 9, 280);
        cyl(trim, 98 * s, 0, 30, 15, 22);
        box(blue, 98 * s, 0, 290, 29, 48, 22, 3);
        screw(98 * s, 0, 302, 5);
      }
      box(trim, 0, 0, 290, 170, 48, 22, 3);
      if (press) {
        cyl(rail, 0, 0, 239, 10, 154, 2, g);
        for (let i = 0; i < 11; i++) cyl(trim, 0, 0, 177 + 9 * i, 11, 3, 2, g);
        cyl(blue, 0, 0, 260, 26, 28, 2, f);
        box(orange, 0, 0, 260, 138, 13, 11, 3, f);
        cyl(yellow, 63, 0, 269, 9, 21, 2, f);
        box(blue, 0, 0, 160, 120, 120, 20, 3, g);
        ball(orange, 0, 0, 0, 20, "body.0");
      } else {
        for (const s of [-1, 1]) {
          const link = s < 0 ? f : g;
          box(blue, s * 51.5, 0, 250, 20, 50, 70, 3, link);
          box(pad, s * 39.5, 0, 249, 4, 50, 60, 1, link);
          box(rail, s * 51.5, 0, 257, 9, 51, 34, 1, link);
        }
        ball(yellow, 0, 0, 0, 25, "body.0");
      }
    } else if (example === "conveyor") {
      box(dark, 72, 0, 5, 210, 120, 14, 4);
      for (const s of [-1, 1]) {
        box(blue, 72, s * 49, 31, 196, 13, 46, 4);
        box(teal, 90, s * 49, 55, 20, 13, 3, 1);
      }
      for (let i = 0; i < 5; i++) {
        const x = i * 36,
          link = "fixture." + i;
        cyl(rail, x, 0, 50, 17.8, 86, 1, link);
        cyl(trim, x, 0, 50, 18, 26, 1, link);
        cyl(dark, x, 0, 50, 10, 114, 1, link);
        for (const s of [-1, 1]) {
          cyl(pad, x, s * 56, 50, 12, 3, 1, link);
          cyl(rail, x, s * 58, 50, 9, 2, 1, link);
          cyl(dark, x, s * 60, 50, 6, 2, 1, link);
          parts.at(-1).sides = 6;
          box(yellow, x, s * 61, 50, 9, 1, 2, 0, link);
          for (let j = 0; j < 3; j++) cyl(trim, x, s * (29 + j * 4), 50, 18, 1, 1, link);
        }
      }
      ball(orange, 0, 0, 0, 40, "body.0");
    } else if (example === "pendulum") {
      box(dark, 0, 35, 6, 342, 150, 16, 4);
      box(trim, 0, 53, 138, 41, 34, 255, 4);
      box(white, 0, 37, 158, 460, 7, 252, 3);
      cyl(blue, 0, 45, 260, 37, 68, 1);
      cyl(rail, 0, 0, 0, 22, 34, 1, tip);
      cyl(orange, 0, -19, 0, 12, 5, 1, tip);
      box(rail, 0, 0, -91, 13, 10, 180, 2, tip);
      ball(orange, 0, 0, -180, 25, tip);
      for (let i = -6; i <= 6; i++) {
        const a = (i * Math.PI) / 12;
        cyl(i === 2 ? teal : trim, 215 * Math.sin(a), 31, 260 - 215 * Math.cos(a), i === 2 ? 8 : 3, 5, 1);
      }
    } else if (example === "gantry") {
      box(dark, 47, 40, 2, 279, 182, 14, 4);
      box(rail, 47, 40, 10, 275, 178, 5, 2);
      for (const x of [-62, -20]) {
        box(trim, x, 40, 16, 14, 161, 8, 2);
        cyl(rail, x, 40, 21, 4, 157, 1);
        for (const y of [-34, 114]) screw(x, y, 25);
      }
      box(blue, -41, 0, -12, 68, 49, 40, 3, tip);
      cyl(trim, -42, 0, 0, 18, 50, 0, tip);
      cyl(rail, -10, 0, 0, 6, 20, 0, "probe.1", "rod");
      box(blue, -17, 0, 37, 52, 20, 18, 3, tip);
      box(blue, -38, 0, 18, 12, 20, 28, 2, tip);
      ball(teal, 0, 0, 50, 10, tip);
      ball(orange, 0, 0, 0, 15, "probe.1");
      box(yellow, 155, 80, 49, 48, 64, 72, 4);
      cyl(trim, 130, 80, 55, 24, 9, 0);
      cyl(rail, 122, 80, 55, 12, 25, 0, f);
      cyl("#de4047", 106, 80, 55, 20, 12, 0, f);
      cyl(dark, 155, 80, 87, 10, 5);
      cyl(trim, 155, 80, 91, 8, 4, 2, null, "pressed");
    } else if (example === "push" || example === "impact") {
      const impact = example === "impact";
      box(dark, 197, 0, -17, 622, 189, 27, 6);
      box(rail, 197, 0, -3, 618, 185, 6, 2);
      for (let i = 0; i < 5; i++) cyl(trim, -109 + i * 12, 0, 25, 27, 3, 0);
      for (const x of [-28, -115]) cyl(dark, x, 0, 25, 28, 9, 0);
      cyl(rail, -23, 0, 25, 19, 10, 0);
      for (const y of [-78, 78]) {
        box(pad, 197, y, 12, 521, 6, 1, 0.4);
        for (let x = 0; x <= 440; x += 40) screw(x, y, 12, 3.5);
      }
      for (const s of [-1, 1]) {
        box(trim, 194, 78 * s, 6, 600, 15, 12, 3);
        for (let i = 0; i <= 20; i++) box(white, i * 20, 54 * s, 0.5, 1.7, i % 5 ? 8 : 19, 1, 0);
      }
      box(teal, impact ? 300 : 220, 0, 0.15, impact ? 30 : 40, 90, 0.3, 0);
      box(pad, -79, 0, 20, 57, 97, 39, 3);
      cyl(blue, -73, 0, 25, 26, 94, 0);
      cyl(rail, -20, 0, 0, 9, 40, 0, tip, "rod");
      ball(teal, 0, 0, 0, 20, tip);
      ball(impact ? blue : orange, 0, 0, 0, 25, "body.0");
      if (impact) ball(orange, 0, 0, 0, 25, "body.1");
      for (const y of [-78, 78]) for (const x of [-85, 477]) screw(x, y, 13, 6);
    } else if (example === "station") {
      box(dark, -118, 0, -49, 580, 354, 46, 10);
      box(rail, -118, 0, -26, 574, 350, 11, 4);
      box(trim, -283, 38, 63, 161, 176, 168, 8);
      cyl(blue, -300, 0, 160, 70, 159);
      for (let i = 0; i < 6; i++) cyl(trim, -300, 0, 100 + i * 21, 73, 7);
      cyl(rail, -300, 0, 247, 58, 23);
      cyl(dark, -300, 0, 267, 38, 22, 2, "fixture.2");
      box(orange, -300, 0, 280, 65, 10, 4, 1, "fixture.2");
      cyl(rail, 0, 119, 147, 21, 330);
      cyl(teal, 0, 119, 34, 36, 108);
      cyl(rail, 0, 58, 310, 21, 163, 1);
      cyl(trim, 0, 0, 324, 35, 112);
      cyl(rail, 0, 0, 254, 17, 48);
      cyl(trim, 0, 0, 230, 21, 16);
      cyl(blue, 0, 0, 400, 32, 35);
      box(teal, 43, 0, 400, 90, 17, 18, 3, f);
      ball(teal, 85, 0, 400, 12, f);
      for (const s of [-1, 1]) {
        const link = s === -1 ? "probe.0" : "probe.1";
        ball(orange, 81.2036, 25.1192 * s, 0, 12, link);
        cyl(dark, 81.2036, 25.1192 * s, 17, 6, 34, 2, link);
      }
      box(orange, 81.2036, 0, 34, 16, 62, 11, 3, tip);
      box(trim, 0, 0, 0, 200, 200, 20, 4, g);
      cyl(rail, 0, 0, 14, 52, 8, 2, g);
      cyl("#3598d9", 0, 0, 18, 39.9, 1, 2, g, "volume_ml");
      for (let i = 0; i < 4; i++)
        cyl(white, 42 * Math.cos((i * Math.PI) / 2), 42 * Math.sin((i * Math.PI) / 2), 48, 2, 60, 2, g);
      for (let i = 0; i < 32; i++) {
        const a = (i * Math.PI) / 16;
        cyl(rail, 42 * Math.cos(a), 42 * Math.sin(a), 79, 4.5, 5, 2, g);
      }
      for (const x of [-378, 139]) for (const y of [-146, 146]) screw(x, y, -19, 7);
    }
    // Machine feet, enclosure seam and separate mounting hardware on
    // the base plate. Keep decorative geometry out of the solver mesh.
    const base = parts[0];
    if (base && !base.link && base.size.length === 3) {
      const [x, y, z] = base.position,
        [w, d, h] = base.size;
      if (h < Math.min(w, d) * 0.35) {
        const r = Math.min(w, d) * 0.048;
        for (const s of [-1, 1]) {
          box(pad, x, y + s * d * 0.5, z - h * 0.17, w - 2 * r, 0.45, h * 0.11, 0);
          for (const j of [-1, 1]) {
            const px = x + s * (w * 0.5 - 1.8 * r),
              py = y + j * (d * 0.5 - 1.8 * r);
            cyl("#171d21", px, py, z - h * 0.5 - 0.2 * r, r, 0.54 * r);
            cyl(rail, px, py, z - h * 0.5, 0.94 * r, 0.19 * r);
          }
        }
      }
    }
    return parts;
  }

  // Interleaved positions and normals. Material geometry is a display layer
  // and is never sent to a solver, an action endpoint or a sensor pipeline.
  function solid(part) {
    const vertices = [];
    const p = mul(part.position, 0.001),
      s = mul(part.size, 0.001);
    const c = Math.cos(part.angle || 0),
      sn = Math.sin(part.angle || 0);
    function orient(v) {
      const [x, y, z] = v,
        u = c * x - sn * y,
        w = sn * x + c * y;
      if (part.axis === 0) return [z, u, w];
      if (part.axis === 1) return part.size.length === 3 ? [u, z, w] : [y, z, x];
      return part.angle ? [u, w, z] : v;
    }
    const vertex = (xyz, n) => [...add(p, orient(xyz)), ...orient(n)];
    const quad = (a, b, c, d) => vertices.push(...a, ...b, ...c, ...a, ...c, ...d);
    if (s.length === 3) {
      const half = mul(s, 0.5);
      const radius = Math.min(part.r * 0.001, ...half.map((v) => v * 0.99));
      const inside = half.map((v) => v - radius);
      const edge = (i) => (radius ? [-half[i], -inside[i], inside[i], half[i]] : [-half[i], half[i]]);
      for (let k = 0; k < 3; k++)
        for (const sign of [-1, 1]) {
          const u = (k + 1) % 3,
            v = (k + 2) % 3;
          const grid = edge(u).map((x) =>
            edge(v).map((y) => {
              const pos = [0, 0, 0],
                normal = [0, 0, 0];
              pos[k] = sign * half[k];
              pos[u] = x;
              pos[v] = y;
              normal[k] = sign;
              if (!radius) return vertex(pos, normal);
              const core = pos.map((a, i) => clamp(a, -inside[i], inside[i]));
              const n = unit(sub(pos, core));
              return vertex(add(core, mul(n, radius)), n);
            }),
          );
          for (let i = 1; i < grid.length; i++)
            for (let j = 1; j < grid.length; j++)
              quad(grid[i - 1][j - 1], grid[i][j - 1], grid[i][j], grid[i - 1][j]);
        }
    } else {
      const sphere = s.length === 1;
      const r = s[0],
        h = s[1] / 2,
        b = Math.min(r * 0.07, h * 0.18);
      const profile = part.profile
        ? part.profile.map((v) => mul(v, 0.001))
        : sphere
          ? Array.from({ length: 21 }, (_, i) => [
              r * Math.sin((i * Math.PI) / 20),
              -r * Math.cos((i * Math.PI) / 20),
            ])
          : [
              [0, -h],
              [r - b, -h],
              [r, -h + b],
              [r, h - b],
              [r - b, h],
              [0, h],
            ];
      const sides = part.sides || (r < 0.005 ? 14 : sphere ? 56 : 40);
      for (let j = 1; j < profile.length; j++) {
        const [a, z] = profile[j - 1],
          [b, h] = profile[j];
        const n = unit([h - z, 0, a - b]);
        const at = (k, d, height) => {
          const x = Math.cos((k * 2 * Math.PI) / sides),
            y = Math.sin((k * 2 * Math.PI) / sides);
          const pos = [x * d, y * d, height];
          return vertex(pos, sphere ? unit(pos) : [x * n[0], y * n[0], n[2]]);
        };
        for (let k = 0; k < sides; k++) {
          if (a) vertices.push(...at(k, a, z), ...at(k + 1, a, z), ...at(k + 1, b, h));
          if (b) vertices.push(...at(k, a, z), ...at(k + 1, b, h), ...at(k, b, h));
        }
      }
    }
    return vertices;
  }

  // The same continuous color scale is used in both renderers and the legend.
  const fieldColors = ["#283e98", "#087dda", "#0abfae", "#f2dc55", "#fa8732", "#cb293f"];
  const stops = fieldColors.map(rgb);
  function heat(value) {
    const u = clamp(value, 0, 1) * (stops.length - 1);
    const i = Math.min(Math.floor(u), stops.length - 2);
    return add(mul(stops[i], 1 - (u - i)), mul(stops[i + 1], u - i));
  }

  function collisions(mesh) {
    const vertices = [];
    for (let i = 0; i < mesh.faces.length; i += 3) {
      const [a, b, c] = mesh.faces.slice(i, i + 3).map((k) => mesh.xyz.slice(k * 3, k * 3 + 3));
      const normal = unit(cross(sub(b, a), sub(c, a)));
      for (const p of [a, b, c]) vertices.push(...p, ...normal);
    }
    return vertices;
  }

  // Keep particle positions in the same interleaved buffer as triangle vertices.
  function cloud(xyz) {
    const out = new Float32Array(xyz.length * 2);
    for (let i = 0; i < xyz.length; i += 3) {
      out[2 * i] = xyz[i];
      out[2 * i + 1] = xyz[i + 1];
      out[2 * i + 2] = xyz[i + 2];
      out[2 * i + 5] = 1;
    }
    return out;
  }

  // Reuse the light and camera depth targets across frames and library cards.
  const shadowSize = 1024;
  const keyLight = unit([-0.57, -0.43, 1]);
  function shadowTarget(gl) {
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, shadowSize, shadowSize);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const buffer = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, buffer);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, texture, 0);
    gl.drawBuffers([gl.NONE]);
    gl.readBuffer(gl.NONE);
    const ready = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (ready) return { buffer, texture };
    gl.deleteFramebuffer(buffer);
    gl.deleteTexture(texture);
    return null;
  }

  function program(gl) {
    const prog = gl.createProgram();
    function shader(type, src) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
      gl.attachShader(prog, s);
      gl.deleteShader(s);
    }
    shader(
      gl.VERTEX_SHADER,
      `#version 300 es
      layout(location=0) in vec3 xyz;
      layout(location=1) in vec3 normal;
      layout(location=2) in vec3 cellColor;
      flat out vec3 field;
      out vec3 bary;
      uniform mat3 rotation, projection;
      uniform vec3 offset;
      uniform float fill, level, diameter;
      uniform int fabricStart;
      out vec2 textile;
      uniform bool ground;
      uniform float floorZ, radius;
      out vec3 n, position, surface;
      void main(){
        vec3 local=xyz;
        if (fill>=0.) local.z=level+(xyz.z-level+.0005)*fill;
        // The recorded sheet has zero thickness and shares the table's
        // plane at rest. Render its upper surface 0.6 mm above that plane.
        if(fabricStart>=0) local.z+=.0006;
        surface=local;
        position=rotation*local+offset;
        if(ground){
          vec2 corner=vec2(gl_VertexID==1 ? 3. : -1.,gl_VertexID==2 ? 3. : -1.);
          position=vec3(corner*2.5*radius,floorZ);
        }
        gl_Position=vec4(projection*position,1.);
        if(ground) gl_Position.z=0.;
        gl_PointSize=max(1.,diameter);
        n=rotation*normal;
        field=cellColor;
        bary=vec3(0.);
        bary[gl_VertexID%3]=1.;
        textile=vec2(0.);
        // Material coordinates on the recorded 17 by 13 cloth grid.
        if (fabricStart>=0) {
          int index=gl_VertexID-fabricStart;
          int cell=index/6;
          vec2 corners[6]=vec2[6](vec2(0),vec2(1,0),vec2(0,1),vec2(0,1),vec2(1,0),vec2(1));
          textile=vec2(cell/12,cell%12)+corners[index%6];
        }
      }`,
    );
    shader(
      gl.FRAGMENT_SHADER,
      `#version 300 es
      precision highp float;
      in vec3 n, position, surface;
      uniform mat3 lightView;
      uniform highp sampler2D shadowMap, viewDepth;
      uniform mat3 cameraView;
      uniform bool casting, ground, lit;
      uniform vec3 keyLight;
      uniform bool liquid;
      uniform sampler2D behind;
      flat in vec3 field;
      in vec3 bary;
      uniform bool mapped, outline;
      in vec2 textile;
      uniform int material;
      uniform float diameter, depthRadius, radius;
      uniform vec3 color,eye;
      out vec4 pixel;

      // Sample a disk in the light's image. Correct for receiver slope so
      // a sloping plane does not shadow itself as the filter widens.
      float shadow(vec3 point, vec3 normal) {
        vec3 q=.5+.5*(lightView*point);
        if(any(lessThan(q,vec3(0.)))||any(greaterThan(q,vec3(1.)))) return 0.;
        vec3 L=lightView*normal;
        vec2 slope=-L.xy/min(-.1*length(L),L.z);
        float texel=1./float(textureSize(shadowMap,0).x);
        float bias=texel*(.55+.65*length(slope));
        float gap=0.;
        for(int i=0;i<4;i++){
          vec2 d=vec2((i&1)==0 ? -.006 : .006, i<2 ? -.006 : .006);
          gap=max(gap,q.z+dot(d,slope)-texture(shadowMap,q.xy+d).r);
        }
        float spread=clamp(gap*.19,1.65*texel,.032);
        // A larger minimum footprint on the ground softens silhouette edges.
        if(ground) spread=.019;
        float angle=6.283*fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))));
        vec2 dir=vec2(cos(angle),sin(angle));
        float occluded=0.;
        for(int i=0;i<20;i++){
          vec2 d=spread*sqrt((float(i)+.5)/20.)*dir;
          float depth=texture(shadowMap,q.xy+d).r;
          if(depth<1.) occluded+=step(depth,q.z+dot(d,slope)-bias);
          dir=mat2(-.73737,.67549,-.67549,-.73737)*dir;
        }
        return occluded/20.;
      }

      // Orthographic depth differences reconstruct neighbours in world space.
      // Only nearby surfaces above the local tangent plane reduce sky light.
      float ambientOcclusion(vec3 point, vec3 N) {
        vec3 q=.5+.5*(cameraView*point);
        float angle=6.283*fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))));
        vec2 dir=vec2(cos(angle),sin(angle));
        float sum=0.;
        for(int i=0;i<16;i++) {
          vec2 d=dir*(.003+float(i)*.0027);
          vec2 uv=q.xy+d;
          if(all(greaterThan(uv,vec2(0.))) && all(lessThan(uv,vec2(1.)))) {
            float z=texture(viewDepth,uv).r;
            vec3 delta=transpose(cameraView)*vec3(d,z-q.z)/length(cameraView[0]);
            float distanceToSample=length(delta);
            float cosine=dot(N,delta)/max(distanceToSample,.000001);
            if(z<1.) sum+=max(0.,cosine-.08)*(1.-smoothstep(.01,.11,distanceToSample));
          }
          dir=mat2(-.73737,.67549,-.67549,-.73737)*dir;
        }
        return min(.75,sum*.13);
      }

      // Long studio panels reflected in coated housings and brushed rails.
      // Coordinates for the surface finish stay in the moving link's frame.
      vec3 finish(vec3 point, vec3 N) {
        vec3 V=normalize(eye-.21*point*length(lightView[0]));
        vec3 R=reflect(-V,N);
        float metal=1.-smoothstep(.11,.25,max(color.r,max(color.g,color.b))-min(color.r,min(color.g,color.b)));
        metal*=smoothstep(.22,.6,color.b);
        vec3 seed=fract(surface*vec3(1773.6,1924.1,1888.3));
        seed+=dot(seed,seed.yzx+31.37);
        float grain=fract((seed.x+seed.y)*seed.z)-.5;
        float phase=dot(surface,vec3(65.,16400.,10900.));
        float brush=sin(phase)/(1.+fwidth(phase));
        vec3 base=pow(color,vec3(2.2))*(1.+grain*.10+metal*.15*brush);
        if(material==1) {
          // Warp and weft, a double border and a stitched hem follow the sheet.
          vec2 weave=sin(textile*100.53)/(1.+fwidth(textile)*18.);
          vec2 edges=min(textile,vec2(16,12)-textile);
          float seam=min(edges.x,edges.y);
          vec2 check=smoothstep(.36,.41,abs(fract(textile*.5)-.5));
          float stripe=max(check.x,check.y);
          base=mix(base*.64,base*.78+vec3(.115),stripe);
          base=mix(base,vec3(.88,.82,.71),.78*(1.-smoothstep(.02,.05,abs(seam-.32))));
          if(seam<.17) base*=.54;
          base*=1.+.18*weave.x+.17*weave.y+.2*grain;
          metal=0.;
        } else if(material==2 || material==3) {
          // Grain stays attached to each moving board in link coordinates.
          vec3 p=material==2 ? surface.yxz : surface;
          float t=p.y+.002*sin(19.*p.x+17.*p.y)+.001*sin(57.*p.x+66.*p.y);
          float rings=1590.*length(vec2(t+.09,p.z+.037)) + 1.2*sin(470.*t);
          base*=1.+.12*sin(193.*t+2.*sin(t*34.))+.06*sin(67.*t)
                +(.12*sin(rings)-.25*pow(.5+.5*cos(rings),8.))/(1.+fwidth(rings)*.55);
          metal=0.;
        }
        float ndl=max(0.,dot(N,keyLight));
        float visible=ndl>0. ? 1.-shadow(point,N) : 0.;
        float facing=max(0.,dot(N,V));
        float rim=pow(clamp(1.-facing,0.,1.),5.);
        vec3 sky=mix(vec3(.23,.21,.19),vec3(.51,.59,.71),N.z*.5+.5);
        vec3 direct=vec3(1.04,.965,.87)*visible*ndl;
        vec3 diffuse=base*(sky+direct+.19*max(0.,N.x));
        float key=pow(max(0.,dot(R,keyLight)),24.)*visible;
        float panel=exp(-9.*R.x*R.x-32.*(R.z-.62)*(R.z-.62))*smoothstep(.0,.6,R.y);
        float strip=exp(-45.*(R.y+.32)*(R.y+.32)-6.*(R.z-.4)*(R.z-.4))*smoothstep(.2,.8,R.x);
        vec3 env=vec3(.09+.21*R.z*R.z+4.*key+3.*panel+1.8*strip);
        vec3 spec=mix(vec3(.04),base*.47,metal);
        if(material==1) env*=.13;
        vec3 rgb=diffuse*(1.-.42*metal)+env*mix(spec,vec3(.8),rim);
        rgb*=1.-ambientOcclusion(point,N);
        // Roll highlights off without lifting the black rubber pads.
        rgb=min(rgb,vec3(.72))+.28*(1.-exp(-max(rgb-.72,vec3(0.))/.28));
        return pow(rgb,vec3(1./2.2));
      }
      void main(){
        gl_FragDepth=gl_FragCoord.z;
        if(ground) {
          vec3 up=vec3(0.,0.,1.);
          float a=.29*shadow(position,up)+.37*ambientOcclusion(position,up);
          pixel=vec4(vec3(.09,.115,.16)*a,a);
          return;
        }
        if(diameter>0.) {
          vec2 p=2.*gl_PointCoord-1.;
          float d=1.-dot(p,p);
          if(d<0.) discard;
          float z=sqrt(d);
          gl_FragDepth-=depthRadius*z;
          if(casting) return;
          if(lit) {
            vec3 normal=transpose(cameraView)*vec3(p.x,-p.y,-z)/length(cameraView[0]);
            vec3 point=position+normal*depthRadius*radius/.3;
            pixel=vec4(finish(point,normal),1.);
            return;
          }
          float l=.71+.3*max(0.,dot(vec3(p,z),vec3(-.4,-.55,.72)));
          pixel=vec4(color*l+vec3(.16*pow(l,12.)),1.);
          return;
        }
        if(casting) return;
        vec3 N=normalize(n);
        if(dot(N,eye)<0.)N=-N;
        vec3 light=normalize(vec3(-.38,-.58,1.));
        float l=.68+.11*N.z+.35*max(0.,dot(N,light))+.04*N.x;
        if(mapped) {
          vec3 edges=smoothstep(vec3(0.),fwidth(bary),bary);
          float line=min(edges.x,min(edges.y,edges.z));
          pixel=vec4(field*(.84+.17*l)*(outline ? .82+.18*line : 1.),1.);
          return;
        }
        if(liquid) {
          // Approximate transmission through the front interface. Sample only
          // the opaque scene so overlapping triangles never tint water twice.
          vec2 size=vec2(textureSize(behind,0));
          vec2 uv=gl_FragCoord.xy/size;
          vec2 offset=(cameraView*N).xy/length(cameraView[0]);
          vec4 back=texture(behind,uv+.017*offset);
          vec3 under=back.rgb+(1.-back.a)*vec3(.89,.94,.97);
          vec3 V=normalize(eye-.21*position/radius);
          vec3 R=reflect(-V,N);
          float grazing=pow(clamp(1.-dot(N,V),0.,1.),4.);
          vec3 sky=mix(vec3(.12,.28,.34),vec3(.85,.97,1.),smoothstep(-.3,.6,R.z));
          float window=exp(-10.*R.x*R.x-55.*(R.z-.47)*(R.z-.47));
          float line=exp(-110.*(R.x+.62)*(R.x+.62)-10.*(R.y-.65)*(R.y-.65));
          float highlight=pow(max(0.,dot(R,keyLight)),90.);
          vec3 transmit=under*vec3(.48,.76,.8)+vec3(.013,.082,.125);
          vec3 water=mix(transmit,sky,.16+.62*grazing)+(.33*window+.21*line+.7*highlight);
          pixel=vec4(water,1.);
          return;
        }
        if(lit) {
          pixel=vec4(finish(position,N),1.);
          return;
        }
        float spec=.17*pow(max(0.,dot(normalize(eye+light),N)),25.);
        float rim=pow(1.-max(dot(N,eye),0.),3.)*.085;
        pixel=vec4(color*l+vec3(spec+rim+.017),1.);
      }`,
    );
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(prog));
    gl.useProgram(prog);
    gl.enable(gl.DEPTH_TEST);
    return prog;
  }
  function bounds(vertices) {
    const lo = [Infinity, Infinity, Infinity],
      hi = mul(lo, -1);
    for (let i = 0; i < vertices.length; i += 6)
      for (let j = 0; j < 3; j++) {
        lo[j] = Math.min(lo[j], vertices[i + j]);
        hi[j] = Math.max(hi[j], vertices[i + j]);
      }
    return { mid: mul(add(hi, lo), 0.5), half: mul(sub(hi, lo), 0.5) };
  }
  const mat = (x, y, z) => [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]];

  function displayPose(part, frame) {
    const pose = frame.poses[part.id] || fixed;
    if (part.signal === "landing_pad") {
      const compressed = fixed.slice();
      const depth = clamp(0.025 - frame.state[0], 0, 0.012);
      compressed[11] = 1 - depth / 0.012;
      compressed[2] = -depth;
      return compressed;
    }
    if (part.signal === "piston") {
      const piston = pose.slice();
      piston[11] += pose[2] / (part.half[2] * 2);
      piston[2] = 0;
      return piston;
    }
    if (part.signal !== "rod") return pose;
    // These prismatic probes slide on world X. The decorative rod
    // ends at the probe origin and telescopes from a fixed housing.
    const rod = pose.slice();
    rod[3] = 1 + pose[0] / (part.half[0] * 2);
    return rod;
  }
  class View {
    constructor(canvas, base) {
      this.canvas = canvas;
      this.base = base;
      const gl = canvas.getContext("webgl2", { antialias: true, alpha: true });
      this.gl = gl;
      if (gl) {
        this.program = program(gl);
        this.shadow = shadowTarget(gl);
        this.depth = shadowTarget(gl);
        gl.uniform1i(gl.getUniformLocation(this.program, "viewDepth"), 1);
        gl.uniform1i(gl.getUniformLocation(this.program, "behind"), 2);
        this.waterBuffer = gl.createBuffer();
        this.background = gl.createTexture();
        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, this.background);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.activeTexture(gl.TEXTURE0);
        this.uniforms = new Map();
        const count = gl.getProgramParameter(this.program, gl.ACTIVE_UNIFORMS);
        for (let i = 0; i < count; i++) {
          const { name } = gl.getActiveUniform(this.program, i);
          this.uniforms.set(name, gl.getUniformLocation(this.program, name));
        }
        this.fieldBuffer = gl.createBuffer();
        this.buffer = gl.createBuffer();
        this.bindGeometry(this.buffer);
      } else this.fallback = canvas.getContext("2d");
    }

    bindGeometry(buffer) {
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      for (let i = 0; i < 2; i++) {
        gl.enableVertexAttribArray(i);
        gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 24, i * 12);
      }
    }

    model(data, mode = "illustrated") {
      this.data = data;
      const skin = mode === "illustrated" ? housing(data.example) : [];
      const first = data.frames[0];
      const detailed = mode === "illustrated" && first.vertices && Object.hasOwn(featured, data.example);
      const water = data.mesh.some((m) => m.name === "Water" && m.radius);
      this.lastField = null;
      const all = [];
      function piece(
        verts,
        name,
        color,
        signal,
        id = name ? data.mesh.findIndex((m) => m.name === name) : -1,
      ) {
        const start = all.length / 6;
        for (const n of verts) all.push(n);
        if (name && id < 0) throw Error("Missing link " + name);
        const wood = [
          "#b97642",
          "#f6bb77",
          "#cf8e51",
          "#df9955",
          "#c58c58",
          "#b07b53",
          "#ce9758",
          "#e1b87a",
        ].includes(color);
        const material =
          mode === "illustrated" && wood
            ? data.example === "bowling" || data.example === "door"
              ? 3
              : 2
            : 0;
        return { ...bounds(verts), color: rgb(color), id, start, count: verts.length / 6, signal, material };
      }
      this.parts = skin.length
        ? skin.map((p) => piece(solid(p), p.link, p.color, p.signal))
        : data.mesh.flatMap((m, i) => {
            let verts = m.radius ? cloud(m.xyz) : collisions(m);
            const color = m.color || palette[i % palette.length];
            // Never change topology on a measured or deforming surface.
            if (
              detailed &&
              !m.radius &&
              !first.vertices[i] &&
              !first.temperature?.[i] &&
              !first.stress?.[i]
            ) {
              const { mid, half } = bounds(verts);
              if (Math.hypot(...mid) < 1e-7) {
                const { parts, replace } = fittings(
                  data.example,
                  m,
                  half,
                  water,
                  (name) => first.poses[data.mesh.findIndex((other) => other.name === name)],
                );
                if (!replace && m.xyz.length === 936 && Math.max(...half) - Math.min(...half) < 1e-7)
                  verts = solid({ position: [0, 0, 0], size: [half[0] * 1000], sides: 48 });
                if (!replace && m.xyz.length === 24)
                  verts = solid({ position: [0, 0, 0], size: mul(half, 2000), r: Math.min(...half) * 165 });
                // One draw per finish on this moving link, including all screws and markings.
                const groups = new Map();
                if (!replace) groups.set(color, verts);
                for (const p of parts) {
                  if (!groups.has(p.color)) groups.set(p.color, []);
                  for (const v of solid(p)) groups.get(p.color).push(v);
                }
                return Array.from(groups, ([finish, vertices]) => piece(vertices, m.name, finish, null, i));
              }
            }
            const part = piece(verts, m.name, color, null, i);
            if (m.radius) {
              // Inlets append particles. Reserve room for the largest recorded sample.
              const count = Math.max(...data.frames.map((f) => f.vertices[i].length / 3));
              for (let j = part.count; j < count; j++) all.push(0, 0, 0, 0, 0, 1);
              part.radius = m.radius;
              if (detailed && m.name === "Water") part.spacing = waterSpacing(m);
            }
            return part;
          });
      this.vertices = new Float32Array(all);
      if (this.gl) this.gl.bufferData(this.gl.ARRAY_BUFFER, this.vertices, this.gl.DYNAMIC_DRAW);
      // Use the swept bounds, so the camera stays still while the robot moves.
      const lo = [Infinity, Infinity, Infinity],
        hi = mul(lo, -1);
      for (const p of this.parts)
        for (const f of p.id < 0 ? [data.frames[0]] : data.frames) {
          const dynamic = f.vertices?.[p.id];
          if (dynamic) {
            for (let j = 0; j < dynamic.length; j++) {
              const axis = j % 3;
              lo[axis] = Math.min(lo[axis], dynamic[j] - (p.radius || 0));
              hi[axis] = Math.max(hi[axis], dynamic[j] + (p.radius || 0));
            }
            continue;
          }
          const pose = displayPose(p, f),
            xyz = translate(p.mid, pose);
          for (let i = 0; i < 3; i++) {
            const r = dot(p.half, pose.slice(3 + i * 3, 6 + i * 3).map(Math.abs));
            lo[i] = Math.min(lo[i], xyz[i] - r);
            hi[i] = Math.max(hi[i], xyz[i] + r);
          }
        }
      this.center = mul(add(lo, hi), 0.5);
      this.half = mul(sub(hi, lo), 0.5);
      this.floor = skin.length ? lo[2] : (data.floor ?? lo[2]);
      this.radius = Math.max(0.001, Math.hypot(...this.half));
      this.illustrated = mode === "illustrated";
      this.home();
    }
    home() {
      const info = catalog[this.data.example];
      this.yaw = info?.[2] ?? -1.08;
      this.pitch = info?.[3] ?? 0.54;
      this.zoom = 1;
    }
    project(p) {
      const d = sub(p, this.center);
      return [
        this.canvas.width / 2 + this.scale * dot(this.right, d),
        this.canvas.height / 2 - this.scale * dot(this.up, d),
      ];
    }
    draw(f, options = {}) {
      const { gl, canvas } = this;
      const w = canvas.width,
        h = canvas.height;
      const a = Math.cos(this.yaw),
        b = Math.sin(this.yaw),
        c = Math.cos(this.pitch),
        s = Math.sin(this.pitch);
      const right = (this.right = [-b, a, 0]),
        up = (this.up = [-s * a, -s * b, c]),
        eye = (this.eye = [c * a, c * b, s]);
      const extent = (axis) => Math.max(0.0001, dot(this.half, axis.map(Math.abs)));
      const scale = (this.scale =
        this.zoom *
        Math.min(
          (w * (!options.preview && w / h < 1.3 ? 0.397 : 0.46)) / extent(right),
          (h * (options.preview ? 0.463 : 0.389)) / extent(up),
        ));
      if (this.base) this.ground(options);
      const { field, range } = options;
      const mappedColor = (v) => heat((v - range[0]) / (range[1] - range[0]));
      if (gl && field) {
        // Both renderers use one measured value per surface triangle.
        if (this.lastField !== field || this.lastRange !== range) {
          const colors = new Float32Array(this.vertices.length / 2);
          for (const part of this.parts) {
            if (!field[part.id]) continue;
            let j = part.start * 3;
            for (const v of field[part.id]) {
              const color = mappedColor(v);
              for (let k = 0; k < 3; k++, j += 3) colors.set(color, j);
            }
          }
          gl.bindBuffer(gl.ARRAY_BUFFER, this.fieldBuffer);
          gl.bufferData(gl.ARRAY_BUFFER, colors, gl.DYNAMIC_DRAW);
          gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);
          gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
          this.lastField = field;
          this.lastRange = range;
        }
        gl.enableVertexAttribArray(2);
      } else if (gl) gl.disableVertexAttribArray(2);
      const faces = [],
        draws = [];
      let water;
      for (const part of this.parts) {
        const pose = displayPose(part, f);
        const value = f.state[this.data.names.indexOf(part.signal)];
        // Each tank has a 50 cm² section. Stretch a 1 mm disk from its own base.
        const level = part.mid[2];
        const liquid = part.signal === "volume_ml" || part.signal === "supply_ml";
        const fill = liquid ? clamp(value * 0.2, 0, 60) : -1;
        if (fill === 0) continue;
        let color = part.signal === "pressed" && value ? rgb("#42de9a") : part.color;
        if (part.signal === "vacuum_Pa" && value > 0) color = rgb("#4dd89b");
        if (part.signal === "heat_W" && value > 0) color = rgb("#fc6426");
        if (options.muted?.has(part.id)) continue;
        if (options.focus != null && part.id !== options.focus) color = color.map((x) => 0.64 + 0.3 * x);
        const mesh = this.data.mesh[part.id],
          xyz = f.vertices?.[part.id];
        if (gl && part.spacing && !field && this.shadow && this.depth) {
          // Tank particles are recorded in world coordinates. Their surface can
          // grow or split, so it cannot share fixed offsets with rigid parts.
          if (part.last !== xyz) {
            const surface = waterSurface(xyz, part.spacing);
            gl.bindBuffer(gl.ARRAY_BUFFER, this.waterBuffer);
            gl.bufferData(gl.ARRAY_BUFFER, surface, gl.DYNAMIC_DRAW);
            gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
            part.surfaceCount = surface.length / 6;
            part.last = xyz;
          }
          water = part;
          continue;
        }
        if (xyz && part.last !== xyz) {
          const vertices = part.radius ? cloud(xyz) : new Float32Array(collisions({ ...mesh, xyz }));
          part.count = vertices.length / 6;
          if (gl) gl.bufferSubData(gl.ARRAY_BUFFER, part.start * 24, vertices);
          else this.vertices.set(vertices, part.start * 6);
          part.last = xyz;
        }
        if (gl) {
          draws.push({
            part,
            color,
            fill,
            level,
            fabric: this.illustrated && xyz && mesh.name === "Fabric",
            rotation: mat(pose.slice(3, 6), pose.slice(6, 9), pose.slice(9, 12)),
            offset: sub(pose.slice(0, 3), this.center),
          });
        } else if (part.radius) {
          for (let i = 0; i < xyz.length; i += 3) {
            const point = xyz.slice(i, i + 3);
            faces.push([dot(eye, point), point, mesh.color, part.radius * scale]);
          }
        } else {
          for (let i = part.start * 6; i < (part.start + part.count) * 6; i += 18) {
            const tri = [i, i + 6, i + 12].map((j) => {
              const local = this.vertices.slice(j, j + 3);
              if (fill >= 0) local[2] = level + (local[2] - level + 0.0005) * fill;
              return translate(local, pose);
            });
            const n = unit(cross(sub(tri[1], tri[0]), sub(tri[2], tri[0])));
            const values = field?.[part.id];
            const tint = values ? mappedColor(values[(i - part.start * 6) / 18]) : color;
            const light =
              (values ? 0.92 : 0.68) + (values ? 0.1 : 0.34) * Math.abs(dot(n, [-0.32, -0.55, 0.79]));
            faces.push([
              dot(eye, add(tri[0], add(tri[1], tri[2]))),
              tri,
              "rgb(" + tint.map((x) => Math.round(light * x * 255)).join(",") + ")",
            ]);
          }
        }
      }
      if (gl) {
        // Resolve moving geometry once, then draw exactly the same parts from
        // the light and the eye. Keep field colours and collision views unlit.
        const lit = !!this.shadow && !!this.depth && !field && (this.illustrated || !!f.vertices);
        const loc = (name) => this.uniforms.get(name);
        const cameraView = mat(
          mul(right, (2 * scale) / w),
          mul(up, (2 * scale) / h),
          mul(eye, -0.6 / this.radius),
        );
        const render = (casting) => {
          gl.uniform1i(loc("casting"), casting);
          for (const { part, rotation, offset, color, fill, level, fabric } of draws) {
            gl.uniform1i(loc("fabricStart"), fabric ? part.start : -1);
            if (!casting) {
              gl.uniform1i(loc("mapped"), field?.[part.id] ? 1 : 0);
              gl.uniform1i(loc("material"), fabric ? 1 : part.material);
              gl.uniform3fv(loc("color"), color);
            }
            const r = (part.radius || 0) / this.radius;
            gl.uniform1f(loc("diameter"), casting ? 0.96 * shadowSize * r : 2 * scale * (part.radius || 0));
            gl.uniform1f(loc("depthRadius"), (casting ? 0.48 : 0.3) * r);
            gl.uniformMatrix3fv(loc("rotation"), false, rotation);
            gl.uniform3fv(loc("offset"), offset);
            gl.uniform1f(loc("fill"), fill);
            gl.uniform1f(loc("level"), level);
            gl.drawArrays(part.radius ? gl.POINTS : gl.TRIANGLES, part.start, part.count);
          }
        };
        gl.uniform1i(loc("lit"), lit);
        if (lit) {
          const u = unit(cross([0, 0, 1], keyLight));
          const lightView = mul(mat(u, cross(keyLight, u), mul(keyLight, -1)), 0.96 / this.radius);
          gl.uniform3fv(loc("keyLight"), keyLight);
          gl.uniformMatrix3fv(loc("lightView"), false, lightView);
          // Both depth maps cover the swept sphere. Equal scale on all
          // axes preserves point sprites and keeps distances independent of zoom.
          const depthView = mul(mat(right, up, mul(eye, -1)), 0.96 / this.radius);
          gl.uniformMatrix3fv(loc("cameraView"), false, depthView);
          gl.uniform1f(loc("radius"), this.radius);
          gl.viewport(0, 0, shadowSize, shadowSize);
          for (const [target, unit, matrix] of [
            [this.shadow, gl.TEXTURE0, lightView],
            [this.depth, gl.TEXTURE1, depthView],
          ]) {
            gl.uniformMatrix3fv(loc("projection"), false, matrix);
            gl.activeTexture(unit);
            gl.bindTexture(gl.TEXTURE_2D, null);
            gl.bindFramebuffer(gl.FRAMEBUFFER, target.buffer);
            gl.clear(gl.DEPTH_BUFFER_BIT);
            render(true);
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            gl.bindTexture(gl.TEXTURE_2D, target.texture);
          }
          gl.activeTexture(gl.TEXTURE0);
        }
        gl.viewport(0, 0, w, h);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.uniformMatrix3fv(loc("projection"), false, cameraView);
        gl.uniform3fv(loc("eye"), eye);
        gl.uniform1i(loc("outline"), f.stress ? 1 : 0);
        if (lit && s > 0 && this.vertices.length >= 18) {
          // Receive shadows on a transparent plane behind the entire model.
          gl.uniform1i(loc("ground"), 1);
          gl.uniform1f(loc("floorZ"), this.floor - this.center[2]);
          gl.depthMask(false);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
          gl.depthMask(true);
          gl.uniform1i(loc("ground"), 0);
        }
        render(false);
        if (water?.surfaceCount) {
          gl.activeTexture(gl.TEXTURE2);
          gl.copyTexImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 0, 0, w, h, 0);
          gl.activeTexture(gl.TEXTURE0);
          this.bindGeometry(this.waterBuffer);
          gl.uniform1i(loc("liquid"), 1);
          gl.uniform1i(loc("mapped"), 0);
          gl.uniform1i(loc("fabricStart"), -1);
          gl.uniform1f(loc("diameter"), 0);
          gl.uniform1f(loc("fill"), -1);
          gl.uniformMatrix3fv(loc("rotation"), false, fixed.slice(3));
          gl.uniform3fv(loc("offset"), mul(this.center, -1));
          gl.drawArrays(gl.TRIANGLES, 0, water.surfaceCount);
          gl.uniform1i(loc("liquid"), 0);
          this.bindGeometry(this.buffer);
        }
      } else {
        const ctx = this.fallback;
        ctx.clearRect(0, 0, w, h);
        for (const [, tri, style, radius] of faces.sort((a, b) => a[0] - b[0])) {
          if (radius) {
            const [x, y] = this.project(tri);
            ctx.fillStyle = style;
            ctx.beginPath();
            ctx.arc(x, y, radius, 0, 2 * Math.PI);
            ctx.fill();
            ctx.fillStyle = "#ffffff38";
            ctx.beginPath();
            ctx.arc(x - radius * 0.3, y - radius * 0.35, radius * 0.44, 0, 2 * Math.PI);
            ctx.fill();
            continue;
          }
          ctx.fillStyle = ctx.strokeStyle = style;
          ctx.lineWidth = 0.65;
          ctx.beginPath();
          for (const v of tri) ctx.lineTo(...this.project(v));
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        }
      }
    }
    ground(options) {
      const c = this.base.getContext("2d"),
        w = c.canvas.width,
        h = c.canvas.height;
      c.clearRect(0, 0, w, h);
      const gap = 10 ** Math.floor(Math.log10(this.radius)) * 0.5;
      if (options.grid) {
        c.lineWidth = Math.max(1, w / 1400);
        for (let i = -42; i <= 42; i++) {
          c.strokeStyle = i % 5 ? "#3e5c7815" : "#3e5c7829";
          c.beginPath();
          for (let j = 0; j < 2; j++) {
            const p = [...this.center];
            p[2] = this.floor;
            p[j] += gap * i;
            p[1 - j] -= gap * 42;
            c.moveTo(...this.project(p));
            p[1 - j] += gap * 84;
            c.lineTo(...this.project(p));
          }
          c.stroke();
        }
      }
      const [x, y] = this.project([this.center[0], this.center[1], this.floor]);
      const r = this.scale * Math.hypot(this.half[0], this.half[1]) * 1.32;
      c.save();
      c.translate(x, y);
      c.scale(1, Math.max(0.15, Math.sin(this.pitch)));
      const grad = c.createRadialGradient(0, 0, 0, 0, 0, r);
      grad.addColorStop(0, "#27364c4d");
      grad.addColorStop(0.6, "#27364c1f");
      grad.addColorStop(1, "#27364c00");
      c.fillStyle = grad;
      c.fillRect(-r, -r, 2 * r, 2 * r);
      c.restore();
    }
  }
  return { View, data, featured, catalog, palette, fieldColors, clamp, dot, mul };
})();

// Shared controls use inline vector icons so exports also work offline.
const UI = (() => {
  const paths = {
    save: "M6 3h12v18l-6-4-6 4Z",
    search: "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0zm-2 5 6 6",
    list: "M8 6h13M8 12h13M8 18h13M3 6h1M3 12h1M3 18h1",
    grid: "M3 3h7v7H3zm11 0h7v7h-7zM3 14h7v7H3zm11 0h7v7h-7Z",
    chevron: "m6 9 6 6 6-6",
    sort: "M3 6h14M3 12h10M3 18h6m9-8v10m-4-4 4 4 4-4",
    cube: "m12 2 9 5v10l-9 5-9-5V7Zm0 10 9-5m-9 5L3 7m9 5v10",
    clamp: "M5 4h14v4H5zm7 0V1m-6 7-3 6 4 7m11-13 3 6-4 7m-9-5a4 4 0 1 0 8 0 4 4 0 1 0-8 0",
    settings:
      "M3 7h8m4 0h6M3 17h3m4 0h11m-10-10a2 2 0 1 1 4 0 2 2 0 1 1-4 0m-5 10a2 2 0 1 1 4 0 2 2 0 1 1-4 0",
    grains:
      "M9 6a3 3 0 1 0 6 0 3 3 0 1 0-6 0M3 16a3 3 0 1 0 6 0 3 3 0 1 0-6 0m12 0a3 3 0 1 0 6 0 3 3 0 1 0-6 0",
    water: "M12 2c-3 4-7 8-7 12a7 7 0 1 0 14 0c0-4-4-8-7-12zm-3 12a3 3 0 0 0 3 3",
    drive: "M13 2 4 14h7l-1 8 10-13h-8z",
    vibration: "M2 12h2l2-6 3 12 3-12 3 12 3-12 2 6h2M2 6v12M22 6v12",
    gauge: "M3 18a10 10 0 1 1 18 0H3ZM12 14l5-6M12 5v2M5 12h2M17 12h2",
    cable: "M4 18v-7a8 8 0 0 1 16 0v4m-8-9a5 5 0 1 0 0 10 5 5 0 1 0 0-10M2 18h4v4H2zM18 15h4v4h-4z",
    clock: "M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0m9-5v6l4 2",
    arrow: "M5 12h14m-6-6 6 6-6 6",
    back: "M20 12H4m7-7-7 7 7 7",
    download: "M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4",
    reset: "M3 11a9 9 0 1 1 2 7M3 4v7h7",
    play: "M6 4v16l13-8z",
    pause: "M6 5h4v14H6zm8 0h4v14h-4z",
    next: "M18 5v14M5 5l9 7-9 7z",
    prev: "M6 5v14m13-14-9 7 9 7z",
    plus: "M4 12h16m-8-8v16",
    minus: "M4 12h16",
    full: "M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",
    focus: "M3 8V3h5m8 0h5v5M3 16v5h5m8 0h5v-5M8 12a4 4 0 1 0 8 0 4 4 0 1 0-8 0",
    force: "m13 2-9 12h7l-1 8 10-13h-8z",
    pulse: "M2 12h5l3-8 4 16 3-8h5",
    layers: "m12 2 10 5-10 5L2 7zm-10 10 10 5 10-5M2 17l10 5 10-5",
    upload: "M12 16V4m-5 5 5-5 5 5M4 16v4h16v-4",
    copy: "M8 8h12v13H8zm-4 8H3V3h12v1",
    camera: "M3 7h4l2-3h6l2 3h4v13H3zm5 6a4 4 0 1 0 8 0 4 4 0 1 0-8 0",
  };
  function icon(name) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    for (const [k, v] of Object.entries({
      viewBox: "0 0 24 24",
      stroke: "currentColor",
      fill: ["play", "pause"].includes(name) ? "currentColor" : "none",
      "stroke-linejoin": "round",
      "stroke-linecap": "round",
      "stroke-width": 1.7,
      "aria-hidden": true,
    }))
      svg.setAttribute(k, v);
    const path = document.createElementNS(svg.namespaceURI, "path");
    path.setAttribute("d", paths[name] || paths.cube);
    svg.append(path);
    return svg;
  }
  document.querySelectorAll("[data-icon]").forEach((el) => el.prepend(icon(el.dataset.icon)));
  const key = "robophysics.saved.v1";
  const saved = new Set();
  try {
    for (const id of JSON.parse(localStorage.getItem(key) || "[]"))
      if (typeof id === "string" && Object.hasOwn(Studio.catalog, id)) saved.add(id);
  } catch {}
  function bookmark(id) {
    if (saved.has(id)) saved.delete(id);
    else saved.add(id);
    try {
      localStorage.setItem(key, JSON.stringify([...saved]));
    } catch {}
  }
  return { icon, saved, bookmark };
})();
