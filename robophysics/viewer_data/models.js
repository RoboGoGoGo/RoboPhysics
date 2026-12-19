// Fitted display parts in the recorded link's local frame (millimetres).
// Nothing here is used to advance a world or generate a sensor observation.
function fittings(scene, mesh, half, water, poseOf) {
  const name = mesh.name,
    color = mesh.color,
    parts = [];
  const [a, b, c] = half.map((v) => 1000 * v);
  const steel = "#b0bfcb",
    bright = "#dce4eb",
    alloy = "#687e91",
    graphite = "#293b4a",
    black = "#111b25",
    brass = "#d49849",
    amber = "#ff9d25",
    blue = "#138d97";
  const signs = [-1, 1];
  const box = (color, x, y, z, w, d, h, r = 0, angle = 0, axis = 2) =>
    parts.push({ color, position: [x, y, z], size: [w, d, h], r, angle, axis });
  const cyl = (color, x, y, z, r, l, axis = 2, sides = 20) =>
    parts.push({ color, position: [x, y, z], size: [r, l], axis, sides });
  // Recessed hex sockets. Local z is the face normal, or -y for a front panel.
  function screw(x, y, z, r, front = false) {
    const ring = (t, radius, h, col, n) =>
      cyl(col, x, y - (front ? t : 0), z + (front ? 0 : t), r * radius, r * h, front ? 1 : 2, n);
    ring(0.05, 1.23, 0.18, black, 12);
    ring(0.2, 1, 0.28, steel, 12);
    ring(0.35, 0.49, 0.04, black, 6);
  }
  function lid(r, z = c) {
    for (const i of signs) for (const j of signs) screw(i * (a - 2.6 * r), j * (b - 2.6 * r), z, r);
  }
  function face(r, x = a - 2.6 * r, z = c - 2.6 * r) {
    for (const i of signs) for (const j of signs) screw(i * x, -b, j * z, r, true);
  }
  function ribs(x, y, z, length, count, spacing) {
    for (let i = 0; i < count; i++)
      box(black, x + (i - (count - 1) / 2) * spacing, y, z, spacing * 0.45, spacing * 0.26, length);
  }
  function scale(length, y, z, n, h) {
    for (let i = -n; i <= n; i++)
      box(bright, (i * length) / n, y, z, h * 0.12, h * (i % 5 ? 0.55 : 1), h * 0.05);
  }
  let replace = false;
  // A cutaway test rig leaves the load path visible from the front.
  // The ram follows the moving plate. Its guide and bridge stay on the base.
  const presses = [
    "squeeze",
    "stiffening",
    "relax",
    "hysteresis",
    "buckle",
    "twistrate",
    "foam",
    "twist",
    "shear",
  ];
  const indentation = ["indent", "strike", "recovery", "flexure"].includes(scene);
  if (presses.includes(scene) && (/^Base /.test(name) || name === "Clamp")) {
    const upper = name === "Clamp" ? "Moving jaw" : name.replace("Base", "Platen");
    const top = 1000 * (poseOf(upper)[2] - poseOf(name)[2]) + 0.85 * a;
    const y = b * 1.62;
    box(graphite, 0, 0.39 * b, -c, 2.07 * a, 2.9 * b, 2 * c, 0.065 * a);
    box(alloy, 0, y, 0.5 * top, 1.3 * a, b * 0.36, top, 0.08 * a);
    box(black, 0, y - 0.2 * b, 0.5 * top, 0.88 * a, 0.08 * b, top * 0.85);
    box(graphite, 0, 0.72 * b, top, 1.45 * a, b * 2.15, 0.34 * a, 0.06 * a);
    if (scene === "shear") {
      box(steel, 0.2 * a, 0, top - 0.18 * a, 1.79 * a, 0.63 * a, 0.21 * a, 0.04 * a);
      box(black, 0.2 * a, -0.32 * a, top - 0.18 * a, 1.7 * a, 0.04 * a, 0.06 * a);
    } else {
      cyl(steel, 0, 0, top + 0.12 * a, 0.45 * a, 0.9 * a, 2, 40);
      cyl(graphite, 0, 0, top + 0.62 * a, 0.4 * a, 0.37 * a);
      cyl(black, 0, 0, top + 0.81 * a, 0.24 * a, 0.08 * a, 2, 6);
    }
    for (const i of signs) {
      cyl(steel, i * 0.56 * a, y - 0.23 * b, 0.5 * top, 0.065 * a, top);
      screw(i * 0.53 * a, 1.55 * b, top + 0.17 * a, 0.08 * a);
    }
    lid(0.058 * a);
    box(black, 0, -b, -c, a, 0.08 * b, 1.2 * c);
    ribs(0, -1.04 * b, -c, 0.76 * c, 7, 0.11 * a);
  } else if (presses.includes(scene) && (/^Platen /.test(name) || name === "Moving jaw")) {
    box(graphite, 0, 0, c, 1.84 * a, 1.84 * b, c * 0.85, 0.045 * a);
    cyl(alloy, 0, 0, c * 1.55, a * 0.62, c);
    if (scene === "shear") {
      cyl(steel, 0, 0, 0.32 * a, a * 0.23, 0.64 * a);
      box(graphite, 0, 0, 0.62 * a, 0.49 * a, 0.75 * a, 0.27 * a, 0.04 * a);
    } else {
      cyl(steel, 0, 0, c + 0.69 * a, a * 0.23, 1.38 * a);
    }
    cyl(black, 0, 0, 2 * c, 0.35 * a, 0.09 * a);
    lid(0.065 * a, 1.43 * c);
    for (let i = 0; i < 8; i++) {
      const t = (i * Math.PI) / 4;
      screw(0.5 * a * Math.cos(t), 0.5 * a * Math.sin(t), 2.05 * c, 0.05 * a);
    }
    box(amber, 0.61 * a, -b, 0, a * 0.34, 0.04 * b, 1.4 * c);
  } else if (indentation && name === "Slide") {
    replace = true;
    cyl(steel, 0, 0, 0, a, 2 * c);
    cyl(graphite, 0, 0, -0.24 * c, 1.48 * a, c);
    cyl(alloy, 0, 0, -0.63 * c, 1.58 * a, 0.23 * c);
    cyl(brass, 0, 0, 0.28 * c, 1.47 * a, 0.18 * c, 2, 6);
    cyl(black, 0, 0, c, 1.24 * a, 0.21 * c);
    for (let i = 0; i < 6; i++)
      box(graphite, 0, -a, 0.45 * c + i * 0.085 * c, a * (i % 2 ? 0.45 : 0.83), 0.6, 0.8);
  } else if (indentation && (name === "Base" || name === "Support 1")) {
    const x = -poseOf(name)[0] * 1000,
      z = -poseOf(name)[2] * 1000;
    const width = scene === "flexure" ? 106 : a;
    const back = scene === "flexure" ? 45 : b;
    if (scene === "flexure") box(graphite, x, 0, z - 4, 2 * width, 2 * back, 8, 2);
    box(graphite, x, back * 0.93, z + 56, 43, 16, 119, 3);
    box(black, x, back * 0.93 - 8, z + 65, 28, 3, 90);
    for (const s of signs) {
      cyl(steel, x + s * 14, back * 0.93 - 11, z + 62, 3, 108);
      screw(x + s * width * 0.86, -back * 0.85, z, 2.5);
    }
    // Guide is fixed behind the impactor with clearance for its travel.
    box(alloy, x, back * 0.93, z + 116, 46, 19, 12, 2);
    box(graphite, x, back * 0.93 - 10, z + 116, 21, 1, 6);
    ribs(x, back * 0.93 - 11, z + 116, 4, 5, 3);
  } else if (water && (/^Nozzle/.test(name) || name === "Inlet")) {
    replace = true;
    const vertical = scene === "fountain";
    const dir = name === "Nozzle 2" ? -1 : 1;
    function ring(t, r, h, col, n = 36) {
      cyl(col, vertical ? 0 : t * dir, 0, vertical ? t : 0, r, h, vertical ? 2 : 0, n);
    }
    ring(-9, 21, 13, graphite);
    ring(1, 17, 12, brass, 6);
    ring(9, 16, 9, steel);
    ring(14, 15, 5, graphite);
    ring(19, 14, 7, brass);
    ring(22.6, 12, 0.5, black);
    if (!vertical) {
      ring(-20, 12, 15, steel);
      ring(-27, 15, 6, graphite);
      if (scene === "jets") {
        cyl(alloy, -dir * 24, 0, -79, 8, 165);
        for (const h of [-152, -12]) cyl(brass, -dir * 24, 0, h, 11, 11, 2, 6);
      }
      box(graphite, -dir * 12, 0, 0, 10, 100, 12, 2);
      for (const j of signs) screw(-dir * 12, j * 44, 6, 2.3);
    }
  } else if (water && name.startsWith("Deflector ")) {
    cyl(alloy, 0, 0, 0, 6, 106, 1);
    for (const s of signs) {
      cyl(black, 0, s * 48, 0, 13, 5, 1);
      cyl(steel, 0, s * 52, 0, 10, 4, 1);
      cyl(graphite, 0, s * 55, 0, 6, 3, 1, 6);
    }
  } else if (water && /^Rim /.test(name)) {
    const depth = 1000 * poseOf("Corner 3")[1];
    const side = name.endsWith("1") ? 1 : -1;
    box(graphite, 0, 0, 0, 2 * a, 6, 5, 0.7);
    box(steel, 0, 0, 2.6, 2 * a - 5, 4, 0.7);
    for (const i of signs) {
      box(graphite, i * (a - 3), 0, 0, 12, 10, 11, 1);
      screw(i * (a - 3), 0, 5.6, 1.8);
      box(steel, i * a, (side * depth) / 4, 0, 4, depth / 2, 4, 0.5);
    }
    if (scene === "relay" || scene === "oar") {
      for (const i of signs) {
        box(alloy, i * (a - 9), (side * depth) / 4, -9, 8, depth / 2, 8, 1);
        box(graphite, i * (a - 9), (side * depth) / 2, -12, 9, 9, 16, 1);
      }
    }
  } else if (scene === "reaction" && / panel$/.test(name)) {
    for (const s of signs) {
      box(steel, s * (a - 2), 0, 0, 5, 2 * b, 2 * c + 2);
      box(steel, 0, s * (b - 2), 0, 2 * a, 5, 2 * c + 2);
      box(graphite, 0, 0, s * c, 2 * a - 8, 2 * b - 8, 1);
      for (let i = -2; i <= 2; i++)
        for (let j = -2; j <= 2; j++) {
          box((i + j) % 2 ? "#263968" : "#203563", i * 25, j * 23, s * (c + 1), 24, 22, 1);
          box(alloy, i * 25, j * 23, s * (c + 1.6), 0.8, 22, 0.3);
        }
    }
  } else if (scene === "reaction" && name === "Body") {
    face(5);
    lid(5);
    box(graphite, 0, -b, 0, 116, 3, 51, 3);
    ribs(0, -b - 2, 0, 38, 15, 6);
    for (const s of signs) {
      box(graphite, s * 85, 0, c, 11, 146, 6, 2);
      cyl(brass, s * 76, -b, 0, 9, 14, 1, 6);
      cyl(black, s * 76, -b - 7, 0, 5, 1, 1);
    }
  } else if (
    (name === "Housing" || name === "Motor") &&
    mesh.xyz.length === 216 &&
    Math.abs(b - c) < 0.01
  ) {
    replace = true;
    // Ribbed casing and bolted bearing shields around the local X shaft.
    cyl(graphite, 0, 0, 0, b * 0.9, a * 1.98, 0, 48);
    for (let i = 0; i < 28; i++) {
      const t = (i * Math.PI) / 14;
      box(
        color,
        0,
        0.934 * b * Math.cos(t),
        0.934 * b * Math.sin(t),
        0.16 * b,
        0.067 * b,
        1.5 * a,
        1,
        t,
        0,
      );
    }
    for (const s of signs) {
      cyl(color, s * 0.82 * a, 0, 0, b, 0.19 * a, 0, 48);
      cyl(steel, s * 0.94 * a, 0, 0, b * 0.945, 0.09 * a, 0, 48);
      cyl(graphite, s * a, 0, 0, b * 0.81, 0.07 * a, 0, 40);
      cyl(alloy, s * a, 0, 0, b * 0.35, 0.17 * a, 0, 36);
      for (let i = 0; i < 8; i++) {
        const t = (i * Math.PI) / 4;
        cyl(steel, s * 1.025 * a, 0.7 * b * Math.cos(t), 0.7 * b * Math.sin(t), 0.062 * b, 0.1 * a, 0, 6);
      }
    }
    box(graphite, -a * 0.18, 0, b, a * 0.9, b * 0.92, b * 0.38, 3);
    box(alloy, -a * 0.18, 0, b * 1.2, a * 0.95, b * 0.96, b * 0.08, 1);
    for (const s of signs) {
      screw(a * (-0.18 + s * 0.35), -0.32 * b, b * 1.24, 2);
      cyl(brass, -a * 0.18, s * 0.52 * b, b * 1.02, 6, 9, 1, 6);
      cyl(black, -a * 0.18, s * 0.62 * b, b * 1.02, 4, 5, 1);
    }
  } else if (/^(Coil|Winding) /.test(name)) {
    replace = true;
    cyl("#633223", 0, 0, 0, b * 0.96, 2 * a, 0, 40);
    for (const i of [-1, 0, 1]) cyl("#c47540", i * 0.66 * a, 0, 0, b, a * 0.61, 0, 40);
  } else if (/^(Flywheel|Rotor|Driver)$/.test(name) && mesh.xyz.length === 216 && Math.abs(b - c) < 0.01) {
    replace = true;
    cyl(color, 0, 0, 0, b, 2 * a, 0, 64);
    for (const s of signs) {
      cyl(steel, s * 0.96 * a, 0, 0, b * 1.008, a * 0.13, 0, 64);
      cyl(color, s * 1.03 * a, 0, 0, b * 0.9, a * 0.08, 0, 64);
      cyl(graphite, s * 1.1 * a, 0, 0, b * 0.37, a * 0.21, 0, 40);
      for (let j = 0; j < 8; j++) {
        const t = (j * Math.PI) / 4,
          y = b * 0.64 * Math.cos(t),
          z = b * 0.64 * Math.sin(t);
        cyl(alloy, s * 1.08 * a, y, z, 0.132 * b, 1.2, 0, 20);
        cyl(black, s * 1.12 * a, y, z, 0.105 * b, 1.1, 0, 20);
        cyl(steel, s * 1.23 * a, 0.43 * y, 0.43 * z, 0.044 * b, 2, 0, 6);
      }
    }
  } else if (/^Bearing/.test(name)) {
    const z = 103 - poseOf(name)[2] * 1000;
    box(graphite, 0, 0, -c + 3, a * 2.7, 2.5 * b, 15, 2);
    cyl(graphite, 0, 0, z, b * 0.82, a * 2.2, 0, 40);
    for (const j of signs) {
      cyl(steel, j * a * 1.12, 0, z, b * 0.65, 5, 0);
      cyl(black, j * a * 1.3, 0, z, b * 0.47, 3, 0);
      screw(0, j * b * 0.74, c, 2.5);
    }
  } else if (
    /^(Yoke|Sensor|Isolated payload|Load|Landing plate|Work surface|Free block)$/.test(name) &&
    mesh.xyz.length === 24
  ) {
    const r = Math.min(a, b, c * 2) * 0.105;
    lid(r);
    box(alloy, 0, 0, c, a * 1.63, 1.42 * b, r, 0.16 * r);
    box(black, 0, 0, c + 0.52 * r, a * 1.2, b * 0.87, 0.12 * r);
    for (let i = -3; i <= 3; i++) box(steel, 0, i * b * 0.116, c + 0.59 * r, a * 0.81, 0.04 * b, 0.12 * r);
    box(graphite, 0, -b, 0, 1.4 * a, 0.4 * r, 1.27 * c);
    ribs(-0.26 * a, -b - 0.26 * r, 0, 0.74 * c, 6, 0.085 * a);
    box(amber, 0.41 * a, -b - 0.27 * r, 0, 0.23 * a, 0.18 * r, 0.38 * c);
  } else if (name === "Top bar" || (scene === "hammock" && /^Rail/.test(name))) {
    const hammock = scene === "hammock";
    const height = hammock ? 220 : 350;
    for (const i of signs) {
      const x = hammock ? 0 : i * (a - 10),
        y = hammock ? i * (b - 8) : 0;
      box(alloy, x, y, -height / 2, 13, 13, height, 1.2);
      box(graphite, x, y, -height + 5, hammock ? 36 : 47, hammock ? 33 : 86, 10, 2);
      box(graphite, x, y, -2, 23, 24, 28, 2);
      screw(x, y, 12, 3);
      cyl(black, x, y, -height + 18, 11, 16);
    }
  } else if (/^(Left post|Right post|Frame|Mast|Post \d+)$/.test(name) && mesh.xyz.length === 24) {
    box(graphite, 0, 0, -c + 3, 5 * a, 5 * b, 12, 2);
    for (const i of signs)
      for (const j of signs) screw(i * 1.78 * a, j * 1.65 * b, -c + 9, Math.min(a, b) * 0.24);
    box(black, 0, -b, 0, 0.9 * a, 0.12 * b, 1.88 * c);
    box(steel, 0, -1.06 * b, 0, 0.28 * a, 0.09 * b, 1.85 * c);
    box(graphite, 0, 0, c - 4, 2.28 * a, 2.3 * b, 13, 1.2);
    if (scene === "drape") cyl(steel, 0, -22, 78, 6, 50, 1);
  } else if (/^(Left clip|Right clip|Attachment|Clip \d+)$/.test(name)) {
    face(Math.min(a, c) * 0.14);
    box(graphite, 0, 0, c, a * 1.7, b * 1.85, 2, 0.5);
    cyl(steel, 0, -b, 0, 0.58 * c, 2, 1);
    cyl(black, 0, -b - 1, 0, 0.34 * c, 2, 1, 6);
  } else if (scene === "bowling" && name === "Lane") {
    for (const i of signs) {
      box(black, 0, i * (b - 13), c, 2 * a, 26, 2, 1);
      box(alloy, 0, i * b, c, 2 * a, 6, 21, 2);
      for (let j = 1; j <= 3; j++) cyl(graphite, -24 - 18 * j, i * j * 32, c, 3, 1);
    }
    for (let i = -7; i <= 7; i++) box(i % 3 ? "#ce9758" : "#e1b87a", 0, 20 * i, c, 2 * a - 1, 19.8, 1);
    box(black, -152, 0, c + 1, 4, 300, 0.5);
  } else if (scene === "ramp" && name === "Incline") {
    for (const i of signs) box(graphite, 0, i * (b - 3), c, 2 * a, 7, 12, 1);
    scale(0.94 * a, -b + 20, c, 30, 12);
  } else if (scene === "pinch" && /^Finger/.test(name)) {
    replace = true;
    const side = /1/.test(name) ? -1 : 1;
    box(alloy, 0, 0, 1, 16, 25, 63, 2);
    box(steel, 0, 0, 6, 16.4, 26, 34, 2);
    box(graphite, 0, -13, 6, 8, 1, 24, 0.5);
    box(black, 0, 0, 28, 22, 30, 13, 2);
    for (const z of [25, 31, -12]) screw(0, -15, z, 2, true);
    cyl(graphite, side * 8, 0, -34, 14, 11, 0);
    cyl(steel, side * 14, 0, -34, 11, 3, 0);
    cyl(black, side * 16, 0, -34, 6, 2, 0, 8);
  } else if (name === "Lift carriage" || (scene === "forcehold" && name === "Carriage")) {
    replace = true;
    box(graphite, 0, 0, 0, a * 2, b * 2, c * 2, 2);
    if (scene === "pinch")
      for (const i of signs) {
        box(graphite, i * 48, 27, 0, 16, 32, 13, 2);
        cyl(alloy, i * 48, 42, 0, 10, 21);
      }
    box(alloy, 0, 0, c + 3, 2 * a - 4, 2 * b - 2, 6, 2);
    box(steel, 0, -b, 0, 1.84 * a, 1, c * 0.74);
    box(black, 0, -b - 0.6, 0, 1.78 * a, 0.5, 2);
    box(bright, 0, 0, c + 9, a * 0.96, b * 2.12, 12, 3);
    box(graphite, 0, -b - 1, c + 9, a * 0.69, 1, 7);
    ribs(-a * 0.09, -b - 1.8, c + 9, 4, 6, 2.6);
    cyl(blue, a * 0.21, -b - 2, c + 9, 1.85, 1, 1);
    cyl(graphite, 0, 0, c + 16, b * 0.95, 4);
    cyl(steel, 0, 0, c + 20, b * 0.75, 5);
    cyl(black, 0, 0, c + 23, b * 0.42, 1.5);
    for (const i of signs) {
      box(alloy, i * (a - 5), 0, 0, 9, b * 2 + 1, c * 2 + 1, 1.5);
      screw(i * (a - 5), -b - 1, 0, 2.3, true);
      for (const j of signs) screw(i * (a - 8), j * b * 0.6, c + 6, 2);
    }
  } else if (scene === "forcehold" && /jaw/.test(name)) {
    const s = name.startsWith("Left") ? -1 : 1;
    box(steel, s * 6, 0, 16, 6, 58, 102, 2);
    box(graphite, s * 8, 0, 16, 4, 44, 81, 2);
    box(black, s * 5, 0, 64, 14, 36, 15, 1.5);
    for (const z of [-44, 20, 58]) screw(0, -b, z, 1.9, true);
    for (const z of [-20, -13, -6, 1, 8]) box(steel, s * 10, 0, z, 1, 34, 2);
  } else if (scene === "differential" && name === "Chassis") {
    replace = true;
    box(black, 0, 0, -11, 132, 101, 20, 7);
    box(steel, 0, 0, 0, 126, 103, 8, 3);
    box(color, -4, 0, 12, 113, 94, 21, 6);
    box(graphite, -5, 0, 23, 77, 66, 4, 2);
    for (const i of signs) for (const j of signs) screw(i * 44 - 4, j * 39, 23, 3);
    for (const i of signs) {
      cyl(black, 57, i * 32, 2, 13, 19, 0);
      cyl(steel, 67, i * 32, 2, 11, 4, 0);
      cyl("#143557", 70, i * 32, 2, 8, 3, 0);
      box(amber, -61, i * 29, 11, 7, 18, 8, 2);
      for (let k = 0; k < 6; k++) box(black, -48 + k * 5, i * 47, 12, 2, 1, 9);
    }
    cyl(black, -7, 0, 30, 26, 10);
    cyl(steel, -7, 0, 38, 22, 8);
    cyl(black, -7, 0, 45, 20, 9);
    cyl(amber, -7, 0, 51, 22, 4);
    cyl(graphite, -7, 0, 54, 16, 3);
    for (const y of [-19, 19]) cyl(steel, 26, y, 27, 3, 5);
  } else if (scene === "differential" && /wheel/.test(name)) {
    replace = true;
    cyl(black, 0, 0, 0, 33, 24, 1, 40);
    for (let i = 0; i < 24; i++) {
      const t = (i * Math.PI) / 12;
      box(graphite, 33 * Math.cos(t), 0, 33 * Math.sin(t), 4, 6, 23, 0.6, t, 1);
    }
    for (const i of signs) {
      cyl(alloy, 0, i * 12, 0, 23, 2, 1);
      cyl(steel, 0, i * 13, 0, 18, 2, 1);
      cyl(graphite, 0, i * 15, 0, 8, 4, 1, 6);
      for (let k = 0; k < 6; k++)
        cyl(black, 13 * Math.cos((k * Math.PI) / 3), i * 14, 13 * Math.sin((k * Math.PI) / 3), 3, 1, 1, 8);
    }
  } else if (scene === "pulley" && name === "Guide 1") {
    replace = true;
    cyl(black, 0, 0, 0, 51, 10, 1, 48);
    for (const i of signs) {
      cyl(color, 0, i * 8, 0, 56, 6, 1, 48);
      cyl(alloy, 0, i * 11, 0, 47, 2, 1, 48);
      cyl(graphite, 0, i * 12, 0, 42, 2, 1, 48);
      for (let j = 0; j < 6; j++) {
        const t = (j * Math.PI) / 3;
        box(color, 28 * Math.cos(t), i * 14, 28 * Math.sin(t), 34, 10, 4, 1, t, 1);
      }
      cyl(steel, 0, i * 15, 0, 19, 7, 1);
      cyl(black, 0, i * 19, 0, 13, 3, 1);
      cyl(brass, 0, i * 22, 0, 9, 5, 1, 6);
    }
  } else if (scene === "pulley" && name === "Support") {
    box(graphite, 0, 0, -118, 168, 90, 16, 4);
    for (const i of signs) for (const j of signs) screw(i * 68, j * 29, -110, 5);
    box(alloy, 0, 0, 110, 40, 28, 48, 5);
    cyl(steel, 0, -30, 110, 17, 48, 1);
  } else if (scene === "pulley" && /weight|Payload/i.test(name)) {
    replace = true;
    cyl(graphite, 0, 0, 0, 16, 36);
    for (const i of [-1, 0, 1]) cyl(color, 0, 0, 11 * i, 19, 10);
    cyl(steel, 0, 0, 19, 9, 4);
    cyl(black, 0, 0, 22, 5, 4);
    box(bright, 0, -19, 0, 13, 1, 3);
  } else if (scene === "bowling" && /^Pin/.test(name)) {
    replace = true;
    parts.push({
      position: [0, 0, 0],
      size: [16, 120],
      color: bright,
      axis: 2,
      profile: [
        [0, -60],
        [11, -60],
        [14, -48],
        [16, -32],
        [15, -20],
        [9, 1],
        [6, 15],
        [6, 28],
        [10, 40],
        [10, 49],
        [7, 56],
        [0, 60],
      ],
    });
    for (const z of [17, 24]) cyl(color, 0, 0, z, 6.3, 4);
  } else if (scene === "dominoes" && /^Tile/.test(name)) {
    const r = Math.min(b, c) * 0.075;
    for (const s of signs) {
      box(black, s * a, 0, 0, r * 0.22, b * 1.9, r * 0.65);
      for (const j of [-1, 0, 1])
        for (const k of signs)
          cyl(bright, s * a, j * b * 0.51, c * k * 0.5 + j * c * 0.21, r, r * 0.25, 0, 10);
    }
  } else if (water && /^Corner /.test(name)) {
    const side = /[13]$/.test(name) ? 1 : -1;
    const front = /[12]$/.test(name) ? 1 : -1;
    box("#91c5cf", side * 3, 0, 0, 4, 2, c * 2);
    box("#84afbe", 0, front * 3, 0, 2, 4, c * 2);
    for (const z of [c - 4, -c + 4]) {
      box(graphite, 0, 0, z, 10, 10, 11, 1.5);
      screw(0, -5, z, 1.8, true);
    }
    for (let i = 1; i * 10 < 2 * c - 8; i++) box(alloy, side * 3, -2, i * 10 - c, i % 5 ? 5 : 11, 0.5, 1.1);
  } else if (scene === "creep" && name === "Clamp") {
    lid(3);
    for (const i of signs) {
      cyl(steel, i * 36, 0, -80, 4, 160);
      cyl(graphite, i * 36, 0, -10, 7, 13);
      cyl(graphite, i * 36, 0, -150, 7, 16);
    }
    box(graphite, 0, 0, -160, 101, 79, 10, 3);
    for (const i of signs) for (const j of signs) screw(i * 39, j * 29, -155, 3);
    box(alloy, 0, 0, 7, 54, 39, 5, 2);
    ribs(0, -26, 0, 6, 9, 4);
  } else if (/^Peg /.test(name)) {
    cyl(steel, 0, -b, 0, a * 0.84, 2, 1, 20);
    screw(0, -b - 1, 0, a * 0.52, true);
  } else if (/^Bar \d/.test(name) && scene === "sieve") {
    replace = true;
    cyl(color, 0, 0, 0, 4, b * 2, 1, 12);
    cyl(graphite, 0, -b, 0, 4.6, 3, 1, 10);
    cyl(steel, 0, -b - 2, 0, 3, 2, 1, 6);
  } else if (
    /^(Bed|Table|Rail|Foot|Track|Base|Platform|Bench|Ground|Floor)\b/.test(name) &&
    mesh.xyz.length === 24 &&
    a > c * 2 &&
    b > c * 2
  ) {
    if (scene === "pinch" && name === "Table") {
      // The lift carriage runs on two fixed columns behind the table.
      for (const i of signs) {
        cyl(steel, i * 48, 42, 100, 5, 198);
        cyl(graphite, i * 48, 42, 15, 10, 22);
      }
      box(graphite, 0, 42, 195, 116, 19, 15, 3);
      for (const i of signs) screw(i * 48, 42, 203, 3);
      box(black, 0, 42, 101, 12, 6, 183);
      for (let i = 0; i < 18; i++) box(steel, 0, 38, 16 + 10 * i, i % 5 ? 5 : 9, 2, 1);
    }
    if (name === "Bed" && ["pins", "hopper", "sieve", "avalanche"].includes(scene)) {
      // A backplate supports the pegs and chute walls in these narrow bins.
      const h = poseOf("Left wall")[2] * 2000;
      box("#8497a6", 0, b + 3, h / 2 + c, 2 * a, 6, h, 2);
      for (const i of signs) {
        box(graphite, i * (a - 5), b, h / 2 + c, 11, 9, h, 1);
        for (const z of [16, h - 6]) screw(i * (a - 5), b - 5, z, 3, true);
      }
      if (scene === "avalanche") {
        box(graphite, -60, b + 2, 165, 20, 11, 307, 2);
        box(steel, -60, b - 4, 165, 6, 3, 300);
      }
    }
    const u = Math.min(a * 0.16, b * 0.18, c);
    for (const i of signs) {
      box(black, 0, i * b, -0.33 * c, 2 * a - u * 0.4, u * 0.08, 0.23 * c);
      box(steel, 0, i * b, 0.62 * c, 2 * a - u * 0.4, u * 0.08, 0.18 * c);
      box(graphite, i * (a - u * 1.3), 0, -c, 2 * u, 1.7 * b, u * 0.42, u * 0.14);
      box(amber, i * (a - u * 2.4), -b - 0.05 * u, 0, 2.3 * u, 0.09 * u, 0.45 * c);
    }
    if (name !== "Ground") {
      lid(u * 0.4);
      if (a > 2 * b || scene === "pinch") {
        box(black, 0, -b + u * 1.6, c, a * 1.75, u * 1.95, u * 0.08);
        scale(0.82 * a, -b + 1.5 * u, c + 0.06 * u, 20, u * 1.35);
      }
      if (water) {
        box("#55758a", 0, 0, c, 2 * a - 16, 2 * b - 16, 0.2);
        for (const j of signs) box(bright, 0, j * (b - 6), c, a * 2 - 10, 1, 0.3);
      }
    }
  } else if (
    /^(Left wall|Right wall|Anchor|Stand|Support|Pedestal|Guide|Clamp|Actuator|Load cell|Crossbar|Mount|Post|Bracket|Housing)\b/i.test(
      name,
    ) &&
    mesh.xyz.length === 24
  ) {
    const u = Math.min(a, b, c);
    face(u * 0.22);
    lid(u * 0.21);
    if (c >= a) {
      box(alloy, 0, -b, 0, a * 1.12, 0.12 * u, c * 1.42, 0.05 * u);
      box(black, 0, -b - 0.07 * u, 0, a * 0.71, 0.08 * u, c * 1.24);
      for (const j of signs) box(steel, j * a, 0, 0, u * 0.14, b * 1.33, c * 1.85);
      for (const j of signs) box(graphite, 0, 0, j * (c - 0.42 * u), a * 2.12, b * 2.08, u * 0.68, 0.1 * u);
      for (let i = 0; i < 5; i++)
        box(i === 0 ? amber : alloy, 0, -b - 0.125 * u, (i - 2) * 0.16 * c, a * 0.48, 0.05 * u, 0.047 * c);
    } else {
      box(black, 0, -b, 0, a * 1.1, 0.13 * u, c);
      ribs(0, -b - 0.1 * u, 0, c * 0.65, 6, a * 0.14);
    }
  } else if (/carriage|absorber|sled|slider|shuttle|trolley/i.test(name) && mesh.xyz.length === 24) {
    const u = Math.min(a, b, c);
    for (const j of signs) {
      box(graphite, j * 0.84 * a, 0, 0, 0.29 * a, 2.08 * b, 2.05 * c, 0.09 * u);
      for (const k of signs) screw(j * 0.84 * a, -1.04 * b, k * 0.63 * c, 0.107 * u, true);
    }
    box(alloy, 0, 0, c, a * 1.32, b * 1.91, u * 0.16, u * 0.06);
    box(black, 0, 0, c + 0.09 * u, a, b * 1.5, u * 0.07);
    for (let i = -2; i <= 2; i++) box(steel, 0, i * b * 0.26, c + 0.14 * u, a * 0.9, 0.11 * b, u * 0.05);
    box(graphite, 0, -b, 0, 1.15 * a, 0.11 * u, 0.8 * c, 0.05 * u);
    box(amber, -0.3 * a, -b - 0.08 * u, 0, 0.22 * a, 0.07 * u, 0.38 * c);
    box(steel, 0.15 * a, -b - 0.08 * u, 0, 0.48 * a, 0.07 * u, 0.38 * c);
  } else if (/^Cylinder .*head/.test(name) && scene === "meterout") {
    cyl(steel, 0, 0, 0, b * 1.02, a * 0.71, 0, 40);
    for (const i of signs) cyl(black, i * a, 0, 0, b * 0.93, 1, 0, 40);
    box(graphite, 0, 0, -22, 14, 32, 15, 2);
  } else if (/^Cylinder .*head/.test(name)) {
    cyl(steel, 0, 0, 0, a * 1.02, c * 0.65);
    for (const j of signs) cyl(graphite, 0, 0, j * c, a * 0.77, c * 0.26);
    for (let i = 0; i < 6; i++)
      screw(0.84 * a * Math.cos((i * Math.PI) / 3), 0.84 * a * Math.sin((i * Math.PI) / 3), c, a * 0.083);
  } else if (/^Gauge \d+$/.test(name)) {
    cyl(alloy, 0, 0, 0, a * 1.072, 2 * b, 1, 44);
    cyl(steel, 0, -b * 0.91, 0, a * 1.044, b * 0.31, 1, 44);
    cyl(black, 0, -b, 0, a * 0.97, b * 0.18, 1, 44);
  } else if (/^Cylinder .*piston/.test(name) && scene === "meterout") {
    for (const j of signs) cyl(black, j * a * 0.53, 0, 0, 1.015 * b, 0.36 * a, 0);
  } else if (/^Cylinder .*piston/.test(name)) {
    for (const j of signs) cyl(black, 0, 0, j * c * 0.53, 1.015 * a, 0.36 * c);
  } else if (/shaft/i.test(name) && scene === "heatprobe") {
    cyl(steel, 0, 0, -c * 0.54, a * 1.2, c * 0.86);
    cyl(graphite, 0, 0, c * 0.81, a * 1.18, c * 0.4, 2, 6);
    cyl(brass, 0, 0, c * 1.29, a * 0.88, c * 0.6, 2, 6);
    cyl(black, 0, 0, c * 1.72, a * 0.54, c * 0.45);
    for (const z of [-0.1, 0.21, 0.52]) cyl(color, 0, 0, c * z, a * 1.15, c * 0.21);
  } else if (
    /^(Motor|Hub|Joint|Drive plate|Drive|Mount|Base|Payload)$/.test(name) &&
    mesh.xyz.length === 216 &&
    Math.abs(a - b) < 0.1
  ) {
    cyl(graphite, 0, 0, -0.63 * c, a * 1.015, 0.35 * c, 2, 40);
    cyl(steel, 0, 0, 0.69 * c, a * 1.015, 0.16 * c, 2, 40);
    for (let i = 0; i < 8; i++)
      screw(0.85 * a * Math.cos((i * Math.PI) / 4), 0.85 * a * Math.sin((i * Math.PI) / 4), c, a * 0.05);
    if (c > a * 0.45) {
      cyl(alloy, 0, 0, c, a * 0.68, c * 0.18);
      cyl(black, 0, 0, c * 1.1, a * 0.36, c * 0.11, 2, 6);
    }
  } else if (/rod|shaft|rail/i.test(name) && mesh.xyz.length === 24 && Math.max(a, c) > b * 4) {
    replace = true;
    const axis = a > c ? 0 : 2,
      len = Math.max(a, c),
      r = Math.min(a, b, c);
    cyl(steel, 0, 0, 0, r, 2 * len, axis);
    for (const j of signs) {
      const t = j * (len - 1.1 * r);
      cyl(graphite, axis === 0 ? t : 0, 0, axis === 2 ? t : 0, r * 1.42, 2 * r, axis);
      cyl(brass, axis === 0 ? t : 0, 0, axis === 2 ? t : 0, r * 1.5, 0.55 * r, axis);
    }
  } else if (mesh.xyz.length === 24 && /plate|link|arm|block|finger|clamp|jaw|grip|beam|stop/i.test(name)) {
    lid(Math.min(a, b, c * 2) * 0.14);
    face(Math.min(a, b, c) * 0.16);
    box(graphite, 0, -b, 0, a * 1.21, Math.min(a, b, c) * 0.1, c * 0.39);
  }
  return { parts, replace };
}
