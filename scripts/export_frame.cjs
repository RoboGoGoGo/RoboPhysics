// Convert the active Studio geometry, including moving vertices, to triangles in metres.
// Only load the installed scripts. The archived HTML contributes JSON data alone.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const [file, step, dest, trial = "run"] = process.argv.slice(2);
if (!dest || !["run", "comparison"].includes(trial)) {
  throw Error("Usage: node scripts/export_frame.cjs scene.html STEP frame.json [run|comparison]");
}
const source = fs.readFileSync(file, "utf8");
const payload = JSON.parse(source.split('type="application/json">')[1].split("</script>")[0]);
const data = trial === "run" ? payload.run : payload.comparison.run;
const frame = data.frames[Number(step)];
if (!frame) throw Error("Step outside recording");
const scripts = ["models.js","water.js","graphics.js"].map(name =>
  fs.readFileSync(path.join(__dirname,"../robophysics/viewer_data", name),"utf8"));
const Studio = vm.runInNewContext(scripts.join("\n") + "\nStudio", {
  document: {
    getElementById: () => ({textContent: JSON.stringify({run:data, scenes:[]})}),
    querySelectorAll: () => [],
  },
  localStorage: {getItem: () => null},
});
const view = new Studio.View({getContext: () => null,width:1200,height:800});
view.model(data);
const groups = new Map();
function exportPart({part, color, pose, vertices, fill, level, name}) {
  const water = Boolean(part.spacing) || fill >= 0;
  const finish = [color,part.metal,part.roughness,part.material,water,name === "Fabric"];
  const key = JSON.stringify(finish);
  if (!groups.has(key)) groups.set(key,{finish,xyz:[],normals:[],spheres:[]});
  const batch = groups.get(key);
  for (let j=0;j<vertices.length;j+=6) {
    const v=Array.from(vertices.slice(j,j+6));
    if (name==="Fabric") v[2]+=.0006; // Same clearance above the platen as Studio.
    if (fill>=0) v[2]=level+(v[2]-level+.0005)*fill;
    const point=[], normal=[];
    for(let k=0;k<3;k++) {
      const row=pose.slice(3+3*k,6+3*k);
      point.push(pose[k]+Studio.dot(row,v));
      normal.push(Studio.dot(row,v.slice(3)));
    }
    if (part.radius && !water) batch.spheres.push([...point,part.radius]);
    else {
      batch.xyz.push(point);
      batch.normals.push(normal);
    }
  }
}
view.draw(frame,{exportPart});
const result = {example:data.example,trial,step:Number(step),eye:view.eye,groups:[...groups.values()]};
// Preserve the coordinates needed to frame the rover on its much larger floor.
if (data.example === "differential") {
  result.focus = ["Chassis", "Target 1"].map(name =>
    frame.poses[data.mesh.findIndex(m => m.name === name)].slice(0, 3));
}
fs.writeFileSync(dest,JSON.stringify(result,(key,v)=>{
  if (typeof v==="number" && !Number.isFinite(v)) throw Error("Non-finite vertex");
  return v;
}),{flag:"wx"});
