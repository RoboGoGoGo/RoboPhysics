"use strict";

// All preview geometry is local. The illustrated housings provide context only.
// The collision mode uses exclusively the meshes sampled by WorldCamera.
const Studio = (() => {
  const data = JSON.parse(document.getElementById("data").textContent);
  // Includes every packaged model, including the two independent lift columns.
  const featured = instruments;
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

  // Interleaved positions and normals. Material geometry is a display layer
  // and is never sent to a solver, an action endpoint or a sensor pipeline.
  function solid(part) {
    if (part.hose) return sweepHose(part.hose, part.radius);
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
          // Intersect orthographic camera rays with the work surface. A fixed
          // patch would expose its edges at shallow angles and low zoom.
          position=vec3(inverse(mat2(projection))*(corner-projection[2].xy*floorZ),floorZ);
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
      uniform bool casting, ground, lit, bench;
      uniform vec3 keyLight;
      uniform bool liquid;
      uniform sampler2D behind;
      flat in vec3 field;
      in vec3 bary;
      uniform bool mapped, outline;
      in vec2 textile;
      uniform int material;
      uniform vec2 finishParams;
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
        float metal=finishParams.x;
        float rough=clamp(finishParams.y,.12,.96);
        vec3 seed=fract(surface*vec3(1773.6,1924.1,1888.3));
        seed+=dot(seed,seed.yzx+31.37);
        float grain=fract((seed.x+seed.y)*seed.z)-.5;
        float phase=dot(surface,vec3(65.,16400.,10900.));
        float brush=sin(phase)/(1.+fwidth(phase));
        vec3 base=pow(color,vec3(2.2))*(1.+grain*.085);
        if(material==4) {
          // Rolling marks follow the stock, with derivative filtering at a distance.
          float crossgrain=phase*.32+sin(surface.x*390.);
          float cut=sin(crossgrain)/(1.+fwidth(crossgrain));
          base*=1.+.14*brush+.045*cut;
          rough=clamp(rough+.07*brush+.06*grain,.16,.52);
        } else if(material==5) {
          base*=1.+.23*grain;
        }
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
          metal=0.; rough=.86;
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
        // GGX microfacets with Schlick Fresnel and Smith visibility.
        vec3 H=normalize(V+keyLight);
        float nh=max(dot(N,H),0.);
        float vh=max(dot(V,H),0.);
        float alpha=rough*rough;
        float a2=alpha*alpha;
        float q=nh*nh*(a2-1.)+1.;
        float distribution=a2/(3.141593*q*q);
        float lambdaV=ndl*sqrt(facing*facing*(1.-a2)+a2);
        float lambdaL=facing*sqrt(ndl*ndl*(1.-a2)+a2);
        float vis=.5/max(.0001,lambdaV+lambdaL);
        vec3 f0=mix(vec3(.04),base,metal);
        vec3 fresnel=f0+(1.-f0)*pow(1.-clamp(vh,0.,1.),5.);
        vec3 key=vec3(1.22,1.12,.99)*visible*ndl;
        vec3 sky=mix(vec3(.105,.096,.089),vec3(.36,.41,.48),N.z*.5+.5);
        vec3 diffuse=base*(1.-metal)*(sky+key+.17*max(0.,N.x));
        // A broad overhead softbox and two strip lights reflected in the metal.
        float blur=1.+12.*alpha;
        float panel=exp((-9.*R.x*R.x-32.*pow(abs(R.z-.62),2.))/blur)*smoothstep(.0,.6,R.y);
        float strip=exp((-45.*pow(abs(R.y+.32),2.)-6.*pow(abs(R.z-.4),2.))/blur)*smoothstep(.2,.8,R.x);
        float horizon=smoothstep(-.11-rough*.37,.11+rough*.37,R.z);
        // Bright side windows separated by dark mullions. Use parallax for
        // broad flat parts so that they do not reflect a single solid color.
        vec3 P=R+.38*point/radius;
        float band=abs(P.x+.62*P.y-.38*P.z);
        float window=1.-smoothstep(.18,.21+rough*.65,band);
        float rimLight=smoothstep(.52,.65+rough*.25,-P.x)*smoothstep(.12,.42,P.z);
        vec3 env=mix(vec3(.28,.26,.23),vec3(.145,.161,.19),horizon)
          +(3.8*panel+3.1*strip+1.9*rimLight)/blur
          +vec3(1.,.98,.91)*window*(.89-.6*rough)*horizon;
        vec3 rim=f0+(max(vec3(1.-rough),f0)-f0)*pow(1.-clamp(facing,0.,1.),5.);
        vec3 rgb=diffuse+env*rim+key*distribution*vis*fresnel;
        rgb*=1.-ambientOcclusion(point,N);
        rgb*=1.-.26*metal*(1.-visible);
        // Roll highlights off without lifting the black rubber pads.
        rgb=min(rgb,vec3(.72))+.28*(1.-exp(-max(rgb-.72,vec3(0.))/.28));
        return pow(rgb,vec3(1./2.2));
      }
      void main(){
        gl_FragDepth=gl_FragCoord.z;
        if(ground) {
          vec3 up=vec3(0.,0.,1.);
          float a=.29*shadow(position,up)+.37*ambientOcclusion(position,up);
          if(!bench) {
            pixel=vec4(vec3(.09,.115,.16)*a,a);
            return;
          }
          // Brushed optical bench with recessed mounting holes, matching
          // the offline stage. Filter subpixel details at grazing angles.
          vec2 p=position.xy/radius;
          vec2 d=fract(position.xy/(radius<.425 ? .05 : radius<.85 ? .1 : .2)+.5)-.5;
          float footprint=max(.002,length(fwidth(d))*.45);
          float hole=1.-smoothstep(.052-footprint,.052+footprint,length(d));
          float ring=1.-smoothstep(.075-footprint,.075+footprint,length(d));
          float falloff=exp(-.105*dot(p,p));
          float grain=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))))-.5;
          vec3 floorColor=mix(vec3(.27,.30,.33),vec3(.78,.785,.78),falloff);
          floorColor+=.075*sin(1.8*p.x-.58*p.y)*falloff+.025*grain;
          floorColor+=((.14-.15*sign(d.y))*ring-.65*hole)*(1.-smoothstep(.04,.14,footprint));
          pixel=vec4(floorColor*(1.-1.45*a),1.);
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
        if(material==6 && !liquid) {
          // Clear tank walls are composited over the liquid and opaque rig.
          float grazing=pow(1.-clamp(dot(eye,N),0.,1.),4.);
          float alpha=.039+.25*grazing;
          pixel=vec4(vec3(.69,.88,.93)*alpha,alpha);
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
    if (part.motion) return hardwarePose(part.motion, pose);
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
        const finish = mode === "illustrated" ? labFinish(color, name, data.example) :
          { metal: 0, roughness: .6 };
        const material = { oak: 3, oak_cross: 2, brushed: 4, rubber: 5, acrylic: 6 }[finish.pattern] || 0;
        return { ...bounds(verts), color: rgb(finish.tint || color), id, start, count: verts.length / 6, signal,
          material, metal: finish.metal, roughness: finish.roughness };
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
                const articulated = [];
                for (const p of parts) {
                  if (p.motion) {
                    const part = piece(solid(p), m.name, p.color, null, i);
                    part.motion = p.motion;
                    articulated.push(part);
                    continue;
                  }
                  if (!groups.has(p.color)) groups.set(p.color, []);
                  for (const v of solid(p)) groups.get(p.color).push(v);
                }
                return Array.from(groups, ([finish, vertices]) => piece(vertices, m.name, finish, null, i)).concat(articulated);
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
        // The flat triangle fallback has no transparency or depth ordering.
        if (part.material === 6 && !gl && !options.exportPart) continue;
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
        if (options.exportPart) {
          const vertices = part.spacing ? waterSurface(xyz, part.spacing) :
            this.vertices.subarray(part.start * 6, (part.start + part.count) * 6);
          options.exportPart({part, color, pose, vertices, fill, level, name: mesh?.name});
          continue;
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
      if (options.exportPart) return;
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
        const render = (casting, glass = false) => {
          gl.uniform1i(loc("casting"), casting);
          for (const { part, rotation, offset, color, fill, level, fabric } of draws) {
            if ((part.material === 6) !== glass) continue;
            gl.uniform1i(loc("fabricStart"), fabric ? part.start : -1);
            if (!casting) {
              gl.uniform1i(loc("mapped"), field?.[part.id] ? 1 : 0);
              gl.uniform1i(loc("material"), fabric ? 1 : part.material);
              gl.uniform2f(loc("finishParams"), part.metal, part.roughness);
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
        if (lit && s > .001 && this.vertices.length >= 18) {
          // Leave the measurement grid visible when requested.
          gl.uniform1i(loc("bench"), this.illustrated && !options.grid);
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
        if (draws.some(({ part }) => part.material === 6)) {
          gl.enable(gl.BLEND);
          gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
          gl.depthMask(false);
          render(false, true);
          gl.depthMask(true);
          gl.disable(gl.BLEND);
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
