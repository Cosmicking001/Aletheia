// Liquid metal for Aletheia (Session 49): one small WebGL painter draws every moving metal part of the results with the same
// shader, so the capsule edge, the drop inside it, the beads, the rail and the travelling loader all flow alike.
//   AletheiaLiquid.start({ root, off })   root() gives the element to look in; off() is true at night or with effects off
// It paints into ordinary canvases placed inside:  .nv (edge)  .nv > i (drop)  .rt > i (beads)  .rt.on > i (loader)  .rc-g > u (rail)
// Without WebGL nothing is added and the still CSS metal underneath is what you see.
var AletheiaLiquid = (() => {
  const FRAG = `precision highp float;
uniform vec2 o, s; uniform float t, mode, k, seed, tint, dim; uniform vec3 A, B, C;
// Polished metal seen along an edge, like the silver rim of Run all: even grey with two soft sweeps of light that move
// slowly round. x runs once round (or along) the edge in radians, so the pattern always closes.
vec3 metal(float x){ float T=t*.42+seed;
  float l=.46+.20*sin(x*2.-T)+.10*sin(x*3.+T*.7)+.42*pow(.5+.5*sin(x-T*1.1),10.)+.26*pow(.5+.5*sin(x*2.+T*.8+1.7),16.);
  return clamp(l,.16,1.)*vec3(.95,.98,1.03); }
vec3 blend(float g){ return mix(mix(A,B,smoothstep(0.,.5,g)),C,smoothstep(.5,1.,g)); }
void main(){
  vec2 px=gl_FragCoord.xy-o; vec4 c=vec4(0.);
  if(mode<1.5){ vec2 u=(px-.5*s)/k; float R=.5*min(s.x,s.y)/k-.5, r=length(u), th=atan(u.y,u.x), aa=.55/k;   // css pixels, a true circle
    float w=mode<.5?1.5:2.6, ring=smoothstep(R+aa,R-aa,r)*smoothstep(R-w-aa,R-w+aa,r);
    vec3 m=metal(th); m*=.82+.34*sqrt(max(0.,1.-pow((r-R+.5*w)/(.5*w),2.)));
    if(mode<.5){                                     // a bead: metal ring, thin dark gap, then a round glass ball
      float b=R-w-1.4; vec2 v=u/b; float q=dot(v,v), z=sqrt(max(0.,1.-q)), ball=smoothstep(b+aa,b-aa,r);
      // the liquid inside: one smooth current that leans and turns, never breaking the round shape
      float a=t*.35+seed, f=dot(v,vec2(cos(a),sin(a)))*.55+.16*sin(2.2*dot(v,vec2(-sin(a),cos(a)))+t*.6);
      float g=.5+.5*clamp(f*1.25,-1.,1.); vec3 body=mix(mix(vec3(.50,.54,.60),vec3(.90,.93,.97),g),blend(g),tint);
      body*=.58+.50*z; body+=.16*pow(max(0.,1.-abs(f)*2.6),4.); body+=.75*smoothstep(.42,.0,length((v-vec2(-.32,.40))*vec2(1.,1.25)));
      c=vec4(mix(m,m*mix(vec3(1.),blend(.5),.35),tint)*dim,1.)*ring+vec4(body*dim,1.)*ball;
    } else {                                         // the loader: the same ring, a little wider, with the ring's colours passing through
      float h=.5+.5*sin(th-t*.9); c=vec4(mix(m,blend(.5+.5*sin(th+t*.5))*(.45+.75*m.x),tint*(.35+.45*h)),1.)*ring;
    }
  } else if(mode<2.5){                               // the edge of a capsule: even width, mostly silver, a tinge of the verdict's colour
    float pad=9.*k; vec2 h=.5*s-pad, u=px-.5*s; float R=h.y, d=length(vec2(max(abs(u.x)-(h.x-R),0.),u.y))-R, w=.75*k, e=abs(d+w);
    float x=atan(u.y*h.x/R*.55,u.x); vec3 m=metal(x); m*=.86+.26*sqrt(max(0.,1.-pow(e/w,2.)));
    float zone=pow(.5+.5*sin(x-t*.25+2.4),2.); m=mix(m,blend(.5+.5*sin(x+t*.2))*(.50+.70*m.x),tint*(.16+.50*zone));
    float a=smoothstep(w+.5*k,w-.5*k,e), g=exp(-max(d,0.)/(2.6*k))*.07*tint*step(0.,d);
    c=vec4(m,1.)*a+vec4(B,1.)*g*(1.-a);
  } else {                                           // the rail: a fine even line with light sliding along it
    bool up=s.y>s.x; float L=up?s.y:s.x, W=up?s.x:s.y, x=up?px.y:px.x, y=(up?px.x:px.y)-.5*W, w=.9*k;
    c=vec4(metal(x/(46.*k))*.88,1.)*smoothstep(w+.5*k,w-.5*k,abs(y))*smoothstep(0.,2.*k,x)*smoothstep(0.,2.*k,L-x);
  }
  gl_FragColor=vec4(min(c.rgb,vec3(c.a)),c.a);
}`;
  const RING = [[1, .36, .62], [.46, .38, 1], [.28, .62, 1]], STEEL = [[.7, .74, .8], [.9, .93, .97], [.7, .74, .8]];
  let gl, sheet, U, W = 1024, H = 640;
  function setup() {
    sheet = document.createElement("canvas"); sheet.width = W; sheet.height = H;
    gl = sheet.getContext("webgl", { premultipliedAlpha: true, alpha: true, antialias: false, powerPreference: "low-power" }); if (!gl) return false;
    const mk = (type, src) => { const x = gl.createShader(type); gl.shaderSource(x, src); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(x)); return x; };
    const p = gl.createProgram(); gl.attachShader(p, mk(gl.VERTEX_SHADER, "attribute vec2 v;void main(){gl_Position=vec4(v,0.,1.);}")); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, FRAG)); gl.linkProgram(p); gl.useProgram(p);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.bindAttribLocation(p, 0, "v"); gl.vertexAttribPointer(gl.getAttribLocation(p, "v"), 2, gl.FLOAT, false, 0, 0);
    U = Object.fromEntries(["o", "s", "t", "mode", "k", "seed", "tint", "dim", "A", "B", "C"].map((n) => [n, gl.getUniformLocation(p, n)])); return true;
  }
  const rgb = (cs, n) => { const v = cs.getPropertyValue(n).split(",").map((x) => parseFloat(x) / 255); return v.length === 3 && v.every(isFinite) ? v : null; };
  function start({ root, off }) {
    let live = true, raf = 0, last = 0, slow = 0, seen = new WeakMap(), spot = null, fill = null;
    try { if (!setup()) return { stop() {} }; } catch (e) { console.warn("liquid metal off:", e.message); return { stop() {} }; }
    sheet.addEventListener("webglcontextlost", (e) => { e.preventDefault(); stop(); });
    const calm = matchMedia("(prefers-reduced-motion:reduce)").matches;
    function kind(el) {
      if (el.matches(".nv")) return 2; if (el.matches(".rc-g > u")) return 3; return el.parentNode.classList.contains("on") ? 1 : 0;
    }
    function adopt(el) {                             // give a new element its canvas and read its colours once
      const c = document.createElement("canvas"); c.className = "lq"; c.setAttribute("aria-hidden", "true"); el.appendChild(c); el.classList.add("has-lq");
      const cs = getComputedStyle(el), m = kind(el), own = [rgb(cs, "--a"), rgb(cs, "--b"), rgb(cs, "--c")], grey = el.closest(".nv-none");
      const cols = m === 1 ? RING : own[0] && !grey ? own : STEEL, row = el.parentNode;
      const it = { c, x: c.getContext("2d"), m, cols, tint: m === 3 ? 0 : m === 1 ? .82 : own[0] && !grey ? (m === 2 ? .95 : .88) : 0, dim: row.classList.contains("todo") ? .42 : 1, seed: (Math.abs(el.getBoundingClientRect().left * 7 + el.getBoundingClientRect().top * 3) % 17) };
      seen.set(el, it); if (m === 1) travel(el); if (m === 3) grow(el); return it;
    }
    // the loader runs along the rail from the step before instead of jumping; the rail fills behind it
    const inGrid = (el) => { const a = el.getBoundingClientRect(), g = el.closest(".rc-g").getBoundingClientRect(); return { x: a.left - g.left, y: a.top - g.top, w: g.width, at: performance.now() }; };
    function travel(el) {
      const now = inGrid(el), was = spot; spot = now; if (calm || !was || now.at - was.at > 4e5 || Math.abs(was.w - now.w) > 2) return;
      const dx = was.x - now.x, dy = was.y - now.y, d = Math.hypot(dx, dy); if (d < 4 || d > 260) return;
      el.animate([{ transform: `translate(${dx}px,${dy}px)` }, { transform: "none" }], { duration: 850, easing: "cubic-bezier(.45,.05,.2,1)" });
    }
    function grow(el) {
      const r = el.getBoundingClientRect(), key = r.width > r.height ? "width" : "height", now = { key, v: Math.max(r.width, r.height) }, was = fill; fill = now;
      if (!calm && was && was.key === key && now.v > was.v && now.v - was.v < 260) el.animate([{ [key]: was.v + "px" }, { [key]: now.v + "px" }], { duration: 850, easing: "cubic-bezier(.45,.05,.2,1)" });
    }
    function frame(now) {
      if (!live) return; raf = requestAnimationFrame(frame);
      const dt = now - last; if (slow > 20 ? dt < 30 : dt < 14) return; slow = Math.max(0, Math.min(40, slow + (dt > 26 && dt < 200 ? 1 : -.25))); last = now;
      const r = root(); if (!r) return;
      const els = r.querySelectorAll(".nv, .nv > i, .rt > i, .rc-g > u"); if (!els.length) return;
      if (off()) { els.forEach((el) => { const it = seen.get(el); if (it) { it.c.remove(); el.classList.remove("has-lq"); seen.delete(el); } }); return; }
      const k = Math.min(2.5, window.devicePixelRatio || 1), jobs = []; let x = 0, y = 0, row = 0;
      for (const el of els) {
        let it = seen.get(el); if (!it || !it.c.isConnected) { if (!el.getClientRects().length) continue; it = adopt(el); }
        const cw = it.c.clientWidth, ch = it.c.clientHeight; if (!cw || !ch) continue;
        const w = Math.min(W, Math.round(cw * k)), h = Math.min(H, Math.round(ch * k)); if (it.c.width !== w || it.c.height !== h) { it.c.width = w; it.c.height = h; }
        if (x + w > W) { x = 0; y += row + 1; row = 0; } if (y + h > H) break; jobs.push([it, x, y, w, h]); x += w + 1; row = Math.max(row, h);
      }
      if (!jobs.length) return;
      gl.disable(gl.SCISSOR_TEST); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); gl.uniform1f(U.t, calm ? 3 : (now / 1000) % 3600); gl.uniform1f(U.k, k);
      for (const [it, X, Y, w, h] of jobs) { gl.viewport(X, Y, w, h); gl.uniform2f(U.o, X, Y); gl.uniform2f(U.s, w, h); gl.uniform1f(U.mode, it.m); gl.uniform1f(U.seed, it.seed); gl.uniform1f(U.tint, it.tint); gl.uniform1f(U.dim, it.dim);
        gl.uniform3fv(U.A, it.cols[0]); gl.uniform3fv(U.B, it.cols[1]); gl.uniform3fv(U.C, it.cols[2]); gl.drawArrays(gl.TRIANGLES, 0, 3); }
      for (const [it, X, Y, w, h] of jobs) { it.x.clearRect(0, 0, w, h); it.x.drawImage(sheet, X, H - Y - h, w, h, 0, 0, w, h); }
    }
    function stop() { live = false; cancelAnimationFrame(raf); document.querySelectorAll("canvas.lq").forEach((c) => { c.parentNode.classList.remove("has-lq"); c.remove(); }); }
    raf = requestAnimationFrame(frame); return { stop };
  }
  return { start };
})();
