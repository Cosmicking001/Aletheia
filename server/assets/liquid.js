// Liquid metal for Aletheia (Session 49): one small WebGL painter draws every moving metal part of the results with the same
// shader, so the capsule edge, the drop inside it, the beads, the rail and the travelling loader all flow alike.
//   AletheiaLiquid.start({ root, off })   root() gives the element to look in; off() is true at night or with effects off
// It paints into ordinary canvases placed inside:  .nv (edge)  .nv > i (drop)  .rt > i (beads)  .rt.on > i (loader)  .rc-g > u (rail)
// Without WebGL nothing is added and the still CSS metal underneath is what you see.
var AletheiaLiquid = (() => {
  const FRAG = `precision highp float;
uniform vec2 o, s; uniform float t, mode, k, seed, tint, dim; uniform vec3 A, B, C;
vec2 warp(vec2 p){ float T=t+seed;
  p+=.55*vec2(sin(p.y*1.5+T*.9),cos(p.x*1.3-T*.7)); p+=.30*vec2(sin(p.y*2.7-T*.6),cos(p.x*2.9+T*.8)); return p; }
vec3 melt(vec2 p, float mixin){                     // flowing chrome with the colour folded into it
  vec2 q=warp(p); float f=q.x*1.15+q.y*1.55+t*.35;
  float band=smoothstep(.12,.88,.5+.5*sin(f*2.1)), glint=pow(.5+.5*sin(f*2.1+1.1+.6*sin(q.x*2.+t*.5)),14.);
  float lum=mix(.20,.90,band);
  float g=.5+.5*sin(q.x*1.5-q.y*1.2+t*.55+seed);
  vec3 hue=mix(mix(A,B,smoothstep(0.,.55,g)),C,smoothstep(.5,1.,g));
  vec3 steel=lum*vec3(.95,.98,1.04), hot=hue*(.38+.86*lum);
  return mix(steel,hot,mixin)+glint*vec3(.55); }
void main(){
  vec2 px=gl_FragCoord.xy-o; vec4 c=vec4(0.);
  if(mode<1.5){ vec2 u=(px-.5*s)/(.5*min(s.x,s.y)); float aa=2./min(s.x,s.y)*1.3, th=atan(u.y,u.x), r=length(u);
    if(mode<.5){                                    // a drop: curved surface, the metal turning inside it
      float R=.86+.035*sin(th*3.+t*1.3+seed)+.025*sin(th*2.-t*.9), x=r/R, z=sqrt(max(0.,1.-x*x));
      vec3 m=melt(u*(1.15+.75*x*x),tint); m*=.50+.58*z; m+=pow(x,6.)*.30*(.35+.65*smoothstep(-.6,.9,u.y));
      m+=.95*smoothstep(.34,.0,length((u-vec2(-.30,.36))*vec2(1.,1.35)))*vec3(1.);
      c=vec4(m*dim,1.)*smoothstep(R+aa,R-aa,r);
    } else {                                        // the loader: a ring of metal, thick and thin as it runs round
      float w=.155+.075*sin(th-t*2.6)+.03*sin(th*3.+t*1.7), R=.70+.025*sin(th*2.+t*1.4), n=(r-R)/w, z=sqrt(max(0.,1.-n*n));
      float h=.5+.5*sin(th+t*1.1); vec3 m=melt(u*1.7+vec2(cos(t*.8),sin(t*.8))*.5,tint*(.72+.28*h));
      m*=.55+.60*z; m+=.55*pow(max(0.,1.-abs(n+.25)*1.7),3.)*(.5+.5*sin(th*1.-t*2.));
      c=vec4(m,1.)*smoothstep(w+aa,w-aa,abs(r-R));
    }
  } else if(mode<2.5){                              // the edge of a capsule (k = device pixels per css pixel)
    float pad=9.*k; vec2 h=.5*s-pad, u=px-.5*s; float R=h.y, d=length(vec2(max(abs(u.x)-(h.x-R),0.),u.y))-R;
    vec2 p=u/(30.*k); float w=(1.05+.50*sin(p.x*.9+p.y*1.3-t*.9)+.25*sin(p.x*2.1+t*1.2))*k+.35*k, e=abs(d+w);
    float zone=.5+.5*sin(p.x*.62+sign(u.y)*.9-t*.55); vec3 m=melt(p*vec2(.85,1.1),tint*(.30+.70*zone));
    m=max(m,.24*mix(vec3(.8,.84,.9),mix(A,C,zone),tint*.8)); m*=.82+.40*sqrt(max(0.,1.-pow(e/w,2.))); float a=smoothstep(w+.6*k,w-.5*k,e);
    float g=exp(-max(d,0.)/(3.2*k))*.10*tint*(.35+.65*zone)*step(0.,d); vec3 hue=mix(A,C,.5+.5*sin(p.x*.5+t*.4));
    c=vec4(m,1.)*a+vec4(hue,1.)*g*(1.-a);
  } else {                                          // the rail between the beads
    bool up=s.y>s.x; float L=up?s.y:s.x, W=up?s.x:s.y, x=up?px.y:px.x, y=(up?px.x:px.y)-.5*W;
    vec2 p=vec2(x/(26.*k),y/(5.*k)); vec3 m=melt(p,0.); float w=(.95+.35*sin(p.x*1.1-t*1.4))*k;
    c=vec4(m,1.)*smoothstep(w+.5*k,w-.5*k,abs(y))*smoothstep(0.,3.*k,x)*smoothstep(0.,3.*k,L-x);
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
      const it = { c, x: c.getContext("2d"), m, cols, tint: m === 3 ? 0 : m === 1 ? .82 : own[0] && !grey ? (m === 2 ? .95 : .88) : 0, dim: row.classList.contains("todo") ? .36 : 1, seed: (Math.abs(el.getBoundingClientRect().left * 7 + el.getBoundingClientRect().top * 3) % 17) };
      seen.set(el, it); if (m === 1) travel(el); if (m === 3) grow(el); return it;
    }
    // the loader runs along the rail from the step before instead of jumping; the rail fills behind it
    const inGrid = (el) => { const a = el.getBoundingClientRect(), g = el.closest(".rc-g").getBoundingClientRect(); return { x: a.left - g.left, y: a.top - g.top, w: g.width, at: performance.now() }; };
    function travel(el) {
      const now = inGrid(el), was = spot; spot = now; if (calm || !was || now.at - was.at > 4e5 || Math.abs(was.w - now.w) > 2) return;
      const dx = was.x - now.x, dy = was.y - now.y, d = Math.hypot(dx, dy); if (d < 4 || d > 260) return; const along = Math.abs(dx) > Math.abs(dy);
      el.animate([{ transform: `translate(${dx}px,${dy}px) scale(1)` }, { transform: `translate(${dx * .45}px,${dy * .45}px) scale(${along ? "1.5,.72" : ".72,1.5"})`, offset: .5 }, { transform: "translate(0,0) scale(.94)", offset: .86 }, { transform: "none" }], { duration: 850, easing: "cubic-bezier(.45,.05,.2,1)" });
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
