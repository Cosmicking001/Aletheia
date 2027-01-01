// voice-ring 0.2.0, MIT, Jakub Antalik; changed: the colours can be set through window.__ringStops
import { jsx as jn } from "react/jsx-runtime";
import { useState as Wt, useEffect as Dt, useRef as It, useCallback as On } from "react";
let Zt = null;
function Zn() {
  if (typeof window > "u") return null;
  const n = window;
  return n.AudioContext ?? n.webkitAudioContext ?? null;
}
function Le() {
  return Zn() != null;
}
function Jn() {
  const n = Zn();
  return n ? (Zt || (Zt = new n()), Zt.state === "suspended" && Zt.resume().catch(() => {
  }), Zt) : null;
}
const gn = /* @__PURE__ */ new WeakMap();
function ys(n) {
  const s = Jn();
  if (!s || n.getAudioTracks().length === 0) return null;
  let e = gn.get(n);
  e || (e = { node: s.createMediaStreamSource(n), refs: 0 }, gn.set(n, e)), e.refs += 1;
  const t = s.createAnalyser();
  t.fftSize = 1024, t.smoothingTimeConstant = 0.5, e.node.connect(t);
  let o = !1;
  return {
    analyser: t,
    release: () => {
      if (!o) {
        o = !0;
        try {
          e.node.disconnect(t);
        } catch {
        }
        if (e.refs -= 1, e.refs <= 0) {
          try {
            e.node.disconnect();
          } catch {
          }
          gn.delete(n);
        }
      }
    }
  };
}
const Ot = {
  positive: { r: 92, g: 224, b: 150 },
  negative: { r: 255, g: 104, b: 104 },
  calm: { r: 104, g: 162, b: 255 }
}, xs = {
  green: Ot.positive,
  red: Ot.negative,
  blue: Ot.calm
}, ws = 0.7, Ss = 1.1, Es = 0.6;
class Ts {
  constructor() {
    this.glow = { r: 0, g: 0, b: 0, amount: 0, t: 0, size: 0 };
  }
  /** Advance toward `target` (null: fade out). `still` jumps straight there. */
  step(s, e, t, o, r) {
    const c = this.glow, h = (a) => r ? 1 : 1 - Math.exp(-s / a), i = e ? 1 : 0;
    if (c.amount += (i - c.amount) * h(i > c.amount ? ws : Ss), e) {
      const a = c.amount < 0.03 ? 1 : h(Es);
      c.r += (e.r - c.r) * a, c.g += (e.g - c.g) * a, c.b += (e.b - c.b) * a;
    }
    return c.t = t, c.size = o, c;
  }
}
const Qn = (n, s) => {
  var e;
  return ((e = n.light) == null ? void 0 : e.r) ?? s * 0.28;
};
function Rs(n, s, e) {
  const o = (Qn(n, s) * 0.7) ** 2, r = 0.9 * Math.min(1, Math.max(0, e.amount)), c = (h, i) => {
    const a = e.x - h, f = e.y - i, l = r * Math.exp(-(a * a + f * f) / o);
    return [h + a * l, i + f * l];
  };
  return {
    ...n,
    strokes: n.strokes.map((h) => {
      const i = h.pts.slice();
      for (let a = 0; a < i.length; a += 2) [i[a], i[a + 1]] = c(i[a], i[a + 1]);
      return { ...h, pts: i };
    }),
    dots: n.dots.map((h) => {
      const [i, a] = c(h.x, h.y);
      return { ...h, x: i, y: a };
    })
  };
}
const As = (n, s) => Math.min(1, Math.max(0, (0.8 * s - n) / (0.6 * s))), Rt = {
  move: 2,
  pull: 0.7,
  deform: 0.1,
  squash: 0.5,
  lens: 0.67,
  stretch: 1,
  split: 1,
  blur: 1,
  bounce: 1
};
function Ps(n, s) {
  const e = Math.abs(n.move) + Math.abs(n.pull) + 2 * Math.abs(n.deform);
  return e === 0 ? 0 : Math.ceil(s * 0.36 * e) + 2;
}
class _s {
  constructor() {
    this.x = 0, this.v = 0, this.landed = !1;
  }
  /**
   * How far the spring runs ahead of the press (+) or behind it (−). It
   * lags as the orb arrives, but only a rebound counts as behind: the orb
   * never backs off the edge before it has pressed into it.
   */
  step(s, e) {
    const r = Math.max(1, Math.ceil(e * 240)), c = e / r;
    for (let i = 0; i < r; i++)
      this.v += (15 * 15 * (s - this.x) - 2 * 0.3 * 15 * this.v) * c, this.x += this.v * c;
    const h = this.x - s;
    return s <= 0 ? this.landed = !1 : h >= 0 && (this.landed = !0), h < 0 && !this.landed ? 0 : h;
  }
}
function Cs(n, s, e, t, o = [1 / 0, 1 / 0], r = 0) {
  if (Math.abs(s) < 2e-3 || t.move === 0 && t.pull === 0 && t.deform === 0) return n;
  const c = e / 2, h = e * 0.36, i = s < 0 ? -1 : 1, a = Math.abs(s), f = (w, T) => {
    const F = (w - c) / h, P = (T - c) / h, S = Math.max(0, Math.min(1, (F * i + 1) / 2)), I = Math.max(0, F * i);
    return s * h * (t.move + t.pull * S * S + t.deform * I * I * Math.exp(-P * P * 1.5));
  }, l = Math.max(0, Math.min(2, t.lens ?? 1)), u = h * 0.9, p = i > 0 ? o[1] : o[0], d = Number.isFinite(p) ? Math.min(u * 0.45, h * 0.3 * l * Math.max(0, t.stretch ?? 1)) : 0;
  let g = 1, M = 1 / 0, y = 1;
  if (Number.isFinite(p)) {
    M = i > 0 ? e + p : -p;
    const w = (T, F, P) => {
      y = Math.max(y, P);
      const S = f(T, F) * i;
      S > 1e-9 && (g = Math.min(g, Math.max(0, ((M - T) * i - P - d) / S)));
    };
    for (const T of n.dots) w(T.x, T.y, T.r);
    for (const T of n.strokes) for (let F = 0; F < T.pts.length; F += 2) w(T.pts[F], T.pts[F + 1], 1);
  }
  const m = g < 1 ? Math.min(1, (1 - g) / 0.35) : 0, R = m > 0 ? r * (t.bounce ?? 1) : 0, b = Math.min(1.4, m + Math.max(0, R)), A = h * 0.12 * Math.max(0, -R), v = M - i * y, E = v - i * d, x = h * 0.55 * b * (t.squash ?? 0);
  let k = 1 / 0, C = -1 / 0, z = !0;
  const B = (w, T) => {
    const F = Math.max(0, Math.min(1, ((w - c) / h * i + 1) / 2)), P = 1 - 0.15 * t.deform * a * g * F;
    let S = w + f(w, T) * g + i * (x * 0.5 - A), I = c + (T - c) * P;
    if (x > 0) {
      const G = (S - (E - i * x)) * i;
      if (G > 0) {
        const L = G / x, _ = x * (L / Math.sqrt(1 + L * L));
        S = E - i * x + i * _, I = c + (I - c) * (1 + 0.18 * b * (t.squash ?? 0) * (_ / x));
      }
    }
    return z && (E - S) * i < Math.max(x, u * 0.3) && (k = Math.min(k, I), C = Math.max(C, I)), [S, I];
  };
  for (const w of n.dots)
    [w.x, w.y] = B(w.x, w.y);
  for (const w of n.strokes)
    for (let T = 0; T < w.pts.length; T += 2) {
      const [F, P] = B(w.pts[T], w.pts[T + 1]);
      w.pts[T] = F, w.pts[T + 1] = P;
    }
  if (m > 0 && C > k) {
    const w = l * b;
    n.contact = {
      side: i,
      x: v,
      y0: k,
      y1: C,
      depth: x,
      press: m,
      lens: w > 0.02 ? {
        zone: u,
        // drawn across the gap as it presses, all the way at full press
        gap: d * Math.min(1, b),
        flare: 0.22 * w * Math.max(0, t.stretch ?? 1),
        split: u * 0.1 * w * Math.max(0, t.split ?? 1),
        blur: u * 0.075 * w * Math.max(0, t.blur ?? 1),
        cy: c
      } : void 0
    };
  }
  if (z = !1, n.light) {
    const w = n.light;
    [w.cx, w.cy] = B(w.cx, w.cy);
    for (const T of w.spec) [T.x, T.y] = B(T.x, T.y);
  }
  return n;
}
const Mt = Math.PI * 2;
function Gt(n, s, e) {
  return n + (s - n) * e;
}
function $(n) {
  return n < 0 ? 0 : n > 1 ? 1 : n;
}
function Qt(n, s, e) {
  const t = $((e - n) / (s - n));
  return t * t * (3 - 2 * t);
}
const en = (n) => n < 1e-6 ? 1 : Math.sin(n) / n, Bs = Math.hypot(2.1, 1.3), Is = Math.hypot(1.9, 1.7), Fs = Math.hypot(4.3 - 2.9, -3.7, -3.1), ks = Math.hypot(4.3 + 2.9, 3.7, -3.1);
function Pn(n, s, e, t = 1) {
  const o = 1 / Math.max(0.05, t), r = 0.9 * e, c = -0.7 * e + 1.3, h = 2.1 * e, i = -1.6 * e, a = n * (0.55 * Math.sin(r) * en(Bs * o) + 0.45 * Math.sin(c) * en(Is * o)) + s * 0.5 * (Math.cos(h - i) * en(Fs * o) - Math.cos(h + i) * en(ks * o));
  return (f, l, u) => (f *= o, l *= o, u *= o, n * (0.55 * Math.sin(2.1 * f + 1.3 * l + r) + 0.45 * Math.sin(1.7 * u - 1.9 * l + c)) + s * Math.sin(4.3 * f - 3.1 * u + h) * Math.sin(3.7 * l + 2.9 * f + i) - a);
}
function Ft(n, s) {
  const e = Math.sin(n * 12.9898 + s * 78.233) * 43758.5453;
  return e - Math.floor(e);
}
function Bt(n, s, e) {
  const t = Math.sin(n * 127.1 + s * 311.7 + e * 74.7) * 43758.5453;
  return t - Math.floor(t);
}
function Jt(n, s, e) {
  const t = Math.floor(n), o = Math.floor(s), r = Math.floor(e);
  let c = n - t, h = s - o, i = e - r;
  c = c * c * (3 - 2 * c), h = h * h * (3 - 2 * h), i = i * i * (3 - 2 * i);
  const a = Gt(Bt(t, o, r), Bt(t + 1, o, r), c), f = Gt(Bt(t, o + 1, r), Bt(t + 1, o + 1, r), c), l = Gt(Bt(t, o, r + 1), Bt(t + 1, o, r + 1), c), u = Gt(Bt(t, o + 1, r + 1), Bt(t + 1, o + 1, r + 1), c);
  return Gt(Gt(a, f, h), Gt(l, u, h), i);
}
function _n(n, s) {
  const e = Math.PI * (3 - Math.sqrt(5)), t = 1 - 2 * (n + 0.5) / s, o = Math.sqrt(1 - t * t), r = n * e;
  return [o * Math.cos(r), t, o * Math.sin(r)];
}
function hn(n, s, e, t, o) {
  const r = Math.sin(s), c = Math.cos(s), h = Math.sin(n), i = Math.cos(n);
  return (a, f, l) => {
    const u = a * i + l * h, p = -a * h + l * i, d = f * c - p * r, g = f * r + p * c;
    return [e + u * o, t - d * o, g];
  };
}
function Xt(n, s = 0.6) {
  return (n / 200) ** s;
}
function Vt(n, s, e = 0.3) {
  const t = [];
  for (const o of n)
    (o.a ?? 1) < 0.02 || (o.r = Math.max(e, o.r), t.push(o));
  return t.sort((o, r) => o.z - r.z), { dots: t, strokes: s };
}
const on = 32;
function Ns(n, s = 0, e = 0, t = 1) {
  const o = n.r / 255, r = n.g / 255, c = n.b / 255, h = Math.max(o, r, c), i = Math.min(o, r, c);
  let a = (h + i) / 2, f = h === i ? 0 : (h - i) / (1 - Math.abs(2 * a - 1)), l = 0;
  if (h !== i) {
    const g = h - i;
    l = h === o ? (r - c) / g % 6 : h === r ? (c - o) / g + 2 : (o - r) / g + 4, l *= 60;
  }
  l = ((l + s) % 360 + 360) % 360, f = Math.min(1, f * (1 + e)), a = 0.5 + (a - 0.5) * (1 - 0.6 * e), a = Math.max(0, Math.min(1, a * t));
  const u = (g) => (g + l / 30) % 12, p = f * Math.min(a, 1 - a), d = (g) => a - p * Math.max(-1, Math.min(u(g) - 3, 9 - u(g), 1));
  return [Math.round(d(0) * 255), Math.round(d(8) * 255), Math.round(d(4) * 255)];
}
function zs(n) {
  const s = Math.max(0, Math.min(1, n.saturation)), e = Math.max(0, Math.min(1, n.neutral)), t = n.start ?? 0.1, o = Math.max(0.05, n.width ?? 0.6), r = [];
  for (let l = 0; l < on; l++) {
    const u = l / (on - 1), p = Math.max(0, Math.min(1, (u - t) / o)), d = p * p * (3 - 2 * p);
    r.push(s * (1 - e * (1 - d)));
  }
  const c = n.angle * Math.PI / 180, h = Math.cos(c), i = Math.sin(c), a = n.size / 2, f = n.size * 0.8;
  return {
    rgb: Ns(n.accent, n.hue, Math.max(0, Math.min(1, n.vivid ?? 0)), n.brightness),
    mix: r,
    saturation: s,
    at: (l, u) => {
      const p = ((l - a) * h + (u - a) * i) / f + 0.5;
      return Math.max(0, Math.min(on - 1, Math.round(p * (on - 1))));
    }
  };
}
const Gs = [120, 232, 214], Ls = [64, 72, 255];
function qn(n, s, e) {
  n /= 255, s /= 255, e /= 255;
  const t = Math.max(n, s, e), o = Math.min(n, s, e), r = (t + o) / 2;
  if (t === o) return [0, 0, r];
  const c = t - o, h = r > 0.5 ? c / (2 - t - o) : c / (t + o);
  return [(t === n ? (s - e) / c + (s < e ? 6 : 0) : t === s ? (e - n) / c + 2 : (n - s) / c + 4) / 6, h, r];
}
function Ds(n, s, e) {
  const t = (c) => (c + n * 12) % 12, o = s * Math.min(e, 1 - e), r = (c) => e - o * Math.max(-1, Math.min(t(c) - 3, 9 - t(c), 1));
  return [r(0) * 255, r(8) * 255, r(4) * 255];
}
const bn = (n) => (n /= 255) <= 0.04045 ? n / 12.92 : ((n + 0.055) / 1.055) ** 2.4, Os = (n) => 255 * (n <= 31308e-7 ? 12.92 * n : 1.055 * Math.max(0, n) ** (1 / 2.4) - 0.055);
function rn(n, s, e) {
  const [t, o, r] = [bn(n), bn(s), bn(e)], c = Math.cbrt(0.4122214708 * t + 0.5363325363 * o + 0.0514459929 * r), h = Math.cbrt(0.2119034982 * t + 0.6806995451 * o + 0.1073969566 * r), i = Math.cbrt(0.0883024619 * t + 0.2817188376 * o + 0.6299787005 * r);
  return [
    0.2104542553 * c + 0.793617785 * h - 0.0040720468 * i,
    1.9779984951 * c - 2.428592205 * h + 0.4505937099 * i,
    0.0259040371 * c + 0.7827717662 * h - 0.808675766 * i
  ];
}
function Cn(n, s, e) {
  const t = (n + 0.3963377774 * s + 0.2158037573 * e) ** 3, o = (n - 0.1055613458 * s - 0.0638541728 * e) ** 3, r = (n - 0.0894841775 * s - 1.291485548 * e) ** 3, c = (h) => Math.max(0, Math.min(255, Os(h)));
  return [
    c(4.0767416621 * t - 3.3077115913 * o + 0.2309699292 * r),
    c(-1.2684380046 * t + 2.6097574011 * o - 0.3413193965 * r),
    c(-0.0041960863 * t - 0.7034186147 * o + 1.707614701 * r)
  ];
}
const qs = 146 / 360, Us = [81, 136], Un = 0.1;
function $s(n, s = Us) {
  const e = (s[0] + s[1]) / 720, t = (s[1] - s[0]) / 720, o = Math.abs((n - qs + 1.5) % 1 - 0.5), r = Math.max(0, 1 - o / (40 / 360));
  return [n + (e - n) * r, Un + (t - Un) * r];
}
function Ws(n, s, e, t, o) {
  const r = t && t.amount > 5e-3 ? t : void 0;
  return n.map(([c, h, i, a]) => {
    if (e && (h += (e.r - h) * 0.85, i += (e.g - i) * 0.85, a += (e.b - a) * 0.85), r) {
      const [, l, u] = qn(h, i, a), [p, d] = $s(qn(r.r, r.g, r.b)[0], o), g = Ds((p + d * Math.sin(2 * Math.PI * c) + 1) % 1, l, u), M = rn(h, i, a), y = rn(g[0], g[1], g[2]), m = r.amount;
      [h, i, a] = Cn(M[0] + (y[0] - M[0]) * m, M[1] + (y[1] - M[1]) * m, M[2] + (y[2] - M[2]) * m);
    }
    const f = s ? 1 : 0.82;
    return [c, h * f, i * f, a * f];
  });
}
function Xs(n, s) {
  if (!s.hue && s.chroma === 1 && !s.warmth && s.contrast === 1) return n;
  const e = n.map(([, c, h, i]) => rn(c, h, i)), t = e.reduce((c, [h]) => c + h, 0) / e.length, o = Math.cos(s.hue * Math.PI / 180), r = Math.sin(s.hue * Math.PI / 180);
  return n.map(([c], h) => {
    const [i, a, f] = e[h], l = Math.max(0, Math.min(1, t + (i - t) * s.contrast)), u = (a * o - f * r) * s.chroma + 0.02 * s.warmth, p = (a * r + f * o) * s.chroma + 0.07 * s.warmth;
    return [c, ...Cn(l, u, p)];
  });
}
function Vs(n, s) {
  if (s <= 1) return n;
  const e = [];
  for (let t = 0; t < s; t++) for (const [o, r, c, h] of n) e.push([(o + t) / s, r, c, h]);
  return e;
}
const vn = {
  hue: 0,
  chroma: 1,
  warmth: 0,
  contrast: 1,
  cycles: 1,
  glowSize: 1,
  bloom: 1,
  bloomSize: 1,
  soft: 1.5,
  core: 1
}, ts = (n, s, e) => `rgb(${Math.round(n)},${Math.round(s)},${Math.round(e)})`;
function Ks(n, s = 36) {
  const e = n.filter(([a]) => a < 1), t = e.length;
  if (t < 3) return n;
  const o = e.map(([, a, f, l]) => rn(a, f, l)), r = (a) => (a % t + t) % t, c = (a) => e[r(a)][0] + Math.floor(a / t), h = (a) => {
    const f = c(a + 1) - c(a - 1);
    return o[r(a + 1)].map((l, u) => (l - o[r(a - 1)][u]) / f);
  }, i = [];
  for (let a = 0; a <= s; a++) {
    const f = a / s;
    let l = -1;
    for (; l < t - 1 && c(l + 1) <= f; ) l++;
    const u = c(l + 1) - c(l), p = (f - c(l)) / u, d = p * p, g = d * p, M = o[r(l)], y = o[r(l + 1)], m = h(l), R = h(l + 1), b = [0, 1, 2].map(
      (x) => (2 * g - 3 * d + 1) * M[x] + (g - 2 * d + p) * u * m[x] + (-2 * g + 3 * d) * y[x] + (g - d) * u * R[x]
    ), [A, v, E] = Cn(b[0], b[1], b[2]);
    i.push([f, A, v, E]);
  }
  return i;
}
const ns = typeof CanvasRenderingContext2D == "function" && "filter" in CanvasRenderingContext2D.prototype, $n = /* @__PURE__ */ new WeakMap();
function yn(n, s) {
  return (typeof OffscreenCanvas == "function" ? new OffscreenCanvas(n, s) : Object.assign(document.createElement("canvas"), { width: n, height: s })).getContext("2d");
}
function Ys(n) {
  const { width: s, height: e } = n.canvas;
  let t = $n.get(n);
  return (!t || t.full.canvas.width !== s || t.full.canvas.height !== e) && (t = { full: yn(s, e) }, ns || (t.half = yn(Math.ceil(s / 2), Math.ceil(e / 2)), t.quarter = yn(Math.ceil(s / 4), Math.ceil(e / 4))), $n.set(n, t)), t.full.setTransform(1, 0, 0, 1, 0, 0), t.full.clearRect(0, 0, s, e), t.full.setTransform(n.getTransform()), t;
}
function xn(n, s) {
  n.globalCompositeOperation = "copy", n.imageSmoothingEnabled = !0, n.imageSmoothingQuality = "high", n.drawImage(s.canvas, 0, 0, n.canvas.width, n.canvas.height);
}
function Hs(n, s, e, t) {
  const o = n.getTransform();
  n.save(), n.setTransform(1, 0, 0, 1, 0, 0), n.globalCompositeOperation = e, n.globalAlpha = 1, n.imageSmoothingEnabled = !0, n.imageSmoothingQuality = "high", ns || t <= 0 ? (t > 0 && (n.filter = `blur(${t * Math.hypot(o.a, o.b)}px)`), n.drawImage(s.full.canvas, 0, 0)) : s.half && s.quarter && (xn(s.half, s.full), xn(s.quarter, s.half), xn(s.half, s.quarter), n.drawImage(s.half.canvas, 0, 0, s.half.canvas.width * 2, s.half.canvas.height * 2)), n.restore();
}
function Wn(n, s, e) {
  const t = typeof n.createConicGradient == "function" ? n.createConicGradient(s.angle, s.cx, s.cy) : n.createLinearGradient(s.cx - s.r, s.cy - s.r, s.cx + s.r, s.cy + s.r);
  for (const [o, r, c, h] of e) t.addColorStop($(o), ts(r, c, h));
  return t;
}
function js(n, s, e, t, o, r) {
  var R;
  const c = { ...vn };
  for (const b of Object.keys(vn)) c[b] = ((R = e.look) == null ? void 0 : R[b]) ?? vn[b];
  const h = Vs(Ks(Ws(Xs(e.stops, c), t, o, r, e.green)), Math.round(c.cycles)), i = Wn(n, e, h), a = s.strokes.map((b) => {
    const A = new Path2D(), v = b.pts.length >> 1;
    let E = 0;
    for (let x = 0; x < v; x++)
      x === 0 ? A.moveTo(b.pts[0], b.pts[1]) : A.lineTo(b.pts[2 * x], b.pts[2 * x + 1]), E += b.a[x];
    return b.closed && A.closePath(), { p: A, a: v ? E / v : 1, w: b.w };
  }), f = Math.max(1, a.length), l = e.intensity, u = t ? "lighter" : "source-over", p = (b, A, v = n) => {
    for (const E of a)
      v.lineWidth = b(E.w), v.globalAlpha = $(A(E.a)), v.stroke(E.p);
  }, d = (b, A) => {
    b.lineCap = "round", b.lineJoin = "round", b.globalCompositeOperation = u, b.strokeStyle = A;
  }, g = Ys(n), M = g.full;
  d(M, Wn(M, e, h));
  const y = e.halo * l * (t ? 1 : 0.2) / f;
  for (const [b, A] of [
    [0.7, 0.045],
    [0.42, 0.075],
    [0.24, 0.11],
    [0.12, 0.16]
  ])
    p(
      () => e.r * b * c.glowSize,
      () => A * y,
      M
    );
  const m = l * (t ? 1 : 0.6) * c.bloom;
  for (const [b, A] of [
    [16, 0.05],
    [8, 0.11],
    [4, 0.2]
  ])
    p(
      (v) => v * b * c.bloomSize,
      (v) => A * m * v,
      M
    );
  if (Hs(n, g, u, c.soft), n.save(), d(n, i), t && e.fringe > 0) {
    for (const [b, A, v] of [
      [1 + e.fringe, Gs, 0.16],
      [1 - e.fringe, Ls, 0.22]
    ])
      n.save(), n.translate(e.cx, e.cy), n.scale(b, b), n.translate(-e.cx, -e.cy), n.strokeStyle = ts(A[0], A[1], A[2]), p(
        (E) => E * 1.4 / b,
        (E) => v * l * E
      ), n.restore();
    n.strokeStyle = i;
  }
  if (p(
    (b) => b,
    (b) => 0.7 * b * (0.75 + 0.25 * l) * c.core
  ), t)
    for (const b of e.spec) {
      const A = n.createRadialGradient(b.x, b.y, 0, b.x, b.y, b.r);
      A.addColorStop(0, "rgba(255,255,255,1)"), A.addColorStop(0.35, "rgba(255,255,255,0.45)"), A.addColorStop(1, "rgba(255,255,255,0)"), n.strokeStyle = A, p(
        (v) => v * 2.2,
        (v) => b.a * v
      );
    }
  n.restore();
}
const Xn = 6;
function Zs(n, s) {
  const e = [
    [Ot.positive, n.positiveBrightness ?? 1],
    [Ot.negative, n.negativeBrightness ?? 1],
    [Ot.calm, n.calmBrightness ?? 1]
  ];
  let t = 0, o = 0;
  for (const [r, c] of e) {
    const h = Math.exp(-((s.r - r.r) ** 2 + (s.g - r.g) ** 2 + (s.b - r.b) ** 2) / 6e3);
    t += h * c, o += h;
  }
  return o > 1e-6 ? t / o : 1;
}
function wn(n, s, e, t, o, r = 1) {
  const c = s ? 255 * (0.16 + 0.84 * n) : 255 * (0.1 + 0.6 * (1 - n));
  let h = c, i = c, a = c;
  if (t) {
    const l = (u) => s ? u * c / 255 : u + (255 - u) * (c / 255) * 0.7;
    h += (l(t.r) - h) * 0.85, i += (l(t.g) - i) * 0.85, a += (l(t.b) - a) * 0.85;
  }
  if (o) {
    const l = (e.colorBrightness ?? 1) * Zs(e, o), u = (g) => s ? Math.min(255, g * (0.3 + 0.9 * n) * l + 90 * n ** 4) : Math.min(255, g * (0.45 + 0.55 * (1 - n)) * l), p = o.amount * r;
    h += (u(o.r) - h) * p, i += (u(o.g) - i) * p, a += (u(o.b) - a) * p;
    const d = e.saturation ?? 1;
    if (d !== 1) {
      const g = (h + i + a) / 3;
      h = g + (h - g) * d, i = g + (i - g) * d, a = g + (a - g) * d;
    }
  }
  const f = (l) => Math.round(Math.max(0, Math.min(255, l)));
  return `rgb(${f(h)},${f(i)},${f(a)})`;
}
function Js(n, s, e, t, o, r) {
  var g;
  const c = (M, y) => $(0.5 + (M.a[y] - 0.5) * e.contrast), h = [];
  for (const M of s) {
    const y = M.pts.length >> 1, m = M.closed ? y : y - 1;
    for (let R = 0; R < m; R += Xn) {
      const b = Math.min(m, R + Xn);
      let A = 0;
      for (let E = R; E <= b; E++) A += ((g = M.z) == null ? void 0 : g[E % y]) ?? 0;
      const v = M.closed ? R - 1 : Math.max(0, R - 1);
      h.push({ s: M, from: v, to: b, z: A / (b - R + 1) });
    }
  }
  h.sort((M, y) => M.z - y.z);
  const i = r && r.amount > 5e-3 ? r : void 0;
  let a = 0, f = 0, l = 0;
  if (i) {
    for (const M of s)
      for (let y = 0; y < M.pts.length; y += 2)
        a += M.pts[y], f += M.pts[y + 1], l++;
    a /= l || 1, f /= l || 1;
  }
  const u = ((e.gradientAngle ?? 0) + (e.gradientSpin ?? 20) * ((r == null ? void 0 : r.t) ?? 0)) * Math.PI / 180, p = $(e.gradient ?? 1), d = (M, y) => {
    if (!i) return 1;
    const m = (Math.sin(Math.atan2(M.pts[2 * y + 1] - f, M.pts[2 * y] - a) + u) + 1) / 2;
    return 1 - p * (1 - Qt(0, 1, m));
  };
  n.save(), n.lineCap = "butt", n.lineJoin = "round";
  for (const { s: M, from: y, to: m, z: R } of h) {
    const b = M.pts.length >> 1, A = (S) => (S % b + b) % b, v = new Path2D();
    for (let S = y; S <= m; S++) {
      const I = A(S);
      S === y ? v.moveTo(M.pts[2 * I], M.pts[2 * I + 1]) : v.lineTo(M.pts[2 * I], M.pts[2 * I + 1]);
    }
    const E = A(y), x = A(m), k = e.depth ?? 0.15, C = M.w * (1 - k + k * R);
    n.globalCompositeOperation = "destination-out", n.strokeStyle = "#000", n.lineWidth = C * 1.35, n.stroke(v), n.globalCompositeOperation = "source-over";
    const z = M.pts[2 * E], B = M.pts[2 * E + 1], w = M.pts[2 * x], T = M.pts[2 * x + 1];
    if (Math.hypot(w - z, T - B) > 0.5) {
      const S = n.createLinearGradient(z, B, w, T);
      S.addColorStop(0, wn(c(M, E), t, e, o, i, d(M, E))), S.addColorStop(1, wn(c(M, x), t, e, o, i, d(M, x))), n.strokeStyle = S;
    } else n.strokeStyle = wn(c(M, E), t, e, o, i, d(M, E));
    n.lineWidth = C, n.stroke(v);
    let F = 0;
    for (let S = y; S <= m; S++) F += c(M, A(S));
    F /= m - y + 1;
    const P = $(e.shine * (t ? 0.6 : 0.45) * F * F);
    P > 0.01 && (n.save(), n.translate(-0.17 * C, -0.19 * C), n.strokeStyle = `rgba(255,255,255,${P.toFixed(3)})`, n.lineWidth = C * 0.32, n.stroke(v), n.restore());
  }
  n.restore();
}
const Qs = `
attribute vec2 aPos;
varying vec2 vUv;
void main() {
  vUv = vec2(aPos.x + 1.0, 1.0 - aPos.y) * 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}`, te = `
precision highp float;
uniform sampler2D uTex;
uniform vec2 uSize;
uniform float uWall, uSide, uZone, uGap, uFlare, uSplit, uBlur, uCy;
varying vec2 vUv;
const int TAPS = 16;
vec4 tap(vec2 p) { return texture2D(uTex, p / uSize); }
void main() {
  vec2 p = vUv * uSize;
  // 0 a zone back from the edge … 1 at it and past it
  float t = clamp(1.0 - (uWall - p.x) * uSide / uZone, 0.0, 1.0);
  if (t <= 0.0) { gl_FragColor = tap(p); return; }
  float w = t * t;
  // drawn out across the gap toward the edge, and opened a little taller
  float d = (uWall - p.x) * uSide + uGap * w;
  vec2 s = vec2(uWall - uSide * d, uCy + (p.y - uCy) / (1.0 + uFlare * w));
  // dispersion: red bent further out than blue, along the stretch and the flare
  vec2 split = vec2(uSide, 0.6 * (p.y - uCy) / uZone) * uSplit * w;
  // the blur grows toward the edge, drawn out along the stretch
  float b = uBlur * w;
  vec3 rgb = vec3(0.0);
  float a = 0.0;
  for (int i = 0; i < TAPS; i++) {
    float f = float(i);
    float r = sqrt((f + 0.5) / float(TAPS)) * b;
    vec2 o = vec2(cos(f * 2.39996) * 1.8, sin(f * 2.39996)) * r;
    vec4 cr = tap(s + o + split);
    vec4 cg = tap(s + o);
    vec4 cb = tap(s + o - split);
    rgb += vec3(cr.r, cg.g, cb.b);
    a += max(cg.a, max(cr.a, cb.a));
  }
  gl_FragColor = vec4(rgb, a) / float(TAPS);
}`;
let an;
function ne() {
  if (typeof document > "u") return null;
  const n = document.createElement("canvas"), s = n.getContext("webgl", { premultipliedAlpha: !0, antialias: !1, depth: !1 });
  if (!s) return null;
  const e = (i, a) => {
    const f = s.createShader(i);
    return s.shaderSource(f, a), s.compileShader(f), f;
  }, t = s.createProgram();
  if (s.attachShader(t, e(s.VERTEX_SHADER, Qs)), s.attachShader(t, e(s.FRAGMENT_SHADER, te)), s.linkProgram(t), !s.getProgramParameter(t, s.LINK_STATUS)) return null;
  s.useProgram(t);
  const o = s.createBuffer();
  s.bindBuffer(s.ARRAY_BUFFER, o), s.bufferData(s.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), s.STATIC_DRAW);
  const r = s.getAttribLocation(t, "aPos");
  s.enableVertexAttribArray(r), s.vertexAttribPointer(r, 2, s.FLOAT, !1, 0, 0);
  const c = s.createTexture();
  s.bindTexture(s.TEXTURE_2D, c), s.texParameteri(s.TEXTURE_2D, s.TEXTURE_WRAP_S, s.CLAMP_TO_EDGE), s.texParameteri(s.TEXTURE_2D, s.TEXTURE_WRAP_T, s.CLAMP_TO_EDGE), s.texParameteri(s.TEXTURE_2D, s.TEXTURE_MIN_FILTER, s.LINEAR), s.texParameteri(s.TEXTURE_2D, s.TEXTURE_MAG_FILTER, s.LINEAR), s.pixelStorei(s.UNPACK_PREMULTIPLY_ALPHA_WEBGL, !0);
  const h = {};
  for (const i of ["uSize", "uWall", "uSide", "uZone", "uGap", "uFlare", "uSplit", "uBlur", "uCy"])
    h[i] = s.getUniformLocation(t, i);
  return { gl: s, canvas: n, source: document.createElement("canvas"), tex: c, u: h };
}
function se(n, s, e, t) {
  if (an === void 0 && (an = ne()), !an) return !1;
  const { gl: o, canvas: r, source: c, tex: h, u: i } = an, a = n.getTransform(), f = Math.hypot(a.a, a.b) || 1, l = n.canvas.width, u = n.canvas.height, p = a.a * e + a.e, d = t.zone * f, g = t.blur * f, M = Math.max(0, Math.floor(s > 0 ? p - d - 2 * g - 4 : 0)), m = Math.min(l, Math.ceil(s > 0 ? l : p + d + 2 * g + 4)) - M;
  if (m < 2 || u < 2) return !1;
  (c.width !== m || c.height !== u) && (c.width = m, c.height = u);
  const R = c.getContext("2d");
  return R.clearRect(0, 0, m, u), R.drawImage(n.canvas, M, 0, m, u, 0, 0, m, u), (r.width !== m || r.height !== u) && (r.width = m, r.height = u), o.viewport(0, 0, m, u), o.bindTexture(o.TEXTURE_2D, h), o.texImage2D(o.TEXTURE_2D, 0, o.RGBA, o.RGBA, o.UNSIGNED_BYTE, c), o.uniform2f(i.uSize, m, u), o.uniform1f(i.uWall, p - M), o.uniform1f(i.uSide, s), o.uniform1f(i.uZone, d), o.uniform1f(i.uGap, t.gap * f), o.uniform1f(i.uFlare, t.flare), o.uniform1f(i.uSplit, t.split * f), o.uniform1f(i.uBlur, g), o.uniform1f(i.uCy, a.d * t.cy + a.f), o.clearColor(0, 0, 0, 0), o.clear(o.COLOR_BUFFER_BIT), o.drawArrays(o.TRIANGLE_STRIP, 0, 4), n.save(), n.setTransform(1, 0, 0, 1, 0, 0), n.globalCompositeOperation = "copy", n.beginPath(), n.rect(M, 0, m, u), n.clip(), n.drawImage(r, M, 0), n.restore(), !0;
}
function ss(n, s, e, t) {
  const o = 2.2 / t.size, r = Jt(n * o + t.t * 0.11, s * o - t.t * 0.08, t.t * 0.07), c = Qt(0.3, 0.75, r);
  return t.amount * (0.2 + 0.75 * c) * $(1.3 - e);
}
function es(n, s, e, t, o, r = 0, c, h = 0) {
  const i = Math.round(s * 1e3) / 1e3, a = (d) => e ? d * (1 - n) : d + (255 - d) * n, f = (e ? 1 - n : n) * 255;
  let l = t ? a(t.r) : f, u = t ? a(t.g) : f, p = t ? a(t.b) : f;
  return c && h > 0 && (l += (a(c[0]) - l) * h, u += (a(c[1]) - u) * h, p += (a(c[2]) - p) * h), o && r > 0 && (l += (a(o.r) - l) * r, u += (a(o.g) - u) * r, p += (a(o.b) - p) * r), `rgba(${Math.round(l)},${Math.round(u)},${Math.round(p)},${i})`;
}
const Vn = 24, Kn = 8;
function ee(n, s, e, t, o, r) {
  const c = o && o.amount > 5e-3 ? o : void 0, h = r && r.saturation > 0 ? r : void 0, i = /* @__PURE__ */ new Map();
  for (const a of s) {
    const f = a.pts.length >> 1, l = a.closed ? f : f - 1;
    let u = "", p;
    for (let d = 0; d < l; d++) {
      const g = d + 1 === f ? 0 : d + 1, M = Math.round($((a.a[d] + a.a[g]) / 2) * Vn);
      if (M === 0) {
        u = "";
        continue;
      }
      const y = c ? Math.round(
        ss((a.pts[2 * d] + a.pts[2 * g]) / 2, (a.pts[2 * d + 1] + a.pts[2 * g + 1]) / 2, a.white, c) * Kn
      ) : 0, m = h ? h.at((a.pts[2 * d] + a.pts[2 * g]) / 2, (a.pts[2 * d + 1] + a.pts[2 * g + 1]) / 2) : 0, R = `${M}|${a.white}|${Math.round(a.w * 20)}|${y}|${m}`;
      if (R !== u) {
        let b = i.get(R);
        b || (b = { path: new Path2D(), white: a.white, w: a.w, a: M / Vn, gw: y / Kn, ci: m }, i.set(R, b)), p = b, u = R, b.path.moveTo(a.pts[2 * d], a.pts[2 * d + 1]);
      }
      p.path.lineTo(a.pts[2 * g], a.pts[2 * g + 1]);
    }
  }
  n.lineCap = "round", n.lineJoin = "round";
  for (const a of i.values())
    n.strokeStyle = es($(a.white), a.a, e, t, c, a.gw, h == null ? void 0 : h.rgb, h == null ? void 0 : h.mix[a.ci]), n.lineWidth = a.w, n.stroke(a.path);
}
function oe(n, s, e, t, o, r, c = !1) {
  const h = o && o.amount > 5e-3 ? o : void 0, i = r && r.saturation > 0 ? r : void 0;
  for (const a of s) {
    const f = $(a.white), l = h ? ss(a.x, a.y, f, h) : 0, u = i ? i.at(a.x, a.y) : 0;
    if (n.fillStyle = es(f, $(a.a ?? 1), e, t, h, l, i == null ? void 0 : i.rgb, i == null ? void 0 : i.mix[u]), c) {
      n.fillRect(a.x - a.r, a.y - a.r, 2 * a.r, 2 * a.r);
      continue;
    }
    n.beginPath(), n.arc(a.x, a.y, a.r, 0, Mt), n.fill();
  }
}
function ae(n, s, e, t, o, r) {
  var h;
  const c = r && r.saturation > 0 && !s.light ? zs(r) : void 0;
  s.light ? js(n, s, s.light, e, t, o) : s.tube ? Js(n, s.strokes, s.tube, e, t, o) : s.strokes.length && ee(n, s.strokes, e, t, o, c), oe(n, s.dots, e, t, o, c, s.square), (h = s.contact) != null && h.lens && se(n, s.contact.side, s.contact.x, s.contact.lens);
}
const ce = [
  [0, 255, 150, 90],
  [0.12, 255, 110, 120],
  [0.24, 255, 80, 170],
  [0.4, 190, 80, 255],
  [0.58, 90, 92, 255],
  [0.74, 60, 132, 255],
  // violet warms through magenta into the gold at the top, so the gold
  // fades in rather than meeting the violet at an edge
  [0.84, 170, 90, 255],
  [0.93, 240, 104, 165],
  [1, 255, 150, 90]
], re = (n, s, e, t) => {
  const o = n / 2, r = e.level, [c, h] = e.softBands, i = e.bands[2], a = e.drive, f = e.processing, l = 0.5 * r + 0.5 * e.soft, u = o * (t.radius ?? 0.56) * (1 + (t.zoom ?? 0.17) * e.soft) * (1 - 0.06 * f), p = t.deform ?? 1.45, d = 0.02 + (0.14 * c + 0.06 * r) * p, g = 0.01 + (0.07 * h + 0.03 * i) * p, M = Pn(d, g, a, t.deformRadius ?? 1.75), y = Math.max(0.6, (t.lineW ?? 1.85) * Xt(n, 0.5)), m = Math.max(1, Math.round(t.rings ?? 6)), R = Math.max(24, Math.round(t.segs ?? 140)), b = t.lean ?? 0.91, A = t.ringGap ?? 0.02, v = [];
  let E = 0, x = 0;
  for (let P = 0; P < m; P++) {
    const S = 0.16 * (0.5 + Ft(P, 2.1)) * (P % 2 ? 1 : -1), I = Math.max(
      0.02,
      b * (0.2 + 0.8 * Ft(P, 3.1)) + 0.03 * Math.sin(s * 0.27 + P * 1.3) + 0.08 * Math.sin(a * 0.35 + P * 1.7)
    ), G = Ft(P, 7.7) * Mt + s * 0.05 * (P % 2 ? 1 : -1) + a * S, L = Math.sin(I) * Math.cos(G), _ = Math.sin(I) * Math.sin(G), N = Math.cos(I), D = Math.hypot(L, N), q = N / D, U = -L / D, V = _ * U, K = N * q - L * U, J = -_ * q, Y = u * (1 + A * (P - (m - 1) / 2)), H = Math.sin(I), ht = [], rt = [], j = [];
    for (let et = 0; et < R; et++) {
      const X = et / R * Mt, gt = Math.cos(X), lt = Math.sin(X), Q = q * gt + V * lt, ot = K * lt, at = U * gt + J * lt, tt = M(Q, ot, at);
      ht.push(Q, ot), rt.push(tt), E += tt, x++, j.push(0.62 + 0.38 * $((at / H + 1) / 2));
    }
    v.push({ dirs: ht, f: rt, a: j, rk: Y });
  }
  const k = x ? E / x : 0;
  let C = 0, z = 0;
  for (const { dirs: P, f: S } of v)
    for (let I = 0; I < S.length; I++) {
      const G = P[2 * I], L = P[2 * I + 1], _ = Math.hypot(G, L) || 1;
      C += (S[I] - k) * (G / _), z += (S[I] - k) * (L / _);
    }
  C = x ? 2 * C / x : 0, z = x ? 2 * z / x : 0;
  const B = v.map(({ dirs: P, f: S, a: I, rk: G }) => {
    const L = [];
    for (let _ = 0; _ < S.length; _++) {
      const N = P[2 * _], D = P[2 * _ + 1], q = Math.hypot(N, D) || 1, U = G * (1 + S[_] - k - C * (N / q) - z * (D / q));
      L.push(o + N * U, o - D * U);
    }
    return { pts: L, a: I, white: 0, w: y, closed: !0 };
  }), w = 2.3 + 0.25 * Math.sin(s * 0.21) + 2 * e.spin, T = t.colorDrift ?? 1, F = {
    cx: o,
    cy: o,
    r: u,
    stops: globalThis.__ringStops || ce,
    // warm at the top, cool below, swaying rather than turning — the
    // spectrum flows with the voice but keeps its sense of up; processing
    // spins it all the way round
    angle: -Math.PI / 2 - 0.35 + (t.colorTurn ?? 0) * Math.PI / 180 + T * (0.5 * Math.sin(s * 0.07) + 0.4 * Math.sin(a * 0.2)) + e.spin,
    // processing lights the ring up: brighter bloom and a bigger halo
    intensity: (0.62 + 0.55 * l + 0.5 * f) * (t.brightness ?? 0.78),
    halo: (t.halo ?? 0.5) * (1 + 0.6 * f),
    spec: [
      {
        x: o + Math.cos(w) * u,
        y: o + Math.sin(w) * u,
        r: u * (0.5 + 0.25 * f) * (t.highlightSize ?? 1),
        a: (0.5 + 0.35 * l + 0.4 * f) * (t.highlight ?? 1.4)
      }
    ],
    fringe: (0.016 + 0.012 * l) * (t.fringe ?? 1),
    green: [t.greenFrom ?? 81, t.greenTo ?? 136],
    look: {
      hue: t.hue,
      chroma: t.chroma,
      warmth: t.warmth,
      contrast: t.contrast,
      cycles: t.colorCycles,
      glowSize: t.glowSize,
      // a fainter, wider, softer bloom than the painter's own
      bloom: t.bloom ?? 0.55,
      bloomSize: t.bloomSize ?? 1.4,
      soft: t.softness ?? 3.7,
      core: t.core
    }
  };
  return { ...Vt([], B), light: F };
}, os = -0.45, as = 0.55, cs = 0.7, ie = Math.hypot(os, as, cs), he = (n, s, e, t) => {
  const o = n / 2, r = e.processing, c = e.soft, h = e.softBands[1], i = o * (t.radius ?? 0.44) * (1 + (t.zoom ?? 0.08) * c) * (1 - 0.06 * r), a = t.deform ?? 1.85, f = Math.max(1, Math.round(t.rings ?? 2)), l = Math.max(48, Math.round(t.segs ?? 180)), u = Math.max(0.5, (t.lineW ?? 1.7) * Xt(n, 0.6)), p = (t.tilt ?? 0.22) + (t.open ?? 0.75) * c, d = $(t.restBend ?? 0.12), g = d + (1 - d) * $(c * a), M = (t.twist ?? 1.69) * g, y = (t.wobble ?? 0.31) * g, m = e.drive * (t.pace ?? 2.1), R = 1 / Math.max(0.02, t.persp ?? 0), b = 1 - Qt(0.1, 0.5, c), A = (t.idleSway ?? 0.18) * b, v = (t.idleDeform ?? 0.05) * b, E = (t.idleDrift ?? 0.03) * b, x = o + i * E * Math.sin(0.9 * s + 0.6), k = o + i * E * Math.sin(0.7 * s + 2.1), C = [];
  for (let z = 0; z < f; z++) {
    const B = z * 2.399, w = p * (1 + 0.25 * Math.sin(0.17 * m + B)) + A * Math.sin(1.3 * s + 1.3 * B), T = z * Mt / f + 0.23 * m * (z % 2 ? -1 : 1) + 0.4 * Math.sin(0.11 * m + B) + e.spin, F = Math.sin(w) * Math.cos(T), P = Math.sin(w) * Math.sin(T), S = Math.cos(w), I = Math.hypot(F, S) || 1, G = S / I, L = -F / I, _ = P * L, N = S * G - F * L, D = -P * G, q = 0.2 * M * Math.sin(0.29 * m + 1.3 + B), U = 0.37 * m + B, V = 0.07 * M * Math.sin(0.23 * m + 0.4 + B), K = -0.31 * m + 2.1 + B, J = 0.07 * y * Math.sin(0.33 * m + 0.4 + B), Y = 0.41 * m + B, H = 0.04 * y * Math.sin(0.27 * m + 1 + B), ht = -0.35 * m + 0.8 + B, rt = 0.04 * a * h, j = 0.5 * m + B, et = v * Math.sin(1.1 * s + 0.7 + B), X = 0.7 * s + B, gt = 0.6 * v * Math.sin(1.5 * s + 1.9 + B), lt = -0.5 * s + B, Q = 1 - (t.ringGap ?? 0.035) * z, ot = [], at = [], tt = [];
    for (let Z = 0; Z < l; Z++) {
      const W = Z / l * Mt, ut = Math.cos(W), yt = Math.sin(W), Pt = Q * (1 + J * Math.cos(2 * W + Y) + H * Math.cos(3 * W + ht) + rt * Math.cos(4 * W + j) + et * Math.cos(2 * W + X) + gt * Math.cos(3 * W + lt)), xt = Q * (q * Math.sin(2 * W + U) + V * Math.sin(3 * W + K));
      ot.push((G * ut + _ * yt) * Pt + F * xt), at.push(N * yt * Pt + P * xt), tt.push((L * ut + D * yt) * Pt + S * xt);
    }
    const kt = [], it = [], vt = [];
    for (let Z = 0; Z < l; Z++) {
      const W = R / (R - tt[Z]);
      kt.push(x + ot[Z] * i * W, k - at[Z] * i * W);
      const ut = (Z + 1) % l, yt = (Z + l - 1) % l, Pt = ot[ut] - ot[yt], xt = at[ut] - at[yt], qt = tt[ut] - tt[yt], ft = Math.hypot(Pt, xt, qt) || 1, wt = (Pt * os + xt * as + qt * cs) / (ft * ie), Ut = Math.sqrt(Math.max(0, 1 - wt * wt)), $t = $((tt[Z] + 1) / 2);
      it.push($(0.12 + 0.6 * Ut * (0.55 + 0.45 * $t) + 0.28 * $t + 0.08 * c)), vt.push($t * 2 - 1);
    }
    C.push({ pts: kt, a: it, z: vt, white: 0, w: u, closed: !0 });
  }
  return {
    dots: [],
    strokes: C,
    tube: {
      shine: t.shine ?? 1,
      // one even grey all round: the highlight alone gives it its roundness
      contrast: t.contrast ?? 0,
      depth: t.depthWidth ?? 0,
      // an emotion's colour as deep as it goes, a touch dark, fading most
      // of the way into the grey on one side of the orb, the fade holding
      // still; green a shade darker than the others
      saturation: t.colorSaturation ?? 2,
      gradient: t.colorGradient ?? 0.69,
      gradientAngle: t.gradientAngle ?? 0,
      gradientSpin: t.gradientSpin ?? 0,
      colorBrightness: t.colorBrightness ?? 0.9,
      positiveBrightness: t.positiveBrightness ?? 0.93,
      negativeBrightness: t.negativeBrightness ?? 1,
      calmBrightness: t.calmBrightness ?? 1
    }
  };
}, rs = -0.45, is = 0.55, hs = 0.7, le = Math.hypot(rs, is, hs), ue = (n, s, e, t) => {
  const o = n / 2, r = e.level, [c, h, i] = e.bands, a = e.drive, f = e.processing, l = o * (t.radius ?? 0.72), u = l * (1 + (t.zoom ?? 0.3) * r) * (1 - 0.06 * f), p = t.rMul ?? 1, d = Math.max(4, Math.round(t.cells ?? 17)), g = 2 * l / d, M = g / 2 - Math.max(0.5, g * (t.gap ?? 0.24) / 2), y = Math.ceil(u * 1.25 / g), m = (t.turn ?? 0.12) * s + 0.1 * a + 0.5 * e.spin, R = Math.sin(m), b = Math.cos(m), A = Math.sin(0.35), v = Math.cos(0.35), E = t.shade ?? 0.7, x = t.texture ?? 0.35, k = t.fade ?? 1.3, C = t.strength ?? 1.38, z = t.deform ?? 1.7, B = 0.012 + (0.09 * c + 0.03 * r) * z, w = (0.035 * h + 0.025 * i) * z, T = (G) => B * (0.55 * Math.sin(2 * G + 0.9 * a) + 0.45 * Math.sin(3 * G - 0.7 * a + 1.3)) + w * Math.sin(7 * G + 2.3 * a) * Math.sin(5 * G - 1.7 * a), F = 0.95 * Math.sin(s * 1.3), P = e.spectrum, S = P.length, I = [];
  for (let G = -y; G <= y; G++)
    for (let L = -y; L <= y; L++) {
      const _ = o + L * g, N = o + G * g, D = (_ - o) / u, q = -(N - o) / u, U = T(Math.atan2(q, D)), V = Math.hypot(D, q) / (1 + U);
      if (V >= 1) continue;
      const K = 1 / (1 + U), J = D * K, Y = q * K, H = Math.sqrt(Math.max(0, 1 - J * J - Y * Y)), ht = $((J * rs + Y * is + H * hs) / le), rt = 1 - E + E * ht, j = Y * v + H * A, et = -Y * A + H * v, X = J * b - et * R, gt = J * R + et * b, lt = 0.65 * Jt(X * 2.2 + a * 0.15, j * 2.2, gt * 2.2 - a * 0.1) + 0.35 * Jt(X * 4.6 - a * 0.2, j * 4.6 + 7.3, gt * 4.6), Q = 1 - x + x * Qt(0.32, 0.68, lt), ot = S ? P[Math.min(S - 1, Math.floor(V * S))] : r, at = 0.35 * r + 0.85 * ot, tt = Math.exp(-((Y - F) ** 2) / 0.01) * f, kt = 1 - 0.4 * k * (1 - H), it = (0.35 + 0.75 * rt * Q + 0.3 * at + 0.2 * tt) * kt * p, vt = 0.22 + 0.62 * rt * Q + 0.22 * at + 0.3 * tt;
      I.push({
        x: _,
        y: N,
        z: H * u,
        r: M * Math.min(1, it),
        white: $(1 - vt * C),
        a: $((1 - 0.75 * k * (1 - Math.sqrt(H))) * C)
      });
    }
  return { ...Vt(I, [], t.rMin ?? 0.4), square: !0 };
}, fe = (n, s, e, t) => {
  const o = n / 2, r = n / 2, c = 0.5 * e.level + 0.5 * e.soft, h = (1 + (t.swell ?? 0.49) * c) * (1 - 0.14 * e.processing), i = n / 2 * (t.radius ?? 0.56), a = t.persp ?? 0.25, f = hn(s * 0.12 + e.drive * 0.03, 0.3, 0, 0, 1), l = Xt(n, t.rsPow ?? 0.9) * (t.rMul ?? 1), u = [], p = t.orbitN ?? 12, d = t.particles ?? 6;
  for (let g = 0; g < p; g++) {
    const M = Ft(g, 1.7), y = Ft(g, 5.2), m = Ft(g, 8.9), R = i * (0.45 + 0.52 * M), b = M * Mt, A = Math.acos(2 * y - 1), v = Math.sin(A) * Math.cos(b), E = Math.cos(A), x = Math.sin(A) * Math.sin(b);
    let k = -E, C = v;
    const z = Math.max(1e-6, Math.sqrt(k * k + C * C));
    k /= z, C /= z;
    const B = -x * C, w = x * k, T = v * C - E * k, F = (0.25 + 0.55 * m) * (m > 0.5 ? 1 : -1);
    for (let P = 0; P < d; P++) {
      const S = e.drive * F + P / d * Mt + y * 6, I = Math.cos(S), G = Math.sin(S), [L, _, N] = f((k * I + B * G) * R, (C * I + w * G) * R, T * G * R), D = $((N / i + 1) / 2), q = h / (1 - a * N / i);
      u.push({
        x: o + L * q,
        y: r + _ * q,
        z: N,
        r: ((t.partR ?? 0.47) + (t.partRDepth ?? 0.65) * D) * l * q,
        white: 0.32 - 0.24 * D
      });
    }
  }
  return Vt(u, [], t.rMin);
}, de = (n, s, e, t) => {
  const o = n / 2, r = n / 2, c = e.soft, [h, i] = e.softBands, a = n / 2 * (t.radius ?? 0.66) * (1 + (t.zoom ?? 0.21) * e.level), f = e.drive, l = t.deform ?? 1, u = t.wave ?? 1, p = 0.015 + (0.1 * h + 0.05 * e.level) * l, d = 0.04 * i * l, g = Pn(p, d, f), M = 0.55 + 0.05 * Math.sin(s * 0.37), y = Math.cos(M), m = Math.sin(M);
  let R = 0;
  for (let _ = 0; _ < 48; _++) {
    const N = _ / 48 * Mt;
    R += g(Math.cos(N), Math.sin(N) * y, Math.sin(N) * m);
  }
  R /= 48;
  const b = (_, N, D) => 1 + g(_, N, D) - R, v = hn(0, 0.3, o, r, 1), E = Xt(n, t.rsPow ?? 0.6) * (t.rMul ?? 1), x = e.drive, k = [], C = t.ghostN ?? 60;
  for (let _ = 0; _ < C; _++) {
    const N = _n(_, C), D = a * b(N[0], N[1], N[2]), [q, U, V] = v(N[0] * D, N[1] * D, N[2] * D), K = (V / a + 1) / 2;
    k.push({ x: q, y: U, z: V, r: 0.65 * E, white: 0.78, a: 0.1 + 0.22 * K });
  }
  const z = -m, B = y, w = Math.max(1, Math.round(t.lanes ?? 10)), T = Math.max(8, Math.round(t.segs ?? 56)), F = e.processing, P = (t.laneGap ?? 0.062) * (1 + 0.25 * c) * (1 - 0.4 * F), S = x * 1.6, I = 0.15 * (0.55 + 0.9 * h * u) * (1 - 0.6 * F), G = 0.06 * (0.5 + 1.2 * i * u), L = 0.05 + 0.05 * c;
  for (let _ = 0; _ < w; _++) {
    const N = (_ - (w - 1) / 2) * P, D = Math.abs(_ - (w - 1) / 2) / Math.max(1, (w - 1) / 2);
    for (let q = 0; q < T; q++) {
      const U = q / T * Mt, V = I * Math.sin(U * 3 - x * 0.95 + _ * 0.18) + G * Math.sin(U * 5 + x * 0.6) + L * Math.sin(U * 2 + s * 0.31 + Math.sin(s * 0.17) * 1.5), K = N + V, J = Math.cos(U), Y = Math.sin(U), H = J, ht = Y * y + z * K, rt = Y * m + B * K, j = Math.sqrt(H * H + ht * ht + rt * rt), et = a * b(H / j, ht / j, rt / j) / j, [X, gt, lt] = v(H * et, ht * et, rt * et), Q = (lt / a + 1) / 2, ot = Math.max(0, V) * c, at = Math.atan2(Math.sin(U - S), Math.cos(U - S)), tt = Math.exp(-(at * at) / 0.18) * F;
      k.push({
        x: X,
        y: gt,
        z: lt,
        r: ((t.rBase ?? 0.49) + (t.rDepth ?? 0.78) * Q) * (1 - 0.25 * D) * (1 + 1.2 * ot + 0.5 * tt) * E,
        white: 0.52 - 0.44 * Q + 0.18 * D - 0.3 * tt,
        a: 0.4 + 0.6 * Q
      });
    }
  }
  return Vt(k, [], t.rMin);
}, pe = (n, s, e, t) => {
  const o = n / 2, r = e.level, [c, h] = e.softBands, i = e.bands[2], a = e.drive, f = o * (t.radius ?? 0.6) * (1 + (t.zoom ?? 0.06) * e.soft) * (1 - 0.08 * e.processing), l = hn((t.yaw ?? 0.42) + 0.08 * Math.sin(s * 0.23), t.tilt ?? 0.32, o, o, 1), u = Math.max(0.4, (t.lineW ?? 0.6) * Xt(n, 0.5)), p = (v) => 0.06 + 0.94 * $((v / f + 1) / 2) ** 2, d = t.deform ?? 1, g = 0.02 + (0.14 * c + 0.06 * r) * d, M = 0.01 + (0.07 * h + 0.03 * i) * d, y = Pn(g, M, a), m = [], R = Math.max(24, Math.round(t.segs ?? 96)), b = Math.max(0, Math.round(t.limbs ?? 2));
  for (let v = 0; v < b; v++) {
    const E = 0.1 + 0.05 * Math.sin(s * 0.31 + v * 2.1), x = s * 0.17 * (v % 2 ? 1 : -1) + v * 2.4, k = Math.sin(E) * Math.cos(x), C = Math.sin(E) * Math.sin(x), z = Math.cos(E), B = Math.hypot(k, z), w = z / B, T = -k / B, F = C * T, P = z * w - k * T, S = -C * w, I = [], G = [];
    for (let L = 0; L < R; L++) {
      const _ = L / R * Mt, N = w * Math.cos(_) + F * Math.sin(_), D = P * Math.sin(_), q = T * Math.cos(_) + S * Math.sin(_), U = f * (1 + 6e-3 * v + y(N, D, q));
      I.push(o + N * U, o - D * U), G.push(0.55 + 0.35 * $((q / Math.sin(E) + 1) / 2));
    }
    m.push({ pts: I, a: G, white: 0, w: u, closed: !0 });
  }
  const A = Math.max(2, Math.round(t.circles ?? 8));
  for (let v = 0; v < A; v++) {
    const [E, x, k] = _n(v, A), C = a * 0.16 * (0.5 + Ft(v, 2.1)) * (v % 2 ? 1 : -1) + Ft(v, 6.6) * Mt, z = x * Math.cos(C) - k * Math.sin(C), B = x * Math.sin(C) + k * Math.cos(C), w = Math.max(1e-6, Math.hypot(B, E)), T = B / w, F = -E / w, P = z * F, S = B * T - E * F, I = -z * T, G = [], L = [];
    for (let _ = 0; _ < R; _++) {
      const N = _ / R * Mt, D = T * Math.cos(N) + P * Math.sin(N), q = S * Math.sin(N), U = F * Math.cos(N) + I * Math.sin(N), V = f * (1 + y(D, q, U)), [K, J, Y] = l(D * V, q * V, U * V);
      G.push(K, J), L.push(p(Y));
    }
    m.push({ pts: G, a: L, white: 0, w: u, closed: !0 });
  }
  return Vt([], m, t.rMin);
}, me = (n, s, e, t) => {
  const o = n / 2, r = e.level, [c, h, i] = e.bands, a = e.drive, f = e.processing, l = o * (t.radius ?? 0.6) * (1 + (t.zoom ?? 0.1) * r) * (1 - 0.08 * f), u = 0.95 * Math.sin(s * 1.3), p = hn(s * 0.14, 0.32, o, o, 1), d = Xt(n, t.rsPow ?? 0.6) * (t.rMul ?? 1), g = Math.max(40, Math.round(t.dotN ?? 900)), M = t.cloudFreq ?? 2.3, y = t.deform ?? 1, m = 0.018 + (0.12 * c + 0.04 * r) * y, R = (0.045 * h + 0.03 * i) * y, b = [], A = [];
  let v = 0;
  for (let x = 0; x < g; x++) {
    const k = _n(x, g), [C, z, B] = k, w = 0.55 * Math.sin(2.1 * C + 1.3 * z + 0.9 * a) + 0.45 * Math.sin(1.7 * B - 1.9 * z - 0.7 * a + 1.3), T = Math.sin(5.3 * C - 4.1 * B + 2.3 * a) * Math.sin(4.7 * z + 3.1 * C - 1.7 * a), F = m * w + R * T;
    b.push(k), A.push(F), v += F / g;
  }
  const E = [];
  for (let x = 0; x < g; x++) {
    const [k, C, z] = b[x], B = A[x] - v, w = l * (1 + B), [T, F, P] = p(k * w, C * w, z * w), S = $((P / l + 1) / 2), I = 0.65 * Jt(k * M + a * 0.21, C * M - a * 0.15, z * M + a * 0.1) + 0.35 * Jt(k * M * 2.1 - a * 0.29, C * M * 2.1 + 7.3, z * M * 2.1 + a * 0.24), G = Qt(0.34, 0.68, I), L = Math.exp(-((C - u) ** 2) / 0.012) * f, _ = Math.max(0, B) / 0.16;
    E.push({
      x: T,
      y: F,
      z: P,
      r: ((t.rBase ?? 0.27) + (t.rDepth ?? 0.84) * S) * (0.22 + 0.95 * G + 0.6 * L) * (1 + 0.5 * _) * d,
      white: 0.62 - 0.52 * S - 0.16 * G - 0.3 * L,
      a: 0.3 + 0.7 * S
    });
  }
  return Vt(E, [], t.rMin ?? 0.25);
}, De = ["orbit", "sash", "signal", "swell", "pixel", "aura-mono", "aura"], Me = {
  orbit: fe,
  sash: de,
  signal: pe,
  swell: me,
  pixel: ue,
  "aura-mono": he,
  aura: re
}, mt = {
  orbit: {
    speed: 1.05,
    driveGain: 0.12,
    opts: { orbitN: 12, particles: 6 },
    counts: {}
  },
  sash: {
    speed: 1.5,
    driveGain: 0.8,
    gain: 1.1,
    opts: { lanes: 10, segs: 56, ghostN: 60 },
    counts: { segs: 0.45, ghostN: 0.8 }
  },
  signal: {
    speed: 1.6,
    driveGain: 2,
    opts: { circles: 8, segs: 96 },
    counts: { circles: 0.5, segs: 0.5 }
  },
  swell: {
    speed: 1.4,
    driveGain: 2.4,
    opts: { dotN: 900 },
    counts: { dotN: 1 }
  },
  pixel: {
    speed: 1.2,
    driveGain: 1.6,
    attack: 0.16,
    dotSize: 0.55,
    opts: { cells: 17 },
    counts: { cells: 0.5 }
  },
  "aura-mono": {
    speed: 1.2,
    // a voice spins it up a long way: waiting it drifts, speaking it turns
    // and morphs quickly
    driveGain: 4,
    // leans like the aura, the near side drawn out, but drifts further and
    // meets the edge with no lens
    lean: { move: 0.55, pull: 0.36, deform: 0.28, squash: 0, bounce: 0.92, lens: 0, stretch: 0, split: 0, blur: 1.24 },
    opts: { segs: 180 },
    counts: { segs: 0.5 }
  },
  aura: {
    speed: 1.6,
    driveGain: 2,
    voiceSpeed: 0.9,
    // barely drifts toward the voice: it leans, its near side drawn out and
    // bulging a touch; light meets the edge through a soft lens rather than
    // squashing on it
    lean: { move: 0.21, pull: 0.36, deform: 0.28, squash: 0, bounce: 0.92, lens: 0.49, stretch: 1.04, split: 1.01, blur: 1.24 },
    opts: { rings: 6, segs: 140 },
    counts: { segs: 0.5 }
  }
};
function ge(n, s, e = 1, t = 1) {
  const o = n in mt ? n : "orbit", r = mt[o], c = Math.min(1.4, Math.max(0.2, s / 200)) * Math.max(0.1, e), h = { ...r.opts };
  for (const [i, a] of Object.entries(r.counts)) {
    const f = h[i];
    f != null && (h[i] = Math.max(1, Math.round(f * c ** a)));
  }
  return t !== 1 && (h.rMul = Math.max(0.1, t)), { frame: Me[o], speed: r.speed, driveGain: r.driveGain, gain: r.gain ?? 1, opts: h };
}
function be(n) {
  let s = n;
  for (; s; ) {
    const e = s.getAttribute("data-theme");
    if (e === "dark") return !0;
    if (e === "light") return !1;
    if (s.classList.contains("dark")) return !0;
    if (s.classList.contains("light")) return !1;
    s = s.parentElement;
  }
  return null;
}
function ve() {
  return typeof matchMedia > "u" || matchMedia("(prefers-color-scheme: dark)").matches;
}
function ye(n, s) {
  const [e, t] = Wt(!0);
  return Dt(() => {
    if (n === "dark") {
      t(!0);
      return;
    }
    if (n === "light") {
      t(!1);
      return;
    }
    const o = () => {
      const i = be(s.current);
      t(i ?? ve());
    };
    o();
    const r = typeof matchMedia < "u" ? matchMedia("(prefers-color-scheme: dark)") : null, c = () => o();
    r == null || r.addEventListener("change", c);
    let h = null;
    return typeof MutationObserver < "u" && s.current && (h = new MutationObserver(o), h.observe(document.documentElement, {
      attributes: !0,
      attributeFilter: ["class", "data-theme"],
      subtree: !0
    })), () => {
      r == null || r.removeEventListener("change", c), h == null || h.disconnect();
    };
  }, [n, s]), e;
}
function xe() {
  const [n, s] = Wt(!1);
  return Dt(() => {
    if (typeof matchMedia > "u") return;
    const e = matchMedia("(prefers-reduced-motion: reduce)");
    s(e.matches);
    const t = (o) => s(o.matches);
    return e.addEventListener("change", t), () => e.removeEventListener("change", t);
  }, []), n;
}
const At = 16, we = 2.1, Se = 0.3, Ee = 2.5, Te = 1.6, Re = 5, Yn = 2.2, Hn = [
  [80, 300],
  [300, 2e3],
  [2e3, 6e3]
], Sn = 90, Ae = 7e3, En = Math.PI * 2, Tn = 0.35, Rn = 0.9;
function ls(n) {
  return n < 0 ? 0 : n > 1 ? 1 : n;
}
function An(n, s) {
  if (n <= s) return 0;
  const e = (n - s) / Math.max(1e-3, 1 - s);
  return ls((1 - Math.exp(-3 * e)) / (1 - Math.exp(-3)));
}
function Lt(n, s, e, t, o) {
  const r = s > n ? t : o;
  return n + (s - n) * (1 - Math.exp(-e / Math.max(1e-3, r)));
}
class Pe {
  constructor() {
    this.clock = 0, this.t = 0, this.drive = 0, this.level = 0, this.bands = [0, 0, 0], this.spectrum = new Float32Array(At), this.floor = new Float32Array(At + 3).fill(1), this.heard = 0, this.proc = 0, this.spin = 0, this.pan = 0, this.panVel = 0, this.raw = { level: 0, bands: [0, 0, 0], spectrum: new Float32Array(At) }, this.timeBuf = null, this.freqBuf = null, this.out = {
      level: 0,
      bands: [0, 0, 0],
      soft: 0,
      softBands: [0, 0, 0],
      spectrum: this.spectrum,
      drive: 0,
      processing: 0,
      spin: 0,
      pan: 0
    };
  }
  /** Read an analyser: RMS loudness, three voice bands and the spectrum. */
  readAnalyser(s, e, t) {
    (!this.timeBuf || this.timeBuf.length !== s.fftSize) && (this.timeBuf = new Float32Array(s.fftSize)), (!this.freqBuf || this.freqBuf.length !== s.frequencyBinCount) && (this.freqBuf = new Uint8Array(s.frequencyBinCount));
    const o = this.timeBuf, r = this.freqBuf;
    s.getFloatTimeDomainData(o);
    let c = 0;
    for (let l = 0; l < o.length; l++) c += o[l] * o[l];
    this.raw.level = Math.sqrt(c / o.length) * Re * e, s.getByteFrequencyData(r);
    const h = s.context.sampleRate / s.fftSize, i = (l, u) => {
      const p = Math.max(0, Math.floor(l / h)), d = Math.max(p, Math.min(r.length - 1, Math.ceil(u / h)));
      let g = 0;
      for (let M = p; M <= d; M++) g += r[M];
      return g / (d - p + 1) / 255;
    }, a = (l, u) => {
      const p = this.floor[l];
      return this.floor[l] = u < p ? u : p + (u - p) * (1 - Math.exp(-t / 8)), Math.max(0, u - this.floor[l]) / Math.max(0.05, 1 - this.floor[l]);
    };
    for (let l = 0; l < 3; l++)
      this.raw.bands[l] = a(l, i(Hn[l][0], Hn[l][1])) * Yn * e;
    const f = Ae / Sn;
    for (let l = 0; l < At; l++) {
      const u = Sn * f ** (l / At), p = Sn * f ** ((l + 1) / At);
      this.raw.spectrum[l] = a(3 + l, i(u, p)) * Yn * e;
    }
  }
  /**
   * Read a plain level. There is no spectrum behind it, so the bands and
   * slots are given a little independent life — slow, out-of-phase drifts
   * scaled by the level, with two formant-like humps wandering the
   * spectrum — so a level-driven orb still moves like a voice.
   */
  readLevel(s, e) {
    const t = ls(s) * e, o = this.clock;
    this.raw.level = t, this.raw.bands[0] = t, this.raw.bands[1] = t * (0.72 + 0.28 * Math.sin(o * 2.3)), this.raw.bands[2] = t * (0.6 + 0.4 * Math.sin(o * 3.7 + 2));
    const r = 0.28 + 0.1 * Math.sin(o * 2.3) + 0.05 * Math.sin(o * 5.1), c = 0.64 + 0.1 * Math.sin(o * 1.7 + 1);
    for (let h = 0; h < At; h++) {
      const i = h / (At - 1), a = Math.exp(-((i - r) ** 2) / 0.012) + 0.6 * Math.exp(-((i - c) ** 2) / 8e-3);
      this.raw.spectrum[h] = t * (0.25 + 0.75 * a) * (1 - 0.4 * i);
    }
  }
  /** Nothing to read: let every envelope settle. */
  readSilence() {
    this.raw.level = 0, this.raw.bands.fill(0), this.raw.spectrum.fill(0);
  }
  /** Advance by `dt` real seconds. `still` (reduced motion) holds the clocks. */
  step(s, e, t) {
    const { threshold: o, attack: r, release: c, rate: h } = e, i = this.proc = Lt(this.proc, e.processing ? 1 : 0, s, 0.35, 0.5), a = e.calm + (1 - e.calm) * Math.min(1, Math.max(this.heard * 2.5, i));
    t || (this.clock += s, this.t += s * h * a * (1 + 0.5 * i));
    const f = An(this.raw.level, o);
    this.level = Lt(this.level, f, s, r, c), this.heard = Lt(this.heard, this.level, s, Tn, Rn);
    for (let m = 0; m < 3; m++)
      this.bands[m] = Lt(this.bands[m], An(this.raw.bands[m], o * 0.6), s, r, c * 1.15);
    for (let m = 0; m < At; m++)
      this.spectrum[m] = Lt(this.spectrum[m], An(this.raw.spectrum[m], o * 0.6), s, r, c);
    const l = this.clock, u = t ? 0.5 : 0.5 + 0.5 * Math.sin(En * l / 6), p = e.idle * u * (1 - i), d = this.out;
    d.level = this.level + (1 - this.level) * p;
    for (let m = 0; m < 3; m++) d.bands[m] = this.bands[m] + (1 - this.bands[m]) * p * 0.6;
    d.soft = Lt(d.soft, d.level, s, Tn, Rn);
    for (let m = 0; m < 3; m++) d.softBands[m] = Lt(d.softBands[m], d.bands[m], s, Tn, Rn);
    if (t || (this.drive += s * h * (a + e.driveGain * this.level + 1.3 * i)), d.drive = this.drive, d.processing = i, !t) {
      const m = Math.ceil(this.spin / En - 1e-6) * En, R = Math.min(Se, (m - this.spin) * 0.6);
      this.spin += s * (we * h * i + R * (1 - i));
    }
    d.spin = this.spin;
    const g = Math.max(-1, Math.min(1, e.direction || 0)), M = this.heard > 0.06 && !e.processing ? g : 0, y = Math.abs(M) > Math.abs(this.pan) ? Ee : Te;
    return this.panVel += (y * y * (M - this.pan) - 2 * y * this.panVel) * s, this.pan += this.panVel * s, d.pan = this.pan, d;
  }
}
function _e(n) {
  if (!n) return;
  const s = n.trim().match(/^#([0-9a-f]{3}|[0-9a-f]{6})$/i);
  if (s) {
    let t = s[1];
    t.length === 3 && (t = t.replace(/./g, (r) => r + r));
    const o = parseInt(t, 16);
    return { r: o >> 16 & 255, g: o >> 8 & 255, b: o & 255 };
  }
  const e = n.trim().match(/^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)/i);
  if (e) return { r: Number(e[1]), g: Number(e[2]), b: Number(e[3]) };
}
const Ce = {
  idle: "Waiting",
  listening: "Listening",
  speaking: "Speaking",
  processing: "Thinking"
}, Be = 0.55, Ie = 1e3 / 62;
function Fe({
  type: n = "orbit",
  state: s = "listening",
  size: e = 160,
  stream: t,
  analyser: o,
  level: r,
  sensitivity: c = 0.85,
  threshold: h = 0.04,
  attack: i,
  release: a = 0.32,
  idle: f = 0.1,
  calm: l = 0.4,
  voiceSpeed: u,
  emotion: p = null,
  emotionColors: d,
  saturation: g = 2,
  accent: M = null,
  gradientAngle: y = 99,
  gradientSpin: m = 12,
  neutral: R = 1,
  colorBrightness: b = 1.02,
  colorHue: A = 0,
  gradientStart: v = 0.1,
  gradientWidth: E = 0.6,
  direction: x,
  directionMove: k,
  directionPull: C,
  directionDeform: z,
  directionSquash: B,
  directionLens: w,
  directionStretch: T,
  directionSplit: F,
  directionBlur: P,
  directionBounce: S,
  directionMargin: I,
  directionBounds: G,
  hoverBend: L = !1,
  theme: _ = "auto",
  speed: N = 1,
  paused: D = !1,
  color: q,
  dots: U = 1,
  dotSize: V,
  opts: K,
  frame: J,
  onLevel: Y,
  style: H,
  "aria-label": ht,
  ...rt
}) {
  const j = It(null), et = ye(_, j), X = xe(), gt = K ? JSON.stringify(K) : "", lt = !!(t || o || r != null || s === "processing"), Q = It(null);
  Q.current || (Q.current = new Pe());
  const ot = It(null);
  ot.current || (ot.current = new Ts());
  const at = p ? (d == null ? void 0 : d[p]) ?? Ot[p] : null, tt = {
    saturation: Math.min(1, g),
    vivid: Math.max(0, Math.min(1, g - 1)),
    brightness: b,
    hue: A,
    start: v,
    width: E,
    accent: M ? xs[M] : null,
    angle: y,
    spin: m,
    neutral: R,
    size: e
  }, kt = V ?? mt[n in mt ? n : "orbit"].dotSize ?? 1, it = mt[n in mt ? n : "orbit"].lean ?? {}, vt = I ?? mt[n in mt ? n : "orbit"].margin ?? 32, Z = {
    state: s,
    level: r,
    analyser: o,
    sensitivity: c,
    threshold: h,
    attack: i ?? mt[n in mt ? n : "orbit"].attack ?? 0.06,
    release: a,
    idle: f,
    calm: l,
    voiceSpeed: u ?? mt[n in mt ? n : "orbit"].voiceSpeed ?? 1,
    onLevel: Y,
    emotionTint: at,
    colors: tt,
    direction: x,
    bounds: G,
    bend: L === !0 ? Be : typeof L == "number" ? Math.max(0, Math.min(1, L)) : 0,
    // each amount: the prop, else the type's own, else the shared default
    lean: {
      move: k ?? it.move ?? Rt.move,
      pull: C ?? it.pull ?? Rt.pull,
      deform: z ?? it.deform ?? Rt.deform,
      squash: B ?? it.squash ?? Rt.squash,
      lens: w ?? it.lens ?? Rt.lens,
      stretch: T ?? it.stretch ?? Rt.stretch,
      split: F ?? it.split ?? Rt.split,
      blur: P ?? it.blur ?? Rt.blur,
      bounce: S ?? it.bounce ?? Rt.bounce
    }
  }, W = It(Z);
  W.current = Z;
  const ut = x == null ? 0 : Ps(Z.lean, e), [yt, Pt] = Wt([1 / 0, 1 / 0]), xt = Math.min(ut, yt[0]), qt = Math.min(ut, yt[1]), ft = ut ? xt + vt : 0, wt = ut ? qt + vt : 0, Ut = It({ x: 0, y: 0, over: !1 }), $t = Z.bend > 0 && !X;
  Dt(() => {
    const nt = j.current;
    if (!$t || !nt || typeof matchMedia != "function" || !matchMedia("(hover: hover) and (pointer: fine)").matches) return;
    const _t = (bt) => {
      if (bt.pointerType === "touch") return;
      const Kt = nt.getBoundingClientRect(), tn = (e + ft + wt) / (Kt.width || 1);
      Ut.current = { x: (bt.clientX - Kt.left) * tn - ft, y: (bt.clientY - Kt.top) * tn, over: !0 };
    }, Nt = () => {
      Ut.current.over = !1;
    };
    return window.addEventListener("pointermove", _t, { passive: !0 }), document.documentElement.addEventListener("pointerleave", Nt), () => {
      window.removeEventListener("pointermove", _t), document.documentElement.removeEventListener("pointerleave", Nt), Ut.current.over = !1;
    };
  }, [$t, e, ft, wt]);
  const ln = It(null);
  return Dt(() => {
    if (!t) return;
    const nt = ys(t);
    return ln.current = (nt == null ? void 0 : nt.analyser) ?? null, () => {
      ln.current = null, nt == null || nt.release();
    };
  }, [t]), Dt(() => {
    const nt = j.current;
    if (!nt) return;
    const _t = Math.min(2, typeof devicePixelRatio < "u" && devicePixelRatio || 1);
    nt.width = Math.round((e + ft + wt) * _t), nt.height = Math.round(e * _t);
    const Nt = nt.getContext("2d");
    if (!Nt) return;
    const bt = ge(n, e, U, kt), Kt = K ? { ...bt.opts, ...K } : bt.opts, tn = J ?? bt.frame, us = _e(q), Ct = Q.current, fs = ot.current, ds = new _s();
    let Bn = 0, Yt = 0, un = e / 2, fn = e / 2;
    const ps = (ct, st, O) => {
      var Gn;
      Nt.setTransform(_t, 0, 0, _t, ft * _t, 0), Nt.clearRect(-ft, 0, e + ft + wt, e);
      const Ht = D || X ? 0 : ds.step(Bn, O);
      let dt = Cs(tn(e, Ct.t, ct, Kt), ct.pan, e, W.current.lean, [xt, qt], Ht);
      Bn = ((Gn = dt.contact) == null ? void 0 : Gn.press) ?? 0;
      const Tt = W.current.bend;
      if (Tt > 0) {
        const jt = Ut.current, Ln = Qn(dt, e), bs = W.current.state === "idle" || W.current.state === "processing", vs = jt.over && bs && !D && !X ? As(Math.hypot(jt.x - e / 2, jt.y - e / 2) - Ln, Ln) : 0;
        Yt += (vs - Yt) * (1 - Math.exp(-O / 0.14));
        const Dn = Yt < 0.01 ? 1 : 1 - Math.exp(-O / 0.05);
        un += (jt.x - un) * Dn, fn += (jt.y - fn) * Dn, Yt > 2e-3 && (dt = Rs(dt, e, { x: un, y: fn, amount: Yt * Tt }));
      }
      const St = W.current.colors, Et = st.amount, pt = St.accent, Ms = pt ? { r: pt.r + (st.r - pt.r) * Et, g: pt.g + (st.g - pt.g) * Et, b: pt.b + (st.b - pt.b) * Et } : { r: st.r, g: st.g, b: st.b }, gs = {
        ...St,
        accent: Ms,
        saturation: St.saturation * (pt ? 1 : Et),
        angle: St.angle + St.spin * Ct.clock
      };
      ae(Nt, dt, et, us, dt.light || dt.tube ? st : void 0, gs);
    };
    let In = -1 / 0;
    const ms = (ct) => {
      var St, Et;
      if (!ut || ct - In < 500) return;
      In = ct;
      const st = nt.getBoundingClientRect().left + ft, O = (Et = (St = W.current.bounds) == null ? void 0 : St.current) == null ? void 0 : Et.getBoundingClientRect(), Ht = O ? O.left : 0, dt = O ? O.right : document.documentElement.clientWidth, Tt = [
        Math.max(0, Math.floor(st - Ht - vt)),
        Math.max(0, Math.floor(dt - st - e - vt))
      ];
      Pt((pt) => Math.abs(pt[0] - Tt[0]) > 1 || Math.abs(pt[1] - Tt[1]) > 1 ? Tt : pt);
    };
    let nn = 0;
    const Fn = (ct) => {
      var Et;
      ms(ct);
      const st = nn ? Math.min(0.05, (ct - nn) / 1e3) : 1 / 60;
      nn = ct;
      const O = W.current, Ht = O.state === "listening" || O.state === "speaking", dt = ln.current ?? O.analyser ?? null;
      Ht ? dt ? Ct.readAnalyser(dt, O.sensitivity * bt.gain, st) : O.level != null ? Ct.readLevel(typeof O.level == "function" ? O.level() : O.level, O.sensitivity * bt.gain) : Ct.readSilence() : Ct.readSilence();
      const Tt = Ct.step(
        st,
        {
          sensitivity: O.sensitivity,
          threshold: O.threshold,
          attack: O.attack,
          release: O.release,
          idle: O.idle,
          driveGain: bt.driveGain * O.voiceSpeed,
          calm: O.calm,
          rate: bt.speed * N,
          processing: O.state === "processing",
          direction: typeof O.direction == "function" ? O.direction() : O.direction ?? 0
        },
        X
      );
      (Et = O.onLevel) == null || Et.call(O, Tt.level);
      const St = fs.step(st, O.emotionTint, Ct.clock, e, D || X);
      ps(Tt, St, st);
    };
    if (Fn(performance.now()), D || X && !lt) return;
    let dn = 0, sn = !1, kn = 0;
    const Nn = (ct) => {
      sn && (dn = requestAnimationFrame(Nn), !(ct - kn < Ie) && (kn = ct, Fn(ct)));
    }, pn = () => {
      sn || (sn = !0, nn = 0, dn = requestAnimationFrame(Nn));
    }, mn = () => {
      sn = !1, cancelAnimationFrame(dn);
    };
    let Mn = !0;
    const zt = typeof IntersectionObserver < "u" ? new IntersectionObserver(([ct]) => {
      Mn = ct.isIntersecting, Mn && document.visibilityState !== "hidden" ? pn() : mn();
    }) : null;
    zt == null || zt.observe(nt);
    const zn = () => {
      document.visibilityState === "hidden" ? mn() : Mn && pn();
    };
    return document.addEventListener("visibilitychange", zn), zt || pn(), () => {
      mn(), zt == null || zt.disconnect(), document.removeEventListener("visibilitychange", zn);
    };
  }, [
    n,
    e,
    ut,
    xt,
    qt,
    ft,
    wt,
    vt,
    et,
    N,
    D,
    X,
    lt,
    q,
    U,
    kt,
    gt,
    J,
    D || X ? p : null,
    D || X ? `${g}|${M}|${y}|${m}|${R}|${b}|${A}|${v}|${E}` : null
  ]), /* @__PURE__ */ jn(
    "canvas",
    {
      ref: j,
      role: "img",
      "aria-label": ht ?? Ce[s],
      style: { width: e + ft + wt, height: e, display: "block", marginLeft: -ft, marginRight: -wt, ...H },
      ...rt
    }
  );
}
const ke = {
  echoCancellation: !1,
  noiseSuppression: !1,
  autoGainControl: !1
};
function cn() {
  return typeof navigator < "u" && typeof navigator.mediaDevices < "u" && typeof navigator.mediaDevices.getUserMedia == "function";
}
function Oe(n = {}) {
  const { constraints: s, autoStart: e = !1 } = n, [t, o] = Wt(null), [r, c] = Wt(() => cn() ? "idle" : "unsupported"), [h, i] = Wt(null), a = It(null), f = It(s);
  f.current = s;
  const l = On(() => {
    const p = a.current;
    a.current = null, p && p.getTracks().forEach((d) => d.stop()), o(null), c(cn() ? "idle" : "unsupported");
  }, []), u = On(async () => {
    if (!cn())
      return c("unsupported"), null;
    if (a.current) return a.current;
    Jn(), c("requesting"), i(null);
    try {
      const p = await navigator.mediaDevices.getUserMedia({
        audio: { ...ke, ...f.current ?? {} }
      });
      a.current = p, o(p), c("live");
      const d = () => {
        a.current === p && (a.current = null, o(null), c("idle"));
      };
      return p.getAudioTracks().forEach((g) => g.addEventListener("ended", d)), p;
    } catch (p) {
      const d = p instanceof Error ? p : new Error(String(p));
      return i(d), c(d.name === "NotAllowedError" || d.name === "SecurityError" ? "denied" : "error"), null;
    }
  }, []);
  return Dt(() => {
    e && u();
  }, [e]), Dt(
    () => () => {
      const p = a.current;
      a.current = null, p && p.getTracks().forEach((d) => d.stop());
    },
    []
  ), { stream: t, state: r, error: h, supported: cn(), start: u, stop: l };
}
const Ne = { ring: "aura", mono: "aura-mono" };
function qe({ type: n = "ring", ...s }) {
  return /* @__PURE__ */ jn(Fe, { ...s, type: Ne[n] });
}
export {
  xs as ACCENT_COLORS,
  Ot as EMOTION_COLORS,
  mt as PRESETS,
  At as SPECTRUM_N,
  De as VOICE_ORB_TYPES,
  Pe as VoiceFollower,
  Fe as VoiceOrb,
  qe as VoiceRing,
  ys as acquireAnalyser,
  Jn as getAudioContext,
  Le as isAudioSupported,
  ge as resolvePreset,
  Oe as useMicrophone
};
