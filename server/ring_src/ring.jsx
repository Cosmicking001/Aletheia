// The moving parts of Aletheia's finish, built once into server/assets/ring.js so that nothing is fetched from the internet:
//   npm install && npm run build
// ring(el, opts)   the voice ring around the emblem while a plate solve runs (voice-ring, MIT, Jakub Antalik)
// metal(button)    a slow silver rim on a toolbar button that gives way under the mouse or a finger (metal-fx, MIT, Jakub Antalik)
import { useRef } from 'react';
import { createRoot } from 'react-dom/client';
import { VoiceRing } from './voice-ring.js';
import { MetalFx, useMetalBend, isMetalFxSupported, PRESETS, BEND_DEFAULTS, setGlowConfig } from 'metal-fx';

PRESETS.silver.modes.dark.speed = .38;                       // the metal flows slowly
setGlowConfig({ relocFadeMs: 1400, relocFadeOutMs: 2000, minDwellMs: 3600, haloOpMul: .7 });
const NIGHT = [[0, 170, 52, 46], [.35, 120, 28, 26], [.7, 150, 40, 36], [1, 170, 52, 46]];
const SHAPE = { deform: .62, zoom: .07, lean: .55 };          // bends gently, so it never cuts across the emblem

export function ring(el, { level, night, size = 290 }) {
  window.__ringStops = night ? NIGHT : null;
  const r = createRoot(el), opts = night ? { ...SHAPE, brightness: .42, halo: .2, highlight: 0, fringe: 0, core: .5 } : { ...SHAPE, brightness: .84 };
  r.render(<VoiceRing size={size} state="speaking" level={level} sensitivity={.95} theme="dark" speed={.9} opts={opts} aria-label="Solving" />);
  return () => r.unmount();
}

const bend = () => ({ ...BEND_DEFAULTS, enabled: true, applyTo: 'ring', strength: 1.15, reach: 16, blob: 15, liquidBlob: 13, maxDisp: 3.2, press: 2.4, liquid: 2.2,
  liquidReach: 9, fadeInMs: 220, fadeOutMs: 900, stiffness: 110, damping: 9 });
function Rim({ circle, w, h, grab }) {
  const el = useRef(null); useMetalBend(el, bend);
  return <MetalFx ref={(n) => { el.current = n; grab.root = n; }} variant={circle ? 'circle' : 'button'} preset="silver" theme="dark" ringCssPx={1.9} borderRadius={h / 2}
    style={{ position: 'absolute', inset: 0, borderRadius: h / 2, background: 'linear-gradient(180deg,#34373b,#1b1d1f 55%,#26282b)' }}><span style={{ width: w, height: h, borderRadius: h / 2 }} /></MetalFx>;
}
export function metal(button, circle) {
  if (!isMetalFxSupported()) return null;
  const host = document.createElement('span'), grab = {}; host.className = 'ws-metal'; host.setAttribute('aria-hidden', 'true'); button.appendChild(host);
  const r = createRoot(host), draw = () => r.render(<Rim circle={circle} w={button.clientWidth} h={button.clientHeight} grab={grab} />); draw();
  const ro = new ResizeObserver(draw); ro.observe(button);
  return { host, press() { grab.root && grab.root.dispatchEvent(new PointerEvent('pointerdown')); }, stop() { ro.disconnect(); r.unmount(); host.remove(); } };
}
