// Small math helpers shared by the renderer and the mechanism scenes.
export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const lerp = (a, b, t) => a + (b - a) * t;
export const ss = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
export const seg = (x, a, b) => clamp((x - a) / (b - a));
export function rng(seed) { let s = seed >>> 0; return () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

export const add3 = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
export const mix3 = (a, b, u) => [lerp(a[0], b[0], u), lerp(a[1], b[1], u), lerp(a[2], b[2], u)];
export const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm3 = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
export const dist3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

export function quatRandom(r) { const u1 = r(), u2 = r(), u3 = r();
  return [Math.sqrt(1 - u1) * Math.sin(2 * Math.PI * u2), Math.sqrt(1 - u1) * Math.cos(2 * Math.PI * u2), Math.sqrt(u1) * Math.sin(2 * Math.PI * u3), Math.sqrt(u1) * Math.cos(2 * Math.PI * u3)]; }
export function qmul(a, b) { return [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]]; }
export function qaxis(ax, ang) { const s = Math.sin(ang / 2); return [ax[0] * s, ax[1] * s, ax[2] * s, Math.cos(ang / 2)]; }
export function qrot(q, v) { const [x, y, z, w] = q; const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx]; }
// shortest rotation taking unit vector u onto unit vector v
export function qFromTo(u, v) {
  const d = dot3(u, v);
  if (d < -0.9999) { const p = norm3(cross3(Math.abs(u[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0], u)); return [p[0], p[1], p[2], 0]; }
  const c = cross3(u, v), q = [c[0], c[1], c[2], 1 + d], l = Math.hypot(...q);
  return q.map((x) => x / l);
}
// smooth pseudo-Brownian wobble (deterministic in t)
export const wob = (ph, t) => [Math.sin(t * 1.3 + ph) + 0.6 * Math.sin(t * 2.9 + ph * 2.1), Math.sin(t * 1.1 + ph * 1.7) + 0.6 * Math.sin(t * 3.3 + ph * 0.6), Math.sin(t * 1.5 + ph * 2.6) + 0.6 * Math.sin(t * 2.3 + ph * 1.3)];
// a→b with easing and a wobble that vanishes at both ends
export const travel = (a, b, u, t, ph, amp) => { u = clamp(u); const e = u * u * (3 - 2 * u), k = amp * Math.sin(Math.PI * u), w = wob(ph, t);
  return [lerp(a[0], b[0], e) + w[0] * k, lerp(a[1], b[1], e) + w[1] * k, lerp(a[2], b[2], e) + w[2] * k]; };
export const tumble = (ph, t) => qmul(qaxis([0, 0, 1], t * 0.7 + ph), qaxis([1, 0, 0], 0.6 * Math.sin(t * 1.1 + ph * 2)));
