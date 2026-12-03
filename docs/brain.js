/* Particle brain: an original canvas animation for the Human vs AI Text Classifier.
   Front-to-back colour follows the three experts (short = mint, long = gold, very long = coral).
   Brain.mount(canvas, opts) returns { setMode('idle' | 'think' | 'human' | 'ai') }. */
(function () {
  'use strict';
  const TAU = Math.PI * 2;
  const STOPS = [[123, 224, 195], [247, 198, 107], [255, 138, 107]];
  const TINTS = { human: [166, 240, 162], ai: [205, 190, 255] };
  const BUCKETS = 24;

  function mulberry(a) {
    return function () {
      a |= 0; a = a + 0x6D2B79F5 | 0;
      let t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }
  const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
  const ease = t => 1 - Math.pow(1 - t, 3);
  function gradient(t) {
    t = clamp(t, 0, 1);
    const i = t < .5 ? 0 : 1, k = t < .5 ? t * 2 : (t - .5) * 2, a = STOPS[i], b = STOPS[i + 1];
    return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
  }

  /* Point cloud: two folded hemispheres, a striated cerebellum, a brainstem and a faint interior. */
  function build(n, rand) {
    const P = [];
    const dir = () => { const u = rand() * 2 - 1, a = rand() * TAU, r = Math.sqrt(1 - u * u); return [r * Math.cos(a), u, r * Math.sin(a)]; };
    const fold = (x, y, z) => 0.06 * Math.sin(10 * x + 4 * Math.sin(6 * z)) * Math.cos(8 * y + 3 * Math.sin(5 * x)) + 0.035 * Math.sin(15 * z + 5 * y + 2 * x);
    const hemi = (s, d, shrink) => {
      const [dx, dy, dz] = d;
      let x = dx * (dx * s < 0 ? 0.34 : 0.42), y = dy * 0.62, z = dz * 0.98;
      const k = (1 + fold(dx, dy, dz)) * shrink;
      x *= k; y *= k; z *= k;
      if (y < -0.26) y = -0.26 + (y + 0.26) * 0.45;
      y *= 1 - 0.14 * Math.max(0, dz);
      return [x + s * 0.41, y + 0.16, z];
    };
    const nh = Math.round(n * 0.33);
    for (const s of [-1, 1]) for (let i = 0; i < nh; i++) P.push([...hemi(s, dir(), 1), 0]);
    for (let i = 0; i < Math.round(n * 0.12); i++) P.push([...hemi(rand() < .5 ? -1 : 1, dir(), Math.cbrt(rand()) * 0.88), 1]);
    for (let i = 0; i < Math.round(n * 0.13); i++) {
      const d = dir(); if (d[1] > 0.35) { i--; continue; }
      P.push([d[0] * 0.6, -0.3 + d[1] * 0.24 + 0.016 * Math.sin(70 * d[1]), -0.56 + d[2] * 0.34, 2]);
    }
    for (let i = 0; i < Math.round(n * 0.06); i++) {
      const t = rand(), a = rand() * TAU, r = 0.13 * (1 - 0.3 * t);
      P.push([r * Math.cos(a), -0.2 - 0.6 * t, -0.24 - 0.12 * t + r * Math.sin(a), 3]);
    }
    return P;
  }

  function links(P, maxD, per) {
    const map = new Map(), key = (i, j, k) => (i * 73856093) ^ (j * 19349663) ^ (k * 83492791), cell = p => p.map(v => Math.floor(v / maxD));
    P.forEach((p, idx) => {
      if (p[3] === 1 || p[3] === 3) return;
      const [i, j, k] = cell(p), kk = key(i, j, k);
      (map.get(kk) || map.set(kk, []).get(kk)).push(idx);
    });
    const out = [], m2 = maxD * maxD;
    P.forEach((p, idx) => {
      if (p[3] === 1 || p[3] === 3) return;
      const [i, j, k] = cell(p); let c = 0;
      for (let a = -1; a <= 1 && c < per; a++) for (let b = -1; b <= 1 && c < per; b++) for (let d = -1; d <= 1 && c < per; d++) {
        const list = map.get(key(i + a, j + b, k + d)); if (!list) continue;
        for (const q of list) {
          if (q <= idx) continue;
          const o = P[q], dx = o[0] - p[0], dy = o[1] - p[1], dz = o[2] - p[2];
          if (dx * dx + dy * dy + dz * dz < m2) { out.push(idx, q); if (++c >= per) break; }
        }
      }
    });
    return Uint32Array.from(out);
  }

  function mount(canvas, opts = {}) {
    if (!canvas || !canvas.getContext) return { setMode() {} };
    const ctx = canvas.getContext('2d');
    const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const host = canvas.parentElement;
    const small = (host.clientWidth || 600) < 520;
    const P = build(opts.count || (small ? 1300 : 2300), mulberry(opts.seed || 7)), N = P.length;
    const L = links(P, small ? 0.14 : 0.115, 2), NL = L.length / 2;
    const rand = mulberry(11);
    const X = new Float32Array(N), Y = new Float32Array(N), Z = new Float32Array(N), T = new Float32Array(N), K = new Uint8Array(N);
    const SX = new Float32Array(N), SY = new Float32Array(N), SZ = new Float32Array(N), D = new Float32Array(N), PH = new Float32Array(N);
    const px = new Float32Array(N), py = new Float32Array(N), pa = new Float32Array(N), pf = new Float32Array(N);
    P.forEach((p, i) => {
      X[i] = p[0]; Y[i] = p[1]; Z[i] = p[2]; K[i] = p[3]; T[i] = (0.98 - p[2]) / 1.96;
      const u = rand() * 2 - 1, a = rand() * TAU, r = Math.sqrt(1 - u * u), R = 2.2 + rand() * 2;
      SX[i] = r * Math.cos(a) * R; SY[i] = u * R; SZ[i] = r * Math.sin(a) * R;
      D[i] = 0.1 + 0.7 * T[i] + 0.35 * rand(); PH[i] = rand() * TAU;
    });

    let W = 0, H = 0, dpr = 1;
    let time = reduced ? 99 : 0, last = 0, rot = 0.55, speed = 0.16, speedT = 0.16, jit = 0.004, jitT = 0.004;
    let mix = 0, mixT = 0, tint = TINTS.ai, sparkRate = 8, sparkAcc = 0, mode = 'idle';
    let mx = 0, my = 0, tmx = 0, tmy = 0, ptrX = -1e4, ptrY = -1e4, inside = false;
    let colors = [], lastMix = -1, lastTint = null, raf = null, visible = true;
    const sparks = [];

    function palette() {
      if (Math.abs(mix - lastMix) < 0.01 && tint === lastTint) return;
      lastMix = mix; lastTint = tint; colors = [];
      for (let b = 0; b < BUCKETS; b++) {
        const c = gradient(b / (BUCKETS - 1));
        colors.push(`rgb(${c.map((v, k) => Math.round(v + (tint[k] - v) * mix)).join(',')})`);
      }
    }
    function resize() {
      const r = canvas.getBoundingClientRect();
      dpr = Math.min(2, window.devicePixelRatio || 1);
      W = Math.max(1, r.width); H = Math.max(1, r.height);
      canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
      if (reduced) draw(0);
    }

    function draw(dt) {
      time += dt;
      const k = Math.min(1, dt * 3);
      speed += (speedT - speed) * k; jit += (jitT - jit) * k; mix += (mixT - mix) * Math.min(1, dt * 2.2);
      if (!reduced) rot += dt * speed;
      mx += (tmx - mx) * Math.min(1, dt * 2.5); my += (tmy - my) * Math.min(1, dt * 2.5);
      palette();
      const ry = rot + mx * 0.55, rx = 0.2 + my * 0.22;
      const cy = Math.cos(ry), sy = Math.sin(ry), cx = Math.cos(rx), sx = Math.sin(rx);
      const scale = Math.min(W, H) * (opts.size || 0.36) * (1 + 0.012 * Math.sin(time * 1.4));
      const ox = W * (opts.cx || 0.5), oy = H * (opts.cy || 0.5), RR = 95, RR2 = RR * RR;
      for (let i = 0; i < N; i++) {
        const p = reduced ? 1 : ease(clamp((time - D[i]) / 1.5, 0, 1));
        let x = SX[i] + (X[i] - SX[i]) * p, y = SY[i] + (Y[i] - SY[i]) * p, z = SZ[i] + (Z[i] - SZ[i]) * p;
        if (jit > 0.0005) { x += jit * Math.sin(time * 3 + PH[i]); y += jit * Math.cos(time * 2.6 + PH[i] * 1.3); }
        const x1 = x * cy - z * sy, z1 = x * sy + z * cy, y1 = y * cx - z1 * sx, z2 = y * sx + z1 * cx;
        const f = 3.4 / (3.4 + z2);
        let qx = ox + x1 * f * scale, qy = oy - y1 * f * scale;
        if (inside) {
          const dx = qx - ptrX, dy = qy - ptrY, d2 = dx * dx + dy * dy;
          if (d2 < RR2 && d2 > 0.01) { const d = Math.sqrt(d2), push = (1 - d / RR) ** 2 * 22; qx += dx / d * push; qy += dy / d * push; }
        }
        px[i] = qx; py[i] = qy; pf[i] = f;
        pa[i] = clamp(0.95 - (z2 + 1) * 0.38, 0.1, 1) * (K[i] === 1 ? 0.35 : 1);
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      ctx.globalCompositeOperation = 'lighter';

      const linkFade = reduced ? 1 : clamp((time - 1.1) / 1.2, 0, 1);
      if (linkFade > 0) {
        ctx.lineWidth = 0.6;
        for (let band = 0; band < 3; band++) {
          ctx.beginPath();
          for (let l = 0; l < NL; l++) {
            const a = L[2 * l], b = L[2 * l + 1], al = (pa[a] + pa[b]) / 2;
            if ((al > 0.66 ? 2 : al > 0.38 ? 1 : 0) !== band) continue;
            ctx.moveTo(px[a], py[a]); ctx.lineTo(px[b], py[b]);
          }
          ctx.strokeStyle = `rgba(215,250,240,${(0.04 + band * 0.05) * linkFade})`;
          ctx.stroke();
        }
      }

      for (let i = 0; i < N; i++) {
        const s = (K[i] === 1 ? 1 : 1.55) * pf[i];
        ctx.globalAlpha = pa[i];
        ctx.fillStyle = colors[Math.round(T[i] * (BUCKETS - 1))];
        ctx.fillRect(px[i] - s / 2, py[i] - s / 2, s, s);
      }

      if (!reduced && linkFade > 0.5 && NL) {
        sparkAcc += sparkRate * dt;
        while (sparkAcc >= 1 && sparks.length < 160) { sparkAcc--; sparks.push({ l: (rand() * NL) | 0, t: 0, v: 1.2 + rand() * 1.8, hops: 2 + (rand() * 4 | 0) }); }
        const glow = mix > 0.2 ? `rgb(${tint.join(',')})` : '#ffffff';
        ctx.fillStyle = glow;
        for (let j = sparks.length - 1; j >= 0; j--) {
          const sp = sparks[j]; sp.t += dt * sp.v;
          if (sp.t >= 1) {
            if (--sp.hops <= 0) { sparks.splice(j, 1); continue; }
            sp.t = 0; sp.l = (sp.l + 1 + (rand() * 3 | 0)) % NL;
          }
          const a = L[2 * sp.l], b = L[2 * sp.l + 1];
          const x = px[a] + (px[b] - px[a]) * sp.t, y = py[a] + (py[b] - py[a]) * sp.t, al = (pa[a] + pa[b]) / 2;
          ctx.globalAlpha = al * 0.18; ctx.beginPath(); ctx.arc(x, y, 5, 0, TAU); ctx.fill();
          ctx.globalAlpha = al * 0.95; ctx.beginPath(); ctx.arc(x, y, 1.6, 0, TAU); ctx.fill();
        }
      }
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = 'source-over';
    }

    function loop(now) {
      if (!visible || document.hidden) { raf = null; return; }
      const dt = last ? Math.min(0.05, (now - last) / 1000) : 0.016; last = now;
      draw(dt);
      raf = requestAnimationFrame(loop);
    }
    function start() { if (!reduced && !raf && visible && !document.hidden) { last = 0; raf = requestAnimationFrame(loop); } }

    new ResizeObserver(resize).observe(canvas);
    resize();
    new IntersectionObserver(es => { visible = es[0].isIntersecting; start(); }).observe(canvas);
    document.addEventListener('visibilitychange', start);
    addEventListener('pointermove', e => {
      const r = canvas.getBoundingClientRect();
      ptrX = e.clientX - r.left; ptrY = e.clientY - r.top;
      inside = ptrX >= 0 && ptrY >= 0 && ptrX <= r.width && ptrY <= r.height;
      tmx = clamp((e.clientX - r.left - r.width / 2) / (innerWidth / 2), -1, 1);
      tmy = clamp((e.clientY - r.top - r.height / 2) / (innerHeight / 2), -1, 1);
    }, { passive: true });
    document.addEventListener('pointerleave', () => { inside = false; tmx = tmy = 0; });
    start();

    return {
      setMode(m) {
        mode = m; host.dataset.mode = m;
        if (m === 'think') { speedT = 1.1; jitT = 0.016; sparkRate = 70; mixT = 0; }
        else if (m === 'human' || m === 'ai') { speedT = 0.2; jitT = 0.004; sparkRate = 14; tint = TINTS[m]; mixT = 0.5; }
        else { speedT = 0.16; jitT = 0.004; sparkRate = 8; mixT = 0; }
        if (reduced) { mix = mixT; draw(0); }
      },
      get mode() { return mode; }
    };
  }

  window.Brain = { mount };
})();
