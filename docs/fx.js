/* fx.js — cinematic enhancement layer:
   hero WebGL football + full-page atmosphere, scroll progress ball,
   velocity skew, ghost section numbers, letter-split titles, and
   staggered per-section reveals. Purely decorative: every hidden state
   in CSS is gated on html.fx:not(.show-all), so if this file fails, a
   JS error fires anywhere, or the user prefers reduced motion, the page
   renders exactly as the baseline. */
(() => {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const shot = document.documentElement.classList.contains("shot-mode");
  if (reduced || shot) return;
  const html = document.documentElement;
  html.classList.add("fx");

  /* ── 3D card tilt ────────────────────────────────────── */
  if (matchMedia("(pointer: fine)").matches) {
    document.querySelectorAll(".podium-card, .horse").forEach((el) => {
      el.classList.add("tilt");
      el.addEventListener("pointerenter", () => el.classList.add("tilt-live"));
      el.addEventListener("pointermove", (e) => {
        const r = el.getBoundingClientRect();
        const x = (e.clientX - r.left) / r.width - 0.5;
        const y = (e.clientY - r.top) / r.height - 0.5;
        el.style.setProperty("--rx", (-y * 9).toFixed(2) + "deg");
        el.style.setProperty("--ry", (x * 11).toFixed(2) + "deg");
        el.style.setProperty("--gx", ((x + 0.5) * 100).toFixed(1) + "%");
        el.style.setProperty("--gy", ((y + 0.5) * 100).toFixed(1) + "%");
      });
      el.addEventListener("pointerleave", () => {
        el.style.setProperty("--rx", "0deg");
        el.style.setProperty("--ry", "0deg");
      });
    });
  }

  /* ── letter-split section titles ─────────────────────── */
  document.querySelectorAll(".sec-head h2").forEach((h2) => {
    const txt = h2.textContent;
    h2.setAttribute("aria-label", txt);
    h2.innerHTML = [...txt].map((c, i) =>
      c === " " ? " " :
      `<span class="ch" aria-hidden="true" style="--fd:${(i * 0.035).toFixed(3)}s">${c}</span>`
    ).join("");
  });

  /* ── stagger delays for grouped reveals ──────────────── */
  document.querySelectorAll("#win-bars .bar-row").forEach((r, i) =>
    r.style.setProperty("--fd", (i * 0.06).toFixed(2) + "s"));
  document.querySelectorAll("#heatmap tr").forEach((tr, ri) =>
    [...tr.children].forEach((td, ci) =>
      td.style.setProperty("--fd", ((ri + ci) * 0.05).toFixed(2) + "s")));

  /* containers that reveal their children with the stagger above */
  const inIO = new IntersectionObserver((es) => es.forEach((e) => {
    if (!e.isIntersecting) return;
    e.target.classList.add("in");
    inIO.unobserve(e.target);
  }), { threshold: 0.12 });
  const inPending = [
    document.getElementById("win-bars"),
    document.getElementById("heatmap"),
    ...document.querySelectorAll(".divider"),
  ].filter(Boolean);
  inPending.forEach((el) => inIO.observe(el));

  /* failsafe sweep: anything on screen that the observer missed */
  const sweep = setInterval(() => {
    for (let i = inPending.length - 1; i >= 0; i--) {
      const el = inPending[i];
      if (el.classList.contains("in")) { inPending.splice(i, 1); continue; }
      const r = el.getBoundingClientRect();
      if (r.top < innerHeight - 30 && r.bottom > 0) {
        el.classList.add("in");
        inPending.splice(i, 1);
      }
    }
    if (!inPending.length) clearInterval(sweep);
  }, 900);

  /* ── count-up numbers (bar values, simulation count) ─── */
  function runCount(el) {
    const raw = el.textContent;
    let end, fmt;
    if (/^\d+(\.\d+)?%$/.test(raw)) {
      end = parseFloat(raw);
      fmt = (v) => v.toFixed(1) + "%";
    } else if (/^[\d,]+$/.test(raw)) {
      end = parseInt(raw.replace(/,/g, ""), 10);
      fmt = (v) => Math.round(v).toLocaleString("en-US");
    } else return;
    const t0 = performance.now(), dur = 1300;
    (function step(now) {
      const k = Math.min((now - t0) / dur, 1);
      el.textContent = fmt(end * (1 - Math.pow(1 - k, 3)));
      if (k < 1) requestAnimationFrame(step);
    })(t0);
  }
  const numIO = new IntersectionObserver((es) => es.forEach((e) => {
    if (!e.isIntersecting) return;
    runCount(e.target);
    numIO.unobserve(e.target);
  }), { threshold: 0.5 });
  document.querySelectorAll("#win-bars .val").forEach((el) => numIO.observe(el));
  document.querySelectorAll("#model-stats .v").forEach((el) => {
    if (/^[\d,]+$/.test(el.textContent)) numIO.observe(el);
  });

  /* ── scroll progress bar with rolling ball ───────────── */
  const prog = document.createElement("div");
  prog.id = "fx-progress";
  prog.innerHTML = `<i>⚽</i>`;
  document.body.appendChild(prog);
  const progBall = prog.firstElementChild;

  /* ── ghost section numbers ───────────────────────────── */
  const ghosts = [];
  document.querySelectorAll("main section").forEach((s, i) => {
    const n = s.querySelector(".sec-num");
    if (!n) return;
    const g = document.createElement("div");
    g.className = "ghost-num" + (i % 2 ? " left" : "");
    g.textContent = n.textContent.trim();
    s.appendChild(g);
    ghosts.push([g, s]);
  });

  /* ── unified scroll loop: progress, velocity skew, ghosts ── */
  const mainEl = document.querySelector("main");
  let lastY = scrollY, skew = 0;
  (function frame() {
    requestAnimationFrame(frame);
    if (document.hidden) return;
    const max = html.scrollHeight - innerHeight;
    prog.style.width = (max > 0 ? (scrollY / max) * 100 : 0).toFixed(3) + "%";
    progBall.style.transform =
      `translate(50%, -38%) rotate(${(scrollY * 0.5).toFixed(1)}deg)`;

    const v = scrollY - lastY;
    lastY = scrollY;
    skew += (Math.max(-2.4, Math.min(2.4, v * 0.045)) - skew) * 0.09;
    mainEl.style.transform =
      Math.abs(skew) > 0.02 ? `skewY(${skew.toFixed(3)}deg)` : "";

    for (const [g, s] of ghosts) {
      const r = s.getBoundingClientRect();
      const off = (r.top + r.height / 2 - innerHeight / 2) * 0.18;
      g.style.transform = `translateY(${off.toFixed(1)}px)`;
    }
  })();

  /* ═══ WebGL layers (need Three.js + a real screen) ═════ */
  if (typeof THREE === "undefined" || innerWidth < 720) return;

  let sprite = null;
  function spriteTexture() {
    if (sprite) return sprite;
    const c = document.createElement("canvas");
    c.width = c.height = 64;
    const g = c.getContext("2d");
    const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    grad.addColorStop(0, "rgba(255,255,255,1)");
    grad.addColorStop(0.35, "rgba(255,255,255,.55)");
    grad.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = grad;
    g.fillRect(0, 0, 64, 64);
    return (sprite = new THREE.CanvasTexture(c));
  }

  function particleLayer(scene, n, color, size, opacity, sx, sy, sz) {
    const pos = new Float32Array(n * 3);
    const vel = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      pos[i * 3] = (Math.random() - 0.5) * sx;
      pos[i * 3 + 1] = (Math.random() - 0.5) * sy;
      pos[i * 3 + 2] = (Math.random() - 0.5) * sz;
      vel[i] = 0.08 + Math.random() * 0.22;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const mat = new THREE.PointsMaterial({
      color, size, transparent: true, opacity, map: spriteTexture(),
      depthWrite: false, blending: THREE.AdditiveBlending, sizeAttenuation: true,
    });
    const points = new THREE.Points(geo, mat);
    scene.add(points);
    return { points, vel, base: opacity, phase: Math.random() * Math.PI * 2, wrap: sy / 2 };
  }

  function driftLayers(layers, dt, t) {
    layers.forEach((l) => {
      const p = l.points.geometry.attributes.position;
      for (let i = 0; i < l.vel.length; i++) {
        let y = p.getY(i) + l.vel[i] * dt;
        if (y > l.wrap) y = -l.wrap;
        p.setY(i, y);
      }
      p.needsUpdate = true;
      l.points.material.opacity = l.base * (0.7 + 0.3 * Math.sin(t * 1.3 + l.phase));
    });
  }

  /* ── hero scene: the 3D football ─────────────────────── */
  (function heroScene() {
    const canvasEl = document.getElementById("fx-canvas");
    if (!canvasEl) return;
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ canvas: canvasEl, alpha: true, antialias: true });
    } catch (e) { return; }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 60);
    camera.position.z = 7;

    scene.add(new THREE.AmbientLight(0x2a4636, 1.1));
    const flood = new THREE.DirectionalLight(0xfff6dd, 1.5);
    flood.position.set(3, 6, 4);
    scene.add(flood);
    const underglow = new THREE.PointLight(0x3ddc84, 0.7, 14);
    underglow.position.set(-3, -2, 3);
    scene.add(underglow);

    /* classic 12-patch football: patches sit on icosahedron vertices */
    function ballTexture() {
      const W = 1024, H = 512;
      const cv = document.createElement("canvas");
      cv.width = W; cv.height = H;
      const ctx = cv.getContext("2d");
      const img = ctx.createImageData(W, H);
      const phi = (1 + Math.sqrt(5)) / 2;
      const centers = [
        [0, 1, phi], [0, 1, -phi], [0, -1, phi], [0, -1, -phi],
        [1, phi, 0], [1, -phi, 0], [-1, phi, 0], [-1, -phi, 0],
        [phi, 0, 1], [-phi, 0, 1], [phi, 0, -1], [-phi, 0, -1],
      ].map((v) => {
        const n = Math.hypot(v[0], v[1], v[2]);
        return [v[0] / n, v[1] / n, v[2] / n];
      });
      const leather = [244, 247, 243], patch = [10, 22, 16];
      for (let y = 0; y < H; y++) {
        const lat = ((y + 0.5) / H) * Math.PI;
        const sp = Math.sin(lat), cp = Math.cos(lat);
        for (let x = 0; x < W; x++) {
          const lon = ((x + 0.5) / W) * 2 * Math.PI;
          const dx = sp * Math.cos(lon), dy = cp, dz = sp * Math.sin(lon);
          let best = -1;
          for (let c = 0; c < 12; c++) {
            const d = dx * centers[c][0] + dy * centers[c][1] + dz * centers[c][2];
            if (d > best) best = d;
          }
          const ang = Math.acos(Math.min(1, best));
          let t;
          if (ang < 0.27) t = 1;
          else if (ang < 0.33) t = 1 - (ang - 0.27) / 0.06;
          else t = 0;
          const i = (y * W + x) * 4;
          img.data[i] = leather[0] + (patch[0] - leather[0]) * t;
          img.data[i + 1] = leather[1] + (patch[1] - leather[1]) * t;
          img.data[i + 2] = leather[2] + (patch[2] - leather[2]) * t;
          img.data[i + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
      const tex = new THREE.CanvasTexture(cv);
      tex.anisotropy = 4;
      return tex;
    }

    const ball = new THREE.Group();
    const sphere = new THREE.Mesh(
      new THREE.SphereGeometry(1.12, 64, 48),
      new THREE.MeshStandardMaterial({ map: ballTexture(), roughness: 0.32, metalness: 0.06 })
    );
    ball.add(sphere);

    const cage = new THREE.LineSegments(
      new THREE.WireframeGeometry(new THREE.IcosahedronGeometry(1.34, 1)),
      new THREE.LineBasicMaterial({
        color: 0x3ddc84, transparent: true, opacity: 0.14,
        blending: THREE.AdditiveBlending,
      })
    );
    ball.add(cage);

    function orbitRing(radius, color, opacity) {
      return new THREE.Mesh(
        new THREE.TorusGeometry(radius, 0.012, 8, 140),
        new THREE.MeshBasicMaterial({
          color, transparent: true, opacity,
          blending: THREE.AdditiveBlending,
        })
      );
    }
    const ringGold = orbitRing(1.85, 0xf5c542, 0.3);
    ringGold.rotation.x = 1.25;
    const ringGreen = orbitRing(2.1, 0x3ddc84, 0.16);
    ringGreen.rotation.x = 1.45;
    ringGreen.rotation.y = 0.5;
    ball.add(ringGold, ringGreen);
    scene.add(ball);

    const layers = [
      particleLayer(scene, 120, 0x9be8bb, 0.1, 0.9, 14, 8.4, 5),
      particleLayer(scene, 80, 0xf5c542, 0.13, 0.7, 14, 8.4, 5),
      particleLayer(scene, 50, 0xffffff, 0.2, 0.5, 14, 8.4, 5),
    ];

    const hero = document.querySelector(".hero");
    function resize() {
      const w = hero.clientWidth, h = hero.clientHeight;
      if (!w || !h) return;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      const halfW = Math.tan((camera.fov / 2) * (Math.PI / 180)) * camera.position.z * camera.aspect;
      ball.position.x = Math.min(halfW * 0.58, 4.2);
      ball.scale.setScalar(camera.aspect < 1.2 ? 0.72 : 1);
    }
    resize();
    new ResizeObserver(resize).observe(hero);

    let tx = 0, ty = 0;
    addEventListener("pointermove", (e) => {
      tx = e.clientX / innerWidth - 0.5;
      ty = e.clientY / innerHeight - 0.5;
    }, { passive: true });

    let onScreen = true, raf = 0;
    new IntersectionObserver(([e]) => {
      onScreen = e.isIntersecting;
      if (onScreen && !raf) raf = requestAnimationFrame(tick);
    }).observe(hero);
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && onScreen && !raf) raf = requestAnimationFrame(tick);
    });

    const clock = new THREE.Clock();
    function tick() {
      raf = 0;
      if (!onScreen || document.hidden) return;
      const dt = Math.min(clock.getDelta(), 0.05);
      const t = clock.elapsedTime;

      ball.rotation.y += dt * 0.28;
      sphere.rotation.x = scrollY * 0.0019; // the ball rolls as you scroll
      cage.rotation.x = -t * 0.07;
      ringGold.rotation.z += dt * 0.2;
      ringGreen.rotation.z -= dt * 0.14;
      ball.position.y = 0.35 + Math.sin(t * 0.7) * 0.1 - scrollY * 0.0012;
      ball.rotation.x += (ty * 0.35 - ball.rotation.x) * 0.04;
      ball.rotation.z += (-tx * 0.2 - ball.rotation.z) * 0.04;

      driftLayers(layers, dt, t);
      renderer.render(scene, camera);
      raf = requestAnimationFrame(tick);
    }
    raf = requestAnimationFrame(tick);
  })();

  /* ── full-page atmosphere behind every section ───────── */
  (function pageDust() {
    const cv = document.createElement("canvas");
    cv.id = "bg-canvas";
    document.body.appendChild(cv);
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ canvas: cv, alpha: true, antialias: false });
    } catch (e) { cv.remove(); return; }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 50);
    camera.position.z = 10;
    const group = new THREE.Group();
    scene.add(group);
    const layers = [
      particleLayer(group, 80, 0x9be8bb, 0.12, 0.55, 18, 12, 6),
      particleLayer(group, 45, 0xf5c542, 0.15, 0.4, 18, 12, 6),
    ];

    function resize() {
      renderer.setSize(innerWidth, innerHeight, false);
      camera.aspect = innerWidth / innerHeight;
      camera.updateProjectionMatrix();
    }
    resize();
    addEventListener("resize", resize, { passive: true });

    const clock = new THREE.Clock();
    (function tick() {
      requestAnimationFrame(tick);
      if (document.hidden) return;
      const dt = Math.min(clock.getDelta(), 0.05);
      const t = clock.elapsedTime;
      group.position.y = scrollY * 0.00055; // gentle parallax against the page
      driftLayers(layers, dt, t);
      renderer.render(scene, camera);
    })();
  })();
})();
