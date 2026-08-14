/* ===========================================================================
   Airway Digital Twin — client
   ---------------------------------------------------------------------------
   The stage is a FIXED five-panel grid: the bronchoscopy clip and a 3D panel
   across the top, the three CT planes across the bottom. The clip and the CT
   follow the PATIENT. Only the top-right 3D panel follows the tab:

     CT airway tree   the ATM'22 segmentation for this case's reference CT
     Reconstruction   the raw shell recovered from this clip (COLMAP / MASt3R)
     Lumen & rings    a tube rebuilt from the measured CSA profile, with the
                      measurement rings on it
     Planning         that lumen, with a virtual expansion applied

   Keeping the clip and the CT on screen through all four is the point: the
   question in the room moves between "what did you see" and "what does the
   anatomy say" constantly, and a tab that blanks half the evidence breaks it.
   =========================================================================== */
(function () {
  "use strict";

  const PAYLOAD = window.__AIRWAY_TWIN__ || { cases: [] };
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));
  const el = (t, c, txt) => { const n = document.createElement(t);
    if (c) n.className = c; if (txt != null) n.textContent = txt; return n; };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const fmt = (v, d = 1) => (v == null || Number.isNaN(v)) ? "—" : (+v).toFixed(d);
  const pad3 = (n) => String(n).padStart(3, "0");
  const mmss = (x) => `${Math.floor(x / 60)}:${String(Math.floor(x % 60)).padStart(2, "0")}`;

  const STATUS = {
    accepted:       { chip: "ok",   dot: "",     word: "Accepted" },
    review:         { chip: "warn", dot: "warn", word: "Review required" },
    not_measurable: { chip: "stop", dot: "stop", word: "Not measurable" },
  };
  const MODES = {
    atm:      { d3: "Airway tree", step: 1, needsRecon: false, profile: false },
    recon:    { d3: "Reconstruction", step: 2, needsRecon: true, profile: false },
    lumen:    { d3: "Lumen & rings", step: 3, needsRecon: true, profile: true },
    planning: { d3: "Planning", step: 5, needsRecon: true, profile: true },
  };
  const FLOW = ["Segment", "Reconstruct", "Measure", "Connect evidence", "Plan"];
  const PLANES = ["axial", "coronal", "sagittal"];
  const ABNORMAL_AT = 20;      // % CSA reduction above which a station reads abnormal
  let ZOOM_MIN = 0.05, ZOOM_MAX = 200;   // re-derived per model in fitCamera()

  const S = {
    caseIdx: 0, mode: "atm",
    layers: { lumen: true, centerline: false, rings: true },
    plan: 0, expand: 0, selectedRing: null, chainIdx: 0, spin: false,
    reconLoading: false,
    atm: null, recon: null, ply: null, tokPly: 0,
    tokAtm: 0, tokRec: 0,
  };
  const kase = () => PAYLOAD.cases[S.caseIdx] || null;

  /* ========================================================== three ===== */
  const glhost = $("#glhost");
  const renderer = new THREE.WebGLRenderer({ canvas: $("#gl"), antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, 1, 0.01, 100);
  const root = new THREE.Group();
  scene.add(root);
  scene.add(new THREE.AmbientLight(0x8fb8d0, 0.72));
  const key = new THREE.DirectionalLight(0xffffff, 0.85); key.position.set(2, 3, 4);
  const rim = new THREE.DirectionalLight(0x56d8ff, 0.42); rim.position.set(-3, -1, -2);
  scene.add(key, rim);

  const orbit = { theta: 0.72, phi: 1.36, radius: 4.5, target: new THREE.Vector3() };
  const HOME = { theta: 0.72, phi: 1.36, radius: 4.5, target: new THREE.Vector3() };

  function applyCamera() {
    const { theta, phi, radius, target } = orbit;
    camera.position.set(
      target.x + radius * Math.sin(phi) * Math.sin(theta),
      target.y + radius * Math.cos(phi),
      target.z + radius * Math.sin(phi) * Math.cos(theta));
    camera.lookAt(target);
  }

  (function bindOrbit() {
    let drag = 0, lx = 0, ly = 0, pinch = 0;      // 1 = orbit, 2 = pan
    const dn = (x, y, btn) => { drag = btn; lx = x; ly = y; S.spin = false; syncSpin(); };
    const mv = (x, y) => {
      if (!drag) return;
      const dx = x - lx, dy = y - ly;
      if (drag === 2) {
        // pan across the view plane, scaled by distance so it feels the same
        // whether you are inside the trachea or looking at the whole tree
        const k = orbit.radius * 0.0022;
        const right = new THREE.Vector3().crossVectors(
          camera.getWorldDirection(new THREE.Vector3()), camera.up).normalize();
        const up = new THREE.Vector3().crossVectors(right,
          camera.getWorldDirection(new THREE.Vector3())).normalize();
        orbit.target.addScaledVector(right, -dx * k).addScaledVector(up, dy * k);
      } else {
        orbit.theta -= dx * 0.008;
        // full vertical sweep: the tiny epsilon only stops the up-vector
        // degenerating exactly at the poles, which would flip the controls
        orbit.phi = clamp(orbit.phi - dy * 0.008, 1e-3, Math.PI - 1e-3);
      }
      lx = x; ly = y; applyCamera();
    };
    glhost.addEventListener("contextmenu", (e) => e.preventDefault());
    glhost.addEventListener("mousedown", (e) =>
      dn(e.clientX, e.clientY, (e.button === 2 || e.shiftKey) ? 2 : 1));
    addEventListener("mousemove", (e) => mv(e.clientX, e.clientY));
    addEventListener("mouseup", () => { drag = 0; });
    glhost.addEventListener("wheel", (e) => {
      e.preventDefault();
      // wide range on purpose: ZOOM_MIN lets the camera sit inside the lumen for
      // an endoluminal look, ZOOM_MAX pulls back off the whole tree
      orbit.radius = clamp(orbit.radius * (1 + Math.sign(e.deltaY) * 0.09),
                           ZOOM_MIN, ZOOM_MAX);
      applyCamera();
    }, { passive: false });
    const td = (e) => Math.hypot(e.touches[0].clientX - e.touches[1].clientX,
                                 e.touches[0].clientY - e.touches[1].clientY);
    glhost.addEventListener("touchstart", (e) => {
      if (e.touches.length === 1) dn(e.touches[0].clientX, e.touches[0].clientY, 1);
      else if (e.touches.length === 2) { pinch = td(e); drag = 2;
        lx = e.touches[0].clientX; ly = e.touches[0].clientY; }
    }, { passive: true });
    glhost.addEventListener("touchmove", (e) => {
      if (e.touches.length === 1) mv(e.touches[0].clientX, e.touches[0].clientY);
      else if (e.touches.length === 2 && pinch) {
        const d = td(e);
        orbit.radius = clamp(orbit.radius * (pinch / d), ZOOM_MIN, ZOOM_MAX);
        pinch = d; applyCamera();
      }
    }, { passive: true });
    glhost.addEventListener("touchend", () => { drag = 0; pinch = 0; });
  })();

  function resize() {
    const p = glhost.parentElement; if (!p) return;
    const w = p.clientWidth, h = p.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h; camera.updateProjectionMatrix();
  }
  addEventListener("resize", resize);
  if (window.ResizeObserver) new ResizeObserver(resize).observe(document.body);

  function fitCamera() {
    const box = new THREE.Box3().setFromObject(root);
    if (box.isEmpty()) return;
    const sph = box.getBoundingSphere(new THREE.Sphere());
    // frame the bounding SPHERE against whichever FOV is tighter — an airway is
    // tall and thin, so on a wide panel the vertical FOV binds
    const vfov = camera.fov * Math.PI / 180;
    const hfov = 2 * Math.atan(Math.tan(vfov / 2) * (camera.aspect || 1));
    const dist = sph.radius / Math.sin(Math.min(vfov, hfov) / 2);
    orbit.target.copy(sph.center); orbit.radius = dist * 1.08;
    orbit.theta = 0.72; orbit.phi = 1.36;
    Object.assign(HOME, { theta: orbit.theta, phi: orbit.phi, radius: orbit.radius });
    HOME.target = sph.center.clone();
    // limits scaled to the model: in far enough to sit inside the lumen, out far
    // enough to see the whole tree, and a near plane small enough that the wall
    // does not clip away when you fly inside it
    ZOOM_MIN = sph.radius * 0.02;
    ZOOM_MAX = dist * 8;
    camera.near = Math.max(0.0006, sph.radius * 0.002); camera.far = dist * 40;
    camera.updateProjectionMatrix(); applyCamera();
  }

  /** Turntable. Kept in the render loop so it never fights a drag. */
  function syncSpin() {
    const b = document.getElementById("spinBtn");
    if (b) b.classList.toggle("on", !!S.spin);
  }

  /* ------------------------------------------------------ scene build -- */
  let ringMeshes = [], surfMeshes = [], lineMeshes = [];

  function clearScene() {
    while (root.children.length) root.remove(root.children[0]);
    ringMeshes = []; surfMeshes = []; lineMeshes = [];
  }

  const b64ToArray = (b64, Type) => {
    const bin = atob(b64), len = bin.length, bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
    return new Type(bytes.buffer);
  };

  function meshFrom(blob, color) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(
      b64ToArray(blob.verts_b64, Float32Array), 3));
    g.setAttribute("normal", new THREE.BufferAttribute(
      b64ToArray(blob.normals_b64, Float32Array), 3));
    // int32 on the wire, but a WebGL index buffer must be UNSIGNED — an
    // Int32Array here renders nothing at all, silently
    g.setIndex(new THREE.BufferAttribute(b64ToArray(blob.faces_b64, Uint32Array), 1));
    return new THREE.Mesh(g, new THREE.MeshPhongMaterial({
      color, shininess: 28, specular: 0x2a4a5c, side: THREE.DoubleSide }));
  }

  function buildAtm() {
    clearScene();
    if (!S.atm) return;
    const m = meshFrom(S.atm, 0x7fb6d8);
    // vertices are in voxel order (col,row,slice), so slice is Z and the tree
    // arrives on its side; -90° about X puts the trachea at the top
    m.rotation.x = -Math.PI / 2;
    root.add(m); surfMeshes.push(m);
    applyLayers(); fitCamera();
  }

  function buildRecon() {
    clearScene();
    // the delivered PLY wins when present: it carries per-vertex mucosal colour
    // from the endoscopic frames, which is the whole point of showing it
    if (S.ply && S.ply.mesh) {
      const b = S.ply.mesh;
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(
        b64ToArray(b.verts_b64, Float32Array), 3));
      g.setAttribute("normal", new THREE.BufferAttribute(
        b64ToArray(b.normals_b64, Float32Array), 3));
      g.setIndex(new THREE.BufferAttribute(b64ToArray(b.faces_b64, Uint32Array), 1));
      if (b.colors_b64) {
        // uint8 on the wire; three wants normalised floats
        const u8 = b64ToArray(b.colors_b64, Uint8Array);
        const col = new Float32Array(u8.length);
        for (let i = 0; i < u8.length; i++) col[i] = u8[i] / 255;
        g.setAttribute("color", new THREE.BufferAttribute(col, 3));
      }
      const m = new THREE.Mesh(g, new THREE.MeshPhongMaterial({
        vertexColors: !!b.colors_b64, color: b.colors_b64 ? 0xffffff : 0xd6a98c,
        shininess: 14, specular: 0x1d3140, side: THREE.DoubleSide }));
      root.add(m); surfMeshes.push(m);
      applyLayers(); fitCamera();
      return;
    }
    if (!S.recon) return;
    const m = meshFrom(S.recon.mesh, 0xd6a98c);
    root.add(m); surfMeshes.push(m);
    addCenterline();
    applyLayers(); fitCamera();
  }

  /** The measured lumen: a tube whose radius follows the CSA profile. */
  function buildLumen() {
    clearScene();
    const st = lumenStations(); if (!st) return;
    const m = new THREE.Mesh(tubeGeometry(st, 34),
      new THREE.MeshPhongMaterial({ vertexColors: true, shininess: 26,
        specular: 0x2a4a5c, side: THREE.DoubleSide, transparent: true, opacity: .96 }));
    m.userData._base = Float32Array.from(m.geometry.getAttribute("color").array);
    root.add(m); surfMeshes.push(m);
    addCenterline();
    (S.recon.rings || []).forEach((ring) => {
      const i = clamp(Math.round(ring.t * (st.length - 1)), 0, st.length - 1);
      const s = st[i], rr = s.r * 1.16;
      const t = new THREE.Mesh(new THREE.TorusGeometry(rr, rr * 0.08, 8, 34),
        new THREE.MeshBasicMaterial({ color: ring.is_min ? 0xff7a7a : 0x4fe3c3 }));
      t.position.set(s.p[0], s.p[1], s.p[2]);
      const a = st[Math.max(0, i - 1)], b = st[Math.min(st.length - 1, i + 1)];
      t.lookAt(t.position.clone().add(
        new THREE.Vector3(b.p[0] - a.p[0], b.p[1] - a.p[1], b.p[2] - a.p[2])));
      t.userData.ring = ring;
      root.add(t); ringMeshes.push(t);
    });
    applyLayers(); fitCamera();
  }

  /** Centerline + per-station radius from the measured CSA, in view units. */
  function lumenStations() {
    const R = S.recon;
    if (!R || !R.centerline_b64 || !R.csa_pct) return null;
    const raw = b64ToArray(R.centerline_b64, Float32Array);
    const n = raw.length / 3;
    const pts = [];
    for (let i = 0; i < n; i++) pts.push([raw[i * 3], raw[i * 3 + 1], raw[i * 3 + 2]]);
    // normalise to a unit-ish box so the camera fit and the ring sizes behave
    // regardless of the reconstruction's arbitrary scale
    const c = [0, 1, 2].map((k) => pts.reduce((a, p) => a + p[k], 0) / n);
    let span = 0;
    pts.forEach((p) => { span = Math.max(span, Math.hypot(
      p[0] - c[0], p[1] - c[1], p[2] - c[2])); });
    const k = span > 0 ? 1 / span : 1;
    const R0 = 0.19;                       // reference radius at 100% of calibre
    const out = [];
    for (let i = 0; i < n; i++) {
      const pctRaw = R.csa_pct[Math.min(i, R.csa_pct.length - 1)];
      const pct = pctRaw == null ? null : pctRaw;
      // an unmeasured station is interpolated for SHAPE only; it carries no ring
      // and contributes no number
      const val = pct == null ? lastGood(R.csa_pct, i) : pct;
      const rel = Math.sqrt(Math.max(val, 4) / 100);
      out.push({
        p: [(pts[i][0] - c[0]) * k, (pts[i][1] - c[1]) * k, (pts[i][2] - c[2]) * k],
        r: R0 * rel, t: i / (n - 1),
        status: (100 - val) >= ABNORMAL_AT ? "abnormal" : "ok",
        measured: pct != null,
      });
    }
    return out;
  }
  const lastGood = (arr, i) => {
    for (let d = 1; d < arr.length; d++) {
      if (arr[i - d] != null) return arr[i - d];
      if (arr[i + d] != null) return arr[i + d];
    }
    return 100;
  };

  function addCenterline() {
    const st = lumenStations(); if (!st) return;
    const pts = st.map((s) => new THREE.Vector3(s.p[0], s.p[1], s.p[2]));
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: 0xffc861 }));
    root.add(line); lineMeshes.push(line);
  }

  function tubeGeometry(stations, radial) {
    const R = radial || 34, n = stations.length;
    const pos = new Float32Array(n * R * 3), nor = new Float32Array(n * R * 3);
    const col = new Float32Array(n * R * 3), idx = [];
    const C_OK = [0.44, 0.68, 0.82], C_BAD = [1.0, 0.42, 0.42];
    const scale = planScale();
    let prevN = new THREE.Vector3(1, 0, 0);
    for (let i = 0; i < n; i++) {
      const s = stations[i];
      const p = new THREE.Vector3(s.p[0], s.p[1], s.p[2]);
      const a = stations[Math.max(0, i - 1)], b = stations[Math.min(n - 1, i + 1)];
      const tan = new THREE.Vector3(b.p[0] - a.p[0], b.p[1] - a.p[1], b.p[2] - a.p[2])
        .normalize();
      let nrm = prevN.clone().sub(tan.clone().multiplyScalar(prevN.dot(tan)));
      if (nrm.lengthSq() < 1e-6) nrm.set(tan.y, -tan.x, 0);
      nrm.normalize(); prevN = nrm.clone();
      const bin = new THREE.Vector3().crossVectors(tan, nrm).normalize();
      const r = s.r * (scale ? scale(s) : 1);
      const c = s.status === "abnormal" ? C_BAD : C_OK;
      for (let j = 0; j < R; j++) {
        const th = (j / R) * Math.PI * 2;
        const dx = nrm.x * Math.cos(th) + bin.x * Math.sin(th);
        const dy = nrm.y * Math.cos(th) + bin.y * Math.sin(th);
        const dz = nrm.z * Math.cos(th) + bin.z * Math.sin(th);
        const o = (i * R + j) * 3;
        pos[o] = p.x + dx * r; pos[o + 1] = p.y + dy * r; pos[o + 2] = p.z + dz * r;
        nor[o] = dx; nor[o + 1] = dy; nor[o + 2] = dz;
        col[o] = c[0]; col[o + 1] = c[1]; col[o + 2] = c[2];
      }
    }
    for (let i = 0; i < n - 1; i++)
      for (let j = 0; j < R; j++) {
        const a = i * R + j, b = i * R + (j + 1) % R;
        const c = (i + 1) * R + j, d = (i + 1) * R + (j + 1) % R;
        idx.push(a, c, b, b, c, d);
      }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("normal", new THREE.BufferAttribute(nor, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    g.setIndex(idx);
    return g;
  }

  function planScale() {
    if (S.mode !== "planning" || !S.expand || !S.recon) return null;
    const ph = S.recon.phenotype || {};
    const at = ph.min_at_t == null ? 0.5 : ph.min_at_t;
    const amt = S.expand / 100, w = 0.10;
    return (s) => { const d = (s.t - at) / w; return 1 + amt * Math.exp(-d * d); };
  }

  function applyLayers() {
    surfMeshes.forEach((m) => { m.visible = S.layers.lumen; });
    lineMeshes.forEach((m) => { m.visible = S.layers.centerline; });
    ringMeshes.forEach((m) => { m.visible = S.layers.rings; });
  }

  function rebuild() {
    if (S.mode === "atm") buildAtm();
    else if (S.mode === "recon") buildRecon();
    else buildLumen();
  }

  const ray = new THREE.Raycaster(), ptr = new THREE.Vector2();
  glhost.addEventListener("click", (e) => {
    if (!ringMeshes.length) return;
    const r = glhost.getBoundingClientRect();
    ptr.x = ((e.clientX - r.left) / r.width) * 2 - 1;
    ptr.y = -((e.clientY - r.top) / r.height) * 2 + 1;
    ray.setFromCamera(ptr, camera);
    const hit = ray.intersectObjects(ringMeshes, false)[0];
    if (hit) selectRing(hit.object.userData.ring, e.clientX - r.left, e.clientY - r.top);
  });

  function selectRing(ring, px, py) {
    S.selectedRing = ring;
    const ro = $("#readout");
    if (ring) {
      ro.innerHTML = `<b>${ring.id}</b> · calibre ${fmt(ring.calibre_pct, 0)}%` +
        `<br><span style="color:#7f9aad">of this clip's widest station — ` +
        `not an obstruction grade</span>`;
      if (px != null) { ro.style.left = px + "px"; ro.style.top = py + "px"; }
      ro.classList.add("show");
    } else ro.classList.remove("show");
    drawProfile(); renderChain();
  }

  (function loop() {
    requestAnimationFrame(loop);
    if (S.spin) { orbit.theta += 0.0045; applyCamera(); }
    renderer.render(scene, camera);
  })();

  /* ================================================ per-case fetches ==== */
  async function loadAtm(c) {
    S.atm = null;
    if (!c || !c.atm || !c.atm.url) { if (S.mode === "atm") buildAtm(); return; }
    const tok = ++S.tokAtm;
    try {
      const r = await fetch(c.atm.url); if (!r.ok) throw new Error("HTTP " + r.status);
      const j = await r.json();
      if (tok !== S.tokAtm) return;
      S.atm = j.mesh;
      S.atmMeta = { case: j.case, cm3: j.airway_volume_cm3 };
    } catch (e) { console.warn("ATM load failed", e); }
    if (S.mode === "atm") buildAtm();
    renderD3Header();
  }

  /** The delivered PLY — coloured, dense, and the Reconstruction view's source. */
  async function loadPly(c) {
    S.ply = null;
    if (!c || !c.ply_url) { if (S.mode === "recon") { applySuppression(); rebuild(); } return; }
    const tok = ++S.tokPly;
    try {
      const r = await fetch(c.ply_url); if (!r.ok) throw new Error("HTTP " + r.status);
      const j = await r.json();
      if (tok !== S.tokPly) return;
      S.ply = j;
    } catch (e) { console.warn("PLY load failed", e); }
    renderD3Header();
    if (S.mode === "recon") { applySuppression(); rebuild(); }
  }

  async function loadRecon(c) {
    S.recon = null;
    S.reconLoading = !!(c && c.recon_url);
    if (!c || !c.recon_url) { afterRecon(); return; }
    const tok = ++S.tokRec;
    try {
      const r = await fetch(c.recon_url); if (!r.ok) throw new Error("HTTP " + r.status);
      const j = await r.json();
      if (tok !== S.tokRec) return;
      S.recon = j;
    } catch (e) { console.warn("recon load failed", e); }
    afterRecon();
  }

  function afterRecon() {
    S.reconLoading = false;
    renderMetrics(); renderChain(); renderD3Header(); markVideoWindow();
    // Re-run suppression FIRST. rebuild() alone put the geometry in the scene but
    // left the "no reconstruction" panel on top of it, so landing straight on
    // Lumen looked empty until you switched tabs and back — the switch was the
    // only thing that re-evaluated the overlay.
    const off = applySuppression();
    if (!off && MODES[S.mode].needsRecon) rebuild();
    drawProfile();
  }

  /* ---------------------------------------------------------- CT planes */
  function wireCT(c) {
    PLANES.forEach((plane) => {
      const cell = document.querySelector(`.cell.ct[data-plane="${plane}"]`);
      const img = cell.querySelector("img"), rng = cell.querySelector("input[type=range]");
      const lbl = cell.querySelector(".slicelbl"), wait = cell.querySelector(".ctwait");
      const info = c && c.atm && c.atm.planes && c.atm.planes[plane];
      if (!info || !info.n) {
        img.hidden = true; rng.disabled = true; rng.max = 0;
        lbl.textContent = "no CT"; wait.hidden = false; wait.textContent = "no CT";
        return;
      }
      img.hidden = false; rng.disabled = false; rng.max = info.n - 1;
      const mid = Math.floor(info.n / 2);
      rng.value = mid; syncRange(rng);
      const show = (k) => {
        wait.hidden = false;
        img.onload = () => { wait.hidden = true; };
        img.src = `${c.atm.base}/${plane}_${pad3(k)}.png`;
        lbl.textContent = `${k + 1} / ${info.n}`;
      };
      rng.oninput = () => { syncRange(rng); show(+rng.value); };
      show(mid);
    });
  }

  /* ------------------------------------------------------------- video */
  function wireVideo(c) {
    const v = $("#vid"), seek = $("#vidSeek"), time = $("#vidTime"), play = $("#vidPlay");
    if (!c || !c.video || !c.video.url) {
      v.removeAttribute("src"); v.load();
      $("#vidName").textContent = "no clip";
      seek.disabled = play.disabled = true;
      $("#vidBand").hidden = true; $("#vidJump").hidden = true;
      return;
    }
    seek.disabled = play.disabled = false;
    $("#vidName").textContent = c.video.source || c.source_video || "";
    v.src = c.video.url; v.currentTime = 0;
    setPlayIcon(play, false);
    const upd = () => {
      const t = v.currentTime || 0, d = v.duration || 0;
      time.textContent = d ? `${mmss(t)} / ${mmss(d)}` : mmss(t);
    };
    v.onloadedmetadata = () => { seek.value = 0; syncRange(seek); upd(); markVideoWindow(); };
    v.ontimeupdate = () => {
      if (!v.duration) return;
      seek.value = Math.round((v.currentTime / v.duration) * 1000);
      syncRange(seek); upd();
    };
    v.onplay = () => setPlayIcon(play, true);
    v.onpause = () => setPlayIcon(play, false);
    seek.oninput = () => {
      if (v.duration) v.currentTime = (+seek.value / 1000) * v.duration;
      syncRange(seek);
    };
    play.onclick = () => { v.paused ? v.play() : v.pause(); };
  }

  /** Shade the only stretch of clip that actually reconstructed. */
  function markVideoWindow() {
    const band = $("#vidBand"), jump = $("#vidJump"), v = $("#vid");
    const seg = S.recon && S.recon.segment_s;
    if (!seg || !v.duration) { band.hidden = true; jump.hidden = true; return; }
    const [a, b] = [seg[0], seg[1]];
    band.hidden = false; jump.hidden = false;
    band.style.left = (100 * a / v.duration) + "%";
    band.style.width = (100 * Math.max(b - a, 0) / v.duration) + "%";
    band.title = `Reconstructed window ${mmss(a)}–${mmss(b)} of ${mmss(v.duration)}`;
    jump.onclick = () => { v.currentTime = a; v.play(); };
    jump.title = band.title;
  }

  const setPlayIcon = (btn, playing) => {
    btn.innerHTML = playing
      ? `<svg width="11" height="11" viewBox="0 0 24 24" fill="currentColor">
           <rect x="6" y="5" width="4" height="14"/><rect x="14" y="5" width="4" height="14"/></svg>`
      : `<svg width="11" height="11" viewBox="0 0 24 24" fill="currentColor">
           <path d="M8 5v14l11-7z"/></svg>`;
  };

  /* ======================================================== profile ===== */
  function drawProfile() {
    const block = $("#profileBlock");
    // a profile that failed the smoothness/coverage gate is not drawn at all
    const show = MODES[S.mode].profile && S.recon && S.recon.csa_pct
                 && S.recon.defensible;
    block.style.display = show ? "" : "none";
    if (!show) return;
    const host = $("#profile"); host.innerHTML = "";
    const raw = S.recon.csa_pct;
    const data = raw.map((v, i) => ({ t: i / (raw.length - 1), v }));
    const meas = data.filter((d) => d.v != null);
    if (meas.length < 3) {
      $("#tlVal").innerHTML = `<span class="chip stop">no measurement</span>`;
      return;
    }
    const W = host.clientWidth || 300, H = host.clientHeight || 74;
    const pad = { l: 4, r: 4, t: 8, b: 12 };
    const X = (t) => pad.l + t * (W - pad.l - pad.r);
    const Y = (v) => H - pad.b - (clamp(v, 0, 130) / 130) * (H - pad.t - pad.b);
    const NS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const defs = document.createElementNS(NS, "defs");
    defs.innerHTML = `<linearGradient id="csaFill" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#56d8ff" stop-opacity=".40"/>
      <stop offset="100%" stop-color="#56d8ff" stop-opacity="0"/></linearGradient>`;
    svg.appendChild(defs);
    const d = meas.map((p, i) => `${i ? "L" : "M"}${X(p.t).toFixed(1)},${Y(p.v).toFixed(1)}`)
      .join("");
    const ar = document.createElementNS(NS, "path");
    ar.setAttribute("d", d + `L${X(meas[meas.length - 1].t)},${Y(0)}L${X(meas[0].t)},${Y(0)}Z`);
    ar.setAttribute("fill", "url(#csaFill)");
    svg.appendChild(ar);
    // the 100%-of-reference line: everything below it is a narrowing
    const ref = document.createElementNS(NS, "line");
    ref.setAttribute("x1", X(0)); ref.setAttribute("x2", X(1));
    ref.setAttribute("y1", Y(100)); ref.setAttribute("y2", Y(100));
    ref.setAttribute("stroke", "#4fe3c3"); ref.setAttribute("stroke-dasharray", "3 3");
    ref.setAttribute("opacity", ".55");
    svg.appendChild(ref);
    const lp = document.createElementNS(NS, "path");
    lp.setAttribute("d", d); lp.setAttribute("fill", "none");
    lp.setAttribute("stroke", "#8fe4ff"); lp.setAttribute("stroke-width", "1.8");
    svg.appendChild(lp);
    (S.recon.rings || []).forEach((ring) => {
      const on = S.selectedRing && S.selectedRing.id === ring.id;
      const c2 = document.createElementNS(NS, "circle");
      c2.setAttribute("cx", X(ring.t)); c2.setAttribute("cy", Y(ring.calibre_pct));
      c2.setAttribute("r", on ? 5 : 3.2);
      c2.setAttribute("fill", ring.is_min ? "#ff7a7a" : "#4fe3c3");
      c2.setAttribute("stroke", "#071018"); c2.setAttribute("stroke-width", "1.5");
      c2.style.cursor = "pointer";
      c2.addEventListener("click", () => selectRing(ring));
      svg.appendChild(c2);
    });
    host.appendChild(svg);
    const ph = S.recon.phenotype || {};
    $("#tlVal").innerHTML = `<span style="color:#7f9aad">narrowest </span>` +
      `${fmt(ph.min_calibre_pct, 0)}% · ${ph.stations_measured}/${ph.stations_total} stations`;
  }


  /* ================================================ knowledge graph ===== */
  // Layered layout, not a physics sim: the graph has a fixed shape
  // (Dataset/Patient -> ImagingCase -> AirwayTree -> Concept + Observations) and
  // a force layout would jiggle it into a different arrangement every render,
  // which is the last thing you want when pointing at it in a meeting.
  const KG_STYLE = {
    Dataset:        { c: "#7cabff", shape: "rect" },
    Patient:        { c: "#b79bff", shape: "rect" },
    ImagingCase:    { c: "#56d8ff", shape: "circle", r: 9 },
    AirwayTree:     { c: "#4fe3c3", shape: "circle", r: 8 },
    OntologyConcept:{ c: "#ffc861", shape: "diamond" },
    _obs:           { c: "#6ee594", shape: "circle", r: 5 },
    _default:       { c: "#5b7488", shape: "circle", r: 4 },
  };
  const kgStyle = (t) => KG_STYLE[t] || (/^Airway/.test(t) ? KG_STYLE._obs : KG_STYLE._default);

  function renderKG() {
    const host = $("#kgSvg"); if (!host) return;
    host.innerHTML = "";
    const c = kase();
    const g = c && c.atm && c.atm.kg && c.atm.kg.graph;
    const note = $("#kgNote");
    if (!g) { note.textContent = "No graph record for this case."; return; }

    const W = host.clientWidth || 300, H = 290;
    const NS = "http://www.w3.org/2000/svg";
    const byId = {}; g.nodes.forEach((n) => { byId[n.id] = n; });

    // columns: upstream context | the case | the organ | its observations
    const obs = g.nodes.filter((n) => /^Airway(?!Tree$)/.test(n.type));
    const root = byId[g.root];
    const tree = g.nodes.find((n) => n.type === "AirwayTree");
    const concept = g.nodes.find((n) => n.type === "OntologyConcept");
    const up = g.nodes.filter((n) => n.type === "Dataset" || n.type === "Patient");

    // Layout is built around the LABELS, not the dots: in a ~300px rail the text
    // is what overflows. Upstream nodes label rightwards from the left edge,
    // the spine labels above itself, and the observation column is placed so its
    // left-anchored text has room to the panel edge.
    const OBS_X = Math.round(W * 0.52);
    const pos = {}, anchor = {};
    up.forEach((n, i) => { pos[n.id] = [16, 44 + i * 46]; anchor[n.id] = "start"; });
    if (root) { pos[root.id] = [Math.round(W * 0.30), H - 52]; anchor[root.id] = "above"; }
    if (tree) { pos[tree.id] = [Math.round(W * 0.30), H - 20]; anchor[tree.id] = "above"; }
    if (concept) { pos[concept.id] = [16, H - 20]; anchor[concept.id] = "start"; }
    obs.forEach((n, i) => {
      pos[n.id] = [OBS_X, 16 + i * ((H - 86) / Math.max(obs.length - 1, 1))];
      anchor[n.id] = "start";
    });
    g.nodes.forEach((n) => {
      if (!pos[n.id]) { pos[n.id] = [16, H - 4]; anchor[n.id] = "start"; }
    });
    // how many characters actually fit to the right of the observation column
    const OBS_CHARS = Math.max(10, Math.floor((W - OBS_X - 16) / 4.6));

    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    g.edges.forEach((e) => {
      const a = pos[e.s], b = pos[e.o];
      if (!a || !b) return;
      const path = document.createElementNS(NS, "path");
      const mx = (a[0] + b[0]) / 2;
      path.setAttribute("d", `M${a[0]},${a[1]} C${mx},${a[1]} ${mx},${b[1]} ${b[0]},${b[1]}`);
      path.setAttribute("class", "kg-edge");
      svg.appendChild(path);
    });

    g.nodes.forEach((n) => {
      const [x, y] = pos[n.id], st = kgStyle(n.type);
      const grp = document.createElementNS(NS, "g");
      grp.setAttribute("class", "kg-node");
      // a transparent, generous hit target — the observation dots are 5px and
      // otherwise practically unclickable, especially on a touch screen
      const hit = document.createElementNS(NS, "circle");
      hit.setAttribute("cx", x); hit.setAttribute("cy", y); hit.setAttribute("r", 13);
      hit.setAttribute("fill", "transparent");
      grp.appendChild(hit);
      let sh;
      if (st.shape === "rect") {
        sh = document.createElementNS(NS, "rect");
        sh.setAttribute("x", x - 7); sh.setAttribute("y", y - 6);
        sh.setAttribute("width", 14); sh.setAttribute("height", 12);
        sh.setAttribute("rx", 3);
      } else if (st.shape === "diamond") {
        sh = document.createElementNS(NS, "rect");
        sh.setAttribute("x", x - 6); sh.setAttribute("y", y - 6);
        sh.setAttribute("width", 12); sh.setAttribute("height", 12);
        sh.setAttribute("transform", `rotate(45 ${x} ${y})`);
      } else {
        sh = document.createElementNS(NS, "circle");
        sh.setAttribute("cx", x); sh.setAttribute("cy", y);
        sh.setAttribute("r", st.r || 5);
      }
      sh.setAttribute("fill", st.c);
      sh.setAttribute("stroke", "#071018");
      sh.setAttribute("stroke-width", "1.4");
      grp.appendChild(sh);

      const t = document.createElementNS(NS, "text");
      const a = anchor[n.id] || "start";
      // observation labels already read "Airway branch count = 674"; drop the
      // prefix so the column does not repeat "Airway" seven times
      let lbl = n.label.replace(/^Airway /, "");
      const cap = a === "above" ? 30 : OBS_CHARS;
      if (lbl.length > cap) lbl = lbl.slice(0, cap - 1) + "…";
      if (a === "above") {
        t.setAttribute("x", x); t.setAttribute("y", y - 11);
        t.setAttribute("text-anchor", "middle");
      } else {
        t.setAttribute("x", x + 9); t.setAttribute("y", y + 3);
        t.setAttribute("text-anchor", "start");
      }
      t.textContent = lbl;
      grp.appendChild(t);

      grp.addEventListener("click", () => {
        note.innerHTML = `<b>${n.type}</b> — ${n.label}` +
          (n.value ? ` <span style="color:#6ee594">(${n.value}${n.unit ? " " + n.unit : ""})</span>` : "");
      });
      svg.appendChild(grp);
    });

    host.replaceWith(svg);
    svg.id = "kgSvg";
    const m = PAYLOAD.kg_meta || {};
    note.innerHTML = `${g.nodes.length} nodes · ${g.edges.length} edges from the ` +
      `${(m.n_triples || 0).toLocaleString()}-triple ATM'22 graph. Click a node for its value.`;
  }

  /* ============================================================ UI ====== */
  function renderCases() {
    const host = $("#caseList"); host.innerHTML = "";
    PAYLOAD.cases.forEach((c, i) => {
      const b = el("button", "case" + (i === S.caseIdx ? " active" : ""));
      const left = el("div");
      left.appendChild(el("div", "id", c.label || c.id));
      if (c.note) left.appendChild(el("div", "sub", c.note));
      const st = STATUS[c.reliability] || STATUS.review;
      b.appendChild(left);
      b.appendChild(el("span", "chip " + st.chip, st.word.split(" ")[0]));
      b.addEventListener("click", () => { S.caseIdx = i; loadCase(); });
      host.appendChild(b);
    });
  }

  function renderEvidence() {
    const c = kase(); const host = $("#evidenceList"); host.innerHTML = "";
    [["frames", "Bronchoscopy clip"], ["ct", "CT / airway tree"],
     ["mesh", "3D reconstruction"], ["kg", "MMKG clinical evidence"]]
      .forEach(([k, label]) => {
        const val = c && c.evidence ? c.evidence[k] : false;
        const ref = val === "reference", on = !!val;
        const d = el("div", "ev " + (on ? "on" : "off"));
        const g = el("span", "glyph");
        g.innerHTML = on
          ? `<svg width="13" height="13" viewBox="0 0 24 24" fill="none"
               stroke="${ref ? "#ffc861" : "#6ee594"}" stroke-width="2.6"
               stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>`
          : `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#5b7488"
               stroke-width="2.2" stroke-linecap="round"><path d="M6 6l12 12M18 6 6 18"/></svg>`;
        d.appendChild(g); d.appendChild(el("span", null, label));
        d.appendChild(el("span", "chip " + (ref ? "warn" : on ? "ok" : ""),
                         ref ? "reference" : on ? "yes" : "no"));
        host.appendChild(d);
      });
  }

  function renderMetrics() {
    const c = kase(); const host = $("#metrics"); host.innerHTML = "";
    const warn = document.getElementById("profileWarn");
    if (warn) warn.remove();

    // On the CT tab the numbers come from UD's ATM'22 MMKG: ground-truth-derived,
    // in millimetres, ontology-grounded. They describe the REFERENCE CT case, and
    // are the only defensible airway quantities in the console — everything from
    // the clips is up to scale. Each carries its rank in the 146-case cohort so a
    // value has context instead of floating alone.
    if (S.mode === "atm") {
      const kg = c && c.atm && c.atm.kg;
      if (!kg) {
        host.appendChild(kgCard("—", "No graph record", "case not in the KG", "#5b7488"));
        return;
      }
      kg.phenotypes.forEach((p, i) => {
        const acc = ["#56d8ff", "#4fe3c3", "#7cabff", "#b79bff"][i % 4];
        const sub = p.pct == null ? (p.unit || "")
          : `${p.unit ? p.unit + " · " : ""}${fmt(p.pct, 0)}th pct of ${
             (PAYLOAD.kg_meta && PAYLOAD.kg_meta.n_cases) || 146}`;
        host.appendChild(kgCard(p.text, p.label, sub, acc));
      });
      const q = kg.qc || {};
      const card = el("div", "card");
      card.id = "profileWarn";
      card.style.marginTop = "9px";
      card.innerHTML =
        `<span class="chip ${q.fragmented ? "warn" : "ok"}">` +
        `${q.fragmented ? "mask fragmented" : "single component"}</span>` +
        `<p class="note" style="margin-top:7px">` +
        `${q.n_components} connected component${q.n_components === 1 ? "" : "s"}, ` +
        `largest holds ${fmt(100 * (q.largest_cc_frac || 0), 1)}% of the airway. ` +
        `Grounded to <b>${(PAYLOAD.kg_meta && PAYLOAD.kg_meta.ontology
                           && PAYLOAD.kg_meta.ontology.code) || "NCIT"}</b> ` +
        `${(PAYLOAD.kg_meta && PAYLOAD.kg_meta.ontology
            && PAYLOAD.kg_meta.ontology.display) || ""}. ` +
        `Reference anatomy — a different subject from the clip.</p>`;
      host.parentElement.appendChild(card);
      return;
    }

    const R = S.recon, ph = (R && R.phenotype) || {};
    const ok = !!(R && R.defensible && ph.min_calibre_pct != null);
    [{ text: "—", lbl: "Obstruction grade",
       sub: ok ? "needs a clinician-set reference segment" : "no usable profile",
       a: "#ff7a7a" },
     { text: ok ? `${fmt(ph.min_calibre_pct, 0)}%` : "—", lbl: "Narrowest calibre",
       sub: ok ? "of this clip's widest station" : "—", a: "#ffc861" },
     { text: ok ? `${ph.stations_measured}/${ph.stations_total}` : "—",
       lbl: "Stations measured", sub: "wall coverage gated", a: "#7cabff" },
     { text: R ? R.engine.toUpperCase() : "—", lbl: "Engine",
       sub: R && R.up_to_scale ? "up to scale" : "—", a: "#b79bff" }]
      .forEach((k) => {
        const d = el("div", "metric" + (k.text === "—" ? " empty" : ""));
        d.style.setProperty("--accent", k.a);
        d.appendChild(el("div", "val", k.text));
        d.appendChild(el("div", "lbl", k.lbl));
        d.appendChild(el("div", "sub", k.sub || ""));
        host.appendChild(d);
      });
    if (R && !R.defensible && R.undefensible_reason) {
      const w = el("div", "card");
      w.id = "profileWarn";
      w.style.marginTop = "9px";
      w.innerHTML = `<span class="chip stop">profile withheld</span>` +
        `<p class="note" style="margin-top:7px">${R.undefensible_reason}.</p>`;
      host.parentElement.appendChild(w);
    }
  }

  function kgCard(text, lbl, sub, accent) {
    const d = el("div", "metric" + (text === "—" ? " empty" : ""));
    d.style.setProperty("--accent", accent);
    d.appendChild(el("div", "val", text));
    d.appendChild(el("div", "lbl", lbl));
    d.appendChild(el("div", "sub", sub || ""));
    return d;
  }

  function renderChain() {
    const c = kase(); const host = $("#chain"); host.innerHTML = "";
    const rows = (c && c.evidence_chain) ? c.evidence_chain.slice() : [];
    if (S.recon && S.recon.segment_s) {
      const [a, b] = S.recon.segment_s;
      rows.splice(1, 0, { k: "Measurable window", v: `${mmss(a)}–${mmss(b)}` });
    }
    if (S.mode === "atm" && c && c.atm && c.atm.kg) {
      const m = PAYLOAD.kg_meta || {};
      rows.push({ k: "Graph", v: `${(m.n_triples || 0).toLocaleString()} triples` });
      rows.push({ k: "Ontology", v: (m.ontology && m.ontology.code) || "—" });
      rows.push({ k: "Phenotype source", v: "ATM'22 GT masks" });
    }
    if (S.selectedRing) {
      rows.push({ k: "Selected ring",
                  v: `${S.selectedRing.id} · calibre ${fmt(S.selectedRing.calibre_pct, 0)}%` });
    }
    rows.forEach((row, i) => {
      const b = el("button", "link" + (i === S.chainIdx ? " active" : ""));
      const node = el("span", "node"); node.appendChild(el("i"));
      b.appendChild(node);
      b.appendChild(el("span", "k", row.k));
      b.appendChild(el("span", "v", row.v));
      b.addEventListener("click", () => { S.chainIdx = i; renderChain(); });
      host.appendChild(b);
    });
  }

  function renderPlanning() {
    const c = kase(), show = S.mode === "planning";
    $("#planBlock").style.display = show ? "" : "none";
    if (!show) return;
    const opts = (c && c.planning && c.planning.options) || [];
    const host = $("#planOpts"); host.innerHTML = "";
    opts.forEach((label, i) => {
      const b = el("button", "opt" + (i === S.plan ? " active" : ""));
      b.appendChild(el("span", "radio")); b.appendChild(el("span", null, label));
      b.addEventListener("click", () => { S.plan = i; renderPlanning(); });
      host.appendChild(b);
    });
    const ok = !!(S.recon && S.recon.defensible
                  && S.recon.phenotype && S.recon.phenotype.min_calibre_pct != null);
    $("#expand").disabled = !ok;
    updateCompare(); updatePlanNote(); renderKG();
  }

  function updateCompare() {
    const host = $("#compare"); host.innerHTML = "";
    const ph = (S.recon && S.recon.phenotype) || {};
    if (!S.recon || !S.recon.defensible || ph.min_calibre_pct == null) {
      host.innerHTML = `<span class="chip stop">no usable profile to simulate on</span>`;
      return;
    }
    const before = ph.min_calibre_pct;
    const after = before * Math.pow(1 + S.expand / 100, 2);   // area scales as radius²
    const mk = (cls, val, lbl) => {
      const d = el("div", "side " + cls);
      d.appendChild(el("div", "val", val)); d.appendChild(el("div", "lbl", lbl));
      return d;
    };
    host.appendChild(mk("", fmt(before, 0) + "%", "narrowest now"));
    host.appendChild(el("div", "arrow", "→"));
    host.appendChild(mk(S.expand ? "after" : "", fmt(Math.min(after, 999), 0) + "%",
      S.expand ? "simulated" : "no simulation"));
  }

  function updatePlanNote() {
    const c = kase();
    const name = ((c && c.planning && c.planning.options) || [])[S.plan] || "this option";
    $("#planNote").textContent = S.expand
      ? `Previewing a ${S.expand}% radial expansion at the narrowest station under `
        + `"${name}". Percentages are of this case's own reference calibre — the `
        + `reconstruction is up to scale, so no millimetre target is implied.`
      : `Choose a target expansion to preview "${name}". Nothing is simulated at 0%.`;
  }

  function renderD3Header() {
    const c = kase(); if (!c) return;
    const m = MODES[S.mode];
    $("#d3Title").textContent = m.d3;
    const chip = $("#atmChip"), name = $("#atmName");
    if (S.mode === "atm") {
      name.textContent = S.atmMeta ? `${S.atmMeta.case} · ${fmt(S.atmMeta.cm3, 0)} cm³`
                                   : ((c.atm && c.atm.case) || "—");
      chip.className = "chip warn"; chip.textContent = "reference CT";
      chip.title = (c.atm && c.atm.pairing) || "";
    } else if (S.mode === "recon" && S.ply) {
      name.textContent = `${c.id} · delivered mesh`;
      chip.className = "chip ok"; chip.textContent = "this patient";
      chip.title = `${S.ply.source_file} — coloured airway reconstruction`;
    } else if (S.recon) {
      name.textContent = `${c.id} · ${S.recon.engine}`;
      chip.className = "chip " + (S.recon.engine === "colmap" ? "ok" : "warn");
      chip.textContent = S.recon.engine === "colmap" ? "this patient" : "recovered";
      chip.title = S.recon.engine === "colmap"
        ? "COLMAP SfM + dense MVS from this clip"
        : "recovered by the MASt3R front-end — lower confidence than COLMAP";
    } else {
      name.textContent = `${c.id} · no reconstruction`;
      chip.className = "chip stop"; chip.textContent = "unavailable";
    }
    const prov = $("#provenance");
    if (S.mode === "atm") {
      prov.className = "provenance"; prov.style.display = "";
      prov.innerHTML = `<b>Reference CT</b> · ATM'22 is public adult thoracic CT — `
        + `a different subject from this clip`;
    } else if (S.mode === "recon" && S.ply) {
      const d = S.ply.delivered || {}, r = S.ply.rendered || {};
      prov.className = "provenance real"; prov.style.display = "";
      prov.innerHTML = `<b>Delivered reconstruction</b> · ${S.ply.source_file} · `
        + `${(d.faces || 0).toLocaleString()} faces decimated to `
        + `${(r.faces || 0).toLocaleString()} for the browser · per-vertex colour `
        + `from the endoscopic frames · up to scale`;
    } else if (S.recon) {
      prov.className = "provenance real"; prov.style.display = "";
      prov.innerHTML = `<b>${S.recon.engine === "colmap" ? "COLMAP" : "MASt3R"}</b> · `
        + `${S.recon.n_frames_reg} frames registered · up to scale`;
    } else prov.style.display = "none";
  }

  function renderHeader() {
    const c = kase(); if (!c) return;
    $("#mRegion").textContent = c.region || "—";
    $("#mRecon").textContent = c.reconstruction || "—";
    $("#mVideo").textContent = c.source_video || "—";
    $("#mAtm").textContent = (c.atm && c.atm.case) || "—";
    const st = STATUS[c.reliability] || STATUS.review;
    $("#mRel").innerHTML = `<span class="chip ${st.chip}">${st.word}</span>`;
    $("#statusDot").className = "dot " + st.dot;
    $("#statusText").textContent = `${c.label || c.id} · ${st.word}`;
    $("#stageChip").className = "chip " + st.chip;
    $("#stageChip").textContent = st.word;
    const f = (c.findings && c.findings[0]) || {};
    $("#findTitle").textContent = f.title || "No finding recorded";
    const fs = STATUS[f.status] || STATUS.review;
    $("#findChip").className = "chip " + fs.chip;
    $("#findChip").textContent = fs.word;
    $("#findNote").textContent = f.text || "No interpretation is attached yet.";
  }

  /** A tab that needs a reconstruction, on a clip that has none, draws nothing. */
  function applySuppression() {
    const off = MODES[S.mode].needsRecon && !S.recon
                && !(S.mode === "recon" && S.ply);
    const box = $("#nogeo");
    box.hidden = !off;
    if (off) {
      const c = kase();
      // "still loading" and "there is none" are different states, and calling the
      // first one the second is how a slow fetch gets mistaken for a failed clip
      if (S.reconLoading) {
        $("#nogeoTitle").textContent = "Loading reconstruction…";
        $("#nogeoNote").textContent =
          `Fetching the recovered surface for ${(c && c.id) || "this clip"}.`;
      } else {
        $("#nogeoTitle").textContent = "No reconstruction for this clip";
        $("#nogeoNote").textContent =
          `${(c && c.reconstruction) || "Not reconstructed"} — nothing is drawn here on `
          + `purpose. The CT airway tree tab still works; it is reference anatomy, `
          + `not this clip.`;
      }
      clearScene();
    }
    return off;
  }

  function renderMode() {
    const m = MODES[S.mode];
    $("#stageTitle").textContent = "Endoscopy, airway tree and CT";
    $$(".modebar button").forEach((b) =>
      b.classList.toggle("active", b.dataset.mode === S.mode));
    const flow = $("#flow"); flow.innerHTML = "";
    FLOW.forEach((s, i) => {
      if (i) flow.appendChild(el("span", "sep", "→"));
      flow.appendChild(el("span", "step" + (i < m.step ? " on" : ""), s));
    });
    // MUST re-render: the metric cards are mode-dependent (CT tab shows the KG
    // phenotypes, clip tabs show the clip measurement). Without this the ATM
    // numbers stayed on screen after switching to Reconstruction and read as if
    // they described the clip.
    renderMetrics(); renderD3Header(); renderPlanning();
    if (!applySuppression()) rebuild();
    drawProfile();
    if (S.mode === "planning") setTimeout(() => {
      const b = $("#planBlock"); if (b) b.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }, 70);
  }

  function syncRange(input) {
    const min = +input.min || 0, max = +input.max || 1;
    input.style.setProperty("--fill",
      (max > min ? ((+input.value - min) / (max - min)) * 100 : 0) + "%");
  }

  function loadCase() {
    const c = kase(); if (!c) return;
    S.expand = 0; S.plan = 0; S.selectedRing = null; S.chainIdx = 0;
    $("#expand").value = 0; syncRange($("#expand")); $("#expandVal").textContent = "0%";
    renderCases(); renderHeader(); renderEvidence(); renderMetrics(); renderChain();
    wireVideo(c); wireCT(c);
    resize();
    loadAtm(c); loadRecon(c); loadPly(c);
    renderMode();
  }

  /* ---------------------------------------------------------- events -- */
  $$(".modebar button").forEach((b) =>
    b.addEventListener("click", () => { S.mode = b.dataset.mode; renderMode(); }));
  $$(".vtool[data-layer]").forEach((b) =>
    b.addEventListener("click", () => {
      const k = b.dataset.layer;
      S.layers[k] = !S.layers[k];
      b.classList.toggle("on", S.layers[k]);
      applyLayers();
    }));
  const resetView = () => {
    Object.assign(orbit, { theta: HOME.theta, phi: HOME.phi, radius: HOME.radius });
    orbit.target.copy(HOME.target); applyCamera();
  };
  $("#resetView").addEventListener("click", () => { S.spin = false; syncSpin(); resetView(); });
  $("#spinBtn").addEventListener("click", () => { S.spin = !S.spin; syncSpin(); });
  $("#expand").addEventListener("input", (e) => {
    S.expand = +e.target.value; syncRange(e.target);
    $("#expandVal").textContent = S.expand + "%";
    rebuild(); updateCompare(); updatePlanNote();
  });

  const helpScrim = $("#helpScrim");
  const toggleHelp = (on) => helpScrim.classList.toggle("show", on);
  $("#helpBtn").addEventListener("click", () => toggleHelp(true));
  helpScrim.addEventListener("click", (e) => { if (e.target === helpScrim) toggleHelp(false); });

  addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" && e.key !== "Escape") return;
    const k = e.key.toLowerCase();
    if (k === "escape") return toggleHelp(false);
    if (k === "?" || (k === "/" && e.shiftKey))
      return toggleHelp(!helpScrim.classList.contains("show"));
    const modes = ["atm", "recon", "lumen", "planning"];
    if ("1234".includes(k)) { S.mode = modes[+k - 1]; renderMode(); return; }
    if (k === "arrowdown" || k === "j") { S.caseIdx = (S.caseIdx + 1) % PAYLOAD.cases.length; loadCase(); }
    if (k === "arrowup" || k === "k") {
      S.caseIdx = (S.caseIdx - 1 + PAYLOAD.cases.length) % PAYLOAD.cases.length; loadCase(); }
    if (k === "l") clickTool("lumen");
    if (k === "c") clickTool("centerline");
    if (k === "g") clickTool("rings");
    if (k === "r") { S.spin = false; syncSpin(); resetView(); }
    if (k === "t") { S.spin = !S.spin; syncSpin(); }
    if (k === " ") { e.preventDefault(); const v = $("#vid"); v.paused ? v.play() : v.pause(); }
  });
  const clickTool = (n) => { const b = document.querySelector(`.vtool[data-layer="${n}"]`);
    if (b) b.click(); };

  /* ----------------------------------------------------------- boot --- */
  [["1 / 2 / 3 / 4", "CT tree · Reconstruction · Lumen · Planning"],
   ["↑ / ↓", "Previous / next case"], ["Space", "Play the clip"],
   ["L", "Surface"], ["C", "Centerline"], ["G", "Rings"], ["R", "Reset view"],
   ["T", "Turntable spin"], ["Drag / shift-drag", "Orbit 360° / pan"],
   ["Wheel", "Zoom, right inside the lumen"],
   ["Click a ring", "Its measurement"], ["?", "This panel"]]
    .forEach(([k, d]) => {
      const r = el("div", "keyrow");
      r.appendChild(el("span", null, d)); r.appendChild(el("span", "kbd", k));
      $("#keyList").appendChild(r);
    });
  $("#helpFoot").textContent = PAYLOAD.disclaimer || "";
  $("#brandTitle").textContent = (PAYLOAD.study && PAYLOAD.study.title) || "Airway Digital Twin";
  $("#brandSub").textContent = (PAYLOAD.study && PAYLOAD.study.subtitle) || "";
  $("#cohortChip").textContent = (PAYLOAD.study && PAYLOAD.study.cohort) || "cohort";
  $("#disclaim").textContent = PAYLOAD.disclaimer || "";

  window.__ATW = { S, root, camera, orbit, info: () => ({
    mode: S.mode, children: root.children.length,
    atm: !!S.atm, recon: S.recon ? S.recon.engine : null,
    rings: ringMeshes.length, radius: +orbit.radius.toFixed(3),
    canvas: [renderer.domElement.width, renderer.domElement.height] }) };

  if (!PAYLOAD.cases.length) {
    $("#paneClinical").innerHTML =
      `<div class="empty-state"><div class="inner"><h3>No cases in the payload yet</h3>
       <p class="note">Run <code>python build_airway_twin_payload.py</code>.</p></div></div>`;
  } else {
    mountCanvasOnce();
    loadCase();
  }
  function mountCanvasOnce() { $("#atmSlot").appendChild(glhost); resize(); }
})();
