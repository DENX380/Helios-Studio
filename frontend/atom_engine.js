(function () {
  const ATOM_THEMES = {
    helios: {
      light: false,
      coreInner: "#E0F2FE",
      coreMid: "#38BDF8",
      coreOuter: "#6366F1",
      orbitFront: "rgba(56, 189, 248, 0.38)",
      orbitBack: "rgba(99, 102, 241, 0.14)",
      halo0: "rgba(56, 189, 248, 0.22)",
      halo1: "rgba(99, 102, 241, 0.06)",
      gyro: false,
      labelBg: "rgba(7, 15, 30, 0.88)",
      labelBorder: "rgba(56, 189, 248, 0.45)",
      labelText: "#E0F2FE",
      nucleusText: "#FFFFFF",
      nucleusSub: "#BAE6FD",
      dust: "rgba(125, 211, 252, 0.34)"
    },
    singularity: {
      light: false,
      coreInner: "#FFF3D6",
      coreMid: "#FF4D1A",
      coreOuter: "#FF1E42",
      orbitFront: "rgba(255, 79, 55, 0.44)",
      orbitBack: "rgba(255, 30, 66, 0.16)",
      halo0: "rgba(255, 46, 76, 0.24)",
      halo1: "rgba(255, 90, 40, 0.06)",
      gyro: true,
      labelBg: "rgba(20, 9, 12, 0.92)",
      labelBorder: "rgba(255, 79, 55, 0.56)",
      labelText: "#FFE8E5",
      nucleusText: "#FFFFFF",
      nucleusSub: "#FFC2B4",
      dust: "rgba(255, 110, 75, 0.34)"
    },
    aura: {
      light: true,
      coreInner: "#FFFFFF",
      coreMid: "#38BDF8",
      coreOuter: "#8B5CF6",
      orbitFront: "rgba(14, 165, 233, 0.44)",
      orbitBack: "rgba(139, 92, 246, 0.18)",
      halo0: "rgba(56, 189, 248, 0.24)",
      halo1: "rgba(139, 92, 246, 0.08)",
      gyro: false,
      labelBg: "rgba(255, 255, 255, 0.92)",
      labelBorder: "rgba(14, 165, 233, 0.45)",
      labelText: "#0F172A",
      nucleusText: "#0F172A",
      nucleusSub: "#0369A1",
      dust: "rgba(99, 102, 241, 0.26)"
    }
  };

  const TYPE_COLORS = {
    THINK: "#38BDF8",
    SCAN: "#22D3EE",
    READ: "#38BDF8",
    PATCH: "#A78BFA",
    SHELL: "#F59E0B",
    MCP: "#34D399",
    SWARM: "#F472B6",
    TRAIN: "#FB7185",
    MERGE: "#C084FC",
    ARTIFACT: "#2DD4BF",
    STANDBY: "#60A5FA"
  };

  const ORBIT_PLANES = [
    { rx: 0.98, ry: 0.44, tiltX: 1.06, tiltY: 0.22, tiltZ: 0.32 },
    { rx: 1.0, ry: 0.46, tiltX: -0.92, tiltY: 0.36, tiltZ: -0.68 },
    { rx: 1.03, ry: 0.48, tiltX: 0.42, tiltY: -1.04, tiltZ: 1.02 },
    { rx: 0.84, ry: 0.4, tiltX: -0.52, tiltY: -0.78, tiltZ: -1.35 }
  ];

  const STANDBY_NODES = [
    { id: "__idle_1", type: "STANDBY", name: "Нейроядро · готово", orbitIndex: 0, progress: 100, status: "STANDBY" },
    { id: "__idle_2", type: "MCP", name: "Инструменты · активны", orbitIndex: 1, progress: 100, status: "STANDBY" },
    { id: "__idle_3", type: "TRAIN", name: "Лаборатория · онлайн", orbitIndex: 2, progress: 100, status: "STANDBY" }
  ];

  class AtomRenderer {
    constructor(canvas, onSelectProcess) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.onSelectProcess = onSelectProcess;
      this.theme = "helios";
      this.processes = [];
      this.selectedId = null;
      this.hoveredId = null;
      this.paused = false;
      this.overdrive = false;
      this.tps = 0;
      this.ctxPct = 8;
      this.waitingCount = 0;
      this.energySurge = 0.2;
      this.time = 0;
      this.width = 500;
      this.height = 500;
      this.dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.pointer = { x: 0, y: 0, tx: 0, ty: 0 };
      this.angles = new Map();
      this.screenPos = new Map();
      this.shockwaves = [];

      this.quarks = Array.from({ length: 48 }, (_, i) => ({
        theta: Math.random() * Math.PI * 2,
        phi: Math.acos(2 * Math.random() - 1),
        radius: 0.35 + Math.random() * 0.65,
        speed: (0.015 + Math.random() * 0.025) * (i % 2 === 0 ? 1 : -1),
        size: 1.4 + Math.random() * 2.1
      }));

      this.dust = Array.from({ length: 56 }, () => ({
        x: Math.random(),
        y: Math.random(),
        r: 0.7 + Math.random() * 1.4,
        vx: (Math.random() - 0.5) * 0.00024,
        vy: (Math.random() - 0.5) * 0.00024
      }));

      this._bindEvents();
      this._resize();
      new ResizeObserver(() => this._resize()).observe(this.canvas.parentElement);
      requestAnimationFrame(() => this._loop());
    }

    _resize() {
      const parent = this.canvas.parentElement;
      if (!parent) return;
      const rect = parent.getBoundingClientRect();
      const nextCssW = Math.max(260, Math.round(rect.width));
      const nextCssH = Math.max(280, Math.round(rect.height));
      const nextDpr = Math.min(window.devicePixelRatio || 1, 2);
      const nextBufW = Math.round(nextCssW * nextDpr);
      const nextBufH = Math.round(nextCssH * nextDpr);
      if (nextBufW === this.canvas.width && nextBufH === this.canvas.height && nextDpr === this.dpr) {
        return;
      }
      this.width = nextCssW;
      this.height = nextCssH;
      this.dpr = nextDpr;
      this.canvas.width = nextBufW;
      this.canvas.height = nextBufH;
      this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      this._renderOnce(false);
    }

    _bindEvents() {
      this.canvas.addEventListener("mousemove", (e) => {
        const rect = this.canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        this.pointer.tx = (mx / rect.width - 0.5) * 2;
        this.pointer.ty = (my / rect.height - 0.5) * 2;
        let hit = null;
        let best = 30;
        this.screenPos.forEach((pos, id) => {
          if (id.startsWith("__idle_")) return;
          const d = Math.hypot(mx - pos.x, my - pos.y);
          if (d < best) {
            best = d;
            hit = id;
          }
        });
        this.hoveredId = hit;
        this.canvas.style.cursor = hit ? "pointer" : "default";
      });

      this.canvas.addEventListener("mouseleave", () => {
        this.pointer.tx = 0;
        this.pointer.ty = 0;
        this.hoveredId = null;
      });

      this.canvas.addEventListener("click", (e) => {
        const rect = this.canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        let hit = null;
        let best = 36;
        this.screenPos.forEach((pos, id) => {
          if (id.startsWith("__idle_")) return;
          const d = Math.hypot(mx - pos.x, my - pos.y);
          if (d < best) {
            best = d;
            hit = id;
          }
        });
        if (hit) {
          this.selectedId = hit;
          const p = this.processes.find((x) => x.id === hit);
          this.emitShockwave((p && TYPE_COLORS[p.type]) || ATOM_THEMES[this.theme].coreMid);
          if (this.onSelectProcess) this.onSelectProcess(hit);
        } else {
          const cx = this.width / 2;
          const cy = this.height / 2;
          if (Math.hypot(mx - cx, my - cy) < 64) {
            this.surge(0.75);
            this.emitShockwave(ATOM_THEMES[this.theme].coreMid);
          }
        }
      });
    }

    setTheme(theme) {
      if (ATOM_THEMES[theme]) {
        this.theme = theme;
        this.emitShockwave(ATOM_THEMES[theme].coreMid);
      }
    }

    setProcesses(list) {
      this.processes = Array.isArray(list) ? list : [];
      this.processes.forEach((p, idx) => {
        if (!this.angles.has(p.id)) {
          this.angles.set(p.id, (idx * 1.9 + Math.random() * 1.2) % (Math.PI * 2));
        }
      });
      this.waitingCount = this.processes.filter((p) => p.status === "WAITING").length;
    }

    setSelected(id) {
      this.selectedId = id;
    }

    setTelemetry(tps, ctxPct) {
      if (typeof tps === "number") this.tps = tps;
      if (typeof ctxPct === "number") this.ctxPct = ctxPct;
    }

    surge(amount = 0.85) {
      this.energySurge = Math.min(1.6, this.energySurge + amount);
    }

    emitShockwave(color) {
      this.shockwaves.push({
        r: 44,
        maxR: Math.min(this.width, this.height) * 0.48,
        alpha: 0.86,
        color: color || ATOM_THEMES[this.theme].coreMid
      });
    }

    _rotate3D(x, y, z, ax, ay, az) {
      const y1 = y * Math.cos(ax) - z * Math.sin(ax);
      const z1 = y * Math.sin(ax) + z * Math.cos(ax);
      const x2 = x * Math.cos(ay) + z1 * Math.sin(ay);
      const z2 = -x * Math.sin(ay) + z1 * Math.cos(ay);
      const x3 = x2 * Math.cos(az) - y1 * Math.sin(az);
      const y3 = x2 * Math.sin(az) + y1 * Math.cos(az);
      return { x: x3, y: y3, z: z2 };
    }

    _project(pt, cx, cy) {
      const fov = 760;
      const scale = fov / (fov - pt.z);
      return { x: cx + pt.x * scale, y: cy + pt.y * scale, z: pt.z, scale };
    }

    _orbitPoint(plane, angle, radius) {
      const lx = Math.cos(angle) * radius * plane.rx;
      const ly = Math.sin(angle) * radius * plane.ry;
      const p1 = this._rotate3D(lx, ly, 0, plane.tiltX, plane.tiltY, plane.tiltZ + this.time * 0.08);
      return this._rotate3D(p1.x, p1.y, p1.z, this.pointer.y * 0.34, this.pointer.x * 0.4, 0);
    }

    _drawPill(x, y, w, h, r) {
      const c = this.ctx;
      c.beginPath();
      c.moveTo(x + r, y);
      c.lineTo(x + w - r, y);
      c.quadraticCurveTo(x + w, y, x + w, y + r);
      c.lineTo(x + w, y + h - r);
      c.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
      c.lineTo(x + r, y + h);
      c.quadraticCurveTo(x, y + h, x, y + h - r);
      c.lineTo(x, y + r);
      c.quadraticCurveTo(x, y, x + r, y);
      c.closePath();
    }

    _drawOrbitHalf(plane, radius, cx, cy, isBack, cfg) {
      const c = this.ctx;
      const steps = 88;
      c.save();
      c.lineWidth = isBack ? 1.0 : 1.75;
      c.strokeStyle = isBack ? cfg.orbitBack : cfg.orbitFront;
      let drawing = false;
      c.beginPath();
      for (let i = 0; i <= steps; i++) {
        const a = (i / steps) * Math.PI * 2;
        const p3 = this._orbitPoint(plane, a, radius);
        const match = isBack ? p3.z < 0 : p3.z >= 0;
        const pr = this._project(p3, cx, cy);
        if (match) {
          if (!drawing) {
            c.moveTo(pr.x, pr.y);
            drawing = true;
          } else {
            c.lineTo(pr.x, pr.y);
          }
        } else {
          drawing = false;
        }
      }
      c.stroke();
      c.restore();
    }

    _drawGyro(cx, cy, radius, hazard) {
      const c = this.ctx;
      c.save();
      c.translate(cx, cy);
      c.rotate(this.time * 0.22);
      c.strokeStyle = hazard ? "rgba(245, 158, 11, 0.6)" : "rgba(255, 79, 55, 0.36)";
      c.lineWidth = 1.4;
      for (let i = 0; i < 4; i++) {
        const a0 = i * (Math.PI / 2) + 0.14;
        const a1 = (i + 1) * (Math.PI / 2) - 0.14;
        c.beginPath();
        c.arc(0, 0, radius, a0, a1);
        c.stroke();
      }
      for (let i = 0; i < 36; i++) {
        const a = (i / 36) * Math.PI * 2;
        const inner = i % 3 === 0 ? radius - 9 : radius - 4;
        c.beginPath();
        c.moveTo(Math.cos(a) * inner, Math.sin(a) * inner);
        c.lineTo(Math.cos(a) * radius, Math.sin(a) * radius);
        c.strokeStyle = i % 9 === 0 ? "rgba(255, 120, 80, 0.78)" : "rgba(255, 79, 55, 0.25)";
        c.stroke();
      }
      c.restore();
    }

    _drawNucleus(cx, cy, baseRadius, activeRunning, cfg) {
      const c = this.ctx;
      const nucleusR = Math.max(46, Math.min(66, baseRadius * 0.29));
      const pulse = 1 + Math.sin(this.time * 3.4) * 0.04 + this.energySurge * 0.06;
      const r = nucleusR * pulse;

      const glow = c.createRadialGradient(cx, cy, r * 0.15, cx, cy, r * 2.2);
      glow.addColorStop(0, cfg.coreInner);
      glow.addColorStop(0.32, cfg.coreMid);
      glow.addColorStop(0.68, cfg.coreOuter);
      glow.addColorStop(1, "transparent");
      c.save();
      c.globalAlpha = cfg.light ? 0.42 : 0.72;
      c.fillStyle = glow;
      c.beginPath();
      c.arc(cx, cy, r * 2.2, 0, Math.PI * 2);
      c.fill();
      c.restore();

      const sphereGrad = c.createRadialGradient(cx - r * 0.26, cy - r * 0.26, r * 0.1, cx, cy, r);
      if (cfg.light) {
        sphereGrad.addColorStop(0, "rgba(255, 255, 255, 0.96)");
        sphereGrad.addColorStop(0.55, "rgba(224, 242, 254, 0.88)");
        sphereGrad.addColorStop(1, "rgba(196, 181, 253, 0.65)");
      } else {
        sphereGrad.addColorStop(0, cfg.coreInner);
        sphereGrad.addColorStop(0.38, cfg.coreMid);
        sphereGrad.addColorStop(0.84, "rgba(10, 18, 35, 0.92)");
        sphereGrad.addColorStop(1, cfg.coreOuter);
      }
      c.save();
      c.fillStyle = sphereGrad;
      c.beginPath();
      c.arc(cx, cy, r, 0, Math.PI * 2);
      c.fill();
      c.strokeStyle = cfg.light ? "rgba(255,255,255,0.95)" : cfg.coreMid;
      c.lineWidth = 1.5;
      c.stroke();
      c.restore();

      this.quarks.forEach((q) => {
        if (!this.paused) q.theta += q.speed * (1 + this.energySurge);
        const qx = Math.sin(q.phi) * Math.cos(q.theta) * r * 0.74 * q.radius;
        const qy = Math.cos(q.phi) * r * 0.74 * q.radius;
        const qz = Math.sin(q.phi) * Math.sin(q.theta) * r * 0.74 * q.radius;
        const rp = this._rotate3D(qx, qy, qz, this.pointer.y * 0.5, this.pointer.x * 0.5, 0);
        const alpha = 0.2 + ((rp.z + r) / (2 * r)) * 0.62;
        c.fillStyle = cfg.light ? `rgba(14, 165, 233, ${alpha.toFixed(2)})` : `rgba(255, 255, 255, ${alpha.toFixed(2)})`;
        c.beginPath();
        c.arc(cx + rp.x, cy + rp.y, q.size, 0, Math.PI * 2);
        c.fill();
      });

      const pct = Math.max(0.04, this.ctxPct / 100);
      c.save();
      c.strokeStyle = this.waitingCount > 0 ? "#F59E0B" : cfg.coreMid;
      c.lineWidth = 3;
      c.lineCap = "round";
      c.beginPath();
      c.arc(cx, cy, r + 8, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * pct);
      c.stroke();
      c.restore();

      c.save();
      c.fillStyle = cfg.light ? "rgba(255, 255, 255, 0.78)" : "rgba(4, 10, 22, 0.74)";
      c.beginPath();
      c.arc(cx, cy, r * 0.62, 0, Math.PI * 2);
      c.fill();
      c.strokeStyle = cfg.light ? "rgba(14, 165, 233, 0.35)" : "rgba(255, 255, 255, 0.22)";
      c.lineWidth = 1;
      c.stroke();

      c.textAlign = "center";
      c.textBaseline = "middle";
      c.fillStyle = cfg.nucleusText;
      c.font = "700 11px 'JetBrains Mono', ui-monospace, monospace";
      const topLabel = this.waitingCount > 0 ? "ЖДЁТ ОТВЕТА" : (activeRunning > 0 ? `${activeRunning} В РАБОТЕ` : "ГОТОВО");
      c.fillText(topLabel, cx, cy - 7);
      c.fillStyle = cfg.nucleusSub;
      c.font = "600 10.5px 'JetBrains Mono', ui-monospace, monospace";
      const subLabel = this.tps > 0 ? `${this.tps} ток/с` : `контекст ${this.ctxPct}%`;
      c.fillText(subLabel, cx, cy + 10);
      c.restore();
    }

    _drawElectron(item, baseRadius, cx, cy, cfg) {
      const c = this.ctx;
      const { proc, plane, angle, proj } = item;
      const baseColor = TYPE_COLORS[proc.type] || TYPE_COLORS.SCAN;
      const color = proc.status === "WAITING" ? "#F59E0B" : (proc.status === "ERROR" ? "#FB7185" : (proc.status === "DONE" ? "#34D399" : baseColor));
      const isSelected = proc.id === this.selectedId;
      const isHovered = proc.id === this.hoveredId;
      const isIdle = proc.status === "STANDBY";
      const depthAlpha = proj.z < 0 ? 0.56 : 1.0;

      if (proc.status === "RUNNING" || isSelected) {
        c.save();
        c.strokeStyle = color;
        c.globalAlpha = isSelected ? 0.65 : 0.3;
        c.lineWidth = isSelected ? 1.8 : 1.1;
        c.setLineDash([4, 4]);
        c.beginPath();
        c.moveTo(cx, cy);
        c.lineTo(proj.x, proj.y);
        c.stroke();
        c.restore();
      }

      const trailLen = isIdle ? 8 : 14;
      for (let t = 1; t <= trailLen; t++) {
        const ta = angle - t * 0.062;
        const tp3 = this._orbitPoint(plane, ta, baseRadius);
        const tpr = this._project(tp3, cx, cy);
        const frac = 1 - t / trailLen;
        c.save();
        c.fillStyle = color;
        c.globalAlpha = frac * (isIdle ? 0.24 : 0.42) * depthAlpha;
        c.beginPath();
        c.arc(tpr.x, tpr.y, (2.6 + frac * 4.2) * tpr.scale, 0, Math.PI * 2);
        c.fill();
        c.restore();
      }

      const orbR = (isSelected ? 11.5 : (isHovered ? 10.5 : (isIdle ? 6.5 : 8.5))) * proj.scale;

      c.save();
      c.globalAlpha = depthAlpha;
      const eGlow = c.createRadialGradient(proj.x, proj.y, 1, proj.x, proj.y, orbR * 2.8);
      eGlow.addColorStop(0, color);
      eGlow.addColorStop(1, "transparent");
      c.fillStyle = eGlow;
      c.beginPath();
      c.arc(proj.x, proj.y, orbR * 2.8, 0, Math.PI * 2);
      c.fill();

      c.fillStyle = "#FFFFFF";
      c.beginPath();
      c.arc(proj.x, proj.y, orbR * 0.5, 0, Math.PI * 2);
      c.fill();

      c.strokeStyle = color;
      c.lineWidth = 2.3;
      const prog = Math.max(0.08, Math.min(1, (proc.progress || 0) / 100));
      c.beginPath();
      c.arc(proj.x, proj.y, orbR + 3, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * prog);
      c.stroke();

      if (isSelected || isHovered) {
        const retR = orbR + 10;
        c.strokeStyle = color;
        c.lineWidth = 1.6;
        for (let k = 0; k < 4; k++) {
          const a = this.time * (isSelected ? 1.5 : 0.8) + k * (Math.PI / 2);
          c.beginPath();
          c.arc(proj.x, proj.y, retR, a - 0.36, a + 0.36);
          c.stroke();
        }
      }

      const labelText = isIdle ? proc.name : `${proc.name} · ${Math.round(proc.progress || 0)}%`;
      c.font = "600 10.5px 'JetBrains Mono', ui-monospace, monospace";
      const tw = c.measureText(labelText).width;
      const pw = tw + 18;
      const ph = 21;
      let placeRight = proj.x >= cx;
      if (!placeRight && proj.x - (pw + orbR + 11) < 8) placeRight = true;
      if (placeRight && proj.x + orbR + 11 + pw > this.width - 8) placeRight = false;
      const ox = placeRight ? orbR + 11 : -(pw + orbR + 11);
      const px = Math.max(8, Math.min(this.width - pw - 8, proj.x + ox));
      const py = Math.max(46, Math.min(this.height - ph - 48, proj.y - ph / 2));

      this._drawPill(px, py, pw, ph, 7);
      c.fillStyle = cfg.labelBg;
      c.fill();
      c.strokeStyle = isSelected ? color : cfg.labelBorder;
      c.lineWidth = isSelected ? 1.5 : 1;
      c.stroke();

      c.fillStyle = color;
      c.beginPath();
      c.arc(px + 9, py + ph / 2, 3, 0, Math.PI * 2);
      c.fill();

      c.fillStyle = cfg.labelText;
      c.textBaseline = "middle";
      c.textAlign = "left";
      c.fillText(labelText, px + 16, py + ph / 2 + 0.5);
      c.restore();
    }

    _loop() {
      this._renderOnce(true);
      requestAnimationFrame(() => this._loop());
    }

    _renderOnce(advanceTime) {
      const cfg = ATOM_THEMES[this.theme];
      const c = this.ctx;
      c.clearRect(0, 0, this.width, this.height);

      this.pointer.x += (this.pointer.tx - this.pointer.x) * 0.06;
      this.pointer.y += (this.pointer.ty - this.pointer.y) * 0.06;
      if (advanceTime) {
        this.energySurge = Math.max(0.14, this.energySurge * 0.992);
      }

      const list = this.processes.length > 0 ? this.processes : STANDBY_NODES;
      const activeRunning = this.processes.filter((p) => p.status === "RUNNING").length;
      const speedMult = (!advanceTime || this.paused) ? 0 : (this.overdrive ? 1.7 : 1.0) * (1 + this.energySurge * 0.55);

      if (advanceTime && !this.paused) {
        this.time += 0.016 * (1 + this.energySurge * 0.35);
      }

      const cx = this.width / 2;
      const cy = this.height / 2;
      const baseRadius = Math.min(this.width, this.height) * 0.37;

      this.dust.forEach((d) => {
        d.x = (d.x + d.vx + 1) % 1;
        d.y = (d.y + d.vy + 1) % 1;
        c.fillStyle = cfg.dust;
        c.beginPath();
        c.arc(d.x * this.width, d.y * this.height, d.r, 0, Math.PI * 2);
        c.fill();
      });

      const halo = c.createRadialGradient(cx, cy, 10, cx, cy, baseRadius * 1.25);
      halo.addColorStop(0, cfg.halo0);
      halo.addColorStop(0.55, cfg.halo1);
      halo.addColorStop(1, "transparent");
      c.fillStyle = halo;
      c.beginPath();
      c.arc(cx, cy, baseRadius * 1.25, 0, Math.PI * 2);
      c.fill();

      if (cfg.gyro) {
        this._drawGyro(cx, cy, baseRadius * 1.12, this.waitingCount > 0);
      } else {
        c.save();
        c.strokeStyle = cfg.orbitBack;
        c.lineWidth = 1;
        c.setLineDash([4, 8]);
        c.beginPath();
        c.arc(cx, cy, baseRadius * 1.1, 0, Math.PI * 2);
        c.stroke();
        c.restore();
      }

      if (this.waitingCount > 0) {
        const pulse = 0.45 + 0.35 * Math.sin(this.time * 4.5);
        c.save();
        c.strokeStyle = `rgba(245, 158, 11, ${pulse.toFixed(2)})`;
        c.lineWidth = 2.2;
        c.setLineDash([14, 8]);
        c.beginPath();
        c.arc(cx, cy, baseRadius * 1.17, this.time * 0.5, this.time * 0.5 + Math.PI * 2);
        c.stroke();
        c.restore();
      }

      ORBIT_PLANES.forEach((pl) => this._drawOrbitHalf(pl, baseRadius, cx, cy, true, cfg));

      this.screenPos.clear();
      const projected = list.map((proc, idx) => {
        const plane = ORBIT_PLANES[(proc.orbitIndex || idx) % ORBIT_PLANES.length];
        let angle = this.angles.get(proc.id);
        if (angle === undefined) {
          angle = idx * 2.1;
          this.angles.set(proc.id, angle);
        }
        if (!this.paused) {
          const slowHover = this.hoveredId === proc.id ? 0.2 : 1;
          const baseSpd = proc.status === "STANDBY" ? 0.007 : (proc.status === "RUNNING" ? 0.017 : (proc.status === "WAITING" ? 0.004 : 0.008));
          angle += baseSpd * speedMult * slowHover;
          this.angles.set(proc.id, angle);
        }
        const p3 = this._orbitPoint(plane, angle, baseRadius);
        const proj = this._project(p3, cx, cy);
        this.screenPos.set(proc.id, proj);
        return { proc, plane, angle, proj };
      });

      projected
        .filter((e) => e.proj.z < 0)
        .sort((a, b) => a.proj.z - b.proj.z)
        .forEach((e) => this._drawElectron(e, baseRadius, cx, cy, cfg));

      this._drawNucleus(cx, cy, baseRadius, activeRunning, cfg);

      ORBIT_PLANES.forEach((pl) => this._drawOrbitHalf(pl, baseRadius, cx, cy, false, cfg));

      projected
        .filter((e) => e.proj.z >= 0)
        .sort((a, b) => a.proj.z - b.proj.z)
        .forEach((e) => this._drawElectron(e, baseRadius, cx, cy, cfg));

      for (let i = this.shockwaves.length - 1; i >= 0; i--) {
        const sw = this.shockwaves[i];
        sw.r += 4.2;
        sw.alpha *= 0.94;
        c.save();
        c.strokeStyle = sw.color;
        c.globalAlpha = sw.alpha;
        c.lineWidth = 2.2;
        c.beginPath();
        c.arc(cx, cy, sw.r, 0, Math.PI * 2);
        c.stroke();
        c.restore();
        if (sw.r > sw.maxR || sw.alpha < 0.03) this.shockwaves.splice(i, 1);
      }
    }
  }

  window.AtomRenderer = AtomRenderer;
  window.ATOM_TYPE_COLORS = TYPE_COLORS;
})();
