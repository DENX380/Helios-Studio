(function () {
  const THEMES = {
    helios: {
      bgTop: "#040814",
      bgBot: "#08142B",
      floorGrid: "rgba(56, 189, 248, 0.085)",
      slabFill: "rgba(15, 28, 56, 0.24)",
      slabStroke: "rgba(56, 189, 248, 0.22)",
      edgeIdle: "rgba(56, 189, 248, 0.14)",
      text: "#E2E8F0",
      muted: "#7A94B8",
      gpu: "#38BDF8",
      active: "#34D399",
      ram: "#F59E0B",
      ssd: "#A78BFA",
      cloud: "#60A5FA",
      standby: "#64748B",
      think: "#A78BFA",
      tool: "#FBBF24",
      err: "#FB7185",
      nodeCoreBg: "#061024",
      tooltipBg: "rgba(6, 12, 26, 0.96)",
      tooltipBorder: "rgba(56, 189, 248, 0.6)"
    },
    singularity: {
      bgTop: "#090406",
      bgBot: "#1B0B0D",
      floorGrid: "rgba(251, 146, 60, 0.09)",
      slabFill: "rgba(44, 16, 18, 0.26)",
      slabStroke: "rgba(251, 146, 60, 0.24)",
      edgeIdle: "rgba(251, 146, 60, 0.15)",
      text: "#FEF3C7",
      muted: "#B88476",
      gpu: "#FB923C",
      active: "#FACC15",
      ram: "#F43F5E",
      ssd: "#C084FC",
      cloud: "#38BDF8",
      standby: "#5B413D",
      think: "#E879F9",
      tool: "#34D399",
      err: "#EF4444",
      nodeCoreBg: "#1A080A",
      tooltipBg: "rgba(22, 8, 10, 0.96)",
      tooltipBorder: "rgba(251, 146, 60, 0.6)"
    },
    aura: {
      bgTop: "#EEF3FC",
      bgBot: "#DFE9F8",
      floorGrid: "rgba(37, 99, 235, 0.1)",
      slabFill: "rgba(255, 255, 255, 0.34)",
      slabStroke: "rgba(37, 99, 235, 0.22)",
      edgeIdle: "rgba(37, 99, 235, 0.16)",
      text: "#0F172A",
      muted: "#475569",
      gpu: "#2563EB",
      active: "#059669",
      ram: "#D97706",
      ssd: "#7C3AED",
      cloud: "#0284C7",
      standby: "#94A3B8",
      think: "#7C3AED",
      tool: "#D97706",
      err: "#DC2626",
      nodeCoreBg: "#FFFFFF",
      tooltipBg: "rgba(255, 255, 255, 0.97)",
      tooltipBorder: "rgba(37, 99, 235, 0.45)"
    }
  };

  const DEVICE_LABELS = {
    GPU_VRAM: "В GPU VRAM",
    CPU_RAM: "В ОЗУ (RAM / Offload)",
    SSD_MMAP: "Стриминг с NVMe SSD",
    CLOUD: "Облачный GPU",
    STANDBY: "На диске (ждёт запроса)"
  };

  const TYPE_COLORS = {
    THINK: "#A78BFA",
    SCAN: "#38BDF8",
    READ: "#22D3EE",
    PATCH: "#34D399",
    SHELL: "#F59E0B",
    TRAIN: "#FB7185",
    MERGE: "#C084FC",
    MCP: "#60A5FA",
    SWARM: "#818CF8",
    ARTIFACT: "#2DD4BF"
  };

  function hexToRgba(hex, a) {
    const clean = (hex || "#38BDF8").replace("#", "");
    const num = parseInt(clean.length === 3 ? clean.split("").map((c) => c + c).join("") : clean, 16);
    const r = (num >> 16) & 255;
    const g = (num >> 8) & 255;
    const b = num & 255;
    return `rgba(${r},${g},${b},${a})`;
  }

  class NeuralWeightEngine {
    constructor(canvas, onSelectNode) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.onSelectNode = onSelectNode || (() => {});
      this.themeName = "helios";
      this.theme = THEMES.helios;
      this.paused = false;
      this.overdrive = false;
      this.tps = 0;
      this.ctxPct = 8;
      this.topology = null;
      this.processes = [];
      this.neuralState = {
        stage: "IDLE",
        label: "Веса готовы к запросу",
        tps: 0,
        tokens: 0,
        tool: "",
        pulse: 0
      };

      this.cam = {
        yaw: -0.36,
        pitch: 0.24,
        targetYaw: -0.36,
        targetPitch: 0.24,
        zoom: 1.0,
        targetZoom: 1.0,
        autoOrbit: true,
        dragging: false,
        dragDist: 0,
        lastX: 0,
        lastY: 0
      };

      this.nodes3d = [];
      this.edges3d = [];
      this.slabs3d = [];
      this.dust3d = [];
      this.signals = [];
      this.waves = [];
      this.hoveredNode = null;
      this.selectedNodeId = null;
      this.mouse = { x: -999, y: -999 };
      this.t = 0;
      this.energy = 0.2;
      this.activeWavePos = -2;
      this.expertSeed = 0;
      this._w = 0;
      this._h = 0;
      this._dpr = 1;
      this._lastFrame = performance.now();

      this._initDust();
      this._bindEvents();
      this._resize();
      this._loop = this._loop.bind(this);
      requestAnimationFrame(this._loop);
    }

    _initDust() {
      this.dust3d = [];
      for (let i = 0; i < 46; i++) {
        this.dust3d.push({
          x: (Math.random() - 0.5) * 680,
          y: (Math.random() - 0.5) * 320,
          z: (Math.random() - 0.5) * 380,
          phase: Math.random() * Math.PI * 2,
          size: 0.9 + Math.random() * 1.5
        });
      }
    }

    resetCamera() {
      this.cam.targetYaw = -0.36;
      this.cam.targetPitch = 0.24;
      this.cam.targetZoom = 1.0;
      this.cam.autoOrbit = true;
    }

    setCameraAngle(yaw, pitch, zoom = 1.0) {
      this.cam.autoOrbit = false;
      this.cam.yaw = yaw;
      this.cam.targetYaw = yaw;
      this.cam.pitch = pitch;
      this.cam.targetPitch = pitch;
      this.cam.zoom = zoom;
      this.cam.targetZoom = zoom;
    }

    _bindEvents() {
      if (typeof ResizeObserver !== "undefined") {
        new ResizeObserver(() => this._resize()).observe(this.canvas);
      }
      window.addEventListener("resize", () => this._resize());

      this.canvas.addEventListener("mousedown", (e) => {
        if (e.button !== 0) return;
        this.cam.dragging = true;
        this.cam.dragDist = 0;
        this.cam.lastX = e.clientX;
        this.cam.lastY = e.clientY;
        this.canvas.style.cursor = "grabbing";
      });

      window.addEventListener("mousemove", (e) => {
        const rect = this.canvas.getBoundingClientRect();
        this.mouse.x = e.clientX - rect.left;
        this.mouse.y = e.clientY - rect.top;
        if (this.cam.dragging) {
          const dx = e.clientX - this.cam.lastX;
          const dy = e.clientY - this.cam.lastY;
          this.cam.lastX = e.clientX;
          this.cam.lastY = e.clientY;
          this.cam.dragDist += Math.hypot(dx, dy);
          if (this.cam.dragDist > 4) this.cam.autoOrbit = false;
          this.cam.targetYaw += dx * 0.0072;
          this.cam.targetPitch = Math.max(-0.85, Math.min(0.85, this.cam.targetPitch + dy * 0.0062));
        } else if (this.mouse.x >= 0 && this.mouse.x <= this._w && this.mouse.y >= 0 && this.mouse.y <= this._h) {
          this._updateHover();
        }
      });

      window.addEventListener("mouseup", () => {
        if (!this.cam.dragging) return;
        const wasClick = this.cam.dragDist < 6;
        this.cam.dragging = false;
        this._updateHover();
        if (wasClick && this.hoveredNode) {
          this.selectedNodeId = this.hoveredNode.id;
          this.onSelectNode(this.hoveredNode);
        }
      });

      this.canvas.addEventListener("mouseleave", () => {
        if (!this.cam.dragging) {
          this.mouse.x = -999;
          this.mouse.y = -999;
          this.hoveredNode = null;
          this.canvas.style.cursor = "grab";
        }
      });

      this.canvas.addEventListener("wheel", (e) => {
        e.preventDefault();
        const delta = e.deltaY > 0 ? -0.09 : 0.09;
        this.cam.targetZoom = Math.max(0.62, Math.min(1.85, this.cam.targetZoom + delta));
      }, { passive: false });

      this.canvas.addEventListener("dblclick", () => {
        this.resetCamera();
      });
    }

    _resize() {
      const rect = this.canvas.getBoundingClientRect();
      const w = Math.max(320, Math.round(rect.width));
      const h = Math.max(240, Math.round(rect.height));
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      if (w === this._w && h === this._h && dpr === this._dpr) return;
      this._w = w;
      this._h = h;
      this._dpr = dpr;
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
      this._rebuild3DLayout();
    }

    setTheme(name) {
      this.themeName = THEMES[name] ? name : "helios";
      this.theme = THEMES[this.themeName];
    }

    setProcesses(list) {
      this.processes = Array.isArray(list) ? list : [];
    }

    setSelected(id) {
      this.selectedNodeId = id;
    }

    setTelemetry(tps, ctxPct) {
      this.tps = Number(tps || 0);
      this.ctxPct = Number(ctxPct || 8);
    }

    setTopology(topo) {
      this.topology = topo || null;
      this._rebuild3DLayout();
    }

    setNeuralState(st) {
      if (!st) return;
      const prevPulse = this.neuralState.pulse || 0;
      this.neuralState = { ...this.neuralState, ...st };
      const stage = this.neuralState.stage || "IDLE";
      if (stage !== "IDLE" && stage !== "ERROR") {
        this.energy = Math.min(1.6, this.energy + 0.48);
        if ((st.pulse || 0) !== prevPulse) {
          this.expertSeed = (this.expertSeed + 1) % 997;
          this._spawnStageSignals(stage);
        }
      }
      if (stage === "PREFILL" || stage === "EMBED") {
        this.activeWavePos = 0;
      }
    }

    surge(amount = 0.6) {
      this.energy = Math.min(1.8, this.energy + amount);
      this._spawnStageSignals(this.neuralState.stage || "DECODE");
    }

    emitShockwave(color) {
      this.waves.push({ r: 24, maxR: 340, alpha: 0.72, color: color || this.theme.gpu });
    }

    _project(x, y, z) {
      const cy = Math.cos(this.cam.yaw);
      const sy = Math.sin(this.cam.yaw);
      const cp = Math.cos(this.cam.pitch);
      const sp = Math.sin(this.cam.pitch);

      const x1 = x * cy - z * sy;
      const z1 = x * sy + z * cy;
      const y2 = y * cp - z1 * sp;
      const z2 = y * sp + z1 * cp;

      const baseScale = Math.min(this._w / 720, this._h / 390) * this.cam.zoom;
      const fov = 760;
      const camDist = 740;
      const depth = Math.max(140, camDist + z2);
      const persp = (fov / depth) * baseScale;
      const depthNorm = Math.max(0, Math.min(1, 1 - (z2 + 340) / 720));

      return {
        sx: this._w * 0.5 + x1 * persp,
        sy: this._h * 0.53 + y2 * persp,
        pz: z2,
        scale: persp,
        depthAlpha: 0.42 + depthNorm * 0.58
      };
    }

    _rebuild3DLayout() {
      this.nodes3d = [];
      this.edges3d = [];
      this.slabs3d = [];
      const cols = (this.topology && this.topology.columns && this.topology.columns.length)
        ? this.topology.columns
        : this._fallbackColumns();

      const nCols = cols.length;
      const spanX = 460;
      const startX = -spanX * 0.5;
      const stepX = nCols > 1 ? spanX / (nCols - 1) : 0;

      const byCol = [];
      cols.forEach((col, ci) => {
        const x = startX + ci * stepX;
        const nodes = col.nodes || [];
        const cnt = nodes.length;
        const slabH = cnt >= 6 ? 104 : 88;
        const slabD = cnt >= 6 ? 82 : 70;

        this.slabs3d.push({
          ...col,
          colIdx: ci,
          x,
          halfH: slabH,
          halfD: slabD
        });

        const colNodes = [];
        nodes.forEach((n, ni) => {
          let y = 0;
          let z = 0;
          if (cnt <= 4) {
            const angles = [-0.65, 0.65, Math.PI - 0.65, Math.PI + 0.65];
            const ang = angles[ni % 4] + (ci % 2 === 0 ? 0.08 : -0.08);
            const ry = slabH * 0.68;
            const rz = slabD * 0.68;
            y = Math.sin(ang) * ry;
            z = Math.cos(ang) * rz;
          } else {
            const topHalf = ni < 3;
            const localIdx = topHalf ? ni : ni - 3;
            const localTotal = topHalf ? 3 : Math.max(1, cnt - 3);
            const tSpan = localTotal > 1 ? (localIdx / (localTotal - 1)) * 2 - 1 : 0;
            y = topHalf ? (-slabH * 0.52 + (localIdx === 1 ? -14 : 10)) : (slabH * 0.50 + (localIdx === 1 ? 14 : -10));
            z = tSpan * slabD * 0.72;
          }

          const item = {
            ...n,
            colIdx: ci,
            nodeIdx: ni,
            colTitle: col.title,
            x,
            y,
            z,
            r: n.kind === "router" || n.kind === "head" ? 9.5 : (n.kind === "attn" ? 9.0 : 7.6),
            activation: 0.08,
            proj: { sx: 0, sy: 0, pz: 0, scale: 1, depthAlpha: 1 }
          };
          this.nodes3d.push(item);
          colNodes.push(item);
        });
        byCol.push(colNodes);
      });

      for (let c = 0; c < byCol.length - 1; c++) {
        const srcList = byCol[c];
        const dstList = byCol[c + 1];
        srcList.forEach((s, si) => {
          dstList.forEach((d, di) => {
            const direct = si === di || Math.abs(si - di) <= 1 || s.kind === "router" || d.kind === "router" || d.kind === "attn";
            if (!direct && ((si + di + c) % 2 !== 0)) return;
            const weight = 0.25 + (((si * 7 + di * 13 + c * 5) % 10) / 14);
            const mx = (s.x + d.x) * 0.5;
            const my = (s.y + d.y) * 0.5 + ((si - di) * 6);
            const mz = (s.z + d.z) * 0.5 + (((si + di) % 2 === 0 ? 1 : -1) * 14);
            this.edges3d.push({ from: s, to: d, mx, my, mz, weight, colIdx: c });
          });
        });
      }
    }

    _fallbackColumns() {
      const mk = (id, title, nodes) => ({ id, title, subtitle: "", nodes });
      const cols = [
        mk("col_embed", "Вход · Embed", [
          { id: "e0", label: "Токенизатор", role: "BPE", device: "STANDBY", kind: "embed", quant: "FP16" },
          { id: "e1", label: "Embed", role: "dim 4096", device: "STANDBY", kind: "embed", quant: "Q4" },
          { id: "e2", label: "RoPE", role: "Positional", device: "STANDBY", kind: "rope", quant: "FP32" },
          { id: "e3", label: "Контекст", role: "KV", device: "STANDBY", kind: "kv", quant: "Q8" }
        ])
      ];
      for (let g = 0; g < 5; g++) {
        cols.push(mk("col_g" + g, `L${g * 6 + 1}–L${(g + 1) * 6}`, [
          { id: `g${g}_a`, label: "Attn", role: "QKV", device: "STANDBY", kind: "attn", quant: "Q4" },
          { id: `g${g}_k`, label: "KV-Кэш", role: "Cache", device: "STANDBY", kind: "kv", quant: "Q8" },
          { id: `g${g}_f1`, label: "FFN Gate", role: "MLP", device: "STANDBY", kind: "ffn", quant: "Q4" },
          { id: `g${g}_f2`, label: "FFN Down", role: "MLP", device: "STANDBY", kind: "ffn", quant: "Q4" }
        ]));
      }
      cols.push(mk("col_out", "Выход · Logits", [
        { id: "o0", label: "RMSNorm", role: "Norm", device: "STANDBY", kind: "norm", quant: "FP32" },
        { id: "o1", label: "LM Head", role: "Logits", device: "STANDBY", kind: "head", quant: "Q6_K" },
        { id: "o2", label: "Сэмплер", role: "Top-P", device: "STANDBY", kind: "sampler", quant: "FP32" },
        { id: "o3", label: "Tools", role: "Агент", device: "STANDBY", kind: "tool", quant: "API" }
      ]));
      return cols;
    }

    _isExpertActive(node) {
      if (node.kind !== "moe") return true;
      const stage = this.neuralState.stage || "IDLE";
      if (stage === "IDLE") return false;
      const slot = Number(node.expert_slot || 0);
      const chosen = (this.expertSeed + node.colIdx) % 3;
      return slot === chosen;
    }

    _spawnStageSignals(stage) {
      if (!this.edges3d.length) return;
      const color = stage === "THINKING"
        ? this.theme.think
        : (stage === "TOOL" ? this.theme.tool : (stage === "DECODE" ? this.theme.active : this.theme.gpu));
      const maxSignals = this.overdrive ? 88 : 62;
      const count = stage === "DECODE" ? 9 : (stage === "PREFILL" ? 11 : 6);
      for (let i = 0; i < count; i++) {
        if (this.signals.length >= maxSignals) break;
        const candidates = this.edges3d.filter((e) => {
          if (stage === "EMBED") return e.colIdx === 0;
          if (stage === "TOOL") return e.colIdx >= this.slabs3d.length - 3;
          if (stage === "THINKING") return e.colIdx >= 2 && e.colIdx <= this.slabs3d.length - 2;
          return this._isExpertActive(e.to) && this._isExpertActive(e.from);
        });
        const pool = candidates.length ? candidates : this.edges3d;
        const edge = pool[Math.floor(Math.random() * pool.length)];
        const baseSpeed = stage === "DECODE" ? (0.95 + Math.min(1.4, this.tps / 22)) : 1.08;
        this.signals.push({
          edge,
          p: 0,
          speed: baseSpeed * (0.85 + Math.random() * 0.45),
          color: edge.to.device === "CPU_RAM" ? this.theme.ram : color,
          size: 2.6 + Math.random() * 1.5
        });
      }
    }

    _deviceColor(dev) {
      if (dev === "GPU_VRAM") return this.theme.gpu;
      if (dev === "CPU_RAM") return this.theme.ram;
      if (dev === "SSD_MMAP") return this.theme.ssd;
      if (dev === "CLOUD") return this.theme.cloud;
      return this.theme.standby;
    }

    _updateHover() {
      let best = null;
      let bestScore = Infinity;
      for (const n of this.nodes3d) {
        const pr = n.proj;
        if (!pr) continue;
        const hitR = Math.max(15, n.r * pr.scale * 1.75);
        const d = Math.hypot(this.mouse.x - pr.sx, this.mouse.y - pr.sy);
        if (d < hitR) {
          const score = d + pr.pz * 0.02;
          if (score < bestScore) {
            best = n;
            bestScore = score;
          }
        }
      }
      this.hoveredNode = best;
      if (!this.cam.dragging) {
        this.canvas.style.cursor = best ? "pointer" : "grab";
      }
    }

    _nodeStatusInfo(n) {
      const stage = this.neuralState.stage || "IDLE";
      const pct = Math.min(100, Math.round((n.activation || 0) * 100));
      if (stage === "ERROR") return { text: "ОШИБКА", color: this.theme.err, pct };
      if (stage === "IDLE") {
        if (n.device === "STANDBY") return { text: "ОЖИДАЕТ ЗАГРУЗКИ", color: this.theme.standby, pct: 0 };
        return { text: "ЗАГРУЖЕН · ГОТОВ", color: this._deviceColor(n.device), pct };
      }
      if (n.kind === "moe" && !this._isExpertActive(n)) {
        return { text: "НЕАКТИВЕН (MoE ПРОПУСК)", color: this.theme.standby, pct: 6 };
      }
      if (stage === "THINKING" && n.colIdx >= 2) return { text: `РАССУЖДЕНИЕ · ${pct}%`, color: this.theme.think, pct };
      if (stage === "TOOL" && n.kind === "tool") return { text: `ВЫЗОВ TOOL · ${pct}%`, color: this.theme.tool, pct };
      if (stage === "EMBED" && n.colIdx === 0) return { text: `ТОКЕНИЗАЦИЯ · ${pct}%`, color: this.theme.gpu, pct };
      if (stage === "PREFILL") return { text: `ПРОГРЕВ KV · ${pct}%`, color: this.theme.gpu, pct };
      if (stage === "DECODE") return { text: `АКТИВЕН · ${pct}%`, color: this.theme.active, pct };
      return { text: `РАБОТАЕТ · ${pct}%`, color: this.theme.gpu, pct };
    }

    _loop(now) {
      const dt = Math.min(0.05, Math.max(0.004, (now - this._lastFrame) / 1000));
      this._lastFrame = now;
      if (!this.paused) {
        this._step(dt);
      }
      this._render();
      requestAnimationFrame(this._loop);
    }

    _step(dt) {
      const stage = this.neuralState.stage || "IDLE";
      const busy = stage !== "IDLE" && stage !== "ERROR";
      this.t += dt * (busy ? (1.35 + Math.min(1.5, this.tps / 24)) : 0.72);
      this.energy += ((busy ? 1.0 : 0.18) - this.energy) * Math.min(1, dt * 3.5);

      if (this.cam.autoOrbit && !this.cam.dragging) {
        this.cam.targetYaw = -0.36 + Math.sin(this.t * 0.28) * 0.22;
        this.cam.targetPitch = 0.24 + Math.cos(this.t * 0.21) * 0.07;
      }
      const ease = Math.min(1, dt * 7.5);
      this.cam.yaw += (this.cam.targetYaw - this.cam.yaw) * ease;
      this.cam.pitch += (this.cam.targetPitch - this.cam.pitch) * ease;
      this.cam.zoom += (this.cam.targetZoom - this.cam.zoom) * ease;

      const nCols = Math.max(1, this.slabs3d.length);
      if (busy) {
        const waveSpeed = stage === "DECODE" ? (2.6 + Math.min(3.5, this.tps / 12)) : 2.1;
        this.activeWavePos = (this.activeWavePos + dt * waveSpeed) % (nCols + 1.4);
        if (Math.random() < (stage === "DECODE" ? 0.42 : 0.28)) {
          this._spawnStageSignals(stage);
        }
      } else {
        this.activeWavePos = -2;
        if (this.edges3d.length && this.signals.length < 7 && Math.random() < dt * 2.4) {
          const edge = this.edges3d[Math.floor(Math.random() * this.edges3d.length)];
          this.signals.push({
            edge,
            p: 0,
            speed: 0.48 + Math.random() * 0.25,
            color: this.theme.gpu,
            size: 1.8
          });
        }
      }

      for (const n of this.nodes3d) {
        let target = n.device === "STANDBY"
          ? 0.16 + 0.05 * Math.sin(this.t * 1.1 + n.colIdx * 0.55 + n.nodeIdx)
          : 0.28 + 0.09 * Math.sin(this.t * 1.5 + n.colIdx * 0.65 + n.nodeIdx);
        if (busy) {
          const distWave = Math.abs(n.colIdx - this.activeWavePos);
          const waveBoost = Math.max(0, 1 - distWave * 0.55);
          if (n.kind === "moe" && !this._isExpertActive(n)) {
            target = 0.07;
          } else if (stage === "EMBED") {
            target = n.colIdx === 0 ? 0.96 : 0.18;
          } else if (stage === "TOOL") {
            target = (n.kind === "tool" || n.colIdx === nCols - 1) ? 0.98 : 0.3 + waveBoost * 0.35;
          } else if (stage === "THINKING") {
            target = n.colIdx >= 2 ? (0.45 + waveBoost * 0.52) : 0.25;
          } else {
            target = 0.34 + waveBoost * 0.64;
          }
        }
        n.activation += (target - n.activation) * Math.min(1, dt * 7.5);
      }

      for (let i = this.signals.length - 1; i >= 0; i--) {
        const s = this.signals[i];
        s.p += dt * s.speed;
        if (s.p >= 1) {
          s.edge.to.activation = Math.min(1, s.edge.to.activation + 0.35);
          this.signals.splice(i, 1);
        }
      }

      for (let i = this.waves.length - 1; i >= 0; i--) {
        const w = this.waves[i];
        w.r += dt * 320;
        w.alpha *= Math.pow(0.2, dt);
        if (w.r >= w.maxR || w.alpha < 0.02) this.waves.splice(i, 1);
      }
    }

    _quad3D(a, mx, my, mz, b, t) {
      const u = 1 - t;
      return {
        x: u * u * a.x + 2 * u * t * mx + t * t * b.x,
        y: u * u * a.y + 2 * u * t * my + t * t * b.y,
        z: u * u * a.z + 2 * u * t * mz + t * t * b.z
      };
    }

    _drawFloorGrid3D(ctx) {
      const floorY = 134;
      ctx.strokeStyle = this.theme.floorGrid;
      ctx.lineWidth = 1;
      for (let gx = -280; gx <= 280; gx += 56) {
        const p0 = this._project(gx, floorY, -140);
        const p1 = this._project(gx, floorY, 140);
        ctx.beginPath();
        ctx.moveTo(p0.sx, p0.sy);
        ctx.lineTo(p1.sx, p1.sy);
        ctx.stroke();
      }
      for (let gz = -140; gz <= 140; gz += 35) {
        const p0 = this._project(-280, floorY, gz);
        const p1 = this._project(280, floorY, gz);
        ctx.beginPath();
        ctx.moveTo(p0.sx, p0.sy);
        ctx.lineTo(p1.sx, p1.sy);
        ctx.stroke();
      }
      const sp0 = this._project(-255, 0, 0);
      const sp1 = this._project(255, 0, 0);
      const spGrad = ctx.createLinearGradient(sp0.sx, sp0.sy, sp1.sx, sp1.sy);
      spGrad.addColorStop(0, hexToRgba(this.theme.gpu, 0.08));
      spGrad.addColorStop(0.5, hexToRgba(this.theme.gpu, 0.28));
      spGrad.addColorStop(1, hexToRgba(this.theme.active, 0.14));
      ctx.strokeStyle = spGrad;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(sp0.sx, sp0.sy);
      ctx.lineTo(sp1.sx, sp1.sy);
      ctx.stroke();
    }

    _drawSlab3D(ctx, slab, stage, busy) {
      const hh = slab.halfH;
      const hd = slab.halfD;
      const corners = [
        this._project(slab.x, -hh, -hd),
        this._project(slab.x, -hh, hd),
        this._project(slab.x, hh, hd),
        this._project(slab.x, hh, -hd)
      ];
      const waveHot = busy && Math.abs(slab.colIdx - this.activeWavePos) < 1.15;
      const hotCol = stage === "THINKING" ? this.theme.think : (stage === "TOOL" ? this.theme.tool : this.theme.active);

      ctx.beginPath();
      ctx.moveTo(corners[0].sx, corners[0].sy);
      for (let i = 1; i < 4; i++) ctx.lineTo(corners[i].sx, corners[i].sy);
      ctx.closePath();
      ctx.fillStyle = waveHot ? hexToRgba(hotCol, 0.085) : this.theme.slabFill;
      ctx.fill();
      ctx.lineWidth = waveHot ? 1.5 : 1;
      ctx.strokeStyle = waveHot ? hexToRgba(hotCol, 0.55) : this.theme.slabStroke;
      ctx.stroke();

      const midTop = this._project(slab.x, -hh, 0);
      const midBot = this._project(slab.x, hh, 0);
      const midFront = this._project(slab.x, 0, -hd);
      const midBack = this._project(slab.x, 0, hd);
      ctx.strokeStyle = hexToRgba(this.theme.gpu, 0.07);
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      ctx.moveTo(midTop.sx, midTop.sy);
      ctx.lineTo(midBot.sx, midBot.sy);
      ctx.moveTo(midFront.sx, midFront.sy);
      ctx.lineTo(midBack.sx, midBack.sy);
      ctx.stroke();

      const lblPt = this._project(slab.x, -hh - 20, 0);
      ctx.save();
      ctx.textAlign = "center";
      ctx.font = `600 ${Math.max(8.5, Math.min(11.5, 10.2 * lblPt.scale)).toFixed(1)}px Consolas, monospace`;
      ctx.fillStyle = waveHot ? hotCol : hexToRgba(this.theme.text, Math.min(1, lblPt.depthAlpha + 0.25));
      ctx.fillText(slab.title || "", lblPt.sx, lblPt.sy);
      if (slab.subtitle) {
        ctx.font = `500 ${Math.max(7.5, Math.min(9.5, 8.6 * lblPt.scale)).toFixed(1)}px Consolas, monospace`;
        ctx.fillStyle = hexToRgba(this.theme.muted, lblPt.depthAlpha);
        ctx.fillText(slab.subtitle, lblPt.sx, lblPt.sy + 11 * Math.min(1.05, lblPt.scale));
      }
      ctx.restore();
    }

    _render() {
      const ctx = this.ctx;
      const w = this._w;
      const h = this._h;
      if (!w || !h) return;
      ctx.save();
      ctx.scale(this._dpr, this._dpr);

      const bg = ctx.createRadialGradient(w * 0.5, h * 0.44, 24, w * 0.5, h * 0.5, Math.max(w, h) * 0.78);
      bg.addColorStop(0, this.theme.bgBot);
      bg.addColorStop(1, this.theme.bgTop);
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      const stage = this.neuralState.stage || "IDLE";
      const busy = stage !== "IDLE" && stage !== "ERROR";

      for (const d of this.dust3d) {
        const pt = this._project(d.x, d.y + Math.sin(this.t * 0.6 + d.phase) * 8, d.z);
        ctx.fillStyle = hexToRgba(this.theme.gpu, 0.12 * pt.depthAlpha);
        ctx.beginPath();
        ctx.arc(pt.sx, pt.sy, Math.max(0.7, d.size * pt.scale), 0, Math.PI * 2);
        ctx.fill();
      }

      this._drawFloorGrid3D(ctx);

      for (const n of this.nodes3d) {
        n.proj = this._project(n.x, n.y, n.z);
      }

      const drawList = [];

      for (const slab of this.slabs3d) {
        const centerProj = this._project(slab.x, 0, 0);
        drawList.push({ kind: "slab", pz: centerProj.pz + 18, slab });
      }

      for (const e of this.edges3d) {
        const midProj = this._project(e.mx, e.my, e.mz);
        drawList.push({ kind: "edge", pz: midProj.pz + 6, edge: e, midProj });
      }

      for (const n of this.nodes3d) {
        drawList.push({ kind: "node", pz: n.proj.pz, node: n });
      }

      for (const s of this.signals) {
        const pt3 = this._quad3D(s.edge.from, s.edge.mx, s.edge.my, s.edge.mz, s.edge.to, s.p);
        const pt = this._project(pt3.x, pt3.y, pt3.z);
        drawList.push({ kind: "signal", pz: pt.pz - 6, signal: s, pt });
      }

      drawList.sort((a, b) => b.pz - a.pz);

      for (const item of drawList) {
        if (item.kind === "slab") {
          this._drawSlab3D(ctx, item.slab, stage, busy);
        } else if (item.kind === "edge") {
          const e = item.edge;
          const a = e.from.proj;
          const b = e.to.proj;
          const m = item.midProj;
          const hot = busy && this._isExpertActive(e.from) && this._isExpertActive(e.to);
          const strength = (e.from.activation + e.to.activation) * 0.5;
          ctx.beginPath();
          ctx.moveTo(a.sx, a.sy);
          ctx.quadraticCurveTo(m.sx, m.sy, b.sx, b.sy);
          if (hot && strength > 0.44) {
            const edgeCol = e.to.device === "CPU_RAM" ? this.theme.ram : (stage === "THINKING" ? this.theme.think : (stage === "TOOL" ? this.theme.tool : this.theme.active));
            ctx.strokeStyle = hexToRgba(edgeCol, (0.12 + strength * 0.36) * m.depthAlpha);
            ctx.lineWidth = Math.max(0.7, (0.85 + e.weight * 1.4) * m.scale);
          } else {
            ctx.strokeStyle = hexToRgba(this.theme.gpu, 0.13 * m.depthAlpha);
            ctx.lineWidth = Math.max(0.5, 0.7 * m.scale);
          }
          ctx.stroke();
        } else if (item.kind === "signal") {
          const s = item.signal;
          const pt = item.pt;
          const tailP = Math.max(0, s.p - 0.16);
          const tail3 = this._quad3D(s.edge.from, s.edge.mx, s.edge.my, s.edge.mz, s.edge.to, tailP);
          const tail = this._project(tail3.x, tail3.y, tail3.z);

          const grad = ctx.createLinearGradient(tail.sx, tail.sy, pt.sx, pt.sy);
          grad.addColorStop(0, hexToRgba(s.color, 0));
          grad.addColorStop(1, hexToRgba(s.color, 0.92 * pt.depthAlpha));
          ctx.strokeStyle = grad;
          ctx.lineWidth = Math.max(1.4, s.size * pt.scale * 1.15);
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(tail.sx, tail.sy);
          ctx.lineTo(pt.sx, pt.sy);
          ctx.stroke();

          const haloR = Math.max(4, s.size * pt.scale * 4.0);
          const halo = ctx.createRadialGradient(pt.sx, pt.sy, 0.5, pt.sx, pt.sy, haloR);
          halo.addColorStop(0, hexToRgba(s.color, 0.95 * pt.depthAlpha));
          halo.addColorStop(1, hexToRgba(s.color, 0));
          ctx.fillStyle = halo;
          ctx.beginPath();
          ctx.arc(pt.sx, pt.sy, haloR, 0, Math.PI * 2);
          ctx.fill();

          ctx.fillStyle = "#FFFFFF";
          ctx.beginPath();
          ctx.arc(pt.sx, pt.sy, Math.max(1.2, s.size * pt.scale * 0.75), 0, Math.PI * 2);
          ctx.fill();
        } else if (item.kind === "node") {
          const n = item.node;
          const pr = n.proj;
          const rad = Math.max(4.0, n.r * pr.scale);
          const devCol = this._deviceColor(n.device);
          const isHovered = this.hoveredNode && this.hoveredNode.id === n.id;
          const isSelected = this.selectedNodeId === n.id;
          const activeExpert = this._isExpertActive(n);
          const firing = busy && activeExpert && n.activation > 0.48;
          const glowCol = stage === "ERROR"
            ? this.theme.err
            : (firing ? (stage === "THINKING" ? this.theme.think : (stage === "TOOL" && n.kind === "tool" ? this.theme.tool : this.theme.active)) : devCol);

          const glowR = rad * (firing ? 3.5 : (isHovered ? 2.8 : 2.1));
          const g = ctx.createRadialGradient(pr.sx, pr.sy, 1, pr.sx, pr.sy, glowR);
          g.addColorStop(0, hexToRgba(glowCol, (firing ? 0.62 : 0.28) * pr.depthAlpha));
          g.addColorStop(1, hexToRgba(glowCol, 0));
          ctx.fillStyle = g;
          ctx.beginPath();
          ctx.arc(pr.sx, pr.sy, glowR, 0, Math.PI * 2);
          ctx.fill();

          ctx.beginPath();
          ctx.arc(pr.sx, pr.sy, rad + (isHovered || isSelected ? 1.8 : 0), 0, Math.PI * 2);
          ctx.fillStyle = this.theme.nodeCoreBg;
          ctx.fill();
          ctx.lineWidth = (isSelected ? 2.5 : (firing ? 2.0 : 1.4)) * Math.max(0.75, pr.scale);
          ctx.strokeStyle = hexToRgba(glowCol, Math.min(1, pr.depthAlpha + 0.18));
          ctx.stroke();

          const sph = ctx.createRadialGradient(pr.sx - rad * 0.3, pr.sy - rad * 0.3, rad * 0.1, pr.sx, pr.sy, rad * 0.9);
          sph.addColorStop(0, firing ? "#FFFFFF" : hexToRgba("#FFFFFF", 0.72 * pr.depthAlpha));
          sph.addColorStop(0.55, hexToRgba(glowCol, (n.device === "STANDBY" && !firing ? 0.38 : 0.88) * pr.depthAlpha));
          sph.addColorStop(1, hexToRgba(glowCol, 0.18 * pr.depthAlpha));
          ctx.beginPath();
          ctx.arc(pr.sx, pr.sy, Math.max(2.0, rad * (0.45 + n.activation * 0.42)), 0, Math.PI * 2);
          ctx.fillStyle = sph;
          ctx.fill();

          if (firing || n.activation > 0.42) {
            ctx.beginPath();
            ctx.arc(pr.sx, pr.sy, rad + 3.6 * pr.scale, -Math.PI * 0.5, -Math.PI * 0.5 + Math.PI * 2 * Math.min(1, n.activation));
            ctx.strokeStyle = hexToRgba(glowCol, 0.85 * pr.depthAlpha);
            ctx.lineWidth = 1.5;
            ctx.stroke();
          }

          const nColsTotal = this.slabs3d.length;
          const isHotCol = busy && Math.abs(n.colIdx - this.activeWavePos) < 0.75;
          const showLabel = isHovered
            || isSelected
            || (n.kind === "moe" && firing)
            || (isHotCol && (n.kind === "attn" || n.kind === "router"))
            || (!busy && (n.colIdx === 0 || n.colIdx === nColsTotal - 1) && n.nodeIdx < 2);
          if (showLabel) {
            const shortLbl = (n.label || "").replace(/\s+L\d+-\d+$/, "");
            ctx.font = `600 ${Math.max(8, Math.min(10.5, 9 * pr.scale)).toFixed(1)}px Segoe UI, sans-serif`;
            ctx.textAlign = "center";
            const tw = ctx.measureText(shortLbl).width + 8;
            const ly = pr.sy + rad + 11 * Math.max(0.8, pr.scale);
            ctx.fillStyle = hexToRgba(this.theme.nodeCoreBg, 0.72);
            ctx.beginPath();
            ctx.roundRect(pr.sx - tw * 0.5, ly - 8.5, tw, 12, 4);
            ctx.fill();
            ctx.fillStyle = (firing || isHovered || isSelected)
              ? this.theme.text
              : hexToRgba(this.theme.text, Math.min(0.92, pr.depthAlpha + 0.15));
            ctx.fillText(shortLbl, pr.sx, ly);
          }
        }
      }

      for (const wv of this.waves) {
        const cPt = this._project(0, 0, 0);
        ctx.beginPath();
        ctx.ellipse(cPt.sx, cPt.sy, wv.r * cPt.scale, wv.r * cPt.scale * 0.48, 0, 0, Math.PI * 2);
        ctx.strokeStyle = hexToRgba(wv.color, wv.alpha);
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      const activeProcs = this.processes.filter((p) => p.status === "RUNNING" || p.status === "WAITING").slice(0, 3);
      if (activeProcs.length) {
        let px = 14;
        const py = h - 18;
        ctx.font = "600 10px Consolas, monospace";
        for (const pr of activeProcs) {
          const col = TYPE_COLORS[pr.type] || this.theme.gpu;
          const txt = `${pr.name} · ${Math.round(pr.progress || 0)}%`;
          const tw = ctx.measureText(txt).width + 22;
          if (px + tw > w - 12) break;
          ctx.fillStyle = this.theme.tooltipBg;
          ctx.strokeStyle = hexToRgba(col, 0.65);
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(px, py - 10, tw, 18, 9);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = col;
          ctx.beginPath();
          ctx.arc(px + 8, py - 1, 3.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = this.theme.text;
          ctx.textAlign = "left";
          ctx.fillText(txt, px + 16, py + 2.5);
          px += tw + 8;
        }
      }

      const hudTxt = this.cam.autoOrbit
        ? "3D · ЛКМ: вращение · Колесо: зум"
        : `3D · ${Math.round(this.cam.zoom * 100)}% · 2×клик: сброс`;
      ctx.font = "500 9.5px Consolas, monospace";
      const hudW = ctx.measureText(hudTxt).width + 16;
      const hx = w - hudW - 10;
      const hy = h - 24;
      ctx.fillStyle = this.theme.tooltipBg;
      ctx.strokeStyle = this.theme.slabStroke;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(hx, hy, hudW, 18, 9);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = this.theme.muted;
      ctx.textAlign = "left";
      ctx.fillText(hudTxt, hx + 8, hy + 12.2);

      if (this.hoveredNode && !this.cam.dragging) {
        this._drawTooltip(ctx, this.hoveredNode, w, h);
      }

      ctx.restore();
    }

    _drawTooltip(ctx, n, w, h) {
      const pr = n.proj;
      const st = this._nodeStatusInfo(n);
      const lines = [
        `${n.label} (${n.role || n.kind})`,
        `Память: ${DEVICE_LABELS[n.device] || n.device}`,
        `Веса: ${n.quant || "Q4"} · Статус: ${st.text}`
      ];
      ctx.font = "600 11px Segoe UI, sans-serif";
      const maxW = Math.max(...lines.map((l) => ctx.measureText(l).width)) + 24;
      const boxH = 62;
      let bx = pr.sx + 16;
      let by = pr.sy - boxH * 0.5;
      if (bx + maxW > w - 10) bx = pr.sx - maxW - 16;
      if (by < 10) by = 10;
      if (by + boxH > h - 10) by = h - boxH - 10;

      ctx.fillStyle = this.theme.tooltipBg;
      ctx.strokeStyle = this.theme.tooltipBorder;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.roundRect(bx, by, maxW, boxH, 10);
      ctx.fill();
      ctx.stroke();

      ctx.textAlign = "left";
      ctx.fillStyle = this.theme.text;
      ctx.fillText(lines[0], bx + 11, by + 18);
      ctx.font = "500 10.5px Consolas, monospace";
      ctx.fillStyle = this.theme.muted;
      ctx.fillText(lines[1], bx + 11, by + 35);
      ctx.fillStyle = st.color;
      ctx.fillText(lines[2], bx + 11, by + 51);
    }
  }

  window.NeuralWeightEngine = NeuralWeightEngine;
  window.ATOM_TYPE_COLORS = TYPE_COLORS;
})();
