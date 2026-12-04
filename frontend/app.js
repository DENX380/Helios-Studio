(function () {
  const $ = (id) => document.getElementById(id);

  const PAGE_META = {
    cockpit: ["Главный кокпит", "Интерактивная 3D-нейронная сеть весов модели, статусы слоёв и диалог с ИИ-агентом"],
    files: ["Файлы проекта и Time-Travel", "Просмотр исходного кода, прикрепление @файлов и история правок с откатом"],
    artifacts: ["Артефакты", "Отчёты, планы и интерактивные HTML-виджеты, созданные агентом"],
    "lab-advisor": ["Подбор оптимальной модели под ПК", "Диагностика GPU/CPU/RAM, реальный бенчмарк скорости и автовыбор лучшей модели"],
    "lab-overview": ["Лаборатория: Обзор и GPU", "Мониторинг видеокарты, установленные модели Ollama и кэш Hugging Face"],
    "lab-qlora": ["Лаборатория: Обучение QLoRA", "Пошаговое дообучение локальных моделей с графиком Loss и экспортом в Ollama"],
    "lab-datasets": ["Студия датасетов (Synthetic → QLoRA)", "Синтетическая генерация пар учитель→ученик, Doc-to-QA, импорт из чатов, очистка и отправка в QLoRA/imatrix"],
    "lab-mixer": ["Лаборатория: Микшер весов", "Слияние LoRA-адаптеров (TIES, DARE, SLERP, Task Arithmetic) и анализ слоёв"],
    "lab-optimizer": ["Авто-оптимизатор модели под задачу", "ИИ-Дирижёр + проверенные алгоритмы чистки весов + реальный экзамен и отбор чемпиона"],
    "lab-unlearn": ["Выборочное забывание знаний (Machine Unlearning)", "Удаление устаревших API, персональных данных (PII) и узких тем методами RMU и NPO с проверкой ДО → ПОСЛЕ"],
    "lab-eval": ["Матрица бенчмарков и Рейтинг моделей", "Сравнение 2–8 моделей на реальных Python assert, JSON/Tools, логике и длинном контексте Needle-in-a-Haystack"],
    "lab-arena": ["Лаборатория: Арена и агенты", "Сравнение моделей бок о бок и управление обученными QLoRA-агентами"],
    "big-launcher": ["Большие модели: Запуск и ускорение", "MoE-офлоад экспертов, гибрид GPU+RAM, KV-кэш Q4/Q8, Flash Attention, Speculative Decoding и Vulkan"],
    "big-quant": ["Большие модели: Квантизация GGUF", "Сжатие моделей до Q4_K_M, IQ4_XS, IQ3_XXS, IQ2_XXS, точный битрейт (--target-bpw) и imatrix"],
    "big-cluster": ["Большие модели: Кластер и Disk-Offload", "Объединение нескольких слабых ПК через RPC-кластер и послойный стриминг с NVMe SSD"],
    "media-hub": ["Медиа-студия ИИ (Бесплатные сервисы)", "Озвучка (VoiceStudio / Kokoro), музыка и SFX (ACE-Step / MusicGen), изображения (ComfyUI / Forge / FLUX) и видео (Wan / LTX)"],
    "docker": ["Docker и ИИ-контейнеры", "Управление контейнерами и развёртывание бесплатных open-source ИИ-сервисов в 1 клик"],
    "settings-access": ["Права доступа моделей к ПК", "Гибкие уровни безопасности для каждой модели — от простого чата до полного доступа к компьютеру"],
    "settings-api": ["Настройки: Модели и API", "Подключение локального Ollama и облачных провайдеров (Gemini, OpenAI, Claude)"],
    "settings-ext": ["Настройки: Skills, Rules и MCP", "Постоянные правила поведения агента, навыки и внешние MCP-серверы"],
    "settings-audit": ["Журнал аудита", "Полная история всех выполненных агентом инструментов и команд"]
  };

  const MODE_HINTS = {
    PLAN: "Режим «План»: только чтение кода и проектирование, правки файлов заблокированы",
    BUILD: "Режим «Сборка»: правки с автобэкапом, потенциально опасные команды с подтверждением",
    OVERDRIVE: "Режим «Авто»: автономное выполнение многошаговых задач и команд"
  };

  function esc(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderMarkdown(text) {
    let safe = esc(text || "");
    safe = safe.replace(/```(\w+)?\n?([\s\S]*?)```/g, (_, _lang, code) => `<pre class="font-code"><code>${code}</code></pre>`);
    safe = safe.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    safe = safe.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    safe = safe.replace(/^### (.+)$/gm, "<strong style='font-size:13.5px;display:block;margin-top:6px;'>$1</strong>");
    safe = safe.replace(/\n/g, "<br>");
    return safe;
  }

  function renderDiffHtml(text) {
    return String(text || "").split("\n").map((ln) => {
      if (ln.startsWith("+") && !ln.startsWith("+++")) return `<span class="diff-add">${esc(ln)}</span>`;
      if (ln.startsWith("-") && !ln.startsWith("---")) return `<span class="diff-del">${esc(ln)}</span>`;
      if (ln.startsWith("@@")) return `<span class="diff-hunk">${esc(ln)}</span>`;
      return `<span>${esc(ln)}\n</span>`;
    }).join("");
  }

  async function api(path, opts = {}) {
    const resp = await fetch(path, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
    return data;
  }

  const state = {
    currentPage: "cockpit",
    config: null,
    models: {},
    sessions: [],
    currentSessionId: null,
    sessionData: null,
    workspaceEntries: [],
    previewedFilePath: null,
    processes: new Map(),
    selectedProcId: null,
    pendingPerm: null,
    isStreaming: false,
    procListSig: "",
    topology: null,
    neuralState: null,
    atom: null,
    sse: null
  };

  const App = {
    async boot() {
      state.atom = new window.NeuralWeightEngine($("atom-canvas"), (node) => {
        this.openWeightInspector(node);
      });

      await this.loadConfig();
      await this.loadModels();
      await this.loadModelTopology();
      await this.loadSessions();
      await this.loadWorkspaceTree();
      this.connectSSE();
      this.bindKeys();
      window.LabUI.init();
      window.BigUI.init();
      if (window.OptimizerUI) window.OptimizerUI.init();
      if (window.AccessUI) window.AccessUI.init();
      if (window.MediaUI) window.MediaUI.init();
      if (window.DockerUI) window.DockerUI.init();
      if (window.DatasetUI) window.DatasetUI.init();
      if (window.EvalUI) window.EvalUI.init();
      if (window.UnlearnUI) window.UnlearnUI.init();
    },

    toast(msg) {
      const el = $("toast");
      el.textContent = msg;
      el.classList.remove("hidden");
      clearTimeout(this._toastTimer);
      this._toastTimer = setTimeout(() => el.classList.add("hidden"), 3200);
    },

    navigate(pageId) {
      state.currentPage = pageId;
      Object.keys(PAGE_META).forEach((id) => {
        const page = $("page-" + id);
        const nav = $("nav-" + id);
        if (page) page.classList.toggle("active", id === pageId);
        if (nav) nav.classList.toggle("active", id === pageId);
      });
      const meta = PAGE_META[pageId] || ["HELIOS", ""];
      $("topbar-title").textContent = meta[0];
      $("topbar-sub").textContent = meta[1];

      if (pageId === "cockpit") this.loadModelTopology();
      if (pageId === "files") this.loadWorkspaceTree();
      if (pageId === "lab-advisor") window.LabUI.loadAdvisor();
      if (pageId === "lab-overview") { window.LabUI.loadSystem(); window.LabUI.loadModels(); }
      if (pageId === "lab-qlora") { window.LabUI.loadModels(); window.LabUI.pollTraining(); }
      if (pageId === "lab-datasets" && window.DatasetUI) window.DatasetUI.refresh(true);
      if (pageId === "lab-mixer") { window.LabUI.loadMixerAdapters(); window.LabUI.loadMixerReports(); window.LabUI.pollMixer(); }
      if (pageId === "lab-optimizer" && window.OptimizerUI) window.OptimizerUI.refresh();
      if (pageId === "lab-unlearn" && window.UnlearnUI) window.UnlearnUI.refresh();
      if (pageId === "lab-eval" && window.EvalUI) window.EvalUI.refresh();
      if (pageId === "lab-arena") { window.LabUI.loadModels(); window.LabUI.loadAgents(); }
      if (pageId === "big-launcher" || pageId === "big-quant" || pageId === "big-cluster") window.BigUI.refresh();
      if (pageId === "big-quant" && window.ImatrixUI) window.ImatrixUI.refresh();
      if (pageId === "media-hub" && window.MediaUI) window.MediaUI.refresh(true);
      if (pageId === "docker" && window.DockerUI) window.DockerUI.refresh(false);
      if (pageId === "settings-access" && window.AccessUI) window.AccessUI.refresh();
      if (pageId === "settings-api") this.fillSettingsForm();
      if (pageId === "settings-ext") { this.loadRulesAndSkills(); this.loadMcpServers(); }
      if (pageId === "settings-audit") this.loadAudit();
    },

    bindKeys() {
      const inp = $("prompt-input");
      inp.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          this.sendPrompt();
        }
      });

      document.addEventListener("keydown", (e) => {
        const tag = e.target.tagName;
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
        if (e.key === "Enter" && state.pendingPerm) {
          e.preventDefault();
          this.decidePermission(true, false);
        }
        if (e.key === "Escape") {
          if (state.pendingPerm) {
            e.preventDefault();
            this.decidePermission(false, false);
          } else {
            this.closeInspector();
          }
        }
      });
    },

    connectSSE() {
      if (state.sse) state.sse.close();
      const es = new EventSource("/api/events");
      state.sse = es;

      es.addEventListener("state_sync", (ev) => {
        const snap = JSON.parse(ev.data);
        state.processes.clear();
        (snap.processes || []).forEach((p) => state.processes.set(p.id, p));
        this.syncAtomProcesses();
        this.updateTelemetryUI(snap.tps || 0, snap.ctx_pct || 8);
        if (snap.neural) this.applyNeuralPulse(snap.neural);
        if (snap.permissions && snap.permissions.length) this.showPermission(snap.permissions[0]);
        else this.hidePermission();
      });

      es.addEventListener("neural_pulse", (ev) => {
        const d = JSON.parse(ev.data);
        this.applyNeuralPulse(d);
      });

      es.addEventListener("process_upsert", (ev) => {
        const proc = JSON.parse(ev.data);
        const prev = state.processes.get(proc.id);
        state.processes.set(proc.id, proc);
        if (!prev) {
          state.atom.surge(0.65);
          state.atom.emitShockwave(window.ATOM_TYPE_COLORS[proc.type]);
        } else if (prev.status !== "DONE" && proc.status === "DONE") {
          state.atom.emitShockwave("#34D399");
        }
        this.syncAtomProcesses();
        if (state.selectedProcId === proc.id) this.renderInspector();
      });

      es.addEventListener("process_remove", (ev) => {
        const d = JSON.parse(ev.data);
        state.processes.delete(d.id);
        if (state.selectedProcId === d.id) this.closeInspector();
        this.syncAtomProcesses();
      });

      es.addEventListener("telemetry", (ev) => {
        const d = JSON.parse(ev.data);
        this.updateTelemetryUI(d.tps, d.ctx_pct);
      });

      es.addEventListener("permission_request", (ev) => {
        this.showPermission(JSON.parse(ev.data));
        state.atom.emitShockwave("#F59E0B");
      });

      es.addEventListener("permission_resolved", () => {
        this.hidePermission();
      });

      es.addEventListener("chat_delta", (ev) => {
        const d = JSON.parse(ev.data);
        if (d.session_id !== state.currentSessionId) return;
        $("chat-streaming").classList.remove("hidden");
        $("stream-tps").textContent = `${d.tps || 0} ток/с`;
        $("chat-streaming-text").innerHTML = renderMarkdown(d.text || "");
        const scroller = $("chat-scroll");
        scroller.scrollTop = scroller.scrollHeight;
      });

      es.addEventListener("chat_tool", (ev) => {
        const d = JSON.parse(ev.data);
        if (d.session_id === state.currentSessionId) state.atom.surge(0.5);
        if (d.tool_call && d.tool_call.media_item && window.MediaUI) {
          window.MediaUI.refresh(false);
        }
      });

      es.addEventListener("chat_done", async (ev) => {
        const d = JSON.parse(ev.data);
        if (d.session_id !== state.currentSessionId) return;
        this.setStreamingUI(false);
        await this.openSession(state.currentSessionId);
        this.loadWorkspaceTree();
        this.loadModelTopology();
      });

      es.addEventListener("chat_error", async (ev) => {
        const d = JSON.parse(ev.data);
        if (d.session_id !== state.currentSessionId) return;
        this.setStreamingUI(false);
        this.toast("Ошибка агента: " + d.error);
        await this.openSession(state.currentSessionId);
      });

      es.addEventListener("steps_updated", (ev) => {
        const d = JSON.parse(ev.data);
        if (d.session_id === state.currentSessionId) this.renderSteps(d.steps || []);
      });

      es.addEventListener("checkpoint_created", () => {
        if (state.currentSessionId) this.openSession(state.currentSessionId);
      });

      es.addEventListener("artifact_created", (ev) => {
        const art = JSON.parse(ev.data);
        this.toast("Создан артефакт: " + art.title);
        if (state.currentSessionId) this.openSession(state.currentSessionId);
      });
    },

    updateTelemetryUI(tps, ctxPct) {
      $("atom-tps-badge").textContent = `${tps} ток/с`;
      $("atom-ctx-badge").textContent = `Контекст ${ctxPct}%`;
      state.atom.setTelemetry(tps, ctxPct);
    },

    syncAtomProcesses() {
      const list = Array.from(state.processes.values()).sort((a, b) => (b.started_at || 0) - (a.started_at || 0));
      state.atom.setProcesses(list);
      state.atom.setSelected(state.selectedProcId);

      const active = list.filter((p) => p.status === "RUNNING").length;
      const waiting = list.filter((p) => p.status === "WAITING").length;
      $("nav-active-procs").textContent = String(active + waiting);
      if (!state.neuralState || state.neuralState.stage === "IDLE") {
        $("atom-core-badge").textContent = waiting > 0 ? "⚠ Подтверждение" : (active > 0 ? `⚡ В работе: ${active}` : "● Ожидание");
      }
      $("processes-summary").textContent = list.length ? `Всего: ${list.length} · Активно: ${active}` : "Ожидание задач";

      const box = $("processes-list");
      const nextSig = list.map((p) => `${p.id}:${p.status}:${p.name}:${p.id === state.selectedProcId ? 1 : 0}`).join("|");
      if (nextSig === state.procListSig && list.length > 0) {
        list.forEach((p) => {
          const pct = Math.round(p.progress || 0);
          const bar = box.querySelector(`[data-pbar="${CSS.escape(p.id)}"]`);
          const pctEl = box.querySelector(`[data-ppct="${CSS.escape(p.id)}"]`);
          if (bar) bar.style.width = pct + "%";
          if (pctEl) pctEl.textContent = pct + "%";
        });
        return;
      }
      state.procListSig = nextSig;

      if (!list.length) {
        box.innerHTML = '<div class="muted" style="font-size:12px; padding:6px 2px;">Когда агент читает файлы, редактирует код, запускает команды или обучает модель, каждый процесс появится здесь и на узлах нейросети выше.</div>';
        return;
      }

      const statusRu = { RUNNING: "Выполняется", WAITING: "Ждёт решения", DONE: "Готово", ERROR: "Ошибка" };
      box.innerHTML = list.map((p) => {
        const baseColor = window.ATOM_TYPE_COLORS[p.type] || "#38BDF8";
        const col = p.status === "WAITING" ? "#F59E0B" : (p.status === "ERROR" ? "#FB7185" : (p.status === "DONE" ? "#34D399" : baseColor));
        const sel = p.id === state.selectedProcId ? "selected" : "";
        return `
          <div class="process-row ${sel}" onclick="App.openInspector('${esc(p.id)}')">
            <div class="row" style="min-width:0; flex:1;">
              <span class="dot" style="background:${col}; box-shadow:0 0 8px ${col};"></span>
              <div style="min-width:0;">
                <div class="font-code" style="font-size:12px; font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${esc(p.name)}</div>
                <div class="muted" style="font-size:11px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${esc(p.desc || statusRu[p.status] || p.status)}</div>
              </div>
            </div>
            <div class="row" style="flex-shrink:0;">
              <div class="process-bar-wrap"><div data-pbar="${esc(p.id)}" class="process-bar-fill" style="width:${Math.round(p.progress || 0)}%; background:${col};"></div></div>
              <span data-ppct="${esc(p.id)}" class="font-code muted" style="font-size:11px; width:34px; text-align:right;">${Math.round(p.progress || 0)}%</span>
            </div>
          </div>
        `;
      }).join("");
    },

    openInspector(procId) {
      state.selectedProcId = procId;
      state.atom.setSelected(procId);
      $("inspector-drawer").classList.remove("hidden");
      this.renderInspector();
      this.syncAtomProcesses();
    },

    closeInspector() {
      state.selectedProcId = null;
      state.atom.setSelected(null);
      $("inspector-drawer").classList.add("hidden");
      this.syncAtomProcesses();
    },

    renderInspector() {
      const p = state.processes.get(state.selectedProcId);
      if (!p) return;
      const statusRu = { RUNNING: "Выполняется", WAITING: "Ждёт решения", DONE: "Готово", ERROR: "Ошибка" };
      $("insp-title").textContent = p.name;
      $("insp-status").textContent = statusRu[p.status] || p.status;
      $("insp-orbit").textContent = "Орбита " + ((p.orbitIndex || 0) + 1);
      $("insp-progress").textContent = Math.round(p.progress || 0) + "%";
      $("insp-tokens").textContent = p.tokens || "0.0k";
      $("insp-desc").textContent = p.desc || "";
      $("insp-code-label").textContent = p.codeLabel || "ВЫВОД ПРОЦЕССА";

      const codeBox = $("insp-code");
      if ((p.codeLabel || "").includes("DIFF")) codeBox.innerHTML = renderDiffHtml(p.code || "");
      else codeBox.textContent = p.code || "";

      const rbBtn = $("insp-rollback-btn");
      if (p.checkpoint_id) {
        rbBtn.classList.remove("hidden");
        rbBtn.setAttribute("data-cp", p.checkpoint_id);
      } else {
        rbBtn.classList.add("hidden");
      }
    },

    async rollbackInspected() {
      const cpId = $("insp-rollback-btn").getAttribute("data-cp");
      if (cpId) await this.rollbackCheckpoint(cpId);
    },

    showPermission(perm) {
      state.pendingPerm = perm;
      $("perm-title").textContent = perm.title || perm.tool;
      $("perm-desc").textContent = perm.desc || perm.command || "";
      $("permission-gate").classList.remove("hidden");
    },

    hidePermission() {
      state.pendingPerm = null;
      $("permission-gate").classList.add("hidden");
    },

    async decidePermission(allow, allowSession) {
      if (!state.pendingPerm) return;
      const pid = state.pendingPerm.id;
      this.hidePermission();
      try {
        await api(`/api/permissions/${encodeURIComponent(pid)}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ allow, allow_session: allowSession })
        });
      } catch (err) {
        this.toast(err.message);
      }
    },

    toggleAtomPause() {
      state.atom.paused = !state.atom.paused;
      $("btn-pause-atom").textContent = state.atom.paused ? "Продолжить" : "Пауза";
    },

    resetNeuralCamera() {
      if (state.atom && state.atom.resetCamera) {
        state.atom.resetCamera();
      }
    },

    setNeuralCamera(yaw, pitch, zoom = 1.0) {
      if (state.atom && state.atom.setCameraAngle) {
        state.atom.setCameraAngle(yaw, pitch, zoom);
      }
    },

    setNeuralTopology(topo) {
      state.topology = topo;
      if (state.atom && state.atom.setTopology) {
        state.atom.setTopology(topo);
      }
    },

    async clearCompletedProcesses() {
      await api("/api/processes/clear", { method: "POST" });
      this.closeInspector();
    },

    switchFilesSubtab(tab) {
      $("files-sub-preview").classList.toggle("hidden", tab !== "preview");
      $("files-sub-timetravel").classList.toggle("hidden", tab !== "timetravel");
      $("ftab-preview").classList.toggle("active", tab === "preview");
      $("ftab-timetravel").classList.toggle("active", tab === "timetravel");
      $("file-preview-actions").classList.toggle("hidden", tab !== "preview");
    },

    async loadConfig() {
      state.config = await api("/api/config");
      this.applyTheme(state.config.theme || "helios");
      this.applyModeUI(state.config.mode || "BUILD");
      $("provider-select").value = state.config.provider || "ollama";
      if ($("fast-think-toggle")) $("fast-think-toggle").checked = state.config.fast_no_think !== false;
      const ws = state.config.workspace || "";
      $("ws-label").textContent = ws.split(/[\\/]/).filter(Boolean).pop() || ws;
      this.fillSettingsForm();
    },

    async toggleFastNoThink() {
      const enabled = !!($("fast-think-toggle") && $("fast-think-toggle").checked);
      state.config = await api("/api/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fast_no_think: enabled })
      });
      this.toast(enabled ? "Включён быстрый ответ (без долгого thinking)" : "Включён глубокий режим рассуждений (thinking)");
    },

    applyTheme(theme) {
      document.body.className = "theme-" + theme;
      const titles = { helios: "HELIOS", singularity: "SINGULARITY", aura: "AURA" };
      $("brand-title").textContent = titles[theme] || "HELIOS";
      ["helios", "singularity", "aura"].forEach((t) => {
        $("th-" + t).classList.toggle("active", t === theme);
      });
      if (state.atom) state.atom.setTheme(theme);
    },

    async setTheme(theme) {
      this.applyTheme(theme);
      await api("/api/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ theme }) });
    },

    applyModeUI(mode) {
      ["PLAN", "BUILD", "OVERDRIVE"].forEach((m) => {
        $("mode-" + m).classList.toggle("active", m === mode);
      });
      $("mode-hint").textContent = MODE_HINTS[mode] || "";
      if (state.atom) state.atom.overdrive = mode === "OVERDRIVE";
    },

    async setMode(mode) {
      this.applyModeUI(mode);
      state.config = await api("/api/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode }) });
      state.atom.surge(0.7);
    },

    async loadModels() {
      state.models = await api("/api/models");
      this.populateModelSelect();
    },

    populateModelSelect() {
      const prov = $("provider-select").value;
      const list = state.models[prov] || [];
      const sel = $("model-select");
      sel.innerHTML = list.length
        ? list.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("")
        : '<option value="">(нет моделей)</option>';
      if (state.config && state.config.model && list.includes(state.config.model)) sel.value = state.config.model;
    },

    async onProviderChange() {
      const prov = $("provider-select").value;
      this.populateModelSelect();
      const mod = $("model-select").value;
      state.config = await api("/api/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ provider: prov, model: mod }) });
      this.loadModelTopology();
      if (window.AccessUI) window.AccessUI.refreshActiveBadge();
    },

    async onModelChange() {
      const mod = $("model-select").value;
      state.config = await api("/api/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: mod }) });
      state.atom.surge(0.5);
      this.loadModelTopology();
      if (window.AccessUI) window.AccessUI.refreshActiveBadge();
    },

    async useOllamaModel(modelName) {
      $("provider-select").value = "ollama";
      await this.loadModels();
      $("model-select").value = modelName;
      await api("/api/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ provider: "ollama", model: modelName }) });
      this.navigate("cockpit");
      this.loadModelTopology();
      if (window.AccessUI) window.AccessUI.refreshActiveBadge();
      this.toast("Выбрана модель: " + modelName);
    },

    async loadModelTopology(showToast = false) {
      try {
        const prov = ($("provider-select") && $("provider-select").value) || (state.config && state.config.provider) || "ollama";
        const mod = ($("model-select") && $("model-select").value) || (state.config && state.config.model) || "";
        const topo = await api(`/api/model/topology?provider=${encodeURIComponent(prov)}&model=${encodeURIComponent(mod)}`);
        state.topology = topo;
        if (state.atom) state.atom.setTopology(topo);

        const parts = [topo.display_name || mod || "Модель"];
        if (topo.quant) parts.push(topo.quant);
        parts.push(`${topo.n_layers} сл.`);
        if (topo.is_moe) parts.push(`MoE ${topo.n_experts_used}/${topo.n_experts}`);
        else parts.push(`${topo.n_head}/${topo.n_head_kv} голов`);
        if ($("neural-arch-meta")) $("neural-arch-meta").textContent = parts.join(" · ");

        const memEl = $("neural-memory-summary");
        if (memEl) {
          if (topo.device_mode === "cloud") {
            memEl.textContent = `${topo.backend_label} · Активных весов: 100%`;
          } else if (topo.loaded) {
            const gpuInfo = topo.gpu_pct > 0 ? `GPU ${topo.gpu_pct}% (${topo.vram_gb || "?"} ГБ)` : "CPU ОЗУ";
            const moeTxt = topo.is_moe ? ` · Активных весов: ${topo.active_weight_pct}%` : "";
            memEl.textContent = `${gpuInfo}${moeTxt}`;
          } else {
            memEl.textContent = `${topo.backend_label} · Веса на диске (загрузятся при запросе)`;
          }
        }
        if (showToast) this.toast(`Карта весов обновлена: ${topo.display_name}`);
      } catch (err) {
        if (showToast) this.toast("Не удалось прочитать топологию весов: " + err.message);
      }
    },

    applyNeuralPulse(d) {
      state.neuralState = d;
      if (state.atom) state.atom.setNeuralState(d);
      const badge = $("atom-core-badge");
      if (!badge) return;
      const map = {
        IDLE: ["● Ожидание", ""],
        EMBED: ["⚡ Токенизация", "#38BDF8"],
        PREFILL: ["⚡ Прогрев слоёв", "#38BDF8"],
        THINKING: ["💭 Рассуждение", "#A78BFA"],
        DECODE: ["🔥 Активные веса", "#34D399"],
        TOOL: [`🔧 Tool: ${d.tool || "вызов"}`, "#FBBF24"],
        ERROR: ["✕ Ошибка весов", "#FB7185"]
      };
      const entry = map[d.stage] || ["● " + (d.stage || "Ожидание"), ""];
      badge.textContent = entry[0];
      badge.style.color = entry[1] || "";
      if (d.stage === "PREFILL" || d.stage === "DECODE") {
        if (state.topology && !state.topology.loaded) {
          this.loadModelTopology();
        }
      }
    },

    openWeightInspector(node) {
      if (!node) return;
      state.selectedProcId = null;
      const topo = state.topology || {};
      const st = state.atom ? state.atom._nodeStatusInfo(node) : { text: "ГОТОВ", pct: 0 };
      const devMap = {
        GPU_VRAM: "GPU VRAM",
        CPU_RAM: "ОЗУ (RAM)",
        SSD_MMAP: "NVMe SSD",
        CLOUD: "Облако",
        STANDBY: "На диске"
      };
      $("inspector-drawer").classList.remove("hidden");
      $("insp-title").textContent = `${node.label} · ${node.colTitle || ""}`;
      $("insp-status").textContent = st.text;
      $("insp-orbit").textContent = node.layers || node.colTitle || "—";
      $("insp-progress").textContent = devMap[node.device] || node.device || "—";
      $("insp-tokens").textContent = node.quant || topo.quant || "Q4";
      $("insp-rollback-btn").classList.add("hidden");
      $("insp-desc").textContent = `Узел весов «${node.label}» (${node.role || node.kind}) модели ${topo.display_name || ""}.`;
      $("insp-code-label").textContent = "СОСТОЯНИЕ ТЕНЗОРОВ И СЛОЯ";
      const lines = [
        `Модель:       ${topo.display_name || "—"} (${topo.arch || "transformer"})`,
        `Диапазон:     ${node.layers || node.colTitle || "Вход/Выход"} из ${topo.n_layers || "?"} слоёв`,
        `Тип весов:    ${node.role || node.kind} (${node.quant || topo.quant || "Q4"})`,
        `Размещение:   ${devMap[node.device] || node.device}`,
        `Статус сейчас:${" " + st.text}`,
        `Активация:    ${st.pct}%`,
        `Бэкенд:       ${topo.backend_label || "—"}`,
        topo.is_moe ? `MoE-режим:    ${topo.n_experts_used} из ${topo.n_experts} экспертов активны на каждый токен` : `Плотная сеть: задействуются все слои при каждом проходе`
      ];
      $("insp-code").textContent = lines.join("\n");
    },

    async pickWorkspace() {
      const res = await api("/api/workspace/pick", { method: "POST" });
      if (res.picked) {
        await this.loadConfig();
        await this.loadWorkspaceTree();
        this.toast("Рабочая папка изменена: " + res.workspace);
      } else {
        this.navigate("settings-api");
        this.toast(res.detail || "Укажите путь в настройках");
      }
    },

    async loadWorkspaceTree() {
      try {
        const data = await api("/api/workspace/tree");
        state.workspaceEntries = data.entries || [];
        $("git-badge").textContent = data.git_branch
          ? `git: ${data.git_branch}${data.git_dirty ? " · *" + data.git_dirty : ""}`
          : "git: —";
        this.filterWorkspaceTree();
      } catch (err) {
        return;
      }
    },

    filterWorkspaceTree() {
      const q = ($("file-filter-input").value || "").trim().toLowerCase();
      const filtered = q
        ? state.workspaceEntries.filter((e) => e.path.toLowerCase().includes(q))
        : state.workspaceEntries;
      $("workspace-tree").innerHTML = filtered.map((e) => `
        <div class="file-row font-code" style="padding-left:${8 + (q ? 0 : e.depth * 14)}px;" onclick="App.onWorkspaceItemClick('${esc(e.path)}', ${e.is_dir})">
          <span style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${e.is_dir ? "📁" : "📄"} ${esc(q ? e.path : e.name)}</span>
          ${e.is_dir ? "" : `<span class="muted" style="font-size:10.5px; flex-shrink:0;">${(e.size / 1024).toFixed(1)}K</span>`}
        </div>
      `).join("") || '<div class="muted">Ничего не найдено</div>';
    },

    async onWorkspaceItemClick(path, isDir) {
      if (isDir) return;
      this.switchFilesSubtab("preview");
      state.previewedFilePath = path;
      $("preview-file-path").textContent = path;
      $("btn-attach-previewed").classList.remove("hidden");
      $("file-preview-code").textContent = "Загрузка файла...";
      try {
        const res = await api(`/api/workspace/file?path=${encodeURIComponent(path)}`);
        $("file-preview-code").textContent = res.content || "(файл пуст)";
      } catch (err) {
        $("file-preview-code").textContent = "Не удалось прочитать файл: " + err.message;
      }
    },

    attachPreviewedFile() {
      if (!state.previewedFilePath) return;
      const inp = $("prompt-input");
      inp.value = (inp.value ? inp.value + " " : "") + "@" + state.previewedFilePath + " ";
      this.navigate("cockpit");
      inp.focus();
      this.toast("Прикреплено @" + state.previewedFilePath);
    },

    async loadSessions() {
      state.sessions = await api("/api/sessions");
      if (state.sessions.length) {
        const target = state.currentSessionId || state.sessions[0].id;
        await this.openSession(target);
      }
      this.renderSessionsSidebar();
    },

    async newSession() {
      const sess = await api("/api/sessions", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title: "Новый чат" }) });
      await this.loadSessions();
      await this.openSession(sess.id);
      this.navigate("cockpit");
    },

    async openSession(sessionId) {
      state.currentSessionId = sessionId;
      state.sessionData = await api(`/api/sessions/${encodeURIComponent(sessionId)}`);
      $("chat-session-title").textContent = state.sessionData.title || "Основная сессия";
      const cps = state.sessionData.checkpoints || [];
      const arts = state.sessionData.artifacts || [];
      $("nav-cp-count").textContent = String(cps.length);
      $("nav-art-count").textContent = String(arts.length);
      this.renderChatMessages();
      this.renderSteps(state.sessionData.steps || []);
      this.renderCheckpoints(cps);
      this.renderArtifacts(arts);
      this.renderSessionsSidebar();
    },

    async deleteSession(id) {
      await api(`/api/sessions/${encodeURIComponent(id)}`, { method: "DELETE" });
      state.currentSessionId = null;
      await this.loadSessions();
    },

    renderSessionsSidebar() {
      $("sidebar-sessions").innerHTML = state.sessions.slice(0, 8).map((s) => `
        <div class="session-mini-item ${s.id === state.currentSessionId ? "active" : ""}" onclick="App.openSession('${esc(s.id)}'); App.navigate('cockpit');">
          <span class="session-mini-title">💬 ${esc(s.title)}</span>
          <button class="btn btn-sm" style="padding:1px 5px; border:none; background:transparent; color:var(--text-muted);" onclick="event.stopPropagation(); App.deleteSession('${esc(s.id)}')" title="Удалить сессию">✕</button>
        </div>
      `).join("");
    },

    renderChatMessages() {
      const msgs = (state.sessionData && state.sessionData.messages) || [];
      const box = $("chat-messages");
      if (!msgs.length) {
        box.innerHTML = `
          <div class="chat-msg">
            <strong style="font-size:14px;">Готов к работе с проектом</strong>
            <div class="muted" style="font-size:12px;">Выберите быструю задачу или напишите свой запрос ниже. Все шаги агента будут отображаться живыми электронами в 3D-атоме слева.</div>
            <div class="welcome-grid">
              <button class="starter-card" onclick="App.runPreset('Изучи структуру текущей рабочей папки и составь понятный обзор модулей')">
                <strong>1. Разобрать структуру проекта</strong>
                <span>Просканирует папку, прочитает ключевые файлы и объяснит архитектуру</span>
              </button>
              <button class="starter-card" onclick="App.runPreset('Проверь проект на возможные баги, слабые места и предложи улучшения')">
                <strong>2. Аудит кода и поиск ошибок</strong>
                <span>Найдёт проблемы безопасности, логики и производительности</span>
              </button>
              <button class="starter-card" onclick="App.runPreset('Создай интерактивный HTML-артефакт с визуальной картой структуры этого проекта')">
                <strong>3. Создать интерактивный артефакт</strong>
                <span>Сгенерирует наглядную страницу и откроет её в разделе «Артефакты»</span>
              </button>
            </div>
          </div>
        `;
        return;
      }

      box.innerHTML = msgs.map((m, msgIdx) => {
        const toolsHtml = (m.tool_calls || []).map((tc, idx) => {
          const bid = `tc_${m.id}_${idx}`;
          const col = tc.ok ? "#34D399" : "#FB7185";
          return `
            <div class="tool-card">
              <div class="tool-card-head font-code" onclick="document.getElementById('${bid}').classList.toggle('hidden')">
                <span><span class="dot" style="background:${col}; margin-right:6px;"></span>${esc(tc.tool)} ${esc(tc.args && (tc.args.path || tc.args.command || tc.args.query || tc.args.title || tc.args.prompt || tc.args.text || tc.args.target || ""))}</span>
                <span class="muted">детали ▾</span>
              </div>
              <div id="${bid}" class="tool-card-body font-code hidden">${esc(tc.output || "")}</div>
            </div>
          `;
        }).join("");

        const mediaHtml = (m.tool_calls || []).filter((tc) => tc.media_item && tc.media_item.url).map((tc) => {
          const it = tc.media_item;
          let body = "";
          if (it.kind === "image") {
            body = `<img src="${esc(it.url)}" alt="${esc(it.prompt || it.filename)}" class="chat-media-img" />`;
          } else if (it.kind === "audio") {
            body = `<audio controls preload="metadata" src="${esc(it.url)}" style="width:100%; height:36px;"></audio>`;
          } else if (it.kind === "video") {
            body = `<video controls preload="metadata" src="${esc(it.url)}" class="chat-media-video"></video>`;
          }
          const icon = it.kind === "audio" ? "🔊" : (it.kind === "video" ? "🎬" : "🖼");
          return `
            <div class="chat-media-card">
              <div class="row-between wrap" style="gap:6px;">
                <span class="font-code" style="font-size:11px; font-weight:600;">${icon} ${esc(it.filename || "media")}</span>
                <span class="bake-chip font-code">${esc(it.engine || "")} · ${esc(it.size_kb || 0)} КБ</span>
              </div>
              ${body}
              <div class="row wrap" style="gap:6px;">
                <a class="btn btn-sm" href="${esc(it.url)}" download="${esc(it.filename || "media")}">⬇ Скачать</a>
                <button class="btn btn-sm" onclick="App.navigate('media-hub')">🎨 Открыть в Медиа-студии</button>
              </div>
            </div>
          `;
        }).join("");

        const speakBtn = m.role !== "user" && (m.content || "").trim()
          ? `<button class="btn btn-sm" style="padding:2px 7px; font-size:10.5px;" onclick="App.speakMessage(${msgIdx})" title="Озвучить ответ через VoiceStudio / Kokoro">🎙 Озвучить</button>`
          : "";
        const metaTxt = m.meta && m.meta.model
          ? `<span class="muted font-code" style="font-size:10.5px;">${esc(m.meta.model)} · ${m.meta.tps || 0} ток/с</span>`
          : "<span></span>";
        const footerHtml = (metaTxt !== "<span></span>" || speakBtn)
          ? `<div class="row-between wrap" style="margin-top:4px;">${metaTxt}${speakBtn}</div>`
          : "";

        return `
          <div class="chat-msg ${m.role === "user" ? "user" : ""}">
            ${toolsHtml}
            ${mediaHtml}
            <div>${renderMarkdown(m.content || "")}</div>
            ${footerHtml}
          </div>
        `;
      }).join("");
      const scroller = $("chat-scroll");
      scroller.scrollTop = scroller.scrollHeight;
    },

    speakMessage(msgIdx) {
      const msgs = (state.sessionData && state.sessionData.messages) || [];
      const m = msgs[msgIdx];
      if (!m || !m.content || !window.MediaUI) return;
      window.MediaUI.speakText(m.content);
    },

    renderSteps(steps) {
      const box = $("steps-container");
      if (!steps || !steps.length) {
        box.classList.add("hidden");
        return;
      }
      box.classList.remove("hidden");
      const icons = { done: "✅", in_progress: "⚡", failed: "❌", pending: "○" };
      box.innerHTML = `<div class="font-code muted" style="font-size:10.5px;">ТЕКУЩИЙ ПЛАН ВЫПОЛНЕНИЯ</div>` + steps.map((s) => `
        <div class="row" style="font-size:12px;"><span>${icons[s.status] || "○"}</span><span>${esc(s.title)}</span></div>
      `).join("");
    },

    renderCheckpoints(cps) {
      const box = $("checkpoints-list");
      if (!cps.length) {
        box.innerHTML = '<div class="muted">В этой сессии агент ещё не менял файлы.</div>';
        return;
      }
      box.innerHTML = cps.slice().reverse().map((c) => `
        <div class="card">
          <div class="row-between font-code" style="font-size:12px;">
            <strong>${esc(c.rel_path)}</strong>
            <span><span style="color:#34D399;">+${c.added}</span> <span style="color:#FB7185;">-${c.removed}</span></span>
          </div>
          <div class="code-viewer font-code" style="max-height:170px; min-height:48px;">${renderDiffHtml(c.diff || "(создан новый файл)")}</div>
          <div class="row-between">
            <span class="muted font-code" style="font-size:11px;">${c.rolled_back ? "Откачено ↩" : c.id}</span>
            ${c.rolled_back ? "" : `<button class="btn btn-sm btn-danger" onclick="App.rollbackCheckpoint('${esc(c.id)}')">↩ Откатить изменение</button>`}
          </div>
        </div>
      `).join("");
    },

    async rollbackCheckpoint(cpId) {
      try {
        const res = await api(`/api/checkpoints/${encodeURIComponent(cpId)}/rollback`, { method: "POST" });
        this.toast("Файл восстановлен: " + res.rel_path);
        if (state.currentSessionId) await this.openSession(state.currentSessionId);
      } catch (err) {
        this.toast("Ошибка отката: " + err.message);
      }
    },

    renderArtifacts(list) {
      const box = $("artifacts-list");
      if (!list.length) {
        box.innerHTML = '<div class="muted">Артефактов в этой сессии пока нет.</div>';
        return;
      }
      box.innerHTML = list.slice().reverse().map((a) => `
        <div class="card" style="cursor:pointer;" onclick="App.openArtifact('${esc(a.id)}', '${esc(a.title)}')">
          <div class="row-between">
            <strong>${esc(a.title)}</strong>
            <span class="chip font-code">${esc(a.kind)}</span>
          </div>
          <div class="muted" style="font-size:11.5px;">${esc(a.summary || "")}</div>
        </div>
      `).join("");
    },

    async openArtifact(artId, title) {
      try {
        const art = await api(`/api/artifacts/${encodeURIComponent(artId)}`);
        $("art-preview-title").textContent = title;
        const kindPill = $("art-preview-kind");
        kindPill.textContent = art.kind;
        kindPill.classList.remove("hidden");
        if (art.kind === "html") {
          $("art-preview-md").classList.add("hidden");
          const frame = $("art-preview-iframe");
          frame.classList.remove("hidden");
          frame.srcdoc = art.content;
        } else {
          $("art-preview-iframe").classList.add("hidden");
          const mdBox = $("art-preview-md");
          mdBox.classList.remove("hidden");
          mdBox.innerHTML = renderMarkdown(art.content);
        }
      } catch (err) {
        this.toast(err.message);
      }
    },

    setStreamingUI(active) {
      state.isStreaming = active;
      $("send-btn").classList.toggle("hidden", active);
      $("stop-btn").classList.toggle("hidden", !active);
      if (!active) {
        $("chat-streaming").classList.add("hidden");
        $("chat-streaming-text").innerHTML = "";
      }
    },

    quickSlash(cmd) {
      $("prompt-input").value = cmd;
      this.sendPrompt();
    },

    runPreset(text) {
      $("prompt-input").value = text;
      this.sendPrompt();
    },

    async sendPrompt() {
      const inp = $("prompt-input");
      const text = inp.value.trim();
      if (!text || state.isStreaming) return;
      inp.value = "";
      this.setStreamingUI(true);
      state.atom.surge(1.1);

      const tempBox = $("chat-messages");
      const div = document.createElement("div");
      div.className = "chat-msg user";
      div.innerHTML = renderMarkdown(text);
      tempBox.appendChild(div);
      $("chat-scroll").scrollTop = $("chat-scroll").scrollHeight;

      try {
        await api("/api/chat/send", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: state.currentSessionId,
            message: text,
            provider: $("provider-select").value,
            model: $("model-select").value,
            mode: state.config ? state.config.mode : "BUILD"
          })
        });
      } catch (err) {
        this.setStreamingUI(false);
        this.toast(err.message);
      }
    },

    async cancelRun() {
      if (!state.currentSessionId) return;
      const btn = $("stop-btn");
      btn.disabled = true;
      btn.textContent = "Остановка...";
      try {
        const res = await api(`/api/chat/${encodeURIComponent(state.currentSessionId)}/cancel`, { method: "POST" });
        this.toast("Выполнение агента остановлено");
        if (!res.ok) {
          this.setStreamingUI(false);
        }
      } catch (err) {
        this.setStreamingUI(false);
        this.toast(err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = "Остановить ■";
      }
    },

    fillSettingsForm() {
      const c = state.config;
      if (!c) return;
      const p = c.providers || {};
      $("cfg-ollama-url").value = (p.ollama && p.ollama.base_url) || "http://127.0.0.1:11434";
      $("cfg-gemini-key").value = (p.gemini && p.gemini.api_key) || "";
      $("cfg-openai-url").value = (p.openai && p.openai.base_url) || "https://api.openai.com/v1";
      $("cfg-openai-key").value = (p.openai && p.openai.api_key) || "";
      $("cfg-openrouter-key").value = (p.openrouter && p.openrouter.api_key) || "";
      $("cfg-anthropic-key").value = (p.anthropic && p.anthropic.api_key) || "";
      $("cfg-workspace").value = c.workspace || "";
      $("cfg-lab-dir").value = c.lab_dir || "";
      $("cfg-temp").value = c.temperature ?? 0.4;
      $("cfg-steps").value = c.max_steps ?? 14;
      $("cfg-ctx").value = c.num_ctx ?? 8192;
      $("cfg-sysprompt").value = c.system_prompt || "";
    },

    async saveSettings() {
      const patch = {
        workspace: $("cfg-workspace").value.trim(),
        lab_dir: $("cfg-lab-dir").value.trim(),
        temperature: parseFloat($("cfg-temp").value || "0.4"),
        max_steps: parseInt($("cfg-steps").value || "14", 10),
        num_ctx: parseInt($("cfg-ctx").value || "8192", 10),
        system_prompt: $("cfg-sysprompt").value,
        providers: {
          ollama: { base_url: $("cfg-ollama-url").value.trim() },
          gemini: { api_key: $("cfg-gemini-key").value.trim() },
          openai: { base_url: $("cfg-openai-url").value.trim(), api_key: $("cfg-openai-key").value.trim() },
          openrouter: { api_key: $("cfg-openrouter-key").value.trim() },
          anthropic: { api_key: $("cfg-anthropic-key").value.trim() }
        }
      };
      state.config = await api("/api/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(patch) });
      await this.loadConfig();
      await this.loadModels();
      await this.loadWorkspaceTree();
      this.toast("Настройки сохранены");
    },

    async loadRulesAndSkills() {
      const [rules, skills] = await Promise.all([api("/api/rules"), api("/api/skills")]);
      $("rules-list").innerHTML = rules.map((r) => `
        <div class="card">
          <div class="row-between">
            <label class="row" style="cursor:pointer;">
              <input type="checkbox" ${r.enabled ? "checked" : ""} onchange="App.toggleRule('${esc(r.id)}', this.checked)" />
              <strong>${esc(r.name)}</strong>
            </label>
            <button class="btn btn-sm btn-danger" onclick="App.deleteRule('${esc(r.id)}')">✕</button>
          </div>
          <div class="muted" style="font-size:11.5px;">${esc(r.content)}</div>
        </div>
      `).join("");

      $("skills-list").innerHTML = skills.map((s) => `
        <div class="card">
          <div class="row-between">
            <label class="row" style="cursor:pointer;">
              ${s.source === "local" ? `<input type="checkbox" ${s.enabled ? "checked" : ""} onchange="App.toggleSkill('${esc(s.id)}', this.checked)" />` : "<span>🧩</span>"}
              <strong class="font-code">${esc(s.name)}</strong>
            </label>
            <div class="row">
              <span class="chip font-code">${esc(s.source || "local")}</span>
              ${s.source === "local" ? `<button class="btn btn-sm btn-danger" onclick="App.deleteSkill('${esc(s.id)}')">✕</button>` : ""}
            </div>
          </div>
          <div class="muted" style="font-size:11.5px;">${esc(s.description || s.content || "")}</div>
        </div>
      `).join("");
    },

    async addRule() {
      const name = $("new-rule-name").value.trim();
      const content = $("new-rule-content").value.trim();
      if (!name || !content) return;
      await api("/api/rules", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name, content, enabled: true }) });
      $("new-rule-name").value = "";
      $("new-rule-content").value = "";
      this.loadRulesAndSkills();
    },

    async toggleRule(id, enabled) {
      const rules = await api("/api/rules");
      const target = rules.find((r) => r.id === id);
      if (!target) return;
      target.enabled = enabled;
      await api("/api/rules", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(target) });
    },

    async deleteRule(id) {
      await api(`/api/rules/${encodeURIComponent(id)}`, { method: "DELETE" });
      this.loadRulesAndSkills();
    },

    async addSkill() {
      const name = $("new-skill-name").value.trim();
      const description = $("new-skill-desc").value.trim();
      const content = $("new-skill-content").value.trim();
      if (!name || !content) return;
      await api("/api/skills", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name, description, content, enabled: true }) });
      $("new-skill-name").value = "";
      $("new-skill-desc").value = "";
      $("new-skill-content").value = "";
      this.loadRulesAndSkills();
    },

    async toggleSkill(id, enabled) {
      const skills = await api("/api/skills");
      const target = skills.find((s) => s.id === id);
      if (!target) return;
      target.enabled = enabled;
      await api("/api/skills", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(target) });
    },

    async deleteSkill(id) {
      await api(`/api/skills/${encodeURIComponent(id)}`, { method: "DELETE" });
      this.loadRulesAndSkills();
    },

    async loadMcpServers() {
      const list = await api("/api/mcp/servers");
      $("mcp-list").innerHTML = list.length
        ? list.map((s) => `
          <div class="card">
            <div class="row-between">
              <strong class="font-code">${esc(s.name)}</strong>
              <span class="chip font-code">${esc(s.status)} · ${(s.tools || []).length} tools</span>
            </div>
            <div class="muted font-code" style="font-size:11px;">${esc(s.command)} ${esc((s.args || []).join(" "))}</div>
            ${s.last_error ? `<div style="color:#FB7185; font-size:11px;">${esc(s.last_error)}</div>` : ""}
            <div class="row">
              <button class="btn btn-sm btn-success" onclick="App.connectMcp('${esc(s.name)}')">Подключить</button>
              <button class="btn btn-sm" onclick="App.disconnectMcp('${esc(s.name)}')">Отключить</button>
              <button class="btn btn-sm btn-danger" onclick="App.deleteMcp('${esc(s.name)}')">Удалить</button>
            </div>
          </div>
        `).join("")
        : '<div class="muted">MCP-серверы пока не добавлены.</div>';
    },

    async addMcpServer() {
      const name = $("mcp-name").value.trim();
      const command = $("mcp-cmd").value.trim();
      const args = $("mcp-args").value.trim().split(/\s+/).filter(Boolean);
      if (!name || !command) return;
      await api("/api/mcp/servers", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name, command, args }) });
      $("mcp-name").value = "";
      $("mcp-cmd").value = "";
      $("mcp-args").value = "";
      this.loadMcpServers();
      this.toast("MCP-сервер добавлен");
    },

    async connectMcp(name) {
      try {
        const res = await api(`/api/mcp/servers/${encodeURIComponent(name)}/connect`, { method: "POST" });
        this.toast(`MCP ${name}: подключено (${(res.tools || []).length} инструментов)`);
        this.loadMcpServers();
      } catch (err) {
        this.toast("Ошибка MCP: " + err.message);
        this.loadMcpServers();
      }
    },

    async disconnectMcp(name) {
      await api(`/api/mcp/servers/${encodeURIComponent(name)}/disconnect`, { method: "POST" });
      this.loadMcpServers();
    },

    async deleteMcp(name) {
      await api(`/api/mcp/servers/${encodeURIComponent(name)}`, { method: "DELETE" });
      this.loadMcpServers();
    },

    async loadAudit() {
      const rows = await api("/api/audit?limit=80");
      $("audit-list").innerHTML = rows.length
        ? rows.map((r) => `
          <div class="card">
            <div class="row-between">
              <strong>${esc(r.tool)}</strong>
              <span class="chip">${esc(r.status)}</span>
            </div>
            <div class="muted">${esc(r.args)}</div>
            <div>${esc(r.summary)}</div>
          </div>
        `).join("")
        : '<div class="muted">Журнал вызовов пока пуст.</div>';
    }
  };

  window.App = App;
  document.addEventListener("DOMContentLoaded", () => App.boot());
})();
