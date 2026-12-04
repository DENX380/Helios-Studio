(function () {
  const $ = (id) => document.getElementById(id);

  function esc(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function api(path, opts = {}) {
    const resp = await fetch(path, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
    return data;
  }

  let stateCache = null;
  let pollHandle = null;
  let activePresetKey = "balanced_auto";
  let selectedModelPath = "";
  let selectedModelLabel = "";
  let lastLocalCardsSig = "";
  let lastProfilesSig = "";
  let hfCatalogRendered = false;
  let lastCmdSig = "";

  const BigUI = {
    init() {
      this.refresh();
      if (!pollHandle) {
        pollHandle = setInterval(() => {
          const onAny = ["page-big-launcher", "page-big-quant", "page-big-cluster"]
            .some((id) => $(id) && $(id).classList.contains("active"));
          if (onAny) this.refresh(true);
        }, 2500);
      }
    },

    switchSourceTab(tab) {
      ["local", "saved", "hf"].forEach((k) => {
        if ($("big-src-" + k + "-tab")) $("big-src-" + k + "-tab").classList.toggle("active", k === tab);
        if ($("big-src-" + k + "-pane")) $("big-src-" + k + "-pane").classList.toggle("hidden", k !== tab);
      });
    },

    switchRightTab(tab) {
      ["test", "bake", "logs", "cmd"].forEach((k) => {
        if ($("big-rtab-" + k)) $("big-rtab-" + k).classList.toggle("active", k === tab);
        if ($("big-rpanel-" + k)) $("big-rpanel-" + k).classList.toggle("active", k === tab);
      });
      if (tab === "cmd") this.updateCommandPreview(true);
      if (tab === "bake") this.updateBakeSummaryChips(true);
    },

    async refresh(silent = false) {
      try {
        const st = await api("/api/big/state");
        stateCache = st;
        this.renderState(st);
      } catch (err) {
        if (!silent) App.toast("Ошибка движка больших моделей: " + err.message);
      }
    },

    renderState(st) {
      const navBadge = $("nav-big-status");
      if (navBadge) navBadge.textContent = st.status === "running" ? "LIVE" : (st.status === "starting" ? "LOAD" : "OFF");

      const statusRu = {
        stopped: "ОСТАНОВЛЕН",
        starting: "ЗАГРУЗКА ВЕСОВ...",
        running: "РАБОТАЕТ · :" + st.port,
        error: "ОШИБКА"
      };
      if ($("big-status-badge")) $("big-status-badge").textContent = statusRu[st.status] || st.status;
      if ($("big-status-lamp")) {
        $("big-status-lamp").className = "big-status-lamp " + (st.status || "stopped");
      }

      const heroTitle = $("big-hero-title");
      const heroSub = $("big-hero-sub");
      if (heroTitle && heroSub) {
        if (st.status === "running") {
          heroTitle.textContent = "Активна модель: " + (st.active_model_name || "local-big-model");
          heroSub.textContent = `OpenAI API готов на порту ${st.port} — можно тестировать справа или открыть в Атом-Кокпите.`;
        } else if (st.status === "starting") {
          heroTitle.textContent = "Загрузка модели: " + (st.active_model_name || "...");
          heroSub.textContent = "Считывание весов с диска и размещение слоёв в памяти (с HDD это занимает 30–90 сек)...";
        } else if (st.status === "error") {
          heroTitle.textContent = "Запуск прерван с ошибкой";
          heroSub.textContent = "Подробности указаны ниже и во вкладке «Лог движка».";
        } else {
          heroTitle.textContent = "Движок больших моделей остановлен";
          heroSub.textContent = "Выберите модель и режим ниже, затем нажмите «Запустить» — Ollama освободит видеопамять автоматически.";
        }
      }

      const errBanner = $("big-error-banner");
      if (errBanner) {
        if (st.error) {
          errBanner.textContent = "⚠ " + st.error;
          errBanner.classList.remove("hidden");
        } else {
          errBanner.classList.add("hidden");
        }
      }

      if ($("big-start-btn")) $("big-start-btn").classList.toggle("hidden", st.running);
      if ($("big-stop-btn")) $("big-stop-btn").classList.toggle("hidden", !st.running);
      if ($("big-use-cockpit-btn")) $("big-use-cockpit-btn").disabled = st.status !== "running";

      const ggufs = st.ggufs || [];
      if ($("big-local-count")) $("big-local-count").textContent = String(ggufs.length);

      if (!selectedModelPath && ggufs.length) {
        selectedModelPath = ggufs[0].path;
        selectedModelLabel = ggufs[0].name;
        if ($("big-model-path")) $("big-model-path").value = selectedModelPath;
      }

      this.renderLocalCards(ggufs);
      this.renderProfiles(st.profiles || [], st.active_profile_slug || "", st.running);
      this.renderPresets(st.presets || {});
      this.renderHfCatalog(st.hf_catalog || []);
      this.renderHfDownload(st.hf_download || {});

      const ggufOpts = ggufs.length
        ? ggufs.map((g) => `<option value="${esc(g.path)}">${esc(g.label)}</option>`).join("")
        : '<option value="">(локальные GGUF не найдены)</option>';

      ["big-draft-select", "qnt-input-select"].forEach((id) => {
        const sel = $(id);
        if (!sel) return;
        const prev = sel.value;
        const prefix = id === "big-draft-select" ? '<option value="">— Без драфт-модели —</option>' : "";
        const nextHtml = prefix + ggufOpts;
        if (sel.dataset.sig !== nextHtml) {
          sel.dataset.sig = nextHtml;
          sel.innerHTML = nextHtml;
          if (prev && Array.from(sel.options).some((o) => o.value === prev)) sel.value = prev;
        }
      });

      if ($("qnt-input-path") && !$("qnt-input-path").value && ggufs.length) {
        $("qnt-input-path").value = ggufs[0].path;
      }

      const qTypes = st.quant_types || [];
      const qSel = $("qnt-type");
      if (qSel && !qSel.options.length && qTypes.length) {
        qSel.innerHTML = qTypes.map((qt) => `<option value="${esc(qt.id)}">${esc(qt.label)}</option>`).join("");
      }

      if ($("big-server-logs")) {
        const logsText = (st.logs || []).join("\n") || "Лог запуска llama-server появится здесь...";
        if ($("big-server-logs").textContent !== logsText) {
          $("big-server-logs").textContent = logsText;
          $("big-server-logs").scrollTop = $("big-server-logs").scrollHeight;
        }
      }

      const q = st.quant || {};
      if ($("qnt-status-text")) {
        $("qnt-status-text").textContent = q.status || "Ожидание";
        $("qnt-progress-bar").style.width = (q.progress || 0) + "%";
        $("qnt-start-btn").classList.toggle("hidden", !!q.running);
        $("qnt-stop-btn").classList.toggle("hidden", !q.running);
        if (q.log && q.log.length) $("qnt-log-box").textContent = q.log.join("\n");
        if (q.output_path && !q.running && !q.error) {
          $("qnt-launch-btn").classList.remove("hidden");
          $("qnt-launch-btn").dataset.path = q.output_path;
        }
      }

      const off = st.offload || {};
      if ($("off-status-text")) {
        $("off-status-text").textContent = off.status || "Ожидание";
        $("off-run-btn").disabled = !!off.running;
        if (off.output) $("off-output-box").textContent = off.output;
      }

      this.updateCommandPreview(false);
    },

    renderLocalCards(ggufs) {
      const box = $("big-local-cards");
      if (!box) return;
      const sig = ggufs.map((g) => `${g.path}:${g.size_gb}`).join("|") + "::" + selectedModelPath;
      if (sig === lastLocalCardsSig) return;
      lastLocalCardsSig = sig;

      if (!ggufs.length) {
        box.innerHTML = '<div class="muted" style="grid-column:1/-1; font-size:12px;">Локальных GGUF-моделей не найдено. Перейдите во вкладку «☁ Скачать с Hugging Face» выше.</div>';
        return;
      }

      box.innerHTML = ggufs.map((g, idx) => {
        const sel = g.path === selectedModelPath ? "selected" : "";
        return `
          <button class="model-pick-card ${sel}" onclick="BigUI.selectLocalModel(${idx})">
            <div class="row-between" style="width:100%;">
              <strong style="font-size:12.5px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${esc(g.name)}</strong>
              <span class="chip font-code">${g.size_gb} ГБ</span>
            </div>
            <div class="row-between" style="width:100%;">
              <span class="muted font-code" style="font-size:11px;">${esc(g.source_label || g.source)}</span>
              <span class="fit-pill ${esc(g.fit_level || "ideal")}">${esc(g.fit_badge || "Готова")}</span>
            </div>
          </button>
        `;
      }).join("");
    },

    selectLocalModel(idx) {
      if (!stateCache || !stateCache.ggufs || !stateCache.ggufs[idx]) return;
      const g = stateCache.ggufs[idx];
      selectedModelPath = g.path;
      selectedModelLabel = g.name;
      $("big-model-path").value = g.path;
      $("big-hf-repo").value = "";
      if (g.suggested_preset && stateCache.presets && stateCache.presets[g.suggested_preset]) {
        this.applyPreset(g.suggested_preset, true);
      }
      lastLocalCardsSig = "";
      this.renderLocalCards(stateCache.ggufs);
      this.updateCommandPreview(true);
      App.toast(`Выбрана модель: ${g.name} (${g.fit_badge})`);
    },

    onManualPathChange() {
      selectedModelPath = $("big-model-path").value.trim();
      selectedModelLabel = selectedModelPath.split(/[\\/]/).pop() || selectedModelPath;
      if (selectedModelPath) $("big-hf-repo").value = "";
      lastLocalCardsSig = "";
      if (stateCache && stateCache.ggufs) this.renderLocalCards(stateCache.ggufs);
      this.updateCommandPreview(true);
    },

    renderPresets(presets) {
      const box = $("big-presets-grid");
      if (!box) return;
      const entries = Object.entries(presets);
      if (!entries.length) return;
      if (!box.children.length) {
        box.innerHTML = entries.map(([key, p]) => `
          <button id="big-preset-${esc(key)}" class="preset-pick-card ${key === activePresetKey ? "active" : ""}" onclick="BigUI.applyPreset('${esc(key)}', false)">
            <span class="preset-badge font-code">${esc(p.badge || "РЕЖИМ")}</span>
            <strong style="font-size:12.5px;">${esc(p.title)}</strong>
            <span class="muted" style="font-size:11.5px; line-height:1.35;">${esc(p.when || p.desc)}</span>
          </button>
        `).join("");
      } else {
        entries.forEach(([key]) => {
          const el = $("big-preset-" + key);
          if (el) el.classList.toggle("active", key === activePresetKey);
        });
      }
    },

    renderHfCatalog(catalog) {
      const box = $("big-hf-catalog");
      if (!box || hfCatalogRendered || !catalog.length) return;
      hfCatalogRendered = true;
      box.innerHTML = catalog.map((item) => `
        <div class="hf-card">
          <div class="row-between">
            <span class="preset-badge font-code">${esc(item.tag)}</span>
            <span class="chip font-code">${esc(item.size_hint)}</span>
          </div>
          <strong style="font-size:12.5px;">${esc(item.title)}</strong>
          <div class="muted" style="font-size:11.5px; line-height:1.35; flex:1;">${esc(item.desc)}</div>
          <div class="row" style="margin-top:4px;">
            <button class="btn btn-sm btn-primary" style="flex:1;" onclick="BigUI.downloadCatalogModel('${esc(item.repo)}', '${esc(item.preset)}')">⬇ Скачать</button>
          </div>
        </div>
      `).join("");
    },

    renderHfDownload(hf) {
      const box = $("big-hf-progress-box");
      if (!box) return;
      const active = !!hf.running || (hf.progress > 0 && hf.progress < 100) || !!hf.error || !!hf.output_path;
      box.classList.toggle("hidden", !active);
      if ($("big-hf-dl-btn")) $("big-hf-dl-btn").disabled = !!hf.running;
      if ($("big-hf-stop-btn")) $("big-hf-stop-btn").classList.toggle("hidden", !hf.running);
      if ($("big-hf-status")) $("big-hf-status").textContent = hf.status || "";
      if ($("big-hf-pct")) $("big-hf-pct").textContent = (hf.progress || 0) + "%";
      if ($("big-hf-bar")) $("big-hf-bar").style.width = (hf.progress || 0) + "%";
    },

    applyPreset(key, silent = false) {
      if (!stateCache || !stateCache.presets || !stateCache.presets[key]) return;
      const p = stateCache.presets[key];
      activePresetKey = key;
      $("big-backend").value = p.backend || "vulkan";
      $("big-ngl").value = p.ngl ?? 99;
      $("big-cpu-moe").checked = !!p.cpu_moe;
      $("big-n-cpu-moe").value = p.n_cpu_moe ?? 0;
      $("big-fa").value = p.flash_attn || "on";
      $("big-kv-k").value = p.kv_k || "q8_0";
      $("big-kv-v").value = p.kv_v || "q8_0";
      if ($("big-kv-preset")) $("big-kv-preset").value = p.kv_k || "q8_0";
      $("big-ctx").value = String(p.ctx_size || 4096);
      $("big-load-mode").value = p.load_mode || "auto";
      $("big-fit").value = p.fit || "on";
      $("big-spec-type").value = p.spec_type || "none";
      if (p.spec_draft_n_max) $("big-spec-n").value = p.spec_draft_n_max;

      if ($("big-offload-mode")) {
        if (p.fit === "on" && (p.ngl ?? 99) >= 90) $("big-offload-mode").value = "auto";
        else if ((p.ngl ?? 99) <= 16) $("big-offload-mode").value = "hybrid_12";
        else if ((p.ngl ?? 99) <= 30) $("big-offload-mode").value = "hybrid_24";
        else $("big-offload-mode").value = "full_gpu";
      }

      this.renderPresets(stateCache.presets);
      this.updateCommandPreview(true);
      if (!silent) App.toast("Режим: " + p.title);
    },

    applyKvPreset() {
      const val = $("big-kv-preset").value;
      $("big-kv-k").value = val;
      $("big-kv-v").value = val;
      this.updateCommandPreview(true);
    },

    applyOffloadSelect() {
      const mode = $("big-offload-mode").value;
      if (mode === "auto") {
        $("big-ngl").value = 99;
        $("big-fit").value = "on";
      } else if (mode === "full_gpu") {
        $("big-ngl").value = 99;
        $("big-fit").value = "off";
      } else if (mode === "hybrid_24") {
        $("big-ngl").value = 24;
        $("big-fit").value = "on";
      } else if (mode === "hybrid_12") {
        $("big-ngl").value = 12;
        $("big-fit").value = "on";
      }
      this.updateCommandPreview(true);
    },

    collectParams() {
      const rpcRaw = ($("big-rpc-nodes").value || "").split(",").map((s) => s.trim()).filter(Boolean);
      return {
        model_path: $("big-model-path").value.trim(),
        model_label: selectedModelLabel || $("big-model-path").value.trim().split(/[\\/]/).pop() || "",
        hf_repo: $("big-hf-repo").value.trim(),
        backend: $("big-backend").value,
        ngl: parseInt($("big-ngl").value || "99", 10),
        cpu_moe: $("big-cpu-moe").checked,
        n_cpu_moe: parseInt($("big-n-cpu-moe").value || "0", 10),
        override_tensor: $("big-ot").value.trim(),
        flash_attn: $("big-fa").value,
        kv_k: $("big-kv-k").value,
        kv_v: $("big-kv-v").value,
        ctx_size: parseInt($("big-ctx").value || "4096", 10),
        load_mode: $("big-load-mode").value,
        fit: $("big-fit").value,
        spec_type: $("big-spec-type").value,
        draft_model_path: $("big-draft-select").value,
        spec_draft_n_max: parseInt($("big-spec-n").value || "4", 10),
        rpc_nodes: rpcRaw,
        threads: parseInt($("big-threads").value || "0", 10)
      };
    },

    async updateCommandPreview(force = false) {
      const box = $("big-cmd-preview");
      if (!box) return;
      const params = this.collectParams();
      const sig = JSON.stringify(params);
      if (force) this.updateBakeSummaryChips(false);
      if (!force && sig === lastCmdSig) return;
      lastCmdSig = sig;
      this.updateBakeSummaryChips(false);
      if (!params.model_path && !params.hf_repo) {
        box.textContent = "Выберите модель слева, чтобы увидеть итоговую команду llama-server.";
        return;
      }
      try {
        const res = await api("/api/big/preview_cmd", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(params)
        });
        box.textContent = res.command;
      } catch (err) {
        box.textContent = err.message;
      }
    },

    async copyCommand() {
      const txt = ($("big-cmd-preview") && $("big-cmd-preview").textContent) || "";
      if (!txt) return;
      try {
        await navigator.clipboard.writeText(txt);
        App.toast("Команда скопирована в буфер обмена");
      } catch (_) {
        App.toast("Не удалось скопировать команду");
      }
    },

    async downloadCatalogModel(repo, preset) {
      $("big-hf-repo").value = repo;
      if (preset) this.applyPreset(preset, true);
      await this.downloadCustomHf();
    },

    async downloadCustomHf() {
      const repo = $("big-hf-repo").value.trim();
      if (!repo) {
        App.toast("Введите репозиторий Hugging Face, например unsloth/Qwen3-8B-GGUF:Q4_K_M");
        return;
      }
      try {
        await api("/api/big/hf/download", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ repo })
        });
        App.toast("Началось скачивание GGUF с Hugging Face...");
        this.refresh();
      } catch (err) {
        App.toast("Ошибка загрузки: " + err.message);
      }
    },

    async stopHfDownload() {
      await api("/api/big/hf/stop", { method: "POST" });
      App.toast("Скачивание отменено");
      this.refresh();
    },

    async startServer() {
      try {
        const res = await api("/api/big/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(this.collectParams())
        });
        if (res.downloading) {
          this.switchSourceTab("hf");
          App.toast("Сначала скачиваем GGUF с Hugging Face, затем сервер запустится автоматически");
        } else {
          this.switchRightTab("logs");
          App.toast("Запуск модели (Ollama автоматически освободит VRAM)...");
        }
        this.refresh();
      } catch (err) {
        App.toast("Ошибка запуска: " + err.message);
      }
    },

    async stopServer() {
      await api("/api/big/stop", { method: "POST" });
      App.toast("Движок больших моделей остановлен, VRAM свободна");
      this.refresh();
    },

    async connectToCockpit() {
      try {
        await api("/api/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ provider: "llama_engine", model: "local-big-model" })
        });
        await App.loadConfig();
        await App.loadModels();
        $("provider-select").value = "llama_engine";
        App.populateModelSelect();
        App.navigate("cockpit");
        if (App.loadModelTopology) App.loadModelTopology();
        App.toast("Модель из Big Engine подключена к Нейро-Кокпиту!");
      } catch (err) {
        App.toast(err.message);
      }
    },

    async runQuickTestChat() {
      const prompt = $("big-test-prompt").value.trim();
      if (!prompt) return;
      const fastMode = $("big-test-fast") ? $("big-test-fast").checked : true;
      $("big-test-btn").disabled = true;
      $("big-test-output").textContent = "Генерация ответа...";
      try {
        const res = await api("/api/big/test_chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt, fast_mode: fastMode })
        });
        $("big-test-output").textContent = res.content || "(пустой ответ)";
        if ($("big-test-metrics")) {
          $("big-test-metrics").textContent = `${res.tps} ток/с · ${res.tokens} ток · ${res.duration}с`;
          $("big-test-metrics").classList.remove("hidden");
        }
      } catch (err) {
        $("big-test-output").textContent = "Ошибка: " + err.message;
      } finally {
        $("big-test-btn").disabled = false;
      }
    },

    async startQuantize() {
      try {
        await api("/api/big/quantize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            input_path: $("qnt-input-path").value.trim(),
            quant_type: $("qnt-type").value,
            output_name: $("qnt-out-name").value.trim(),
            target_bpw: $("qnt-bpw").value.trim(),
            target_size: $("qnt-size").value.trim(),
            imatrix_path: $("qnt-imatrix").value.trim(),
            allow_requantize: $("qnt-requant").checked,
            leave_output_tensor: $("qnt-leave-out").checked
          })
        });
        App.toast("Квантизация GGUF запущена (прогресс в Атоме)");
        this.refresh();
      } catch (err) {
        App.toast("Ошибка квантизации: " + err.message);
      }
    },

    async stopQuantize() {
      await api("/api/big/quantize/stop", { method: "POST" });
      App.toast("Квантизация остановлена");
      this.refresh();
    },

    useQuantizedInLauncher() {
      const p = $("qnt-launch-btn").dataset.path;
      if (!p) return;
      selectedModelPath = p;
      selectedModelLabel = p.split(/[\\/]/).pop() || p;
      $("big-model-path").value = p;
      $("big-hf-repo").value = "";
      this.switchSourceTab("local");
      App.navigate("big-launcher");
      this.refresh();
      this.updateCommandPreview(true);
      App.toast("Сжатый GGUF выбран для запуска");
    },

    async checkRpcNodes() {
      const nodes = $("rpc-nodes-input").value.split(/[\n,]+/).map((s) => s.trim()).filter(Boolean);
      if (!nodes.length) {
        App.toast("Введите хотя бы один адрес IP:порт");
        return;
      }
      try {
        const res = await api("/api/big/rpc/check", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ nodes })
        });
        $("rpc-check-results").innerHTML = (res.results || []).map((r) => `
          <div class="card">
            <div class="row-between font-code">
              <strong>${esc(r.node)}</strong>
              <span class="chip" style="color:${r.online ? "#34D399" : "#FB7185"};">${r.online ? `ОНЛАЙН · ${r.latency_ms}ms` : "НЕДОСТУПЕН"}</span>
            </div>
            ${r.error ? `<div class="muted" style="font-size:11px;">${esc(r.error)}</div>` : ""}
          </div>
        `).join("");
      } catch (err) {
        App.toast(err.message);
      }
    },

    pushRpcToLauncher() {
      const nodes = $("rpc-nodes-input").value.split(/[\n,]+/).map((s) => s.trim()).filter(Boolean);
      $("big-rpc-nodes").value = nodes.join(",");
      App.navigate("big-launcher");
      this.updateCommandPreview(true);
      App.toast("RPC-узлы переданы в профи-настройки запуска");
    },

    async runDiskOffload() {
      const modelId = $("off-model-id").value.trim();
      const prompt = $("off-prompt").value.trim();
      if (!modelId || !prompt) {
        App.toast("Укажите HF-модель и промпт");
        return;
      }
      try {
        await api("/api/big/offload/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model_id: modelId,
            prompt,
            max_vram_gb: parseFloat($("off-vram").value || "4"),
            max_ram_gb: parseFloat($("off-ram").value || "12"),
            load_4bit: $("off-4bit").checked
          })
        });
        App.toast("Послойный Disk-Offload запущен (прогресс в Атоме)");
        this.refresh();
      } catch (err) {
        App.toast("Ошибка Offload: " + err.message);
      }
    },

    suggestBakeName() {
      const p = this.collectParams();
      const base = (selectedModelLabel || p.model_path.split(/[\\/]/).pop() || "model")
        .replace(/\.gguf$/i, "")
        .replace(/:latest$/i, "")
        .replace(/[^a-zA-Z0-9._-]+/g, "-")
        .replace(/^-+|-+$/g, "")
        .toLowerCase();
      const ctxTag = p.ctx_size >= 1024 && p.ctx_size % 1024 === 0 ? `${p.ctx_size / 1024}k` : String(p.ctx_size);
      const tags = [base, ctxTag, p.backend === "vulkan" ? "vk" : p.backend];
      if (p.cpu_moe) tags.push("moe");
      if (p.spec_type && p.spec_type !== "none") tags.push("spec");
      return tags.filter(Boolean).join("-").slice(0, 42);
    },

    openBakePanel() {
      this.switchRightTab("bake");
      if ($("big-bake-name")) $("big-bake-name").value = this.suggestBakeName();
      this.updateBakeSummaryChips(true);
    },

    updateBakeSummaryChips(fillNameIfEmpty = false) {
      const box = $("big-bake-summary-chips");
      if (!box) return;
      const p = this.collectParams();
      const chips = [];
      chips.push(selectedModelLabel || (p.model_path ? p.model_path.split(/[\\/]/).pop() : "Модель не выбрана"));
      chips.push((p.backend || "vulkan").toUpperCase());
      chips.push(p.ctx_size >= 1024 && p.ctx_size % 1024 === 0 ? `Контекст ${p.ctx_size / 1024}K` : `Контекст ${p.ctx_size}`);
      if (p.kv_k && p.kv_k !== "f16") chips.push(`KV ${p.kv_k.toUpperCase()}`);
      if (p.flash_attn === "on") chips.push("Flash Attn");
      if (p.fit === "on") chips.push("Auto-Fit");
      if (p.ngl < 99 && p.backend !== "cpu") chips.push(`GPU ${p.ngl} слоёв`);
      if (p.cpu_moe) chips.push(p.n_cpu_moe > 0 ? `MoE CPU (${p.n_cpu_moe})` : "MoE -> RAM");
      if (p.spec_type && p.spec_type !== "none") chips.push(`Speculative (${p.spec_type})`);
      if (p.load_mode && p.load_mode !== "auto") chips.push(`SSD ${p.load_mode.toUpperCase()}`);
      if (p.rpc_nodes && p.rpc_nodes.length) chips.push(`RPC ×${p.rpc_nodes.length}`);
      box.innerHTML = chips.map((c) => `<span class="bake-chip">${esc(c)}</span>`).join("");
      if (fillNameIfEmpty && $("big-bake-name") && !$("big-bake-name").value.trim()) {
        $("big-bake-name").value = this.suggestBakeName();
      }
    },

    async bakeCurrentModel() {
      const params = this.collectParams();
      if (!params.model_path) {
        App.toast("Сначала выберите локальную модель в Шаге 1 (или скачайте с Hugging Face)");
        return;
      }
      const name = ($("big-bake-name").value || "").trim() || this.suggestBakeName();
      $("big-bake-name").value = name;
      const btn = $("big-bake-submit-btn");
      btn.disabled = true;
      btn.textContent = "⏳ Вшиваем конфигурацию...";
      try {
        const res = await api("/api/big/profiles/bake", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name,
            notes: ($("big-bake-notes").value || "").trim(),
            system_prompt: ($("big-bake-system").value || "").trim(),
            temperature: parseFloat($("big-bake-temp").value || "0.4"),
            preset: activePresetKey,
            fast_mode: $("big-test-fast") ? $("big-test-fast").checked : true,
            save_profile: $("big-bake-opt-profile").checked,
            bake_ollama: $("big-bake-opt-ollama").checked,
            export_bundle: $("big-bake-opt-bundle").checked,
            source_ollama_name: selectedModelLabel,
            params
          })
        });
        const prof = res.profile || {};
        const resultCard = $("big-bake-result");
        resultCard.classList.remove("hidden");
        $("big-bake-res-title").textContent = `✓ Модель «${prof.name || name}» сохранена`;

        const lines = [];
        lines.push(`<b>Профиль HELIOS (Big Engine):</b> <code>${esc(prof.slug)}</code>`);
        if (prof.ollama_name) lines.push(`<b>Вшита в Ollama:</b> <code>${esc(prof.ollama_name)}</code>`);
        else if (prof.ollama_error) lines.push(`<span style="color:#FBBF24;"><b>Ollama:</b> ${esc(prof.ollama_error)}</span>`);
        if (prof.bat_path) lines.push(`<b>Автономный запуск:</b> <code>${esc(prof.bat_path)}</code>`);
        $("big-bake-res-details").innerHTML = lines.join("<br/>");
        $("big-bake-res-mf").textContent = res.modelfile || "";

        const acts = [];
        acts.push(`<button class="btn btn-sm btn-primary" onclick="BigUI.launchProfile('${esc(prof.slug)}')">🚀 Запустить</button>`);
        acts.push(`<button class="btn btn-sm btn-success" onclick="BigUI.useProfileInCockpit('${esc(prof.slug)}', 'llama_engine')">⚛ В чат (Big Engine)</button>`);
        if (prof.ollama_name) {
          acts.push(`<button class="btn btn-sm" onclick="BigUI.useProfileInCockpit('${esc(prof.ollama_name)}', 'ollama')">⚛ В чат (Ollama)</button>`);
        }
        if (prof.bundle_dir) {
          acts.push(`<button class="btn btn-sm" onclick="BigUI.openProfileFolder('${esc(prof.slug)}')">📂 Папка .bat</button>`);
        }
        $("big-bake-res-actions").innerHTML = acts.join("");

        await this.refresh();
        if (window.App && App.loadModels) await App.loadModels();
        App.toast(`Конфигурация вшита и сохранена: ${prof.slug}`);
      } catch (err) {
        App.toast("Ошибка сохранения модели: " + err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = "💾 Вшить конфигурацию и сохранить модель";
      }
    },

    renderProfiles(profiles, activeSlug, running) {
      if ($("big-profiles-count")) $("big-profiles-count").textContent = String(profiles.length);
      const box = $("big-profiles-list");
      if (!box) return;
      const sig = profiles.map((p) => `${p.id}:${p.updated_at}:${p.ollama_name}`).join("|") + "::" + (running ? activeSlug : "");
      if (sig === lastProfilesSig) return;
      lastProfilesSig = sig;

      if (!profiles.length) {
        box.innerHTML = '<div class="muted" style="font-size:12px;">Сохранённых сборок пока нет. Настройте модель во вкладке «На ПК», затем нажмите «💾 Вшить в модель» в верхней панели.</div>';
        return;
      }

      box.innerHTML = profiles.map((p) => {
        const isLive = running && activeSlug === p.slug;
        const badges = (p.badges || []).map((b) => `<span class="bake-chip font-code">${esc(b)}</span>`).join("");
        return `
          <div class="profile-card ${isLive ? "active-run" : ""}">
            <div class="row-between wrap">
              <div>
                <strong style="font-size:13px;">${esc(p.name)}</strong>
                <span class="muted font-code" style="font-size:11px; margin-left:6px;">${esc(p.source_name || "")} · ${p.size_gb || 0} ГБ</span>
              </div>
              <div class="row">
                ${p.ollama_name ? `<span class="fit-pill ideal font-code">Ollama: ${esc(p.ollama_name)}</span>` : ""}
                ${isLive ? '<span class="fit-pill ideal font-code">LIVE</span>' : ""}
              </div>
            </div>
            ${p.notes ? `<div class="muted" style="font-size:11.5px;">${esc(p.notes)}</div>` : ""}
            <div class="bake-chip-row">${badges}</div>
            <div class="row wrap">
              <button class="btn btn-sm btn-primary" onclick="BigUI.launchProfile('${esc(p.slug)}')">🚀 Запустить</button>
              <button class="btn btn-sm btn-success" onclick="BigUI.useProfileInCockpit('${esc(p.slug)}', 'llama_engine')">⚛ В чат</button>
              <button class="btn btn-sm" onclick="BigUI.loadProfileIntoForm('${esc(p.slug)}')">⚙ В форму</button>
              ${p.bundle_dir ? `<button class="btn btn-sm" onclick="BigUI.openProfileFolder('${esc(p.slug)}')">📂 .bat</button>` : ""}
              <button class="btn btn-sm btn-danger" onclick="BigUI.deleteProfile('${esc(p.id)}', '${esc(p.slug)}', ${p.ollama_name ? "true" : "false"})">🗑</button>
            </div>
          </div>
        `;
      }).join("");
    },

    async launchProfile(slug) {
      try {
        await api(`/api/big/profiles/${encodeURIComponent(slug)}/launch`, { method: "POST" });
        this.switchRightTab("logs");
        App.toast(`Запуск сохранённой сборки: ${slug}`);
        this.refresh();
      } catch (err) {
        App.toast("Ошибка запуска сборки: " + err.message);
      }
    },

    loadProfileIntoForm(slug) {
      if (!stateCache || !stateCache.profiles) return;
      const p = stateCache.profiles.find((x) => x.slug === slug || x.id === slug);
      if (!p) return;
      const pr = p.params || {};
      selectedModelPath = pr.model_path || "";
      selectedModelLabel = p.source_name || pr.model_label || p.name;
      $("big-model-path").value = selectedModelPath;
      $("big-hf-repo").value = "";
      if (p.preset) activePresetKey = p.preset;
      $("big-backend").value = pr.backend || "vulkan";
      $("big-ngl").value = pr.ngl ?? 99;
      $("big-fit").value = pr.fit || "on";
      $("big-cpu-moe").checked = !!pr.cpu_moe;
      $("big-n-cpu-moe").value = pr.n_cpu_moe ?? 0;
      $("big-fa").value = pr.flash_attn || "on";
      $("big-kv-k").value = pr.kv_k || "q8_0";
      $("big-kv-v").value = pr.kv_v || "q8_0";
      if ($("big-kv-preset")) $("big-kv-preset").value = pr.kv_k || "q8_0";
      $("big-ctx").value = String(pr.ctx_size || 4096);
      $("big-load-mode").value = pr.load_mode || "auto";
      $("big-threads").value = pr.threads ?? 0;
      $("big-spec-type").value = pr.spec_type || "none";
      $("big-spec-n").value = pr.spec_draft_n_max ?? 5;
      $("big-ot").value = pr.override_tensor || "";
      $("big-rpc-nodes").value = (pr.rpc_nodes || []).join(",");
      if ($("big-bake-name")) $("big-bake-name").value = p.name || p.slug;
      if ($("big-bake-notes")) $("big-bake-notes").value = p.notes || "";
      if ($("big-bake-system")) $("big-bake-system").value = p.system_prompt || "";
      if ($("big-bake-temp")) $("big-bake-temp").value = p.temperature ?? 0.4;
      lastLocalCardsSig = "";
      this.renderLocalCards(stateCache.ggufs || []);
      this.renderPresets(stateCache.presets || {});
      this.updateCommandPreview(true);
      App.toast(`Параметры сборки «${p.name}» загружены в редактор`);
    },

    async useProfileInCockpit(modelName, provider) {
      try {
        await api("/api/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ provider, model: modelName })
        });
        await App.loadConfig();
        await App.loadModels();
        $("provider-select").value = provider;
        App.populateModelSelect();
        $("model-select").value = modelName;
        App.navigate("cockpit");
        App.toast(`Модель «${modelName}» (${provider === "llama_engine" ? "Big Engine" : "Ollama"}) выбрана в чате!`);
      } catch (err) {
        App.toast(err.message);
      }
    },

    async openProfileFolder(slug) {
      try {
        await api(`/api/big/profiles/${encodeURIComponent(slug)}/open_folder`, { method: "POST" });
      } catch (err) {
        App.toast(err.message);
      }
    },

    async deleteProfile(id, slug, hasOllama) {
      const rmOllama = hasOllama ? confirm(`Удалить сборку «${slug}» также из Ollama? (OK = удалить везде, Отмена = удалить только из HELIOS)`) : false;
      try {
        await api(`/api/big/profiles/${encodeURIComponent(id)}?remove_ollama=${rmOllama}&remove_bundle=true`, { method: "DELETE" });
        await this.refresh();
        if (window.App && App.loadModels) await App.loadModels();
        App.toast(`Сборка «${slug}» удалена`);
      } catch (err) {
        App.toast(err.message);
      }
    }
  };

  window.BigUI = BigUI;
})();
