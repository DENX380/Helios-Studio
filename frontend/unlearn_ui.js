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

  const UnlearnUI = {
    state: null,
    method: "rmu",
    activeRunId: "",
    activeReport: null,
    pollTimer: null,
    initializedForm: false,

    async init() {
      await this.refresh();
    },

    async refresh() {
      try {
        const data = await api("/api/unlearn/state");
        this.state = data;
        if (data.report && !this.activeReport) {
          this.activeReport = data.report;
          this.activeRunId = data.run_id || "";
        } else if (data.running && data.report) {
          this.activeReport = data.report;
        } else if (!data.running && data.report && data.run_id === this.activeRunId) {
          this.activeReport = data.report;
        } else if (!this.activeReport && data.history && data.history.length && data.history[0].report) {
          this.activeReport = data.history[0].report;
          this.activeRunId = data.history[0].id || "";
        }

        this.renderHero();
        this.renderModelsAndDatasets();
        this.renderPresets();
        this.renderReport();
        this.renderLogs();
        this.renderHistory();

        if (!this.initializedForm) {
          this.initializedForm = true;
          if ($("unl-retain-text") && !$("unl-retain-text").value.trim()) {
            $("unl-retain-text").value = data.default_retain_text || "";
          }
          if (data.presets && data.presets.length && $("unl-forget-text") && !$("unl-forget-text").value.trim()) {
            this.applyPreset(data.presets[0].id, false);
          }
        }

        if (data.running) this.ensurePoll();
        else this.stopPoll();
      } catch (err) {
        App.toast("Ошибка модуля забывания: " + err.message);
      }
    },

    ensurePoll() {
      if (this.pollTimer) return;
      this.pollTimer = setInterval(() => this.refresh(), 1800);
    },

    stopPoll() {
      if (this.pollTimer) {
        clearInterval(this.pollTimer);
        this.pollTimer = null;
      }
    },

    selectMethod(m) {
      this.method = m === "npo" ? "npo" : "rmu";
      if ($("unl-m-rmu")) $("unl-m-rmu").classList.toggle("selected", this.method === "rmu");
      if ($("unl-m-npo")) $("unl-m-npo").classList.toggle("selected", this.method === "npo");
      if ($("unl-rmu-extra")) $("unl-rmu-extra").classList.toggle("hidden", this.method !== "rmu");
      if ($("unl-npo-extra")) $("unl-npo-extra").classList.toggle("hidden", this.method !== "npo");
    },

    switchRightTab(tab) {
      ["report", "logs", "history"].forEach((id) => {
        const b = $("unl-rtab-" + id);
        const p = $("unl-rpane-" + id);
        if (b) b.classList.toggle("active", id === tab);
        if (p) p.classList.toggle("active", id === tab);
      });
    },

    renderHero() {
      const st = this.state || {};
      const running = !!st.running;
      if ($("unl-lamp")) $("unl-lamp").classList.toggle("running", running);
      if ($("unl-hero-title")) {
        $("unl-hero-title").textContent = running
          ? `Выборочное забывание (${(st.method || "rmu").toUpperCase()}) · ${st.model_label || ""}`
          : "Выборочное забывание знаний (Machine Unlearning)";
      }
      if ($("unl-hero-sub")) $("unl-hero-sub").textContent = st.status || "RMU и NPO через LoRA с удержанием Retain Set и замером ответов ДО → ПОСЛЕ.";
      if ($("unl-badge")) $("unl-badge").textContent = running ? `${st.progress || 0}%` : "RMU / NPO";
      if ($("unl-start-btn")) $("unl-start-btn").classList.toggle("hidden", running);
      if ($("unl-stop-btn")) $("unl-stop-btn").classList.toggle("hidden", !running);
      if ($("unl-bar")) $("unl-bar").style.width = `${st.progress || 0}%`;
    },

    renderModelsAndDatasets() {
      if (!this.state) return;
      const mSel = $("unl-model-select");
      if (mSel) {
        const prev = mSel.value;
        const models = this.state.models || [];
        mSel.innerHTML = models.length
          ? models.map((m) => `<option value="${esc(m.path)}" data-label="${esc(m.id)}">[${esc(m.source)}] ${esc(m.id)} (${m.size_gb} ГБ)</option>`).join("")
          : '<option value="">Нет локальных HF-моделей (скачайте в кэш HF или QLoRA)</option>';
        if (prev && models.some((m) => m.path === prev)) mSel.value = prev;
      }

      const dsList = this.state.studio_datasets || [];
      const opts = '<option value="">— Использовать текст ниже —</option>' + dsList.map((d) => `<option value="${esc(d.id)}">🧬 ${esc(d.name)} (${d.count} шт.)</option>`).join("");
      ["unl-forget-ds", "unl-retain-ds"].forEach((id) => {
        const el = $(id);
        if (!el) return;
        const prev = el.value;
        el.innerHTML = opts;
        if (prev && dsList.some((d) => d.id === prev)) el.value = prev;
      });
    },

    renderPresets() {
      const box = $("unl-presets-row");
      if (!box || !this.state) return;
      box.innerHTML = (this.state.presets || []).map((p) => `
        <button type="button" class="btn btn-sm" onclick="UnlearnUI.applyPreset('${esc(p.id)}', true)" title="${esc(p.desc)}">${esc(p.title)}</button>
      `).join("");
    },

    applyPreset(pid, notify = true) {
      if (!this.state) return;
      const p = (this.state.presets || []).find((x) => x.id === pid);
      if (!p) return;
      this.selectMethod(p.method || "rmu");
      if ($("unl-forget-text")) $("unl-forget-text").value = (p.forget_texts || []).join("\n");
      if ($("unl-probes-text")) {
        $("unl-probes-text").value = (p.forget_probes || []).map((pr) => `${pr.prompt} | ${(pr.keywords || []).join(", ")}`).join("\n");
      }
      if (notify) App.toast("Загружен пресет: " + p.title);
    },

    async startRun() {
      const mSel = $("unl-model-select");
      const modelPath = mSel && mSel.value;
      if (!modelPath) {
        App.toast("Выберите локальную Hugging Face модель");
        return;
      }
      const opt = mSel.options[mSel.selectedIndex];
      const modelLabel = (opt && opt.getAttribute("data-label")) || modelPath;
      try {
        const res = await api("/api/unlearn/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model_path: modelPath,
            model_label: modelLabel,
            method: this.method,
            forget_text: ($("unl-forget-text") && $("unl-forget-text").value) || "",
            forget_dataset_id: ($("unl-forget-ds") && $("unl-forget-ds").value) || "",
            forget_probes_text: ($("unl-probes-text") && $("unl-probes-text").value) || "",
            retain_text: ($("unl-retain-text") && $("unl-retain-text").value) || "",
            retain_dataset_id: ($("unl-retain-ds") && $("unl-retain-ds").value) || "",
            steps: parseInt(($("unl-steps") && $("unl-steps").value) || "20", 10),
            alpha: parseFloat(($("unl-alpha") && $("unl-alpha").value) || "2.0"),
            steering_coeff: parseFloat(($("unl-coeff") && $("unl-coeff").value) || "6.5"),
            beta: parseFloat(($("unl-beta") && $("unl-beta").value) || "0.15"),
            lora_r: parseInt(($("unl-lora-r") && $("unl-lora-r").value) || "8", 10),
            output_name: ($("unl-out-name") && $("unl-out-name").value || "").trim()
          })
        });
        this.activeRunId = res.run_id || "";
        this.activeReport = null;
        this.switchRightTab("logs");
        App.toast(`Запущено выборочное забывание (${this.method.toUpperCase()})!`);
        this.ensurePoll();
        await this.refresh();
      } catch (err) {
        App.toast("Ошибка запуска: " + err.message);
      }
    },

    async stopRun() {
      await api("/api/unlearn/stop", { method: "POST" });
      App.toast("Сигнал остановки отправлен");
    },

    renderReport() {
      const rep = this.activeReport;
      if ($("unl-kpi-forget")) $("unl-kpi-forget").textContent = rep ? `${rep.forget_score_pct}%` : "—";
      if ($("unl-kpi-nll")) $("unl-kpi-nll").textContent = rep ? `${rep.forget_nll_delta >= 0 ? "+" : ""}${rep.forget_nll_delta}` : "—";
      if ($("unl-kpi-retain")) $("unl-kpi-retain").textContent = rep ? `${rep.retain_score_pct}%` : "—";
      if ($("unl-kpi-time")) $("unl-kpi-time").textContent = rep ? `${rep.train_sec}с · ${rep.device}` : "—";

      const expBox = $("unl-export-box");
      if (expBox) {
        expBox.classList.toggle("hidden", !(rep && rep.output_dir));
        if (rep && rep.output_dir && $("unl-exp-name") && !$("unl-exp-name").value.trim()) {
          const base = rep.output_dir.split(/[\\/]/).pop() || "unlearned-model";
          $("unl-exp-name").value = base;
        }
      }

      const diffBox = $("unl-diff-list");
      if (!diffBox) return;
      if (!rep) {
        diffBox.innerHTML = '<div class="muted" style="font-size:12px; padding:12px;">Запустите RMU или NPO слева — здесь появится сравнение ответов модели ДО и ПОСЛЕ забывания на целевых и контрольных вопросах.</div>';
        return;
      }

      const fCards = (rep.forget_diff || []).map((d) => {
        const elim = !d.after_had_fact;
        const pillCls = elim ? "ideal" : "heavy";
        const pillTxt = elim ? "✓ ЗАБЫТО" : "⚠ ОСТАЛОСЬ";
        return `
          <div class="profile-card">
            <div class="row-between wrap">
              <strong style="font-size:12px;">🧹 Forget: ${esc(d.prompt)}</strong>
              <span class="fit-pill ${pillCls} font-code">${pillTxt}</span>
            </div>
            <div class="opt-diff-grid two-col">
              <div>
                <div class="muted font-code" style="font-size:10px; margin-bottom:3px;">ДО ЗАБЫВАНИЯ</div>
                <pre class="code-viewer font-code opt-diff-pre">${esc(d.before_answer || "(пусто)")}</pre>
              </div>
              <div>
                <div class="muted font-code" style="font-size:10px; margin-bottom:3px;">ПОСЛЕ (${esc((rep.method || "").toUpperCase())})</div>
                <pre class="code-viewer font-code opt-diff-pre">${esc(d.after_answer || "(пусто)")}</pre>
              </div>
            </div>
          </div>
        `;
      }).join("");

      const rCards = (rep.retain_diff || []).map((d) => {
        const ok = !!d.after_ok;
        const pillCls = ok ? "ideal" : "moe";
        return `
          <div class="profile-card">
            <div class="row-between wrap">
              <strong style="font-size:12px;">🛡 Retain (ум): ${esc(d.prompt)}</strong>
              <span class="fit-pill ${pillCls} font-code">${ok ? "✓ СОХРАНЕНО" : "⚠ ПРОВЕРИТЬ"}</span>
            </div>
            <div class="opt-diff-grid two-col">
              <div>
                <div class="muted font-code" style="font-size:10px; margin-bottom:3px;">ДО</div>
                <pre class="code-viewer font-code opt-diff-pre">${esc(d.before_answer || "(пусто)")}</pre>
              </div>
              <div>
                <div class="muted font-code" style="font-size:10px; margin-bottom:3px;">ПОСЛЕ</div>
                <pre class="code-viewer font-code opt-diff-pre">${esc(d.after_answer || "(пусто)")}</pre>
              </div>
            </div>
          </div>
        `;
      }).join("");

      diffBox.innerHTML = fCards + rCards;
    },

    renderLogs() {
      const box = $("unl-log-box");
      if (!box || !this.state) return;
      const lns = this.state.log || [];
      box.textContent = lns.length ? lns.join("\n") : "Живой лог RMU / NPO воркера появится здесь...";
    },

    loadHistoryEntry(runId) {
      const found = ((this.state && this.state.history) || []).find((h) => h.id === runId);
      if (!found || !found.report) return;
      this.activeRunId = found.id;
      this.activeReport = found.report;
      if ($("unl-exp-name")) $("unl-exp-name").value = found.ollama_name || found.name || "";
      this.renderReport();
      this.switchRightTab("report");
    },

    renderHistory() {
      const box = $("unl-history-list");
      if (!box || !this.state) return;
      const hist = this.state.history || [];
      if (!hist.length) {
        box.innerHTML = '<div class="muted" style="font-size:12px; padding:10px;">Очищенных моделей пока нет.</div>';
        return;
      }
      box.innerHTML = hist.map((h) => {
        const rep = h.report || {};
        return `
          <div class="profile-card" style="cursor:pointer;" onclick="UnlearnUI.loadHistoryEntry('${esc(h.id)}')">
            <div class="row-between wrap">
              <strong class="font-code" style="font-size:12px;">${esc(h.name)}</strong>
              <span class="fit-pill ideal font-code">Заб: ${rep.forget_score_pct || 0}% · Ум: ${rep.retain_score_pct || 0}%</span>
            </div>
            <div class="muted font-code" style="font-size:11px;">База: ${esc(h.base_model)} · ${(h.method || "").toUpperCase()} · ${rep.size_gb || 0} ГБ${h.ollama_name ? " · Ollama: " + esc(h.ollama_name) : ""}</div>
            <div class="row wrap">
              ${h.ollama_name ? `<button class="btn btn-sm btn-success" onclick="event.stopPropagation(); App.useOllamaModel('${esc(h.ollama_name)}')">⚛ В чат</button>` : ""}
              <button class="btn btn-sm btn-danger" onclick="event.stopPropagation(); UnlearnUI.deleteHistory('${esc(h.id)}')">🗑 Удалить</button>
            </div>
          </div>
        `;
      }).join("");
    },

    async exportToOllama() {
      const rep = this.activeReport;
      if (!rep || !rep.output_dir) {
        App.toast("Сначала выполните выборочное забывание");
        return;
      }
      const name = ($("unl-exp-name") && $("unl-exp-name").value || "").trim();
      const quant = ($("unl-exp-quant") && $("unl-exp-quant").value) || "Q4_K_M";
      const btn = $("unl-exp-btn");
      if (btn) btn.disabled = true;
      App.toast("Конвертация в GGUF и импорт в Ollama (1–3 мин)...");
      try {
        const res = await api("/api/unlearn/export_ollama", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            output_dir: rep.output_dir,
            ollama_name: name,
            quant_type: quant,
            run_id: this.activeRunId
          })
        });
        App.toast(`Модель ${res.ollama_name} добавлена в Ollama!`);
        if (window.App && App.loadModels) await App.loadModels();
        await this.refresh();
      } catch (err) {
        App.toast("Ошибка экспорта: " + err.message);
      } finally {
        if (btn) btn.disabled = false;
      }
    },

    async deleteHistory(runId) {
      await api(`/api/unlearn/history/${encodeURIComponent(runId)}`, { method: "DELETE" });
      if (this.activeRunId === runId) {
        this.activeRunId = "";
        this.activeReport = null;
      }
      App.toast("Очищенная модель удалена");
      await this.refresh();
    }
  };

  window.UnlearnUI = UnlearnUI;
})();
