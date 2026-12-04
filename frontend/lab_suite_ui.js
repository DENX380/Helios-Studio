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

  function copyText(text, msg) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(() => App.toast(msg || "Скопировано"));
    }
  }

  const DatasetUI = {
    datasets: [],
    presets: [],
    activeId: "",
    activeDataset: null,
    modelsMap: {},
    genState: null,
    pollTimer: null,
    filterText: "",

    async init() {
      await this.refresh(false);
    },

    async refresh(reloadActive = true) {
      try {
        const [data, mData] = await Promise.all([api("/api/datasets"), api("/api/models")]);
        this.datasets = data.datasets || [];
        this.presets = data.presets || [];
        this.genState = data.generation || {};
        this.modelsMap = mData || {};

        if (!this.activeId && this.datasets.length) {
          this.activeId = this.datasets[0].id;
        } else if (this.activeId && !this.datasets.some((d) => d.id === this.activeId)) {
          this.activeId = this.datasets.length ? this.datasets[0].id : "";
        }

        this.renderPresets();
        this.renderDatasetList();
        this.populateTeacherModels();
        this.renderGenState();

        if (reloadActive && this.activeId) {
          await this.loadDataset(this.activeId);
        } else if (!this.activeId) {
          this.activeDataset = null;
          this.renderActiveDataset();
        }

        if (this.genState && this.genState.running) this.ensurePoll();
        else this.stopPoll();
      } catch (err) {
        App.toast("Ошибка Студии датасетов: " + err.message);
      }
    },

    ensurePoll() {
      if (this.pollTimer) return;
      this.pollTimer = setInterval(async () => {
        try {
          const st = await api("/api/datasets/generate/state");
          this.genState = st;
          this.renderGenState();
          if (this.activeId) await this.loadDataset(this.activeId);
          if (!st.running) {
            this.stopPoll();
            await this.refresh(true);
          }
        } catch (_e) {
          this.stopPoll();
        }
      }, 1800);
    },

    stopPoll() {
      if (this.pollTimer) {
        clearInterval(this.pollTimer);
        this.pollTimer = null;
      }
    },

    switchLeftTab(tab) {
      ["gen", "manual", "list"].forEach((id) => {
        const b = $("ds-ltab-" + id);
        const p = $("ds-lpane-" + id);
        if (b) b.classList.toggle("active", id === tab);
        if (p) p.classList.toggle("active", id === tab);
      });
    },

    renderPresets() {
      const box = $("ds-presets-row");
      if (!box) return;
      box.innerHTML = this.presets.map((p) => `
        <button type="button" class="btn btn-sm" onclick="DatasetUI.applyPreset('${esc(p.id)}')" title="${esc(p.style)}">${esc(p.title)}</button>
      `).join("");
    },

    applyPreset(pid) {
      const p = this.presets.find((x) => x.id === pid);
      if (!p) return;
      if ($("ds-gen-style")) $("ds-gen-style").value = p.style;
      if ($("ds-new-sys") && !$("ds-new-sys").value.trim()) $("ds-new-sys").value = p.system;
      App.toast("Выбран пресет: " + p.title);
    },

    populateTeacherModels() {
      const provSel = $("ds-gen-prov");
      const modSel = $("ds-gen-model");
      if (!provSel || !modSel) return;
      const prov = provSel.value || "ollama";
      const list = this.modelsMap[prov] || [];
      const prev = modSel.value;
      modSel.innerHTML = list.length
        ? list.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("")
        : '<option value="">(нет моделей)</option>';
      if (prev && list.includes(prev)) modSel.value = prev;
    },

    renderDatasetList() {
      const box = $("ds-list-box");
      const sel = $("ds-active-select");
      const navBadge = $("nav-ds-badge");
      if (navBadge) navBadge.textContent = String(this.datasets.length);

      if (sel) {
        sel.innerHTML = this.datasets.length
          ? this.datasets.map((d) => `<option value="${esc(d.id)}" ${d.id === this.activeId ? "selected" : ""}>${esc(d.name)} (${d.stats.count} шт.)</option>`).join("")
          : '<option value="">(создайте датасет)</option>';
      }

      if (!box) return;
      if (!this.datasets.length) {
        box.innerHTML = '<div class="muted" style="font-size:12px;">Датасетов пока нет. Создайте первый набор выше — затем наполните его через ИИ-учителя, из чатов HELIOS или из файла.</div>';
        return;
      }
      box.innerHTML = this.datasets.map((d) => {
        const isSel = d.id === this.activeId;
        const qCls = d.stats.quality_score >= 75 ? "ideal" : (d.stats.quality_score >= 45 ? "moe" : "heavy");
        return `
          <div class="profile-card ${isSel ? "ds-card-active" : ""}" style="cursor:pointer;" onclick="DatasetUI.selectDataset('${esc(d.id)}')">
            <div class="row-between wrap">
              <strong style="font-size:12.5px;">🧬 ${esc(d.name)}</strong>
              <span class="fit-pill ${qCls} font-code">${d.stats.count} шт · ${d.stats.quality_score}%</span>
            </div>
            <div class="muted" style="font-size:11px;">${esc(d.topic || "Без темы")} · ~${d.stats.total_tokens_est} ток.</div>
            <div class="row wrap">
              <button class="btn btn-sm btn-success" onclick="event.stopPropagation(); DatasetUI.sendToQlora('${esc(d.id)}')">🔥 В QLoRA</button>
              <button class="btn btn-sm" onclick="event.stopPropagation(); DatasetUI.sendToImatrix('${esc(d.id)}')">🗜 В imatrix</button>
              <button class="btn btn-sm btn-danger" onclick="event.stopPropagation(); DatasetUI.deleteDataset('${esc(d.id)}')">🗑</button>
            </div>
          </div>
        `;
      }).join("");
    },

    async selectDataset(dsId) {
      this.activeId = dsId;
      this.renderDatasetList();
      await this.loadDataset(dsId);
    },

    async loadDataset(dsId) {
      if (!dsId) return;
      try {
        this.activeDataset = await api(`/api/datasets/${encodeURIComponent(dsId)}`);
        this.renderActiveDataset();
      } catch (err) {
        App.toast("Ошибка загрузки датасета: " + err.message);
      }
    },

    async createDataset() {
      const name = ($("ds-new-name") && $("ds-new-name").value || "").trim();
      const topic = ($("ds-new-topic") && $("ds-new-topic").value || "").trim();
      const system_prompt = ($("ds-new-sys") && $("ds-new-sys").value || "").trim();
      if (!name) {
        App.toast("Введите название нового датасета");
        return;
      }
      try {
        const created = await api("/api/datasets", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name, topic, system_prompt })
        });
        this.activeId = created.id;
        if ($("ds-new-name")) $("ds-new-name").value = "";
        if ($("ds-gen-topic") && topic) $("ds-gen-topic").value = topic;
        App.toast("Создан датасет: " + created.name);
        await this.refresh(true);
        this.switchLeftTab("gen");
      } catch (err) {
        App.toast("Ошибка создания: " + err.message);
      }
    },

    async deleteDataset(dsId) {
      try {
        await api(`/api/datasets/${encodeURIComponent(dsId)}`, { method: "DELETE" });
        App.toast("Датасет удалён");
        await this.refresh(true);
      } catch (err) {
        App.toast("Ошибка удаления: " + err.message);
      }
    },

    async startGenerate() {
      let dsId = this.activeId;
      if (!dsId) {
        const topicVal = ($("ds-gen-topic") && $("ds-gen-topic").value || "").trim();
        const created = await api("/api/datasets", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: topicVal ? topicVal.slice(0, 36) : "Синтетический датасет", topic: topicVal })
        });
        dsId = created.id;
        this.activeId = dsId;
      }
      try {
        await api("/api/datasets/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dataset_id: dsId,
            provider: $("ds-gen-prov").value,
            model: $("ds-gen-model").value,
            topic: ($("ds-gen-topic") && $("ds-gen-topic").value || "").trim(),
            style: ($("ds-gen-style") && $("ds-gen-style").value || "").trim(),
            source_text: ($("ds-gen-source") && $("ds-gen-source").value || "").trim(),
            count: parseInt($("ds-gen-count").value || "15", 10),
            lang: $("ds-gen-lang").value || "ru"
          })
        });
        App.toast("Генерация обучающих примеров запущена!");
        this.ensurePoll();
        await this.refresh(false);
      } catch (err) {
        App.toast("Ошибка генерации: " + err.message);
      }
    },

    async stopGenerate() {
      await api("/api/datasets/generate/stop", { method: "POST" });
      App.toast("Остановка генерации...");
    },

    renderGenState() {
      const st = this.genState || {};
      const running = !!st.running;
      if ($("ds-gen-btn")) $("ds-gen-btn").classList.toggle("hidden", running);
      if ($("ds-gen-stop-btn")) $("ds-gen-stop-btn").classList.toggle("hidden", !running);
      if ($("ds-gen-status")) $("ds-gen-status").textContent = st.status || "Ожидание";
      if ($("ds-gen-bar")) $("ds-gen-bar").style.width = `${st.progress || 0}%`;
      if ($("ds-gen-log")) {
        const lines = st.log || [];
        $("ds-gen-log").textContent = lines.length ? lines.join("\n") : "Лог генерации учителя появится здесь...";
      }
    },

    async addManualItem() {
      if (!this.activeId) {
        App.toast("Сначала создайте или выберите датасет");
        return;
      }
      const instruction = ($("ds-man-instr") && $("ds-man-instr").value || "").trim();
      const response = ($("ds-man-resp") && $("ds-man-resp").value || "").trim();
      try {
        this.activeDataset = await api(`/api/datasets/${encodeURIComponent(this.activeId)}/items`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ instruction, response })
        });
        if ($("ds-man-instr")) $("ds-man-instr").value = "";
        if ($("ds-man-resp")) $("ds-man-resp").value = "";
        App.toast("Пример добавлен в датасет");
        await this.refresh(true);
      } catch (err) {
        App.toast("Ошибка: " + err.message);
      }
    },

    async deleteItem(itemId) {
      if (!this.activeId) return;
      try {
        this.activeDataset = await api(`/api/datasets/${encodeURIComponent(this.activeId)}/items/${encodeURIComponent(itemId)}`, { method: "DELETE" });
        await this.refresh(true);
      } catch (err) {
        App.toast("Ошибка удаления: " + err.message);
      }
    },

    async importChats() {
      if (!this.activeId) {
        App.toast("Сначала создайте или выберите датасет");
        return;
      }
      try {
        const res = await api(`/api/datasets/${encodeURIComponent(this.activeId)}/import_chats`, { method: "POST" });
        App.toast(`Импортировано из чатов HELIOS: +${res.added} примеров`);
        await this.refresh(true);
      } catch (err) {
        App.toast("Ошибка импорта: " + err.message);
      }
    },

    async importFile() {
      if (!this.activeId) {
        App.toast("Сначала создайте или выберите датасет");
        return;
      }
      const inp = $("ds-import-file");
      if (!inp || !inp.files || !inp.files[0]) {
        App.toast("Выберите файл .jsonl / .json / .csv");
        return;
      }
      const fd = new FormData();
      fd.append("file", inp.files[0]);
      try {
        const res = await api(`/api/datasets/${encodeURIComponent(this.activeId)}/import_file`, { method: "POST", body: fd });
        inp.value = "";
        App.toast(`Импортировано из файла: +${res.added} примеров`);
        await this.refresh(true);
      } catch (err) {
        App.toast("Ошибка импорта файла: " + err.message);
      }
    },

    async cleanDataset() {
      if (!this.activeId) return;
      try {
        const res = await api(`/api/datasets/${encodeURIComponent(this.activeId)}/clean`, { method: "POST" });
        App.toast(`Очистка завершена: удалено ${res.removed}, осталось ${res.kept}`);
        await this.refresh(true);
      } catch (err) {
        App.toast("Ошибка очистки: " + err.message);
      }
    },

    downloadJsonl() {
      if (!this.activeId) return;
      window.open(`/api/datasets/${encodeURIComponent(this.activeId)}/download`, "_blank");
    },

    async sendToQlora(dsId) {
      const id = dsId || this.activeId;
      if (!id) return;
      const ds = this.activeDataset && this.activeDataset.id === id ? this.activeDataset : await api(`/api/datasets/${encodeURIComponent(id)}`);
      if (!ds || !(ds.items || []).length) {
        App.toast("В датасете пока нет примеров");
        return;
      }
      if (window.LabUI && window.LabUI.attachStudioDataset) {
        window.LabUI.attachStudioDataset(ds);
      }
      App.navigate("lab-qlora");
      App.toast(`Датасет «${ds.name}» (${ds.items.length} шт.) подключён к QLoRA!`);
    },

    sendToImatrix(dsId) {
      const id = dsId || this.activeId;
      if (!id) return;
      App.navigate("big-quant");
      setTimeout(async () => {
        if (window.ImatrixUI) {
          await window.ImatrixUI.refresh();
          const sel = $("imx-corpus");
          if (sel) sel.value = "dataset:" + id;
          App.toast("Датасет выбран как калибровочный корпус для imatrix!");
        }
      }, 120);
    },

    onFilterInput(val) {
      this.filterText = (val || "").toLowerCase();
      this.renderActiveDataset();
    },

    renderActiveDataset() {
      const ds = this.activeDataset;
      const titleEl = $("ds-cur-title");
      const itemsBox = $("ds-items-list");
      const st = (ds && ds.stats) || { count: 0, quality_score: 0, avg_response_tokens: 0, duplicates: 0, short_count: 0 };

      if (titleEl) titleEl.textContent = ds ? `🧬 ${ds.name}` : "Выберите или создайте датасет";
      if ($("ds-kpi-count")) $("ds-kpi-count").textContent = String(st.count);
      if ($("ds-kpi-quality")) $("ds-kpi-quality").textContent = `${st.quality_score}%`;
      if ($("ds-kpi-tokens")) $("ds-kpi-tokens").textContent = `${st.avg_response_tokens} т/отв`;
      if ($("ds-kpi-issues")) $("ds-kpi-issues").textContent = `${st.duplicates} дубл / ${st.short_count} кор.`;

      if (!itemsBox) return;
      if (!ds || !(ds.items || []).length) {
        itemsBox.innerHTML = '<div class="muted" style="font-size:12px; padding:12px;">Примеров пока нет. Запустите ИИ-генератор слева, импортируйте удачные ответы из чатов HELIOS или добавьте пары вручную.</div>';
        return;
      }

      const q = this.filterText;
      const filtered = q
        ? ds.items.filter((it) => (it.instruction + " " + it.response).toLowerCase().includes(q))
        : ds.items;

      itemsBox.innerHTML = filtered.slice(0, 120).map((it, idx) => `
        <div class="profile-card">
          <div class="row-between wrap">
            <span class="font-code muted" style="font-size:10.5px;">#${idx + 1} · ${esc(it.source || "manual")}</span>
            <button class="btn btn-sm btn-danger" style="padding:2px 7px;" onclick="DatasetUI.deleteItem('${esc(it.id)}')">✕</button>
          </div>
          <div style="font-size:12px; font-weight:600; color:var(--accent);">Q: ${esc(it.instruction)}</div>
          <div style="font-size:11.5px; line-height:1.4; white-space:pre-wrap; color:var(--text-secondary); max-height:140px; overflow-y:auto;">${esc(it.response)}</div>
        </div>
      `).join("") || '<div class="muted" style="font-size:12px; padding:10px;">По фильтру ничего не найдено.</div>';
    }
  };

  const EvalUI = {
    state: null,
    selectedModels: new Set(),
    detailModelKey: "",
    pollTimer: null,

    async init() {
      await this.refresh();
    },

    async refresh() {
      try {
        const data = await api("/api/eval/state");
        this.state = data;
        if (!this.selectedModels.size && data.available_models && data.available_models.length) {
          data.available_models.slice(0, 2).forEach((m) => this.selectedModels.add(m.key));
        }
        this.renderHero();
        this.renderModelPicker();
        this.renderLeaderboard();
        this.renderDetails();
        this.renderLogsAndHistory();
        if (data.running) this.ensurePoll();
        else this.stopPoll();
      } catch (err) {
        App.toast("Ошибка Матрицы бенчмарков: " + err.message);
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

    switchRightTab(tab) {
      ["board", "details", "logs"].forEach((id) => {
        const b = $("ev-rtab-" + id);
        const p = $("ev-rpane-" + id);
        if (b) b.classList.toggle("active", id === tab);
        if (p) p.classList.toggle("active", id === tab);
      });
    },

    toggleModel(key, checked) {
      if (checked) this.selectedModels.add(key);
      else this.selectedModels.delete(key);
    },

    selectTopModels(n) {
      this.selectedModels.clear();
      ((this.state && this.state.available_models) || []).slice(0, n).forEach((m) => this.selectedModels.add(m.key));
      this.renderModelPicker();
    },

    renderHero() {
      const st = this.state || {};
      const running = !!st.running;
      if ($("ev-lamp")) $("ev-lamp").classList.toggle("running", running);
      if ($("ev-hero-title")) $("ev-hero-title").textContent = running ? `Тестирование: ${st.current_model || "..."}` : "Матрица объективных бенчмарков";
      if ($("ev-hero-sub")) $("ev-hero-sub").textContent = st.status || "Сравните 2–6 локальных моделей по Python assert, JSON/Tools, логике и длинному контексту Needle.";
      if ($("ev-status-badge")) $("ev-status-badge").textContent = running ? `${st.progress || 0}%` : (st.leaderboard && st.leaderboard.length ? `${st.leaderboard.length} МОД.` : "ГОТОВ");
      if ($("ev-start-btn")) $("ev-start-btn").classList.toggle("hidden", running);
      if ($("ev-stop-btn")) $("ev-stop-btn").classList.toggle("hidden", !running);
      if ($("ev-progress-bar")) $("ev-progress-bar").style.width = `${st.progress || 0}%`;
    },

    renderModelPicker() {
      const box = $("ev-models-list");
      if (!box || !this.state) return;
      const list = this.state.available_models || [];
      if (!list.length) {
        box.innerHTML = '<div class="muted" style="font-size:12px;">Локальные модели Ollama не найдены.</div>';
        return;
      }
      box.innerHTML = list.map((m) => {
        const chk = this.selectedModels.has(m.key) ? "checked" : "";
        const sz = m.size_gb ? `${m.size_gb} ГБ` : m.provider;
        return `
          <label class="bake-check-row" style="padding:5px 8px; border:1px solid var(--border-soft); border-radius:9px; background:var(--surface-card);">
            <input type="checkbox" ${chk} onchange="EvalUI.toggleModel('${esc(m.key)}', this.checked)" />
            <span class="font-code" style="flex:1; font-size:11.5px;">${esc(m.model)}</span>
            <span class="bake-chip font-code">${esc(sz)}</span>
          </label>
        `;
      }).join("");
    },

    async startRun() {
      const models = Array.from(this.selectedModels);
      if (!models.length) {
        App.toast("Выберите хотя бы одну модель слева");
        return;
      }
      const suites = ["python", "tools", "logic", "needle"].filter((s) => {
        const el = $("ev-suite-" + s);
        return el && el.checked;
      });
      if (!suites.length) {
        App.toast("Выберите хотя бы одну категорию тестов");
        return;
      }
      const needleTokens = parseInt(($("ev-needle-ctx") && $("ev-needle-ctx").value) || "2500", 10);
      try {
        await api("/api/eval/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ models, suites, needle_tokens: needleTokens })
        });
        App.toast(`Бенчмарк запущен для ${models.length} моделей!`);
        this.ensurePoll();
        await this.refresh();
      } catch (err) {
        App.toast("Ошибка запуска бенчмарка: " + err.message);
      }
    },

    async stopRun() {
      await api("/api/eval/stop", { method: "POST" });
      App.toast("Остановка матрицы бенчмарков...");
    },

    scoreCell(val) {
      if (val === undefined || val === null) return '<span class="muted">—</span>';
      const col = val >= 80 ? "#34D399" : (val >= 50 ? "#FBBF24" : "#FB7185");
      return `<span class="font-code" style="color:${col}; font-weight:700;">${val}%</span>`;
    },

    renderLeaderboard() {
      const box = $("ev-leaderboard-box");
      if (!box || !this.state) return;
      const rows = this.state.leaderboard || [];
      if (!rows.length) {
        box.innerHTML = '<div class="muted" style="font-size:12px; padding:12px;">Выберите 2–4 модели слева и нажмите «🚀 Запустить матрицу» — здесь появится сводный рейтинг качества, скорости и памяти контекста.</div>';
        return;
      }
      box.innerHTML = `
        <div class="eval-table-wrap">
          <table class="eval-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Модель</th>
                <th>Итог</th>
                <th>🐍 Код</th>
                <th>🔧 JSON</th>
                <th>🧠 Логика</th>
                <th>🔎 Needle</th>
                <th>Скорость</th>
              </tr>
            </thead>
            <tbody>
              ${rows.map((r, idx) => {
                const c = r.categories || {};
                const medal = idx === 0 ? "🥇" : (idx === 1 ? "🥈" : (idx === 2 ? "🥉" : `#${idx + 1}`));
                return `
                  <tr class="eval-row-click" onclick="EvalUI.openModelDetails('${esc(r.key)}')" title="Нажмите для подробного разбора ответов">
                    <td class="font-code">${medal}</td>
                    <td>
                      <div class="font-code" style="font-weight:700; font-size:12px;">${esc(r.model)}</div>
                      <div class="muted font-code" style="font-size:10px;">${r.passed_count}/${r.total_count} тестов${r.size_gb ? " · " + r.size_gb + " ГБ" : ""}</div>
                    </td>
                    <td>${this.scoreCell(r.overall_score)}</td>
                    <td>${this.scoreCell(c.python)}</td>
                    <td>${this.scoreCell(c.tools)}</td>
                    <td>${this.scoreCell(c.logic)}</td>
                    <td>${this.scoreCell(c.needle)}</td>
                    <td class="font-code">${r.avg_tps} т/с</td>
                  </tr>
                `;
              }).join("")}
            </tbody>
          </table>
        </div>
      `;
    },

    openModelDetails(mkey) {
      this.detailModelKey = mkey;
      this.renderDetails();
      this.switchRightTab("details");
    },

    renderDetails() {
      const box = $("ev-details-list");
      const sel = $("ev-detail-model-select");
      if (!box || !this.state) return;
      const details = this.state.details || {};
      const keys = Object.keys(details);
      if (sel) {
        if (!this.detailModelKey && keys.length) this.detailModelKey = keys[0];
        sel.innerHTML = keys.length
          ? keys.map((k) => `<option value="${esc(k)}" ${k === this.detailModelKey ? "selected" : ""}>${esc(k)}</option>`).join("")
          : '<option value="">(нет результатов)</option>';
      }
      const list = details[this.detailModelKey] || [];
      if (!list.length) {
        box.innerHTML = '<div class="muted" style="font-size:12px; padding:10px;">Кликните по строке модели в Лидерборде, чтобы увидеть каждый тест и реальный ответ модели.</div>';
        return;
      }
      box.innerHTML = list.map((d) => {
        const cls = d.passed ? "ideal" : "heavy";
        return `
          <div class="profile-card">
            <div class="row-between wrap">
              <strong style="font-size:12px;">${esc(d.title)}</strong>
              <div class="row" style="gap:6px;">
                <span class="muted font-code" style="font-size:10.5px;">${d.tps} ток/с</span>
                <span class="fit-pill ${cls} font-code">${d.passed ? "PASS" : "FAIL"} · ${d.score}%</span>
              </div>
            </div>
            <div class="muted" style="font-size:11px;">${esc(d.reason)}</div>
            <details class="opt-diff-details">
              <summary>Показать ответ модели</summary>
              <pre class="code-viewer font-code opt-diff-pre">${esc(d.answer || "(пусто)")}</pre>
            </details>
          </div>
        `;
      }).join("");
    },

    loadHistoryRun(runId) {
      const hist = (this.state && this.state.history) || [];
      const found = hist.find((h) => h.id === runId);
      if (!found) return;
      this.state.leaderboard = found.leaderboard || [];
      this.state.details = found.details || {};
      this.detailModelKey = Object.keys(this.state.details)[0] || "";
      this.renderLeaderboard();
      this.renderDetails();
      this.switchRightTab("board");
      App.toast("Открыт прогон " + runId);
    },

    copyMarkdown() {
      const hist = (this.state && this.state.history) || [];
      if (hist.length && hist[0].markdown) {
        copyText(hist[0].markdown, "Markdown-таблица лидерборда скопирована");
      } else {
        App.toast("Сначала завершите хотя бы один прогон");
      }
    },

    renderLogsAndHistory() {
      if ($("ev-log-box") && this.state) {
        const lines = this.state.log || [];
        $("ev-log-box").textContent = lines.length ? lines.join("\n") : "Лог прогона бенчмарков появится здесь...";
      }
      const hBox = $("ev-history-list");
      if (!hBox || !this.state) return;
      const hist = this.state.history || [];
      if (!hist.length) {
        hBox.innerHTML = '<div class="muted" style="font-size:12px;">История прогонов пуста.</div>';
        return;
      }
      hBox.innerHTML = hist.map((h) => {
        const top = (h.leaderboard || [])[0];
        const dt = new Date((h.finished_at || 0) * 1000).toLocaleString("ru-RU");
        return `
          <div class="profile-card" style="cursor:pointer;" onclick="EvalUI.loadHistoryRun('${esc(h.id)}')">
            <div class="row-between wrap">
              <strong class="font-code" style="font-size:12px;">${esc(h.id)}</strong>
              <span class="muted font-code" style="font-size:10.5px;">${esc(dt)}</span>
            </div>
            <div class="muted" style="font-size:11.5px;">Моделей: ${(h.leaderboard || []).length} · Лидер: <b>${esc(top ? top.model : "—")}</b> (${top ? top.overall_score : 0}%)</div>
          </div>
        `;
      }).join("");
    }
  };

  const ImatrixUI = {
    state: null,
    pollTimer: null,
    lastAppliedPath: "",

    async refresh() {
      try {
        const data = await api("/api/big/imatrix/state");
        this.state = data;
        this.render();
        if (data.running || data.downloading_tool) this.ensurePoll();
        else this.stopPoll();
      } catch (_e) {
        return;
      }
    },

    ensurePoll() {
      if (this.pollTimer) return;
      this.pollTimer = setInterval(() => this.refresh(), 1600);
    },

    stopPoll() {
      if (this.pollTimer) {
        clearInterval(this.pollTimer);
        this.pollTimer = null;
      }
    },

    render() {
      const st = this.state;
      if (!st) return;
      const busy = !!(st.running || st.downloading_tool);
      const badge = $("imx-bin-badge");
      if (badge) {
        badge.textContent = st.binary_ready ? "llama-imatrix ГОТОВ" : "НУЖНА ЗАГРУЗКА";
        badge.className = `fit-pill font-code ${st.binary_ready ? "ideal" : "heavy"}`;
      }
      if ($("imx-dl-btn")) $("imx-dl-btn").classList.toggle("hidden", !!st.binary_ready || busy);
      if ($("imx-run-btn")) {
        $("imx-run-btn").classList.toggle("hidden", !st.binary_ready || busy);
      }
      if ($("imx-stop-btn")) $("imx-stop-btn").classList.toggle("hidden", !busy);
      if ($("imx-status")) $("imx-status").textContent = st.status || "Ожидание";
      if ($("imx-bar")) $("imx-bar").style.width = `${st.progress || 0}%`;
      if ($("imx-log")) {
        const lns = st.log || [];
        $("imx-log").textContent = lns.length ? lns.join("\n") : "Собранная матрица важности автоматически подставится в поле --imatrix для сжатия IQ4/IQ3/IQ2.";
      }

      const sel = $("imx-corpus");
      if (sel) {
        const prev = sel.value || "ru_code_balanced";
        const built = (st.corpora || []).map((c) => `<option value="${esc(c.id)}">${esc(c.title)}</option>`);
        const dsOpts = (st.studio_datasets || []).map((d) => `<option value="dataset:${esc(d.id)}">🧬 Датасет: ${esc(d.name)} (${d.count} шт.)</option>`);
        sel.innerHTML = [...built, ...dsOpts, '<option value="custom">✍ Свой калибровочный текст</option>'].join("");
        if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
        this.onCorpusChange();
      }

      if (st.output_path && !busy && st.progress === 100 && st.output_path !== this.lastAppliedPath) {
        this.lastAppliedPath = st.output_path;
        this.applyPath(st.output_path);
      }

      const fBox = $("imx-files-list");
      if (fBox) {
        const files = st.files || [];
        fBox.innerHTML = files.length
          ? files.map((f) => `
            <div class="file-row font-code" style="cursor:default;">
              <span style="overflow:hidden; text-overflow:ellipsis;">${esc(f.filename)} <span class="muted">(${f.size_kb} КБ)</span></span>
              <div class="row" style="gap:4px;">
                <button class="btn btn-sm btn-success" onclick="ImatrixUI.applyPath('${esc(f.path.replace(/\\/g, "\\\\"))}')">✓ Применить</button>
                <button class="btn btn-sm btn-danger" onclick="ImatrixUI.deleteFile('${esc(f.filename)}')">✕</button>
              </div>
            </div>
          `).join("")
          : '<div class="muted" style="font-size:11.5px;">Готовых файлов imatrix пока нет.</div>';
      }
    },

    onCorpusChange() {
      const sel = $("imx-corpus");
      const box = $("imx-custom-wrap");
      if (sel && box) box.classList.toggle("hidden", sel.value !== "custom");
    },

    applyPath(p) {
      const inp = $("qnt-imatrix");
      if (inp) inp.value = p;
      const det = inp && inp.closest("details");
      if (det) det.open = true;
      App.toast("Путь imatrix подставлен в форму сжатия GGUF!");
    },

    async downloadTool() {
      try {
        await api("/api/big/imatrix/download_tool", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prefer_gpu: true })
        });
        App.toast("Загрузка официального llama-imatrix с GitHub...");
        this.ensurePoll();
        await this.refresh();
      } catch (err) {
        App.toast("Ошибка загрузки llama-imatrix: " + err.message);
      }
    },

    async startGeneration() {
      const inputPath = ($("qnt-input-path") && $("qnt-input-path").value.trim()) || ($("qnt-input-select") && $("qnt-input-select").value) || "";
      if (!inputPath) {
        App.toast("Сначала выберите исходную модель GGUF выше");
        return;
      }
      try {
        await api("/api/big/imatrix/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            input_path: inputPath,
            corpus_id: ($("imx-corpus") && $("imx-corpus").value) || "ru_code_balanced",
            custom_text: ($("imx-custom-text") && $("imx-custom-text").value) || "",
            chunks: parseInt(($("imx-chunks") && $("imx-chunks").value) || "20", 10),
            ngl: parseInt(($("imx-ngl") && $("imx-ngl").value) || "99", 10)
          })
        });
        App.toast("Сбор матрицы важности imatrix запущен!");
        this.ensurePoll();
        await this.refresh();
      } catch (err) {
        App.toast("Ошибка imatrix: " + err.message);
      }
    },

    async stop() {
      await api("/api/big/imatrix/stop", { method: "POST" });
      App.toast("Операция imatrix остановлена");
      await this.refresh();
    },

    async deleteFile(filename) {
      await api(`/api/big/imatrix/${encodeURIComponent(filename)}`, { method: "DELETE" });
      await this.refresh();
    }
  };

  window.DatasetUI = DatasetUI;
  window.EvalUI = EvalUI;
  window.ImatrixUI = ImatrixUI;
})();
