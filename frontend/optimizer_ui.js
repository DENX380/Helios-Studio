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

  let targetsCache = null;
  let stateCache = null;
  let pollHandle = null;
  let activeTargetType = "hf";
  let selectedTargetId = "";
  let selectedTargetLabel = "";
  let renderedTargetList = [];
  let activePresetId = "python_coder";

  const OptimizerUI = {
    init() {
      this.refresh(true);
      if (!pollHandle) {
        pollHandle = setInterval(() => {
          const page = $("page-lab-optimizer");
          if (page && page.classList.contains("active")) {
            this.pollState(true);
          } else if (stateCache && stateCache.running) {
            this.pollState(true);
          }
        }, 2000);
      }
    },

    async refresh(silent = false) {
      try {
        const [tData, st] = await Promise.all([
          api("/api/optimizer/targets"),
          api("/api/optimizer/state")
        ]);
        targetsCache = tData;
        stateCache = st;
        this.renderTargets(tData);
        this.renderPresets(tData.presets || []);
        this.renderState(st);
      } catch (err) {
        if (!silent) App.toast("Ошибка авто-оптимизатора: " + err.message);
      }
    },

    async pollState(silent = true) {
      try {
        const st = await api("/api/optimizer/state");
        stateCache = st;
        this.renderState(st);
      } catch (err) {
        if (!silent) App.toast("Ошибка опроса статуса: " + err.message);
      }
    },

    switchTargetTab(tab) {
      activeTargetType = tab;
      ["hf", "ollama", "gguf"].forEach((k) => {
        if ($("opt-ttab-" + k)) $("opt-ttab-" + k).classList.toggle("active", k === tab);
      });
      if (targetsCache) this.renderTargetCards(targetsCache.targets || {});
      this.syncAlgoVisibility();
    },

    switchRightTab(tab) {
      ["rounds", "exam", "layers", "logs"].forEach((k) => {
        if ($("opt-rtab-" + k)) $("opt-rtab-" + k).classList.toggle("active", k === tab);
        if ($("opt-rpanel-" + k)) $("opt-rpanel-" + k).classList.toggle("active", k === tab);
      });
    },

    syncAlgoVisibility() {
      const isHf = activeTargetType === "hf";
      document.querySelectorAll(".opt-hf-only").forEach((el) => el.classList.toggle("hidden", !isHf));
      document.querySelectorAll(".opt-gguf-only").forEach((el) => el.classList.toggle("hidden", isHf));
      const hint = $("opt-target-mode-hint");
      if (hint) {
        hint.innerHTML = isHf
          ? "<b>Режим хирургии весов (HF / PyTorch):</b> реальный замер слоёв ShortGPT, удаление «ленивых» слоёв, LASER SVD-очистка шума, Wanda и QLoRA-реабилитация с экспортом чемпиона в Ollama."
          : "<b>Режим GGUF / Ollama:</b> проверенное переквантование <code>llama-quantize</code>, тюнинг системного профиля под проваленные тесты и вшивка чемпиона в Ollama.";
      }
    },

    onConductorProviderChange() {
      if (!targetsCache) return;
      const prov = $("opt-conductor-provider").value;
      const list = (targetsCache.conductors && targetsCache.conductors[prov]) || [];
      const sel = $("opt-conductor-model");
      const prev = sel.value;
      sel.innerHTML = list.length
        ? list.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("")
        : '<option value="">(нет моделей у провайдера)</option>';
      if (prev && list.includes(prev)) {
        sel.value = prev;
      } else if (prov === "ollama" && list.length) {
        const preferred = list.find((m) => m.includes("gemma") || m.includes("qwen3:8b")) || list[0];
        sel.value = preferred;
      }
    },

    renderTargets(tData) {
      const provSel = $("opt-conductor-provider");
      if (provSel && !provSel.dataset.inited) {
        provSel.dataset.inited = "1";
        provSel.value = "ollama";
      }
      this.onConductorProviderChange();

      const targets = tData.targets || {};
      if ($("opt-cnt-hf")) $("opt-cnt-hf").textContent = String((targets.hf || []).length);
      if ($("opt-cnt-ollama")) $("opt-cnt-ollama").textContent = String((targets.ollama || []).length);
      if ($("opt-cnt-gguf")) $("opt-cnt-gguf").textContent = String((targets.gguf || []).length);

      if (!selectedTargetId) {
        if ((targets.hf || []).length) {
          activeTargetType = "hf";
          selectedTargetId = targets.hf[0].id;
          selectedTargetLabel = targets.hf[0].label;
        } else if ((targets.ollama || []).length) {
          activeTargetType = "ollama";
          selectedTargetId = targets.ollama[0].id;
          selectedTargetLabel = targets.ollama[0].label;
        } else if ((targets.gguf || []).length) {
          activeTargetType = "gguf";
          selectedTargetId = targets.gguf[0].id;
          selectedTargetLabel = targets.gguf[0].label;
        }
      }
      ["hf", "ollama", "gguf"].forEach((k) => {
        if ($("opt-ttab-" + k)) $("opt-ttab-" + k).classList.toggle("active", k === activeTargetType);
      });
      this.renderTargetCards(targets);
      this.syncAlgoVisibility();
    },

    renderTargetCards(targets) {
      const box = $("opt-target-cards");
      if (!box) return;
      const list = targets[activeTargetType] || [];
      renderedTargetList = list;
      if (!list.length) {
        box.innerHTML = `<div class="muted" style="font-size:12px; padding:8px;">Нет доступных моделей в категории «${esc(activeTargetType.toUpperCase())}». Переключите вкладку выше.</div>`;
        this.updateSelectedTargetBanner();
        return;
      }
      if (!list.some((x) => x.id === selectedTargetId)) {
        selectedTargetId = list[0].id;
        selectedTargetLabel = list[0].label;
      }
      box.innerHTML = list.map((m, idx) => {
        const isSel = m.id === selectedTargetId;
        const pillCls = m.supports_weight_surgery ? "ideal" : "moe";
        const pillTxt = isSel ? "✓ Выбрано" : (m.supports_weight_surgery ? "Хирургия весов" : "Сжатие + Профиль");
        const title = m.display_name || m.id.split(/[\\/]/).pop() || m.id;
        return `
          <button type="button" class="model-pick-card ${isSel ? "selected" : ""}" style="padding:8px 10px;" onclick="OptimizerUI.pickTargetByIndex(${idx})">
            <div class="row-between" style="gap:6px; width:100%;">
              <div class="model-pick-name font-code" style="font-size:12px;">${esc(title)}</div>
              <span class="fit-pill ${isSel ? "ideal" : pillCls}">${pillTxt}</span>
            </div>
            <div class="model-pick-meta font-code">${esc(m.size_gb || "?")} ГБ · ${esc(m.type.toUpperCase())}</div>
          </button>
        `;
      }).join("");
      this.updateSelectedTargetBanner();
    },

    updateSelectedTargetBanner() {
      const el = $("opt-selected-target-pill");
      if (!el) return;
      if (selectedTargetId) {
        el.textContent = "✓ Выбрана: " + (selectedTargetLabel || selectedTargetId);
        el.classList.remove("hidden");
      } else {
        el.classList.add("hidden");
      }
    },

    pickTargetByIndex(idx) {
      const m = renderedTargetList[idx];
      if (!m) return;
      this.pickTarget(m.type, m.id, m.label);
    },

    pickTarget(type, id, label) {
      activeTargetType = type;
      selectedTargetId = id;
      selectedTargetLabel = label;
      if (targetsCache) this.renderTargetCards(targetsCache.targets || {});
      this.syncAlgoVisibility();
    },

    renderPresets(presets) {
      const box = $("opt-goal-presets");
      if (!box || box.dataset.rendered) return;
      box.dataset.rendered = "1";
      box.innerHTML = presets.map((p) => `
        <button class="btn btn-sm ${p.id === activePresetId ? "btn-primary" : ""}" data-opt-preset="${esc(p.id)}" onclick="OptimizerUI.applyPreset('${esc(p.id)}')">
          ${esc(p.title)}
        </button>
      `).join("");
      if ($("opt-goal") && !$("opt-goal").value.trim() && presets.length) {
        this.applyPreset(presets[0].id);
      }
    },

    applyPreset(id) {
      if (!targetsCache) return;
      const p = (targetsCache.presets || []).find((x) => x.id === id);
      if (!p) return;
      activePresetId = id;
      if ($("opt-goal")) $("opt-goal").value = p.goal;
      if ($("opt-exam-mode")) $("opt-exam-mode").value = p.exam_mode || "auto";
      document.querySelectorAll("[data-opt-preset]").forEach((btn) => {
        btn.classList.toggle("btn-primary", btn.getAttribute("data-opt-preset") === id);
      });
    },

    onPriorityChange() {
      const p = ($("opt-priority") && $("opt-priority").value) || "quality";
      const wantCompress = p === "speed";
      const wantBalanced = p === "balanced";
      if ($("opt-algo-prune")) $("opt-algo-prune").checked = wantCompress || wantBalanced;
      if ($("opt-algo-quant")) $("opt-algo-quant").checked = wantCompress || wantBalanced;
      if ($("opt-algo-qlora")) $("opt-algo-qlora").checked = true;
      if ($("opt-algo-profile")) $("opt-algo-profile").checked = true;
      if ($("opt-algo-sampling")) $("opt-algo-sampling").checked = true;
    },

    async startRun() {
      const payload = {
        conductor_provider: $("opt-conductor-provider").value,
        conductor_model: $("opt-conductor-model").value,
        target_type: activeTargetType,
        target_id: selectedTargetId,
        target_label: selectedTargetLabel,
        goal: ($("opt-goal").value || "").trim(),
        priority: ($("opt-priority") && $("opt-priority").value) || "quality",
        exam_mode: $("opt-exam-mode").value,
        max_rounds: parseInt($("opt-max-rounds").value || "3", 10),
        num_tasks: parseInt($("opt-num-tasks").value || "5", 10),
        auto_save_ollama: !!($("opt-auto-save") && $("opt-auto-save").checked),
        save_name: ($("opt-save-name") && $("opt-save-name").value.trim()) || "",
        algorithms: {
          layer_prune: !!($("opt-algo-prune") && $("opt-algo-prune").checked),
          svd_laser: !!($("opt-algo-svd") && $("opt-algo-svd").checked),
          wanda_clean: !!($("opt-algo-wanda") && $("opt-algo-wanda").checked),
          qlora_heal: !!($("opt-algo-qlora") && $("opt-algo-qlora").checked),
          gguf_quant: !!($("opt-algo-quant") && $("opt-algo-quant").checked),
          profile_tune: !!($("opt-algo-profile") && $("opt-algo-profile").checked),
          sampling_tune: !!($("opt-algo-sampling") && $("opt-algo-sampling").checked)
        }
      };
      try {
        await api("/api/optimizer/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        App.toast("Авто-оптимизатор запущен: ИИ-Дирижёр готовит план и экзамен");
        await this.pollState(true);
      } catch (err) {
        App.toast("Не удалось запустить: " + err.message);
      }
    },

    async stopRun() {
      try {
        await api("/api/optimizer/stop", { method: "POST" });
        App.toast("Остановка оптимизатора...");
        await this.pollState(true);
      } catch (err) {
        App.toast(err.message);
      }
    },

    async saveChampion() {
      const name = ($("opt-export-name") && $("opt-export-name").value.trim()) || ("opt-" + ((stateCache && stateCache.run_id) || "model"));
      const quant = ($("opt-export-quant") && $("opt-export-quant").value) || "Q4_K_M";
      const btn = $("opt-export-btn");
      if (btn) {
        btn.disabled = true;
        btn.textContent = "⏳ Экспорт в Ollama...";
      }
      try {
        const res = await api("/api/optimizer/save_champion", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name, quant_type: quant })
        });
        App.toast(`Чемпион сохранён в Ollama: ${res.ollama_name}`);
        await App.loadModels();
        await this.pollState(true);
      } catch (err) {
        App.toast("Ошибка сохранения чемпиона: " + err.message);
      } finally {
        if (btn) {
          btn.disabled = false;
          btn.textContent = "💾 Сохранить чемпиона в Ollama";
        }
      }
    },

    renderState(st) {
      const navBadge = $("nav-opt-status");
      if (navBadge) {
        navBadge.textContent = st.running ? `${st.progress || 0}%` : (st.status === "done" ? "OK" : "AI");
      }

      const statusRu = {
        idle: "ГОТОВ",
        running: `РАУНД ${st.current_round || 0}/${st.max_rounds || 3} · ${st.progress || 0}%`,
        done: "ГОТОВО",
        stopped: "ОСТАНОВЛЕН",
        error: "ОШИБКА"
      };
      if ($("opt-status-badge")) $("opt-status-badge").textContent = statusRu[st.status] || st.status;
      const ebPill = $("opt-exam-backend-pill");
      if (ebPill) {
        if (st.exam_backend) {
          ebPill.textContent = "Экзамен: " + st.exam_backend;
          ebPill.classList.remove("hidden");
        } else {
          ebPill.classList.add("hidden");
        }
      }
      if ($("opt-status-lamp")) {
        const lampCls = st.running ? "starting" : (st.status === "done" ? "running" : (st.status === "error" ? "error" : "stopped"));
        $("opt-status-lamp").className = "big-status-lamp " + lampCls;
      }
      if ($("opt-hero-title")) {
        $("opt-hero-title").textContent = st.running
          ? (st.stage || "Оптимизация выполняется...")
          : (st.status === "done" ? "Оптимизация завершена — чемпион готов!" : "ИИ-Дирижёр + Жёсткие алгоритмы + Реальный экзамен");
      }
      if ($("opt-hero-sub")) {
        $("opt-hero-sub").textContent = st.running
          ? `Дирижёр: ${st.conductor.model} → Пациент: ${st.target.label}`
          : "Выберите модель-Дирижёра, целевую модель и опишите цель — система сама подготовит тесты, проведёт прогоны чистки и отберёт чемпиона.";
      }

      if ($("opt-start-btn")) $("opt-start-btn").classList.toggle("hidden", !!st.running);
      if ($("opt-stop-btn")) $("opt-stop-btn").classList.toggle("hidden", !st.running);

      const progWrap = $("opt-progress-wrap");
      if (progWrap) {
        progWrap.classList.toggle("hidden", !st.running && st.progress === 0);
        if ($("opt-progress-bar")) $("opt-progress-bar").style.width = (st.progress || 0) + "%";
      }

      const stIdx = Number(st.stage_index || 0);
      [1, 2, 3, 4].forEach((i) => {
        const el = $("opt-stage-pill-" + i);
        if (!el) return;
        el.classList.toggle("active", st.running && stIdx === i);
        el.classList.toggle("done", (st.status === "done") || (stIdx > i));
      });

      const errEl = $("opt-error-banner");
      if (errEl) {
        if (st.error) {
          errEl.textContent = "⚠ " + st.error;
          errEl.classList.remove("hidden");
        } else {
          errEl.classList.add("hidden");
        }
      }

      const base = st.baseline;
      const champ = st.champion;
      if ($("opt-kpi-score")) {
        $("opt-kpi-score").textContent = base && champ
          ? `${base.exam_score}% → ${champ.exam_score}%`
          : "—";
      }
      if ($("opt-kpi-tps")) {
        $("opt-kpi-tps").textContent = base && champ
          ? `${base.avg_tps} → ${champ.avg_tps} т/с`
          : "—";
      }
      if ($("opt-kpi-size")) {
        $("opt-kpi-size").textContent = base && champ
          ? `${base.size_gb} → ${champ.size_gb} ГБ`
          : "—";
      }
      if ($("opt-kpi-champ")) {
        $("opt-kpi-champ").textContent = champ
          ? `R#${champ.round} · ${champ.action}`
          : "—";
      }

      if ($("opt-plan-summary")) {
        $("opt-plan-summary").textContent = st.plan_summary || "План ИИ-Дирижёра появится здесь сразу после запуска.";
      }

      this.renderRounds(st.rounds || []);
      this.renderExamResults(st);
      this.renderLayerChart(st.layer_importance || [], st.laziest_layers || []);
      this.renderLogsAndHistory(st);

      const saveBox = $("opt-save-box");
      if (saveBox) {
        const canSave = !st.running && !!champ;
        saveBox.classList.toggle("hidden", !canSave);
        if ($("opt-export-name") && !$("opt-export-name").value && st.run_id) {
          $("opt-export-name").value = `helios-opt-${st.run_id}`;
        }
      }
      const savedCard = $("opt-saved-banner");
      if (savedCard) {
        if (st.saved_model && st.saved_model.ollama_name) {
          savedCard.classList.remove("hidden");
          $("opt-saved-text").textContent = `Модель «${st.saved_model.ollama_name}» (${st.saved_model.size_gb || "?"} ГБ) вшита в Ollama и готова к работе.`;
          $("opt-saved-open-btn").onclick = () => App.useOllamaModel(st.saved_model.ollama_name);
        } else {
          savedCard.classList.add("hidden");
        }
      }
    },

    renderRounds(rounds) {
      const box = $("opt-rounds-list");
      if (!box) return;
      if (!rounds.length) {
        box.innerHTML = '<div class="muted" style="font-size:12px; padding:8px;">Здесь в реальном времени появятся результаты Прогона 0 (База) и каждого следующего раунда оптимизации с вердиктом (ЧЕМПИОН / ОТКАТ).</div>';
        return;
      }
      box.innerHTML = rounds.map((r) => {
        const decCls = r.decision === "ЧЕМПИОН" ? "champ" : (r.decision === "ОТКАТ" ? "rollback" : (r.decision === "ОШИБКА" ? "err" : "base"));
        return `
          <div class="opt-round-card ${decCls}">
            <div class="row-between wrap">
              <div class="row">
                <span class="chip font-code">Раунд #${r.round}</span>
                <strong style="font-size:12.5px;">${esc(r.action_label || r.action)}</strong>
              </div>
              <span class="opt-decision-pill ${decCls} font-code">${esc(r.decision)}</span>
            </div>
            <div class="row wrap font-code" style="gap:12px; font-size:11.5px; color:var(--text-secondary);">
              <span>Экзамен: <b style="color:var(--text-main);">${r.exam_score}%</b> (${r.passed_count}/${r.total_count})</span>
              <span>Скорость: <b>${r.avg_tps} ток/с</b></span>
              <span>Размер: <b>${r.size_gb} ГБ</b>${r.n_layers ? ` · ${r.n_layers} сл.` : ""}</span>
              <span>Рейтинг: <b>${r.composite}</b></span>
            </div>
            ${r.reason ? `<div class="muted" style="font-size:11.5px;">Дирижёр: ${esc(r.reason)}</div>` : ""}
          </div>
        `;
      }).join("");
    },

    renderExamResults(st) {
      const box = $("opt-exam-list");
      if (!box) return;
      const rounds = st.rounds || [];
      const baseRound = st.baseline || rounds[0];
      const refRound = st.champion || rounds[rounds.length - 1];
      const results = (refRound && refRound.task_results) || [];
      const baseMap = {};
      ((baseRound && baseRound.task_results) || []).forEach((bt) => { baseMap[bt.task_id] = bt; });

      if (!results.length) {
        const tasks = st.exam_tasks || [];
        if (tasks.length) {
          box.innerHTML = tasks.map((t, i) => `
            <div class="card">
              <div class="row-between">
                <strong>${i + 1}. ${esc(t.title)}</strong>
                <span class="chip font-code">${esc(t.mode === "python_assert" ? "Python assert" : "Рубрика ИИ")}</span>
              </div>
              <div class="muted" style="font-size:11.5px;">Ожидает прохождения экзамена...</div>
            </div>
          `).join("");
        } else {
          box.innerHTML = '<div class="muted" style="font-size:12px; padding:8px;">Задачи реального экзамена появятся после планирования ИИ-Дирижёром.</div>';
        }
        return;
      }

      const hasDiff = baseRound && refRound && baseRound.round !== refRound.round;
      box.innerHTML = `
        <div class="big-info-strip">
          Экзамен: <b>${hasDiff ? `ДО (R#0: ${baseRound.exam_score}%) → ПОСЛЕ (R#${refRound.round}: ${refRound.exam_score}%)` : `Раунд #${refRound.round} (${refRound.exam_score}%)`}</b> · ${refRound.passed_count}/${refRound.total_count} пройдено
        </div>
      ` + results.map((t, i) => {
        const bt = baseMap[t.task_id];
        let deltaTag = "";
        if (hasDiff && bt) {
          if (!bt.passed && t.passed) deltaTag = '<span class="fit-pill ideal font-code">ИСПРАВЛЕНО: FAIL → PASS</span>';
          else if (bt.passed && !t.passed) deltaTag = '<span class="fit-pill heavy font-code">УХУДШЕНИЕ: PASS → FAIL</span>';
        }
        const beforeAns = (bt && bt.answer_snippet) || "";
        const afterAns = t.answer_snippet || "";
        const showCode = beforeAns || afterAns;
        return `
          <div class="card" style="border-color:${t.passed ? "rgba(52,211,153,0.35)" : "rgba(251,113,133,0.35)"};">
            <div class="row-between wrap">
              <strong style="font-size:12.5px;">${i + 1}. ${esc(t.title)}</strong>
              <div class="row wrap">
                ${deltaTag}
                <span class="muted font-code" style="font-size:11px;">${t.tps} т/с</span>
                <span class="fit-pill ${t.passed ? "ideal" : "heavy"} font-code">${t.passed ? "PASS" : "FAIL"} · ${t.score}%</span>
              </div>
            </div>
            <div class="muted font-code" style="font-size:11px;">${esc(t.detail)}</div>
            ${showCode ? `
              <details class="opt-diff-details">
                <summary>Показать код / ответ модели (${hasDiff ? "ДО и ПОСЛЕ" : "ответ"})</summary>
                <div class="opt-diff-grid ${hasDiff ? "two-col" : ""}">
                  ${hasDiff ? `
                    <div>
                      <div class="muted font-code" style="font-size:10.5px; margin-bottom:4px;">ДО (База · ${bt ? (bt.passed ? "PASS" : "FAIL") : "—"})</div>
                      <pre class="code-viewer font-code opt-diff-pre">${esc(beforeAns || "(пусто)")}</pre>
                    </div>
                  ` : ""}
                  <div>
                    <div class="muted font-code" style="font-size:10.5px; margin-bottom:4px;">${hasDiff ? `ПОСЛЕ (R#${refRound.round} · ${t.passed ? "PASS" : "FAIL"})` : "Ответ модели"}</div>
                    <pre class="code-viewer font-code opt-diff-pre">${esc(afterAns || "(пусто)")}</pre>
                  </div>
                </div>
              </details>
            ` : ""}
          </div>
        `;
      }).join("");
    },

    renderLayerChart(layers, laziest) {
      const box = $("opt-layers-chart");
      if (!box) return;
      if (!layers.length) {
        box.innerHTML = '<div class="muted" style="font-size:12px; padding:8px;">Послойная карта важности (ShortGPT Block Influence) строится автоматически при выборе целевой модели <b>HF / PyTorch</b>.</div>';
        return;
      }
      const maxImp = Math.max(0.05, ...layers.map((l) => Number(l.importance || 0)));
      const lazySet = new Set(laziest.slice(0, 5));
      box.innerHTML = `
        <div class="big-info-strip">Измерено слоёв: <b>${layers.length}</b> · Самые «ленивые» кандидаты на обрезку: <b>${laziest.slice(0, 5).map((x) => "L" + x).join(", ")}</b></div>
      ` + layers.map((l) => {
        const pct = Math.max(4, Math.round((Number(l.importance || 0) / maxImp) * 100));
        const isLazy = lazySet.has(l.layer);
        const barCol = l.protected ? "#64748B" : (isLazy ? "#FB7185" : (pct > 55 ? "#34D399" : "#38BDF8"));
        const tag = l.protected ? "защищён" : (isLazy ? "ленивый" : "важный");
        return `
          <div class="opt-layer-row font-code">
            <span style="width:36px;">L${l.layer}</span>
            <div class="opt-layer-track"><div class="opt-layer-fill" style="width:${pct}%; background:${barCol};"></div></div>
            <span style="width:54px; text-align:right;">${Number(l.importance).toFixed(3)}</span>
            <span style="width:68px; text-align:right; color:${barCol};">${tag}</span>
          </div>
        `;
      }).join("");
    },

    renderLogsAndHistory(st) {
      const logBox = $("opt-logs-box");
      if (logBox) {
        const txt = (st.logs || []).join("\n") || "Лог работы ИИ-Дирижёра и алгоритмов появится здесь...";
        if (logBox.textContent !== txt) {
          logBox.textContent = txt;
          logBox.scrollTop = logBox.scrollHeight;
        }
      }
      const histBox = $("opt-history-list");
      if (histBox) {
        const hist = st.history || [];
        histBox.innerHTML = hist.length
          ? hist.slice(0, 8).map((h) => `
            <div class="card">
              <div class="row-between wrap">
                <strong style="font-size:12px;">${esc((h.target && h.target.label) || h.run_id)}</strong>
                <span class="chip font-code">${esc(h.status)} · ${h.rounds_count || 0} раунд.</span>
              </div>
              <div class="muted" style="font-size:11.5px;">${esc((h.goal || "").slice(0, 120))}</div>
              ${h.baseline && h.champion ? `<div class="font-code" style="font-size:11px; color:#34D399;">Экзамен: ${h.baseline.exam_score}% → ${h.champion.exam_score}% · Размер: ${h.baseline.size_gb} → ${h.champion.size_gb} ГБ</div>` : ""}
            </div>
          `).join("")
          : '<div class="muted" style="font-size:12px;">История запусков пока пуста.</div>';
      }
    }
  };

  window.OptimizerUI = OptimizerUI;
})();
