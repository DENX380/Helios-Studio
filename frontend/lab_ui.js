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

  let adaptersCache = [];
  let mixerSlotCounter = 0;
  let pollTimer = null;
  let studioDatasetId = "";

  const LabUI = {
    init() {
      this.refreshAll();
      if (!pollTimer) {
        pollTimer = setInterval(() => {
          const onQlora = $("page-lab-qlora").classList.contains("active");
          const onMixer = $("page-lab-mixer").classList.contains("active");
          const onOverview = $("page-lab-overview").classList.contains("active");
          const onAdvisor = $("page-lab-advisor").classList.contains("active");
          if (onQlora) this.pollTraining();
          if (onMixer) this.pollMixer();
          if (onOverview) this.loadSystem();
          if (onAdvisor) this.pollAdvisor();
        }, 2500);
      }
    },

    async refreshAll() {
      await Promise.allSettled([
        this.loadSystem(),
        this.loadModels(),
        this.loadAgents(),
        this.pollTraining(),
        this.loadMixerAdapters(),
        this.loadMixerReports(),
        this.pollMixer()
      ]);
    },

    async loadSystem() {
      try {
        const info = await api("/api/lab/system");
        const navBadge = $("nav-lab-status");
        if (navBadge) navBadge.textContent = info.lab_connected ? "OK" : "OFF";

        const topGpu = $("top-gpu-pill");
        if (info.gpu) {
          const pct = Math.round((info.gpu.vram_used_mb / Math.max(1, info.gpu.vram_total_mb)) * 100);
          $("gpu-name").textContent = info.gpu.name;
          $("gpu-vram-bar").style.width = pct + "%";
          $("gpu-vram-text").textContent = `VRAM: ${info.gpu.vram_used_mb} / ${info.gpu.vram_total_mb} МБ (${pct}%)`;
          $("gpu-temp-badge").textContent = `${info.gpu.temp_c} °C · ${info.gpu.util_pct}%`;
          $("gpu-meta").textContent = `Драйвер ${info.gpu.driver} · Python ${info.python}`;
          if (topGpu) {
            const shortGpu = info.gpu.name.replace("NVIDIA GeForce ", "");
            topGpu.textContent = `${shortGpu} · ${pct}% VRAM · ${info.gpu.temp_c}°C`;
          }
        } else {
          $("gpu-name").textContent = "NVIDIA GPU не обнаружена";
          $("gpu-vram-text").textContent = "Доступен CPU-режим";
          if (topGpu) topGpu.textContent = "GPU: CPU-режим";
        }

        const libs = info.libs || {};
        $("lab-libs-box").innerHTML = Object.entries(libs)
          .map(([k, v]) => `<div class="row-between"><span>${esc(k)}</span><span class="chip">${esc(v || "нет")}</span></div>`)
          .join("");

        const lc = info.llama_cpp || {};
        $("lab-infra-box").innerHTML = `
          <div class="row-between"><span>Ollama</span><span class="chip">${esc(info.ollama || "не запущена")}</span></div>
          <div class="row-between"><span>convert_hf_to_gguf</span><span class="chip">${lc.convert ? "Готов" : "Не найден"}</span></div>
          <div class="row-between"><span>llama-quantize</span><span class="chip">${lc.quantize ? "Q4_K_M" : "Q8_0"}</span></div>
          <div class="row-between"><span>Свободно на диске</span><span class="chip">${info.disk_free_gb} ГБ</span></div>
          <div class="muted" style="font-size:10.5px; word-break:break-all; margin-top:2px;">${esc(info.lab_dir)}</div>
        `;
      } catch (err) {
        const navBadge = $("nav-lab-status");
        if (navBadge) navBadge.textContent = "ERR";
      }
    },

    async loadModels() {
      try {
        const data = await api("/api/lab/models");
        const olm = data.ollama || [];
        $("lab-ollama-count").textContent = String(olm.length);
        $("lab-ollama-list").innerHTML = olm.length
          ? olm.map((m) => `
            <div class="card">
              <div class="row-between">
                <strong class="font-code">${esc(m.name)}</strong>
                <span class="chip font-code">${m.size_gb} ГБ</span>
              </div>
              <div class="row">
                <button class="btn btn-sm btn-primary" onclick="App.useOllamaModel('${esc(m.name)}')">Использовать в кокпите</button>
                <button class="btn btn-sm" onclick="LabUI.unloadModel('${esc(m.name)}')">Выгрузить VRAM</button>
              </div>
            </div>
          `).join("")
          : '<div class="muted">Модели Ollama не найдены.</div>';

        const hf = data.hf_detailed || [];
        const merged = data.local_merged || [];
        $("lab-hf-count").textContent = String(hf.length + merged.length);
        $("lab-hf-list").innerHTML = [
          ...hf.map((m) => `<div class="card"><div class="row-between"><span class="font-code">${esc(m.id)}</span><span class="chip font-code">${m.size_gb} ГБ</span></div><span class="muted font-code" style="font-size:10.5px;">Кэш Hugging Face</span></div>`),
          ...merged.map((m) => `<div class="card"><div class="row-between"><span class="font-code">${esc(m.id)}</span><span class="chip font-code">${m.size_gb} ГБ</span></div><span class="muted font-code" style="font-size:10.5px;">Локальный чекпоинт</span></div>`)
        ].join("") || '<div class="muted">Кэш Hugging Face пуст.</div>';

        const baseSelect = $("q-base-select");
        baseSelect.innerHTML = [
          ...(data.presets || []).map((p) => `<option value="${esc(p.id)}">${esc(p.label)}</option>`),
          ...hf.map((h) => `<option value="${esc(h.id)}">[HF Кэш] ${esc(h.id)} (${h.size_gb} ГБ)</option>`)
        ].join("");

        const genSel = $("q-gen-model");
        genSel.innerHTML = olm.map((m) => `<option value="${esc(m.name)}">${esc(m.name)}</option>`).join("") || '<option value="">(нет моделей)</option>';

        $("arena-models-checks").innerHTML = olm.map((m, idx) => `
          <label class="chip font-code" style="cursor:pointer;">
            <input type="checkbox" class="arena-model-cb" value="${esc(m.name)}" ${idx < 2 ? "checked" : ""} />
            ${esc(m.name)}
          </label>
        `).join("") || '<span class="muted">Нет моделей Ollama для сравнения</span>';
      } catch (err) {
        App.toast("Ошибка загрузки моделей: " + err.message);
      }
    },

    async unloadModel(name) {
      await api("/api/ollama/unload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: name })
      });
      App.toast("Модель выгружена из VRAM: " + name);
      this.loadSystem();
    },

    async previewDataset() {
      const fileInp = $("q-file");
      if (!fileInp.files || !fileInp.files[0]) {
        App.toast("Сначала выберите файл датасета");
        return;
      }
      const fd = new FormData();
      fd.append("dataset_file", fileInp.files[0]);
      fd.append("lang", "ru");
      try {
        const res = await api("/api/lab/datasets/preview", { method: "POST", body: fd });
        const st = res.stats || {};
        const warns = (res.warnings || []).join(" | ");
        $("q-file-preview").textContent = `Распознано примеров: ${st.examples || 0} · ср. длина: ${st.avg_chars || 0} симв. ${warns ? "⚠ " + warns : "✓ Готово"}`;
      } catch (err) {
        $("q-file-preview").textContent = "Ошибка: " + err.message;
      }
    },

    attachStudioDataset(ds) {
      if (!ds || !ds.id) return;
      studioDatasetId = ds.id;
      if ($("q-name") && !$("q-name").value.trim()) $("q-name").value = (ds.name || "").slice(0, 40);
      if ($("q-prompt") && ds.system_prompt) $("q-prompt").value = ds.system_prompt;
      if ($("q-topic") && ds.topic) $("q-topic").value = ds.topic;
      if ($("q-mode")) $("q-mode").value = "file";
      if ($("q-file-preview")) {
        $("q-file-preview").textContent = `🧬 Подключён датасет из Студии: «${ds.name}» (${(ds.items || []).length} примеров)`;
      }
    },

    async startTraining() {
      const fd = new FormData();
      fd.append("name", $("q-name").value.trim());
      fd.append("prompt", $("q-prompt").value.trim());
      fd.append("base_model", $("q-base").value.trim());
      fd.append("gen_model", $("q-gen-model").value);
      fd.append("topic", $("q-topic").value.trim());
      fd.append("dataset_mode", $("q-mode").value);
      fd.append("num_examples", $("q-examples").value);
      fd.append("epochs", $("q-epochs").value);
      fd.append("lora_r", $("q-rank").value);
      fd.append("max_seq_len", $("q-seq").value);
      fd.append("gguf_quant", $("q-quant").value);
      const fileInp = $("q-file");
      if (fileInp.files && fileInp.files[0]) {
        fd.append("dataset_file", fileInp.files[0]);
      } else if (studioDatasetId) {
        fd.append("studio_dataset_id", studioDatasetId);
      }
      try {
        await api("/api/lab/train", { method: "POST", body: fd });
        App.toast("QLoRA-обучение запущено — прогресс также виден в Атоме");
        this.pollTraining();
      } catch (err) {
        App.toast("Ошибка запуска: " + err.message);
      }
    },

    async stopTraining() {
      try {
        const res = await api("/api/lab/train/stop", { method: "POST" });
        App.toast(res.detail || "Сигнал остановки отправлен");
        this.pollTraining();
      } catch (err) {
        App.toast(err.message);
      }
    },

    async pollTraining() {
      try {
        const st = await api("/api/lab/train/status");
        const labels = { idle: "ОЖИДАНИЕ", running: "ОБУЧЕНИЕ", stopping: "ОСТАНОВКА", done: "ГОТОВО", error: "ОШИБКА", stopped: "ОСТАНОВЛЕНО" };
        $("tr-state-badge").textContent = labels[st.state] || (st.state || "ОЖИДАНИЕ").toUpperCase();
        $("tr-progress-bar").style.width = Math.min(100, Math.max(0, Number(st.progress || 0))) + "%";
        $("tr-status-text").textContent = st.status || "Обучение не запущено.";
        $("tr-queue-text").textContent = "Очередь: " + ((st.queue && st.queue.length) ? st.queue.join(", ") : "пуста");

        const names = st.step_names || ["Датасет", "QLoRA", "Merge", "GGUF", "Ollama", "Проверка"];
        const curStep = Number(st.step || 0);
        $("tr-steps-strip").innerHTML = names.map((nm, i) => {
          const idx = i + 1;
          const cls = (st.state === "done" || idx < curStep) ? "done" : (idx === curStep && st.running ? "active" : "");
          return `<div class="step-badge ${cls}">${idx}. ${esc(nm)}</div>`;
        }).join("");

        const tail = (st.log_tail || [])
          .map((ln) => String(ln).replace(/\u001b\[[0-9;?]*[A-Za-z]/g, "").replace(/\r/g, ""))
          .join("\n");
        if (tail) $("tr-log-tail").textContent = tail;
        this.drawLossChart(st.loss_history || []);
      } catch (err) {
        return;
      }
    },

    drawLossChart(history) {
      const canvas = $("loss-canvas");
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width < 20) return;
      const w = Math.round(rect.width);
      const h = Math.round(rect.height);
      const sig = `${w}x${h}:${history.length}:${history.length ? history[history.length - 1][1] : ""}`;
      if (canvas.dataset.sig === sig) return;
      canvas.dataset.sig = sig;
      if (canvas.width !== w) canvas.width = w;
      if (canvas.height !== h) canvas.height = h;
      const c = canvas.getContext("2d");
      c.clearRect(0, 0, canvas.width, canvas.height);

      if (!history.length) {
        c.fillStyle = "#64748B";
        c.font = "12px ui-monospace, monospace";
        c.fillText("График Loss появится во время шага QLoRA", 14, canvas.height / 2);
        return;
      }
      const ys = history.map((pt) => Number(pt[1]));
      const minY = Math.min(...ys);
      const maxY = Math.max(...ys, minY + 0.01);
      const pad = 18;
      c.strokeStyle = "#38BDF8";
      c.lineWidth = 2;
      c.beginPath();
      history.forEach((pt, idx) => {
        const x = pad + (idx / Math.max(1, history.length - 1)) * (canvas.width - pad * 2);
        const y = canvas.height - pad - ((Number(pt[1]) - minY) / (maxY - minY)) * (canvas.height - pad * 2);
        if (idx === 0) c.moveTo(x, y);
        else c.lineTo(x, y);
      });
      c.stroke();
      c.fillStyle = "#BAE6FD";
      c.font = "11px ui-monospace, monospace";
      c.fillText(`min: ${minY.toFixed(3)} · last: ${ys[ys.length - 1].toFixed(3)}`, 10, 14);
    },

    async loadMixerAdapters() {
      try {
        adaptersCache = await api("/api/lab/mixer/adapters");
        if (!$("mixer-slots").children.length) {
          this.addMixerSlot();
          if (adaptersCache.length > 1) this.addMixerSlot();
        }
      } catch (err) {
        adaptersCache = [];
      }
    },

    addMixerSlot() {
      const id = ++mixerSlotCounter;
      const box = $("mixer-slots");
      const opts = adaptersCache.map((a) => `<option value="${esc(a.adapter_id)}" data-base="${esc(a.base_model)}">${esc(a.name)} (${esc(a.base_model)})</option>`).join("");
      const div = document.createElement("div");
      div.className = "row card";
      div.id = "mslot-" + id;
      div.style.flexDirection = "row";
      div.innerHTML = `
        <select class="select-ctrl font-code mslot-adapter" style="flex:1;" onchange="LabUI.syncMixerBase(this)">
          ${opts || '<option value="">Нет локальных LoRA-адаптеров</option>'}
        </select>
        <input type="number" step="0.1" value="1.0" class="input-ctrl font-code mslot-weight" style="width:74px;" title="Коэффициент λ" />
        <button class="btn btn-sm btn-danger" onclick="document.getElementById('mslot-${id}').remove()">✕</button>
      `;
      box.appendChild(div);
      const sel = div.querySelector("select");
      if (sel) this.syncMixerBase(sel);
    },

    syncMixerBase(sel) {
      const opt = sel.options[sel.selectedIndex];
      const base = opt && opt.getAttribute("data-base");
      if (base) $("m-base").value = base;
    },

    async startMerge() {
      const slots = Array.from(document.querySelectorAll("#mixer-slots > div"));
      const adapters = slots.map((s) => {
        const sel = s.querySelector(".mslot-adapter");
        const w = s.querySelector(".mslot-weight");
        const aid = sel ? sel.value : "";
        const found = adaptersCache.find((a) => a.adapter_id === aid);
        return aid ? { adapter_id: aid, name: found ? found.name : aid, weight: parseFloat(w.value || "1") } : null;
      }).filter(Boolean);

      try {
        await api("/api/lab/mixer/merge", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: $("m-name").value.trim() || "MergedModel",
            base_model: $("m-base").value.trim(),
            adapters,
            method: $("m-method").value,
            density: parseFloat($("m-density").value || "0.5"),
            drop_rate: parseFloat($("m-drop").value || "0.3"),
            slerp_t: parseFloat($("m-slerp").value || "0.5"),
            create_ollama: $("m-ollama").checked,
            export_gguf: true
          })
        });
        App.toast("Слияние весов запущено (отображается в Атоме)");
        this.pollMixer();
      } catch (err) {
        App.toast("Ошибка микшера: " + err.message);
      }
    },

    async pollMixer() {
      try {
        const st = await api("/api/lab/mixer/status");
        $("mixer-status-box").textContent = `Статус: ${(st.status || "idle").toUpperCase()} (${st.progress || 0}%) · ${st.message || "ожидание"}`;
        if (st.last_report) this.renderMixerReport(st.last_report);
      } catch (err) {
        return;
      }
    },

    async loadMixerReports() {
      try {
        const list = await api("/api/lab/mixer/reports");
        $("mixer-reports-list").innerHTML = list.length
          ? list.map((r) => `
            <div class="card">
              <div class="row-between">
                <strong>${esc(r.name || r.merge_id)}</strong>
                <span class="chip font-code">${esc(r.method || "")}</span>
              </div>
              <div class="row-between muted font-code" style="font-size:11px;">
                <span>${esc(r.ollama_name || r.merge_id)}</span>
                <button class="btn btn-sm" onclick="LabUI.openMixerReport('${esc(r.merge_id)}')">Показать метрики</button>
              </div>
            </div>
          `).join("")
          : '<div class="muted">Сохранённых отчётов слияний пока нет.</div>';
      } catch (err) {
        return;
      }
    },

    async openMixerReport(mergeId) {
      try {
        const rep = await api(`/api/lab/mixer/reports/${encodeURIComponent(mergeId)}`);
        this.renderMixerReport(rep);
      } catch (err) {
        App.toast(err.message);
      }
    },

    renderMixerReport(rep) {
      const wm = rep.weight_metrics || {};
      $("mm-norm").textContent = wm.total_delta_frobenius_norm ?? "—";
      $("mm-sparse").textContent = (wm.sparsity_pct ?? 0) + "%";
      $("mm-conflict").textContent = (wm.sign_conflict_pct ?? 0) + "%";
      const cos = wm.pairwise_cosine_similarity || {};
      $("mixer-cosine-box").textContent = Object.keys(cos).length
        ? "Косинусное сходство: " + Object.entries(cos).map(([k, v]) => `${k} = ${v}`).join(" · ")
        : "";
      this.drawLayerChart(wm.layer_metrics || []);
    },

    drawLayerChart(layers) {
      const canvas = $("mixer-layer-canvas");
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width < 20) return;
      canvas.width = Math.round(rect.width);
      canvas.height = Math.round(rect.height);
      const c = canvas.getContext("2d");
      c.clearRect(0, 0, canvas.width, canvas.height);

      if (!layers.length) {
        c.fillStyle = "#64748B";
        c.font = "12px ui-monospace, monospace";
        c.fillText("Выберите отчёт слияния для графика норм слоёв", 14, canvas.height / 2);
        return;
      }
      const vals = layers.map((l) => Number(l.delta_norm || 0));
      const maxV = Math.max(...vals, 0.001);
      const bw = Math.max(2, (canvas.width - 20) / vals.length);
      vals.forEach((v, i) => {
        const h = (v / maxV) * (canvas.height - 26);
        c.fillStyle = "#A78BFA";
        c.fillRect(10 + i * bw, canvas.height - 10 - h, Math.max(1, bw - 1), h);
      });
    },

    async runArena() {
      const models = Array.from(document.querySelectorAll(".arena-model-cb:checked")).map((el) => el.value);
      const prompts = $("arena-prompts").value.split("\n").map((s) => s.trim()).filter(Boolean);
      if (!models.length || !prompts.length) {
        App.toast("Выберите хотя бы одну модель и введите промпт");
        return;
      }
      $("arena-run-btn").disabled = true;
      $("arena-status").textContent = "Идёт сравнение моделей...";
      try {
        const data = await api("/api/lab/arena", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ models, prompts })
        });
        $("arena-results").innerHTML = (data.results || []).map((row) => `
          <div class="card">
            <strong>Промпт: ${esc(row.prompt)}</strong>
            <div class="grid-2">
              ${Object.entries(row.responses || {}).map(([mName, r]) => `
                <div class="card">
                  <div class="row-between font-code" style="font-size:11px;">
                    <strong>${esc(mName)}</strong>
                    <span class="chip">${r.tokens_per_second} ток/с · ${r.duration_seconds}с</span>
                  </div>
                  <div style="white-space:pre-wrap; font-size:12px;">${esc(r.content)}</div>
                </div>
              `).join("")}
            </div>
          </div>
        `).join("");
        $("arena-status").textContent = "Сравнение завершено";
      } catch (err) {
        $("arena-status").textContent = "Ошибка: " + err.message;
      } finally {
        $("arena-run-btn").disabled = false;
      }
    },

    async loadAgents() {
      try {
        const agents = await api("/api/lab/agents");
        $("lab-agents-list").innerHTML = agents.map((a) => `
          <div class="card">
            <div class="row-between">
              <strong>${esc(a.name)}</strong>
              <span class="chip font-code">${a.trained ? "QLoRA" : "Базовая"} · ${esc(a.train_state || "готов")}</span>
            </div>
            <div class="muted font-code" style="font-size:11px;">${esc(a.model || "авто")} · ${esc(a.base_model || "—")}</div>
            <div class="row wrap">
              ${a.model ? `<button class="btn btn-sm btn-primary" onclick="App.useOllamaModel('${esc(a.model)}')">Выбрать в кокпит</button>` : ""}
              ${a.has_report ? `<button class="btn btn-sm" onclick="LabUI.openAgentReport('${esc(a.id)}', '${esc(a.name)}')">Отчёт</button>` : ""}
              ${(a.id !== "creator" && a.id !== "assistant") ? `<button class="btn btn-sm btn-danger" onclick="LabUI.deleteAgent('${esc(a.id)}')">Удалить</button>` : ""}
            </div>
          </div>
        `).join("") || '<div class="muted">Локальные агенты не найдены.</div>';
      } catch (err) {
        return;
      }
    },

    async openAgentReport(id, name) {
      $("lab-report-title").textContent = name;
      try {
        const rep = await api(`/api/lab/agents/${encodeURIComponent(id)}/report`);
        $("lab-report-md").textContent = rep.markdown || JSON.stringify(rep, null, 2);
      } catch (err) {
        $("lab-report-md").textContent = "Отчёт недоступен: " + err.message;
      }
    },

    async deleteAgent(id) {
      if (!confirm("Удалить агента, LoRA-адаптер и модель в Ollama?")) return;
      try {
        await api(`/api/lab/agents/${encodeURIComponent(id)}`, { method: "DELETE" });
        App.toast("Агент удалён");
        this.loadAgents();
        this.loadModels();
      } catch (err) {
        App.toast(err.message);
      }
    },

    async loadAdvisor() {
      const useCase = ($("adv-usecase") && $("adv-usecase").value) || "coding";
      try {
        const snap = await api(`/api/advisor/snapshot?use_case=${encodeURIComponent(useCase)}`);
        this.renderAdvisor(snap);
      } catch (err) {
        App.toast("Ошибка анализа ПК: " + err.message);
      }
    },

    async pollAdvisor() {
      const useCase = ($("adv-usecase") && $("adv-usecase").value) || "coding";
      try {
        const snap = await api(`/api/advisor/snapshot?use_case=${encodeURIComponent(useCase)}`);
        this.renderAdvisor(snap);
      } catch (err) {
        return;
      }
    },

    renderAdvisor(snap) {
      const hw = snap.hardware || {};
      const gpu = hw.gpu;
      const cpu = hw.cpu || {};
      const ram = hw.ram || {};
      const tier = hw.tier || {};
      const st = snap.status || {};
      const pull = snap.pull || {};
      const report = st.report || null;

      $("adv-hw-gpu").textContent = gpu ? `${gpu.name.replace("NVIDIA GeForce ", "")} (${gpu.vram_total_gb} ГБ)` : "Без CUDA GPU";
      $("adv-hw-cpu").textContent = `${(cpu.name || "CPU").slice(0, 26)} · ${cpu.cores_physical || 1}C/${cpu.cores_logical || 1}T`;
      $("adv-hw-ram").textContent = `${ram.total_gb || 0} ГБ (своб. ${ram.available_gb || 0} ГБ)`;
      $("adv-hw-tier").textContent = tier.ideal_params || "—";
      $("adv-tier-line").textContent = `Класс системы: ${tier.label || "—"} · Свободно на диске: ${hw.disk_free_gb || 0} ГБ`;

      const running = st.state === "running";
      $("adv-run-btn").classList.toggle("hidden", running);
      $("adv-stop-btn").classList.toggle("hidden", !running);
      $("adv-progress-box").classList.toggle("hidden", !running);
      if (running) {
        $("adv-status-msg").textContent = st.message || "Тестирование...";
        $("adv-status-pct").textContent = (st.progress || 0) + "%";
        $("adv-progress-bar").style.width = (st.progress || 0) + "%";
      }

      $("adv-pull-box").classList.toggle("hidden", !pull.running);
      if (pull.running) {
        $("adv-pull-msg").textContent = `Скачивание ${pull.model}: ${pull.status || ""}`;
        $("adv-pull-pct").textContent = (pull.progress || 0) + "%";
        $("adv-pull-bar").style.width = (pull.progress || 0) + "%";
      }

      if (report && report.verdict) {
        $("adv-verdict-box").classList.remove("hidden");
        $("adv-verdict-text").textContent = report.verdict;
        const mb = report.hardware && report.hardware.microbench;
        $("adv-microbench-line").textContent = mb && mb.score_tflops
          ? `Вычислительный тест: ${mb.backend} · ${mb.score_tflops} TFLOPS (${mb.latency_ms} ms)`
          : "";
        const actions = [];
        if (report.best_installed) {
          actions.push(`<button class="btn btn-sm btn-primary" onclick="LabUI.applyAdvisorModel('${esc(report.best_installed.model)}', ${report.best_installed.recommended_ctx || 4096})">⚡ Применить ${esc(report.best_installed.model)}</button>`);
        }
        if (report.best_catalog && !report.best_catalog.installed) {
          actions.push(`<button class="btn btn-sm btn-success" onclick="LabUI.pullAdvisorModel('${esc(report.best_catalog.name)}')">⬇ Скачать ${esc(report.best_catalog.name)}</button>`);
        }
        $("adv-verdict-actions").innerHTML = actions.join("");
      } else {
        $("adv-verdict-box").classList.add("hidden");
      }

      const tested = (report && report.tested_models) || [];
      $("adv-tested-count").textContent = String(tested.length);
      if (tested.length) {
        $("adv-tested-list").innerHTML = tested.map((r, idx) => `
          <div class="card" style="${idx === 0 && !r.error ? "border-color:var(--accent);" : ""}">
            <div class="row-between">
              <strong class="font-code">${idx === 0 && !r.error ? "🏆 " : ""}${esc(r.model)}</strong>
              <span class="chip font-code">${r.error ? "ОШИБКА" : `${r.overall_score} / 100`}</span>
            </div>
            ${r.error
              ? `<div style="color:#FB7185; font-size:11.5px;">${esc(r.error)}</div>`
              : `<div class="stat-grid font-code" style="grid-template-columns:repeat(4,minmax(0,1fr));">
                  <div class="stat-tile"><div class="stat-label">СКОРОСТЬ</div><div class="stat-val">${r.avg_tps} т/с</div></div>
                  <div class="stat-tile"><div class="stat-label">В VRAM</div><div class="stat-val">${r.gpu_offload_pct}%</div></div>
                  <div class="stat-tile"><div class="stat-label">ОТКЛИК</div><div class="stat-val">${r.avg_ttft_sec}с</div></div>
                  <div class="stat-tile"><div class="stat-label">КАЧЕСТВО</div><div class="stat-val">${r.quality_score}%</div></div>
                </div>
                <div class="row-between">
                  <span class="muted font-code" style="font-size:11px;">${r.size_gb} ГБ · ${esc(r.fit_label)} · ctx ${r.recommended_ctx}</span>
                  <button class="btn btn-sm btn-primary" onclick="LabUI.applyAdvisorModel('${esc(r.model)}', ${r.recommended_ctx})">Выбрать</button>
                </div>`
            }
          </div>
        `).join("");
      } else {
        const inst = snap.installed_models || [];
        $("adv-tested-list").innerHTML = inst.length
          ? `<div class="muted" style="font-size:12px;">Нажмите <strong>«🚀 Запустить тест ПК»</strong> выше, чтобы замерить реальные ток/с, процент загрузки в VRAM и качество на ваших моделях (${inst.map((x) => esc(x.name)).join(", ")}).</div>`
          : '<div class="muted">Установленных моделей Ollama пока нет — скачайте оптимальную модель из списка справа.</div>';
      }

      const recs = snap.recommendations || [];
      $("adv-rec-count").textContent = String(recs.length);
      $("adv-rec-list").innerHTML = recs.slice(0, 8).map((m, idx) => {
        const badgeCol = m.fit === "IDEAL_VRAM" ? "#34D399" : (m.fit === "TIGHT_VRAM" ? "#38BDF8" : (m.fit === "HYBRID_RAM" ? "#F59E0B" : "#FB7185"));
        return `
          <div class="card" style="${idx === 0 ? "border-color:var(--border-strong);" : ""}">
            <div class="row-between">
              <strong class="font-code">${idx === 0 ? "★ " : ""}${esc(m.name)}</strong>
              <span class="chip font-code" style="border-color:${badgeCol}; color:${badgeCol};">${esc(m.label)}</span>
            </div>
            <div class="muted" style="font-size:11.5px;">${esc(m.desc)}</div>
            <div class="row-between">
              <span class="muted font-code" style="font-size:11px;">~${m.size_gb} ГБ · ctx ${m.recommended_ctx} · рейтинг ${m.score}</span>
              ${m.installed
                ? `<button class="btn btn-sm btn-primary" onclick="LabUI.applyAdvisorModel('${esc(m.name)}', ${m.recommended_ctx})">✓ Выбрать</button>`
                : `<button class="btn btn-sm btn-success" onclick="LabUI.pullAdvisorModel('${esc(m.name)}')" ${!m.fits_disk || pull.running ? "disabled" : ""}>⬇ Скачать</button>`
              }
            </div>
          </div>
        `;
      }).join("");
    },

    async runAdvisorBenchmark() {
      const useCase = $("adv-usecase").value;
      const mode = $("adv-mode").value;
      try {
        await api("/api/advisor/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ use_case: useCase, mode })
        });
        App.toast("Запущен тест ПК и подбор оптимальной модели (отображается в Атоме)");
        this.pollAdvisor();
      } catch (err) {
        App.toast(err.message);
      }
    },

    async stopAdvisorBenchmark() {
      await api("/api/advisor/stop", { method: "POST" });
      App.toast("Тестирование останавливается...");
      this.pollAdvisor();
    },

    async applyAdvisorModel(modelName, ctxVal) {
      try {
        await api("/api/advisor/apply", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: modelName, recommended_ctx: ctxVal })
        });
        await App.loadConfig();
        await App.loadModels();
        App.navigate("cockpit");
        App.toast(`Применена оптимальная модель: ${modelName} (ctx ${ctxVal})`);
      } catch (err) {
        App.toast(err.message);
      }
    },

    async pullAdvisorModel(modelName) {
      try {
        await api("/api/advisor/pull", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: modelName })
        });
        App.toast(`Начата загрузка ${modelName} в Ollama...`);
        this.pollAdvisor();
      } catch (err) {
        App.toast(err.message);
      }
    },

    async stopPullModel() {
      await api("/api/advisor/pull/stop", { method: "POST" });
      App.toast("Загрузка отменена");
      this.pollAdvisor();
    }
  };

  window.LabUI = LabUI;
})();
