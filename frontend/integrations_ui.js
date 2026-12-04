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

  function copyText(text, label) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(
        () => App.toast(label || "Скопировано в буфер обмена"),
        () => App.toast("Не удалось скопировать")
      );
    } else {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand("copy");
        App.toast(label || "Скопировано в буфер обмена");
      } catch (_e) {
        App.toast("Не удалось скопировать");
      }
      document.body.removeChild(ta);
    }
  }

  const MediaUI = {
    state: null,
    activeTab: "voice",
    galleryFilter: "all",
    busy: false,

    async init() {
      await this.refresh(false);
    },

    async refresh(checkServices = true) {
      try {
        const data = await api(`/api/media/state?check=${checkServices ? "true" : "false"}`);
        this.state = data;
        this.renderStatusStrip();
        this.renderGallery();
        this.renderConfigForm();
        if (checkServices) {
          this.loadVoices(false);
        }
      } catch (err) {
        App.toast("Ошибка загрузки Медиа-студии: " + err.message);
      }
    },

    switchTab(tab) {
      this.activeTab = tab;
      ["voice", "music", "image", "video", "config"].forEach((id) => {
        const b = $("media-tab-" + id);
        const p = $("media-pane-" + id);
        if (b) b.classList.toggle("active", id === tab);
        if (p) p.classList.toggle("active", id === tab);
      });
      if (tab === "voice") {
        this.loadVoices(false);
      }
    },

    setGalleryFilter(kind) {
      this.galleryFilter = kind;
      ["all", "audio", "image", "video"].forEach((k) => {
        const btn = $("media-gf-" + k);
        if (btn) btn.classList.toggle("active", k === kind);
      });
      this.renderGallery();
    },

    renderStatusStrip() {
      const box = $("media-status-strip");
      const navBadge = $("nav-media-badge");
      if (!box || !this.state) return;
      const svcs = this.state.services || {};
      const entries = Object.values(svcs);
      const onlineCount = entries.filter((s) => s.online).length;
      if (navBadge) navBadge.textContent = `${onlineCount}/${entries.length}`;

      box.innerHTML = entries.map((s) => {
        const dotColor = s.online ? "#34D399" : "#64748B";
        const cls = s.online ? "online" : "offline";
        return `
          <button type="button" class="media-svc-pill ${cls}" onclick="MediaUI.switchTab('config')" title="${esc(s.desc)} · ${esc(s.url)} · ${esc(s.detail)}">
            <span class="dot" style="background:${dotColor};"></span>
            <span>${esc(s.name.split(" (")[0])}</span>
            <span class="muted font-code" style="font-size:10px;">${s.online ? "ON" : "OFF"}</span>
          </button>
        `;
      }).join("");
    },

    renderConfigForm() {
      const box = $("media-config-list");
      if (!box || !this.state) return;
      const svcs = this.state.services || {};
      box.innerHTML = Object.entries(svcs).map(([key, s]) => {
        const statusCls = s.online ? "ideal" : "heavy";
        return `
          <div class="profile-card">
            <div class="row-between wrap">
              <strong style="font-size:12.5px;">${esc(s.name)}</strong>
              <div class="row" style="gap:6px;">
                <span class="preset-badge font-code">${esc(s.free_badge || "FREE")}</span>
                <span class="fit-pill ${statusCls} font-code">${esc(s.detail || (s.online ? "Онлайн" : "Офлайн"))}</span>
              </div>
            </div>
            <div class="muted" style="font-size:11.5px; line-height:1.35;">${esc(s.desc)}</div>
            <div class="form-grid">
              <div class="field">
                <label>URL сервера</label>
                <input id="mcfg-url-${esc(key)}" class="input-ctrl font-code" value="${esc(s.url || "")}" />
              </div>
              <div class="field">
                <label>API ключ (если требуется)</label>
                <input id="mcfg-key-${esc(key)}" type="password" class="input-ctrl font-code" value="${esc(s.api_key || "")}" placeholder="не нужен для локальных" />
              </div>
            </div>
          </div>
        `;
      }).join("");
    },

    async saveConfig() {
      if (!this.state) return;
      const patch = {};
      Object.keys(this.state.services || {}).forEach((key) => {
        const u = $("mcfg-url-" + key);
        const k = $("mcfg-key-" + key);
        if (u) {
          patch[key] = { url: u.value.trim(), api_key: k ? k.value.trim() : "" };
        }
      });
      try {
        await api("/api/media/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ services: patch })
        });
        App.toast("Адреса медиа-сервисов сохранены");
        await this.refresh(true);
      } catch (err) {
        App.toast("Ошибка сохранения: " + err.message);
      }
    },

    async loadVoices(notify = true) {
      const engEl = $("mv-engine");
      const sel = $("mv-voice");
      const modSel = $("mv-model");
      if (!engEl || !sel) return;
      const engine = engEl.value || "auto";
      try {
        const res = await api(`/api/media/voices?engine=${encodeURIComponent(engine)}`);
        const voices = res.voices || [];
        const prev = sel.value;
        sel.innerHTML = voices.map((v) => `<option value="${esc(v.id)}">${esc(v.name || v.id)}</option>`).join("");
        if (prev && voices.some((v) => v.id === prev)) sel.value = prev;
        if (modSel && res.models && res.models.length) {
          const prevM = modSel.value;
          modSel.innerHTML = res.models.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("");
          if (prevM && res.models.includes(prevM)) modSel.value = prevM;
        }
        if (notify) App.toast(`Загружено голосов (${engine}): ${voices.length}`);
      } catch (err) {
        if (notify) App.toast("Не удалось загрузить голоса: " + err.message);
      }
    },

    setStatus(msg, isError = false) {
      const el = $("media-gen-status");
      if (!el) return;
      el.textContent = msg;
      el.style.color = isError ? "#FB7185" : "var(--text-secondary)";
    },

    async generateVoice() {
      const text = ($("mv-text") && $("mv-text").value || "").trim();
      if (!text) {
        App.toast("Введите текст для озвучки");
        return;
      }
      const btn = $("mv-run-btn");
      if (btn) btn.disabled = true;
      this.setStatus("Синтез речи через " + $("mv-engine").value + "...");
      try {
        const res = await api("/api/media/voice", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            engine: $("mv-engine").value,
            voice: $("mv-voice").value,
            model: $("mv-model").value,
            format: $("mv-format").value,
            speed: parseFloat($("mv-speed").value || "1.0"),
            text
          })
        });
        this.setStatus(`Озвучка готова: ${res.item.filename} (${res.item.size_kb} КБ)`);
        App.toast("Озвучка готова!");
        await this.refresh(false);
      } catch (err) {
        this.setStatus(err.message, true);
        App.toast(err.message);
      } finally {
        if (btn) btn.disabled = false;
      }
    },

    async speakText(text) {
      if (!text) return;
      App.navigate("media-hub");
      this.switchTab("voice");
      if ($("mv-text")) $("mv-text").value = text.slice(0, 1200);
      await this.generateVoice();
    },

    async generateMusic() {
      const prompt = ($("mm-prompt") && $("mm-prompt").value || "").trim();
      if (!prompt) {
        App.toast("Опишите музыку или звуковой эффект");
        return;
      }
      const btn = $("mm-run-btn");
      if (btn) btn.disabled = true;
      this.setStatus("Генерация музыки / SFX...");
      try {
        const res = await api("/api/media/music", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            engine: $("mm-engine").value,
            duration: parseInt($("mm-duration").value || "12", 10),
            lyrics: ($("mm-lyrics") && $("mm-lyrics").value) || "",
            workflow_json: ($("mm-workflow") && $("mm-workflow").value) || "",
            prompt
          })
        });
        this.setStatus(`Аудио готово: ${res.item.filename} (${res.item.size_kb} КБ)`);
        App.toast("Музыка сгенерирована!");
        await this.refresh(false);
      } catch (err) {
        this.setStatus(err.message, true);
        App.toast(err.message);
      } finally {
        if (btn) btn.disabled = false;
      }
    },

    async generateImage() {
      const prompt = ($("mi-prompt") && $("mi-prompt").value || "").trim();
      if (!prompt) {
        App.toast("Введите описание изображения");
        return;
      }
      const btn = $("mi-run-btn");
      if (btn) btn.disabled = true;
      const sizeParts = ($("mi-size").value || "768x768").split("x");
      this.setStatus("Генерация изображения...");
      try {
        const res = await api("/api/media/image", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            engine: $("mi-engine").value,
            prompt,
            negative_prompt: ($("mi-neg") && $("mi-neg").value) || "",
            width: parseInt(sizeParts[0] || "768", 10),
            height: parseInt(sizeParts[1] || "768", 10),
            steps: parseInt($("mi-steps").value || "20", 10),
            model: ($("mi-model") && $("mi-model").value) || ""
          })
        });
        this.setStatus(`Изображение готово: ${res.item.filename} (${res.item.size_kb} КБ)`);
        App.toast("Изображение создано!");
        await this.refresh(false);
      } catch (err) {
        this.setStatus(err.message, true);
        App.toast(err.message);
      } finally {
        if (btn) btn.disabled = false;
      }
    },

    async generateVideo() {
      const prompt = ($("mvid-prompt") && $("mvid-prompt").value || "").trim();
      if (!prompt) {
        App.toast("Введите описание видеосцены");
        return;
      }
      const btn = $("mvid-run-btn");
      if (btn) btn.disabled = true;
      const sizeParts = ($("mvid-size").value || "512x512").split("x");
      this.setStatus("Генерация видео (это может занять 1–3 минуты)...");
      try {
        const res = await api("/api/media/video", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            engine: $("mvid-engine").value,
            prompt,
            negative_prompt: ($("mvid-neg") && $("mvid-neg").value) || "",
            width: parseInt(sizeParts[0] || "512", 10),
            height: parseInt(sizeParts[1] || "512", 10),
            frames: parseInt($("mvid-frames").value || "33", 10),
            workflow_json: ($("mvid-workflow") && $("mvid-workflow").value) || ""
          })
        });
        this.setStatus(`Видео готово: ${res.item.filename} (${res.item.size_kb} КБ)`);
        App.toast("Видео сгенерировано!");
        await this.refresh(false);
      } catch (err) {
        this.setStatus(err.message, true);
        App.toast(err.message);
      } finally {
        if (btn) btn.disabled = false;
      }
    },

    renderGallery() {
      const box = $("media-gallery-list");
      const cntEl = $("media-gallery-count");
      if (!box || !this.state) return;
      const all = this.state.gallery || [];
      const items = this.galleryFilter === "all" ? all : all.filter((i) => i.kind === this.galleryFilter);
      if (cntEl) cntEl.textContent = String(all.length);
      if (!items.length) {
        box.innerHTML = '<div class="muted" style="font-size:12px; padding:12px;">Сгенерированные файлы (озвучка, музыка, фото и видео) появятся здесь. Все файлы сохраняются локально в <code>data/media_outputs/</code>.</div>';
        return;
      }
      box.innerHTML = items.map((it) => {
        let preview = "";
        if (it.kind === "audio") {
          preview = `<audio controls preload="metadata" src="${esc(it.url)}" style="width:100%; height:36px;"></audio>`;
        } else if (it.kind === "image") {
          preview = `<img src="${esc(it.url)}" alt="${esc(it.prompt)}" class="media-preview-img" />`;
        } else if (it.kind === "video") {
          preview = `<video controls preload="metadata" src="${esc(it.url)}" class="media-preview-video"></video>`;
        }
        const icon = it.kind === "audio" ? "🔊" : (it.kind === "video" ? "🎬" : "🖼");
        return `
          <div class="media-gallery-card">
            <div class="row-between wrap">
              <div class="row" style="gap:6px; min-width:0;">
                <span>${icon}</span>
                <strong class="font-code" style="font-size:11.5px;">${esc(it.filename)}</strong>
              </div>
              <div class="row" style="gap:6px;">
                <span class="bake-chip font-code">${esc(it.engine)}</span>
                <span class="muted font-code" style="font-size:10.5px;">${esc(it.size_kb)} КБ</span>
              </div>
            </div>
            ${preview}
            <div class="muted" style="font-size:11.5px; line-height:1.35;">${esc(it.prompt)}</div>
            <div class="row wrap">
              <button class="btn btn-sm" onclick="MediaUI.copyItemPath('${esc(it.id)}')">📋 Путь</button>
              <a class="btn btn-sm" href="${esc(it.url)}" download="${esc(it.filename)}">⬇ Скачать</a>
              <button class="btn btn-sm btn-danger" onclick="MediaUI.deleteItem('${esc(it.id)}')">🗑 Удалить</button>
            </div>
          </div>
        `;
      }).join("");
    },

    copyItemPath(itemId) {
      const it = ((this.state && this.state.gallery) || []).find((x) => x.id === itemId);
      if (it && it.path) copyText(it.path, "Путь к файлу скопирован");
    },

    async deleteItem(itemId) {
      try {
        await api(`/api/media/gallery/${encodeURIComponent(itemId)}`, { method: "DELETE" });
        App.toast("Файл удалён");
        await this.refresh(false);
      } catch (err) {
        App.toast("Ошибка удаления: " + err.message);
      }
    },

    async openFolder() {
      try {
        await api("/api/media/open_folder", { method: "POST" });
      } catch (err) {
        App.toast("Не удалось открыть папку: " + err.message);
      }
    }
  };

  const DockerUI = {
    state: null,
    activeLeftTab: "templates",
    activeRightTab: "job",
    selectedLogsCid: "",
    pollTimer: null,

    async init() {
      await this.refresh(false);
    },

    async refresh(showToast = false) {
      try {
        const data = await api("/api/docker/state");
        this.state = data;
        this.renderHero();
        this.renderContainers();
        this.renderTemplates();
        this.renderImages();
        this.renderJobLog();
        if (data.job && data.job.running) {
          this.ensurePoll();
        } else {
          this.stopPoll();
        }
        if (showToast) App.toast("Состояние Docker обновлено");
      } catch (err) {
        if (showToast) App.toast("Ошибка Docker: " + err.message);
      }
    },

    ensurePoll() {
      if (this.pollTimer) return;
      this.pollTimer = setInterval(() => this.refresh(false), 2000);
    },

    stopPoll() {
      if (this.pollTimer) {
        clearInterval(this.pollTimer);
        this.pollTimer = null;
      }
    },

    switchLeftTab(tab) {
      this.activeLeftTab = tab;
      ["containers", "templates", "images"].forEach((id) => {
        const b = $("dk-ltab-" + id);
        const p = $("dk-lpane-" + id);
        if (b) b.classList.toggle("active", id === tab);
        if (p) p.classList.toggle("active", id === tab);
      });
    },

    switchRightTab(tab) {
      this.activeRightTab = tab;
      ["job", "logs"].forEach((id) => {
        const b = $("dk-rtab-" + id);
        const p = $("dk-rpane-" + id);
        if (b) b.classList.toggle("active", id === tab);
        if (p) p.classList.toggle("active", id === tab);
      });
    },

    renderHero() {
      if (!this.state) return;
      const lamp = $("dk-status-lamp");
      const title = $("dk-hero-title");
      const sub = $("dk-hero-sub");
      const badge = $("dk-status-badge");
      const navBadge = $("nav-docker-badge");
      const hintBox = $("dk-install-hint");

      const running = !!this.state.daemon_running;
      const installed = !!this.state.installed;
      const cnts = this.state.containers || [];
      const activeCnts = cnts.filter((c) => (c.state || "").toLowerCase() === "running").length;

      if (lamp) {
        lamp.classList.toggle("running", running);
        lamp.classList.toggle("error", !installed);
      }
      if (title) {
        title.textContent = running
          ? `Docker Engine активен${this.state.version ? " · v" + this.state.version : ""}`
          : (installed ? "Docker установлен, демон не запущен" : "Docker не установлен на этом ПК");
      }
      if (sub) {
        sub.textContent = running
          ? `Контейнеров: ${activeCnts} запущено / ${cnts.length} всего · Образов: ${(this.state.images || []).length} · GPU Runtime: ${this.state.gpu_runtime ? "NVIDIA доступен" : "CPU"}`
          : (this.state.install_hint || "Установите Docker Desktop для запуска бесплатных ИИ-стеков в 1 клик.");
      }
      if (badge) {
        badge.textContent = running ? `ON · ${activeCnts}` : (installed ? "STOPPED" : "NOT FOUND");
      }
      if (navBadge) {
        navBadge.textContent = running ? `${activeCnts}` : "OFF";
      }
      if (hintBox) {
        hintBox.classList.toggle("hidden", running);
      }
      if ($("dk-cnt-count")) $("dk-cnt-count").textContent = String(cnts.length);
      if ($("dk-img-count")) $("dk-img-count").textContent = String((this.state.images || []).length);
    },

    copyInstallCmd() {
      copyText("winget install Docker.DockerDesktop", "Команда установки Docker скопирована");
    },

    renderContainers() {
      const box = $("dk-containers-list");
      if (!box || !this.state) return;
      const cnts = this.state.containers || [];
      if (!this.state.daemon_running) {
        box.innerHTML = '<div class="muted" style="font-size:12px; padding:10px;">Запустите Docker Desktop, чтобы видеть и управлять контейнерами. Во вкладке «🚀 Бесплатный ИИ-стек» можно посмотреть и скопировать готовые команды запуска.</div>';
        return;
      }
      if (!cnts.length) {
        box.innerHTML = '<div class="muted" style="font-size:12px; padding:10px;">Контейнеров пока нет. Откройте вкладку «🚀 Бесплатный ИИ-стек», чтобы развернуть VoiceStudio, ComfyUI, Kokoro или Qdrant в 1 клик.</div>';
        return;
      }
      box.innerHTML = cnts.map((c) => {
        const isUp = (c.state || "").toLowerCase() === "running";
        const pillCls = isUp ? "ideal" : "heavy";
        const cid = esc(c.id || c.name);
        return `
          <div class="profile-card">
            <div class="row-between wrap">
              <div style="min-width:0;">
                <strong class="font-code" style="font-size:12.5px;">${esc(c.name)}</strong>
                <div class="muted font-code" style="font-size:10.5px;">${esc(c.image)}</div>
              </div>
              <span class="fit-pill ${pillCls} font-code">${esc(c.state || "unknown")}</span>
            </div>
            <div class="muted font-code" style="font-size:11px;">${esc(c.status)}${c.ports ? " · " + esc(c.ports) : ""}</div>
            <div class="row wrap">
              ${isUp
                ? `<button class="btn btn-sm" onclick="DockerUI.containerAction('${cid}', 'stop')">■ Стоп</button>
                   <button class="btn btn-sm" onclick="DockerUI.containerAction('${cid}', 'restart')">↻ Рестарт</button>`
                : `<button class="btn btn-sm btn-success" onclick="DockerUI.containerAction('${cid}', 'start')">▶ Старт</button>`
              }
              <button class="btn btn-sm" onclick="DockerUI.viewLogs('${cid}', '${esc(c.name)}')">📜 Логи</button>
              <button class="btn btn-sm btn-danger" onclick="DockerUI.containerAction('${cid}', 'rm')">🗑 Удалить</button>
            </div>
          </div>
        `;
      }).join("");
    },

    renderTemplates() {
      const box = $("dk-templates-list");
      if (!box || !this.state) return;
      const tpls = this.state.templates || [];
      const canDeploy = !!this.state.daemon_running;
      box.innerHTML = tpls.map((t) => {
        return `
          <div class="profile-card">
            <div class="row-between wrap">
              <strong style="font-size:12.5px;">${esc(t.title)}</strong>
              <span class="preset-badge font-code">${esc(t.category)}</span>
            </div>
            <div class="muted" style="font-size:11.5px; line-height:1.35;">${esc(t.desc)}</div>
            <pre class="docker-cmd-pre font-code">${esc(t.command_preview)}</pre>
            <div class="row-between wrap">
              <label class="row" style="font-size:11.5px; cursor:pointer;">
                <input id="dk-tpl-gpu-${esc(t.id)}" type="checkbox" ${t.gpu ? "checked" : ""} /> Проброс GPU (--gpus all)
              </label>
              <div class="row" style="gap:6px;">
                <button class="btn btn-sm" onclick="DockerUI.copyTemplateCmd('${esc(t.id)}')">📋 Копировать</button>
                <button class="btn btn-sm btn-primary" ${canDeploy ? "" : "disabled"} onclick="DockerUI.deployTemplate('${esc(t.id)}')" title="${canDeploy ? "Скачать образ и запустить контейнер" : "Сначала запустите Docker"}">🚀 Развернуть</button>
              </div>
            </div>
          </div>
        `;
      }).join("");
    },

    copyTemplateCmd(tplId) {
      const t = ((this.state && this.state.templates) || []).find((x) => x.id === tplId);
      if (t && t.command_preview) copyText(t.command_preview, "Команда docker run скопирована");
    },

    renderImages() {
      const box = $("dk-images-list");
      if (!box || !this.state) return;
      const imgs = this.state.images || [];
      if (!imgs.length) {
        box.innerHTML = '<div class="muted" style="font-size:12px;">Локальные Docker-образы не найдены.</div>';
        return;
      }
      box.innerHTML = imgs.map((im) => `
        <div class="file-row font-code" style="cursor:default;">
          <span>${esc(im.repo)}:${esc(im.tag)}</span>
          <span class="muted">${esc(im.size)}</span>
        </div>
      `).join("");
    },

    renderJobLog() {
      if (!this.state || !this.state.job) return;
      const j = this.state.job;
      if ($("dk-job-status")) $("dk-job-status").textContent = j.status || "Ожидание";
      if ($("dk-job-log")) {
        const lines = j.log || [];
        $("dk-job-log").textContent = lines.length ? lines.join("\n") : "Здесь появится вывод команд docker pull / docker run...";
      }
    },

    async containerAction(cid, action) {
      try {
        await api(`/api/docker/container/${encodeURIComponent(cid)}/${encodeURIComponent(action)}`, { method: "POST" });
        App.toast(`Docker ${action}: выполнено`);
        await this.refresh(false);
      } catch (err) {
        App.toast("Ошибка Docker: " + err.message);
      }
    },

    async viewLogs(cid, name) {
      this.selectedLogsCid = cid;
      this.switchRightTab("logs");
      if ($("dk-logs-title")) $("dk-logs-title").textContent = `Логи: ${name || cid}`;
      if ($("dk-logs-box")) $("dk-logs-box").textContent = "Загрузка логов...";
      try {
        const res = await api(`/api/docker/container/${encodeURIComponent(cid)}/logs?tail=150`);
        if ($("dk-logs-box")) $("dk-logs-box").textContent = res.logs || "(логи пусты)";
      } catch (err) {
        if ($("dk-logs-box")) $("dk-logs-box").textContent = "Ошибка: " + err.message;
      }
    },

    async reloadSelectedLogs() {
      if (this.selectedLogsCid) await this.viewLogs(this.selectedLogsCid, this.selectedLogsCid);
    },

    async deployTemplate(tplId) {
      const gpuEl = $("dk-tpl-gpu-" + tplId);
      const useGpu = gpuEl ? !!gpuEl.checked : undefined;
      this.switchRightTab("job");
      try {
        await api("/api/docker/deploy_template", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ template_id: tplId, use_gpu: useGpu })
        });
        App.toast("Развёртывание контейнера запущено");
        this.ensurePoll();
        await this.refresh(false);
      } catch (err) {
        App.toast("Ошибка развёртывания: " + err.message);
      }
    },

    async pullImage() {
      const img = ($("dk-pull-input") && $("dk-pull-input").value || "").trim();
      if (!img) {
        App.toast("Укажите имя образа (напр. qdrant/qdrant:latest)");
        return;
      }
      this.switchRightTab("job");
      try {
        await api("/api/docker/pull", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: img })
        });
        App.toast("Загрузка образа запущена");
        this.ensurePoll();
        await this.refresh(false);
      } catch (err) {
        App.toast("Ошибка pull: " + err.message);
      }
    },

    async runCustom() {
      const image = ($("dk-run-image") && $("dk-run-image").value || "").trim();
      if (!image) {
        App.toast("Укажите Docker-образ");
        return;
      }
      const splitLines = (v) => String(v || "").split(/[\n,]+/).map((s) => s.trim()).filter(Boolean);
      this.switchRightTab("job");
      try {
        await api("/api/docker/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            image,
            name: ($("dk-run-name") && $("dk-run-name").value || "").trim(),
            ports: splitLines($("dk-run-ports") && $("dk-run-ports").value),
            env: splitLines($("dk-run-env") && $("dk-run-env").value),
            volumes: splitLines($("dk-run-vols") && $("dk-run-vols").value),
            gpu: !!($("dk-run-gpu") && $("dk-run-gpu").checked)
          })
        });
        App.toast("Запуск контейнера начат");
        this.ensurePoll();
        await this.refresh(false);
      } catch (err) {
        App.toast("Ошибка запуска: " + err.message);
      }
    }
  };

  window.MediaUI = MediaUI;
  window.DockerUI = DockerUI;
})();
