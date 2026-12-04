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

  const CAP_FIELDS = [
    ["read_workspace", "cap-read-ws"],
    ["write_workspace", "cap-write-ws"],
    ["read_full_pc", "cap-read-pc"],
    ["write_full_pc", "cap-write-pc"],
    ["run_shell", "cap-run-shell"],
    ["shell_require_confirm", "cap-shell-confirm"],
    ["allow_dangerous_shell", "cap-shell-danger"],
    ["allow_launch_apps", "cap-launch-apps"],
    ["allow_web_search", "cap-web"],
    ["allow_mcp", "cap-mcp"],
    ["allow_subagents", "cap-subagents"],
    ["allow_artifacts", "cap-artifacts"],
    ["allow_media_tools", "cap-media"]
  ];

  const CAP_BADGES = [
    ["read_workspace", "Чтение проекта"],
    ["write_workspace", "Правка проекта"],
    ["read_full_pc", "Весь ПК (чтение)"],
    ["write_full_pc", "Весь ПК (запись)"],
    ["run_shell", "Терминал"],
    ["allow_launch_apps", "Запуск программ"],
    ["allow_dangerous_shell", "Без чёрного списка"],
    ["allow_web_search", "Веб-поиск"],
    ["allow_mcp", "MCP"],
    ["allow_subagents", "Субагенты"],
    ["allow_media_tools", "Медиа-ИИ"]
  ];

  let policyData = null;
  let modelsData = null;
  let editScope = "default";
  let draftPolicy = null;

  const AccessUI = {
    async init() {
      await this.refreshActiveBadge();
    },

    async refreshActiveBadge() {
      try {
        const prov = ($("provider-select") && $("provider-select").value) || "";
        const mod = ($("model-select") && $("model-select").value) || "";
        const data = await api(`/api/access/policy?provider=${encodeURIComponent(prov)}&model=${encodeURIComponent(mod)}`);
        policyData = data;
        this.renderTopbarPill(data.active);
      } catch (_err) {
        return;
      }
    },

    renderTopbarPill(active) {
      const pill = $("top-access-pill");
      const navBadge = $("nav-access-badge");
      if (!active) return;
      const riskColors = {
        safe: { border: "rgba(52,211,153,0.45)", color: "#34D399" },
        medium: { border: "rgba(56,189,248,0.45)", color: "#38BDF8" },
        elevated: { border: "rgba(245,158,11,0.5)", color: "#FBBF24" },
        high: { border: "rgba(244,63,94,0.6)", color: "#FB7185" }
      };
      const st = riskColors[active.risk] || riskColors.medium;
      if (pill) {
        pill.textContent = `${active.icon || "🔐"} Права: ${active.short || active.title}`;
        pill.style.borderColor = st.border;
        pill.style.color = st.color;
        pill.title = `Уровень прав активной модели (${active.source === "model" ? "индивидуальное правило" : "по умолчанию"}): ${active.title}. Нажмите для настройки.`;
      }
      if (navBadge) {
        navBadge.textContent = active.short || "ПК";
      }
    },

    openForActiveModel() {
      const prov = ($("provider-select") && $("provider-select").value) || "ollama";
      const mod = ($("model-select") && $("model-select").value) || "";
      App.navigate("settings-access");
      setTimeout(async () => {
        await this.refresh();
        if (mod) {
          this.setScope("model", prov, mod);
        }
      }, 60);
    },

    async refresh() {
      try {
        const prov = ($("provider-select") && $("provider-select").value) || "";
        const mod = ($("model-select") && $("model-select").value) || "";
        const [pData, mData] = await Promise.all([
          api(`/api/access/policy?provider=${encodeURIComponent(prov)}&model=${encodeURIComponent(mod)}`),
          api("/api/models")
        ]);
        policyData = pData;
        modelsData = mData;
        this.renderTopbarPill(pData.active);
        this.populateModelSelect();
        this.loadDraftForCurrentScope();
        this.renderPresets();
        this.syncCheckboxesFromDraft();
        this.renderSummaryPane();
      } catch (err) {
        App.toast("Ошибка загрузки прав доступа: " + err.message);
      }
    },

    setScope(scope, prov = null, mod = null) {
      editScope = scope === "model" ? "model" : "default";
      if ($("acc-scope-default")) $("acc-scope-default").classList.toggle("active", editScope === "default");
      if ($("acc-scope-model")) $("acc-scope-model").classList.toggle("active", editScope === "model");
      if ($("acc-model-picker")) $("acc-model-picker").classList.toggle("hidden", editScope !== "model");
      if ($("acc-reset-model-btn")) $("acc-reset-model-btn").classList.toggle("hidden", editScope !== "model");

      if (editScope === "model") {
        if (prov && $("acc-provider-select")) $("acc-provider-select").value = prov;
        this.populateModelSelect(mod);
      }
      this.loadDraftForCurrentScope();
      this.renderPresets();
      this.syncCheckboxesFromDraft();
    },

    useCurrentHeaderModel() {
      const prov = ($("provider-select") && $("provider-select").value) || "ollama";
      const mod = ($("model-select") && $("model-select").value) || "";
      this.setScope("model", prov, mod);
    },

    populateModelSelect(preferredModel = null) {
      if (!modelsData || !$("acc-provider-select") || !$("acc-model-select")) return;
      const prov = $("acc-provider-select").value || "ollama";
      const list = modelsData[prov] || [];
      const sel = $("acc-model-select");
      const prev = preferredModel || sel.value;
      sel.innerHTML = list.length
        ? list.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("")
        : '<option value="">(нет моделей)</option>';
      if (prev && list.includes(prev)) {
        sel.value = prev;
      } else if (prev && preferredModel) {
        const opt = document.createElement("option");
        opt.value = prev;
        opt.textContent = prev;
        sel.appendChild(opt);
        sel.value = prev;
      }
    },

    onModelSelectionChange() {
      this.loadDraftForCurrentScope();
      this.renderPresets();
      this.syncCheckboxesFromDraft();
    },

    currentKey() {
      const prov = ($("acc-provider-select") && $("acc-provider-select").value) || "ollama";
      const mod = ($("acc-model-select") && $("acc-model-select").value) || "";
      return `${prov.toLowerCase()}:${mod}`;
    },

    loadDraftForCurrentScope() {
      if (!policyData) return;
      if (editScope === "model") {
        const key = this.currentKey();
        const override = policyData.models && policyData.models[key];
        draftPolicy = { ...(override || policyData.default) };
        const hint = $("acc-model-rule-hint");
        if (hint) {
          hint.textContent = override
            ? `Для «${key}» действует индивидуальное правило (${override.title}).`
            : `Для «${key}» сейчас наследуются общие права по умолчанию (${policyData.default.title}). Выберите уровень и нажмите «Сохранить».`;
        }
      } else {
        draftPolicy = { ...policyData.default };
      }
    },

    renderPresets() {
      const box = $("acc-presets-grid");
      if (!box || !policyData) return;
      const presets = policyData.presets || [];
      const curLvl = (draftPolicy && draftPolicy.level) || "workspace_safe";
      box.innerHTML = presets.map((p) => {
        const sel = p.id === curLvl ? "selected" : "";
        const riskCls = p.risk === "high" ? "heavy" : (p.risk === "elevated" ? "moe" : "ideal");
        return `
          <button type="button" class="access-preset-card ${sel} risk-${esc(p.risk)}" onclick="AccessUI.selectPreset('${esc(p.id)}')">
            <div class="row-between" style="width:100%; gap:6px;">
              <strong style="font-size:12.5px;">${esc(p.icon)} ${esc(p.title)}</strong>
              <span class="fit-pill ${riskCls} font-code">${esc(p.risk_label)}</span>
            </div>
            <div class="muted" style="font-size:11.5px; line-height:1.35;">${esc(p.desc)}</div>
          </button>
        `;
      }).join("");
    },

    selectPreset(presetId) {
      if (!policyData) return;
      const preset = (policyData.presets || []).find((p) => p.id === presetId);
      if (!preset) return;
      draftPolicy = { level: preset.id, ...preset.caps };
      this.renderPresets();
      this.syncCheckboxesFromDraft();
    },

    syncCheckboxesFromDraft() {
      if (!draftPolicy) return;
      CAP_FIELDS.forEach(([key, elId]) => {
        const el = $(elId);
        if (el) el.checked = !!draftPolicy[key];
      });
      const warn = $("acc-full-pc-warning");
      if (warn) {
        const dangerous = !!(draftPolicy.write_full_pc || draftPolicy.allow_dangerous_shell || draftPolicy.allow_launch_apps);
        warn.classList.toggle("hidden", !dangerous);
      }
    },

    onCapToggle() {
      if (!draftPolicy) draftPolicy = {};
      CAP_FIELDS.forEach(([key, elId]) => {
        const el = $(elId);
        if (el) draftPolicy[key] = !!el.checked;
      });
      if (draftPolicy.read_full_pc) {
        draftPolicy.read_workspace = true;
        if ($("cap-read-ws")) $("cap-read-ws").checked = true;
      }
      if (draftPolicy.write_full_pc) {
        draftPolicy.write_workspace = true;
        draftPolicy.read_workspace = true;
        if ($("cap-write-ws")) $("cap-write-ws").checked = true;
        if ($("cap-read-ws")) $("cap-read-ws").checked = true;
      }
      draftPolicy.level = this.detectMatchingPreset(draftPolicy);
      this.renderPresets();
      this.syncCheckboxesFromDraft();
    },

    detectMatchingPreset(pol) {
      if (!policyData) return "custom";
      for (const p of (policyData.presets || [])) {
        const ok = CAP_FIELDS.every(([k]) => Boolean(pol[k]) === Boolean(p.caps[k]));
        if (ok) return p.id;
      }
      return "custom";
    },

    async savePolicy() {
      if (!draftPolicy) return;
      const body = {
        scope: editScope,
        policy: { ...draftPolicy }
      };
      if (editScope === "model") {
        body.provider = $("acc-provider-select").value;
        body.model = $("acc-model-select").value;
        if (!body.model) {
          App.toast("Выберите конкретную модель");
          return;
        }
      }
      try {
        await api("/api/access/policy", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body)
        });
        App.toast(editScope === "model" ? `Права модели ${body.model} сохранены` : "Права по умолчанию сохранены");
        await this.refresh();
      } catch (err) {
        App.toast("Ошибка сохранения прав: " + err.message);
      }
    },

    async resetCurrentModelOverride() {
      const prov = $("acc-provider-select").value;
      const mod = $("acc-model-select").value;
      if (!mod) return;
      await this.deleteModelOverride(prov, mod);
    },

    async deleteModelOverride(provider, model) {
      try {
        await api(`/api/access/policy/model?provider=${encodeURIComponent(provider)}&model=${encodeURIComponent(model)}`, {
          method: "DELETE"
        });
        App.toast(`Модель ${model} возвращена к правам по умолчанию`);
        await this.refresh();
      } catch (err) {
        App.toast("Ошибка сброса: " + err.message);
      }
    },

    async lockCloudModelsToChatOnly() {
      if (!modelsData) return;
      const cloudProvs = ["gemini", "openai", "openrouter", "anthropic"];
      let count = 0;
      for (const prov of cloudProvs) {
        const list = modelsData[prov] || [];
        for (const mod of list) {
          if (!mod) continue;
          await api("/api/access/policy", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ scope: "model", provider: prov, model: mod, policy: { level: "chat_only" } })
          });
          count++;
        }
      }
      App.toast(count ? `Облачные модели (${count}) переведены в режим «Только чат»` : "Нет настроенных облачных моделей");
      await this.refresh();
    },

    formatCapChips(pol) {
      const chips = CAP_BADGES.filter(([k]) => pol[k]).map(([, lbl]) => `<span class="bake-chip">${esc(lbl)}</span>`);
      if (!chips.length) return '<span class="bake-chip">Только текст · без доступа к ПК</span>';
      if (pol.run_shell && pol.shell_require_confirm) chips.push('<span class="bake-chip">Подтверждение команд</span>');
      return chips.join("");
    },

    renderSummaryPane() {
      if (!policyData) return;
      const def = policyData.default;
      const defBox = $("acc-default-summary");
      if (defBox && def) {
        const riskCls = def.risk === "high" ? "heavy" : (def.risk === "elevated" ? "moe" : "ideal");
        defBox.innerHTML = `
          <div class="row-between wrap">
            <strong style="font-size:13px;">${esc(def.icon)} ${esc(def.title)}</strong>
            <span class="fit-pill ${riskCls} font-code">ПО УМОЛЧАНИЮ</span>
          </div>
          <div class="bake-chip-row font-code" style="margin-top:4px;">${this.formatCapChips(def)}</div>
        `;
      }

      const listBox = $("acc-overrides-list");
      if (!listBox) return;
      const entries = Object.entries(policyData.models || {});
      if (!entries.length) {
        listBox.innerHTML = '<div class="muted" style="font-size:12px; padding:8px;">Индивидуальных правил пока нет — все модели используют уровень по умолчанию. Переключитесь на «Конкретная модель» слева, чтобы задать отдельные права.</div>';
        return;
      }
      listBox.innerHTML = entries.map(([key, pol]) => {
        const idx = key.indexOf(":");
        const prov = idx > 0 ? key.slice(0, idx) : "ollama";
        const mod = idx > 0 ? key.slice(idx + 1) : key;
        const riskCls = pol.risk === "high" ? "heavy" : (pol.risk === "elevated" ? "moe" : "ideal");
        return `
          <div class="profile-card">
            <div class="row-between wrap">
              <div style="min-width:0;">
                <div class="font-code" style="font-size:12.5px; font-weight:700;">${esc(mod)}</div>
                <div class="muted font-code" style="font-size:10.5px;">провайдер: ${esc(prov)}</div>
              </div>
              <span class="fit-pill ${riskCls} font-code">${esc(pol.icon)} ${esc(pol.title)}</span>
            </div>
            <div class="bake-chip-row font-code">${this.formatCapChips(pol)}</div>
            <div class="row">
              <button class="btn btn-sm" onclick="AccessUI.setScope('model', '${esc(prov)}', '${esc(mod)}')">⚙ Изменить</button>
              <button class="btn btn-sm btn-danger" onclick="AccessUI.deleteModelOverride('${esc(prov)}', '${esc(mod)}')">✕ Сбросить к общим</button>
            </div>
          </div>
        `;
      }).join("");
    }
  };

  window.AccessUI = AccessUI;
})();
