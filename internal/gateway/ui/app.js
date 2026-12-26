(() => {
  "use strict";

  const state = {
    token: sessionStorage.getItem("g4_panel_token") || "",
    actor: "",
    method: "",
    tab: "overview",
    range: "24h",
    chartMetric: "requests",
    ovInstance: "",
    ovKey: "",
    instances: [],
    keys: [],
    overview: null,
    logs: [],
  };

  const reqCtrl = {
    overview: { controller: null, seq: 0 },
    logs: { controller: null, seq: 0 },
  };

  function isAbortError(err) {
    return Boolean(err && (err.name === "AbortError" || (err.cause && err.cause.name === "AbortError")));
  }

  function abortPendingQueries() {
    for (const slot of Object.values(reqCtrl)) {
      if (slot.controller) {
        slot.controller.abort();
        slot.controller = null;
      }
      slot.seq++;
    }
  }

  function formatKeyFallbackLabel(keyId) {
    if (keyId && keyId.startsWith("master:")) {
      return `主密钥 (${keyId.slice("master:".length)})`;
    }
    return keyId || "";
  }

  function ensureSelectOption(selectEl, value, label) {
    if (!selectEl || !value) return;
    const exists = Array.from(selectEl.options).some((opt) => opt.value === value);
    if (!exists) {
      const opt = document.createElement("option");
      opt.value = value;
      opt.textContent = label || formatKeyFallbackLabel(value);
      selectEl.appendChild(opt);
    }
  }

  const $ = (id) => document.getElementById(id);

  function esc(v) {
    return String(v == null ? "" : v)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtNum(n) {
    const v = Number(n || 0);
    if (v >= 1e9) return (v / 1e9).toFixed(2) + "B";
    if (v >= 1e6) return (v / 1e6).toFixed(2) + "M";
    if (v >= 1e3) return (v / 1e3).toFixed(1) + "K";
    return String(v);
  }

  function fmtExact(n) {
    return Number(n || 0).toLocaleString("zh-CN");
  }

  function fmtLatency(ms) {
    const v = Number(ms || 0);
    if (v >= 1000) return (v / 1000).toFixed(2) + "s";
    return v + "ms";
  }

  function fmtTime(iso) {
    if (!iso) return "-";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "-";
    return d.toLocaleString("zh-CN", {
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    });
  }

  function toast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.add("hidden"), 2600);
  }

  async function api(path, opts = {}) {
    const headers = Object.assign({ "X-Panel-CSRF": "1" }, opts.headers || {});
    if (state.token) {
      headers["X-Panel-Token"] = state.token;
    }
    if (opts.body && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    const res = await fetch("/panel/api/" + path, Object.assign({}, opts, {
      headers,
      credentials: "same-origin",
    }));
    const data = await res.json().catch(() => ({ ok: false, error: "HTTP " + res.status }));
    if (res.status === 401 && !opts.noRedirectAuth) {
      state.token = "";
      sessionStorage.removeItem("g4_panel_token");
      showAuth();
      throw new Error(data.error || "未登录或会话已过期");
    }
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || "请求失败 (" + res.status + ")");
    }
    return data;
  }

  function showAuth(errMsg) {
    abortPendingQueries();
    $("app-view").classList.add("hidden");
    $("auth-view").classList.remove("hidden");
    const errEl = $("auth-error");
    if (errMsg) {
      errEl.textContent = errMsg;
      errEl.classList.remove("hidden");
    } else {
      errEl.classList.add("hidden");
    }
  }

  function showApp() {
    $("auth-view").classList.add("hidden");
    $("app-view").classList.remove("hidden");
    $("actor-label").textContent = state.actor || "已登录";
    if (state.method === "tg") {
      $("btn-logout").classList.add("hidden");
    } else {
      $("btn-logout").classList.remove("hidden");
    }
  }

  function applyTelegramTheme() {
    const tg = window.Telegram && window.Telegram.WebApp;
    if (!tg || !tg.initData) return;
    try {
      tg.ready();
      tg.expand();
      const tp = tg.themeParams || {};
      const root = document.documentElement.style;
      if (tp.bg_color) root.setProperty("--bg", tp.bg_color);
      if (tp.secondary_bg_color) root.setProperty("--surface", tp.secondary_bg_color);
      if (tp.text_color) root.setProperty("--text", tp.text_color);
      if (tp.hint_color) root.setProperty("--muted", tp.hint_color);
      if (tp.button_color) {
        root.setProperty("--accent", tp.button_color);
        root.setProperty("--accent-strong", tp.button_color);
      }
    } catch (_) {}
  }

  async function initAuth() {
    applyTelegramTheme();
    // 1. Check existing session (cookie or sessionStorage token)
    try {
      const me = await api("auth/me", { noRedirectAuth: true });
      if (me.authenticated) {
        state.actor = me.actor;
        state.method = me.method;
        showApp();
        await loadAll();
        return;
      }
    } catch (_) {}

    // 2. Auto-login when opened inside Telegram Mini App
    const tg = window.Telegram && window.Telegram.WebApp;
    if (tg && tg.initData) {
      try {
        const res = await api("auth/tg", {
          method: "POST",
          body: JSON.stringify({ init_data: tg.initData }),
          noRedirectAuth: true,
        });
        state.token = res.token || "";
        if (state.token) sessionStorage.setItem("g4_panel_token", state.token);
        state.actor = res.actor;
        state.method = "tg";
        showApp();
        await loadAll();
        return;
      } catch (e) {
        showAuth("Telegram 自动鉴权失败：" + e.message);
        return;
      }
    }

    showAuth();
  }

  async function loadAll() {
    await Promise.all([loadInstances(), loadKeys()]);
    populateFilters();
    if (state.tab === "overview") await loadOverview();
    if (state.tab === "logs") await loadLogs();
  }

  async function loadInstances() {
    const res = await api("instances");
    state.instances = res.instances || [];
  }

  async function loadKeys() {
    const res = await api("keys");
    state.keys = res.keys || [];
    renderKeysTable();
  }

  function populateFilters() {
    const instOpts = ['<option value="">全部实例</option>']
      .concat(state.instances.map((i) => `<option value="${esc(i.name)}">${esc(i.name)}${i.online ? " (在线)" : ""}</option>`))
      .join("");
    $("ov-instance").innerHTML = instOpts;
    $("ov-instance").value = state.ovInstance;
    const prevLogInst = $("log-instance").value;
    $("log-instance").innerHTML = instOpts;
    $("log-instance").value = prevLogInst;

    const prevLogKey = $("log-key").value;
    const seenKeyIDs = new Set();
    const keyOptsArr = ['<option value="">全部 Key</option>'];
    for (const k of state.keys) {
      seenKeyIDs.add(k.id);
      keyOptsArr.push(`<option value="${esc(k.id)}">${esc(k.name)} (${esc(k.prefix)})</option>`);
    }
    for (const inst of state.instances) {
      const mid = "master:" + inst.name;
      if (!seenKeyIDs.has(mid)) {
        seenKeyIDs.add(mid);
        keyOptsArr.push(`<option value="${esc(mid)}">${esc(formatKeyFallbackLabel(mid))}</option>`);
      }
    }
    if (state.overview && Array.isArray(state.overview.by_key)) {
      for (const row of state.overview.by_key) {
        if (row.name && !seenKeyIDs.has(row.name)) {
          seenKeyIDs.add(row.name);
          keyOptsArr.push(`<option value="${esc(row.name)}">${esc(row.label || formatKeyFallbackLabel(row.name))}</option>`);
        }
      }
    }
    const keyOpts = keyOptsArr.join("");
    const ovKeyEl = $("ov-key");
    ovKeyEl.innerHTML = keyOpts;
    if (state.ovKey) ensureSelectOption(ovKeyEl, state.ovKey);
    ovKeyEl.value = state.ovKey;

    const logKeyEl = $("log-key");
    logKeyEl.innerHTML = keyOpts;
    if (prevLogKey) ensureSelectOption(logKeyEl, prevLogKey);
    logKeyEl.value = prevLogKey;

    const instBox = $("kf-instances");
    const list = state.instances.length ? state.instances : [{ name: "main" }];
    const prevChecked = new Set(Array.from(instBox.querySelectorAll('input[type="checkbox"]:checked')).map((c) => c.value));
    instBox.innerHTML = list.map((i) => `<label><input type="checkbox" value="${esc(i.name)}" /> ${esc(i.name)}${i.online ? " (在线)" : ""}</label>`).join("");
    instBox.querySelectorAll('input[type="checkbox"]').forEach((cb) => {
      if (prevChecked.has(cb.value)) cb.checked = true;
    });
  }

  async function loadOverview() {
    if (reqCtrl.overview.controller) {
      reqCtrl.overview.controller.abort();
    }
    const controller = new AbortController();
    const seq = ++reqCtrl.overview.seq;
    reqCtrl.overview.controller = controller;

    const q = new URLSearchParams({ range: state.range });
    if (state.ovInstance) q.set("instance", state.ovInstance);
    if (state.ovKey) q.set("key_id", state.ovKey);
    try {
      const res = await api("overview?" + q.toString(), { signal: controller.signal });
      if (seq !== reqCtrl.overview.seq) return;
      state.overview = res.overview;
      renderOverview();
    } catch (err) {
      if (isAbortError(err) || seq !== reqCtrl.overview.seq) return;
      throw err;
    } finally {
      if (reqCtrl.overview.controller === controller) {
        reqCtrl.overview.controller = null;
      }
    }
  }

  function renderOverview() {
    const ov = state.overview;
    if (!ov) return;
    const t = ov.totals || {};

    $("kpi-grid").innerHTML = [
      kpiCard("总调用次数", fmtNum(t.requests), `失败 ${fmtExact(t.errors)}`),
      kpiCard("成功率", (t.requests ? t.success_rate.toFixed(1) : "100.0") + "%", `平均耗时 ${fmtLatency(t.avg_latency_ms)}`),
      kpiCard("总 Tokens", fmtNum(t.total_tokens), `入 ${fmtNum(t.prompt_tokens)} · 出 ${fmtNum(t.completion_tokens)} · 缓存 ${fmtNum(t.cached_tokens)}`),
      kpiCard("媒体生成数", fmtExact(t.media_count), "图片 / 视频 / 音频"),
      kpiCard("活跃 Key", `${t.active_keys || 0} / ${t.total_keys || 0}`, "启用且未过期"),
    ].join("");

    renderTrendChart(ov.series || []);
    renderAggTable("tbl-models", ov.by_model || [], "模型", true);
    renderKeyStatsTable(ov.by_key || []);
    renderAggTable("tbl-instances", ov.by_instance || [], "实例", false);
    renderAggTable("tbl-categories", ov.by_category || [], "类别", false);

    // Ensure any master:* or historical key IDs seen in overview are selectable in filter dropdowns.
    const ovKeyEl = $("ov-key");
    const logKeyEl = $("log-key");
    for (const row of (ov.by_key || [])) {
      if (row && row.name) {
        ensureSelectOption(ovKeyEl, row.name, row.label || formatKeyFallbackLabel(row.name));
        ensureSelectOption(logKeyEl, row.name, row.label || formatKeyFallbackLabel(row.name));
      }
    }
  }

  function kpiCard(label, value, sub) {
    return `<div class="kpi-card"><div class="kpi-label">${esc(label)}</div><div class="kpi-value">${esc(value)}</div><div class="kpi-sub">${esc(sub)}</div></div>`;
  }

  function renderTrendChart(series) {
    const box = $("trend-chart");
    if (!series.length) {
      box.innerHTML = '<div class="chart-empty">当前时间窗口暂无调用记录</div>';
      return;
    }
    const metric = state.chartMetric;
    const values = series.map((b) => (metric === "tokens" ? Number(b.total_tokens || 0) : Number(b.requests || 0)));
    const maxVal = Math.max(1, ...values);
    const W = 760;
    const H = 170;
    const padL = 44;
    const padR = 12;
    const padT = 16;
    const padB = 26;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const step = plotW / series.length;
    const barW = Math.max(4, Math.min(26, step * 0.65));

    let bars = "";
    let labels = "";
    const labelStride = Math.max(1, Math.ceil(series.length / 8));
    series.forEach((b, idx) => {
      const val = values[idx];
      const h = Math.max(val > 0 ? 2 : 0, (val / maxVal) * plotH);
      const x = padL + idx * step + (step - barW) / 2;
      const y = padT + plotH - h;
      const title = `${b.label} | 请求: ${fmtExact(b.requests)} (失败 ${b.errors}) | Tokens: ${fmtExact(b.total_tokens)} | 媒体: ${b.media_count}`;
      bars += `<g><rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="var(--accent)"><title>${esc(title)}</title></rect>`;
      if (metric === "requests" && b.errors > 0 && b.requests > 0) {
        const eh = Math.max(2, (b.errors / maxVal) * plotH);
        const ey = padT + plotH - eh;
        bars += `<rect x="${x.toFixed(1)}" y="${ey.toFixed(1)}" width="${barW.toFixed(1)}" height="${eh.toFixed(1)}" rx="2" fill="var(--danger)"><title>${esc(title)}</title></rect>`;
      }
      bars += "</g>";
      if (idx % labelStride === 0 || idx === series.length - 1) {
        const lx = padL + idx * step + step / 2;
        labels += `<text x="${lx.toFixed(1)}" y="${H - 7}" text-anchor="middle" fill="var(--muted)" font-size="10">${esc(b.label)}</text>`;
      }
    });

    const grid = [0, 0.5, 1].map((r) => {
      const gy = padT + plotH * (1 - r);
      const gv = fmtNum(Math.round(maxVal * r));
      return `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="var(--border)" stroke-dasharray="3,3" />
        <text x="${padL - 6}" y="${(gy + 3).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-size="10">${esc(gv)}</text>`;
    }).join("");

    box.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${grid}${bars}${labels}</svg>`;
  }

  function renderAggTable(elId, rows, colTitle, showCat) {
    const tbl = $(elId);
    const head = `<thead><tr><th>${esc(colTitle)}</th>${showCat ? "<th>类型</th>" : ""}<th class="num">调用</th><th class="num">失败</th><th class="num">Tokens</th><th class="num">媒体</th><th class="num">均耗时</th></tr></thead>`;
    if (!rows.length) {
      tbl.innerHTML = head + `<tbody><tr><td colspan="${showCat ? 7 : 6}" class="empty-cell">暂无数据</td></tr></tbody>`;
      return;
    }
    const body = rows.map((r) => `<tr>
      <td class="mono">${esc(r.name)}</td>
      ${showCat ? `<td><span class="badge badge-info">${esc(r.category || "-")}</span></td>` : ""}
      <td class="num">${fmtExact(r.requests)}</td>
      <td class="num">${r.errors ? `<span class="badge badge-danger">${fmtExact(r.errors)}</span>` : "0"}</td>
      <td class="num" title="入 ${fmtExact(r.prompt_tokens)} / 出 ${fmtExact(r.completion_tokens)} / 缓存 ${fmtExact(r.cached_tokens)}">${fmtNum(r.total_tokens)}</td>
      <td class="num">${fmtExact(r.media_count)}</td>
      <td class="num">${fmtLatency(r.avg_latency_ms)}</td>
    </tr>`).join("");
    tbl.innerHTML = head + `<tbody>${body}</tbody>`;
  }

  function renderKeyStatsTable(rows) {
    const tbl = $("tbl-key-stats");
    const head = `<thead><tr><th>Key</th><th class="num">调用</th><th class="num">Tokens</th><th class="num">媒体</th><th>操作</th></tr></thead>`;
    if (!rows.length) {
      tbl.innerHTML = head + `<tbody><tr><td colspan="5" class="empty-cell">暂无数据</td></tr></tbody>`;
      return;
    }
    const body = rows.map((r) => `<tr>
      <td>${esc(r.label || r.name)}</td>
      <td class="num">${fmtExact(r.requests)}</td>
      <td class="num">${fmtNum(r.total_tokens)}</td>
      <td class="num">${fmtExact(r.media_count)}</td>
      <td><button class="btn btn-ghost btn-sm" data-drill-key="${esc(r.name)}" data-drill-label="${esc(r.label || r.name)}" type="button">看明细</button></td>
    </tr>`).join("");
    tbl.innerHTML = head + `<tbody>${body}</tbody>`;
  }

  function renderKeysTable() {
    const tbl = $("tbl-keys");
    const head = `<thead><tr><th>名称 / 密钥前缀</th><th>状态</th><th>绑定实例</th><th>权限限制</th><th class="num">总调用</th><th class="num">总 Tokens</th><th>最近使用</th><th>操作</th></tr></thead>`;
    if (!state.keys.length) {
      tbl.innerHTML = head + `<tbody><tr><td colspan="8" class="empty-cell">暂无虚拟 Key，点击右上角「+ 新建 Key」创建</td></tr></tbody>`;
      return;
    }
    const body = state.keys.map((k) => {
      let statusBadge = '<span class="badge badge-ok">启用</span>';
      if (!k.enabled) statusBadge = '<span class="badge badge-muted">已禁用</span>';
      else if (k.expired) statusBadge = '<span class="badge badge-danger">已过期</span>';
      const caps = (k.allowed_capabilities || []).length ? k.allowed_capabilities.join(",") : "全部能力";
      const models = (k.allowed_models || []).length ? k.allowed_models.join(",") : "全部模型";
      const st = k.stats || {};
      return `<tr>
        <td><div><strong>${esc(k.name)}</strong></div><div class="mono muted">${esc(k.prefix)}</div></td>
        <td>${statusBadge}${k.expires_at ? `<div class="muted">${esc(fmtTime(k.expires_at))} 止</div>` : ""}</td>
        <td><span class="badge badge-info">${esc((k.instances && k.instances.length) ? k.instances.join(", ") : "全部实例")}</span></td>
        <td><div class="muted">${esc(caps)}</div><div class="mono muted">${esc(models)}</div></td>
        <td class="num">${fmtExact(st.requests)}</td>
        <td class="num">${fmtNum(st.total_tokens)}</td>
        <td class="muted">${esc(fmtTime(k.last_used_at))}</td>
        <td>
          <div class="actions-cell">
            <button class="btn btn-ghost btn-sm" data-key-usage="${esc(k.id)}" type="button">用量</button>
            <button class="btn btn-ghost btn-sm" data-key-toggle="${esc(k.id)}" data-enabled="${k.enabled ? "1" : "0"}" type="button">${k.enabled ? "禁用" : "启用"}</button>
            <button class="btn btn-ghost btn-sm" data-key-edit="${esc(k.id)}" type="button">编辑</button>
            <button class="btn btn-danger btn-sm" data-key-del="${esc(k.id)}" type="button">删除</button>
          </div>
        </td>
      </tr>`;
    }).join("");
    tbl.innerHTML = head + `<tbody>${body}</tbody>`;
  }

  async function loadLogs() {
    if (reqCtrl.logs.controller) {
      reqCtrl.logs.controller.abort();
    }
    const controller = new AbortController();
    const seq = ++reqCtrl.logs.seq;
    reqCtrl.logs.controller = controller;

    const q = new URLSearchParams({ limit: "150" });
    if ($("log-key").value) q.set("key_id", $("log-key").value);
    if ($("log-instance").value) q.set("instance", $("log-instance").value);
    if ($("log-category").value) q.set("category", $("log-category").value);
    if ($("log-status").value) q.set("status", $("log-status").value);
    if ($("log-model").value.trim()) q.set("model", $("log-model").value.trim());
    try {
      const res = await api("logs?" + q.toString(), { signal: controller.signal });
      if (seq !== reqCtrl.logs.seq) return;
      state.logs = res.logs || [];
      renderLogsTable();
    } catch (err) {
      if (isAbortError(err) || seq !== reqCtrl.logs.seq) return;
      throw err;
    } finally {
      if (reqCtrl.logs.controller === controller) {
        reqCtrl.logs.controller = null;
      }
    }
  }

  function renderLogsTable() {
    const tbl = $("tbl-logs");
    const head = `<thead><tr><th>时间</th><th>Key</th><th>实例</th><th>类别</th><th>模型</th><th>接口</th><th>状态</th><th class="num">耗时</th><th class="num">Tokens</th><th>备注/错误</th></tr></thead>`;
    if (!state.logs.length) {
      tbl.innerHTML = head + `<tbody><tr><td colspan="10" class="empty-cell">暂无匹配的调用记录</td></tr></tbody>`;
      return;
    }
    const body = state.logs.map((ev) => {
      const ok = ev.status >= 200 && ev.status < 400;
      const stBadge = ok ? `<span class="badge badge-ok">${ev.status}</span>` : `<span class="badge badge-danger">${ev.status}</span>`;
      const tokText = ev.usage_known ? `${fmtNum(ev.total_tokens)} (${fmtNum(ev.prompt_tokens)}/${fmtNum(ev.completion_tokens)})` : (ev.media_count ? `媒体×${ev.media_count}` : "-");
      return `<tr>
        <td class="muted">${esc(fmtTime(ev.ts))}</td>
        <td>${esc(ev.key_name || ev.key_id)}</td>
        <td><span class="badge badge-info">${esc(ev.instance || "main")}</span></td>
        <td>${esc(ev.category)}</td>
        <td class="mono">${esc(ev.model || "-")}</td>
        <td class="mono muted">${esc(ev.method)} ${esc(ev.path)}</td>
        <td>${stBadge}</td>
        <td class="num">${fmtLatency(ev.duration_ms)}</td>
        <td class="num mono">${esc(tokText)}</td>
        <td class="muted">${esc(ev.error || (ev.stream ? "SSE" : ""))}</td>
      </tr>`;
    }).join("");
    tbl.innerHTML = head + `<tbody>${body}</tbody>`;
  }

  // Modal helpers
  function openKeyModal(existing) {
    $("modal-error").classList.add("hidden");
    $("kf-id").value = existing ? existing.id : "";
    $("modal-title").textContent = existing ? "编辑 API Key" : "新建 API Key";
    $("kf-name").value = existing ? existing.name : "";
    const selectedInstances = new Set(existing ? (existing.instances || []) : []);
    $("kf-instances").querySelectorAll('input[type="checkbox"]').forEach((cb) => {
      cb.checked = selectedInstances.has(cb.value);
    });
    $("kf-models").value = existing ? (existing.allowed_models || []).join(", ") : "";
    $("kf-note").value = existing ? (existing.note || "") : "";
    if (existing && existing.expires_at) {
      const d = new Date(existing.expires_at);
      const local = new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
      $("kf-expires").value = local;
    } else {
      $("kf-expires").value = "";
    }
    const selectedCaps = new Set(existing ? (existing.allowed_capabilities || []) : []);
    $("kf-caps").querySelectorAll('input[type="checkbox"]').forEach((cb) => {
      cb.checked = selectedCaps.has(cb.value);
    });
    $("key-modal").classList.remove("hidden");
  }

  function closeKeyModal() {
    $("key-modal").classList.add("hidden");
  }

  function switchTab(tabName) {
    state.tab = tabName;
    document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("hidden", p.id !== "tab-" + tabName));
    if (tabName === "overview") loadOverview().catch((e) => toast(e.message));
    if (tabName === "keys") loadKeys().catch((e) => toast(e.message));
    if (tabName === "logs") loadLogs().catch((e) => toast(e.message));
  }

  // Event bindings
  $("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const key = $("admin-key-input").value.trim();
    if (!key) return;
    try {
      const res = await api("auth/login", {
        method: "POST",
        body: JSON.stringify({ key }),
        noRedirectAuth: true,
      });
      state.token = res.token || "";
      if (state.token) sessionStorage.setItem("g4_panel_token", state.token);
      state.actor = res.actor;
      state.method = "web";
      $("admin-key-input").value = "";
      showApp();
      await loadAll();
    } catch (err) {
      showAuth(err.message);
    }
  });

  $("btn-logout").addEventListener("click", async () => {
    try { await api("auth/logout", { method: "POST" }); } catch (_) {}
    state.token = "";
    sessionStorage.removeItem("g4_panel_token");
    showAuth();
  });

  $("btn-refresh").addEventListener("click", () => {
    loadAll().then(() => toast("已刷新")).catch((e) => toast(e.message));
  });

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  $("range-group").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-range]");
    if (!btn) return;
    state.range = btn.dataset.range;
    $("range-group").querySelectorAll(".seg").forEach((b) => b.classList.toggle("active", b === btn));
    loadOverview().catch((err) => toast(err.message));
  });

  $("chart-metric-group").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-metric]");
    if (!btn) return;
    state.chartMetric = btn.dataset.metric;
    $("chart-metric-group").querySelectorAll(".seg").forEach((b) => b.classList.toggle("active", b === btn));
    if (state.overview) renderTrendChart(state.overview.series || []);
  });

  $("ov-instance").addEventListener("change", (e) => {
    state.ovInstance = e.target.value;
    loadOverview().catch((err) => toast(err.message));
  });
  $("ov-key").addEventListener("change", (e) => {
    state.ovKey = e.target.value;
    loadOverview().catch((err) => toast(err.message));
  });

  ["log-key", "log-instance", "log-category", "log-status"].forEach((id) => {
    $(id).addEventListener("change", () => loadLogs().catch((e) => toast(e.message)));
  });
  let modelDebounce;
  $("log-model").addEventListener("input", () => {
    clearTimeout(modelDebounce);
    modelDebounce = setTimeout(() => loadLogs().catch((e) => toast(e.message)), 250);
  });

  $("tbl-key-stats").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-drill-key]");
    if (!btn) return;
    const kid = btn.dataset.drillKey;
    const klabel = btn.dataset.drillLabel || "";
    const logKeyEl = $("log-key");
    ensureSelectOption(logKeyEl, kid, klabel);
    logKeyEl.value = kid;
    switchTab("logs");
  });

  $("tbl-keys").addEventListener("click", async (e) => {
    const usageBtn = e.target.closest("[data-key-usage]");
    if (usageBtn) {
      state.ovKey = usageBtn.dataset.keyUsage;
      $("ov-key").value = state.ovKey;
      switchTab("overview");
      return;
    }
    const toggleBtn = e.target.closest("[data-key-toggle]");
    if (toggleBtn) {
      const id = toggleBtn.dataset.keyToggle;
      const enabled = toggleBtn.dataset.enabled !== "1";
      try {
        await api("keys/" + encodeURIComponent(id), {
          method: "PATCH",
          body: JSON.stringify({ enabled }),
        });
        toast(enabled ? "已启用" : "已禁用");
        await loadKeys();
      } catch (err) { toast(err.message); }
      return;
    }
    const editBtn = e.target.closest("[data-key-edit]");
    if (editBtn) {
      const k = state.keys.find((x) => x.id === editBtn.dataset.keyEdit);
      if (k) openKeyModal(k);
      return;
    }
    const delBtn = e.target.closest("[data-key-del]");
    if (delBtn) {
      const id = delBtn.dataset.keyDel;
      if (!confirm("确定永久删除此 API Key 吗？使用该 Key 的客户端将立即失去访问权限。")) return;
      try {
        await api("keys/" + encodeURIComponent(id), { method: "DELETE" });
        toast("已删除");
        await loadKeys();
        populateFilters();
      } catch (err) { toast(err.message); }
    }
  });

  $("btn-open-create").addEventListener("click", () => openKeyModal(null));
  $("btn-close-modal").addEventListener("click", closeKeyModal);
  $("btn-cancel-modal").addEventListener("click", closeKeyModal);

  $("btn-copy-new-key").addEventListener("click", async () => {
    const val = $("new-key-value").textContent;
    if (!val) return;
    try {
      await navigator.clipboard.writeText(val);
      toast("已复制到剪贴板");
    } catch (_) {
      toast("请手动选中复制");
    }
  });

  $("key-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const id = $("kf-id").value;
    const name = $("kf-name").value.trim();
    const instances = Array.from($("kf-instances").querySelectorAll('input[type="checkbox"]:checked')).map((c) => c.value);
    const caps = Array.from($("kf-caps").querySelectorAll('input[type="checkbox"]:checked')).map((c) => c.value);
    const models = $("kf-models").value.split(",").map((s) => s.trim()).filter(Boolean);
    const expRaw = $("kf-expires").value;
    const note = $("kf-note").value.trim();

    const payload = {
      name,
      instances,
      allowed_capabilities: caps,
      allowed_models: models,
      note,
    };
    if (expRaw) {
      payload.expires_at = new Date(expRaw).toISOString();
    } else if (id) {
      payload.clear_expiry = true;
    }

    try {
      if (!id) {
        const res = await api("keys", { method: "POST", body: JSON.stringify(payload) });
        $("new-key-value").textContent = res.key;
        $("new-key-banner").classList.remove("hidden");
        toast("Key 已创建");
      } else {
        await api("keys/" + encodeURIComponent(id), { method: "PATCH", body: JSON.stringify(payload) });
        toast("Key 已更新");
      }
      closeKeyModal();
      await loadKeys();
      populateFilters();
    } catch (err) {
      const mErr = $("modal-error");
      mErr.textContent = err.message;
      mErr.classList.remove("hidden");
    }
  });

  initAuth();
})();
