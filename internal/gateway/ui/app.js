(() => {
  "use strict";

  const state = {
    token: sessionStorage.getItem("g4_panel_token") || "",
    actor: "",
    method: "",
    theme: localStorage.getItem("g4_panel_theme") || "dark",
    tab: "overview",
    range: "24h",
    chartMetric: "requests",
    chartStyle: "bar",
    ovInstance: "",
    ovKey: "",
    logsMode: "usage",
    instances: [],
    fleetNodes: [],
    keys: [],
    overview: null,
    logs: [],
    audit: [],
    liveFeed: [],
    inFlight: 0,
    livePaused: false,
    liveConnected: false,
    lastCreatedPlainKey: "",
    cwClient: "curl",
    detailEvent: null,
    cmdkIdx: 0,
    cmdkItems: [],
  };

  const reqCtrl = {
    overview: { controller: null, seq: 0 },
    logs: { controller: null, seq: 0 },
    fleet: { controller: null, seq: 0 },
    stream: { controller: null, timer: null, retryMs: 1500 },
    playground: { controller: null },
  };

  const $ = (id) => document.getElementById(id);

  function isAbortError(err) {
    return Boolean(err && (err.name === "AbortError" || (err.cause && err.cause.name === "AbortError")));
  }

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
    return String(Math.round(v));
  }

  function fmtExact(n) {
    return Number(n || 0).toLocaleString("zh-CN");
  }

  function fmtBytes(b) {
    const v = Number(b || 0);
    if (v >= 1073741824) return (v / 1073741824).toFixed(2) + " GiB";
    if (v >= 1048576) return (v / 1048576).toFixed(1) + " MiB";
    if (v >= 1024) return (v / 1024).toFixed(1) + " KiB";
    return v + " B";
  }

  function fmtLatency(ms) {
    const v = Number(ms || 0);
    if (v >= 1000) return (v / 1000).toFixed(2) + "s";
    return Math.round(v) + "ms";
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

  function fmtShortTime(iso) {
    if (!iso) return "-";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "-";
    return d.toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
  }

  function fmtUptime(sec) {
    const s = Math.max(0, Math.floor(Number(sec || 0)));
    if (s < 60) return s + "s";
    if (s < 3600) return Math.floor(s / 60) + "m";
    if (s < 86400) return Math.floor(s / 3600) + "h " + Math.floor((s % 3600) / 60) + "m";
    return Math.floor(s / 86400) + "d " + Math.floor((s % 86400) / 3600) + "h";
  }

  function formatKeyFallbackLabel(keyId) {
    if (keyId && keyId.startsWith("master:")) {
      return "主密钥 (" + keyId.slice("master:".length) + ")";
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

  function toast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.add("hidden"), 2600);
  }

  async function copyText(text, successMsg = "已复制到剪贴板") {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      toast(successMsg);
    } catch (_) {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand("copy");
        toast(successMsg);
      } catch (__) {
        toast("请手动选中复制");
      }
      document.body.removeChild(ta);
    }
  }

  function svgBar(pct, tone) {
    const clamped = Math.max(0, Math.min(100, Number(pct || 0)));
    const color = tone === "danger" ? "var(--danger)" : tone === "warn" ? "var(--warn)" : tone === "ok" ? "var(--ok)" : "var(--accent)";
    return `<svg class="bar-svg" viewBox="0 0 100 7" preserveAspectRatio="none" aria-hidden="true"><rect x="0" y="0" width="100" height="7" rx="3.5" fill="var(--border)"/><rect x="0" y="0" width="${clamped.toFixed(1)}" height="7" rx="3.5" fill="${color}"/></svg>`;
  }

  function svgRankBar(pct) {
    const clamped = Math.max(2, Math.min(100, Number(pct || 0)));
    return `<svg class="rank-bar-svg" viewBox="0 0 100 4" preserveAspectRatio="none" aria-hidden="true"><rect x="0" y="0" width="100" height="4" rx="2" fill="var(--border)"/><rect x="0" y="0" width="${clamped.toFixed(1)}" height="4" rx="2" fill="var(--accent)"/></svg>`;
  }

  function svgSparkline(values, color) {
    if (!values || values.length < 2) return "";
    const maxV = Math.max(1, ...values);
    const w = 64;
    const h = 22;
    const step = w / (values.length - 1);
    const pts = values.map((v, i) => {
      const x = (i * step).toFixed(1);
      const y = (h - 2 - (Number(v || 0) / maxV) * (h - 4)).toFixed(1);
      return `${x},${y}`;
    }).join(" ");
    return `<svg class="kpi-spark" viewBox="0 0 ${w} ${h}" aria-hidden="true"><polyline fill="none" stroke="${color || "var(--accent)"}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" points="${pts}"/></svg>`;
  }

  // Theme management
  function applyTheme(theme) {
    state.theme = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", state.theme);
    try { localStorage.setItem("g4_panel_theme", state.theme); } catch (_) {}
  }

  function applyTelegramTheme() {
    const tg = window.Telegram && window.Telegram.WebApp;
    if (!tg || !tg.initData) {
      applyTheme(state.theme);
      return;
    }
    try {
      tg.ready();
      tg.expand();
      if (tg.colorScheme === "light" || tg.colorScheme === "dark") {
        applyTheme(tg.colorScheme);
      }
      const tp = tg.themeParams || {};
      const root = document.documentElement.style;
      if (tp.bg_color) root.setProperty("--bg", tp.bg_color);
      if (tp.secondary_bg_color) root.setProperty("--surface-solid", tp.secondary_bg_color);
      if (tp.text_color) root.setProperty("--text", tp.text_color);
      if (tp.hint_color) root.setProperty("--muted", tp.hint_color);
      if (tp.button_color) {
        root.setProperty("--accent", tp.button_color);
        root.setProperty("--accent-strong", tp.button_color);
      }
    } catch (_) {
      applyTheme(state.theme);
    }
  }

  // Query lifecycle & Auth
  function abortPendingQueries() {
    for (const key of ["overview", "logs", "fleet"]) {
      const slot = reqCtrl[key];
      if (slot.controller) {
        slot.controller.abort();
        slot.controller = null;
      }
      slot.seq++;
    }
    stopLiveStream();
    if (reqCtrl.playground.controller) {
      reqCtrl.playground.controller.abort();
      reqCtrl.playground.controller = null;
    }
  }

  function authHeaders(extra = {}) {
    const headers = Object.assign({ "X-Panel-CSRF": "1" }, extra);
    if (state.token) {
      headers["X-Panel-Token"] = state.token;
    }
    return headers;
  }

  async function api(path, opts = {}) {
    const headers = authHeaders(opts.headers || {});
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

  function clearSensitiveUIState() {
    state.token = "";
    state.actor = "";
    state.method = "";
    state.lastCreatedPlainKey = "";
    state.instances = [];
    state.fleetNodes = [];
    state.keys = [];
    state.overview = null;
    state.logs = [];
    state.audit = [];
    state.liveFeed = [];
    state.inFlight = 0;
    state.detailEvent = null;
    state.cmdkItems = [];
    try { sessionStorage.removeItem("g4_panel_token"); } catch (_) {}

    closeKeyModal();
    closeConnectWizard();
    closeLogDetail();
    closeCmdK();

    const hideEl = (id) => {
      const el = $(id);
      if (el) el.classList.add("hidden");
    };
    const clearText = (id, val = "") => {
      const el = $(id);
      if (el) el.textContent = val;
    };
    const clearVal = (id) => {
      const el = $(id);
      if (el) el.value = "";
    };
    const clearHTML = (id) => {
      const el = $(id);
      if (el) el.innerHTML = "";
    };

    hideEl("new-key-banner");
    hideEl("pg-reasoning-wrap");
    clearText("new-key-value", "");
    clearText("cw-code", "");
    clearText("actor-label", "未登录");
    clearText("pg-output", "");
    clearText("pg-reasoning-text", "");
    clearText("fleet-badge", "0");
    clearText("keys-badge", "0");
    clearVal("cw-api-key");

    [
      "kpi-grid", "live-feed", "trend-chart", "fleet-grid",
      "tbl-models", "tbl-key-stats", "tbl-instances", "tbl-categories",
      "tbl-keys", "tbl-logs", "tbl-audit", "log-detail-body",
    ].forEach(clearHTML);
  }

  function showAuth(errMsg) {
    abortPendingQueries();
    clearSensitiveUIState();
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
    $("btn-logout").classList.toggle("hidden", state.method === "tg");
    startLiveStream();
  }

  async function initAuth() {
    applyTelegramTheme();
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

  // Live SSE Telemetry Stream
  function updateLiveIndicator() {
    const dot = $("live-dot");
    const lbl = $("live-label");
    $("live-inflight").textContent = `${state.inFlight} 并发`;
    dot.classList.remove("dot-ok", "dot-warn", "dot-danger", "dot-muted");
    if (state.livePaused) {
      dot.classList.add("dot-muted");
      lbl.textContent = "已暂停";
    } else if (state.liveConnected) {
      dot.classList.add("dot-ok");
      lbl.textContent = "LIVE";
    } else {
      dot.classList.add("dot-warn");
      lbl.textContent = "重连中";
    }
  }

  function stopLiveStream() {
    if (reqCtrl.stream.timer) {
      clearTimeout(reqCtrl.stream.timer);
      reqCtrl.stream.timer = null;
    }
    if (reqCtrl.stream.controller) {
      reqCtrl.stream.controller.abort();
      reqCtrl.stream.controller = null;
    }
    state.liveConnected = false;
    updateLiveIndicator();
  }

  let overviewRefreshDebounce = null;
  function scheduleLiveOverviewRefresh() {
    if (state.tab !== "overview") return;
    clearTimeout(overviewRefreshDebounce);
    overviewRefreshDebounce = setTimeout(() => {
      loadOverview().catch(() => {});
    }, 1500);
  }

  async function startLiveStream() {
    stopLiveStream();
    if (state.livePaused) return;
    const controller = new AbortController();
    reqCtrl.stream.controller = controller;
    updateLiveIndicator();

    try {
      const res = await fetch("/panel/api/stream", {
        method: "GET",
        headers: authHeaders({ Accept: "text/event-stream" }),
        credentials: "same-origin",
        signal: controller.signal,
      });
      if (res.status === 401) {
        stopLiveStream();
        return;
      }
      if (!res.ok || !res.body) {
        throw new Error("HTTP " + res.status);
      }
      state.liveConnected = true;
      reqCtrl.stream.retryMs = 1500;
      updateLiveIndicator();

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      let curEvent = "message";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, idx).replace(/\r$/, "");
          buf = buf.slice(idx + 1);
          if (line === "") {
            curEvent = "message";
            continue;
          }
          if (line.startsWith("event:")) {
            curEvent = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            const payloadStr = line.slice(5).trim();
            if (!payloadStr) continue;
            try {
              const payload = JSON.parse(payloadStr);
              handleLiveEvent(curEvent, payload);
            } catch (_) {}
          }
        }
      }
      throw new Error("stream closed");
    } catch (err) {
      if (isAbortError(err) || state.livePaused) return;
      state.liveConnected = false;
      updateLiveIndicator();
      const delay = Math.min(15000, reqCtrl.stream.retryMs);
      reqCtrl.stream.retryMs = Math.min(15000, Math.round(delay * 1.6));
      reqCtrl.stream.timer = setTimeout(() => {
        if (!state.livePaused && !$("app-view").classList.contains("hidden")) {
          startLiveStream();
        }
      }, delay);
    }
  }

  function handleLiveEvent(eventName, payload) {
    if (eventName === "hello" || eventName === "heartbeat") {
      if (typeof payload.in_flight === "number") {
        state.inFlight = payload.in_flight;
        updateLiveIndicator();
      }
      return;
    }
    if (eventName === "usage" && payload) {
      state.liveFeed.unshift(payload);
      if (state.liveFeed.length > 24) state.liveFeed.length = 24;
      renderLiveFeed();
      scheduleLiveOverviewRefresh();

      if (state.tab === "logs" && state.logsMode === "usage" && matchesCurrentLogFilter(payload)) {
        state.logs.unshift(payload);
        if (state.logs.length > 200) state.logs.length = 200;
        renderLogsTable();
      }
    }
  }

  function matchesCurrentLogFilter(ev) {
    const fk = $("log-key").value;
    const fi = $("log-instance").value;
    const fc = $("log-category").value;
    const fs = $("log-status").value;
    const fm = $("log-model").value.trim().toLowerCase();
    if (fk && ev.key_id !== fk) return false;
    if (fi && ev.instance !== fi) return false;
    if (fc && ev.category !== fc) return false;
    if (fs === "ok" && !(ev.status >= 200 && ev.status < 400)) return false;
    if (fs === "error" && (ev.status >= 200 && ev.status < 400)) return false;
    if (fm && ![ev.model, ev.requested_model, ev.resolved_model, ev.model_preset].some(m => (m || "").toLowerCase().includes(fm))) return false;
    return true;
  }

  function renderLiveFeed() {
    const box = $("live-feed");
    if (!state.liveFeed.length) {
      box.innerHTML = '<div class="muted empty-inline">等待新请求进入网关… 也可点击上方「在线测速台」立即发起一次测试</div>';
      return;
    }
    box.innerHTML = state.liveFeed.map((ev, idx) => {
      const ok = ev.status >= 200 && ev.status < 400;
      const dotCls = ok ? "dot-ok" : "dot-danger";
      const tok = ev.usage_known ? `${fmtNum(ev.total_tokens)} tok` : (ev.media_count ? `媒体×${ev.media_count}` : ev.category);
      return `<button class="live-item" data-live-idx="${idx}" type="button">
        <span class="pulse-dot ${dotCls}"></span>
        <span class="muted mono">${esc(fmtShortTime(ev.ts))}</span>
        <span class="badge badge-info">${esc(ev.instance || "main")}</span>
        <strong class="mono">${esc(routeLabel(ev))}</strong>
        <span class="muted">${esc(fmtLatency(ev.duration_ms))}</span>
        <span class="muted mono">${esc(tok)}</span>
      </button>`;
    }).join("");
  }

  // Data loading
  async function loadAll() {
    await Promise.all([loadFleet(), loadKeys()]);
    populateFilters();
    if (state.tab === "overview") await loadOverview();
    if (state.tab === "logs") await loadLogsOrAudit();
  }

  async function loadFleet() {
    if (reqCtrl.fleet.controller) reqCtrl.fleet.controller.abort();
    const controller = new AbortController();
    const seq = ++reqCtrl.fleet.seq;
    reqCtrl.fleet.controller = controller;
    try {
      const res = await api("fleet", { signal: controller.signal });
      if (seq !== reqCtrl.fleet.seq) return;
      state.fleetNodes = res.nodes || [];
      state.instances = state.fleetNodes;
      if (typeof res.in_flight === "number") {
        state.inFlight = res.in_flight;
        updateLiveIndicator();
      }
      const onlineCount = state.fleetNodes.filter((n) => n.online || n.reachable).length;
      $("fleet-badge").textContent = `${onlineCount}/${state.fleetNodes.length}`;
      renderFleetGrid();
    } catch (err) {
      if (isAbortError(err) || seq !== reqCtrl.fleet.seq) return;
      // Fallback to /instances if /fleet unavailable
      const fallback = await api("instances");
      state.instances = fallback.instances || [];
      state.fleetNodes = state.instances;
      $("fleet-badge").textContent = String(state.instances.length);
      renderFleetGrid();
    } finally {
      if (reqCtrl.fleet.controller === controller) reqCtrl.fleet.controller = null;
    }
  }

  async function loadKeys() {
    const res = await api("keys");
    state.keys = res.keys || [];
    $("keys-badge").textContent = String(state.keys.length);
    renderKeysTable();
  }

  function populateFilters() {
    const instOpts = ['<option value="">全部实例</option>']
      .concat(state.instances.map((i) => `<option value="${esc(i.name)}">${esc(i.name)}${i.online || i.reachable ? " (在线)" : ""}</option>`))
      .join("");
    $("ov-instance").innerHTML = instOpts;
    $("ov-instance").value = state.ovInstance;

    const prevLogInst = $("log-instance").value;
    $("log-instance").innerHTML = instOpts;
    $("log-instance").value = prevLogInst;

    const prevPgInst = $("pg-instance").value;
    $("pg-instance").innerHTML = ['<option value="">自动智能路由 (最优节点)</option>']
      .concat(state.instances.map((i) => `<option value="${esc(i.name)}">${esc(i.name)}${i.online || i.reachable ? " (在线)" : " (离线)"}</option>`))
      .join("");
    $("pg-instance").value = prevPgInst;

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
    instBox.innerHTML = list.map((i) => `<label><input type="checkbox" value="${esc(i.name)}" /> ${esc(i.name)}${i.online || i.reachable ? " (在线)" : ""}</label>`).join("");
    instBox.querySelectorAll('input[type="checkbox"]').forEach((cb) => {
      if (prevChecked.has(cb.value)) cb.checked = true;
    });
  }

  async function loadOverview() {
    if (reqCtrl.overview.controller) reqCtrl.overview.controller.abort();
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
      if (typeof res.in_flight === "number") {
        state.inFlight = res.in_flight;
        updateLiveIndicator();
      }
      renderOverview();
    } catch (err) {
      if (isAbortError(err) || seq !== reqCtrl.overview.seq) return;
      throw err;
    } finally {
      if (reqCtrl.overview.controller === controller) reqCtrl.overview.controller = null;
    }
  }

  function renderOverview() {
    const ov = state.overview;
    if (!ov) return;
    const t = ov.totals || {};
    const series = ov.series || [];
    const reqSpark = series.map((b) => Number(b.requests || 0));
    const tokSpark = series.map((b) => Number(b.total_tokens || 0));
    const latSpark = series.map((b) => Number(b.avg_latency_ms || 0));
    const cacheSpark = series.map((b) => Number(b.cached_tokens || 0));
    const onlineNodes = state.fleetNodes.filter((n) => n.online || n.reachable).length;

    $("kpi-grid").innerHTML = [
      kpiCard("总调用次数", fmtNum(t.requests), `失败 ${fmtExact(t.errors)} · 流量 ${fmtBytes((t.req_bytes || 0) + (t.resp_bytes || 0))}`, svgSparkline(reqSpark, "var(--accent)")),
      kpiCard("成功率与延迟", (t.requests ? t.success_rate.toFixed(1) : "100.0") + "%", `P50 ${fmtLatency(t.p50_latency_ms)} · P95 ${fmtLatency(t.p95_latency_ms)} · 均 ${fmtLatency(t.avg_latency_ms)}`, svgSparkline(latSpark, "var(--accent-2)")),
      kpiCard("总 Tokens", fmtNum(t.total_tokens), `入 ${fmtNum(t.prompt_tokens)} · 出 ${fmtNum(t.completion_tokens)}`, svgSparkline(tokSpark, "var(--ok)")),
      kpiCard("KV 缓存命中", (t.cache_hit_rate ? t.cache_hit_rate.toFixed(1) : "0.0") + "%", `命中 ${fmtNum(t.cached_tokens)} tokens`, svgSparkline(cacheSpark, "#38bdf8")),
      kpiCard("媒体生成", fmtExact(t.media_count), "图片 / 视频 / 音频任务", ""),
      kpiCard("集群与密钥", `${onlineNodes}/${state.fleetNodes.length || 0} 在线`, `活跃 Key ${t.active_keys || 0}/${t.total_keys || 0}`, ""),
    ].join("");

    renderTrendChart(series);
    renderAggTable("tbl-models", ov.by_model || [], "模型", true);
    renderKeyStatsTable(ov.by_key || []);
    renderAggTable("tbl-instances", ov.by_instance || [], "实例", false);
    renderAggTable("tbl-categories", ov.by_category || [], "类别", false);

    const ovKeyEl = $("ov-key");
    const logKeyEl = $("log-key");
    for (const row of (ov.by_key || [])) {
      if (row && row.name) {
        ensureSelectOption(ovKeyEl, row.name, row.label || formatKeyFallbackLabel(row.name));
        ensureSelectOption(logKeyEl, row.name, row.label || formatKeyFallbackLabel(row.name));
      }
    }
  }

  function kpiCard(label, value, sub, sparkSVG) {
    return `<div class="kpi-card">
      <div class="kpi-top">
        <div class="kpi-label">${esc(label)}</div>
        ${sparkSVG || ""}
      </div>
      <div class="kpi-value">${esc(value)}</div>
      <div class="kpi-sub">${esc(sub)}</div>
    </div>`;
  }

  function bucketMetricValue(b, metric) {
    switch (metric) {
      case "tokens": return Number(b.total_tokens || 0);
      case "cached": return Number(b.cached_tokens || 0);
      case "latency": return Number(b.avg_latency_ms || 0);
      default: return Number(b.requests || 0);
    }
  }

  function formatBucketInspect(b) {
    return `${b.label} · 请求 ${fmtExact(b.requests)}（失败 ${fmtExact(b.errors)}）· Tokens ${fmtExact(b.total_tokens)} · 缓存 ${fmtExact(b.cached_tokens || 0)} · 均延迟 ${fmtLatency(b.avg_latency_ms || 0)} · 媒体 ${fmtExact(b.media_count)}`;
  }

  function renderTrendChart(series) {
    const box = $("trend-chart");
    $("chart-inspect").textContent = "悬停或点击图表柱/节点查看详细指标";
    if (!series.length) {
      box.innerHTML = '<div class="chart-empty">当前时间窗口暂无调用记录</div>';
      return;
    }
    const metric = state.chartMetric;
    const values = series.map((b) => bucketMetricValue(b, metric));
    const maxVal = Math.max(1, ...values);
    const W = 820;
    const H = 196;
    const padL = 48;
    const padR = 14;
    const padT = 18;
    const padB = 28;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const step = plotW / series.length;
    const labelStride = Math.max(1, Math.ceil(series.length / 9));

    const defs = `<defs>
      <linearGradient id="g4BarGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="var(--accent)" stop-opacity="0.98"/>
        <stop offset="100%" stop-color="var(--accent-2)" stop-opacity="0.72"/>
      </linearGradient>
      <linearGradient id="g4AreaGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="var(--accent)" stop-opacity="0.38"/>
        <stop offset="100%" stop-color="var(--accent)" stop-opacity="0.02"/>
      </linearGradient>
    </defs>`;

    const grid = [0, 0.5, 1].map((r) => {
      const gy = padT + plotH * (1 - r);
      const rawV = Math.round(maxVal * r);
      const gv = metric === "latency" ? fmtLatency(rawV) : fmtNum(rawV);
      return `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="var(--border)" stroke-dasharray="3,3" />
        <text x="${padL - 7}" y="${(gy + 3).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-size="10">${esc(gv)}</text>`;
    }).join("");

    let bodySVG = "";
    let labels = "";

    if (state.chartStyle === "area" && series.length >= 2) {
      const coords = series.map((b, idx) => {
        const cx = padL + idx * step + step / 2;
        const cy = padT + plotH - (values[idx] / maxVal) * plotH;
        return [cx, cy];
      });
      const linePath = coords.map((p, i) => (i === 0 ? "M" : "L") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join(" ");
      const baseY = (padT + plotH).toFixed(1);
      const areaPath = `${linePath} L${coords[coords.length - 1][0].toFixed(1)},${baseY} L${coords[0][0].toFixed(1)},${baseY} Z`;
      bodySVG += `<path d="${areaPath}" fill="url(#g4AreaGrad)"/>`;
      bodySVG += `<path d="${linePath}" fill="none" stroke="var(--accent)" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>`;
      series.forEach((b, idx) => {
        const [cx, cy] = coords[idx];
        const info = formatBucketInspect(b);
        bodySVG += `<g class="chart-hit" data-chart-idx="${idx}">
          <rect x="${(padL + idx * step).toFixed(1)}" y="${padT}" width="${step.toFixed(1)}" height="${plotH}" fill="transparent"><title>${esc(info)}</title></rect>
          <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${values[idx] > 0 ? 3.5 : 2}" fill="var(--accent)" stroke="var(--bg)" stroke-width="1.5"><title>${esc(info)}</title></circle>
        </g>`;
      });
    } else {
      const barW = Math.max(5, Math.min(28, step * 0.64));
      series.forEach((b, idx) => {
        const val = values[idx];
        const h = Math.max(val > 0 ? 3 : 0, (val / maxVal) * plotH);
        const x = padL + idx * step + (step - barW) / 2;
        const y = padT + plotH - h;
        const info = formatBucketInspect(b);
        bodySVG += `<g class="chart-hit" data-chart-idx="${idx}">
          <rect x="${(padL + idx * step).toFixed(1)}" y="${padT}" width="${step.toFixed(1)}" height="${plotH}" fill="transparent"><title>${esc(info)}</title></rect>
          <rect class="chart-bar" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="4" fill="url(#g4BarGrad)"><title>${esc(info)}</title></rect>`;
        if (metric === "requests" && b.errors > 0 && b.requests > 0) {
          const eh = Math.max(2, (b.errors / maxVal) * plotH);
          const ey = padT + plotH - eh;
          bodySVG += `<rect x="${x.toFixed(1)}" y="${ey.toFixed(1)}" width="${barW.toFixed(1)}" height="${eh.toFixed(1)}" rx="2" fill="var(--danger)"><title>${esc(info)}</title></rect>`;
        }
        bodySVG += "</g>";
      });
    }

    series.forEach((b, idx) => {
      if (idx % labelStride === 0 || idx === series.length - 1) {
        const lx = padL + idx * step + step / 2;
        labels += `<text x="${lx.toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="var(--muted)" font-size="10">${esc(b.label)}</text>`;
      }
    });

    box.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${defs}${grid}${bodySVG}${labels}</svg>`;
  }

  function renderAggTable(elId, rows, colTitle, showCat) {
    const tbl = $(elId);
    const head = `<thead><tr><th>${esc(colTitle)}</th>${showCat ? "<th>类型</th>" : ""}<th class="num">调用</th><th class="num">失败</th><th class="num">Tokens</th><th class="num">媒体</th><th class="num">均耗时</th></tr></thead>`;
    if (!rows.length) {
      tbl.innerHTML = head + `<tbody><tr><td colspan="${showCat ? 7 : 6}" class="empty-cell">暂无数据</td></tr></tbody>`;
      return;
    }
    const maxReq = Math.max(1, ...rows.map((r) => Number(r.requests || 0)));
    const body = rows.map((r) => {
      const pct = (Number(r.requests || 0) * 100) / maxReq;
      return `<tr>
        <td><div class="rank-cell"><span class="mono">${esc(r.name)}</span>${svgRankBar(pct)}</div></td>
        ${showCat ? `<td><span class="badge badge-info">${esc(r.category || "-")}</span></td>` : ""}
        <td class="num">${fmtExact(r.requests)}</td>
        <td class="num">${r.errors ? `<span class="badge badge-danger">${fmtExact(r.errors)}</span>` : "0"}</td>
        <td class="num" title="入 ${fmtExact(r.prompt_tokens)} / 出 ${fmtExact(r.completion_tokens)} / 缓存 ${fmtExact(r.cached_tokens)}">${fmtNum(r.total_tokens)}</td>
        <td class="num">${fmtExact(r.media_count)}</td>
        <td class="num">${fmtLatency(r.avg_latency_ms)}</td>
      </tr>`;
    }).join("");
    tbl.innerHTML = head + `<tbody>${body}</tbody>`;
  }

  function renderKeyStatsTable(rows) {
    const tbl = $("tbl-key-stats");
    const head = `<thead><tr><th>Key</th><th class="num">调用</th><th class="num">Tokens</th><th class="num">媒体</th><th>操作</th></tr></thead>`;
    if (!rows.length) {
      tbl.innerHTML = head + `<tbody><tr><td colspan="5" class="empty-cell">暂无数据</td></tr></tbody>`;
      return;
    }
    const maxReq = Math.max(1, ...rows.map((r) => Number(r.requests || 0)));
    const body = rows.map((r) => {
      const pct = (Number(r.requests || 0) * 100) / maxReq;
      return `<tr>
        <td><div class="rank-cell"><span>${esc(r.label || r.name)}</span>${svgRankBar(pct)}</div></td>
        <td class="num">${fmtExact(r.requests)}</td>
        <td class="num">${fmtNum(r.total_tokens)}</td>
        <td class="num">${fmtExact(r.media_count)}</td>
        <td><button class="btn btn-ghost btn-xs" data-drill-key="${esc(r.name)}" data-drill-label="${esc(r.label || r.name)}" type="button">看明细</button></td>
      </tr>`;
    }).join("");
    tbl.innerHTML = head + `<tbody>${body}</tbody>`;
  }

  // Fleet Grid
  function renderFleetGrid() {
    const grid = $("fleet-grid");
    if (!state.fleetNodes.length) {
      grid.innerHTML = '<div class="card"><div class="empty-cell">当前未发现已配置的 G4 实例。请在 Telegram Bot 中新建实例。</div></div>';
      return;
    }
    grid.innerHTML = state.fleetNodes.map((n) => {
      const up = Boolean(n.online || n.reachable);
      const rs = n.router || {};
      const cb = rs.circuit_state || "closed";
      const cbBadge = cb === "open"
        ? '<span class="badge badge-danger">熔断冷却中</span>'
        : cb === "half_open"
          ? '<span class="badge badge-warn">半开探测</span>'
          : '<span class="badge badge-ok">熔断器正常</span>';
      const statusBadge = up
        ? '<span class="badge badge-ok">在线可路由</span>'
        : '<span class="badge badge-muted">离线 / 未连通</span>';
      const ccuTxt = typeof n.ccu_balance === "number"
        ? `${n.ccu_balance.toFixed(1)} CCU` + (typeof n.ccu_rate_per_hr === "number" && n.ccu_rate_per_hr > 0 ? ` (${n.ccu_rate_per_hr.toFixed(1)}/h)` : "")
        : "-";

      let hwHTML = "";
      if (n.gpu && n.gpu.mem_total_mib > 0) {
        const g = n.gpu;
        const vramPct = (g.mem_used_mib * 100) / g.mem_total_mib;
        const tone = vramPct > 92 ? "danger" : vramPct > 78 ? "warn" : "ok";
        hwHTML += `<div class="fleet-hw-box">
          <div class="hw-row"><strong>${esc(g.name || "GPU")}</strong><span class="mono">${g.temp_c || 0}°C · ${g.util_gpu_pct || 0}% · ${(g.power_w || 0).toFixed(0)}W</span></div>
          <div class="hw-row"><span class="muted">显存占用</span><span class="mono">${(g.mem_used_mib / 1024).toFixed(1)} / ${(g.mem_total_mib / 1024).toFixed(1)} GiB (${vramPct.toFixed(0)}%)</span></div>
          ${svgBar(vramPct, tone)}`;
        if (n.host && n.host.mem_total_bytes > 0) {
          const h = n.host;
          hwHTML += `<div class="hw-row"><span class="muted">主机内存 / 磁盘</span><span class="mono">${fmtBytes(h.mem_used_bytes)}/${fmtBytes(h.mem_total_bytes)} · 盘 ${Number(h.disk_used_pct || 0).toFixed(0)}% · ${fmtUptime(h.uptime_sec)}</span></div>`;
        }
        hwHTML += "</div>";
      } else {
        hwHTML = `<div class="fleet-hw-box"><div class="hw-row"><span class="muted">硬件遥测</span><span class="muted">${up ? "等待下次硬件快照缓存" : "实例离线（未计费）"}</span></div></div>`;
      }

      const latTxt = rs.ewma_latency_ms > 0 ? fmtLatency(rs.ewma_latency_ms) : (n.health_latency_ms > 0 ? fmtLatency(n.health_latency_ms) : "-");
      const errRate = rs.requests > 0 ? ((rs.errors * 100) / rs.requests).toFixed(1) + "%" : "0%";
      return `<article class="fleet-card">
        <div class="fleet-head">
          <div>
            <div class="fleet-name-row">
              <span class="pulse-dot ${up ? "dot-ok" : "dot-muted"}"></span>
              <span class="fleet-name">${esc(n.name)}</span>
              <span class="badge badge-info">${esc(n.route || "ssh")}</span>
            </div>
            <div class="fleet-sub">账号 ${esc(n.account || "-")} · 算力 ${esc(ccuTxt)}${n.observed_preset ? " · " + esc(n.observed_preset) : n.model_label ? " · " + esc(n.model_label) : ""}</div>
          </div>
          <div class="fleet-badges">${statusBadge}${cbBadge}</div>
        </div>

        <div class="fleet-stats-row">
          <div class="mini-stat"><div class="mini-stat-k">在途并发</div><div class="mini-stat-v mono">${rs.in_flight || 0}</div></div>
          <div class="mini-stat"><div class="mini-stat-k">EWMA 延迟</div><div class="mini-stat-v mono">${esc(latTxt)}</div></div>
          <div class="mini-stat"><div class="mini-stat-k">网关转发 / 错</div><div class="mini-stat-v mono">${fmtNum(rs.requests || 0)} / ${errRate}</div></div>
          <div class="mini-stat"><div class="mini-stat-k">自动切流</div><div class="mini-stat-v mono">${rs.failovers || 0}</div></div>
        </div>

        ${hwHTML}

        <div class="fleet-foot">
          <span class="muted mono">${esc(n.upstream_url || "-")}</span>
          <div class="actions-cell">
            <button class="btn btn-ghost btn-xs" data-fleet-test="${esc(n.name)}" type="button">测速</button>
            <button class="btn btn-ghost btn-xs" data-fleet-logs="${esc(n.name)}" type="button">日志</button>
          </div>
        </div>
      </article>`;
    }).join("");
  }

  // Keys Table
  function renderKeysTable() {
    const tbl = $("tbl-keys");
    const head = `<thead><tr><th>名称 / 前缀</th><th>状态</th><th>绑定实例</th><th>权限 & 限流配额</th><th class="num">调用 / Tokens</th><th>最近使用</th><th>操作</th></tr></thead>`;
    if (!state.keys.length) {
      tbl.innerHTML = head + `<tbody><tr><td colspan="7" class="empty-cell">暂无虚拟 Key，点击右上角「+ 新建 Key」创建</td></tr></tbody>`;
      return;
    }
    const body = state.keys.map((k) => {
      let statusBadge = '<span class="badge badge-ok">启用</span>';
      if (!k.enabled) statusBadge = '<span class="badge badge-muted">已禁用</span>';
      else if (k.expired) statusBadge = '<span class="badge badge-danger">已过期</span>';

      const caps = (k.allowed_capabilities || []).length ? k.allowed_capabilities.join(",") : "全能力";
      const models = (k.allowed_models || []).length ? k.allowed_models.join(",") : "全模型";
      const limits = [];
      if (k.rate_limit_rpm > 0) limits.push(`${k.rate_limit_rpm} RPM`);
      if (k.max_concurrent > 0) limits.push(`${k.max_concurrent} 并发`);
      if (k.daily_token_limit > 0) limits.push(`日限 ${fmtNum(k.daily_token_limit)}`);

      let quotaBar = "";
      if (k.daily_token_limit > 0) {
        const pct = (Number(k.today_tokens || 0) * 100) / k.daily_token_limit;
        const tone = pct >= 95 ? "danger" : pct >= 75 ? "warn" : "ok";
        quotaBar = `<div class="muted mono">今日 ${fmtNum(k.today_tokens || 0)} / ${fmtNum(k.daily_token_limit)}</div>${svgBar(pct, tone)}`;
      }
      const st = k.stats || {};
      return `<tr>
        <td><div><strong>${esc(k.name)}</strong></div><div class="mono muted">${esc(k.prefix)}</div></td>
        <td>${statusBadge}${k.expires_at ? `<div class="muted">${esc(fmtTime(k.expires_at))} 止</div>` : ""}</td>
        <td><span class="badge badge-info">${esc((k.instances && k.instances.length) ? k.instances.join(", ") : "全部 (自适应)")}</span></td>
        <td>
          <div class="muted">${esc(caps)} · <span class="mono">${esc(models)}</span></div>
          ${limits.length ? `<div><span class="badge badge-purple">${esc(limits.join(" · "))}</span></div>` : ""}
          ${quotaBar}
        </td>
        <td class="num"><div>${fmtExact(st.requests)} 次</div><div class="muted mono">${fmtNum(st.total_tokens)} tok</div></td>
        <td class="muted">${esc(fmtTime(k.last_used_at))}</td>
        <td>
          <div class="actions-cell">
            <button class="btn btn-primary btn-xs" data-key-connect="${esc(k.id)}" type="button">接入</button>
            <button class="btn btn-ghost btn-xs" data-key-usage="${esc(k.id)}" type="button">用量</button>
            <button class="btn btn-ghost btn-xs" data-key-rotate="${esc(k.id)}" type="button">轮换</button>
            <button class="btn btn-ghost btn-xs" data-key-edit="${esc(k.id)}" type="button">编辑</button>
            <button class="btn btn-ghost btn-xs" data-key-clone="${esc(k.id)}" type="button">克隆</button>
            <button class="btn btn-ghost btn-xs" data-key-toggle="${esc(k.id)}" data-enabled="${k.enabled ? "1" : "0"}" type="button">${k.enabled ? "禁用" : "启用"}</button>
            <button class="btn btn-danger btn-xs" data-key-del="${esc(k.id)}" type="button">删除</button>
          </div>
        </td>
      </tr>`;
    }).join("");
    tbl.innerHTML = head + `<tbody>${body}</tbody>`;
  }

  // Logs & Audit
  async function loadLogsOrAudit() {
    if (state.logsMode === "audit") {
      await loadAudit();
    } else {
      await loadLogs();
    }
  }

  async function loadLogs() {
    if (reqCtrl.logs.controller) reqCtrl.logs.controller.abort();
    const controller = new AbortController();
    const seq = ++reqCtrl.logs.seq;
    reqCtrl.logs.controller = controller;

    const q = buildLogsQueryParams("150");
    try {
      const res = await api("logs?" + q.toString(), { signal: controller.signal });
      if (seq !== reqCtrl.logs.seq) return;
      state.logs = res.logs || [];
      renderLogsTable();
    } catch (err) {
      if (isAbortError(err) || seq !== reqCtrl.logs.seq) return;
      throw err;
    } finally {
      if (reqCtrl.logs.controller === controller) reqCtrl.logs.controller = null;
    }
  }

  function buildLogsQueryParams(limit) {
    const q = new URLSearchParams({ limit });
    if ($("log-key").value) q.set("key_id", $("log-key").value);
    if ($("log-instance").value) q.set("instance", $("log-instance").value);
    if ($("log-category").value) q.set("category", $("log-category").value);
    if ($("log-status").value) q.set("status", $("log-status").value);
    if ($("log-model").value.trim()) q.set("model", $("log-model").value.trim());
    return q;
  }

  function routeLabel(ev) {
    const model = ev.model || ev.resolved_model || ev.path;
    return ev.requested_model && ev.requested_model !== model ? ev.requested_model + " → " + model : model;
  }

  function renderLogsTable() {
    const tbl = $("tbl-logs");
    const head = `<thead><tr><th>时间</th><th>Key</th><th>实例</th><th>类别</th><th>模型</th><th>接口</th><th>状态</th><th class="num">耗时</th><th class="num">Tokens</th><th>备注/错误</th></tr></thead>`;
    if (!state.logs.length) {
      tbl.innerHTML = head + `<tbody><tr><td colspan="10" class="empty-cell">暂无匹配的调用记录</td></tr></tbody>`;
      return;
    }
    const body = state.logs.map((ev, idx) => {
      const ok = ev.status >= 200 && ev.status < 400;
      const stBadge = ok ? `<span class="badge badge-ok">${ev.status}</span>` : `<span class="badge badge-danger">${ev.status}</span>`;
      const tokText = ev.usage_known ? `${fmtNum(ev.total_tokens)} (${fmtNum(ev.prompt_tokens)}/${fmtNum(ev.completion_tokens)})` : (ev.media_count ? `媒体×${ev.media_count}` : "-");
      return `<tr data-log-idx="${idx}">
        <td class="muted">${esc(fmtTime(ev.ts))}</td>
        <td>${esc(ev.key_name || ev.key_id)}</td>
        <td><span class="badge badge-info">${esc(ev.instance || "main")}</span></td>
        <td>${esc(ev.category)}</td>
        <td class="mono">${esc(routeLabel(ev))}</td>
        <td class="mono muted">${esc(ev.method)} ${esc(ev.path)}</td>
        <td>${stBadge}</td>
        <td class="num">${fmtLatency(ev.duration_ms)}</td>
        <td class="num mono">${esc(tokText)}</td>
        <td class="muted">${esc(ev.error || (ev.stream ? "SSE" : ""))}</td>
      </tr>`;
    }).join("");
    tbl.innerHTML = head + `<tbody>${body}</tbody>`;
  }

  async function loadAudit() {
    const res = await api("audit?limit=120");
    state.audit = res.audit || [];
    const tbl = $("tbl-audit");
    const head = `<thead><tr><th>时间</th><th>操作者</th><th>动作</th><th>目标</th><th>详情</th></tr></thead>`;
    if (!state.audit.length) {
      tbl.innerHTML = head + `<tbody><tr><td colspan="5" class="empty-cell">暂无管理审计记录</td></tr></tbody>`;
      return;
    }
    const body = state.audit.map((a) => `<tr>
      <td class="muted">${esc(fmtTime(a.ts))}</td>
      <td><strong>${esc(a.actor || "-")}</strong></td>
      <td><span class="badge badge-purple">${esc(a.action || "-")}</span></td>
      <td class="mono">${esc(a.target || "-")}</td>
      <td class="muted mono">${esc(a.detail || "-")}</td>
    </tr>`).join("");
    tbl.innerHTML = head + `<tbody>${body}</tbody>`;
  }

  async function exportLogs(format) {
    const q = buildLogsQueryParams("500");
    q.set("format", format);
    try {
      const res = await fetch("/panel/api/logs/export?" + q.toString(), {
        headers: authHeaders(),
        credentials: "same-origin",
      });
      if (!res.ok) throw new Error("导出失败 HTTP " + res.status);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `g4-usage-${Date.now()}.${format}`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      toast(`已导出 ${format.toUpperCase()}`);
    } catch (err) {
      toast(err.message);
    }
  }

  // Log Detail Modal
  function openLogDetail(ev) {
    if (!ev) return;
    state.detailEvent = ev;
    const hitRate = ev.prompt_tokens > 0 && ev.cached_tokens > 0
      ? ((ev.cached_tokens * 100) / ev.prompt_tokens).toFixed(1) + "%"
      : "0%";
    const items = [
      ["时间", fmtTime(ev.ts), false],
      ["状态码", `${ev.status} ${ev.stream ? "(SSE 流式)" : "(普通)"}`, false],
      ["API Key", `${ev.key_name || ev.key_id} (${ev.key_id})`, false],
      ["命中实例", ev.instance || "main", false],
      ["接口路径", `${ev.method} ${ev.path}`, true],
      ["请求模型", ev.requested_model || "未记录", false],
      ["路由目标", ev.resolved_model || "未记录", false],
      ["权重预设", ev.model_preset || "-", true],
      ["路由方式", [({auto: "自动", exact: "精确权重", family: "家族", model: "指定模型"})[ev.route_mode], ev.affinity_hit && "会话复用", ev.failed_over && "同模型切换"].filter(Boolean).join(" · ") || "-", false],
      ["模型 / 类别", `${ev.model || "-"} · ${ev.category || "-"}`, false],
      ["总耗时", fmtLatency(ev.duration_ms), false],
      ["Tokens (入 / 出 / 缓存)", ev.usage_known ? `${fmtExact(ev.prompt_tokens)} / ${fmtExact(ev.completion_tokens)} / ${fmtExact(ev.cached_tokens)} (命中 ${hitRate})` : "-", true],
      ["请求 / 响应流量", `${fmtBytes(ev.req_bytes)} ↑ / ${fmtBytes(ev.resp_bytes)} ↓`, false],
      ["媒体产出数", String(ev.media_count || 0), false],
    ];
    if (ev.error) {
      items.push(["错误信息", ev.error, true]);
    }
    $("log-detail-body").innerHTML = items.map(([k, v, wide]) =>
      `<div class="detail-item${wide ? " span-2" : ""}"><div class="detail-k">${esc(k)}</div><div class="detail-v mono">${esc(v)}</div></div>`
    ).join("");
    $("log-detail-modal").classList.remove("hidden");
  }

  function closeLogDetail() {
    $("log-detail-modal").classList.add("hidden");
  }

  // Key Create / Edit / Clone Modal
  function openKeyModal(existing, isClone) {
    $("modal-error").classList.add("hidden");
    $("kf-id").value = existing && !isClone ? existing.id : "";
    $("modal-title").textContent = isClone ? "克隆 API Key" : (existing ? "编辑 API Key" : "新建 API Key");
    $("kf-name").value = existing ? (isClone ? existing.name + " (副本)" : existing.name) : "";
    const selectedInstances = new Set(existing ? (existing.instances || []) : []);
    $("kf-instances").querySelectorAll('input[type="checkbox"]').forEach((cb) => {
      cb.checked = selectedInstances.has(cb.value);
    });
    $("kf-models").value = existing ? (existing.allowed_models || []).join(", ") : "";
    $("kf-rpm").value = existing && existing.rate_limit_rpm ? String(existing.rate_limit_rpm) : "";
    $("kf-conc").value = existing && existing.max_concurrent ? String(existing.max_concurrent) : "";
    $("kf-daily-tok").value = existing && existing.daily_token_limit ? String(existing.daily_token_limit) : "";
    $("kf-note").value = existing ? (existing.note || "") : "";
    if (existing && !isClone && existing.expires_at) {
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
    $("kf-name").focus();
  }

  function closeKeyModal() {
    $("key-modal").classList.add("hidden");
  }

  // Connect Wizard Modal
  function openConnectWizard(apiKeyText, label) {
    const origin = window.location.origin.replace(/\/+$/, "");
    $("cw-base-url").value = $("cw-base-url").value || origin;
    $("cw-api-key").value = apiKeyText || state.lastCreatedPlainKey || "sk-g4-YOUR_VIRTUAL_KEY";
    $("connect-subtitle").textContent = label ? `当前 Key：${label}（未展示明文时请替换为你的完整密钥）` : "选择客户端类型，一键复制可直接运行的完整配置";
    renderConnectSnippet();
    $("connect-modal").classList.remove("hidden");
  }

  function closeConnectWizard() {
    $("connect-modal").classList.add("hidden");
  }

  function renderConnectSnippet() {
    const base = ($("cw-base-url").value.trim() || window.location.origin).replace(/\/+$/, "");
    const key = $("cw-api-key").value.trim() || "sk-g4-YOUR_VIRTUAL_KEY";
    const model = $("cw-model").value.trim() || "auto";
    let code = "";
    switch (state.cwClient) {
      case "claude":
        code = `# Claude Code 直连 G4 网关（Anthropic Messages 协议）
export ANTHROPIC_BASE_URL="${base}"
export ANTHROPIC_AUTH_TOKEN="${key}"
export ANTHROPIC_MODEL="${model}"
export ANTHROPIC_SMALL_FAST_MODEL="${model}"

claude`;
        break;
      case "codex":
        code = `# ~/.codex/config.toml
model = "${model}"
model_provider = "g4studio"

[model_providers.g4studio]
name = "G4 Studio Gateway"
base_url = "${base}/v1"
env_key = "G4_API_KEY"
wire_api = "responses"

# 终端执行前导出：
# export G4_API_KEY="${key}"`;
        break;
      case "openwebui":
        code = `# OpenWebUI / Cherry Studio / ChatBox 配置
协议类型：OpenAI Compatible
API Base URL：${base}/v1
API Key：${key}
模型名称：${model}

# 可选请求头（指定单个实例，不填则自动自适应路由 + 故障切换）：
# X-G4-Instance: main`;
        break;
      case "mcp":
        code = `# 1) 写入跨 Agent 多模态全局凭据 ~/.config/comfy-media/.env (chmod 600)
COMFY_MEDIA_BASE_URL=${base}
COMFY_MEDIA_API_KEY=${key}

# 2) 注册到 Claude Code（生图 / 改图 / 视频 / 语音全套 MCP 工具）
claude mcp add --scope user comfy-media -- \\
  python3 ~/.agents/skills/comfy-media/scripts/comfy_media.py mcp`;
        break;
      default:
        code = `# 1) 快速测试流式对话
curl -N "${base}/v1/chat/completions" \\
  -H "Authorization: Bearer ${key}" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${model}",
    "stream": true,
    "messages": [{"role": "user", "content": "你好，介绍一下你自己"}]
  }'

# 2) Python OpenAI SDK
# from openai import OpenAI
# client = OpenAI(base_url="${base}/v1", api_key="${key}")
# resp = client.chat.completions.create(model="${model}", messages=[{"role":"user","content":"Hi"}])`;
    }
    $("cw-code").textContent = code;
  }

  // Playground
  async function loadPlaygroundModels() {
    const inst = $("pg-instance").value;
    const hint = $("pg-models-hint");
    hint.textContent = "正在拉取模型列表…";
    try {
      const q = inst ? "?instance=" + encodeURIComponent(inst) : "";
      const res = await api("models" + q);
      const list = (res.data || []).filter(m => m.task === "chat");
      const ids = [...new Set(list.flatMap(m => [m.id, ...(m.presets || [])]))];
      $("pg-model-list").innerHTML = ids.map(id => '<option value="' + esc(id) + '"></option>').join("");
      if (!$("pg-model").value.trim()) $("pg-model").value = "auto";
      hint.textContent = res.instance + " · " + ids.length + " 个可用对话名称（含权重与 auto）";
    } catch (err) {
      hint.textContent = err.message;
      toast(err.message);
    }
  }

  async function runPlayground() {
    if (reqCtrl.playground.controller) {
      reqCtrl.playground.controller.abort();
    }
    const prompt = $("pg-prompt").value.trim();
    if (!prompt) {
      toast("请输入测试提示词");
      return;
    }
    const controller = new AbortController();
    reqCtrl.playground.controller = controller;

    $("btn-pg-run").disabled = true;
    $("btn-pg-stop").classList.remove("hidden");
    $("pg-status-badge").className = "badge badge-info";
    $("pg-status-badge").textContent = "流式生成中…";
    $("pg-output").textContent = "";
    $("pg-reasoning-text").textContent = "";
    $("pg-reasoning-wrap").classList.add("hidden");
    $("pg-m-inst").textContent = "...";
    $("pg-model-route").textContent = "";
    $("pg-m-ttft").textContent = "...";
    $("pg-m-tps").textContent = "...";
    $("pg-m-total").textContent = "...";
    $("pg-m-tok").textContent = "...";

    const payload = {
      instance: $("pg-instance").value,
      model: $("pg-model").value.trim() || "auto",
      system: $("pg-system").value.trim(),
      prompt,
      max_tokens: Number($("pg-max-tokens").value || 512),
      temperature: Number($("pg-temp").value || 0.7),
    };

    const t0 = performance.now();
    let firstTokenAt = 0;
    let chunkCount = 0;
    let outText = "";
    let reasonText = "";
    let usage = null;

    try {
      const res = await fetch("/panel/api/playground/chat", {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        credentials: "same-origin",
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      const hitInst = res.headers.get("X-G4-Instance") || payload.instance || "auto";
      $("pg-m-inst").textContent = hitInst;
      if (res.ok) $("pg-model-route").textContent = [payload.model, res.headers.get("X-G4-Served-Model") || res.headers.get("X-G4-Resolved-Model"), res.headers.get("X-G4-Model-Preset")].filter(Boolean).join(" → ");

      const ct = (res.headers.get("Content-Type") || "").toLowerCase();
      if (!res.ok || ct.includes("application/json")) {
        const errData = await res.json().catch(() => ({ error: "HTTP " + res.status }));
        throw new Error(errData.error?.message || errData.error || "测速失败 (" + res.status + ")");
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, idx).trim();
          buf = buf.slice(idx + 1);
          if (!line.startsWith("data:")) continue;
          const dataStr = line.slice(5).trim();
          if (!dataStr || dataStr === "[DONE]") continue;
          let obj;
          try { obj = JSON.parse(dataStr); } catch (_) { continue; }
          if (obj.usage) usage = obj.usage;
          const choice = obj.choices && obj.choices[0];
          const delta = choice && choice.delta;
          if (delta) {
            if (delta.reasoning_content) {
              if (!firstTokenAt) firstTokenAt = performance.now();
              chunkCount++;
              reasonText += delta.reasoning_content;
              $("pg-reasoning-wrap").classList.remove("hidden");
              $("pg-reasoning-text").textContent = reasonText;
            }
            if (delta.content) {
              if (!firstTokenAt) firstTokenAt = performance.now();
              chunkCount++;
              outText += delta.content;
              $("pg-output").textContent = outText;
            }
          }
          const now = performance.now();
          if (firstTokenAt) {
            $("pg-m-ttft").textContent = Math.round(firstTokenAt - t0) + "ms";
            const genSec = Math.max(0.05, (now - firstTokenAt) / 1000);
            const estTok = (usage && usage.completion_tokens) || chunkCount;
            $("pg-m-tps").textContent = (estTok / genSec).toFixed(1) + " tok/s";
          }
          $("pg-m-total").textContent = fmtLatency(now - t0);
        }
      }

      const elapsedMs = performance.now() - t0;
      $("pg-m-total").textContent = fmtLatency(elapsedMs);
      if (usage) {
        const pt = usage.prompt_tokens || 0;
        const ctTok = usage.completion_tokens || chunkCount;
        $("pg-m-tok").textContent = `${pt} / ${ctTok}`;
        if (firstTokenAt && ctTok > 0) {
          const genSec = Math.max(0.05, (performance.now() - firstTokenAt) / 1000);
          $("pg-m-tps").textContent = (ctTok / genSec).toFixed(1) + " tok/s";
        }
      } else {
        $("pg-m-tok").textContent = `~${chunkCount} chunks`;
      }
      if (!outText && !reasonText) {
        $("pg-output").textContent = "(上游返回空内容)";
      }
      $("pg-status-badge").className = "badge badge-ok";
      $("pg-status-badge").textContent = "完成";
    } catch (err) {
      if (isAbortError(err)) {
        $("pg-status-badge").className = "badge badge-warn";
        $("pg-status-badge").textContent = "已停止";
      } else {
        $("pg-status-badge").className = "badge badge-danger";
        $("pg-status-badge").textContent = "失败";
        $("pg-output").textContent = "错误：" + err.message;
        toast(err.message);
      }
    } finally {
      if (reqCtrl.playground.controller === controller) reqCtrl.playground.controller = null;
      $("btn-pg-run").disabled = false;
      $("btn-pg-stop").classList.add("hidden");
    }
  }

  // Command Palette (⌘K / Ctrl+K)
  function buildCommandItems(query) {
    const q = (query || "").trim().toLowerCase();
    const base = [
      { title: "前往：总览指挥台", group: "导航", run: () => switchTab("overview") },
      { title: "前往：集群与路由节点", group: "导航", run: () => switchTab("fleet") },
      { title: "前往：密钥与接入管理", group: "导航", run: () => switchTab("keys") },
      { title: "前往：在线流式测速台", group: "导航", run: () => switchTab("playground") },
      { title: "前往：API 调用明细", group: "导航", run: () => { state.logsMode = "usage"; syncLogsModeUI(); switchTab("logs"); } },
      { title: "前往：管理审计日志", group: "导航", run: () => { state.logsMode = "audit"; syncLogsModeUI(); switchTab("logs"); } },
      { title: "新建 API Key", group: "操作", run: () => { switchTab("keys"); openKeyModal(null, false); } },
      { title: "打开客户端一键接入向导", group: "操作", run: () => openConnectWizard("", "") },
      { title: "导出当前调用日志 (CSV)", group: "操作", run: () => exportLogs("csv") },
      { title: "刷新全部面板数据", group: "操作", run: () => loadAll().then(() => toast("已刷新")).catch((e) => toast(e.message)) },
      { title: `切换主题（当前：${state.theme === "dark" ? "暗色" : "浅色"}）`, group: "外观", run: () => applyTheme(state.theme === "dark" ? "light" : "dark") },
    ];
    for (const n of state.fleetNodes) {
      base.push({
        title: `实例 ${n.name} · 在测速台测试`,
        group: "实例",
        run: () => {
          $("pg-instance").value = n.name;
          switchTab("playground");
        },
      });
    }
    for (const k of state.keys) {
      base.push({
        title: `Key：${k.name} (${k.prefix}) · 查看用量`,
        group: "密钥",
        run: () => {
          state.ovKey = k.id;
          $("ov-key").value = k.id;
          switchTab("overview");
        },
      });
    }
    if (!q) return base;
    return base.filter((item) => item.title.toLowerCase().includes(q) || item.group.toLowerCase().includes(q));
  }

  function renderCmdK() {
    const items = buildCommandItems($("cmdk-input").value);
    state.cmdkItems = items;
    if (state.cmdkIdx >= items.length) state.cmdkIdx = 0;
    const list = $("cmdk-list");
    if (!items.length) {
      list.innerHTML = '<div class="empty-cell">无匹配命令</div>';
      return;
    }
    list.innerHTML = items.map((it, idx) =>
      `<button class="cmdk-item${idx === state.cmdkIdx ? " active" : ""}" data-cmdk-idx="${idx}" type="button">
        <span>${esc(it.title)}</span>
        <span class="cmdk-group">${esc(it.group)}</span>
      </button>`
    ).join("");
  }

  function openCmdK() {
    state.cmdkIdx = 0;
    $("cmdk-input").value = "";
    renderCmdK();
    $("cmdk-modal").classList.remove("hidden");
    $("cmdk-input").focus();
  }

  function closeCmdK() {
    $("cmdk-modal").classList.add("hidden");
  }

  function syncLogsModeUI() {
    $("logs-mode-group").querySelectorAll(".seg").forEach((b) => b.classList.toggle("active", b.dataset.lmode === state.logsMode));
    $("logs-usage-tools").classList.toggle("hidden", state.logsMode !== "usage");
    $("logs-usage-card").classList.toggle("hidden", state.logsMode !== "usage");
    $("logs-audit-card").classList.toggle("hidden", state.logsMode !== "audit");
  }

  function switchTab(tabName) {
    state.tab = tabName;
    document.querySelectorAll(".tab").forEach((b) => {
      const active = b.dataset.tab === tabName;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("hidden", p.id !== "tab-" + tabName));
    if (tabName === "overview") loadOverview().catch((e) => toast(e.message));
    if (tabName === "fleet") loadFleet().catch((e) => toast(e.message));
    if (tabName === "keys") loadKeys().catch((e) => toast(e.message));
    if (tabName === "logs") loadLogsOrAudit().catch((e) => toast(e.message));
  }

  // Event Bindings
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
    loadAll().then(() => toast("已刷新全部数据")).catch((e) => toast(e.message));
  });
  $("btn-refresh-fleet").addEventListener("click", () => {
    loadFleet().then(() => toast("集群状态已更新")).catch((e) => toast(e.message));
  });

  $("btn-theme").addEventListener("click", () => {
    applyTheme(state.theme === "dark" ? "light" : "dark");
    toast(state.theme === "dark" ? "已切换深色主题" : "已切换浅色主题");
  });

  $("btn-live-toggle").addEventListener("click", () => {
    state.livePaused = !state.livePaused;
    if (state.livePaused) {
      stopLiveStream();
      toast("已暂停实时 SSE 推流");
    } else {
      startLiveStream();
      toast("已恢复实时 SSE 推流");
    }
  });

  $("btn-clear-pulse").addEventListener("click", () => {
    state.liveFeed = [];
    renderLiveFeed();
  });

  $("live-feed").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-live-idx]");
    if (!btn) return;
    const ev = state.liveFeed[Number(btn.dataset.liveIdx)];
    if (ev) openLogDetail(ev);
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

  $("chart-style-group").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-style]");
    if (!btn) return;
    state.chartStyle = btn.dataset.style;
    $("chart-style-group").querySelectorAll(".seg").forEach((b) => b.classList.toggle("active", b === btn));
    if (state.overview) renderTrendChart(state.overview.series || []);
  });

  $("trend-chart").addEventListener("mouseover", (e) => {
    const hit = e.target.closest("[data-chart-idx]");
    if (!hit || !state.overview || !state.overview.series) return;
    const b = state.overview.series[Number(hit.dataset.chartIdx)];
    if (b) $("chart-inspect").textContent = formatBucketInspect(b);
  });
  $("trend-chart").addEventListener("click", (e) => {
    const hit = e.target.closest("[data-chart-idx]");
    if (!hit || !state.overview || !state.overview.series) return;
    const b = state.overview.series[Number(hit.dataset.chartIdx)];
    if (b) $("chart-inspect").textContent = formatBucketInspect(b);
  });

  $("ov-instance").addEventListener("change", (e) => {
    state.ovInstance = e.target.value;
    loadOverview().catch((err) => toast(err.message));
  });
  $("ov-key").addEventListener("change", (e) => {
    state.ovKey = e.target.value;
    loadOverview().catch((err) => toast(err.message));
  });

  $("fleet-grid").addEventListener("click", (e) => {
    const testBtn = e.target.closest("[data-fleet-test]");
    if (testBtn) {
      $("pg-instance").value = testBtn.dataset.fleetTest;
      switchTab("playground");
      return;
    }
    const logBtn = e.target.closest("[data-fleet-logs]");
    if (logBtn) {
      $("log-instance").value = logBtn.dataset.fleetLogs;
      state.logsMode = "usage";
      syncLogsModeUI();
      switchTab("logs");
    }
  });

  $("logs-mode-group").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-lmode]");
    if (!btn) return;
    state.logsMode = btn.dataset.lmode;
    syncLogsModeUI();
    loadLogsOrAudit().catch((err) => toast(err.message));
  });

  ["log-key", "log-instance", "log-category", "log-status"].forEach((id) => {
    $(id).addEventListener("change", () => loadLogs().catch((e) => toast(e.message)));
  });
  let modelDebounce;
  $("log-model").addEventListener("input", () => {
    clearTimeout(modelDebounce);
    modelDebounce = setTimeout(() => loadLogs().catch((e) => toast(e.message)), 250);
  });

  $("btn-export-csv").addEventListener("click", () => exportLogs("csv"));
  $("btn-export-json").addEventListener("click", () => exportLogs("json"));

  $("tbl-logs").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-log-idx]");
    if (!tr) return;
    const ev = state.logs[Number(tr.dataset.logIdx)];
    if (ev) openLogDetail(ev);
  });
  $("btn-close-log-detail").addEventListener("click", closeLogDetail);
  $("btn-detail-ok").addEventListener("click", closeLogDetail);
  $("btn-detail-filter-key").addEventListener("click", () => {
    if (state.detailEvent) {
      const kid = state.detailEvent.key_id;
      ensureSelectOption($("log-key"), kid, state.detailEvent.key_name);
      $("log-key").value = kid;
      closeLogDetail();
      state.logsMode = "usage";
      syncLogsModeUI();
      switchTab("logs");
    }
  });
  $("btn-detail-filter-model").addEventListener("click", () => {
    if (state.detailEvent) {
      $("log-model").value = state.detailEvent.model || "";
      closeLogDetail();
      state.logsMode = "usage";
      syncLogsModeUI();
      switchTab("logs");
    }
  });

  $("tbl-key-stats").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-drill-key]");
    if (!btn) return;
    const kid = btn.dataset.drillKey;
    const klabel = btn.dataset.drillLabel || "";
    ensureSelectOption($("log-key"), kid, klabel);
    $("log-key").value = kid;
    state.logsMode = "usage";
    syncLogsModeUI();
    switchTab("logs");
  });

  $("tbl-keys").addEventListener("click", async (e) => {
    const connectBtn = e.target.closest("[data-key-connect]");
    if (connectBtn) {
      const k = state.keys.find((x) => x.id === connectBtn.dataset.keyConnect);
      openConnectWizard("", k ? `${k.name} (${k.prefix})` : "");
      return;
    }
    const usageBtn = e.target.closest("[data-key-usage]");
    if (usageBtn) {
      state.ovKey = usageBtn.dataset.keyUsage;
      $("ov-key").value = state.ovKey;
      switchTab("overview");
      return;
    }
    const rotateBtn = e.target.closest("[data-key-rotate]");
    if (rotateBtn) {
      const id = rotateBtn.dataset.keyRotate;
      if (!confirm("确定轮换此 API Key 的密钥吗？旧密钥将立即失效，原有权限与历史用量统计会被完整保留。")) return;
      try {
        const res = await api("keys/" + encodeURIComponent(id) + "/rotate", { method: "POST" });
        state.lastCreatedPlainKey = res.key;
        $("new-key-banner-title").textContent = `密钥「${res.name}」已轮换（旧密钥已立即作废，请保存新密钥）：`;
        $("new-key-value").textContent = res.key;
        $("new-key-banner").classList.remove("hidden");
        toast("密钥已轮换");
        await loadKeys();
      } catch (err) { toast(err.message); }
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
      if (k) openKeyModal(k, false);
      return;
    }
    const cloneBtn = e.target.closest("[data-key-clone]");
    if (cloneBtn) {
      const k = state.keys.find((x) => x.id === cloneBtn.dataset.keyClone);
      if (k) openKeyModal(k, true);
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

  $("btn-open-create").addEventListener("click", () => openKeyModal(null, false));
  $("btn-open-connect-generic").addEventListener("click", () => openConnectWizard("", ""));
  $("btn-close-modal").addEventListener("click", closeKeyModal);
  $("btn-cancel-modal").addEventListener("click", closeKeyModal);

  $("btn-copy-new-key").addEventListener("click", () => copyText($("new-key-value").textContent));
  $("btn-connect-new-key").addEventListener("click", () => openConnectWizard($("new-key-value").textContent, "刚生成的密钥"));

  $("btn-close-connect").addEventListener("click", closeConnectWizard);
  $("cw-client-group").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-client]");
    if (!btn) return;
    state.cwClient = btn.dataset.client;
    $("cw-client-group").querySelectorAll(".seg").forEach((b) => b.classList.toggle("active", b === btn));
    renderConnectSnippet();
  });
  ["cw-base-url", "cw-api-key", "cw-model"].forEach((id) => {
    $(id).addEventListener("input", renderConnectSnippet);
  });
  $("btn-copy-cw").addEventListener("click", () => copyText($("cw-code").textContent, "配置代码已复制"));

  $("key-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const id = $("kf-id").value;
    const name = $("kf-name").value.trim();
    const instances = Array.from($("kf-instances").querySelectorAll('input[type="checkbox"]:checked')).map((c) => c.value);
    const caps = Array.from($("kf-caps").querySelectorAll('input[type="checkbox"]:checked')).map((c) => c.value);
    const models = $("kf-models").value.split(",").map((s) => s.trim()).filter(Boolean);
    const rpm = Math.max(0, parseInt($("kf-rpm").value || "0", 10) || 0);
    const maxConc = Math.max(0, parseInt($("kf-conc").value || "0", 10) || 0);
    const dailyTok = Math.max(0, parseInt($("kf-daily-tok").value || "0", 10) || 0);
    const expRaw = $("kf-expires").value;
    const note = $("kf-note").value.trim();

    const payload = {
      name,
      instances,
      allowed_capabilities: caps,
      allowed_models: models,
      rate_limit_rpm: rpm,
      max_concurrent: maxConc,
      daily_token_limit: dailyTok,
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
        state.lastCreatedPlainKey = res.key;
        $("new-key-banner-title").textContent = "新密钥已生成（仅展示一次，请立即保存）：";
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

  // Playground events
  $("btn-pg-load-models").addEventListener("click", loadPlaygroundModels);
  $("btn-pg-run").addEventListener("click", runPlayground);
  $("btn-pg-stop").addEventListener("click", () => {
    if (reqCtrl.playground.controller) reqCtrl.playground.controller.abort();
  });
  $("pg-prompt").addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      runPlayground();
    }
  });
  document.querySelectorAll("[data-pg-preset]").forEach((chip) => {
    chip.addEventListener("click", () => {
      const p = chip.dataset.pgPreset;
      if (p === "ping") {
        $("pg-prompt").value = "仅回复 OK 和当前你使用的模型特性（不超过 25 字）。";
        $("pg-max-tokens").value = "64";
      } else if (p === "code") {
        $("pg-prompt").value = "用 Go 标准库写一个线程安全的泛型 LRU Cache，支持 Get/Put/Len，并给出复杂度说明。";
        $("pg-max-tokens").value = "1024";
      } else if (p === "reason") {
        $("pg-prompt").value = "有 3 个标错标签的箱子（苹果、橙子、混合），只能从其中一个箱子摸出 1 个水果，如何仅凭一次摸取就纠正全部 3 个标签？请简明推理。";
        $("pg-max-tokens").value = "512";
      }
    });
  });

  // Command Palette events
  $("btn-cmdk").addEventListener("click", openCmdK);
  $("cmdk-input").addEventListener("input", () => {
    state.cmdkIdx = 0;
    renderCmdK();
  });
  $("cmdk-list").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-cmdk-idx]");
    if (!btn) return;
    const item = state.cmdkItems[Number(btn.dataset.cmdkIdx)];
    closeCmdK();
    if (item && item.run) item.run();
  });
  $("cmdk-modal").addEventListener("click", (e) => {
    if (e.target === $("cmdk-modal")) closeCmdK();
  });

  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      if ($("app-view").classList.contains("hidden")) return;
      e.preventDefault();
      if ($("cmdk-modal").classList.contains("hidden")) openCmdK();
      else closeCmdK();
      return;
    }
    if (!$("cmdk-modal").classList.contains("hidden")) {
      if (e.key === "Escape") {
        e.preventDefault();
        closeCmdK();
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        if (state.cmdkItems.length) {
          state.cmdkIdx = (state.cmdkIdx + 1) % state.cmdkItems.length;
          renderCmdK();
        }
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        if (state.cmdkItems.length) {
          state.cmdkIdx = (state.cmdkIdx - 1 + state.cmdkItems.length) % state.cmdkItems.length;
          renderCmdK();
        }
      } else if (e.key === "Enter") {
        e.preventDefault();
        const item = state.cmdkItems[state.cmdkIdx];
        closeCmdK();
        if (item && item.run) item.run();
      }
      return;
    }
    if (e.key === "Escape") {
      closeKeyModal();
      closeConnectWizard();
      closeLogDetail();
    }
  });

  initAuth();
})();
