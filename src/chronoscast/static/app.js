(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const CURRENCY_SYMBOLS = { USD: "$", EUR: "E", GBP: "£", AUD: "A$", CAD: "C$" };

  const state = {
    forecast: null,
    mpcResult: null,
    calibration: null,
    scenarios: [],
    horizonHours: 48,
    timezone: "UTC",
    haPvForecastEntity: "",
    exportTariffPerKwh: 0.08,
    standingChargePerDay: 0.45,
    csvUploadId: null,
    csvFilename: "",
    showBaseline: false,
    showPv: true,
    showNet: false,
    showTariff: false,
    showEvents: true,
    chartPoints: [],
    chartGeom: null,
    activeChartIdx: -1,
    sortKey: "time",
    sortDir: "asc",
    tableFilter: "",
    haYamlLoaded: false,
  };

  const els = {
    metaColorScheme: document.querySelector('meta[name="color-scheme"]'),
    mainHeading: document.getElementById("main-heading"),
    pageSubtitle: document.getElementById("page-subtitle"),
    navBadgeHorizon: document.getElementById("nav-badge-horizon"),
    navBadgeMpc: document.getElementById("nav-badge-mpc"),
    navBadgeCal: document.getElementById("nav-badge-cal"),
    navBadgeRows: document.getElementById("nav-badge-rows"),
    sideMetaEntity: document.getElementById("side-meta-entity"),
    sideMetaModel: document.getElementById("side-meta-model"),
    sideMetaTz: document.getElementById("side-meta-tz"),
    shortcutsBtn: document.getElementById("shortcuts-btn"),
    shortcutsPopover: document.getElementById("shortcuts-popover"),
    shortcutsCloseBtn: document.getElementById("shortcuts-close-btn"),
    calCovRing: document.getElementById("cal-cov-ring"),
    themeToggleBtn: document.getElementById("theme-toggle-btn"),
    statusPillBtn: document.getElementById("status-pill-btn"),
    statusPillText: document.getElementById("status-pill-text"),
    popHealth: document.getElementById("pop-health"),
    popVersion: document.getElementById("pop-version"),
    popModel: document.getElementById("pop-model"),
    popDevice: document.getElementById("pop-device"),
    popVram: document.getElementById("pop-vram"),
    popLatency: document.getElementById("pop-latency"),
    popWeather: document.getElementById("pop-weather"),
    settingsOpenBtn: document.getElementById("settings-open-btn"),
    settingsDialog: document.getElementById("settings-dialog"),
    settingsCloseBtn: document.getElementById("settings-close-btn"),
    settingsCancelBtn: document.getElementById("settings-cancel-btn"),
    settingsForm: document.getElementById("settings-form"),
    testConnectionsBtn: document.getElementById("test-connections-btn"),
    connTestResults: document.getElementById("conn-test-results"),
    settingsStatus: document.getElementById("settings-status"),
    cfgTheme: document.getElementById("cfg-theme"),
    cfgModelId: document.getElementById("cfg-model-id"),
    cfgDevice: document.getElementById("cfg-device"),
    cfgHaUrl: document.getElementById("cfg-ha-url"),
    cfgHaToken: document.getElementById("cfg-ha-token"),
    cfgHaTariffEntity: document.getElementById("cfg-ha-tariff-entity"),
    cfgHaPvEntity: document.getElementById("cfg-ha-pv-entity"),
    cfgEmhassUrl: document.getElementById("cfg-emhass-url"),
    cfgOllamaUrl: document.getElementById("cfg-ollama-url"),
    cfgOllamaModel: document.getElementById("cfg-ollama-model"),
    cfgLat: document.getElementById("cfg-lat"),
    cfgLon: document.getElementById("cfg-lon"),
    cfgTimezone: document.getElementById("cfg-timezone"),
    cfgTimezoneCustom: document.getElementById("cfg-timezone-custom"),
    cfgTariffProfile: document.getElementById("cfg-tariff-profile"),
    cfgTariffRate: document.getElementById("cfg-tariff-rate"),
    cfgExportRate: document.getElementById("cfg-export-rate"),
    cfgStandingCharge: document.getElementById("cfg-standing-charge"),
    cfgPvDampening: document.getElementById("cfg-pv-dampening"),
    cfgCurrency: document.getElementById("cfg-currency"),
    cfgConformal: document.getElementById("cfg-conformal"),
    heroTierPill: document.getElementById("hero-tier-pill"),
    heroTierText: document.getElementById("hero-tier-text"),
    heroSourceBadge: document.getElementById("hero-source-badge"),
    heroCurrentRate: document.getElementById("hero-current-rate"),
    heroPlungeBadge: document.getElementById("hero-plunge-badge"),
    heroRateSub: document.getElementById("hero-rate-sub"),
    heroCheapCountdown: document.getElementById("hero-cheap-countdown"),
    heroCheapSpan: document.getElementById("hero-cheap-span"),
    heroCheapDetail: document.getElementById("hero-cheap-detail"),
    heroPeakCountdown: document.getElementById("hero-peak-countdown"),
    heroPeakSpan: document.getElementById("hero-peak-span"),
    heroPeakDetail: document.getElementById("hero-peak-detail"),
    heroBillLabel: document.getElementById("hero-bill-label"),
    heroSavingsPill: document.getElementById("hero-savings-pill"),
    heroNetBill: document.getElementById("hero-net-bill"),
    heroBillBreakdown: document.getElementById("hero-bill-breakdown"),
    form: document.getElementById("forecast-form"),
    scenarioInput: document.getElementById("scenario-input"),
    toggleSaveBtn: document.getElementById("toggle-save-btn"),
    saveInlineRow: document.getElementById("save-inline-row"),
    scenarioNameInput: document.getElementById("scenario-name-input"),
    saveScenarioBtn: document.getElementById("save-scenario-btn"),
    cancelSaveBtn: document.getElementById("cancel-save-btn"),
    savedScenariosList: document.getElementById("saved-scenarios-list"),
    resetScenarioBtn: document.getElementById("reset-scenario-btn"),
    optionsSummary: document.getElementById("options-summary"),
    resolutionSelect: document.getElementById("resolution-select"),
    modelSelect: document.getElementById("model-select"),
    tariffProfileSelect: document.getElementById("tariff-profile-select"),
    tariffInput: document.getElementById("tariff-input"),
    entityInput: document.getElementById("entity-input"),
    sourceSelect: document.getElementById("source-select"),
    pvDampeningInput: document.getElementById("pv-dampening-input"),
    pvDampeningOut: document.getElementById("pv-dampening-out"),
    conformalCheckbox: document.getElementById("conformal-checkbox"),
    runBtn: document.getElementById("run-btn"),
    csvDropzone: document.getElementById("csv-dropzone"),
    csvFileInput: document.getElementById("csv-file-input"),
    csvUploadStatus: document.getElementById("csv-upload-status"),
    statementsBar: document.getElementById("statements-bar"),
    statementsList: document.getElementById("statements-list"),
    statementsCount: document.getElementById("statements-count"),
    horizonButtons: Array.from(document.querySelectorAll(".seg-btn[data-horizon]")),
    toggleBaseline: document.getElementById("toggle-baseline"),
    togglePv: document.getElementById("toggle-pv"),
    toggleNet: document.getElementById("toggle-net"),
    toggleTariff: document.getElementById("toggle-tariff"),
    toggleEvents: document.getElementById("toggle-events"),
    legendBaseline: document.getElementById("legend-baseline"),
    legendPv: document.getElementById("legend-pv"),
    legendNet: document.getElementById("legend-net"),
    legendTariff: document.getElementById("legend-tariff"),
    chartStage: document.getElementById("chart-stage"),
    chartSvg: document.getElementById("fan-chart"),
    chartTooltip: document.getElementById("chart-tooltip"),
    chartSubtitle: document.getElementById("chart-subtitle"),
    kpiSteeredKwh: document.getElementById("kpi-steered-kwh"),
    kpiSteeredBand: document.getElementById("kpi-steered-band"),
    kpiDeltaKwh: document.getElementById("kpi-delta-kwh"),
    kpiDeltaPct: document.getElementById("kpi-delta-pct"),
    kpiPeakKw: document.getElementById("kpi-peak-kw"),
    kpiPeakTime: document.getElementById("kpi-peak-time"),
    kpiPvKwh: document.getElementById("kpi-pv-kwh"),
    kpiNetKwh: document.getElementById("kpi-net-kwh"),
    aggregatesGrid: document.getElementById("aggregates-grid"),
    calMae: document.getElementById("cal-mae"),
    calRmse: document.getElementById("cal-rmse"),
    calCoverage: document.getElementById("cal-coverage"),
    calSkill: document.getElementById("cal-skill"),
    calSparkline: document.getElementById("cal-sparkline"),
    calSparkSummary: document.getElementById("cal-spark-summary"),
    calRunsBody: document.getElementById("cal-runs-body"),
    calModeBadge: document.getElementById("cal-mode-badge"),
    runBacktestBtn: document.getElementById("run-backtest-btn"),
    scoreRunsBtn: document.getElementById("score-runs-btn"),
    refreshCalBtn: document.getElementById("refresh-cal-btn"),
    tableTimeHeader: document.getElementById("table-time-header"),
    hafoMeta: document.getElementById("hafo-meta"),
    hafoJson: document.getElementById("hafo-json"),
    emhassMeta: document.getElementById("emhass-meta"),
    emhassJson: document.getElementById("emhass-json"),
    haYamlView: document.getElementById("ha-yaml-view"),
    tableFilterInput: document.getElementById("table-filter-input"),
    tableRowCount: document.getElementById("table-row-count"),
    hourlyBody: document.getElementById("hourly-body"),
    downloadJsonBtn: document.getElementById("download-json-btn"),
    downloadCsvBtn: document.getElementById("download-csv-btn"),
    publishHafoBtn: document.getElementById("publish-hafo-btn"),
    publishEmhassBtn: document.getElementById("publish-emhass-btn"),
    mpcSolverBadge: document.getElementById("mpc-solver-badge"),
    mpcContextMeta: document.getElementById("mpc-context-meta"),
    mpcUnavailableBanner: document.getElementById("mpc-unavailable-banner"),
    runMpcBtn: document.getElementById("run-mpc-btn"),
    mpcKpiOptCost: document.getElementById("mpc-kpi-opt-cost"),
    mpcKpiBaseCost: document.getElementById("mpc-kpi-base-cost"),
    mpcKpiSavings: document.getElementById("mpc-kpi-savings"),
    mpcKpiFinalSoc: document.getElementById("mpc-kpi-final-soc"),
    mpcKpiMaxReserve: document.getElementById("mpc-kpi-max-reserve"),
    mpcBatteryCapacity: document.getElementById("mpc-battery-capacity"),
    mpcSocInit: document.getElementById("mpc-soc-init"),
    mpcSocMin: document.getElementById("mpc-soc-min"),
    mpcSocMax: document.getElementById("mpc-soc-max"),
    mpcMaxCharge: document.getElementById("mpc-max-charge"),
    mpcMaxDischarge: document.getElementById("mpc-max-discharge"),
    mpcUncertaintyMode: document.getElementById("mpc-uncertainty-mode"),
    mpcChanceAlpha: document.getElementById("mpc-chance-alpha"),
    mpcEvEnabled: document.getElementById("mpc-ev-enabled"),
    mpcEvFields: document.getElementById("mpc-ev-fields"),
    mpcEvCapacity: document.getElementById("mpc-ev-capacity"),
    mpcEvInitSoc: document.getElementById("mpc-ev-init-soc"),
    mpcEvTargetSoc: document.getElementById("mpc-ev-target-soc"),
    mpcEvMaxKw: document.getElementById("mpc-ev-max-kw"),
    mpcEvDeparture: document.getElementById("mpc-ev-departure"),
    mpcDefEnabled: document.getElementById("mpc-def-enabled"),
    mpcDefFields: document.getElementById("mpc-def-fields"),
    mpcDefName: document.getElementById("mpc-def-name"),
    mpcDefPower: document.getElementById("mpc-def-power"),
    mpcDefDuration: document.getElementById("mpc-def-duration"),
    mpcDefStart: document.getElementById("mpc-def-start"),
    mpcDefEnd: document.getElementById("mpc-def-end"),
    mpcDefBinary: document.getElementById("mpc-def-binary"),
    mpcChartSvg: document.getElementById("mpc-chart"),
    mpcChartSubtitle: document.getElementById("mpc-chart-subtitle"),
    publishMpcBtn: document.getElementById("publish-mpc-btn"),
    mpcHaMeta: document.getElementById("mpc-ha-meta"),
    mpcHaJson: document.getElementById("mpc-ha-json"),
    mpcMqttJson: document.getElementById("mpc-mqtt-json"),
    mpcEmhassJson: document.getElementById("mpc-emhass-json"),
    actionBanner: document.getElementById("action-banner"),
  };

  function svgEl(tag, attrs = {}, text = null) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [key, val] of Object.entries(attrs)) {
      node.setAttribute(key, String(val));
    }
    if (text !== null) {
      node.textContent = text;
    }
    return node;
  }

  function currencyPrefix(code) {
    return CURRENCY_SYMBOLS[code] || `${code || "USD"} `;
  }

  function formatMoney(amount, currency = "USD", decimals = 2) {
    const num = Number(amount || 0);
    const sign = num < 0 ? "-" : "";
    return `${sign}${currencyPrefix(currency)}${Math.abs(num).toFixed(decimals)}`;
  }

  function activeTimeZone() {
    return state.forecast?.tariff?.timezone || state.timezone || "UTC";
  }

  function resolveTimeZone(tzName) {
    const raw = (tzName || "UTC").trim();
    if (!raw || raw.toUpperCase() === "UTC") return "UTC";
    const candidate = raw.toLowerCase() === "local"
      ? (Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC")
      : raw;
    try {
      new Intl.DateTimeFormat("en-US", { timeZone: candidate });
      return candidate;
    } catch {
      return "UTC";
    }
  }

  function getTimeZoneShort(tzName, date = new Date()) {
    const tz = resolveTimeZone(tzName);
    if (tz === "UTC") return "UTC";
    try {
      const parts = new Intl.DateTimeFormat("en-US", {
        timeZone: tz,
        timeZoneName: "short",
      }).formatToParts(date);
      const found = parts.find((p) => p.type === "timeZoneName");
      return found ? found.value : tz;
    } catch {
      return "UTC";
    }
  }

  function formatTzShort(isoStr, tzName = activeTimeZone()) {
    const dt = new Date(isoStr);
    if (Number.isNaN(dt.getTime())) {
      return String(isoStr || "--").slice(0, 16);
    }
    const tz = resolveTimeZone(tzName);
    const parts = new Intl.DateTimeFormat("en-US", {
      timeZone: tz,
      month: "short",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      hourCycle: "h23",
    }).formatToParts(dt);
    const get = (type) => parts.find((p) => p.type === type)?.value || "";
    return `${get("month")} ${get("day")} ${get("hour")}:${get("minute")}`;
  }

  function formatTzTimeOnly(isoStr, tzName = activeTimeZone()) {
    const dt = new Date(isoStr);
    if (Number.isNaN(dt.getTime())) {
      return String(isoStr || "--").slice(11, 16);
    }
    const tz = resolveTimeZone(tzName);
    const parts = new Intl.DateTimeFormat("en-US", {
      timeZone: tz,
      hour: "2-digit",
      minute: "2-digit",
      hourCycle: "h23",
    }).formatToParts(dt);
    const get = (type) => parts.find((p) => p.type === type)?.value || "";
    return `${get("hour")}:${get("minute")}`;
  }

  function formatCountdown(minutes) {
    const mins = Math.round(Number(minutes || 0));
    if (mins <= 0) return "Active";
    const h = Math.floor(mins / 60);
    const m = mins % 60;
    if (h === 0) return `In ${m}m`;
    if (m === 0) return `In ${h}h`;
    return `In ${h}h ${m}m`;
  }

  let bannerTimer = null;

  function showBanner(message, isError = false, targetEl = els.actionBanner) {
    if (!targetEl) return;
    targetEl.hidden = false;
    targetEl.textContent = message;
    targetEl.classList.toggle("is-ok", !isError);
    targetEl.classList.toggle("is-err", isError);
    if (targetEl === els.actionBanner) {
      clearTimeout(bannerTimer);
      bannerTimer = setTimeout(() => {
        targetEl.hidden = true;
      }, isError ? 6000 : 3500);
    }
  }

  function setLoading(isLoading) {
    els.runBtn.disabled = isLoading;
    const label = els.runBtn.querySelector(".btn-label");
    if (label) {
      label.textContent = isLoading ? "Running..." : "Run";
    }
  }

  function updateOptionsSummary() {
    const step = `${els.resolutionSelect.value || "60"}m`;
    const modelShort = (els.modelSelect.value || "chronos-3-base").replace("amazon/", "");
    const tariffMap = { tou_peak_offpeak: "TOU", dynamic_spot: "Spot", flat: "Flat" };
    const tariffLabel = tariffMap[els.tariffProfileSelect.value] || "TOU";
    const srcMap = { demo: "Demo 14d", live: "Live HA", csv: state.csvFilename || "CSV" };
    const srcLabel = srcMap[els.sourceSelect.value] || "Demo 14d";
    const pv = Number(els.pvDampeningInput.value || 1).toFixed(1);
    const conf = els.conformalCheckbox.checked ? " · Conformal" : "";
    els.optionsSummary.textContent = `Options · ${step} · ${modelShort} · ${tariffLabel} · ${srcLabel} · PV ${pv}x${conf}`;
  }

  function syncLegendVisibility() {
    els.legendBaseline.hidden = !state.showBaseline;
    els.legendPv.hidden = !state.showPv;
    els.legendNet.hidden = !state.showNet;
    els.legendTariff.hidden = !state.showTariff;
  }

  function syncHorizonButtons(hours) {
    state.horizonHours = Number(hours) || 48;
    for (const btn of els.horizonButtons) {
      const pressed = Number(btn.dataset.horizon) === state.horizonHours;
      btn.setAttribute("aria-pressed", String(pressed));
    }
  }

  /* Theme management (Booyaka Design System v3 - booyaka:theme) */
  const THEME_KEY = "booyaka:theme";
  const darkMediaQuery = window.matchMedia("(prefers-color-scheme: dark)");

  function getSystemScheme() {
    return darkMediaQuery.matches ? "dark" : "light";
  }

  function getStoredScheme() {
    try {
      const val = localStorage.getItem(THEME_KEY);
      return val === "light" || val === "dark" ? val : null;
    } catch {
      return null;
    }
  }

  function applyThemePreference(mode) {
    let nextStored = null;
    if (mode === "light" || mode === "dark") {
      nextStored = mode;
    }
    try {
      if (nextStored) {
        localStorage.setItem(THEME_KEY, nextStored);
      } else {
        localStorage.removeItem(THEME_KEY);
      }
    } catch {
      /* ignore storage errors */
    }
    const effective = nextStored || getSystemScheme();
    document.documentElement.dataset.theme = effective;
    if (els.metaColorScheme) {
      els.metaColorScheme.content = nextStored || "light dark";
    }
    if (els.cfgTheme) {
      els.cfgTheme.value = nextStored || "system";
    }
    updateThemeButtonState();
  }

  function updateThemeButtonState() {
    const effective = getStoredScheme() || getSystemScheme();
    document.documentElement.dataset.theme = effective;
    const target = effective === "dark" ? "light" : "dark";
    els.themeToggleBtn.setAttribute("aria-label", `Switch to ${target} theme`);
  }

  function toggleThemeTwoState() {
    const current = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
    const target = current === "dark" ? "light" : "dark";
    applyThemePreference(target);
  }

  function setShortcutsOpen(open) {
    if (!els.shortcutsPopover || !els.shortcutsBtn) return;
    els.shortcutsPopover.classList.toggle("hidden", !open);
    els.shortcutsBtn.setAttribute("aria-expanded", String(open));
  }

  function isEditableTarget(el) {
    if (!el) return false;
    const tag = el.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || Boolean(el.isContentEditable);
  }

  /* HTTP helper (HAOS Ingress relative-URL safe) */
  function apiUrl(path) {
    const clean = String(path || "").replace(/^\/+/, "");
    const base = new URL(window.location.href);
    if (!base.pathname.endsWith("/") && !base.pathname.endsWith(".html")) {
      base.pathname = `${base.pathname}/`;
    }
    base.search = "";
    base.hash = "";
    return new URL(clean, base.toString()).toString();
  }

  async function fetchJson(url, options = undefined) {
    const res = await fetch(apiUrl(url), options);
    const text = await res.text();
    let payload = null;
    try {
      payload = text ? JSON.parse(text) : {};
    } catch {
      payload = { detail: text };
    }
    if (!res.ok) {
      throw new Error(payload?.detail || `HTTP ${res.status}`);
    }
    return payload;
  }

  function updateStatusPill() {
    const health = state.health;
    const fc = state.forecast;
    if (!health) {
      els.statusPillBtn.classList.add("is-err");
      els.statusPillText.textContent = "Offline";
      els.popHealth.textContent = "Offline";
      return;
    }
    els.statusPillBtn.classList.remove("is-err");
    const devLabel = (fc?.device || health.device || "cpu").toUpperCase();
    const modelShort = String(fc?.model_id || health.model_id || "base").replace("amazon/chronos-3-", "");
    const latLabel = fc ? `${Number(fc.inference_seconds).toFixed(1)}s` : "ready";
    els.statusPillText.textContent = `${devLabel} · ${modelShort} · ${latLabel}`;

    els.popHealth.textContent = "Ready";
    els.popVersion.textContent = `v${health.version || "1.2.0"}`;
    els.popModel.textContent = fc?.model_id || health.model_id || "--";
    els.popDevice.textContent = health.cuda_available ? `${devLabel} (RTX)` : devLabel;
    const vram = fc?.vram_mb ?? health.vram_mb;
    els.popVram.textContent = vram !== null && vram !== undefined ? `${Number(vram).toFixed(0)} MB` : "CPU";
    els.popLatency.textContent = fc ? `${Number(fc.inference_seconds).toFixed(2)}s` : "--";
    if (fc?.weather) {
      els.popWeather.textContent = fc.weather.cached ? `${fc.weather.source} (cached)` : fc.weather.source;
    }
  }

  function renderHealth(health) {
    state.health = health;
    updateStatusPill();
    if (health?.tariff_profile && els.tariffProfileSelect) {
      els.tariffProfileSelect.value = health.tariff_profile;
      updateOptionsSummary();
    }
    const mpcUnavailable = Boolean(health && health.mpc_available === false);
    if (els.mpcUnavailableBanner) {
      els.mpcUnavailableBanner.hidden = !mpcUnavailable;
    }
    if (els.runMpcBtn) {
      els.runMpcBtn.disabled = mpcUnavailable;
    }
    if (els.mpcSolverBadge) {
      els.mpcSolverBadge.textContent = mpcUnavailable ? "Solver Missing" : "HiGHS MILP";
      els.mpcSolverBadge.classList.toggle("is-live", !mpcUnavailable);
    }
    if (els.navBadgeMpc) {
      els.navBadgeMpc.textContent = mpcUnavailable ? "N/A" : "MILP";
      els.navBadgeMpc.classList.toggle("is-warn", mpcUnavailable);
      els.navBadgeMpc.classList.toggle("is-ok", !mpcUnavailable && Boolean(state.mpcResult?.schedule));
    }
    if (els.sideMetaModel) {
      els.sideMetaModel.textContent = String(state.forecast?.model_id || health?.model_id || "chronos-3-base").replace("amazon/", "");
    }
  }

  function renderHeroStrip(data) {
    const tariff = data.tariff;
    if (!tariff) {
      els.heroCurrentRate.textContent = "--";
      els.heroTierText.textContent = "N/A";
      els.heroTierPill.className = "tier-pill tier-standard";
      els.heroPlungeBadge.hidden = true;
      els.heroRateSub.textContent = "No tariff data";
      els.heroCheapCountdown.textContent = "--";
      els.heroCheapSpan.textContent = "--";
      els.heroCheapDetail.textContent = "Avg rate: --";
      els.heroPeakCountdown.textContent = "--";
      els.heroPeakSpan.textContent = "--";
      els.heroPeakDetail.textContent = "Peak rate: --";
      els.heroNetBill.textContent = "--";
      els.heroSavingsPill.textContent = "--";
      els.heroBillBreakdown.textContent = "--";
      return;
    }

    const cur = tariff.currency || "USD";
    const tz = tariff.timezone || state.timezone || "UTC";
    const tzShort = getTimeZoneShort(tz);
    const tier = String(tariff.current_tier || "standard").toLowerCase();
    els.heroCurrentRate.textContent = `${formatMoney(tariff.current_rate, cur, 3)}/kWh`;
    els.heroTierText.textContent = tier.toUpperCase();
    els.heroTierPill.className = `tier-pill tier-${["plunge", "cheap", "standard", "peak"].includes(tier) ? tier : "standard"}`;
    els.heroPlungeBadge.hidden = !tariff.plunge_pricing;

    const src = String(tariff.source || "profile");
    if (src.startsWith("ha_sensor:")) {
      els.heroSourceBadge.hidden = false;
      els.heroSourceBadge.textContent = "HA Sensor";
      els.heroRateSub.textContent = `${src.slice(10)} · ${formatMoney(tariff.standing_charge_per_day, cur, 2)}/day`;
    } else if (src === "custom") {
      els.heroSourceBadge.hidden = false;
      els.heroSourceBadge.textContent = "Custom";
      els.heroRateSub.textContent = `Custom schedule · ${formatMoney(tariff.standing_charge_per_day, cur, 2)}/day`;
    } else {
      els.heroSourceBadge.hidden = true;
      els.heroRateSub.textContent = `${tariff.profile} · ${formatMoney(tariff.standing_charge_per_day, cur, 2)}/day`;
    }

    const cheap = tariff.next_cheap_window;
    const surplus = tariff.solar_surplus_window;
    if (tariff.profile === "flat" && surplus) {
      els.heroCheapCountdown.textContent = formatCountdown(surplus.starts_in_minutes);
      els.heroCheapSpan.textContent = `Solar ${formatTzTimeOnly(surplus.start_time, tz)} - ${formatTzTimeOnly(surplus.end_time, tz)} ${tzShort}`;
      els.heroCheapDetail.textContent = `Surplus ${Number(surplus.avg_surplus_kw).toFixed(1)} kW (${Number(surplus.total_surplus_kwh).toFixed(1)} kWh)`;
    } else if (cheap) {
      els.heroCheapCountdown.textContent = formatCountdown(cheap.starts_in_minutes);
      els.heroCheapSpan.textContent = `${formatTzTimeOnly(cheap.start_time, tz)} - ${formatTzTimeOnly(cheap.end_time, tz)} ${tzShort}`;
      const surplusNote = surplus
        ? ` · Solar ${formatTzTimeOnly(surplus.start_time, tz)}-${formatTzTimeOnly(surplus.end_time, tz)} (${Number(surplus.avg_surplus_kw).toFixed(1)} kW)`
        : "";
      els.heroCheapDetail.textContent = `Avg ${formatMoney(cheap.avg_rate, cur, 3)}/kWh${surplusNote || ` · Est ${formatMoney(cheap.estimated_cost, cur, 2)}`}`;
    } else if (surplus) {
      els.heroCheapCountdown.textContent = formatCountdown(surplus.starts_in_minutes);
      els.heroCheapSpan.textContent = `Solar ${formatTzTimeOnly(surplus.start_time, tz)} - ${formatTzTimeOnly(surplus.end_time, tz)} ${tzShort}`;
      els.heroCheapDetail.textContent = `Surplus ${Number(surplus.avg_surplus_kw).toFixed(1)} kW (${Number(surplus.total_surplus_kwh).toFixed(1)} kWh)`;
    } else {
      els.heroCheapCountdown.textContent = "None";
      els.heroCheapSpan.textContent = "No window";
      els.heroCheapDetail.textContent = "Avg rate: --";
    }

    const peak = tariff.next_peak_window;
    if (peak) {
      els.heroPeakCountdown.textContent = formatCountdown(peak.starts_in_minutes);
      els.heroPeakSpan.textContent = `${formatTzTimeOnly(peak.start_time, tz)} - ${formatTzTimeOnly(peak.end_time, tz)} ${tzShort}`;
      els.heroPeakDetail.textContent = `Peak ${formatMoney(peak.avg_rate, cur, 3)}/kWh · Est ${formatMoney(peak.estimated_cost, cur, 2)}`;
    } else {
      els.heroPeakCountdown.textContent = "Clear";
      els.heroPeakSpan.textContent = "No peak";
      els.heroPeakDetail.textContent = "All slots standard or lower";
    }

    els.heroBillLabel.textContent = `${data.horizon_hours}h Net Bill`;
    els.heroNetBill.textContent = formatMoney(tariff.net_cost_p50, cur, 2);
    const save = Number(tariff.savings_vs_flat || 0);
    els.heroSavingsPill.textContent = save >= 0
      ? `Save ${formatMoney(save, cur, 2)}`
      : `+${formatMoney(Math.abs(save), cur, 2)} vs flat`;
    els.heroSavingsPill.className = `metric-badge savings-badge ${save >= 0 ? "is-positive" : ""}`;
    const importOnly = Number(tariff.net_cost_p50 || 0) + Number(tariff.export_credit_p50 || 0) - Number(tariff.standing_charge_total || 0);
    els.heroBillBreakdown.textContent = `Import ${formatMoney(importOnly, cur, 2)} · Export -${formatMoney(tariff.export_credit_p50, cur, 2)}`;
  }

  function formatEpisodeSpan(episodes, steered) {
    if (!episodes || episodes.length === 0) return "Full horizon";
    return episodes
      .map(([start, end]) => {
        const sIdx = Math.max(0, Math.min(steered.length - 1, Number(start)));
        const eIdx = Math.max(0, Math.min(steered.length - 1, Number(end)));
        if (steered.length > 0 && steered[sIdx] && steered[eIdx]) {
          return `${formatTzShort(steered[sIdx].time)} to ${formatTzShort(steered[eIdx].time)}`;
        }
        return `Steps ${start}..${end}`;
      })
      .join(" | ");
  }

  function renderStatements(statements, steered = []) {
    const list = statements || [];
    els.statementsList.replaceChildren();
    if (list.length === 0) {
      els.statementsBar.hidden = true;
      els.statementsCount.textContent = "0 active";
      return;
    }

    els.statementsBar.hidden = false;
    els.statementsCount.textContent = `${list.length} active`;

    for (const stmt of list) {
      const card = document.createElement("article");
      card.className = "statement-card";

      const top = document.createElement("div");
      top.className = "statement-card-top";

      const typeTag = document.createElement("span");
      typeTag.className = "statement-type";
      typeTag.textContent = stmt.type;

      const spanTag = document.createElement("span");
      spanTag.className = "statement-span";
      spanTag.textContent = formatEpisodeSpan(stmt.episodes, steered);

      top.append(typeTag, spanTag);

      const title = document.createElement("div");
      title.className = "statement-title";
      title.textContent = stmt.label || stmt.type;

      const expl = document.createElement("div");
      expl.className = "statement-expl";
      expl.textContent = stmt.explanation || "Chronos-3 text steering adjustment applied.";

      const sentence = document.createElement("code");
      sentence.className = "statement-sentence";
      sentence.textContent = stmt.sentence;

      card.append(top, title, expl, sentence);
      els.statementsList.appendChild(card);
    }
  }

  function renderKpis(data) {
    const stepHours = (data.step_minutes || 60) / 60;
    const steered = data.steered || [];
    const baseline = data.baseline || [];
    const pv = data.pv_forecast || [];

    const sumSteered = steered.reduce((acc, p) => acc + p.p50 * stepHours, 0);
    const sumP10 = steered.reduce((acc, p) => acc + p.p10 * stepHours, 0);
    const sumP90 = steered.reduce((acc, p) => acc + p.p90 * stepHours, 0);
    const sumBase = baseline.reduce((acc, p) => acc + p.p50 * stepHours, 0);
    const sumPv = pv.reduce((acc, p) => acc + Math.max(0, p.p50) * stepHours, 0);

    els.kpiSteeredKwh.textContent = `${sumSteered.toFixed(1)} kWh`;
    els.kpiSteeredBand.textContent = `p10-p90: ${sumP10.toFixed(1)} to ${sumP90.toFixed(1)} kWh`;

    const deltaKwh = sumSteered - sumBase;
    const deltaPct = sumBase > 0 ? (deltaKwh / sumBase) * 100 : 0;
    const sign = deltaKwh >= 0 ? "+" : "";
    els.kpiDeltaKwh.textContent = `${sign}${deltaKwh.toFixed(1)} kWh`;
    els.kpiDeltaKwh.className = `stat-val ${deltaKwh > 0.05 ? "kpi-pos" : deltaKwh < -0.05 ? "kpi-neg" : ""}`;
    els.kpiDeltaPct.textContent = `${sign}${deltaPct.toFixed(1)}% vs baseline (${sumBase.toFixed(1)} kWh)`;

    let peakPoint = null;
    for (const p of steered) {
      if (!peakPoint || p.p50 > peakPoint.p50) {
        peakPoint = p;
      }
    }
    if (peakPoint) {
      els.kpiPeakKw.textContent = `${peakPoint.p50.toFixed(2)} kW`;
      els.kpiPeakTime.textContent = `At ${formatTzShort(peakPoint.time)} ${getTimeZoneShort(activeTimeZone())}`;
    } else {
      els.kpiPeakKw.textContent = "--";
      els.kpiPeakTime.textContent = "--";
    }

    els.kpiPvKwh.textContent = `${sumPv.toFixed(1)} kWh`;
    const netImport = steered.reduce((acc, p, i) => {
      const pvVal = pv[i] ? Math.max(0, pv[i].p50) : 0;
      return acc + Math.max(0, p.p50 - pvVal) * stepHours;
    }, 0);
    els.kpiNetKwh.textContent = `Net import: ${netImport.toFixed(1)} kWh`;
  }

  function renderAggregates(aggregates) {
    els.aggregatesGrid.replaceChildren();
    if (!aggregates || aggregates.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-card";
      empty.textContent = "No aggregate intervals returned.";
      els.aggregatesGrid.appendChild(empty);
      return;
    }
    for (const agg of aggregates) {
      const card = document.createElement("div");
      card.className = "agg-card";

      const label = document.createElement("span");
      label.className = "agg-horizon";
      label.textContent = agg.horizon_hours >= 24 && agg.horizon_hours % 24 === 0
        ? `${agg.horizon_hours / 24}d (${agg.horizon_hours}h)`
        : `${agg.horizon_hours}h`;

      const main = document.createElement("strong");
      main.className = "agg-main";
      main.textContent = `${agg.total_kwh_p50.toFixed(1)} kWh`;

      const cost = document.createElement("span");
      cost.className = "agg-detail";
      cost.textContent = `Est: ${formatMoney(agg.estimated_cost_p50, agg.currency, 2)} (${agg.currency})`;

      const band = document.createElement("span");
      band.className = "agg-detail";
      band.textContent = `Band: ${agg.total_kwh_p10.toFixed(1)}-${agg.total_kwh_p90.toFixed(1)} kWh`;

      card.append(label, main, cost, band);
      els.aggregatesGrid.appendChild(card);
    }
  }

  function renderHourlySparkline(hourlyProfile) {
    const svg = els.calSparkline;
    svg.replaceChildren(svgEl("title", {}, "24-hour hourly MAE bar chart"));
    const items = Array.isArray(hourlyProfile) ? hourlyProfile : [];
    if (items.length === 0) {
      els.calSparkSummary.textContent = "No hourly data yet";
      return;
    }

    const values = items.map((item, idx) => {
      if (typeof item === "number") return { hour: idx, mae: item };
      return {
        hour: Number(item.hour ?? idx),
        mae: Number(item.mae ?? item.mean_mae ?? item.value ?? 0),
      };
    });

    const maxMae = Math.max(0.05, ...values.map((v) => v.mae));
    const minMae = Math.min(...values.map((v) => v.mae));
    els.calSparkSummary.textContent = `Min ${minMae.toFixed(3)} kW · Max ${maxMae.toFixed(3)} kW`;

    const w = 1100;
    const h = 175;
    const pad = { top: 14, right: 16, bottom: 26, left: 48 };
    const plotW = w - pad.left - pad.right;
    const plotH = h - pad.top - pad.bottom;

    for (let i = 0; i <= 3; i += 1) {
      const val = (maxMae / 3) * i;
      const y = pad.top + plotH - (val / maxMae) * plotH;
      svg.appendChild(
        svgEl("line", {
          x1: pad.left,
          y1: y.toFixed(1),
          x2: w - pad.right,
          y2: y.toFixed(1),
          stroke: "var(--chart-grid)",
          "stroke-width": "1",
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: pad.left - 8,
            y: (y + 4).toFixed(1),
            fill: "var(--ink-3)",
            "font-size": "11",
            "font-family": "ui-monospace, monospace",
            "text-anchor": "end",
          },
          val.toFixed(2)
        )
      );
    }

    const barSlot = plotW / Math.max(1, values.length);
    for (let i = 0; i < values.length; i += 1) {
      const v = values[i];
      const barH = Math.max(3, (v.mae / maxMae) * plotH);
      const x = pad.left + i * barSlot + 4;
      const y = pad.top + plotH - barH;
      const rect = svgEl("rect", {
        x: x.toFixed(1),
        y: y.toFixed(1),
        width: Math.max(4, barSlot - 8).toFixed(1),
        height: barH.toFixed(1),
        rx: 3,
        fill: "var(--accent)",
        "fill-opacity": "0.82",
      });
      rect.appendChild(svgEl("title", {}, `Hour ${String(v.hour).padStart(2, "0")}:00 UTC - MAE ${v.mae.toFixed(3)} kW`));
      svg.appendChild(rect);

      if (i % 2 === 0 || i === values.length - 1) {
        svg.appendChild(
          svgEl(
            "text",
            {
              x: (x + Math.max(4, barSlot - 8) / 2).toFixed(1),
              y: h - 7,
              fill: "var(--ink-3)",
              "font-size": "11",
              "font-family": "ui-monospace, monospace",
              "text-anchor": "middle",
            },
            `${String(v.hour).padStart(2, "0")}h`
          )
        );
      }
    }
  }

  function renderCalibration(calData) {
    if (!calData) return;
    const summary = calData.summary;
    if (summary) {
      els.calMae.textContent = `${summary.mae.toFixed(3)} kW`;
      els.calRmse.textContent = `${summary.rmse.toFixed(3)} kW`;
      els.calCoverage.textContent = `${(summary.p10_p90_coverage * 100).toFixed(1)}%`;
      if (els.calCovRing) {
        const pct = Math.max(0, Math.min(1, Number(summary.p10_p90_coverage || 0)));
        const circ = 2 * Math.PI * 15;
        els.calCovRing.setAttribute("stroke-dasharray", circ.toFixed(2));
        els.calCovRing.setAttribute("stroke-dashoffset", (circ * (1 - pct)).toFixed(2));
        els.calCovRing.classList.toggle("is-ok", pct >= 0.72 && pct <= 0.92);
        els.calCovRing.classList.toggle("is-warn", pct < 0.72 || pct > 0.92);
      }
      const skillPct = summary.skill_score * 100;
      const skillPrefix = skillPct >= 0 ? "+" : "";
      els.calSkill.textContent = `${skillPrefix}${skillPct.toFixed(1)}%`;
      els.calSkill.className = skillPct >= 0 ? "kpi-neg" : "kpi-pos";
      if (els.navBadgeCal) {
        els.navBadgeCal.textContent = `${skillPrefix}${skillPct.toFixed(0)}%`;
        els.navBadgeCal.classList.toggle("is-ok", skillPct >= 0);
        els.navBadgeCal.classList.toggle("is-warn", skillPct < 0);
      }
    }

    if (calData.hourly_profile) {
      renderHourlySparkline(calData.hourly_profile);
    }

    const scoredRuns = (calData.runs || []).filter(
      (r) =>
        r.mae !== null &&
        r.mae !== undefined &&
        r.skill_score !== null &&
        r.skill_score !== undefined
    );
    if (els.calModeBadge) {
      const nonDemoRuns = scoredRuns.filter((r) => r.model_id && r.model_id !== "demo-backtest");
      const hasLiveScored = nonDemoRuns.some((r) => r.scenario_text !== "Chronos-3 rolling backtest");
      if (hasLiveScored) {
        els.calModeBadge.textContent = "Live Scored";
        els.calModeBadge.classList.add("is-live");
      } else if (nonDemoRuns.length > 0) {
        els.calModeBadge.textContent = "Chronos-3 Backtest";
        els.calModeBadge.classList.add("is-live");
      } else if (scoredRuns.length > 0) {
        els.calModeBadge.textContent = "Demo Backtest";
        els.calModeBadge.classList.remove("is-live");
      } else {
        els.calModeBadge.textContent = "Pending";
        els.calModeBadge.classList.remove("is-live");
      }
    }
    els.calRunsBody.replaceChildren();
    if (scoredRuns.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7;
      td.textContent = "No scored calibration runs logged yet.";
      tr.appendChild(td);
      els.calRunsBody.appendChild(tr);
      return;
    }

    for (const run of scoredRuns) {
      const tr = document.createElement("tr");
      const rmseTxt = run.rmse !== null && run.rmse !== undefined ? Number(run.rmse).toFixed(3) : "0.000";
      const covTxt = run.p10_p90_coverage !== null && run.p10_p90_coverage !== undefined
        ? `${(Number(run.p10_p90_coverage) * 100).toFixed(1)}%`
        : "0.0%";
      const skillPct = Number(run.skill_score) * 100;
      const cells = [
        formatTzShort(run.created_at),
        String(run.model_id || "chronos-3").replace("amazon/", ""),
        `${run.horizon_hours}h`,
        Number(run.mae).toFixed(3),
        rmseTxt,
        covTxt,
        `${skillPct >= 0 ? "+" : ""}${skillPct.toFixed(1)}%`,
      ];
      for (const val of cells) {
        const td = document.createElement("td");
        td.textContent = val;
        tr.appendChild(td);
      }
      els.calRunsBody.appendChild(tr);
    }
  }

  function buildForecastRows(data) {
    const steered = data.steered || [];
    const baseline = data.baseline || [];
    const pv = data.pv_forecast || [];
    const slots = data.tariff?.slots || [];
    const pvMap = new Map(pv.map((p) => [p.time, p.p50]));
    const slotMap = new Map(slots.map((s) => [s.time, s]));

    return steered.map((s, i) => {
      const b = baseline[i];
      const baseVal = b ? Number(b.p50) : Number(s.p50);
      const pvVal = pvMap.has(s.time) ? Number(pvMap.get(s.time)) : (pv[i] ? Number(pv[i].p50) : 0);
      const slot = slotMap.get(s.time) || slots[i] || null;
      const p25 = s.p25 !== null && s.p25 !== undefined ? Number(s.p25) : null;
      const p75 = s.p75 !== null && s.p75 !== undefined ? Number(s.p75) : null;
      return {
        time: s.time,
        timeFormatted: formatTzShort(s.time),
        base: baseVal,
        p10: Number(s.p10),
        p25,
        p50: Number(s.p50),
        p75,
        p90: Number(s.p90),
        delta: Number(s.p50) - baseVal,
        pv: pvVal,
        net: Number(s.p50) - pvVal,
        rate: slot ? Number(slot.import_rate) : null,
        tier: slot ? String(slot.tier) : "",
      };
    });
  }

  function renderForecastTable() {
    if (!state.forecast) return;
    const tzShort = getTimeZoneShort(activeTimeZone());
    if (els.tableTimeHeader) {
      els.tableTimeHeader.textContent = `Time (${tzShort})`;
    }
    const currency = state.forecast.tariff?.currency || "USD";
    const filter = state.tableFilter.trim().toLowerCase();
    let rows = buildForecastRows(state.forecast);

    if (filter) {
      rows = rows.filter(
        (r) =>
          r.timeFormatted.toLowerCase().includes(filter) ||
          r.time.toLowerCase().includes(filter) ||
          r.tier.toLowerCase().includes(filter)
      );
    }

    const dir = state.sortDir === "desc" ? -1 : 1;
    const key = state.sortKey;
    rows.sort((a, b) => {
      const av = a[key];
      const bv = b[key];
      if (key === "time") {
        return av.localeCompare(bv) * dir;
      }
      const an = av === null || av === undefined ? -Infinity : Number(av);
      const bn = bv === null || bv === undefined ? -Infinity : Number(bv);
      return (an - bn) * dir;
    });

    els.tableRowCount.textContent = `${rows.length} rows`;
    els.hourlyBody.replaceChildren();

    if (rows.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 11;
      td.textContent = "No matching forecast rows.";
      tr.appendChild(td);
      els.hourlyBody.appendChild(tr);
      return;
    }

    for (const r of rows) {
      const tr = document.createElement("tr");
      if (r.tier) {
        tr.dataset.tier = r.tier.toLowerCase();
      }

      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = r.timeFormatted;
      tr.appendChild(th);

      const rateText = r.rate !== null ? `${formatMoney(r.rate, currency, 3)} (${r.tier})` : "--";
      const vals = [
        r.base.toFixed(3),
        r.p10.toFixed(3),
        r.p25 !== null ? r.p25.toFixed(3) : "--",
        r.p50.toFixed(3),
        r.p75 !== null ? r.p75.toFixed(3) : "--",
        r.p90.toFixed(3),
        `${r.delta >= 0 ? "+" : ""}${r.delta.toFixed(3)}`,
        r.pv.toFixed(3),
        r.net.toFixed(3),
        rateText,
      ];

      for (const val of vals) {
        const td = document.createElement("td");
        td.textContent = val;
        tr.appendChild(td);
      }
      els.hourlyBody.appendChild(tr);
    }
  }

  function renderPayloads(data) {
    const hafoEntity = data.hafo_payload?.entity_id || "sensor.chronoscast_home_power_forecast";
    els.hafoMeta.textContent = `POST /api/states/${hafoEntity}`;
    els.hafoJson.textContent = JSON.stringify(data.hafo_payload || {}, null, 2);

    const horizon = data.emhass_payload?.prediction_horizon || 0;
    els.emhassMeta.textContent = `POST /action/naive-mpc-optim (${horizon} steps, Watts & rates)`;
    els.emhassJson.textContent = JSON.stringify(data.emhass_payload || {}, null, 2);

    renderForecastTable();
  }

  function renderChart(data) {
    const svg = els.chartSvg;
    svg.replaceChildren(svgEl("title", {}, "ChronosCast Load and Solar Fan Chart"));

    const histSlice = (data.history || []).slice(-36);
    const steered = data.steered || [];
    const baseline = data.baseline || [];
    const pv = data.pv_forecast || [];
    const slots = data.tariff?.slots || [];
    const statements = data.statements || [];

    const pvByTime = new Map(pv.map((p) => [p.time, p.p50]));
    const slotByTime = new Map(slots.map((s) => [s.time, s]));

    const points = [];
    for (const h of histSlice) {
      points.push({
        kind: "history",
        time: h.time,
        hist: Number(h.value),
        base: null,
        p10: null,
        p25: null,
        p50: null,
        p75: null,
        p90: null,
        pv: null,
        net: null,
        rate: null,
        tier: null,
        events: [],
      });
    }

    for (let i = 0; i < steered.length; i += 1) {
      const s = steered[i];
      const b = baseline[i];
      const pvVal = pvByTime.has(s.time) ? pvByTime.get(s.time) : (pv[i] ? pv[i].p50 : null);
      const pvNum = pvVal !== null && pvVal !== undefined ? Number(pvVal) : null;
      const slot = slotByTime.get(s.time) || slots[i] || null;
      const activeEvents = [];
      for (const stmt of statements) {
        for (const [epStart, epEnd] of stmt.episodes || []) {
          if (i >= epStart && i <= epEnd) {
            activeEvents.push(stmt.label || stmt.type);
            break;
          }
        }
      }

      points.push({
        kind: "forecast",
        forecastIdx: i,
        time: s.time,
        hist: null,
        base: b ? Number(b.p50) : null,
        p10: Number(s.p10),
        p25: s.p25 !== null && s.p25 !== undefined ? Number(s.p25) : null,
        p50: Number(s.p50),
        p75: s.p75 !== null && s.p75 !== undefined ? Number(s.p75) : null,
        p90: Number(s.p90),
        pv: pvNum,
        net: pvNum !== null ? Number(s.p50) - pvNum : Number(s.p50),
        rate: slot ? Number(slot.import_rate) : null,
        tier: slot ? String(slot.tier) : null,
        events: activeEvents,
      });
    }

    state.chartPoints = points;
    if (points.length === 0) {
      state.chartGeom = null;
      return;
    }

    const width = 1160;
    const height = 320;
    const hasPriceLine = state.showTariff && slots.length > 0;
    const hasActiveEvents = state.showEvents && statements.length > 0;
    const pad = { top: hasActiveEvents ? 28 : 18, right: hasPriceLine ? 62 : 20, bottom: 42, left: 56 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    let minY = 0.0;
    let maxY = 1.0;
    for (const pt of points) {
      if (pt.hist !== null) maxY = Math.max(maxY, pt.hist);
      if (pt.p90 !== null) maxY = Math.max(maxY, pt.p90);
      if (pt.p10 !== null) minY = Math.min(minY, pt.p10);
      if (state.showBaseline && pt.base !== null) maxY = Math.max(maxY, pt.base);
      if (state.showPv && pt.pv !== null) maxY = Math.max(maxY, pt.pv);
      if (state.showNet && pt.net !== null) {
        minY = Math.min(minY, pt.net);
        maxY = Math.max(maxY, pt.net);
      }
    }
    minY = minY < 0 ? Math.floor(minY * 2) / 2 : 0;
    maxY = Math.ceil(maxY * 1.14 * 2) / 2;
    const spanY = Math.max(0.5, maxY - minY);

    let minRate = 0;
    let maxRate = 0.5;
    if (hasPriceLine) {
      const rates = slots.map((s) => Number(s.import_rate));
      minRate = Math.min(0, ...rates);
      maxRate = Math.max(0.1, ...rates) * 1.15;
    }
    const spanRate = Math.max(0.05, maxRate - minRate);

    const xAt = (idx) =>
      points.length === 1
        ? pad.left + plotW / 2
        : pad.left + (idx / (points.length - 1)) * plotW;
    const yAt = (val) => pad.top + plotH - ((val - minY) / spanY) * plotH;
    const yRateAt = (rate) => pad.top + plotH - ((rate - minRate) / spanRate) * plotH;

    state.chartGeom = { width, height, pad, plotW, plotH, minY, maxY, xAt, yAt, hasPriceLine };
    const forecastStartIdx = histSlice.length;

    /* 1. Gridlines & Left Y-Axis (kW) */
    const gridSteps = 4;
    for (let i = 0; i <= gridSteps; i += 1) {
      const val = minY + (spanY / gridSteps) * i;
      const y = yAt(val);
      svg.appendChild(
        svgEl("line", {
          x1: pad.left,
          y1: y,
          x2: width - pad.right,
          y2: y,
          stroke: "var(--chart-grid)",
          "stroke-width": Math.abs(val) < 0.01 ? "1.4" : "1",
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: pad.left - 8,
            y: y + 4,
            fill: "var(--ink-3)",
            "font-size": "11",
            "font-family": "ui-monospace, monospace",
            "text-anchor": "end",
          },
          `${val.toFixed(1)} kW`
        )
      );
    }

    /* Right Y-Axis (only when Price Line is toggled ON) */
    if (hasPriceLine) {
      const curSym = currencyPrefix(data.tariff?.currency || "USD");
      for (let i = 0; i <= 4; i += 1) {
        const rateVal = minRate + (spanRate / 4) * i;
        const y = yRateAt(rateVal);
        svg.appendChild(
          svgEl(
            "text",
            {
              x: width - pad.right + 8,
              y: y + 4,
              fill: "var(--steel)",
              "font-size": "10.5",
              "font-family": "ui-monospace, monospace",
              "text-anchor": "start",
            },
            `${curSym}${rateVal.toFixed(2)}`
          )
        );
      }
    }

    /* 2. Restrained top-pinned Statement Event Bands (only when scenario active & toggled on) */
    if (hasActiveEvents && steered.length > 0) {
      statements.forEach((stmt, sIdx) => {
        for (const [epStart, epEnd] of stmt.episodes || []) {
          const i0 = forecastStartIdx + Math.max(0, Math.min(steered.length - 1, Number(epStart)));
          const i1 = forecastStartIdx + Math.max(0, Math.min(steered.length - 1, Number(epEnd)));
          if (i1 < i0) continue;
          const x0 = Math.max(pad.left, xAt(i0));
          const x1 = Math.min(width - pad.right, Math.max(x0 + 8, xAt(i1)));
          const bandW = Math.max(1, x1 - x0);
          svg.appendChild(
            svgEl("rect", {
              x: x0.toFixed(1),
              y: pad.top,
              width: bandW.toFixed(1),
              height: plotH,
              fill: "var(--steel)",
              "fill-opacity": "0.06",
            })
          );
          const pillY = pad.top - 22 + (sIdx % 2) * 0;
          svg.appendChild(
            svgEl("rect", {
              x: x0.toFixed(1),
              y: pillY,
              width: bandW.toFixed(1),
              height: 16,
              rx: 4,
              fill: "var(--steel)",
              "fill-opacity": "0.14",
              stroke: "var(--steel)",
              "stroke-opacity": "0.42",
            })
          );
          const labelText = (stmt.label || stmt.type).slice(0, 22);
          const nearRightEdge = x0 + 145 > width - pad.right;
          const labelX = nearRightEdge
            ? Math.max(pad.left + 6, Math.min(width - pad.right - 6, x1 - 6))
            : Math.min(width - pad.right - 6, x0 + 6);
          svg.appendChild(
            svgEl(
              "text",
              {
                x: labelX.toFixed(1),
                y: pillY + 11.5,
                fill: "var(--steel)",
                "font-size": "10",
                "font-weight": "700",
                "font-family": "ui-sans-serif, system-ui, sans-serif",
                "text-anchor": nearRightEdge ? "end" : "start",
              },
              labelText
            )
          );
        }
      });
    }

    /* 3. Slim 8px Tariff Tier Strip along the bottom X-axis */
    if (slots.length > 0 && steered.length > 0) {
      const tierStyle = {
        plunge: { color: "var(--forest)", opacity: "0.92" },
        cheap: { color: "var(--forest)", opacity: "0.52" },
        standard: { color: "var(--steel)", opacity: "0.24" },
        peak: { color: "var(--crimson)", opacity: "0.78" },
      };
      const stripY = pad.top + plotH + 5;
      const stripH = 7;
      const stepW = plotW / Math.max(1, points.length - 1);
      for (let i = forecastStartIdx; i < points.length; i += 1) {
        const tier = points[i].tier || "standard";
        const st = tierStyle[tier] || tierStyle.standard;
        const cx = xAt(i);
        const xLeft = Math.max(xAt(forecastStartIdx), cx - stepW / 2);
        const xRight = Math.min(width - pad.right, cx + stepW / 2);
        svg.appendChild(
          svgEl("rect", {
            x: xLeft.toFixed(1),
            y: stripY,
            width: Math.max(1.5, xRight - xLeft).toFixed(1),
            height: stripH,
            fill: st.color,
            "fill-opacity": st.opacity,
          })
        );
      }
    }

    /* X-Axis time ticks */
    const tickCount = Math.min(8, points.length);
    for (let t = 0; t < tickCount; t += 1) {
      const idx = Math.round((t / Math.max(1, tickCount - 1)) * (points.length - 1));
      const x = xAt(idx);
      svg.appendChild(
        svgEl(
          "text",
          {
            x,
            y: height - 8,
            fill: "var(--ink-3)",
            "font-size": "11",
            "font-family": "ui-monospace, monospace",
            "text-anchor": t === 0 ? "start" : t === tickCount - 1 ? "end" : "middle",
          },
          formatTzShort(points[idx].time)
        )
      );
    }

    /* 4. Crisp hairline Now marker (no arrow) */
    if (forecastStartIdx > 0 && forecastStartIdx < points.length) {
      const nowX = xAt(forecastStartIdx);
      svg.appendChild(
        svgEl("line", {
          x1: nowX,
          y1: pad.top,
          x2: nowX,
          y2: pad.top + plotH,
          stroke: "var(--border-strong)",
          "stroke-dasharray": "4 4",
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: nowX + 6,
            y: pad.top + 12,
            fill: "var(--ink-3)",
            "font-size": "10.5",
            "font-weight": "600",
          },
          "Now"
        )
      );
    }

    /* 5. Nested p10-p90 and p25-p75 ribbons */
    if (steered.length > 0) {
      const upperOuter = [];
      const lowerOuter = [];
      const upperInner = [];
      const lowerInner = [];
      let hasQuartiles = true;

      for (let i = forecastStartIdx; i < points.length; i += 1) {
        const pt = points[i];
        const x = xAt(i).toFixed(1);
        upperOuter.push(`${x},${yAt(pt.p90).toFixed(1)}`);
        lowerOuter.unshift(`${x},${yAt(pt.p10).toFixed(1)}`);
        if (pt.p25 !== null && pt.p75 !== null) {
          upperInner.push(`${x},${yAt(pt.p75).toFixed(1)}`);
          lowerInner.unshift(`${x},${yAt(pt.p25).toFixed(1)}`);
        } else {
          hasQuartiles = false;
        }
      }

      svg.appendChild(
        svgEl("polygon", {
          points: `${upperOuter.join(" ")} ${lowerOuter.join(" ")}`,
          fill: "var(--accent)",
          "fill-opacity": "0.12",
        })
      );

      if (hasQuartiles && upperInner.length > 0) {
        svg.appendChild(
          svgEl("polygon", {
            points: `${upperInner.join(" ")} ${lowerInner.join(" ")}`,
            fill: "var(--accent)",
            "fill-opacity": "0.24",
          })
        );
      }
    }

    /* 6. Curves */
    if (histSlice.length > 0) {
      const histCoords = [];
      for (let i = 0; i < forecastStartIdx; i += 1) {
        histCoords.push(`${xAt(i).toFixed(1)},${yAt(points[i].hist).toFixed(1)}`);
      }
      if (forecastStartIdx < points.length) {
        histCoords.push(`${xAt(forecastStartIdx).toFixed(1)},${yAt(points[forecastStartIdx].p50).toFixed(1)}`);
      }
      svg.appendChild(
        svgEl("polyline", {
          points: histCoords.join(" "),
          fill: "none",
          stroke: "var(--chart-history)",
          "stroke-width": "1.8",
        })
      );
    }

    const drawForecastPolyline = (getter, stroke, strokeWidth, dash = null) => {
      const coords = [];
      for (let i = forecastStartIdx; i < points.length; i += 1) {
        const val = getter(points[i]);
        if (val !== null && val !== undefined) {
          coords.push(`${xAt(i).toFixed(1)},${yAt(val).toFixed(1)}`);
        }
      }
      if (coords.length > 0) {
        const attrs = {
          points: coords.join(" "),
          fill: "none",
          stroke,
          "stroke-width": String(strokeWidth),
        };
        if (dash) attrs["stroke-dasharray"] = dash;
        svg.appendChild(svgEl("polyline", attrs));
      }
    };

    if (state.showBaseline && steered.length > 0) {
      drawForecastPolyline((pt) => pt.base, "var(--chart-baseline)", 1.9, "6 4");
    }
    if (state.showPv && steered.length > 0) {
      drawForecastPolyline((pt) => pt.pv, "var(--ochre)", 1.8, "3 3");
    }
    if (state.showNet && steered.length > 0) {
      drawForecastPolyline((pt) => pt.net, "var(--forest)", 1.8);
    }
    if (steered.length > 0) {
      drawForecastPolyline((pt) => pt.p50, "var(--accent)", 2.75);
    }

    /* Optional Tariff Price Step Line (Right Axis) */
    if (hasPriceLine && steered.length > 0) {
      const stepW = plotW / Math.max(1, points.length - 1);
      const stepParts = [];
      for (let i = forecastStartIdx; i < points.length; i += 1) {
        const rate = points[i].rate;
        if (rate === null) continue;
        const x = xAt(i);
        const y = yRateAt(rate);
        if (stepParts.length === 0) {
          stepParts.push(`M ${x.toFixed(1)} ${y.toFixed(1)}`);
        } else {
          stepParts.push(`H ${x.toFixed(1)} V ${y.toFixed(1)}`);
        }
        if (i === points.length - 1) {
          stepParts.push(`H ${Math.min(width - pad.right, x + stepW / 2).toFixed(1)}`);
        }
      }
      if (stepParts.length > 0) {
        svg.appendChild(
          svgEl("path", {
            d: stepParts.join(" "),
            fill: "none",
            stroke: "var(--steel)",
            "stroke-width": "1.75",
            "stroke-opacity": "0.9",
          })
        );
      }
    }

    /* 7. Crosshair overlay */
    const overlay = svgEl("g", { id: "chart-crosshair", visibility: "hidden" });
    overlay.appendChild(
      svgEl("line", {
        id: "crosshair-line",
        x1: 0,
        y1: pad.top,
        x2: 0,
        y2: pad.top + plotH,
        stroke: "var(--ink)",
        "stroke-opacity": "0.45",
        "stroke-width": "1",
        "stroke-dasharray": "3 3",
      })
    );
    overlay.appendChild(
      svgEl("circle", {
        id: "crosshair-dot",
        cx: 0,
        cy: 0,
        r: 4.5,
        fill: "var(--accent)",
        stroke: "var(--bg)",
        "stroke-width": "2",
      })
    );
    svg.appendChild(overlay);
  }

  function showTooltipAtIndex(idx) {
    if (!state.chartGeom || state.chartPoints.length === 0) return;
    const clampedIdx = Math.max(0, Math.min(state.chartPoints.length - 1, idx));
    state.activeChartIdx = clampedIdx;
    const pt = state.chartPoints[clampedIdx];
    const { width, xAt, yAt } = state.chartGeom;
    const rect = els.chartSvg.getBoundingClientRect();
    const px = xAt(clampedIdx);
    const valY = pt.kind === "history" ? pt.hist : pt.p50;
    const py = yAt(valY);

    const crosshair = document.getElementById("chart-crosshair");
    const line = document.getElementById("crosshair-line");
    const dot = document.getElementById("crosshair-dot");
    if (crosshair && line && dot) {
      crosshair.setAttribute("visibility", "visible");
      line.setAttribute("x1", px);
      line.setAttribute("x2", px);
      dot.setAttribute("cx", px);
      dot.setAttribute("cy", py);
    }

    const currency = state.forecast?.tariff?.currency || "USD";
    const rows = [];
    if (pt.kind === "history") {
      rows.push(["Observed", `${pt.hist.toFixed(3)} kW`]);
    } else {
      rows.push(["Steered p50", `${pt.p50.toFixed(3)} kW`]);
      if (pt.p25 !== null && pt.p75 !== null) {
        rows.push(["p25 - p75", `${pt.p25.toFixed(2)} - ${pt.p75.toFixed(2)} kW`]);
      }
      rows.push(["p10 - p90", `${pt.p10.toFixed(2)} - ${pt.p90.toFixed(2)} kW`]);
      if (pt.base !== null && state.showBaseline) {
        const delta = pt.p50 - pt.base;
        rows.push(["Baseline p50", `${pt.base.toFixed(3)} kW`]);
        rows.push(["Delta", `${delta >= 0 ? "+" : ""}${delta.toFixed(3)} kW`]);
      }
      if (pt.pv !== null) {
        rows.push(["Solar PV", `${pt.pv.toFixed(3)} kW`]);
      }
      if (pt.net !== null && state.showNet) {
        rows.push(["Net Grid", `${pt.net >= 0 ? "+" : ""}${pt.net.toFixed(3)} kW`]);
      }
      if (pt.rate !== null) {
        rows.push(["Tariff", `${formatMoney(pt.rate, currency, 3)} (${pt.tier || "--"})`]);
      }
    }

    els.chartTooltip.replaceChildren();
    const title = document.createElement("div");
    title.className = "tooltip-time";
    title.textContent = `${formatTzShort(pt.time)} ${getTimeZoneShort(activeTimeZone())}`;
    els.chartTooltip.appendChild(title);

    for (const [k, v] of rows) {
      const r = document.createElement("div");
      r.className = "tooltip-row";
      const kl = document.createElement("span");
      kl.textContent = k;
      const vl = document.createElement("strong");
      vl.textContent = v;
      r.append(kl, vl);
      els.chartTooltip.appendChild(r);
    }

    if (pt.events && pt.events.length > 0) {
      const ev = document.createElement("div");
      ev.className = "tooltip-event";
      ev.textContent = `Events: ${pt.events.join(", ")}`;
      els.chartTooltip.appendChild(ev);
    }

    els.chartTooltip.hidden = false;
    const stageRect = els.chartStage.getBoundingClientRect();
    const tipWidth = els.chartTooltip.offsetWidth || 215;
    const relX = rect.width > 0 ? (px / width) * rect.width : px;
    const leftPx = relX + tipWidth + 24 > stageRect.width
      ? Math.max(8, relX - tipWidth - 14)
      : relX + 14;
    els.chartTooltip.style.left = `${leftPx}px`;
    els.chartTooltip.style.top = "10px";
  }

  function updateTooltipFromClientX(clientX) {
    if (!state.chartGeom || state.chartPoints.length === 0) return;
    const rect = els.chartSvg.getBoundingClientRect();
    if (rect.width <= 0) return;
    const { width, pad, plotW } = state.chartGeom;
    const svgX = ((clientX - rect.left) / rect.width) * width;
    const clampedX = Math.max(pad.left, Math.min(pad.left + plotW, svgX));
    const ratio = (clampedX - pad.left) / plotW;
    const idx = Math.round(ratio * (state.chartPoints.length - 1));
    showTooltipAtIndex(idx);
  }

  function hideTooltip() {
    els.chartTooltip.hidden = true;
    const crosshair = document.getElementById("chart-crosshair");
    if (crosshair) {
      crosshair.setAttribute("visibility", "hidden");
    }
  }

  function renderForecast(data) {
    state.forecast = data;
    if (data.tariff?.timezone) {
      state.timezone = data.tariff.timezone;
    }
    syncHorizonButtons(data.horizon_hours);
    updateStatusPill();

    const tzShort = getTimeZoneShort(activeTimeZone());
    const pvNote = data.pv_source && data.pv_source !== "chronos-3"
      ? ` · PV ${data.pv_source.replace("ha_sensor:", "")}`
      : "";
    const conformalNote = data.conformal_applied ? " · Conformal ON" : "";
    els.chartSubtitle.textContent = `${data.entity_id} · ${data.horizon_hours}h · ${data.step_minutes}m · ${tzShort}${pvNote}${conformalNote}`;
    if (els.navBadgeHorizon) {
      els.navBadgeHorizon.textContent = data.horizon_hours >= 168 ? "7d" : `${data.horizon_hours}h`;
    }
    if (els.navBadgeRows) {
      els.navBadgeRows.textContent = String((data.steered || []).length);
    }
    if (els.sideMetaEntity) {
      els.sideMetaEntity.textContent = data.entity_id || "sensor.home_power";
    }
    if (els.sideMetaModel) {
      els.sideMetaModel.textContent = String(data.model_id || state.health?.model_id || "chronos-3-base").replace("amazon/", "");
    }
    if (els.sideMetaTz) {
      els.sideMetaTz.textContent = tzShort;
    }
    if (els.mpcContextMeta) {
      els.mpcContextMeta.textContent = `Active forecast: ${data.entity_id} · ${data.horizon_hours}h · ${data.step_minutes}m step · ${(data.steered || []).length} points`;
    }
    const prevSteps = state.mpcResult?.schedule?.steps || [];
    const nextSteered = data.steered || [];
    if (
      prevSteps.length > 0 &&
      (prevSteps.length !== nextSteered.length || prevSteps[0].time !== nextSteered[0]?.time)
    ) {
      state.mpcResult = null;
      if (els.publishMpcBtn) els.publishMpcBtn.disabled = true;
      if (els.mpcChartSubtitle) {
        els.mpcChartSubtitle.textContent = "Forecast changed. Re-run MPC Optimizer to refresh schedule.";
      }
      renderMpcChart(null);
    }

    const hasSteered = Boolean((data.statements || []).length > 0 || els.scenarioInput.value.trim());
    els.resetScenarioBtn.hidden = !hasSteered;

    syncLegendVisibility();
    renderHeroStrip(data);
    renderStatements(data.statements, data.steered || []);
    renderChart(data);
    renderKpis(data);
    renderAggregates(data.aggregates);
    renderPayloads(data);

    if (data.calibration) {
      renderCalibration({
        summary: data.calibration,
        runs: state.calibration?.runs || [],
        hourly_profile: state.calibration?.hourly_profile || [],
      });
    }
  }

  /* Saved Scenarios CRUD */
  function renderSavedScenarios(scenarios) {
    state.scenarios = scenarios || [];
    els.savedScenariosList.replaceChildren();
    if (state.scenarios.length === 0) {
      const empty = document.createElement("span");
      empty.className = "chip-placeholder";
      empty.textContent = "No saved scenarios.";
      els.savedScenariosList.appendChild(empty);
      return;
    }

    for (const sc of state.scenarios) {
      const wrap = document.createElement("span");
      wrap.className = "saved-chip-wrap";

      const applyBtn = document.createElement("button");
      applyBtn.type = "button";
      applyBtn.className = "saved-chip-btn";
      applyBtn.textContent = sc.name;
      applyBtn.addEventListener("click", () => {
        els.scenarioInput.value = sc.scenario_text;
        runForecast();
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "saved-chip-del";
      delBtn.setAttribute("aria-label", `Delete saved scenario ${sc.name}`);
      delBtn.textContent = "\u00D7";
      delBtn.addEventListener("click", async () => {
        try {
          await fetchJson(`api/scenarios/${sc.id}`, { method: "DELETE" });
          await refreshScenarios();
          showBanner(`Deleted scenario "${sc.name}".`);
        } catch (err) {
          showBanner(`Failed to delete scenario: ${err.message}`, true);
        }
      });

      wrap.append(applyBtn, delBtn);
      els.savedScenariosList.appendChild(wrap);
    }
  }

  async function refreshScenarios() {
    try {
      const data = await fetchJson("api/scenarios");
      const list = Array.isArray(data) ? data : (data.scenarios || []);
      renderSavedScenarios(list);
    } catch {
      /* keep non-fatal on initial load */
    }
  }

  async function saveCurrentScenario() {
    const scenarioText = els.scenarioInput.value.trim();
    if (!scenarioText) {
      showBanner("Enter a scenario prompt before saving.", true);
      return;
    }
    const name = els.scenarioNameInput.value.trim() || scenarioText.slice(0, 28);
    try {
      await fetchJson("api/scenarios", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          scenario_text: scenarioText,
          category: "custom",
          pinned: false,
        }),
      });
      els.scenarioNameInput.value = "";
      els.saveInlineRow.hidden = true;
      await refreshScenarios();
      showBanner(`Saved scenario "${name}".`);
    } catch (err) {
      showBanner(`Failed to save scenario: ${err.message}`, true);
    }
  }

  function formatDataQuality(dq, rowsFallback) {
    if (!dq) return `${rowsFallback} rows`;
    const parts = [`${dq.rows_out ?? rowsFallback} rows`];
    if (dq.unit_converted && dq.unit_converted !== "kW") parts.push(dq.unit_converted);
    if (dq.counter_resets_handled > 0) parts.push(`${dq.counter_resets_handled} reset${dq.counter_resets_handled > 1 ? "s" : ""}`);
    if (dq.outliers_clamped > 0) parts.push(`${dq.outliers_clamped} spike${dq.outliers_clamped > 1 ? "s" : ""}`);
    if (dq.gaps_filled > 0) parts.push(`${dq.gaps_filled} gap${dq.gaps_filled > 1 ? "s" : ""} filled`);
    if (dq.unavailable_dropped > 0) parts.push(`${dq.unavailable_dropped} dropped`);
    return parts.join(" · ");
  }

  /* CSV Upload */
  async function uploadCsvFile(file) {
    if (!file) return;
    els.csvUploadStatus.textContent = `Uploading ${file.name}...`;
    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("step_minutes", els.resolutionSelect.value || "60");
      const res = await fetch(apiUrl("api/upload-csv"), {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data?.detail || `HTTP ${res.status}`);
      }
      state.csvUploadId = data.upload_id;
      state.csvFilename = file.name;
      const dqSummary = formatDataQuality(data.data_quality, data.rows);
      els.csvUploadStatus.textContent = `${file.name}: ${dqSummary} (mean ${Number(data.mean_kw).toFixed(2)} kW)`;
      els.sourceSelect.value = "csv";
      updateOptionsSummary();
      await runForecast();
    } catch (err) {
      els.csvUploadStatus.textContent = `Upload failed: ${err.message}`;
      showBanner(`CSV upload error: ${err.message}`, true);
    }
  }

  function ensureBrowserTimezoneOption() {
    if (!els.cfgTimezone) return;
    try {
      const browserTz = Intl.DateTimeFormat().resolvedOptions().timeZone;
      if (!browserTz) return;
      const exists = Array.from(els.cfgTimezone.options).some((opt) => opt.value === browserTz);
      if (!exists) {
        const opt = document.createElement("option");
        opt.value = browserTz;
        opt.textContent = `${browserTz} (Browser)`;
        const customOpt = els.cfgTimezone.querySelector('option[value="__custom__"]');
        els.cfgTimezone.insertBefore(opt, customOpt || null);
      }
    } catch {
      /* ignore Intl errors */
    }
  }

  function syncTimezoneCustomVisibility() {
    if (!els.cfgTimezone || !els.cfgTimezoneCustom) return;
    const isCustom = els.cfgTimezone.value === "__custom__";
    els.cfgTimezoneCustom.hidden = !isCustom;
    if (isCustom && !els.cfgTimezoneCustom.value) {
      els.cfgTimezoneCustom.value = state.timezone && state.timezone !== "UTC" ? state.timezone : "";
    }
  }

  /* Settings Modal */
  function populateSettingsForm(cfg) {
    if (!cfg) return;
    ensureBrowserTimezoneOption();
    els.cfgTheme.value = getStoredScheme() || "system";
    if (cfg.model_id) els.cfgModelId.value = cfg.model_id;
    if (cfg.device) els.cfgDevice.value = cfg.device;
    els.cfgHaUrl.value = cfg.ha_url || "";
    els.cfgHaToken.value = cfg.ha_token || "";
    els.cfgHaTariffEntity.value = cfg.ha_tariff_entity || "";
    if (els.cfgHaPvEntity) els.cfgHaPvEntity.value = cfg.ha_pv_forecast_entity || "";
    els.cfgEmhassUrl.value = cfg.emhass_url || "";
    els.cfgOllamaUrl.value = cfg.ollama_url || "";
    els.cfgOllamaModel.value = cfg.ollama_model || "llama3.2";
    els.cfgLat.value = cfg.open_meteo_lat ?? 52.52;
    els.cfgLon.value = cfg.open_meteo_lon ?? 13.41;

    const tzVal = (cfg.timezone || "UTC").trim();
    const hasOpt = Array.from(els.cfgTimezone.options).some((opt) => opt.value === tzVal);
    if (hasOpt) {
      els.cfgTimezone.value = tzVal;
      els.cfgTimezoneCustom.hidden = true;
    } else {
      els.cfgTimezone.value = "__custom__";
      els.cfgTimezoneCustom.hidden = false;
      els.cfgTimezoneCustom.value = tzVal;
    }

    if (cfg.tariff_profile) els.cfgTariffProfile.value = cfg.tariff_profile;
    els.cfgTariffRate.value = cfg.tariff_per_kwh ?? 0.28;
    els.cfgExportRate.value = cfg.export_tariff_per_kwh ?? 0.08;
    els.cfgStandingCharge.value = cfg.standing_charge_per_day ?? 0.45;
    els.cfgPvDampening.value = cfg.pv_dampening ?? 1.0;
    els.cfgCurrency.value = cfg.currency || "USD";
    els.cfgConformal.checked = Boolean(cfg.conformal_calibrate);
  }

  async function openSettingsModal() {
    els.settingsStatus.hidden = true;
    els.connTestResults.hidden = true;
    els.settingsDialog.showModal();
    try {
      const cfg = await fetchJson("api/settings");
      populateSettingsForm(cfg);
    } catch (err) {
      showBanner(`Failed to load settings: ${err.message}`, true, els.settingsStatus);
    }
  }

  async function testConnections() {
    els.testConnectionsBtn.disabled = true;
    els.connTestResults.hidden = false;
    els.connTestResults.textContent = "Testing endpoints...";
    try {
      const result = await fetchJson("api/connections/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ha_url: els.cfgHaUrl.value.trim() || null,
          ha_token: els.cfgHaToken.value.trim() || null,
          emhass_url: els.cfgEmhassUrl.value.trim() || null,
          ollama_url: els.cfgOllamaUrl.value.trim() || null,
          test_open_meteo: true,
        }),
      });
      els.connTestResults.replaceChildren();
      for (const target of result.targets || []) {
        const chip = document.createElement("span");
        chip.className = `conn-chip ${target.ok ? "is-ok" : "is-err"}`;
        const lat = target.latency_ms !== null && target.latency_ms !== undefined
          ? ` (${Number(target.latency_ms).toFixed(0)}ms)`
          : "";
        chip.textContent = `${target.name}: ${target.status}${lat}`;
        if (target.detail) {
          chip.title = target.detail;
        }
        els.connTestResults.appendChild(chip);
      }
    } catch (err) {
      els.connTestResults.textContent = `Connection test failed: ${err.message}`;
    } finally {
      els.testConnectionsBtn.disabled = false;
    }
  }

  async function saveSettings(event) {
    event.preventDefault();
    els.settingsStatus.hidden = true;
    applyThemePreference(els.cfgTheme.value);

    const chosenTz = els.cfgTimezone.value === "__custom__"
      ? (els.cfgTimezoneCustom.value.trim() || "UTC")
      : (els.cfgTimezone.value || "UTC");

    const payload = {
      model_id: els.cfgModelId.value,
      device: els.cfgDevice.value,
      ha_url: els.cfgHaUrl.value.trim(),
      ha_token: els.cfgHaToken.value.trim(),
      ha_tariff_entity: els.cfgHaTariffEntity.value.trim(),
      ha_pv_forecast_entity: els.cfgHaPvEntity ? els.cfgHaPvEntity.value.trim() : "",
      emhass_url: els.cfgEmhassUrl.value.trim(),
      ollama_url: els.cfgOllamaUrl.value.trim(),
      ollama_model: els.cfgOllamaModel.value.trim() || "llama3.2",
      open_meteo_lat: Number(els.cfgLat.value),
      open_meteo_lon: Number(els.cfgLon.value),
      timezone: chosenTz,
      tariff_profile: els.cfgTariffProfile.value,
      tariff_per_kwh: Number(els.cfgTariffRate.value),
      export_tariff_per_kwh: Number(els.cfgExportRate.value),
      standing_charge_per_day: Number(els.cfgStandingCharge.value),
      pv_dampening: Number(els.cfgPvDampening.value),
      currency: els.cfgCurrency.value.trim().toUpperCase() || "USD",
      conformal_calibrate: els.cfgConformal.checked,
    };

    try {
      const updated = await fetchJson("api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const prevTz = state.timezone;
      const prevPvEntity = state.haPvForecastEntity;
      state.timezone = updated.timezone || chosenTz || "UTC";
      state.haPvForecastEntity = updated.ha_pv_forecast_entity ?? payload.ha_pv_forecast_entity;
      els.modelSelect.value = updated.model_id || payload.model_id;
      els.tariffProfileSelect.value = updated.tariff_profile || payload.tariff_profile;
      els.tariffInput.value = updated.tariff_per_kwh ?? payload.tariff_per_kwh;
      els.pvDampeningInput.value = updated.pv_dampening ?? payload.pv_dampening;
      els.pvDampeningOut.textContent = `${Number(els.pvDampeningInput.value).toFixed(2)}x`;
      els.conformalCheckbox.checked = Boolean(updated.conformal_calibrate);
      state.exportTariffPerKwh = updated.export_tariff_per_kwh ?? payload.export_tariff_per_kwh;
      state.standingChargePerDay = updated.standing_charge_per_day ?? payload.standing_charge_per_day;
      updateOptionsSummary();

      els.settingsDialog.close();
      const health = await fetchJson("api/health");
      renderHealth(health);
      if (state.forecast && (prevTz !== state.timezone || prevPvEntity !== state.haPvForecastEntity)) {
        await runForecast();
      }
      showBanner("Settings saved.");
    } catch (err) {
      showBanner(`Save failed: ${err.message}`, true, els.settingsStatus);
    }
  }

  async function loadHaSnippet() {
    try {
      const entityId = els.entityInput.value.trim() || "sensor.home_power";
      const workerUrl = new URL(".", window.location.href).toString().replace(/\/+$/, "");
      const data = await fetchJson(`api/ha-snippet?worker_url=${encodeURIComponent(workerUrl)}&entity_id=${encodeURIComponent(entityId)}`);
      els.haYamlView.textContent = data.yaml || "# No YAML returned";
      state.haYamlLoaded = true;
    } catch (err) {
      els.haYamlView.textContent = `# Failed to load HA snippet: ${err.message}`;
    }
  }

  function renderMpcChart(schedule) {
    const svg = els.mpcChartSvg;
    if (!svg) return;
    svg.replaceChildren(svgEl("title", {}, "ChronosCast MPC Battery SoC and Dispatch Chart"));
    const steps = schedule?.steps || [];
    if (steps.length === 0) {
      svg.appendChild(
        svgEl(
          "text",
          {
            x: 580,
            y: 145,
            fill: "var(--ink-3)",
            "font-size": "13",
            "text-anchor": "middle",
          },
          "Run MPC Optimizer to compute battery SoC and dispatch schedule."
        )
      );
      return;
    }

    const w = 1160;
    const h = 290;
    const pad = { top: 20, right: 56, bottom: 38, left: 56 };
    const plotW = w - pad.left - pad.right;
    const plotH = h - pad.top - pad.bottom;

    const maxPos = Math.max(
      1.0,
      ...steps.map((s) => Math.max(Number(s.battery_discharge_kw || 0), Number(s.ev_charge_kw || 0)))
    );
    const maxNeg = Math.max(1.0, ...steps.map((s) => Number(s.battery_charge_kw || 0)));
    const pMax = Math.ceil(maxPos * 1.15);
    const pMin = -Math.ceil(maxNeg * 1.15);
    const spanP = Math.max(1.0, pMax - pMin);

    const xSlot = plotW / Math.max(1, steps.length);
    const xCenter = (i) => pad.left + (i + 0.5) * xSlot;
    const yPower = (kw) => pad.top + plotH - ((kw - pMin) / spanP) * plotH;
    const ySoc = (soc) => pad.top + plotH - Math.max(0, Math.min(1, soc)) * plotH;
    const zeroY = yPower(0);

    for (let i = 0; i <= 4; i += 1) {
      const pVal = pMin + (spanP / 4) * i;
      const y = yPower(pVal);
      svg.appendChild(
        svgEl("line", {
          x1: pad.left,
          y1: y.toFixed(1),
          x2: w - pad.right,
          y2: y.toFixed(1),
          stroke: "var(--chart-grid)",
          "stroke-width": Math.abs(pVal) < 0.01 ? "1.5" : "1",
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: pad.left - 8,
            y: (y + 4).toFixed(1),
            fill: "var(--ink-3)",
            "font-size": "10.5",
            "font-family": "ui-monospace, monospace",
            "text-anchor": "end",
          },
          `${pVal.toFixed(1)} kW`
        )
      );

      const socPct = i * 25;
      const ys = ySoc(socPct / 100);
      svg.appendChild(
        svgEl(
          "text",
          {
            x: w - pad.right + 8,
            y: (ys + 4).toFixed(1),
            fill: "var(--steel)",
            "font-size": "10.5",
            "font-family": "ui-monospace, monospace",
            "text-anchor": "start",
          },
          `${socPct}%`
        )
      );
    }

    svg.appendChild(
      svgEl("line", {
        x1: pad.left,
        y1: zeroY.toFixed(1),
        x2: w - pad.right,
        y2: zeroY.toFixed(1),
        stroke: "var(--border-strong)",
        "stroke-width": "1.2",
      })
    );

    const hasEv = steps.some((s) => Number(s.ev_charge_kw || 0) > 0.001);
    const barW = Math.max(2.5, xSlot * (hasEv ? 0.36 : 0.62));
    const evBarW = Math.max(2, xSlot * 0.32);
    const socCoords = [];
    for (let i = 0; i < steps.length; i += 1) {
      const s = steps[i];
      const cx = xCenter(i);
      const batX = hasEv ? cx - barW - 1 : cx - barW / 2;
      const dis = Number(s.battery_discharge_kw || 0);
      const chg = Number(s.battery_charge_kw || 0);
      const ev = Number(s.ev_charge_kw || 0);
      const soc = Number(s.soc || 0);
      const tipBase = `${formatTzShort(s.time)} | SoC ${(soc * 100).toFixed(1)}%`;

      if (dis > 0.001) {
        const yTop = yPower(dis);
        const rect = svgEl("rect", {
          x: batX.toFixed(1),
          y: yTop.toFixed(1),
          width: barW.toFixed(1),
          height: Math.max(1, zeroY - yTop).toFixed(1),
          rx: 2,
          fill: "var(--forest)",
          "fill-opacity": "0.82",
        });
        rect.appendChild(svgEl("title", {}, `${tipBase} | Discharge ${dis.toFixed(2)} kW`));
        svg.appendChild(rect);
      }
      if (chg > 0.001) {
        const yBot = yPower(-chg);
        const rect = svgEl("rect", {
          x: batX.toFixed(1),
          y: zeroY.toFixed(1),
          width: barW.toFixed(1),
          height: Math.max(1, yBot - zeroY).toFixed(1),
          rx: 2,
          fill: "var(--accent)",
          "fill-opacity": "0.8",
        });
        rect.appendChild(svgEl("title", {}, `${tipBase} | Charge ${chg.toFixed(2)} kW`));
        svg.appendChild(rect);
      }
      if (ev > 0.001) {
        const yTop = yPower(ev);
        const rect = svgEl("rect", {
          x: (cx + 1).toFixed(1),
          y: yTop.toFixed(1),
          width: evBarW.toFixed(1),
          height: Math.max(1, zeroY - yTop).toFixed(1),
          rx: 2,
          fill: "var(--ochre)",
          "fill-opacity": "0.84",
        });
        rect.appendChild(svgEl("title", {}, `${tipBase} | EV ${ev.toFixed(2)} kW`));
        svg.appendChild(rect);
      }

      socCoords.push(`${cx.toFixed(1)},${ySoc(soc).toFixed(1)}`);
    }

    svg.appendChild(
      svgEl("polyline", {
        points: socCoords.join(" "),
        fill: "none",
        stroke: "var(--steel)",
        "stroke-width": "2.4",
        "stroke-linejoin": "round",
        "stroke-linecap": "round",
      })
    );

    const tickCount = Math.min(8, steps.length);
    for (let t = 0; t < tickCount; t += 1) {
      const idx = Math.round((t / Math.max(1, tickCount - 1)) * (steps.length - 1));
      svg.appendChild(
        svgEl(
          "text",
          {
            x: xCenter(idx).toFixed(1),
            y: h - 10,
            fill: "var(--ink-3)",
            "font-size": "10.5",
            "font-family": "ui-monospace, monospace",
            "text-anchor": t === 0 ? "start" : t === tickCount - 1 ? "end" : "middle",
          },
          formatTzShort(steps[idx].time)
        )
      );
    }
  }

  function renderMpcResult(result) {
    state.mpcResult = result;
    const sched = result?.schedule;
    if (!sched) {
      if (els.publishMpcBtn) els.publishMpcBtn.disabled = true;
      renderMpcChart(null);
      return;
    }

    const cur = sched.currency || state.forecast?.tariff?.currency || "USD";
    els.mpcKpiOptCost.textContent = formatMoney(sched.optimized_cost, cur, 2);
    els.mpcKpiBaseCost.textContent = formatMoney(sched.baseline_cost, cur, 2);
    const sav = Number(sched.savings || 0);
    els.mpcKpiSavings.textContent = `${sav >= 0 ? "" : "-"}${formatMoney(Math.abs(sav), cur, 2)}`;
    els.mpcKpiSavings.className = sav >= 0 ? "kpi-neg" : "kpi-pos";
    els.mpcKpiFinalSoc.textContent = `${(Number(sched.final_soc || 0) * 100).toFixed(1)}%`;
    els.mpcKpiMaxReserve.textContent = `${Number(sched.max_reserve_kwh || 0).toFixed(2)} kWh`;
    els.mpcChartSubtitle.textContent = `${sched.status} · ${sched.solver} · ${sched.horizon_steps} steps (${sched.step_minutes}m) · ${Number(sched.solve_seconds || 0).toFixed(3)}s · ${sched.uncertainty_mode}`;

    renderMpcChart(sched);

    const haPayload = result.ha_sensor_payload || {};
    const haEntity = haPayload.entity_id || "sensor.chronoscast_mpc_schedule";
    els.mpcHaMeta.textContent = `POST /api/states/${haEntity}`;
    els.mpcHaJson.textContent = JSON.stringify(haPayload, null, 2);
    els.mpcMqttJson.textContent = JSON.stringify(result.mqtt_payload || {}, null, 2);
    els.mpcEmhassJson.textContent = JSON.stringify(result.emhass_schedule || {}, null, 2);
    if (els.publishMpcBtn) {
      els.publishMpcBtn.disabled = false;
    }
    if (els.navBadgeMpc) {
      els.navBadgeMpc.textContent = "Solved";
      els.navBadgeMpc.classList.add("is-ok");
      els.navBadgeMpc.classList.remove("is-warn");
    }
  }

  function buildMpcConfigFromForm() {
    const cfg = {
      battery_capacity_kwh: Math.max(0, Number(els.mpcBatteryCapacity.value) || 0),
      soc_init: Math.max(0, Math.min(1, (Number(els.mpcSocInit.value) || 0) / 100)),
      soc_min: Math.max(0, Math.min(1, (Number(els.mpcSocMin.value) || 0) / 100)),
      soc_max: Math.max(0, Math.min(1, (Number(els.mpcSocMax.value) || 0) / 100)),
      max_charge_kw: Math.max(0, Number(els.mpcMaxCharge.value) || 0),
      max_discharge_kw: Math.max(0, Number(els.mpcMaxDischarge.value) || 0),
      uncertainty_mode: els.mpcUncertaintyMode.value || "chance_constrained",
      chance_alpha: Math.max(0, Math.min(1, Number(els.mpcChanceAlpha.value) || 0)),
    };

    if (els.mpcEvEnabled.checked) {
      const depRaw = els.mpcEvDeparture.value.trim();
      cfg.ev = {
        enabled: true,
        battery_capacity_kwh: Math.max(1, Number(els.mpcEvCapacity.value) || 60),
        initial_soc: Math.max(0, Math.min(1, (Number(els.mpcEvInitSoc.value) || 0) / 100)),
        target_soc: Math.max(0, Math.min(1, (Number(els.mpcEvTargetSoc.value) || 0) / 100)),
        max_charge_kw: Math.max(0.5, Number(els.mpcEvMaxKw.value) || 7.4),
        departure_step: depRaw ? Math.max(1, Math.round(Number(depRaw))) : null,
      };
    }

    if (els.mpcDefEnabled.checked) {
      const endRaw = els.mpcDefEnd.value.trim();
      cfg.deferrable_loads = [
        {
          name: els.mpcDefName.value.trim() || "heat_pump",
          power_kw: Math.max(0.1, Number(els.mpcDefPower.value) || 2.5),
          duration_steps: Math.max(1, Math.round(Number(els.mpcDefDuration.value) || 3)),
          window_start_step: Math.max(0, Math.round(Number(els.mpcDefStart.value) || 0)),
          window_end_step: endRaw ? Math.max(1, Math.round(Number(endRaw))) : null,
          is_binary: Boolean(els.mpcDefBinary.checked),
        },
      ];
    }

    return cfg;
  }

  async function runMpcOptimizer() {
    if (!state.forecast || !Array.isArray(state.forecast.steered) || state.forecast.steered.length === 0) {
      showBanner("Run or load a forecast before optimizing.", true);
      return;
    }
    const origText = els.runMpcBtn.textContent;
    els.runMpcBtn.disabled = true;
    els.runMpcBtn.textContent = "Optimizing...";
    try {
      const payload = {
        load_forecast: state.forecast.steered,
        pv_forecast: state.forecast.pv_forecast || [],
        tariff_slots: state.forecast.tariff?.slots || [],
        step_minutes: state.forecast.step_minutes || 60,
        currency: state.forecast.tariff?.currency || null,
        mpc_config: buildMpcConfigFromForm(),
      };
      const result = await fetchJson("api/optimize/mpc", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      renderMpcResult(result);
      const cur = result.schedule?.currency || state.forecast?.tariff?.currency || "USD";
      showBanner(`MPC solved in ${Number(result.schedule?.solve_seconds || 0).toFixed(2)}s (savings ${formatMoney(result.schedule?.savings || 0, cur, 2)}).`);
    } catch (err) {
      if (String(err.message || "").includes("chronoscast[mpc]")) {
        els.mpcUnavailableBanner.hidden = false;
      }
      showBanner(`MPC optimizer error: ${err.message}`, true);
    } finally {
      const mpcUnavailable = Boolean(state.health && state.health.mpc_available === false);
      els.runMpcBtn.disabled = mpcUnavailable;
      els.runMpcBtn.textContent = origText;
    }
  }

  async function publishMpcSensor() {
    if (!state.mpcResult?.schedule) return;
    try {
      const entityId = state.mpcResult.ha_sensor_payload?.entity_id || "sensor.chronoscast_mpc_schedule";
      const resp = await fetchJson("api/publish/mpc", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          schedule: state.mpcResult.schedule,
          entity_id: entityId,
        }),
      });
      showBanner(`Published ${resp.entity_id} (state ${resp.state} kW) to Home Assistant.`);
    } catch (err) {
      showBanner(`MPC publish error: ${err.message}`, true);
    }
  }

  async function refreshCalibration() {
    try {
      const cal = await fetchJson("api/calibration");
      state.calibration = cal;
      renderCalibration(cal);
    } catch (err) {
      showBanner(`Calibration refresh failed: ${err.message}`, true);
    }
  }

  async function scoreRealizedRuns() {
    if (!els.scoreRunsBtn) return;
    els.scoreRunsBtn.disabled = true;
    try {
      const resp = await fetchJson("api/calibration/score", { method: "POST" });
      await refreshCalibration();
      showBanner(resp.detail || `Scored ${resp.scored_count} runs (${resp.pending_count} pending).`);
    } catch (err) {
      showBanner(`Scoring failed: ${err.message}`, true);
    } finally {
      els.scoreRunsBtn.disabled = false;
    }
  }

  async function runChronosBacktest() {
    if (!els.runBacktestBtn) return;
    const origText = els.runBacktestBtn.textContent;
    els.runBacktestBtn.disabled = true;
    els.runBacktestBtn.textContent = "Running Backtest...";
    try {
      const sourceMode = els.sourceSelect.value;
      const resp = await fetchJson("api/calibration/backtest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          entity_id: els.entityInput.value.trim() || "sensor.home_power",
          model_id: els.modelSelect.value || null,
          windows: 3,
          horizon_hours: 24,
          step_minutes: Number(els.resolutionSelect.value) || 60,
          use_demo: sourceMode === "demo",
          csv_upload_id: sourceMode === "csv" ? state.csvUploadId : null,
        }),
      });
      renderCalibration({
        summary: resp.summary,
        runs: resp.runs || [],
        hourly_profile: state.calibration?.hourly_profile || [],
      });
      await refreshCalibration();
      const shortModel = String(resp.model_id || "chronos-3").replace("amazon/", "");
      showBanner(`Scored ${resp.runs_scored} ${shortModel} backtest windows in ${Number(resp.elapsed_seconds).toFixed(2)}s.`);
    } catch (err) {
      showBanner(`Backtest failed: ${err.message}`, true);
    } finally {
      els.runBacktestBtn.disabled = false;
      els.runBacktestBtn.textContent = origText;
    }
  }

  async function runForecast() {
    setLoading(true);
    try {
      const sourceMode = els.sourceSelect.value;
      const scenarioText = els.scenarioInput.value.trim();
      const body = {
        entity_id: els.entityInput.value.trim() || "sensor.home_power",
        horizon_hours: state.horizonHours || 48,
        step_minutes: Number(els.resolutionSelect.value) || 60,
        model_id: els.modelSelect.value || null,
        scenario_text: scenarioText,
        tariff_profile: els.tariffProfileSelect.value || "tou_peak_offpeak",
        tariff_per_kwh: Number(els.tariffInput.value) || 0.28,
        export_tariff_per_kwh: state.exportTariffPerKwh,
        standing_charge_per_day: state.standingChargePerDay,
        timezone: state.timezone || "UTC",
        ha_pv_forecast_entity: state.haPvForecastEntity || null,
        pv_dampening: Number(els.pvDampeningInput.value) || 1.0,
        conformal_calibrate: els.conformalCheckbox.checked,
        use_demo: sourceMode === "demo",
        csv_upload_id: sourceMode === "csv" ? state.csvUploadId : null,
      };
      if (sourceMode === "csv" && !state.csvUploadId) {
        throw new Error("Please upload a CSV file before running with Uploaded CSV source.");
      }

      const data = await fetchJson("api/forecast", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });

      /* Auto-enable Baseline comparison when a scenario is active; calm default when cleared */
      if (scenarioText && (data.statements || []).length > 0) {
        state.showBaseline = true;
        els.toggleBaseline.checked = true;
      } else if (!scenarioText) {
        state.showBaseline = false;
        els.toggleBaseline.checked = false;
      }

      renderForecast(data);
      await Promise.allSettled([refreshCalibration(), loadHaSnippet()]);
      showBanner(`Forecast completed in ${Number(data.inference_seconds).toFixed(2)}s on ${data.device}.`);
    } catch (err) {
      showBanner(`Forecast error: ${err.message}`, true);
    } finally {
      setLoading(false);
    }
  }

  async function downloadCsvExport() {
    if (!state.forecast) return;
    try {
      const res = await fetch(apiUrl("api/export/csv"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.forecast),
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `chronoscast-${state.forecast.horizon_hours}h-forecast.csv`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      showBanner("Downloaded CSV forecast export.");
    } catch (err) {
      showBanner(`CSV export failed: ${err.message}`, true);
    }
  }

  function downloadJsonExport() {
    if (!state.forecast) return;
    const blob = new Blob([JSON.stringify(state.forecast, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `chronoscast-${state.forecast.horizon_hours}h-forecast.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showBanner("Downloaded JSON forecast export.");
  }

  function setupTabsForList(tablist) {
    const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
    const isPrimary = tablist.dataset.tabgroup === "primary";
    function selectTab(nextTab) {
      for (const tab of tabs) {
        const selected = tab === nextTab;
        tab.setAttribute("aria-selected", String(selected));
        tab.tabIndex = selected ? 0 : -1;
        const panel = document.getElementById(tab.dataset.panel);
        if (panel) {
          panel.hidden = !selected;
        }
      }
      if (isPrimary) {
        if (els.mainHeading && nextTab.dataset.title) {
          els.mainHeading.textContent = nextTab.dataset.title;
        }
        if (els.pageSubtitle && nextTab.dataset.sub) {
          els.pageSubtitle.textContent = nextTab.dataset.sub;
        }
      }
      if (nextTab.id === "tab-ha-yaml" && !state.haYamlLoaded) {
        loadHaSnippet();
      }
    }

    for (const tab of tabs) {
      tab.addEventListener("click", () => selectTab(tab));
      tab.addEventListener("keydown", (event) => {
        const idx = tabs.indexOf(tab);
        let nextIdx = -1;
        if (event.key === "ArrowRight" || event.key === "ArrowDown") nextIdx = (idx + 1) % tabs.length;
        else if (event.key === "ArrowLeft" || event.key === "ArrowUp") nextIdx = (idx - 1 + tabs.length) % tabs.length;
        else if (event.key === "Home") nextIdx = 0;
        else if (event.key === "End") nextIdx = tabs.length - 1;
        if (nextIdx >= 0) {
          event.preventDefault();
          tabs[nextIdx].focus();
          selectTab(tabs[nextIdx]);
        }
      });
    }
  }

  function setupTabs() {
    for (const tablist of document.querySelectorAll('[role="tablist"]')) {
      setupTabsForList(tablist);
    }
  }

  function setupTableSorting() {
    const sortButtons = Array.from(document.querySelectorAll(".sort-btn[data-sort-key]"));
    for (const btn of sortButtons) {
      btn.addEventListener("click", () => {
        const key = btn.dataset.sortKey;
        if (state.sortKey === key) {
          state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
        } else {
          state.sortKey = key;
          state.sortDir = "asc";
        }
        for (const other of sortButtons) {
          const th = other.closest("th");
          if (!th) continue;
          if (other === btn) {
            th.setAttribute("aria-sort", state.sortDir === "asc" ? "ascending" : "descending");
          } else {
            th.setAttribute("aria-sort", "none");
          }
        }
        renderForecastTable();
      });
    }

    els.tableFilterInput.addEventListener("input", () => {
      state.tableFilter = els.tableFilterInput.value;
      renderForecastTable();
    });
  }

  function setupDialogDismiss() {
    els.settingsOpenBtn.addEventListener("click", openSettingsModal);
    els.settingsCloseBtn.addEventListener("click", () => els.settingsDialog.close());
    els.settingsCancelBtn.addEventListener("click", () => els.settingsDialog.close());

    els.settingsDialog.addEventListener("close", () => {
      els.settingsDialog.returnValue = "";
    });

    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (e, dialog) => {
        const r = dialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      let pressedOutside = false;
      els.settingsDialog.addEventListener("pointerdown", (e) => {
        pressedOutside = outside(e, els.settingsDialog);
      });
      els.settingsDialog.addEventListener("pointerup", (e) => {
        if (pressedOutside && outside(e, els.settingsDialog)) {
          els.settingsDialog.close();
        }
      });
    }

    els.cfgTheme.addEventListener("change", () => {
      applyThemePreference(els.cfgTheme.value);
    });
    if (els.cfgTimezone) {
      els.cfgTimezone.addEventListener("change", syncTimezoneCustomVisibility);
    }
    els.testConnectionsBtn.addEventListener("click", testConnections);
    els.settingsForm.addEventListener("submit", saveSettings);
  }

  function bindEvents() {
    els.themeToggleBtn.addEventListener("click", toggleThemeTwoState);
    darkMediaQuery.addEventListener("change", updateThemeButtonState);
    window.addEventListener("storage", (e) => {
      if (e.key === THEME_KEY) {
        const stored = getStoredScheme();
        document.documentElement.dataset.theme = stored || getSystemScheme();
        if (els.metaColorScheme) {
          els.metaColorScheme.content = stored || "light dark";
        }
        if (els.cfgTheme) {
          els.cfgTheme.value = stored || "system";
        }
        updateThemeButtonState();
      }
    });
    window.addEventListener("message", (ev) => {
      if (ev.origin !== window.location.origin) return;
      if (ev.data && ev.data.type === "booyaka:theme" && (ev.data.theme === "light" || ev.data.theme === "dark")) {
        applyThemePreference(ev.data.theme);
      }
    });

    if (els.shortcutsBtn && els.shortcutsPopover) {
      els.shortcutsBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        setShortcutsOpen(els.shortcutsPopover.classList.contains("hidden"));
      });
      if (els.shortcutsCloseBtn) {
        els.shortcutsCloseBtn.addEventListener("click", () => setShortcutsOpen(false));
      }
      document.addEventListener("click", (e) => {
        if (
          !els.shortcutsPopover.classList.contains("hidden") &&
          !els.shortcutsPopover.contains(e.target) &&
          e.target !== els.shortcutsBtn
        ) {
          setShortcutsOpen(false);
        }
      });
    }

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        if (els.shortcutsPopover && !els.shortcutsPopover.classList.contains("hidden")) {
          setShortcutsOpen(false);
        }
        hideTooltip();
        return;
      }

      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        if (els.settingsDialog?.open) return;
        const forecastVisible = !document.getElementById("view-forecast")?.hidden;
        const mpcVisible = !document.getElementById("view-mpc")?.hidden;
        const accuracyVisible = !document.getElementById("view-accuracy")?.hidden;
        if (forecastVisible && els.runBtn && !els.runBtn.disabled) {
          event.preventDefault();
          els.runBtn.click();
        } else if (mpcVisible && els.runMpcBtn && !els.runMpcBtn.disabled) {
          event.preventDefault();
          els.runMpcBtn.click();
        } else if (accuracyVisible && els.runBacktestBtn && !els.runBacktestBtn.disabled) {
          event.preventDefault();
          els.runBacktestBtn.click();
        }
        return;
      }

      if (isEditableTarget(event.target) || event.ctrlKey || event.metaKey || event.altKey) {
        return;
      }

      if (event.key === "/") {
        const integrationsVisible = !document.getElementById("view-integrations")?.hidden;
        const hourlyVisible = !document.getElementById("panel-hourly")?.hidden;
        if (integrationsVisible && hourlyVisible && els.tableFilterInput) {
          event.preventDefault();
          els.tableFilterInput.focus();
        } else if (els.scenarioInput && !document.getElementById("view-forecast")?.hidden) {
          event.preventDefault();
          els.scenarioInput.focus();
        }
      } else if (event.key === "?") {
        event.preventDefault();
        setShortcutsOpen(els.shortcutsPopover?.classList.contains("hidden"));
      }
    });

    els.form.addEventListener("submit", (event) => {
      event.preventDefault();
      runForecast();
    });

    for (const btn of els.horizonButtons) {
      btn.addEventListener("click", () => {
        syncHorizonButtons(btn.dataset.horizon);
        runForecast();
      });
    }

    els.toggleSaveBtn.addEventListener("click", () => {
      els.saveInlineRow.hidden = !els.saveInlineRow.hidden;
      if (!els.saveInlineRow.hidden) {
        els.scenarioNameInput.focus();
      }
    });
    els.cancelSaveBtn.addEventListener("click", () => {
      els.saveInlineRow.hidden = true;
    });
    els.saveScenarioBtn.addEventListener("click", saveCurrentScenario);

    els.resetScenarioBtn.addEventListener("click", () => {
      els.scenarioInput.value = "";
      runForecast();
    });

    for (const ctrl of [
      els.resolutionSelect,
      els.modelSelect,
      els.tariffProfileSelect,
      els.sourceSelect,
      els.conformalCheckbox,
    ]) {
      ctrl.addEventListener("change", updateOptionsSummary);
    }

    els.pvDampeningInput.addEventListener("input", () => {
      els.pvDampeningOut.textContent = `${Number(els.pvDampeningInput.value).toFixed(2)}x`;
      updateOptionsSummary();
    });

    /* CSV Upload */
    els.csvFileInput.addEventListener("change", () => {
      const file = els.csvFileInput.files?.[0];
      if (file) uploadCsvFile(file);
    });
    els.csvDropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      els.csvDropzone.classList.add("is-dragover");
    });
    els.csvDropzone.addEventListener("dragleave", () => {
      els.csvDropzone.classList.remove("is-dragover");
    });
    els.csvDropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      els.csvDropzone.classList.remove("is-dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file) uploadCsvFile(file);
    });

    /* Chart overlay toggles */
    const chartToggleHandler = () => {
      state.showBaseline = els.toggleBaseline.checked;
      state.showPv = els.togglePv.checked;
      state.showNet = els.toggleNet.checked;
      state.showTariff = els.toggleTariff.checked;
      state.showEvents = els.toggleEvents.checked;
      syncLegendVisibility();
      if (state.forecast) renderChart(state.forecast);
    };
    for (const toggle of [els.toggleBaseline, els.togglePv, els.toggleNet, els.toggleTariff, els.toggleEvents]) {
      toggle.addEventListener("change", chartToggleHandler);
    }

    /* Pointer, touch, and keyboard chart inspection */
    els.chartSvg.addEventListener("pointermove", (event) => updateTooltipFromClientX(event.clientX));
    els.chartSvg.addEventListener("pointerdown", (event) => updateTooltipFromClientX(event.clientX));
    els.chartSvg.addEventListener("pointerleave", hideTooltip);
    els.chartSvg.addEventListener("blur", hideTooltip);
    els.chartSvg.addEventListener("keydown", (event) => {
      if (state.chartPoints.length === 0) return;
      let next = state.activeChartIdx < 0 ? 0 : state.activeChartIdx;
      if (event.key === "ArrowRight") next = Math.min(state.chartPoints.length - 1, next + 1);
      else if (event.key === "ArrowLeft") next = Math.max(0, next - 1);
      else if (event.key === "Home") next = 0;
      else if (event.key === "End") next = state.chartPoints.length - 1;
      else if (event.key === "Escape") {
        hideTooltip();
        return;
      } else {
        return;
      }
      event.preventDefault();
      showTooltipAtIndex(next);
    });

    if (els.runBacktestBtn) {
      els.runBacktestBtn.addEventListener("click", runChronosBacktest);
    }
    if (els.scoreRunsBtn) {
      els.scoreRunsBtn.addEventListener("click", scoreRealizedRuns);
    }
    els.refreshCalBtn.addEventListener("click", refreshCalibration);
    els.downloadJsonBtn.addEventListener("click", downloadJsonExport);
    els.downloadCsvBtn.addEventListener("click", downloadCsvExport);

    for (const btn of document.querySelectorAll(".copy-btn")) {
      btn.addEventListener("click", async () => {
        const target = document.getElementById(btn.dataset.target);
        if (!target) return;
        try {
          await navigator.clipboard.writeText(target.textContent);
          showBanner("Copied payload to clipboard.");
        } catch (err) {
          showBanner(`Clipboard copy failed: ${err.message}`, true);
        }
      });
    }

    if (els.runMpcBtn) {
      els.runMpcBtn.addEventListener("click", runMpcOptimizer);
    }
    if (els.publishMpcBtn) {
      els.publishMpcBtn.addEventListener("click", publishMpcSensor);
    }
    if (els.mpcEvEnabled && els.mpcEvFields) {
      els.mpcEvEnabled.addEventListener("change", () => {
        els.mpcEvFields.hidden = !els.mpcEvEnabled.checked;
      });
    }
    if (els.mpcDefEnabled && els.mpcDefFields) {
      els.mpcDefEnabled.addEventListener("change", () => {
        els.mpcDefFields.hidden = !els.mpcDefEnabled.checked;
      });
    }

    els.publishHafoBtn.addEventListener("click", async () => {
      if (!state.forecast) return;
      try {
        const payload = {
          entity_id: state.forecast.hafo_payload.entity_id,
          source_entity: state.forecast.entity_id,
          forecast: state.forecast.steered,
          tariff_summary: state.forecast.tariff || null,
          mpc_schedule: state.mpcResult?.schedule || state.forecast.mpc_schedule || null,
        };
        const resp = await fetchJson("api/publish/hafo", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        showBanner(`Published ${resp.entity_id} (state ${resp.state} kW) to Home Assistant.`);
      } catch (err) {
        showBanner(`HAFO publish error: ${err.message}`, true);
      }
    });

    els.publishEmhassBtn.addEventListener("click", async () => {
      if (!state.forecast) return;
      try {
        const em = state.forecast.emhass_payload;
        const resp = await fetchJson("api/publish/emhass", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            load_power_forecast: em.load_power_forecast,
            pv_power_forecast: em.pv_power_forecast,
            prediction_horizon: em.prediction_horizon,
            soc_init: em.soc_init,
            soc_final: em.soc_final,
            load_cost_forecast: em.load_cost_forecast || [],
            prod_price_forecast: em.prod_price_forecast || [],
          }),
        });
        showBanner(`Published ${resp.prediction_horizon}-step MPC plan to EMHASS.`);
      } catch (err) {
        showBanner(`EMHASS publish error: ${err.message}`, true);
      }
    });
  }

  async function init() {
    updateThemeButtonState();
    setupTabs();
    setupTableSorting();
    setupDialogDismiss();
    bindEvents();
    syncLegendVisibility();
    updateOptionsSummary();
    renderMpcChart(null);

    const [healthRes, demoRes, calRes, scenRes, settingsRes] = await Promise.allSettled([
      fetchJson("api/health"),
      fetchJson("api/demo"),
      fetchJson("api/calibration"),
      fetchJson("api/scenarios"),
      fetchJson("api/settings"),
    ]);

    if (healthRes.status === "fulfilled") {
      renderHealth(healthRes.value);
    } else {
      renderHealth(null);
    }

    if (settingsRes.status === "fulfilled") {
      const cfg = settingsRes.value;
      if (cfg.timezone) state.timezone = cfg.timezone;
      if (cfg.ha_pv_forecast_entity !== undefined) state.haPvForecastEntity = cfg.ha_pv_forecast_entity || "";
      if (cfg.model_id) els.modelSelect.value = cfg.model_id;
      if (cfg.tariff_profile) els.tariffProfileSelect.value = cfg.tariff_profile;
      if (cfg.tariff_per_kwh !== undefined) els.tariffInput.value = cfg.tariff_per_kwh;
      if (cfg.pv_dampening !== undefined) {
        els.pvDampeningInput.value = cfg.pv_dampening;
        els.pvDampeningOut.textContent = `${Number(cfg.pv_dampening).toFixed(2)}x`;
      }
      els.conformalCheckbox.checked = Boolean(cfg.conformal_calibrate);
      if (cfg.export_tariff_per_kwh !== undefined) state.exportTariffPerKwh = Number(cfg.export_tariff_per_kwh);
      if (cfg.standing_charge_per_day !== undefined) state.standingChargePerDay = Number(cfg.standing_charge_per_day);
      populateSettingsForm(cfg);
      updateOptionsSummary();
    }

    if (scenRes.status === "fulfilled") {
      const list = Array.isArray(scenRes.value) ? scenRes.value : (scenRes.value.scenarios || []);
      renderSavedScenarios(list);
    }

    if (calRes.status === "fulfilled") {
      state.calibration = calRes.value;
      renderCalibration(calRes.value);
    }

    if (demoRes.status === "fulfilled") {
      renderForecast(demoRes.value);
      loadHaSnippet();
    } else {
      showBanner(`Initial demo load failed: ${demoRes.reason?.message || "unknown error"}`, true);
    }
  }

  init();
})();
