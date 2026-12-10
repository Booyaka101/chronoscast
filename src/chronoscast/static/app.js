(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const state = {
    forecast: null,
    calibration: null,
    showBaseline: true,
    showPv: true,
    chartPoints: [],
    chartGeom: null,
  };

  const els = {
    badgeHealth: document.getElementById("badge-health"),
    badgeModel: document.getElementById("badge-model"),
    badgeDevice: document.getElementById("badge-device"),
    badgeLatency: document.getElementById("badge-latency"),
    badgeWeather: document.getElementById("badge-weather"),
    form: document.getElementById("forecast-form"),
    scenarioInput: document.getElementById("scenario-input"),
    horizonSelect: document.getElementById("horizon-select"),
    entityInput: document.getElementById("entity-input"),
    tariffInput: document.getElementById("tariff-input"),
    sourceSelect: document.getElementById("source-select"),
    runBtn: document.getElementById("run-btn"),
    statementsList: document.getElementById("statements-list"),
    toggleBaseline: document.getElementById("toggle-baseline"),
    togglePv: document.getElementById("toggle-pv"),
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
    calRunsBody: document.getElementById("cal-runs-body"),
    refreshCalBtn: document.getElementById("refresh-cal-btn"),
    hafoMeta: document.getElementById("hafo-meta"),
    hafoJson: document.getElementById("hafo-json"),
    emhassMeta: document.getElementById("emhass-meta"),
    emhassJson: document.getElementById("emhass-json"),
    hourlyBody: document.getElementById("hourly-body"),
    publishHafoBtn: document.getElementById("publish-hafo-btn"),
    publishEmhassBtn: document.getElementById("publish-emhass-btn"),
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

  function formatUtcShort(isoStr) {
    const dt = new Date(isoStr);
    if (Number.isNaN(dt.getTime())) {
      return String(isoStr).slice(0, 16);
    }
    const month = dt.toLocaleString("en-US", { month: "short", timeZone: "UTC" });
    const day = String(dt.getUTCDate()).padStart(2, "0");
    const hh = String(dt.getUTCHours()).padStart(2, "0");
    const mm = String(dt.getUTCMinutes()).padStart(2, "0");
    return `${month} ${day} ${hh}:${mm}`;
  }

  function showBanner(message, isError = false) {
    els.actionBanner.hidden = false;
    els.actionBanner.textContent = message;
    els.actionBanner.classList.toggle("is-ok", !isError);
    els.actionBanner.classList.toggle("is-err", isError);
  }

  function setLoading(isLoading) {
    els.runBtn.disabled = isLoading;
    const label = els.runBtn.querySelector(".btn-label");
    if (label) {
      label.textContent = isLoading ? "Running Chronos-3..." : "Run Forecast";
    }
  }

  function renderHealth(health) {
    if (!health) {
      els.badgeHealth.className = "badge badge-err";
      els.badgeHealth.innerHTML = '<span class="badge-dot" aria-hidden="true">&#9679;</span><span>Offline</span>';
      return;
    }
    els.badgeHealth.className = "badge badge-ok";
    els.badgeHealth.innerHTML = '<span class="badge-dot" aria-hidden="true">&#9679;</span><span>Ready</span>';
    els.badgeModel.textContent = `Model: ${health.model_id || "--"}`;
    const hw = health.cuda_available ? `${health.device} (RTX CUDA)` : `${health.device || "cpu"}`;
    els.badgeDevice.textContent = `Device: ${hw}`;
  }

  function renderStatements(statements) {
    els.statementsList.replaceChildren();
    if (!statements || statements.length === 0) {
      const empty = document.createElement("span");
      empty.className = "statement-empty";
      empty.textContent = "Baseline mode (no text steering statements applied).";
      els.statementsList.appendChild(empty);
      return;
    }
    for (const stmt of statements) {
      const pill = document.createElement("span");
      pill.className = "statement-pill";

      const typeTag = document.createElement("span");
      typeTag.className = "statement-type";
      typeTag.textContent = stmt.type;

      const text = document.createElement("span");
      text.textContent = stmt.sentence;

      pill.append(typeTag, text);
      els.statementsList.appendChild(pill);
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
    const arrow = Math.abs(deltaKwh) < 0.05 ? "" : deltaKwh > 0 ? "\u25B2 " : "\u25BC ";
    els.kpiDeltaKwh.textContent = `${arrow}${sign}${deltaKwh.toFixed(1)} kWh`;
    els.kpiDeltaKwh.className = `kpi-value ${deltaKwh > 0.05 ? "kpi-pos" : deltaKwh < -0.05 ? "kpi-neg" : ""}`;
    els.kpiDeltaPct.textContent = `${sign}${deltaPct.toFixed(1)}% vs unsteered (${sumBase.toFixed(1)} kWh)`;

    let peakPoint = null;
    for (const p of steered) {
      if (!peakPoint || p.p50 > peakPoint.p50) {
        peakPoint = p;
      }
    }
    if (peakPoint) {
      els.kpiPeakKw.textContent = `${peakPoint.p50.toFixed(2)} kW`;
      els.kpiPeakTime.textContent = `At ${formatUtcShort(peakPoint.time)} UTC`;
    } else {
      els.kpiPeakKw.textContent = "--";
      els.kpiPeakTime.textContent = "--";
    }

    els.kpiPvKwh.textContent = `${sumPv.toFixed(1)} kWh`;
    const netKwh = Math.max(0, sumSteered - sumPv);
    els.kpiNetKwh.textContent = `Net grid import est: ${netKwh.toFixed(1)} kWh`;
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
      cost.textContent = `Cost: $${agg.estimated_cost_p50.toFixed(2)} (${agg.currency})`;

      const band = document.createElement("span");
      band.className = "agg-detail";
      band.textContent = `Band: ${agg.total_kwh_p10.toFixed(1)}-${agg.total_kwh_p90.toFixed(1)} kWh ($${agg.estimated_cost_p10.toFixed(2)}-$${agg.estimated_cost_p90.toFixed(2)})`;

      card.append(label, main, cost, band);
      els.aggregatesGrid.appendChild(card);
    }
  }

  function renderCalibration(calData) {
    if (!calData) {
      return;
    }
    const summary = calData.summary;
    if (summary) {
      els.calMae.textContent = `${summary.mae.toFixed(3)} kW`;
      els.calRmse.textContent = `${summary.rmse.toFixed(3)} kW`;
      els.calCoverage.textContent = `${(summary.p10_p90_coverage * 100).toFixed(1)}%`;
      const skillPct = summary.skill_score * 100;
      const skillPrefix = skillPct >= 0 ? "+" : "";
      els.calSkill.textContent = `${skillPrefix}${skillPct.toFixed(1)}%`;
      els.calSkill.className = skillPct >= 0 ? "kpi-neg" : "kpi-pos";
    }

    const runs = calData.runs || [];
    els.calRunsBody.replaceChildren();
    if (runs.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 5;
      td.textContent = "No calibration runs logged yet.";
      tr.appendChild(td);
      els.calRunsBody.appendChild(tr);
      return;
    }

    for (const run of runs) {
      const tr = document.createElement("tr");
      const cells = [
        formatUtcShort(run.created_at),
        String(run.model_id || "--").replace("amazon/", ""),
        `${run.horizon_hours}h`,
        run.mae !== null && run.mae !== undefined ? `${Number(run.mae).toFixed(3)}` : "--",
        run.skill_score !== null && run.skill_score !== undefined
          ? `${(Number(run.skill_score) * 100).toFixed(1)}%`
          : "--",
      ];
      for (const val of cells) {
        const td = document.createElement("td");
        td.textContent = val;
        tr.appendChild(td);
      }
      els.calRunsBody.appendChild(tr);
    }
  }

  function renderPayloads(data) {
    const hafoEntity = data.hafo_payload?.entity_id || "sensor.chronoscast_home_power_forecast";
    els.hafoMeta.textContent = `POST /api/states/${hafoEntity}`;
    els.hafoJson.textContent = JSON.stringify(data.hafo_payload || {}, null, 2);

    const horizon = data.emhass_payload?.prediction_horizon || 0;
    els.emhassMeta.textContent = `POST /action/naive-mpc-optim (${horizon} steps, Watts)`;
    els.emhassJson.textContent = JSON.stringify(data.emhass_payload || {}, null, 2);

    els.hourlyBody.replaceChildren();
    const steered = data.steered || [];
    const baseline = data.baseline || [];
    const pv = data.pv_forecast || [];
    const pvMap = new Map(pv.map((p) => [p.time, p.p50]));

    if (steered.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7;
      td.textContent = "No forecast points available.";
      tr.appendChild(td);
      els.hourlyBody.appendChild(tr);
      return;
    }

    for (let i = 0; i < steered.length; i += 1) {
      const s = steered[i];
      const b = baseline[i];
      const baseVal = b ? b.p50 : s.p50;
      const delta = s.p50 - baseVal;
      const pvVal = pvMap.has(s.time) ? pvMap.get(s.time) : (pv[i] ? pv[i].p50 : 0);

      const tr = document.createElement("tr");
      const rowValues = [
        formatUtcShort(s.time),
        baseVal.toFixed(3),
        s.p10.toFixed(3),
        s.p50.toFixed(3),
        s.p90.toFixed(3),
        `${delta >= 0 ? "+" : ""}${delta.toFixed(3)}`,
        Number(pvVal).toFixed(3),
      ];
      for (const cellVal of rowValues) {
        const td = document.createElement("td");
        td.textContent = cellVal;
        tr.appendChild(td);
      }
      els.hourlyBody.appendChild(tr);
    }
  }

  function renderChart(data) {
    const svg = els.chartSvg;
    svg.replaceChildren();

    const histSlice = (data.history || []).slice(-48);
    const steered = data.steered || [];
    const baseline = data.baseline || [];
    const pv = data.pv_forecast || [];
    const pvByTime = new Map(pv.map((p) => [p.time, p.p50]));

    const points = [];
    for (const h of histSlice) {
      points.push({
        kind: "history",
        time: h.time,
        hist: Number(h.value),
        base: null,
        p10: null,
        p50: null,
        p90: null,
        pv: null,
      });
    }
    for (let i = 0; i < steered.length; i += 1) {
      const s = steered[i];
      const b = baseline[i];
      const pvVal = pvByTime.has(s.time) ? pvByTime.get(s.time) : (pv[i] ? pv[i].p50 : null);
      points.push({
        kind: "forecast",
        time: s.time,
        hist: null,
        base: b ? Number(b.p50) : null,
        p10: Number(s.p10),
        p50: Number(s.p50),
        p90: Number(s.p90),
        pv: pvVal !== null && pvVal !== undefined ? Number(pvVal) : null,
      });
    }

    state.chartPoints = points;
    if (points.length === 0) {
      state.chartGeom = null;
      return;
    }

    const width = 960;
    const height = 360;
    const pad = { top: 20, right: 24, bottom: 38, left: 54 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    let maxY = 1.0;
    for (const pt of points) {
      if (pt.hist !== null) maxY = Math.max(maxY, pt.hist);
      if (pt.p90 !== null) maxY = Math.max(maxY, pt.p90);
      if (state.showBaseline && pt.base !== null) maxY = Math.max(maxY, pt.base);
      if (state.showPv && pt.pv !== null) maxY = Math.max(maxY, pt.pv);
    }
    maxY = Math.ceil(maxY * 1.15 * 2) / 2;

    const xAt = (idx) =>
      points.length === 1
        ? pad.left + plotW / 2
        : pad.left + (idx / (points.length - 1)) * plotW;
    const yAt = (val) => pad.top + plotH - (Math.max(0, val) / maxY) * plotH;

    state.chartGeom = { width, height, pad, plotW, plotH, maxY, xAt, yAt };

    const gridSteps = 5;
    for (let i = 0; i <= gridSteps; i += 1) {
      const val = (maxY / gridSteps) * i;
      const y = yAt(val);
      svg.appendChild(
        svgEl("line", {
          x1: pad.left,
          y1: y,
          x2: width - pad.right,
          y2: y,
          stroke: "#233044",
          "stroke-width": i === 0 ? "1.5" : "1",
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: pad.left - 8,
            y: y + 4,
            fill: "#9fb0c7",
            "font-size": "11",
            "font-family": "ui-monospace, monospace",
            "text-anchor": "end",
          },
          `${val.toFixed(1)} kW`
        )
      );
    }

    const tickCount = Math.min(6, points.length);
    for (let t = 0; t < tickCount; t += 1) {
      const idx = Math.round((t / Math.max(1, tickCount - 1)) * (points.length - 1));
      const x = xAt(idx);
      svg.appendChild(
        svgEl("line", {
          x1: x,
          y1: pad.top + plotH,
          x2: x,
          y2: pad.top + plotH + 5,
          stroke: "#445570",
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x,
            y: height - 10,
            fill: "#9fb0c7",
            "font-size": "11",
            "font-family": "ui-monospace, monospace",
            "text-anchor": t === 0 ? "start" : t === tickCount - 1 ? "end" : "middle",
          },
          formatUtcShort(points[idx].time)
        )
      );
    }

    const forecastStartIdx = histSlice.length;
    if (forecastStartIdx > 0 && forecastStartIdx < points.length) {
      const nowX = xAt(forecastStartIdx);
      svg.appendChild(
        svgEl("rect", {
          x: nowX,
          y: pad.top,
          width: width - pad.right - nowX,
          height: plotH,
          fill: "#38bdf8",
          "fill-opacity": "0.04",
        })
      );
      svg.appendChild(
        svgEl("line", {
          x1: nowX,
          y1: pad.top,
          x2: nowX,
          y2: pad.top + plotH,
          stroke: "#475569",
          "stroke-dasharray": "4 4",
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: nowX + 6,
            y: pad.top + 13,
            fill: "#9fb0c7",
            "font-size": "11",
            "font-weight": "600",
          },
          "Forecast ->"
        )
      );
    }

    if (steered.length > 0) {
      const upper = [];
      const lower = [];
      for (let i = forecastStartIdx; i < points.length; i += 1) {
        const pt = points[i];
        const x = xAt(i);
        upper.push(`${x.toFixed(1)},${yAt(pt.p90).toFixed(1)}`);
        lower.unshift(`${x.toFixed(1)},${yAt(pt.p10).toFixed(1)}`);
      }
      svg.appendChild(
        svgEl("polygon", {
          points: `${upper.join(" ")} ${lower.join(" ")}`,
          fill: "#38bdf8",
          "fill-opacity": "0.22",
        })
      );
    }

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
          stroke: "#64748b",
          "stroke-width": "2",
        })
      );
    }

    if (state.showBaseline && steered.length > 0) {
      const baseCoords = [];
      for (let i = forecastStartIdx; i < points.length; i += 1) {
        if (points[i].base !== null) {
          baseCoords.push(`${xAt(i).toFixed(1)},${yAt(points[i].base).toFixed(1)}`);
        }
      }
      if (baseCoords.length > 0) {
        svg.appendChild(
          svgEl("polyline", {
            points: baseCoords.join(" "),
            fill: "none",
            stroke: "#94a3b8",
            "stroke-width": "2",
            "stroke-dasharray": "6 4",
          })
        );
      }
    }

    if (state.showPv && steered.length > 0) {
      const pvCoords = [];
      for (let i = forecastStartIdx; i < points.length; i += 1) {
        if (points[i].pv !== null) {
          pvCoords.push(`${xAt(i).toFixed(1)},${yAt(points[i].pv).toFixed(1)}`);
        }
      }
      if (pvCoords.length > 0) {
        svg.appendChild(
          svgEl("polyline", {
            points: pvCoords.join(" "),
            fill: "none",
            stroke: "#f59e0b",
            "stroke-width": "2",
            "stroke-dasharray": "2 3",
          })
        );
      }
    }

    if (steered.length > 0) {
      const steeredCoords = [];
      for (let i = forecastStartIdx; i < points.length; i += 1) {
        steeredCoords.push(`${xAt(i).toFixed(1)},${yAt(points[i].p50).toFixed(1)}`);
      }
      svg.appendChild(
        svgEl("polyline", {
          points: steeredCoords.join(" "),
          fill: "none",
          stroke: "#38bdf8",
          "stroke-width": "2.75",
        })
      );
    }

    const overlay = svgEl("g", { id: "chart-crosshair", visibility: "hidden" });
    overlay.appendChild(
      svgEl("line", {
        id: "crosshair-line",
        x1: 0,
        y1: pad.top,
        x2: 0,
        y2: pad.top + plotH,
        stroke: "#e2e8f0",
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
        fill: "#38bdf8",
        stroke: "#0b0f14",
        "stroke-width": "2",
      })
    );
    svg.appendChild(overlay);
  }

  function updateTooltipFromClientX(clientX) {
    if (!state.chartGeom || state.chartPoints.length === 0) {
      return;
    }
    const rect = els.chartSvg.getBoundingClientRect();
    if (rect.width <= 0) {
      return;
    }
    const { width, pad, plotW, xAt, yAt } = state.chartGeom;
    const svgX = ((clientX - rect.left) / rect.width) * width;
    const clampedX = Math.max(pad.left, Math.min(pad.left + plotW, svgX));
    const ratio = (clampedX - pad.left) / plotW;
    const idx = Math.max(0, Math.min(state.chartPoints.length - 1, Math.round(ratio * (state.chartPoints.length - 1))));
    const pt = state.chartPoints[idx];
    const px = xAt(idx);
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

    const rows = [];
    if (pt.kind === "history") {
      rows.push(["Observed", `${pt.hist.toFixed(3)} kW`]);
    } else {
      rows.push(["Steered p50", `${pt.p50.toFixed(3)} kW`]);
      rows.push(["p10 - p90", `${pt.p10.toFixed(2)} - ${pt.p90.toFixed(2)} kW`]);
      if (pt.base !== null) {
        const delta = pt.p50 - pt.base;
        rows.push(["Baseline p50", `${pt.base.toFixed(3)} kW`]);
        rows.push(["Delta", `${delta >= 0 ? "+" : ""}${delta.toFixed(3)} kW`]);
      }
      if (pt.pv !== null) {
        rows.push(["Solar PV", `${pt.pv.toFixed(3)} kW`]);
      }
    }

    els.chartTooltip.replaceChildren();
    const title = document.createElement("div");
    title.className = "tooltip-time";
    title.textContent = `${formatUtcShort(pt.time)} UTC`;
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

    els.chartTooltip.hidden = false;
    const stageRect = els.chartStage.getBoundingClientRect();
    const tipWidth = els.chartTooltip.offsetWidth || 200;
    const relX = ((px / width) * rect.width);
    const leftPx = relX + tipWidth + 24 > stageRect.width
      ? Math.max(8, relX - tipWidth - 14)
      : relX + 14;
    els.chartTooltip.style.left = `${leftPx}px`;
    els.chartTooltip.style.top = "12px";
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
    els.badgeModel.textContent = `Model: ${data.model_id}`;
    els.badgeDevice.textContent = `Device: ${data.device}`;
    els.badgeLatency.textContent = `Latency: ${Number(data.inference_seconds).toFixed(2)}s`;
    if (data.weather) {
      const cacheTag = data.weather.cached ? " (cached)" : "";
      els.badgeWeather.textContent = `Weather: ${data.weather.source}${cacheTag}`;
    }

    els.chartSubtitle.textContent = `${data.entity_id} | ${data.horizon_hours}h horizon (${data.step_minutes}m step) | ${data.history.length} history pts`;
    renderStatements(data.statements);
    renderChart(data);
    renderKpis(data);
    renderAggregates(data.aggregates);
    renderPayloads(data);

    if (data.calibration) {
      renderCalibration({
        summary: data.calibration,
        runs: state.calibration?.runs || [],
      });
    }
  }

  async function fetchJson(url, options = undefined) {
    const res = await fetch(url, options);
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

  async function refreshCalibration() {
    try {
      const cal = await fetchJson("/api/calibration");
      state.calibration = cal;
      renderCalibration(cal);
    } catch (err) {
      showBanner(`Calibration refresh failed: ${err.message}`, true);
    }
  }

  async function runForecast() {
    setLoading(true);
    try {
      const body = {
        entity_id: els.entityInput.value.trim() || "sensor.home_power",
        horizon_hours: Number(els.horizonSelect.value) || 48,
        scenario_text: els.scenarioInput.value.trim(),
        tariff_per_kwh: Number(els.tariffInput.value) || 0.28,
        use_demo: els.sourceSelect.value === "true",
      };
      const data = await fetchJson("/api/forecast", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      renderForecast(data);
      await refreshCalibration();
      showBanner(`Forecast completed in ${Number(data.inference_seconds).toFixed(2)}s on ${data.device}.`);
    } catch (err) {
      showBanner(`Forecast error: ${err.message}`, true);
    } finally {
      setLoading(false);
    }
  }

  function setupTabs() {
    const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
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
    }

    for (const tab of tabs) {
      tab.addEventListener("click", () => selectTab(tab));
      tab.addEventListener("keydown", (event) => {
        const idx = tabs.indexOf(tab);
        let nextIdx = -1;
        if (event.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
        else if (event.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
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

  function bindEvents() {
    els.form.addEventListener("submit", (event) => {
      event.preventDefault();
      runForecast();
    });

    for (const chip of document.querySelectorAll(".chip[data-scenario]")) {
      chip.addEventListener("click", () => {
        els.scenarioInput.value = chip.dataset.scenario || "";
        runForecast();
      });
    }

    els.toggleBaseline.addEventListener("change", () => {
      state.showBaseline = els.toggleBaseline.checked;
      if (state.forecast) renderChart(state.forecast);
    });

    els.togglePv.addEventListener("change", () => {
      state.showPv = els.togglePv.checked;
      if (state.forecast) renderChart(state.forecast);
    });

    els.chartSvg.addEventListener("pointermove", (event) => {
      updateTooltipFromClientX(event.clientX);
    });
    els.chartSvg.addEventListener("pointerleave", hideTooltip);

    els.refreshCalBtn.addEventListener("click", refreshCalibration);

    for (const btn of document.querySelectorAll(".copy-btn")) {
      btn.addEventListener("click", async () => {
        const target = document.getElementById(btn.dataset.target);
        if (!target) return;
        try {
          await navigator.clipboard.writeText(target.textContent);
          showBanner("Copied JSON payload to clipboard.");
        } catch (err) {
          showBanner(`Clipboard copy failed: ${err.message}`, true);
        }
      });
    }

    els.publishHafoBtn.addEventListener("click", async () => {
      if (!state.forecast) return;
      try {
        const payload = {
          entity_id: state.forecast.hafo_payload.entity_id,
          source_entity: state.forecast.entity_id,
          forecast: state.forecast.steered,
        };
        const resp = await fetchJson("/api/publish/hafo", {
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
        const resp = await fetchJson("/api/publish/emhass", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            load_power_forecast: em.load_power_forecast,
            pv_power_forecast: em.pv_power_forecast,
            prediction_horizon: em.prediction_horizon,
            soc_init: em.soc_init,
            soc_final: em.soc_final,
          }),
        });
        showBanner(`Published ${resp.prediction_horizon}-step MPC plan to EMHASS.`);
      } catch (err) {
        showBanner(`EMHASS publish error: ${err.message}`, true);
      }
    });
  }

  async function init() {
    setupTabs();
    bindEvents();

    const [healthRes, demoRes, calRes] = await Promise.allSettled([
      fetchJson("/api/health"),
      fetchJson("/api/demo"),
      fetchJson("/api/calibration"),
    ]);

    if (healthRes.status === "fulfilled") {
      renderHealth(healthRes.value);
    } else {
      renderHealth(null);
    }

    if (calRes.status === "fulfilled") {
      state.calibration = calRes.value;
      renderCalibration(calRes.value);
    }

    if (demoRes.status === "fulfilled") {
      renderForecast(demoRes.value);
    } else {
      showBanner(`Initial demo load failed: ${demoRes.reason?.message || "unknown error"}`, true);
    }
  }

  init();
})();
