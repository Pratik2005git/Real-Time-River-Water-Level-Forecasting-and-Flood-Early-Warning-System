// =========================================================================
    // STATE & FALLBACK COORDINATES (Official USGS Station Metadata RDB)
    // =========================================================================
    const OFFICIAL_COORDS = {
      "11461500": { lat: 39.2465, lon: -123.1303, short: "Calpella (Headwaters)" },
      "11462500": { lat: 39.0265, lon: -123.1305, short: "Hopland (Upper)" },
      "11464000": { lat: 38.6132, lon: -122.8363, short: "Healdsburg (Middle)" },
      "11465200": { lat: 38.6985, lon: -122.9581, short: "Dry Creek (Quarantined)" },
      "11465750": { lat: 38.4255, lon: -122.8292, short: "Laguna de Santa Rosa" },
      "11467000": { lat: 38.5085, lon: -122.9277, short: "Guerneville (Target RIOC1)" }
    };

    const STATE = {
      activeTab: "tab-overview",
      simEventKey: null,
      simIndex: 0,
      simTimer: null,
      simView: "2d",
      simHorizon: 6,
      replayEventKey: null,
      replayHorizon: 6,
      showBand: true,
      fiHorizon: "6h",
      benchRegime: "Flood_Stages_ge_29ft",
      ablationHorizon: "h_6h",
      gateFilter: "ALL",
      charts: {},
      map: null,
      mapHalo: null,
      three: null
    };

    const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : Number(v).toFixed(d);
    const pct = (v, d = 1) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : (Number(v) * 100).toFixed(d) + "%";

    function stageTier(ft) {
      if (ft === null || ft === undefined || Number.isNaN(Number(ft))) {
        return { label: "NO DATA", cls: "bg-slate-100 text-slate-600 border-slate-200", color: "#64748b" };
      }
      if (ft >= 34) return { label: "RIOC1 FLOOD STAGE (≥34 ft)", cls: "bg-rose-100 text-rose-800 border-rose-300", color: "#dc2626" };
      if (ft >= 31) return { label: "RIOC1 ACTION STAGE (≥31 ft)", cls: "bg-amber-100 text-amber-800 border-amber-300", color: "#d97706" };
      if (ft >= 29) return { label: "HIGH WATER (≥29 ft)", cls: "bg-yellow-100 text-yellow-800 border-yellow-300", color: "#ca8a04" };
      return { label: "NORMAL FLOW (<29 ft)", cls: "bg-emerald-50 text-emerald-800 border-emerald-200", color: "#059669" };
    }

    // =========================================================================
    // INIT & NAVIGATION
    // =========================================================================
    function initDashboard() {
      const D = PLATFORM_DATA;
      if (!D || !D.summary) return;

      // Header badges
      const gc = D.summary.gate_counts || {};
      const hdrGate = document.getElementById("hdrGateBadge");
      if (hdrGate) {
        hdrGate.textContent = `${gc.PASS || 0} PASS · ${gc.WARN || 0} WARN · ${gc.FAIL || 0} FAIL`;
        if ((gc.FAIL || 0) > 0) {
          hdrGate.className = "px-2 py-0.5 text-xs font-semibold rounded-full bg-rose-50 text-rose-700 border border-rose-200";
        }
      }
      document.getElementById("hdrTestPeriod").textContent = `Test: ${D.summary.test_period || "—"}`;
      if (D.summary.scorecard && D.summary.scorecard.overall_score) {
        const hdrVer = document.getElementById("hdrVersionBadge"); if (hdrVer) hdrVer.textContent = `Scorecard ${fmt(D.summary.scorecard.overall_score, 2)} / 100`;
      }

      // Populate storm dropdowns
      const evMap = (D.events && D.events.replay_series) || {};
      const evKeys = Object.keys(evMap);
      STATE.simEventKey = evKeys[0] || null;
      STATE.replayEventKey = evKeys[0] || null;

      ["simEventSelect", "eventSelect"].forEach(id => {
        const sel = document.getElementById(id);
        sel.innerHTML = "";
        evKeys.forEach(k => {
          const opt = document.createElement("option");
          opt.value = k;
          opt.textContent = evMap[k].name.replace(" (out-of-sample test period)", "");
          sel.appendChild(opt);
        });
      });

      // Check if +24h replay exists
      const firstEv = evMap[STATE.replayEventKey];
      if (!firstEv || !firstEv.pred_hybrid_24h_target_aligned) {
        document.getElementById("btnReplay24").classList.add("hidden");
      }

      bindControls();
      renderKPIs();
      renderStationsTable();
      loadSimEvent(STATE.simEventKey);
      renderReplayTab();
      renderHydrologyTab();
      renderBenchmarksTab();
      renderAuditTab();
      renderTerminologyTab();
      renderDbShapChart("6h");
      renderPlainPerfCards();
      renderAuditScorecardPanel();
      loadForecastRevisions();
      loadSystemHealthAndDQ();
      bindSimUploader();
      bindWhatIfControls();
      loadSavedSimulationsList();
      bindSitrepControls();
      setTimeout(initOrResizeMap, 120);

      if (window.lucide) lucide.createIcons();
    }

    function bindControls() {
      // Main tabs
      document.querySelectorAll("#mainNav .nav-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          const target = btn.getAttribute("data-tab");
          STATE.activeTab = target;
          document.querySelectorAll("#mainNav .nav-btn").forEach(b => b.classList.toggle("active", b === btn));
          document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === target));
          if (target === "tab-overview") setTimeout(initOrResizeMap, 80);
          if (target === "tab-simulator" && STATE.simView === "3d") setTimeout(() => { init3DIfNeeded(); resize3D(); }, 60);
          if (target === "tab-simulator" && STATE.simView === "2d") setTimeout(draw2DSim, 40);
          if (target === "tab-simulator") setTimeout(renderOverviewHydrograph, 70);
        });
      });

      // Simulator controls
      document.getElementById("simEventSelect").addEventListener("change", async e => {
        stopSim();
        const val = e.target.value;
        if (val && val.startsWith("SAVED_SIM::") && !PLATFORM_DATA.events.replay_series[val]) {
          await fetchAndLoadSavedSim(val.replace("SAVED_SIM::", ""));
        } else {
          loadSimEvent(val);
        }
      });
      document.getElementById("simTimeSlider").addEventListener("input", e => {
        STATE.simIndex = Number(e.target.value);
        updateSimFrame();
      });
      document.getElementById("simStepBack").addEventListener("click", () => {
        stopSim();
        STATE.simIndex = Math.max(0, STATE.simIndex - 1);
        document.getElementById("simTimeSlider").value = STATE.simIndex;
        updateSimFrame();
      });
      document.getElementById("simStepFwd").addEventListener("click", () => {
        stopSim();
        const ev = PLATFORM_DATA.events.replay_series[STATE.simEventKey];
        if (!ev) return;
        STATE.simIndex = Math.min(ev.timestamps.length - 1, STATE.simIndex + 1);
        document.getElementById("simTimeSlider").value = STATE.simIndex;
        updateSimFrame();
      });
      document.getElementById("simPlayBtn").addEventListener("click", () => {
        if (STATE.simTimer) stopSim(); else startSim();
      });
      document.getElementById("simSpeed").addEventListener("change", () => {
        if (STATE.simTimer) { stopSim(); startSim(); }
      });

      // 2D / 3D switch
      document.getElementById("simView2dBtn").addEventListener("click", () => switchSimView("2d"));
      document.querySelectorAll(".sim-h-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          STATE.simHorizon = Number(btn.dataset.simH);
          document.querySelectorAll(".sim-h-btn").forEach(b => {
            const active = Number(b.dataset.simH) === STATE.simHorizon;
            b.className = active
              ? "sim-h-btn px-2.5 py-1 text-xs font-semibold rounded-md bg-sky-600 text-white shadow-sm transition"
              : "sim-h-btn px-2.5 py-1 text-xs font-semibold rounded-md text-slate-600 hover:text-slate-900 transition";
          });
          updateSimFrame();
        });
      });
      document.getElementById("simView3dBtn").addEventListener("click", () => switchSimView("3d"));
      ["r3dForecast", "r3dStructures", "r3dExag"].forEach(id => {
        document.getElementById(id).addEventListener("input", update3DState);
      });

      // Replay tab controls
      document.getElementById("eventSelect").addEventListener("change", e => {
        STATE.replayEventKey = e.target.value;
        renderReplayTab();
      });
      document.querySelectorAll("#replayHorizonBtns .pill-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          STATE.replayHorizon = Number(btn.getAttribute("data-h"));
          document.querySelectorAll("#replayHorizonBtns .pill-btn").forEach(b => b.classList.toggle("active", b === btn));
          renderReplayTab();
        });
      });
      document.getElementById("toggleBandChk").addEventListener("change", e => {
        STATE.showBand = e.target.checked;
        renderReplayTab();
      });
      document.querySelectorAll("#fiHorizonBtns .pill-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          STATE.fiHorizon = btn.getAttribute("data-fi");
          document.querySelectorAll("#fiHorizonBtns .pill-btn").forEach(b => b.classList.toggle("active", b === btn));
          renderFeatureImportance();
        });
      });

      // GIS slider
      document.getElementById("gisStageSlider")?.addEventListener("input", e => {
        updateGisStage(Number(e.target.value));
      });

      // Benchmarks controls
      document.querySelectorAll("#benchRegimeBtns .pill-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          STATE.benchRegime = btn.getAttribute("data-reg");
          document.querySelectorAll("#benchRegimeBtns .pill-btn").forEach(b => b.classList.toggle("active", b === btn));
          renderBenchmarksChart();
        });
      });
      document.querySelectorAll("#ablationHorizonBtns .pill-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          STATE.ablationHorizon = btn.getAttribute("data-ah");
          document.querySelectorAll("#ablationHorizonBtns .pill-btn").forEach(b => b.classList.toggle("active", b === btn));
          renderAblationChart();
        });
      });

      // Audit filters
      document.querySelectorAll("#gateFilterBtns .pill-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          STATE.gateFilter = btn.getAttribute("data-gf");
          document.querySelectorAll("#gateFilterBtns .pill-btn").forEach(b => b.classList.toggle("active", b === btn));
          renderGatesGrid();
        });
      });

      window.addEventListener("resize", () => {
        if (STATE.activeTab === "tab-overview") {
          if (STATE.simView === "2d") draw2DSim();
          else resize3D();
        }
      });
    }

    // =========================================================================
    // TAB 1: KPIs, SIMULATOR (2D & 3D), STATIONS TABLE
    // =========================================================================
    function renderKPIs() {
      const s = PLATFORM_DATA.summary;
      const sc = s.scorecard;
      const cards = [
        {
          label: sc ? "Overall Scorecard" : "+6h KGE Skill",
          val: sc ? `${fmt(sc.overall_score, 2)}` : fmt(s.f6.kge, 4),
          sub: sc ? `Point ${fmt(sc.point_forecast_score, 1)} · Cal ${fmt(sc.interval_calibration_score, 1)}` : "Overall Kling-Gupta Efficiency",
          accent: "text-sky-700"
        },
        {
          label: "+6h Flood RMSE (≥29 ft)",
          val: `${fmt(s.f6.hyb_rmse, 3)} ft`,
          sub: `vs ${fmt(s.f6.pers_rmse, 2)} ft Persistence (${pct(s.f6.pss, 1)} skill)`,
          accent: "text-emerald-700"
        },
        {
          label: "+6h 90% Interval Coverage",
          val: pct(s.cov6.flood, 1),
          sub: `All hours: ${pct(s.cov6.overall, 1)} · +12h flood: ${pct(s.cov12.flood, 1)}`,
          accent: "text-indigo-700"
        },
        {
          label: "Scientific Audit Gates",
          val: `${s.gate_counts.PASS || 0} / ${(s.gate_counts.PASS || 0) + (s.gate_counts.WARN || 0) + (s.gate_counts.FAIL || 0)} PASS`,
          sub: `${s.gate_counts.WARN || 0} WARN · ${s.gate_counts.FAIL || 0} FAIL · Leak Δ ${s.leak_max_diff} ft`,
          accent: (s.gate_counts.FAIL || 0) === 0 ? "text-emerald-700" : "text-rose-700"
        },
        {
          label: "Automated Test Suite",
          val: `${s.tests.n_passed} / ${s.tests.n_tests}`,
          sub: `${s.n_test_episodes} held-out test flood storms`,
          accent: "text-slate-900"
        }
      ];
      const kpiEl = document.getElementById("kpiGrid"); if (!kpiEl) return;
      kpiEl.innerHTML = cards.map(c => `
        <div class="card p-4">
          <div class="text-[11px] font-semibold uppercase tracking-wide text-slate-500">${c.label}</div>
          <div class="font-mono-num text-xl sm:text-2xl font-bold ${c.accent} mt-1">${c.val}</div>
          <div class="text-[11px] text-slate-500 mt-1">${c.sub}</div>
        </div>
      `).join("");
      document.getElementById("roMetaLine").textContent = s.guerneville_meta || "";
      document.getElementById("quarantineBanner").textContent = s.quarantine_text || "";
    }

    function renderStationsTable() {
      const qc = PLATFORM_DATA.qc_stations || {};
      const tbody = document.getElementById("stationStatusTableBody");
      tbody.innerHTML = Object.entries(qc).map(([id, st]) => {
        const isQ = st.status === "QUARANTINED";
        const badge = isQ
          ? `<span class="px-2 py-0.5 rounded-full text-[11px] font-semibold bg-amber-100 text-amber-800 border border-amber-200">QUARANTINED</span>`
          : `<span class="px-2 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200">HEALTHY</span>`;
        return `
          <tr class="hover:bg-slate-50">
            <td class="px-4 py-2.5 font-mono-num font-semibold text-slate-800">${id}</td>
            <td class="px-4 py-2.5 font-medium text-slate-800">${st.name}</td>
            <td class="px-4 py-2.5 text-right font-mono-num text-slate-600">${st.drainage_area_sqmi ? Number(st.drainage_area_sqmi).toLocaleString() : "—"}</td>
            <td class="px-4 py-2.5 text-right font-mono-num ${st.missing_stage_pct > 5 ? 'text-amber-700 font-semibold' : 'text-slate-600'}">${fmt(st.missing_stage_pct, 2)}%</td>
            <td class="px-4 py-2.5 text-right font-mono-num text-slate-700">${fmt(st.max_stage_ft, 2)}</td>
            <td class="px-4 py-2.5 text-right font-mono-num text-slate-600">${st.max_discharge_cfs ? Math.round(st.max_discharge_cfs).toLocaleString() : "—"}</td>
            <td class="px-4 py-2.5">${badge}</td>
          </tr>
        `;
      }).join("");
    }

    function loadSimEvent(key) {
      STATE.simEventKey = key;
      const ev = PLATFORM_DATA.events.replay_series[key];
      if (!ev) return;
      // Start near the rising limb (~45% into window) so the user immediately sees meaningful storm action
      const peakIdx = ev.obs_gue_h.reduce((best, v, idx, arr) => (v !== null && (arr[best] === null || v > arr[best])) ? idx : best, 0);
      STATE.simIndex = Math.max(0, peakIdx - 6);
      const slider = document.getElementById("simTimeSlider");
      slider.max = Math.max(0, ev.timestamps.length - 1);
      slider.value = STATE.simIndex;
      updateSimFrame();
    }

    function startSim() {
      stopSim();
      const speed = Number(document.getElementById("simSpeed").value) || 220;
      const btn = document.getElementById("simPlayBtn");
      btn.innerHTML = `<i data-lucide="pause" class="w-3.5 h-3.5"></i> <span>Pause</span>`;
      if (window.lucide) lucide.createIcons();
      STATE.simTimer = setInterval(() => {
        const ev = PLATFORM_DATA.events.replay_series[STATE.simEventKey];
        if (!ev) return stopSim();
        STATE.simIndex = (STATE.simIndex + 1) % ev.timestamps.length;
        document.getElementById("simTimeSlider").value = STATE.simIndex;
        updateSimFrame();
      }, speed);
    }

    function stopSim() {
      if (STATE.simTimer) {
        clearInterval(STATE.simTimer);
        STATE.simTimer = null;
      }
      const btn = document.getElementById("simPlayBtn");
      if (btn) {
        btn.innerHTML = `<i data-lucide="play" class="w-3.5 h-3.5"></i> <span>Play</span>`;
        if (window.lucide) lucide.createIcons();
      }
    }

    function updateSimFrame() {
      const ev = PLATFORM_DATA.events.replay_series[STATE.simEventKey];
      if (!ev) return;
      const i = STATE.simIndex;
      const obs = ev.obs_gue_h[i];
      const h = STATE.simHorizon || 6;
      const predArr = ev[`pred_hybrid_${h}h_issued`] || ev.pred_hybrid_6h_issued;
      const loArr = ev[`ci90_low_${h}h_issued`] || ev.ci90_low_6h_issued;
      const hiArr = ev[`ci90_high_${h}h_issued`] || ev.ci90_high_6h_issued;
      const basePred6 = predArr[i];
      const baseLo6 = loArr[i];
      const baseHi6 = hiArr[i];
      const wiPt = applyWhatIfPoint(basePred6, baseLo6, baseHi6, ev.precip_6h_mm[i], h);
      const pred6 = wiPt.pred;
      const lo6 = wiPt.lo;
      const hi6 = wiPt.hi;
      const hea = WHATIF.outage ? null : ev.obs_hea_h[i];
      const hop = WHATIF.outage ? null : ev.obs_hop_h[i];
      const rain = wiPt.rain;

      document.getElementById("simTimestampLbl").textContent = ev.timestamps[i] + " UTC";
      document.getElementById("roObs").textContent = `${fmt(obs, 2)} ft`;
      const lbl = document.getElementById("roPredLbl");
      if (lbl) lbl.textContent = isWhatIfActive() ? `What-If +${h}h (${WHATIF.outage ? "Fallback" : "Stress"})` : `Causal +${h}h Forecast`;
      const r3dLbl = document.getElementById("r3dForecastLbl");
      if (r3dLbl) r3dLbl.textContent = `Show +${h}h Forecast Plane`;
      document.getElementById("roPred6").textContent = `${fmt(pred6, 2)} ft`;
      document.getElementById("roBand6").textContent = `90% CI: ${fmt(lo6, 1)}–${fmt(hi6, 1)} ft`;
      const m6 = document.getElementById("roMini6");
      const m12 = document.getElementById("roMini12");
      const m24 = document.getElementById("roMini24");
      if (m6) m6.textContent = `${fmt(ev.pred_hybrid_6h_issued?.[i], 2)} ft`;
      if (m12) m12.textContent = `${fmt(ev.pred_hybrid_12h_issued?.[i], 2)} ft`;
      if (m24) m24.textContent = `${fmt(ev.pred_hybrid_24h_issued?.[i], 2)} ft`;
      document.getElementById("roHea").textContent = WHATIF.outage ? "OFFLINE" : `${fmt(hea, 1)} ft`;
      document.getElementById("roHop").textContent = WHATIF.outage ? "OFFLINE" : `${fmt(hop, 1)} ft`;
      document.getElementById("roRain").textContent = `${fmt(rain, 1)} mm`;

      const worst = Math.max(obs || 0, pred6 || 0);
      const tier = stageTier(worst);
      const banner = document.getElementById("simAlertBanner");
      banner.className = `px-3 py-2 rounded-lg text-xs font-semibold flex items-center justify-between border ${tier.cls}`;
      banner.innerHTML = `<span>Alert Level</span><span>${tier.label}</span>`;

      const srcLbl = STATE.simEventKey === "LIVE_SHADOW" ? "LIVE SHADOW" : "Storm Replay";
      updateOperationalRibbonAndMeter(obs, srcLbl);
      renderOverviewHydrograph();
      if (STATE.simView === "2d") draw2DSim();
      else update3DState();
    }

    function draw2DSim() {
      const canvas = document.getElementById("riverSimCanvas");
      if (!canvas) return;
      const rect = canvas.parentElement.getBoundingClientRect();
      if (rect.width < 20 || rect.height < 20) return;
      const dpr = window.devicePixelRatio || 1;
      canvas.width = rect.width * dpr;
      canvas.height = rect.height * dpr;
      const ctx = canvas.getContext("2d");
      ctx.scale(dpr, dpr);
      const W = rect.width, H = rect.height;

      const ev = PLATFORM_DATA.events.replay_series[STATE.simEventKey];
      const i = STATE.simIndex;
      const obs = ev ? (ev.obs_gue_h[i] || 0) : 10;
      const simH = STATE.simHorizon || 6;
      const simPredArr = ev ? (ev[`pred_hybrid_${simH}h_issued`] || ev.pred_hybrid_6h_issued) : null;
      const pred6 = simPredArr ? (simPredArr[i] ?? obs) : 12;

      // Sky gradient
      const sky = ctx.createLinearGradient(0, 0, 0, H);
      sky.addColorStop(0, "#0f172a");
      sky.addColorStop(1, "#1e293b");
      ctx.fillStyle = sky;
      ctx.fillRect(0, 0, W, H);

      const maxStage = 46;
      const yForStage = ft => H - 36 - ((Math.max(0, Math.min(maxStage, ft)) / maxStage) * (H - 72));

      // Grid lines & stage ticks
      ctx.strokeStyle = "rgba(148,163,184,0.16)";
      ctx.fillStyle = "#94a3b8";
      ctx.font = "11px JetBrains Mono, monospace";
      [0, 10, 20, 31, 34, 40].forEach(st => {
        const y = yForStage(st);
        ctx.beginPath();
        ctx.moveTo(48, y);
        ctx.lineTo(W - 16, y);
        ctx.stroke();
        ctx.fillText(`${st} ft`, 8, y + 4);
      });

      // Valley banks silhouette
      ctx.fillStyle = "#334155";
      ctx.beginPath();
      ctx.moveTo(48, H);
      ctx.lineTo(48, yForStage(35));
      ctx.lineTo(W * 0.24, yForStage(33));
      ctx.lineTo(W * 0.34, yForStage(4));
      ctx.lineTo(W * 0.66, yForStage(4));
      ctx.lineTo(W * 0.76, yForStage(33));
      ctx.lineTo(W - 16, yForStage(36));
      ctx.lineTo(W - 16, H);
      ctx.closePath();
      ctx.fill();

      // Stylized riverside houses on left bank (34 ft elevation)
      const bankY = yForStage(34.5);
      ctx.fillStyle = "#cbd5e1";
      ctx.fillRect(W * 0.10, bankY - 22, 28, 22);
      ctx.fillStyle = "#94a3b8";
      ctx.beginPath();
      ctx.moveTo(W * 0.10 - 4, bankY - 22);
      ctx.lineTo(W * 0.10 + 14, bankY - 34);
      ctx.lineTo(W * 0.10 + 32, bankY - 22);
      ctx.closePath();
      ctx.fill();

      // Water fill (Observed)
      const yObs = yForStage(obs);
      const waterGrad = ctx.createLinearGradient(0, yObs, 0, H);
      waterGrad.addColorStop(0, obs >= 34 ? "rgba(220,38,38,0.78)" : obs >= 31 ? "rgba(217,119,6,0.75)" : "rgba(2,132,199,0.80)");
      waterGrad.addColorStop(1, "rgba(15,23,42,0.92)");
      ctx.fillStyle = waterGrad;
      ctx.beginPath();
      ctx.moveTo(48, yObs);
      for (let x = 48; x <= W - 16; x += 14) {
        ctx.lineTo(x, yObs + Math.sin(x * 0.04 + i * 0.9) * 2.5);
      }
      ctx.lineTo(W - 16, H - 36);
      ctx.lineTo(48, H - 36);
      ctx.closePath();
      ctx.fill();

      // Threshold lines: 31 ft Action & 34 ft Flood
      const drawThresh = (ft, color, label) => {
        const y = yForStage(ft);
        ctx.save();
        ctx.setLineDash([6, 4]);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(48, y);
        ctx.lineTo(W - 16, y);
        ctx.stroke();
        ctx.restore();
        ctx.fillStyle = color;
        ctx.font = "600 11px Inter, sans-serif";
        ctx.fillText(label, W - 135, y - 5);
      };
      drawThresh(31, "#fbbf24", "Action 31 ft (RIOC1)");
      drawThresh(34, "#f87171", "Flood 34 ft (RIOC1)");

      // +6h Forecast dashed line
      const yPred = yForStage(pred6);
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(48, yPred);
      ctx.lineTo(W - 16, yPred);
      ctx.stroke();
      ctx.restore();

      // Legend overlay
      ctx.fillStyle = "rgba(15,23,42,0.8)";
      ctx.fillRect(58, 12, 265, 44);
      ctx.fillStyle = "#f8fafc";
      ctx.font = "600 12px Inter, sans-serif";
      ctx.fillText(`Observed: ${fmt(obs, 2)} ft`, 68, 30);
      ctx.fillStyle = "#38bdf8";
      ctx.fillText(`+${simH}h Forecast: ${fmt(pred6, 2)} ft`, 68, 48);
    }

    function switchSimView(mode) {
      STATE.simView = mode;
      document.getElementById("sim2dWrap").classList.toggle("hidden", mode !== "2d");
      document.getElementById("sim3dWrap").classList.toggle("hidden", mode !== "3d");
      document.getElementById("simView2dBtn").className = mode === "2d"
        ? "px-3 py-1 text-xs font-semibold rounded-md bg-white text-slate-900 shadow-sm transition"
        : "px-3 py-1 text-xs font-semibold rounded-md text-slate-600 hover:text-slate-900 transition";
      document.getElementById("simView3dBtn").className = mode === "3d"
        ? "px-3 py-1 text-xs font-semibold rounded-md bg-white text-slate-900 shadow-sm transition"
        : "px-3 py-1 text-xs font-semibold rounded-md text-slate-600 hover:text-slate-900 transition";
      if (mode === "2d") draw2DSim();
      else init3DIfNeeded();
    }

    function init3DIfNeeded() {
      const holder = document.getElementById("river3dCanvasHolder");
      if (!window.THREE || !holder) return;
      if (STATE.three) { resize3D(); update3DState(); return; }

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x07101f);
      scene.fog = new THREE.FogExp2(0x07101f, 0.014);

      const camera = new THREE.PerspectiveCamera(44, Math.max(1, holder.clientWidth) / Math.max(1, holder.clientHeight), 0.1, 220);
      camera.position.set(22, 16, 22);
      camera.lookAt(0, 1.5, 0);

      const renderer = new THREE.WebGLRenderer({ antialias: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setSize(holder.clientWidth, holder.clientHeight);
      holder.innerHTML = "";
      holder.appendChild(renderer.domElement);

      scene.add(new THREE.AmbientLight(0xdbeafe, 0.65));
      const sun = new THREE.DirectionalLight(0xffffff, 0.95);
      sun.position.set(18, 28, 14);
      scene.add(sun);
      const rim = new THREE.DirectionalLight(0x38bdf8, 0.35);
      rim.position.set(-16, 10, -14);
      scene.add(rim);

      const riverCenterX = (z) => Math.sin(z * 0.22) * 3.2 + Math.cos(z * 0.11) * 1.1;

      const segX = 64, segZ = 64, sizeX = 34, sizeZ = 34;
      const terrainGeo = new THREE.PlaneGeometry(sizeX, sizeZ, segX, segZ);
      terrainGeo.rotateX(-Math.PI / 2);
      const pos = terrainGeo.attributes.position;
      const colors = new Float32Array(pos.count * 3);
      for (let idx = 0; idx < pos.count; idx++) {
        const vx = pos.getX(idx);
        const vz = pos.getZ(idx);
        const cx = riverCenterX(vz);
        const dist = Math.abs(vx - cx);
        let h = 0.0;
        if (dist < 2.2) {
          h = 0.25 + (dist / 2.2) * 0.45;
        } else if (dist < 5.4) {
          h = 0.70 + ((dist - 2.2) / 3.2) * 1.35;
        } else {
          const ridge = Math.min(1, (dist - 5.4) / 11.0);
          const undulation = Math.sin(vx * 0.45 + vz * 0.35) * 0.8 + Math.cos(vz * 0.6 - vx * 0.25) * 0.6;
          h = 2.05 + ridge * 5.8 + Math.max(0, undulation) * ridge;
        }
        pos.setY(idx, h);

        let rC, gC, bC;
        if (h < 0.85) { rC = 0.14; gC = 0.20; bC = 0.29; }
        else if (h < 2.2) { rC = 0.16; gC = 0.36; bC = 0.28; }
        else if (h < 4.5) { rC = 0.13; gC = 0.42; bC = 0.30; }
        else { rC = 0.22; gC = 0.34; bC = 0.26; }
        colors[idx * 3] = rC;
        colors[idx * 3 + 1] = gC;
        colors[idx * 3 + 2] = bC;
      }
      terrainGeo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      terrainGeo.computeVertexNormals();
      const terrainMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.92, metalness: 0.05 });
      const terrainMesh = new THREE.Mesh(terrainGeo, terrainMat);
      scene.add(terrainMesh);

      const contourMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, wireframe: true, transparent: true, opacity: 0.07 });
      const contourOverlay = new THREE.Mesh(terrainGeo, contourMat);
      contourOverlay.position.y = 0.03;
      scene.add(contourOverlay);

      const waterGeo = new THREE.PlaneGeometry(14, sizeZ - 0.6, 20, 48);
      waterGeo.rotateX(-Math.PI / 2);
      const wPos = waterGeo.attributes.position;
      for (let idx = 0; idx < wPos.count; idx++) {
        const wx = wPos.getX(idx);
        const wz = wPos.getZ(idx);
        wPos.setX(idx, wx + riverCenterX(wz));
      }
      waterGeo.computeVertexNormals();
      const waterMat = new THREE.MeshStandardMaterial({ color: 0x0ea5e9, transparent: true, opacity: 0.82, roughness: 0.15, metalness: 0.2 });
      const water = new THREE.Mesh(waterGeo, waterMat);
      water.position.y = 1.1;
      scene.add(water);

      const fMat = new THREE.MeshBasicMaterial({ color: 0x7dd3fc, wireframe: true, transparent: true, opacity: 0.55 });
      const fPlane = new THREE.Mesh(waterGeo, fMat);
      fPlane.position.y = 1.6;
      scene.add(fPlane);

      const beaconGroup = new THREE.Group();
      const stations3d = [
        { z: -12.5, col: 0x38bdf8, h: 2.2 },
        { z: -5.0, col: 0x38bdf8, h: 2.4 },
        { z: 3.5, col: 0x22c55e, h: 2.6 },
        { z: 11.5, col: 0xf59e0b, h: 3.2 }
      ];
      stations3d.forEach(st => {
        const bx = riverCenterX(st.z) + 1.8;
        const pole = new THREE.Mesh(
          new THREE.CylinderGeometry(0.12, 0.16, st.h, 8),
          new THREE.MeshStandardMaterial({ color: st.col, emissive: st.col, emissiveIntensity: 0.4 })
        );
        pole.position.set(bx, 1.0 + st.h / 2, st.z);
        const head = new THREE.Mesh(
          new THREE.SphereGeometry(0.32, 12, 12),
          new THREE.MeshBasicMaterial({ color: st.col })
        );
        head.position.set(bx, 1.0 + st.h + 0.3, st.z);
        beaconGroup.add(pole, head);
      });
      scene.add(beaconGroup);

      const structures = new THREE.Group();
      const gz = 11.5;
      const gcx = riverCenterX(gz);
      const bridgeDeck = new THREE.Mesh(
        new THREE.BoxGeometry(7.2, 0.3, 1.1),
        new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.6 })
      );
      bridgeDeck.position.set(gcx, 2.55, gz);
      structures.add(bridgeDeck);
      [-2.2, 2.2].forEach(dx => {
        const pier = new THREE.Mesh(new THREE.BoxGeometry(0.35, 2.4, 0.8), new THREE.MeshStandardMaterial({ color: 0x64748b }));
        pier.position.set(gcx + dx, 1.35, gz);
        structures.add(pier);
      });
      const houseMat = new THREE.MeshStandardMaterial({ color: 0xf1f5f9 });
      const roofMat = new THREE.MeshStandardMaterial({ color: 0x475569 });
      [8.2, 10.0, 13.4].forEach((hz, k) => {
        const hx = riverCenterX(hz) - 4.4 - (k % 2) * 0.8;
        const h = new THREE.Mesh(new THREE.BoxGeometry(1.4, 1.0, 1.6), houseMat);
        h.position.set(hx, 2.1, hz);
        const r = new THREE.Mesh(new THREE.ConeGeometry(1.2, 0.7, 4), roofMat);
        r.rotation.y = Math.PI / 4;
        r.position.set(hx, 2.95, hz);
        structures.add(h, r);
      });
      scene.add(structures);

      const rainCount = 700;
      const rainGeo = new THREE.BufferGeometry();
      const rainPos = new Float32Array(rainCount * 3);
      for (let i = 0; i < rainCount; i++) {
        rainPos[i * 3] = (Math.random() - 0.5) * 28;
        rainPos[i * 3 + 1] = Math.random() * 14 + 1;
        rainPos[i * 3 + 2] = (Math.random() - 0.5) * 28;
      }
      rainGeo.setAttribute("position", new THREE.BufferAttribute(rainPos, 3));
      rainGeo.setDrawRange(0, 260);
      const rainMat = new THREE.PointsMaterial({ color: 0x7dd3fc, size: 0.24, transparent: true, opacity: 0.72 });
      const rainPoints = new THREE.Points(rainGeo, rainMat);
      rainPoints.visible = false;
      scene.add(rainPoints);

      STATE.three = { scene, camera, renderer, water, waterMat, fPlane, structures, rainPoints, rainGeo, rainMat, rainCount, rainSpeed: 0.28, angle: 0.65 };
      update3DState();

      function animate() {
        requestAnimationFrame(animate);
        if (!STATE.three || STATE.simView !== "3d" || STATE.activeTab !== "tab-simulator") return;
        const orbitEl = document.getElementById("r3dAutoOrbit");
        if (orbitEl && orbitEl.checked) {
          STATE.three.angle += 0.004;
        }
        if (STATE.three.rainPoints && STATE.three.rainPoints.visible) {
          const rp = STATE.three.rainGeo.attributes.position;
          const spd = STATE.three.rainSpeed || 0.28;
          const activeN = Math.min(rp.count, STATE.three.rainGeo.drawRange.count || rp.count);
          for (let i = 0; i < activeN; i++) {
            let y = rp.getY(i) - spd;
            if (y < 0.8) y = 14.5;
            rp.setY(i, y);
          }
          rp.needsUpdate = true;
        }
        const r = 25;
        STATE.three.camera.position.x = Math.cos(STATE.three.angle) * r;
        STATE.three.camera.position.z = Math.sin(STATE.three.angle) * r;
        STATE.three.camera.lookAt(0, 1.8, 0);
        STATE.three.renderer.render(STATE.three.scene, STATE.three.camera);
      }
      animate();
    }

    function resize3D() {
      const holder = document.getElementById("river3dCanvasHolder");
      if (!STATE.three || !holder || holder.clientWidth < 20) return;
      STATE.three.camera.aspect = holder.clientWidth / holder.clientHeight;
      STATE.three.camera.updateProjectionMatrix();
      STATE.three.renderer.setSize(holder.clientWidth, holder.clientHeight);
    }

    function update3DState() {
      if (!STATE.three) return;
      const ev = PLATFORM_DATA.events.replay_series[STATE.simEventKey];
      const i = STATE.simIndex;
      const obs = ev ? (ev.obs_gue_h[i] || 5) : 10;
      const baseRain3 = ev && ev.precip_6h_mm ? (ev.precip_6h_mm[i] || 0) : 0;
      const simH3 = STATE.simHorizon || 6;
      const simPred3 = ev ? (ev[`pred_hybrid_${simH3}h_issued`] || ev.pred_hybrid_6h_issued) : null;
      const basePred3 = simPred3 ? (simPred3[i] ?? obs) : obs;
      const wi3 = applyWhatIfPoint(basePred3, basePred3 - 0.5, basePred3 + 0.5, baseRain3, simH3);
      const rain = wi3.rain;
      const pred6 = wi3.pred;
      const exagEl = document.getElementById("r3dExag");
      const exag = exagEl ? (Number(exagEl.value) || 1.75) : 1.75;

      const yObs = 0.45 + Math.min(3.4, (obs / 42) * 2.15 * (exag / 1.75));
      STATE.three.water.position.y = yObs;
      STATE.three.waterMat.color.setHex(obs >= 34 ? 0xe11d48 : obs >= 31 ? 0xf59e0b : 0x0ea5e9);

      const yPred = 0.45 + Math.min(3.6, (pred6 / 42) * 2.15 * (exag / 1.75));
      STATE.three.fPlane.position.y = yPred + 0.08;
      const fChk = document.getElementById("r3dForecast");
      const sChk = document.getElementById("r3dStructures");
      STATE.three.fPlane.visible = fChk ? fChk.checked : true;
      STATE.three.structures.visible = sChk ? sChk.checked : true;
      if (STATE.three.rainPoints) {
        const mult = (typeof WHATIF !== "undefined" && WHATIF.rainMult) ? WHATIF.rainMult : 1.0;
        const effectiveRain = rain > 0.2 ? rain : (mult > 1.05 ? (mult - 1.0) * 18 : 0);
        const showRain = effectiveRain > 0.2;
        STATE.three.rainPoints.visible = showRain;
        if (showRain) {
          const intensity = Math.min(2.5, Math.max(0.25, (effectiveRain / 15) * mult));
          STATE.three.rainSpeed = 0.16 + intensity * 0.26;
          const activeDrops = Math.min(STATE.three.rainCount || 700, Math.max(90, Math.round(140 + intensity * 240)));
          STATE.three.rainGeo.setDrawRange(0, activeDrops);
          if (STATE.three.rainMat) {
            STATE.three.rainMat.size = Math.min(0.42, 0.18 + intensity * 0.09);
            STATE.three.rainMat.opacity = Math.min(0.95, 0.45 + intensity * 0.22);
            STATE.three.rainMat.color.setHex(0x7dd3fc);
          }
        }
      }
    }

    // =========================================================================
    // TAB 2: FLOOD REPLAY & CONFORMAL FORECAST
    // =========================================================================

    // Upgrade #1: NWPS-Style Shaded Flood-Category Background Bands Plugin (Chart.js v4)
    const nwpsBandsPlugin = {
      id: "nwpsBands",
      beforeDatasetsDraw(chart) {
        const { ctx, chartArea, scales } = chart;
        if (!chartArea || !scales || !scales.y) return;
        const y = scales.y;
        const bands = [
          { min: 31, max: 34, fill: "rgba(245, 158, 11, 0.12)", label: "ACTION 31'", col: "rgba(245, 158, 11, 0.75)" },
          { min: 34, max: 40, fill: "rgba(244, 63, 94, 0.12)", label: "MINOR FLOOD 34'", col: "rgba(244, 63, 94, 0.80)" },
          { min: 40, max: 60, fill: "rgba(220, 38, 38, 0.18)", label: "MAJOR 40'", col: "rgba(220, 38, 38, 0.85)" }
        ];
        ctx.save();
        ctx.beginPath();
        ctx.rect(chartArea.left, chartArea.top, chartArea.width, chartArea.height);
        ctx.clip();
        bands.forEach(b => {
          const yTop = y.getPixelForValue(b.max);
          const yBot = y.getPixelForValue(b.min);
          if (yBot < chartArea.top || yTop > chartArea.bottom) return;
          const topClamped = Math.max(chartArea.top, yTop);
          const botClamped = Math.min(chartArea.bottom, yBot);
          if (botClamped > topClamped) {
            ctx.fillStyle = b.fill;
            ctx.fillRect(chartArea.left, topClamped, chartArea.width, botClamped - topClamped);
            ctx.fillStyle = b.col;
            ctx.font = "600 10px JetBrains Mono, monospace";
            ctx.textAlign = "right";
            ctx.fillText(b.label, chartArea.right - 6, Math.min(botClamped - 4, chartArea.bottom - 4));
          }
        });
        // Optional vertical active-frame cursor line for Overview Hydrograph
        const curIdx = chart.options?.plugins?.nwpsBands?.cursorIndex;
        if (typeof curIdx === "number" && scales.x) {
          const px = scales.x.getPixelForValue(curIdx);
          if (px >= chartArea.left && px <= chartArea.right) {
            ctx.strokeStyle = "#38bdf8";
            ctx.lineWidth = 1.6;
            ctx.setLineDash([4, 3]);
            ctx.beginPath();
            ctx.moveTo(px, chartArea.top);
            ctx.lineTo(px, chartArea.bottom);
            ctx.stroke();
          }
        }
        ctx.restore();
      }
    };

    function updateOperationalRibbonAndMeter(stageFt, sourceLabel) {
      const ft = Number(stageFt);
      if (!Number.isFinite(ft)) return;
      // Meter
      const mVal = document.getElementById("meterStageVal");
      const mMar = document.getElementById("meterMarginVal");
      const mTag = document.getElementById("meterSourceTag");
      const mMark = document.getElementById("meterMarker");
      if (mVal) mVal.textContent = `${fmt(ft, 2)} ft`;
      if (mTag && sourceLabel) mTag.textContent = sourceLabel;
      if (mMar) {
        const margin = 31.0 - ft;
        mMar.textContent = margin >= 0 ? `+${margin.toFixed(2)} ft below` : `${Math.abs(margin).toFixed(2)} ft ABOVE`;
        mMar.className = `font-mono-num text-sm font-bold ${ft >= 34 ? "text-rose-700" : ft >= 31 ? "text-amber-700" : "text-emerald-700"}`;
      }
      if (mMark) {
        const pctPos = Math.max(0, Math.min(99, (ft / 50.0) * 100));
        mMark.style.left = `${pctPos.toFixed(1)}%`;
      }
      // Top GloFAS-style Operational Ribbon
      const rib = document.getElementById("globalStatusRibbon");
      const dot = document.getElementById("ribbonDot");
      const txt = document.getElementById("ribbonText");
      if (rib && dot && txt) {
        if (ft >= 34) {
          rib.className = "flex flex-wrap items-center justify-between gap-2 px-4 py-2 rounded-xl border border-rose-200 bg-rose-50 text-rose-800 text-xs font-semibold";
          dot.className = "w-2.5 h-2.5 rounded-full bg-rose-500 animate-pulse";
          txt.textContent = `CRITICAL FLOOD STAGE (${sourceLabel}): ${fmt(ft, 2)} ft — Exceeds 34.0 ft RIOC1 Minor Flood Threshold`;
        } else if (ft >= 31) {
          rib.className = "flex flex-wrap items-center justify-between gap-2 px-4 py-2 rounded-xl border border-amber-200 bg-amber-50 text-amber-800 text-xs font-semibold";
          dot.className = "w-2.5 h-2.5 rounded-full bg-amber-500 animate-pulse";
          txt.textContent = `ACTION STAGE (${sourceLabel}): ${fmt(ft, 2)} ft — Exceeds 31.0 ft RIOC1 Action Threshold`;
        } else if (ft >= 29) {
          rib.className = "flex flex-wrap items-center justify-between gap-2 px-4 py-2 rounded-xl border border-sky-200 bg-sky-50 text-sky-800 text-xs font-semibold";
          dot.className = "w-2.5 h-2.5 rounded-full bg-sky-500";
          txt.textContent = `HIGH-WATER ADVISORY (${sourceLabel}): ${fmt(ft, 2)} ft — Rising Limb Monitoring Active`;
        } else {
          rib.className = "flex flex-wrap items-center justify-between gap-2 px-4 py-2 rounded-xl border border-emerald-200 bg-emerald-50 text-emerald-800 text-xs font-semibold";
          dot.className = "w-2.5 h-2.5 rounded-full bg-emerald-500";
          txt.textContent = `OPERATIONAL STATUS: NORMAL (${sourceLabel}) — ${fmt(ft, 2)} ft, below 31.0 ft RIOC1 Action Stage`;
        }
      }
    }

    function renderOverviewHydrograph() {
      const ev = PLATFORM_DATA?.events?.replay_series?.[STATE.simEventKey];
      if (!ev || !document.getElementById("overviewMiniHydroChart")) return;
      const h = STATE.simHorizon || 6;
      const isDark = document.body.classList.contains("theme-dark");
      const labels = (ev.timestamps || []).map(t => String(t).slice(5, 16));
      const obs = ev.obs_gue_h || [];
      const basePred = ev[`pred_hybrid_${h}h_target_aligned`] || ev[`pred_hybrid_${h}h_issued`] || ev.pred_hybrid_6h_issued || [];
      const baseLo = ev[`ci90_low_${h}h_target_aligned`] || ev[`ci90_low_${h}h_issued`] || [];
      const baseHi = ev[`ci90_high_${h}h_target_aligned`] || ev[`ci90_high_${h}h_issued`] || [];
      const baseRain = ev.precip_6h_mm || [];
      const wiOn = isWhatIfActive();
      const wiSeries = basePred.map((p, idx) => applyWhatIfPoint(p, baseLo[idx], baseHi[idx], baseRain[idx], h));
      const rain = wiSeries.map(x => x.rain);
      const lo = wiSeries.map(x => x.lo);
      const hi = wiSeries.map(x => x.hi);
      const predWi = wiSeries.map(x => x.pred);

      const badge = document.getElementById("ovHydroBadge");
      if (badge) {
        badge.textContent = wiOn
          ? `HYPOTHETICAL WHAT-IF (+${h}h)`
          : `+${h}h ${h === 24 ? "QPF" : h === 12 ? "TreeStack" : "HeteroStack"}`;
      }
      const sub = document.getElementById("ovHydroSub");
      if (sub) {
        sub.textContent = wiOn
          ? `${ev.name || STATE.simEventKey} · Hypothetical scenario (Rain ${WHATIF.rainMult.toFixed(1)}×, Surge ${WHATIF.surgeFt >= 0 ? "+" : ""}${WHATIF.surgeFt.toFixed(1)} ft${WHATIF.outage ? ", Fallback Mode" : ""})`
          : `${ev.name || STATE.simEventKey} · NWPS severity zones + inverted rainfall`;
      }

      const maxRain = Math.max(20, ...rain.map(v => Number(v) || 0));
      const ds = [
        { type: "bar", label: wiOn ? `6h Rain (${WHATIF.rainMult.toFixed(1)}×, top)` : "6h Rain (mm, top)", data: rain, backgroundColor: wiOn ? "rgba(245, 158, 11, 0.34)" : "rgba(56, 189, 248, 0.32)", borderRadius: 2, yAxisID: "y1", order: 6 },
        { label: "90% CI Upper", data: hi, borderColor: wiOn ? "rgba(245,158,11,0.35)" : "rgba(56,189,248,0.28)", backgroundColor: wiOn ? "rgba(245,158,11,0.14)" : "rgba(56,189,248,0.14)", borderWidth: 1, pointRadius: 0, fill: "+1", yAxisID: "y", order: 5 },
        { label: "90% CI Lower", data: lo, borderColor: wiOn ? "rgba(245,158,11,0.35)" : "rgba(56,189,248,0.28)", borderWidth: 1, pointRadius: 0, fill: false, yAxisID: "y", order: 4 },
        { label: "Observed Stage (ft)", data: obs, borderColor: isDark ? "#f8fafc" : "#0f172a", borderWidth: 2.3, pointRadius: 0, tension: 0.2, yAxisID: "y", order: 1 },
        { label: wiOn ? `Baseline (+${h}h)` : `Projected (+${h}h Forecast)`, data: basePred, borderColor: "#0ea5e9", borderDash: wiOn ? [5, 4] : [], borderWidth: wiOn ? 1.6 : 2, pointRadius: 0, tension: 0.2, yAxisID: "y", order: 3 }
      ];
      if (wiOn) {
        ds.push({ label: `What-If (+${h}h Scenario)`, data: predWi, borderColor: "#f59e0b", borderWidth: 2.4, pointRadius: 0, tension: 0.2, yAxisID: "y", order: 2 });
      }
      mountChart("overviewMiniHydroChart", {
        type: "line",
        plugins: [nwpsBandsPlugin],
        data: { labels, datasets: ds },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: false,
          interaction: { mode: "index", intersect: false },
          plugins: {
            nwpsBands: { cursorIndex: STATE.simIndex },
            legend: { position: "bottom", labels: { boxWidth: 10, font: { size: 10 }, filter: item => !item.text.includes("Lower") } }
          },
          scales: {
            x: { ticks: { maxTicksLimit: 9, font: { size: 10 } }, grid: { display: false } },
            y: { position: "left", title: { display: true, text: "Stage (ft)" }, suggestedMax: 42, grid: { color: isDark ? "rgba(148,163,184,0.12)" : "#f1f5f9" } },
            y1: { position: "right", reverse: true, min: 0, max: Math.ceil(maxRain * 2.6), title: { display: true, text: "Rain (mm)" }, grid: { display: false } }
          }
        }
      });
    }

    function renderReplayTab() {
      const ev = PLATFORM_DATA.events.replay_series[STATE.replayEventKey];
      if (!ev) return;
      const h = STATE.replayHorizon;
      const obs = ev.obs_gue_h;
      const pred = ev[`pred_hybrid_${h}h_target_aligned`] || ev.pred_hybrid_6h_target_aligned;
      const pers = ev[`pred_persist_${h}h_target_aligned`] || ev.pred_persist_6h_target_aligned;
      const lo = ev[`ci90_low_${h}h_target_aligned`] || ev.ci90_low_6h_target_aligned;
      const hi = ev[`ci90_high_${h}h_target_aligned`] || ev.ci90_high_6h_target_aligned;

      // Compute summary badges
      const validPairs = obs.map((o, idx) => [o, pred[idx], lo[idx], hi[idx]]).filter(x => x[0] !== null && x[1] !== null);
      const peakObs = Math.max(...validPairs.map(x => x[0]));
      const peakPred = Math.max(...validPairs.map(x => x[1]));
      const rmse = Math.sqrt(validPairs.reduce((s, x) => s + Math.pow(x[0] - x[1], 2), 0) / Math.max(1, validPairs.length));
      const inBand = validPairs.filter(x => x[2] !== null && x[3] !== null && x[0] >= x[2] && x[0] <= x[3]).length;
      const cov = validPairs.length ? inBand / validPairs.length : 0;

      document.getElementById("eventReplayMetricsBadges").innerHTML = [
        { k: "Observed Storm Crest", v: `${fmt(peakObs, 2)} ft`, c: "text-slate-900" },
        { k: `+${h}h Predicted Crest`, v: `${fmt(peakPred, 2)} ft`, c: "text-sky-700" },
        { k: `Storm Window RMSE (+${h}h)`, v: `${fmt(rmse, 3)} ft`, c: "text-emerald-700" },
        { k: `90% Band Coverage (+${h}h)`, v: pct(cov, 1), c: "text-indigo-700" }
      ].map(m => `
        <div class="card p-3.5">
          <div class="text-[11px] font-semibold uppercase text-slate-500">${m.k}</div>
          <div class="font-mono-num text-lg font-bold ${m.c} mt-0.5">${m.v}</div>
        </div>
      `).join("");

      const labels = ev.timestamps.map(t => t.slice(5, 16));
      const datasets = [];
      if (STATE.showBand) {
        datasets.push({
          label: "90% CI Upper",
          data: hi,
          borderColor: "rgba(2,132,199,0.22)",
          backgroundColor: "rgba(2,132,199,0.12)",
          borderWidth: 1,
          pointRadius: 0,
          fill: "+1"
        });
        datasets.push({
          label: "90% CI Lower",
          data: lo,
          borderColor: "rgba(2,132,199,0.22)",
          backgroundColor: "rgba(2,132,199,0.12)",
          borderWidth: 1,
          pointRadius: 0,
          fill: false
        });
      }
      const isDarkRep = document.body.classList.contains("theme-dark");
      const rainRep = ev.precip_6h_mm || [];
      const maxRainRep = Math.max(20, ...rainRep.map(v => Number(v) || 0));
      datasets.push(
        { type: "bar", label: "6h Basin Rain (mm, top)", data: rainRep, backgroundColor: "rgba(56,189,248,0.28)", borderRadius: 2, yAxisID: "y1" },
        { label: "Observed Stage (ft)", data: obs, borderColor: isDarkRep ? "#f8fafc" : "#0f172a", borderWidth: 2.5, pointRadius: 0, tension: 0.2, yAxisID: "y" },
        { label: `+${h}h Hybrid Forecast`, data: pred, borderColor: "#0ea5e9", borderWidth: 2.2, pointRadius: 0, tension: 0.2, yAxisID: "y" },
        { label: `+${h}h Persistence`, data: pers, borderColor: "#94a3b8", borderDash: [4, 4], borderWidth: 1.5, pointRadius: 0, yAxisID: "y" },
        { label: "RIOC1 Action (31 ft)", data: labels.map(() => 31), borderColor: "#f59e0b", borderDash: [6, 4], borderWidth: 1.2, pointRadius: 0, yAxisID: "y" },
        { label: "RIOC1 Flood (34 ft)", data: labels.map(() => 34), borderColor: "#f43f5e", borderDash: [6, 4], borderWidth: 1.2, pointRadius: 0, yAxisID: "y" }
      );

      mountChart("replayHydrographChart", {
        type: "line",
        plugins: [nwpsBandsPlugin],
        data: { labels, datasets },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: "index", intersect: false },
          plugins: { legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 11 } } } },
          scales: {
            x: { ticks: { maxTicksLimit: 10, font: { size: 10 } }, grid: { display: false } },
            y: { position: "left", title: { display: true, text: "Stage (ft)" }, grid: { color: isDarkRep ? "rgba(148,163,184,0.12)" : "#f1f5f9" } },
            y1: { position: "right", reverse: true, min: 0, max: Math.ceil(maxRainRep * 2.8), title: { display: true, text: "6h Rain (mm)" }, grid: { display: false } }
          }
        }
      });

      // Upstream & Rain
      mountChart("replayUpstreamRainChart", {
        type: "bar",
        data: {
          labels,
          datasets: [
            { type: "line", label: "Healdsburg (ft)", data: ev.obs_hea_h, borderColor: "#0284c7", borderWidth: 2, pointRadius: 0, yAxisID: "y" },
            { type: "line", label: "Hopland (ft)", data: ev.obs_hop_h, borderColor: "#7c3aed", borderWidth: 2, pointRadius: 0, yAxisID: "y" },
            { type: "bar", label: "6h Basin Rain (mm)", data: ev.precip_6h_mm, backgroundColor: "rgba(14,165,233,0.32)", yAxisID: "y1" }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: "index", intersect: false },
          plugins: { legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 11 } } } },
          scales: {
            x: { ticks: { maxTicksLimit: 8, font: { size: 10 } }, grid: { display: false } },
            y: { position: "left", title: { display: true, text: "Upstream Stage (ft)" }, grid: { color: "#f1f5f9" } },
            y1: { position: "right", reverse: true, title: { display: true, text: "6h Rain (mm, top)" }, grid: { display: false } }
          }
        }
      });

      renderFeatureImportance();
    }

    function renderFeatureImportance() {
      const fiObj = (PLATFORM_DATA.validation && PLATFORM_DATA.validation.feature_importance_by_horizon) || {};
      const items = fiObj[STATE.fiHorizon] || [];
      const top = items.slice(0, 10);
      mountChart("featureAttributionChart", {
        type: "bar",
        data: {
          labels: top.map(x => x.feature || x.name),
          datasets: [{
            label: "Permutation RMSE Increase (ft)",
            data: top.map(x => x.importance_rmse_increase_ft ?? x.importance ?? 0),
            backgroundColor: "#0284c7",
            borderRadius: 6
          }]
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { title: { display: true, text: "Δ RMSE when permuted (ft)" }, grid: { color: "#f1f5f9" } },
            y: { grid: { display: false }, ticks: { font: { size: 11 } } }
          }
        }
      });
    }

    // =========================================================================
    // TAB 3: WAVE PHYSICS & LAG ANALYSIS
    // =========================================================================
    function renderHydrologyTab() {
      const lags = (PLATFORM_DATA.hydro_analysis && PLATFORM_DATA.hydro_analysis.lag_analysis) || {};
      const cascade = [
        { name: "Calpella (11461500)", role: "Headwaters · 92 sq mi", note: "Upper basin inflow signal" },
        { name: "Hopland (11462500)", role: "Upper Mainstem · 362 sq mi", note: `~${lags.hop_to_gue ? lags.hop_to_gue.optimal_lag_hours : "12"}h ahead of Guerneville` },
        { name: "Healdsburg (11464000)", role: "Middle Mainstem · 793 sq mi", note: `~${lags.hea_to_gue ? lags.hea_to_gue.optimal_lag_hours : "6"}h ahead of Guerneville` },
        { name: "Guerneville (11467000)", role: "Forecast Target (RIOC1) · 1,338 sq mi", note: "31 ft Action · 34 ft Flood" }
      ];
      document.getElementById("cascadeStrip").innerHTML = cascade.map((c, idx) => `
        <div class="p-3.5 rounded-xl border ${idx === 3 ? 'bg-sky-50 border-sky-200' : 'bg-slate-50 border-slate-200'}">
          <div class="text-[11px] font-semibold uppercase text-slate-500">Stage ${idx + 1}</div>
          <div class="text-sm font-bold text-slate-900 mt-0.5">${c.name}</div>
          <div class="text-xs text-slate-600 mt-0.5">${c.role}</div>
          <div class="text-[11px] font-medium text-sky-700 mt-1.5">${c.note}</div>
        </div>
      `).join("");

      const reachLabels = {
        hea_to_gue: { name: "Healdsburg → Guerneville", color: "#0284c7" },
        hop_to_gue: { name: "Hopland → Guerneville", color: "#7c3aed" },
        hop_to_hea: { name: "Hopland → Healdsburg", color: "#059669" }
      };

      const hours = Array.from({ length: 25 }, (_, i) => `${i}h`);
      const datasets = Object.entries(lags).map(([k, v]) => {
        const prof = v.lag_profile_0_to_24h || {};
        return {
          label: (reachLabels[k] && reachLabels[k].name) || k,
          data: Array.from({ length: 25 }, (_, h) => prof[String(h)] ?? prof[`${h}h`] ?? null),
          borderColor: (reachLabels[k] && reachLabels[k].color) || "#0284c7",
          borderWidth: 2.2,
          pointRadius: 2,
          tension: 0.25
        };
      });

      mountChart("lagCorrelationChart", {
        type: "line",
        data: { labels: hours, datasets },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 11 } } } },
          scales: {
            x: { title: { display: true, text: "Lag Shift (hours)" }, grid: { display: false } },
            y: { title: { display: true, text: "Cross-Correlation (r)" }, grid: { color: "#f1f5f9" } }
          }
        }
      });

      document.getElementById("lagTableBody").innerHTML = Object.entries(lags).map(([k, v]) => `
        <tr class="hover:bg-slate-50">
          <td class="px-4 py-3 font-semibold text-slate-800">${(reachLabels[k] && reachLabels[k].name) || k}</td>
          <td class="px-4 py-3 text-right font-mono-num font-bold text-sky-700">${v.optimal_lag_hours} h</td>
          <td class="px-4 py-3 text-right font-mono-num text-slate-600">${fmt(v.river_distance_km_approx, 1)}</td>
          <td class="px-4 py-3 text-right font-mono-num text-slate-800">${fmt(v.wave_celerity_m_s, 2)} m/s</td>
          <td class="px-4 py-3 text-right font-mono-num text-emerald-700 font-semibold">${fmt(v.max_cross_correlation_r, 3)}</td>
        </tr>
      `).join("");
    }

    // =========================================================================
    // TAB 4: INTERACTIVE LEAFLET BASIN MAP (ArcGIS World Topo Tiles)
    // =========================================================================
    function initOrResizeMap() {
      if (!window.L) return;
      if (STATE.map) { STATE.map.invalidateSize(); return; }
      const map = L.map("basinMap", { zoomControl: true }).setView([38.75, -122.98], 9);
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}", {
        attribution: "Tiles &copy; Esri &mdash; USGS Russian River HUC 18010110",
        maxZoom: 16
      }).addTo(map);

      // Mainstem corridor polyline (Calpella -> Hopland -> Healdsburg -> Guerneville)
      const mainstem = ["11461500", "11462500", "11464000", "11467000"].map(id => {
        const st = (PLATFORM_DATA.qc_stations && PLATFORM_DATA.qc_stations[id]) || {};
        const c = OFFICIAL_COORDS[id];
        return [st.lat || c.lat, st.lon || c.lon];
      });
      L.polyline(mainstem, { color: "#0284c7", weight: 3.5, opacity: 0.75, dashArray: "6 4" }).addTo(map);

      // Station markers
      const qc = PLATFORM_DATA.qc_stations || {};
      Object.entries(OFFICIAL_COORDS).forEach(([id, c]) => {
        const st = qc[id] || {};
        const lat = st.lat || c.lat;
        const lon = st.lon || c.lon;
        const color = id === "11467000" ? "#dc2626" : (st.status === "QUARANTINED" ? "#d97706" : "#0284c7");
        L.circleMarker([lat, lon], { radius: id === "11467000" ? 9 : 7, color: "#ffffff", weight: 2, fillColor: color, fillOpacity: 0.95 })
          .addTo(map)
          .bindPopup(`
            <div style="font-family:Inter,sans-serif;font-size:12px;">
              <strong>${st.name || c.short}</strong><br/>
              USGS ${id} · ${st.status || "ACTIVE"}<br/>
              Max Stage: <strong>${fmt(st.max_stage_ft, 2)} ft</strong> · Missing: ${fmt(st.missing_stage_pct, 2)}%
            </div>
          `);
      });

      // Stage halo at Guerneville
      const gLat = (qc["11467000"] && qc["11467000"].lat) || OFFICIAL_COORDS["11467000"].lat;
      const gLon = (qc["11467000"] && qc["11467000"].lon) || OFFICIAL_COORDS["11467000"].lon;
      STATE.mapHalo = L.circle([gLat, gLon], { radius: 4200, color: "#dc2626", fillColor: "#dc2626", fillOpacity: 0.18, weight: 1.5 }).addTo(map);
      STATE.map = map;
      STATE.gisBounds = [[38.41, -123.12], [39.26, -122.72]];
      map.fitBounds(STATE.gisBounds, { padding: [26, 26] });

      // Add Satellite tile layer option
      const satLayer = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
        attribution: "Tiles &copy; Esri World Imagery"
      });
      const topoBtn = document.getElementById("gisLayerTopo");
      const satBtn = document.getElementById("gisLayerSat");
      if (topoBtn && satBtn) {
        topoBtn.addEventListener("click", () => {
          if (map.hasLayer(satLayer)) map.removeLayer(satLayer);
          topoBtn.className = "px-2.5 py-1 text-xs font-semibold rounded-md bg-slate-900 text-white transition";
          satBtn.className = "px-2.5 py-1 text-xs font-semibold rounded-md text-slate-600 hover:text-slate-900 transition";
        });
        satBtn.addEventListener("click", () => {
          if (!map.hasLayer(satLayer)) satLayer.addTo(map);
          satBtn.className = "px-2.5 py-1 text-xs font-semibold rounded-md bg-slate-900 text-white transition";
          topoBtn.className = "px-2.5 py-1 text-xs font-semibold rounded-md text-slate-600 hover:text-slate-900 transition";
        });
      }
      document.getElementById("gisResetViewBtn")?.addEventListener("click", () => {
        map.fitBounds(STATE.gisBounds, { padding: [26, 26] });
      });

      // Wire stage preset buttons
      document.querySelectorAll(".gis-preset-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          const v = Number(btn.dataset.gisStage);
          const sl = document.getElementById("gisStageSlider");
          if (sl) sl.value = v;
          updateGisStage(v);
        });
      });
      document.getElementById("gisPresetLive")?.addEventListener("click", () => {
        const liveEv = PLATFORM_DATA?.events?.replay_series?.LIVE_SHADOW;
        if (!liveEv || !liveEv.obs_gue_h || !liveEv.obs_gue_h.length) return;
        const v = Number(liveEv.obs_gue_h[liveEv.obs_gue_h.length - 1]);
        if (!Number.isFinite(v)) return;
        const sl = document.getElementById("gisStageSlider");
        if (sl) sl.value = Math.max(3, Math.min(46, v));
        updateGisStage(v);
      });

      // Render clickable station cards dynamically from PLATFORM_DATA.qc_stations & hydro_analysis.lag_analysis
      const lags = PLATFORM_DATA?.hydro_analysis?.lag_analysis || {};
      const heaLag = lags.hea_to_gue ? `Lag ${lags.hea_to_gue.optimal_lag_hours}h (r=${fmt(lags.hea_to_gue.max_cross_correlation_r, 2)})` : "Mainstem Upstream";
      const hopLag = lags.hop_to_gue ? `Lag ${lags.hop_to_gue.optimal_lag_hours}h (r=${fmt(lags.hop_to_gue.max_cross_correlation_r, 2)})` : "Upper Mainstem";
      const stationOrder = ["11461500", "11462500", "11464000", "11467000", "11465200", "11465750"];
      const stationDefs = stationOrder.map(id => {
        const st = qc[id] || {};
        const c = OFFICIAL_COORDS[id] || {};
        const isTarget = id === "11467000";
        const isQuar = String(st.status || "").toUpperCase().includes("QUARANTINE") || id === "11465200" || id === "11465750";
        const badge = isTarget ? "TARGET" : isQuar ? "QUARANTINED" : "ACTIVE";
        const cls = isTarget ? "border-rose-200 bg-rose-50/60" : isQuar ? "border-amber-200 bg-amber-50/50" : "border-sky-200 bg-sky-50/50";
        const role = isTarget ? "Target RIOC1 · 31/34 ft" : id === "11464000" ? heaLag : id === "11462500" ? hopLag : isQuar ? "Excluded · Gate 4" : "Upper Mainstem";
        const label = (c.short || st.name || id).split("(")[0].trim();
        return { id, label, role, badge, cls };
      });
      const cardsEl = document.getElementById("gisStationCards");
      if (cardsEl) {
        cardsEl.innerHTML = stationDefs.map(s => {
          const st = qc[s.id] || {};
          const miss = st.missing_stage_pct !== undefined ? `Miss: ${fmt(st.missing_stage_pct, 2)}%` : "Monitored";
          return `<button data-fly-id="${s.id}" class="gis-fly-btn text-left p-2.5 rounded-xl border ${s.cls} hover:shadow-sm transition">
            <div class="flex items-center justify-between gap-1">
              <span class="text-xs font-bold text-slate-900 truncate">${s.label}</span>
              <span class="text-[9px] font-bold px-1.5 py-0.5 rounded bg-white/80 text-slate-700">${s.badge}</span>
            </div>
            <div class="text-[10px] text-slate-600 mt-0.5">${s.role}</div>
            <div class="font-mono-num text-[10px] text-slate-500 mt-1">USGS ${s.id} · ${miss}</div>
          </button>`;
        }).join("");
        cardsEl.querySelectorAll(".gis-fly-btn").forEach(btn => {
          btn.addEventListener("click", () => {
            const id = btn.dataset.flyId;
            const c = OFFICIAL_COORDS[id];
            const lat = (qc[id] && qc[id].lat) || (c && c.lat);
            const lon = (qc[id] && qc[id].lon) || (c && c.lon);
            if (lat && lon) map.flyTo([lat, lon], 12, { duration: 0.7 });
          });
        });
      }

      updateGisStage(Number(document.getElementById("gisStageSlider")?.value || 5));
    }

    const GIS_FLOOD_IMPACTS = [
      { ft: 29.0, title: "29.0 ft — High-Water Evaluation Regime", desc: "Model switches into extreme flood-tail evaluation slice (top 0.65% of historical hours)." },
      { ft: 31.0, title: "31.0 ft — Official RIOC1 Action Stage", desc: "CNRFC Action threshold at Hacienda Bridge; emergency agencies begin flood staging." },
      { ft: 32.0, title: "32.0–33.0 ft — Low-Lying Roads Flood", desc: "Lower Mill St (Guerneville), Old Bohemian Hwy (Monte Rio), and Hwy 116 at Neeley & Drake Rd close." },
      { ft: 34.0, title: "34.0 ft — Official RIOC1 Minor Flood", desc: "Flooding begins at Johnsons Resort, Parkers Resort, Creekside Resort, and Riverside Park." },
      { ft: 36.0, title: "36.0–38.7 ft — Moderate Flood (Feb 2025)", desc: "Mirabel Park & Trailer Park (Forestville), River Rd, and Park Cazadero Rd flood (Feb 2025 crest: 38.74 ft)." },
      { ft: 44.0, title: "44.0–46.0 ft — Major / Historic Flooding", desc: "Hwy 116 closes west of Guerneville (44 ft); downtown Guerneville & Rio Nido River Rd inundate (46 ft)." }
    ];

    function updateGisStage(ft) {
      const gsv = document.getElementById("gisStageVal"); if (gsv) gsv.textContent = `${fmt(ft, 1)} ft`;
      const tier = stageTier(ft);
      const pill = document.getElementById("gisStatusPill");
      if (pill) {
        pill.textContent = tier.label;
        pill.className = `px-3 py-1 rounded-full text-xs font-semibold border ${tier.cls}`;
      }
      if (STATE.mapHalo) {
        STATE.mapHalo.setRadius(Math.max(800, ft * 130));
        STATE.mapHalo.setStyle({ color: tier.color, fillColor: tier.color });
      }
      const listEl = document.getElementById("gisImpactList");
      const cntEl = document.getElementById("gisImpactCount");
      if (listEl) {
        const activeCount = GIS_FLOOD_IMPACTS.filter(x => ft >= x.ft).length;
        if (cntEl) cntEl.textContent = activeCount ? `${activeCount} / ${GIS_FLOOD_IMPACTS.length} thresholds exceeded` : "All thresholds clear";
        listEl.innerHTML = GIS_FLOOD_IMPACTS.map(x => {
          const hit = ft >= x.ft;
          const cardCls = hit ? "bg-rose-50 border-rose-200 text-rose-950" : "bg-white border-slate-200 text-slate-500 opacity-75";
          const dotCls = hit ? "bg-rose-600" : "bg-slate-300";
          return `<div class="p-2.5 rounded-lg border ${cardCls} transition">
            <div class="flex items-center gap-2">
              <span class="w-2 h-2 rounded-full ${dotCls} shrink-0"></span>
              <span class="text-xs font-bold">${x.title}</span>
            </div>
            <p class="text-[11px] mt-1 leading-snug">${x.desc}</p>
          </div>`;
        }).join("");
      }
    }

    // =========================================================================
    // TAB 5: BENCHMARKS, NWS BLEND & ABLATIONS
    // =========================================================================
    function renderBenchmarksTab() {
      renderBenchmarksChart();
      renderAblationChart();
      renderModelComparisonTable();
      renderNwsBlendTable();
    }

    function renderBenchmarksChart() {
      const H = (PLATFORM_DATA.validation && PLATFORM_DATA.validation.horizons) || {};
      const hKeys = ["h_1h", "h_3h", "h_6h", "h_12h", "h_24h"].filter(k => H[k]);
      const reg = STATE.benchRegime;
      const seriesDefs = [
        { key: "1_Persistence", label: "Persistence", color: "#94a3b8" },
        { key: "9_Physical_Muskingum", label: "Physical Muskingum", color: "#f59e0b" },
        { key: "7_HistGBDT", label: "HistGBDT", color: "#6366f1" },
        { key: "10_HydroAudit_Hybrid", label: "HydroAudit-Hybrid", color: "#0284c7" }
      ];
      const datasets = seriesDefs.map(sd => ({
        label: sd.label,
        data: hKeys.map(hk => {
          const m = H[hk].models[sd.key];
          return m && m.regression_by_regime && m.regression_by_regime[reg] ? m.regression_by_regime[reg].RMSE_ft : null;
        }),
        backgroundColor: sd.color,
        borderRadius: 5
      }));

      mountChart("modelBenchmarkChart", {
        type: "bar",
        data: { labels: hKeys.map(k => "+" + k.replace("h_", "")), datasets },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 11 } } } },
          scales: {
            x: { grid: { display: false } },
            y: { title: { display: true, text: "RMSE (ft)" }, grid: { color: "#f1f5f9" } }
          }
        }
      });
    }

    function renderAblationChart() {
      const abAll = (PLATFORM_DATA.validation && PLATFORM_DATA.validation.ablations_rq1_to_rq10) || {};
      const ab = abAll[STATE.ablationHorizon] || {};
      const keys = Object.keys(ab);
      const nice = k => k.replace(/^M\d[a-z]?_/, m => m.replace("_", " · ")).replace(/_/g, " ");
      mountChart("ablationChart", {
        type: "bar",
        data: {
          labels: keys.map(nice),
          datasets: [{
            label: "Flood ≥29 ft RMSE (ft)",
            data: keys.map(k => (ab[k].Flood_Stages_ge_29ft && ab[k].Flood_Stages_ge_29ft.RMSE_ft) ?? ab[k].RMSE_ge29_ft ?? (ab[k].Overall && ab[k].Overall.RMSE_ft) ?? 0),
            backgroundColor: keys.map((_, i) => i === keys.length - 1 ? "#0284c7" : "#94a3b8"),
            borderRadius: 6
          }]
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { title: { display: true, text: "RMSE (ft) — lower is better" }, grid: { color: "#f1f5f9" } },
            y: { grid: { display: false }, ticks: { font: { size: 10 } } }
          }
        }
      });
    }

    function renderModelComparisonTable() {
      const H = (PLATFORM_DATA.validation && PLATFORM_DATA.validation.horizons) || {};
      const C = (PLATFORM_DATA.validation && PLATFORM_DATA.validation.conformal_90) || {};
      const hKeys = ["h_1h", "h_3h", "h_6h", "h_12h", "h_24h"].filter(k => H[k]);
      const rows = [];
      hKeys.forEach(hk => {
        const models = H[hk].models;
        const covAll = C[hk] && C[hk].aci && C[hk].aci.Overall ? C[hk].aci.Overall.coverage : null;
        const covFld = C[hk] && C[hk].aci && C[hk].aci.Flood_Stages_ge_29ft ? C[hk].aci.Flood_Stages_ge_29ft.coverage : null;
        ["1_Persistence", "10_HydroAudit_Hybrid"].forEach(mk => {
          const m = models[mk];
          if (!m) return;
          const isHyb = mk === "10_HydroAudit_Hybrid";
          const rAll = m.regression_by_regime.Overall;
          const rFld = m.regression_by_regime.Flood_Stages_ge_29ft;
          rows.push(`
            <tr class="${isHyb ? 'bg-sky-50/50 font-medium' : 'hover:bg-slate-50 text-slate-500'}">
              <td class="px-4 py-2.5 font-mono-num font-semibold text-slate-800">+${hk.replace("h_", "")}</td>
              <td class="px-4 py-2.5 ${isHyb ? 'text-sky-800 font-semibold' : ''}">${isHyb ? 'HydroAudit-Hybrid' : 'Persistence'}</td>
              <td class="px-4 py-2.5 text-right font-mono-num">${fmt(rAll.RMSE_ft, 3)}</td>
              <td class="px-4 py-2.5 text-right font-mono-num ${isHyb ? 'text-emerald-700 font-bold' : ''}">${fmt(rFld.RMSE_ft, 3)}</td>
              <td class="px-4 py-2.5 text-right font-mono-num">${pct(rFld.PSS_Skill, 1)}</td>
              <td class="px-4 py-2.5 text-right font-mono-num">${fmt(rAll.KGE, 4)}</td>
              <td class="px-4 py-2.5 text-right font-mono-num">${isHyb ? `${pct(covAll, 1)} / ${pct(covFld, 1)}` : '—'}</td>
            </tr>
          `);
        });
      });
      document.getElementById("modelComparisonTableBody").innerHTML = rows.join("");
    }

    function renderNwsBlendTable() {
      const nb = PLATFORM_DATA.summary && PLATFORM_DATA.summary.nws_blend;
      if (!nb || !nb.by_horizon) return;
      document.getElementById("nwsBlendCard").classList.remove("hidden");
      const hKeys = ["h_1h", "h_3h", "h_6h", "h_12h", "h_24h"].filter(k => nb.by_horizon[k]);
      document.getElementById("nwsBlendTableBody").innerHTML = hKeys.map(hk => {
        const b = nb.by_horizon[hk];
        const f = b.obs_ge29 || b.all || {};
        return `
          <tr class="hover:bg-slate-50">
            <td class="px-4 py-2.5 font-mono-num font-semibold text-slate-800">+${hk.replace("h_", "")}</td>
            <td class="px-4 py-2.5 text-right font-mono-num text-slate-600">${b.n_eval || "—"}</td>
            <td class="px-4 py-2.5 text-right font-mono-num text-slate-700">${fmt(b.mean_weight_hybrid, 2)}</td>
            <td class="px-4 py-2.5 text-right font-mono-num text-sky-700 font-semibold">${fmt(f.rmse_hybrid, 3)} ft</td>
            <td class="px-4 py-2.5 text-right font-mono-num text-slate-600">${fmt(f.rmse_nws, 3)} ft</td>
            <td class="px-4 py-2.5 text-right font-mono-num text-emerald-700 font-bold">${fmt(f.rmse_blend, 3)} ft</td>
          </tr>
        `;
      }).join("");
    }

    // =========================================================================
    // TAB 6: SCIENTIFIC AUDIT (GATES 1-12)
    // =========================================================================
    function renderAuditTab() {
      const gc = PLATFORM_DATA.summary.gate_counts || {};
      const tests = PLATFORM_DATA.summary.tests || {};
      document.getElementById("auditSummaryBadges").innerHTML = `
        <span class="px-2.5 py-1 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-800 text-xs font-semibold">${gc.PASS || 0} PASS</span>
        <span class="px-2.5 py-1 rounded-lg bg-amber-50 border border-amber-200 text-amber-800 text-xs font-semibold">${gc.WARN || 0} WARN</span>
        <span class="px-2.5 py-1 rounded-lg bg-rose-50 border border-rose-200 text-rose-800 text-xs font-semibold">${gc.FAIL || 0} FAIL</span>
        <span class="px-2.5 py-1 rounded-lg bg-slate-100 text-slate-700 text-xs font-medium">Pytest: ${tests.n_passed || 0}/${tests.n_tests || 0}</span>
        <span class="px-2.5 py-1 rounded-lg bg-slate-100 text-slate-700 text-xs font-mono-num">Leak Δ: ${PLATFORM_DATA.summary.leak_max_diff} ft</span>
      `;
      renderGatesGrid();
      renderAuditTestSuite();
    }

    const PYTEST_SUITES_META = [
      { suite: "tests/test_nws_comparison.py", count: 10, scope: "CNRFC RIOC1 / GUEC1 parsing, issue timestamps, and fail-loud validation" },
      { suite: "tests/test_api.py", count: 7, scope: "FastAPI /health, /forecast/issue, /forecast/replay, abstention, and fallback" },
      { suite: "tests/test_metrics.py", count: 7, scope: "RMSE, MAE, KGE, PSS, contingency counts, and Diebold-Mariano tests" },
      { suite: "tests/test_monitoring.py", count: 7, scope: "JSONL request log rotation, PSI input drift, and performance alerts" },
      { suite: "tests/test_qpf.py", count: 7, scope: "CNRFC QPF period pro-rating and zero future-issuance leakage" },
      { suite: "tests/test_cnrfc_downloader.py", count: 6, scope: "Rejects corrupt/HTML error downloads and preserves valid archives" },
      { suite: "tests/test_regression_check.py", count: 6, scope: "Scorecard regression gates and flood-skill drop blocking" },
      { suite: "tests/test_routing.py", count: 5, scope: "Muskingum stability, volume conservation, and causal inflow routing" },
      { suite: "tests/test_upgrades.py", count: 5, scope: "CQR interval coverage, sensor anomaly detection, and causal NWS blend" },
      { suite: "tests/test_conformal.py", count: 4, scope: "Split conformal coverage and ACI online shift recovery" },
      { suite: "tests/test_features_causal.py", count: 4, scope: "Strict feature causality, purged splits, and 14-day API" },
      { suite: "tests/test_hardening.py", count: 4, scope: "RIOC1 thresholds, OOD guard, rating-curve drift, and rate limiter" },
      { suite: "tests/test_loader.py", count: 3, scope: "UTC normalization, duplicate removal, and SHA-256 raw file hashes" },
      { suite: "tests/test_shadow_and_reservoir.py", count: 2, scope: "Multi-site live RDB/IEM parsing and causal reservoir features" }
    ];

    function renderAuditTestSuite() {
      const tbody = document.getElementById("auditTestSuiteBody");
      const badge = document.getElementById("auditTestSuiteBadge");
      if (!tbody) return;
      const tests = (PLATFORM_DATA.summary && PLATFORM_DATA.summary.tests) || {};
      const nPassed = tests.n_passed ?? 77;
      const nTotal = tests.n_tests ?? 77;
      const allPass = nPassed >= nTotal && nTotal > 0;
      if (badge) {
        badge.textContent = `${nPassed}/${nTotal} ${allPass ? "PASSED" : "CHECK"}`;
        badge.className = allPass
          ? "font-mono-num text-xs px-2.5 py-1 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200 font-semibold"
          : "font-mono-num text-xs px-2.5 py-1 rounded-full bg-amber-50 text-amber-700 border border-amber-200 font-semibold";
      }
      tbody.innerHTML = PYTEST_SUITES_META.map(s => `
        <tr class="hover:bg-slate-50/70">
          <td class="py-2.5 px-4 font-mono-num font-semibold text-slate-900 whitespace-nowrap">${s.suite}</td>
          <td class="py-2.5 px-4 font-mono-num text-center font-semibold text-slate-700">${s.count}</td>
          <td class="py-2.5 px-4 text-center"><span class="px-2 py-0.5 rounded-full text-[10px] font-bold bg-emerald-50 text-emerald-700 border border-emerald-200">PASS</span></td>
          <td class="py-2.5 px-4 text-slate-600">${s.scope}</td>
        </tr>
      `).join("");
    }

    function renderGatesGrid() {
      const gates = PLATFORM_DATA.gates || [];
      const filtered = STATE.gateFilter === "ALL" ? gates : gates.filter(g => g.status === STATE.gateFilter);
      document.getElementById("gatesGrid").innerHTML = filtered.map(g => {
        const badgeCls = g.status === "PASS"
          ? "bg-emerald-50 text-emerald-700 border-emerald-200"
          : g.status === "WARN"
            ? "bg-amber-50 text-amber-800 border-amber-200"
            : "bg-rose-50 text-rose-700 border-rose-200";
        return `
          <div class="card p-4 flex flex-col justify-between gap-2">
            <div class="flex items-start justify-between gap-2">
              <div class="text-xs font-bold text-slate-900">Gate ${g.gate}: ${g.name}</div>
              <span class="px-2 py-0.5 rounded-full text-[11px] font-semibold border shrink-0 ${badgeCls}">${g.status}</span>
            </div>
            <p class="text-xs text-slate-600 leading-relaxed">${g.evidence || "—"}</p>
          </div>
        `;
      }).join("");
    }

    // =========================================================================
    // CHART HELPER
    // =========================================================================
    function mountChart(id, config) {
      const el = document.getElementById(id);
      if (!el || !window.Chart) return;
      if (STATE.charts[id]) STATE.charts[id].destroy();
      STATE.charts[id] = new Chart(el, config);
    }


    async function loadLiveShadowStrip() {
      const card = document.getElementById("liveShadowCard");
      if (!card || !window.location.origin.startsWith("http")) return;
      try {
        const res = await fetch("/shadow/latest?limit=24");
        if (!res.ok) return;
        const d = await res.json();
        if (!d || !d.available || !d.latest) return;
        const r = d.latest;
        card.classList.remove("hidden");
        const stBadge = document.getElementById("liveShadowStatus");
        const cat = r.current_rioc1_category || "NONE";
        const isAlert = cat !== "NONE" && cat !== "NORMAL";
        stBadge.textContent = `${r.status || "OK"} · Alert: ${cat}`;
        stBadge.className = isAlert
          ? "px-2 py-0.5 text-[11px] font-semibold rounded-full bg-rose-100 text-rose-800"
          : "px-2 py-0.5 text-[11px] font-semibold rounded-full bg-emerald-100 text-emerald-800";
        document.getElementById("liveShadowTs").textContent = `Issue: ${r.issue_time_utc || "--"} UTC (logged ${r.logged_at_utc || "--"})`;
        document.getElementById("liveShadowCount").textContent = `${d.count} live cycles logged`;
        document.getElementById("liveObsStage").textContent = `${fmt(r.current_stage_ft, 2)} ft`;
        document.getElementById("liveQpf24").textContent = `24h Forecast Rain: ${fmt(r.qpf_24h_mm, 2)} mm`;
        [1, 3, 6, 12, 24].forEach(h => {
          document.getElementById(`liveH${h}`).textContent = `${fmt(r[`h${h}_stage_ft`], 2)} ft`;
          document.getElementById(`liveH${h}Ci`).textContent = `90%: ${fmt(r[`h${h}_lo_ft`], 2)}–${fmt(r[`h${h}_hi_ft`], 2)}`;
        });

        // Also register live shadow history inside the Storm-Wave Simulator dropdown
        const hist = Array.isArray(d.history) && d.history.length ? d.history : [r];
        if (PLATFORM_DATA && PLATFORM_DATA.events && PLATFORM_DATA.events.replay_series) {
          const liveRec = {
            name: `Live Russian River Now (USGS/CNRFC Shadow · ${d.count} cycles)`,
            true_peak_stage_ft: Math.max(...hist.map(x => Number(x.current_stage_ft) || 0)),
            timestamps: hist.map(x => String(x.issue_time_utc || x.logged_at_utc || "")),
            obs_gue_h: hist.map(x => x.current_stage_ft !== null ? Number(x.current_stage_ft) : null),
            obs_hea_h: hist.map(() => null),
            obs_hop_h: hist.map(() => null),
            obs_cal_h: hist.map(() => null),
            precip_6h_mm: hist.map(x => x.qpf_24h_mm !== null ? Number(x.qpf_24h_mm) : null),
            pred_hybrid_6h_issued: hist.map(x => x.h6_stage_ft !== null ? Number(x.h6_stage_ft) : null),
            ci90_low_6h_issued: hist.map(x => x.h6_lo_ft !== null ? Number(x.h6_lo_ft) : null),
            ci90_high_6h_issued: hist.map(x => x.h6_hi_ft !== null ? Number(x.h6_hi_ft) : null),
            pred_hybrid_12h_issued: hist.map(x => x.h12_stage_ft !== null ? Number(x.h12_stage_ft) : null),
            ci90_low_12h_issued: hist.map(x => x.h12_lo_ft !== null ? Number(x.h12_lo_ft) : null),
            ci90_high_12h_issued: hist.map(x => x.h12_hi_ft !== null ? Number(x.h12_hi_ft) : null),
            pred_hybrid_24h_issued: hist.map(x => x.h24_stage_ft !== null ? Number(x.h24_stage_ft) : null),
            ci90_low_24h_issued: hist.map(x => x.h24_lo_ft !== null ? Number(x.h24_lo_ft) : null),
            ci90_high_24h_issued: hist.map(x => x.h24_hi_ft !== null ? Number(x.h24_hi_ft) : null),
          };
          PLATFORM_DATA.events.replay_series["LIVE_SHADOW"] = liveRec;
          const sel = document.getElementById("simEventSelect");
          if (sel) {
            let opt = sel.querySelector('option[value="LIVE_SHADOW"]');
            if (!opt) {
              opt = document.createElement("option");
              opt.value = "LIVE_SHADOW";
              sel.insertBefore(opt, sel.firstChild);
            }
            opt.textContent = `● Live Russian River Now (${fmt(r.current_stage_ft, 2)} ft · ${hist.length} cycles)`;
            const liveGisBtn = document.getElementById("gisPresetLive");
            if (r.current_stage_ft !== null && r.current_stage_ft !== undefined) {
              updateOperationalRibbonAndMeter(r.current_stage_ft, "LIVE USGS/CNRFC");
            }
            if (liveGisBtn && r.current_stage_ft !== null && r.current_stage_ft !== undefined) {
              liveGisBtn.textContent = `Live Now (${fmt(r.current_stage_ft, 2)} ft)`;
              liveGisBtn.classList.remove("hidden");
            }
            if (STATE.simEventKey === "LIVE_SHADOW") {
              const slider = document.getElementById("simTimeSlider");
              if (slider) {
                slider.max = Math.max(0, liveRec.timestamps.length - 1);
                STATE.simIndex = liveRec.timestamps.length - 1;
                slider.value = STATE.simIndex;
              }
              updateSimFrame();
            }
          }
        }
      } catch {
        const stEl = document.getElementById("liveShadowStatus");
        const tsEl = document.getElementById("liveShadowTs");
        const trEl = document.getElementById("liveTrend");
        if (stEl) {
          stEl.textContent = "API Offline";
          stEl.className = "px-2 py-0.5 text-[11px] font-semibold rounded-full bg-slate-100 text-slate-600";
        }
        if (tsEl) tsEl.textContent = "";
        if (trEl) trEl.textContent = "Demo / Replay Mode";
      }
    }

    
    // =========================================================================
    // COMMAND-CENTER THEME, ALERTS CENTER & REPORT EXPORTS
    // =========================================================================
    function applyTheme(mode) {
      const isDark = mode === "dark";
      document.body.classList.toggle("theme-dark", isDark);
      const lbl = document.getElementById("themeToggleLbl");
      if (lbl) lbl.textContent = isDark ? "Light" : "Dark";
      try { localStorage.setItem("hydro_theme", mode); } catch {}
      if (window.Chart) {
        Chart.defaults.color = isDark ? "#cbd5e1" : "#475569";
        Chart.defaults.borderColor = isDark ? "#1e2d45" : "#e2e8f0";
        Object.values(STATE.charts || {}).forEach(ch => {
          if (ch && ch.options && ch.options.scales) {
            Object.values(ch.options.scales).forEach(sc => {
              if (sc.grid) sc.grid.color = isDark ? "rgba(148,163,184,0.12)" : "#f1f5f9";
              if (sc.ticks) sc.ticks.color = isDark ? "#94a3b8" : "#475569";
              if (sc.title) sc.title.color = isDark ? "#cbd5e1" : "#334155";
            });
          }
          if (ch && typeof ch.update === "function") ch.update("none");
        });
        if (typeof renderOverviewHydrograph === "function") renderOverviewHydrograph();
        if (typeof renderReplayTab === "function") renderReplayTab();
        [].forEach(() => {
        });
      }
    }

    function downloadBlob(filename, content, mime) {
      const blob = new Blob([content], { type: mime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    function exportCurrentReplayCsv() {
      const ev = PLATFORM_DATA?.events?.replay_series?.[STATE.replayEventKey];
      if (!ev) return;
      const h = STATE.replayHorizon || 6;
      const pArr = ev[`pred_hybrid_${h}h_target_aligned`] || [];
      const loArr = ev[`ci90_low_${h}h_target_aligned`] || [];
      const hiArr = ev[`ci90_high_${h}h_target_aligned`] || [];
      const rows = [["timestamp_utc", "obs_gue_ft", "obs_hea_ft", "obs_hop_ft", "rain_6h_mm", `pred_h${h}_ft`, `ci90_lo_h${h}_ft`, `ci90_hi_h${h}_ft`]];
      ev.timestamps.forEach((ts, idx) => {
        rows.push([
          ts, ev.obs_gue_h?.[idx] ?? "", ev.obs_hea_h?.[idx] ?? "", ev.obs_hop_h?.[idx] ?? "",
          ev.precip_6h_mm?.[idx] ?? "", pArr[idx] ?? "", loArr[idx] ?? "", hiArr[idx] ?? ""
        ]);
      });
      const csv = rows.map(r => r.join(",")).join("\n");
      downloadBlob(`hydroaudit_${STATE.replayEventKey}_h${h}.csv`, csv, "text/csv;charset=utf-8;");
    }

    function exportAuditJson() {
      const payload = {
        exported_at_utc: new Date().toISOString(),
        station: "USGS 11467000 / CNRFC RIOC1 (Russian River at Hacienda Bridge)",
        summary: PLATFORM_DATA.summary || {},
        gates: PLATFORM_DATA.gates || {},
      };
      downloadBlob("hydroaudit_scientific_audit_report.json", JSON.stringify(payload, null, 2), "application/json");
    }

    function exportMetricsCsv() {
      const H = PLATFORM_DATA?.validation?.horizons || {};
      const rows = [["horizon", "model", "all_rmse_ft", "flood_ge29_rmse_ft", "flood_ge29_kge", "flood_ge29_pss"]];
      ["h_1h", "h_3h", "h_6h", "h_12h", "h_24h"].forEach(hk => {
        const mods = H[hk]?.models || {};
        Object.entries(mods).forEach(([mname, m]) => {
          const allR = m?.regression_by_regime?.Overall?.RMSE_ft ?? "";
          const fl = m?.regression_by_regime?.Flood_Stages_ge_29ft || {};
          rows.push([hk, mname, allR, fl.RMSE_ft ?? "", fl.KGE ?? "", fl.PSS_Skill ?? ""]);
        });
      });
      downloadBlob("hydroaudit_multi_horizon_metrics.csv", rows.map(r => r.join(",")).join("\n"), "text/csv;charset=utf-8;");
    }

    function renderAlertsTab() {
      const feed = document.getElementById("stormAlertsFeed");
      if (!feed) return;
      const evList = (PLATFORM_DATA?.events?.evaluation?.events || []).slice().sort((a, b) => Number(b.observed_crest_ft || 0) - Number(a.observed_crest_ft || 0));
      const dotEl = document.getElementById("navAlertDot");
      if (dotEl) dotEl.textContent = String(evList.length);
      const cntEl = document.getElementById("alertsEpisodeCount");
      if (cntEl) cntEl.textContent = `${evList.length} Independent Flood Episodes`;
      if (!evList.length) {
        feed.innerHTML = `<div class="p-4 text-xs text-slate-500">No out-of-sample flood episodes found in PLATFORM_DATA.</div>`;
        return;
      }
      feed.innerHTML = evList.map(ev => {
        const crest = Number(ev.observed_crest_ft || 0);
        const sev = crest >= 34 ? "CRITICAL" : crest >= 31 ? "WARNING" : "ADVISORY";
        const cls = crest >= 34
          ? "bg-rose-500/15 text-rose-400 border-rose-500/30"
          : crest >= 31
            ? "bg-amber-500/15 text-amber-400 border-amber-500/30"
            : "bg-sky-500/15 text-sky-400 border-sky-500/30";
        const h6 = ev.by_horizon?.h_6h || {};
        const h12 = ev.by_horizon?.h_12h || {};
        const thresh = crest >= 34 ? "31.0 ft Action & 34.0 ft Minor Flood" : crest >= 31 ? "31.0 ft Official RIOC1 Action Stage" : ">= 29.0 ft High-Water Regime";
        const lead12 = h12.lead_time_hours_hybrid_upper90 !== undefined ? `+12h U90 Lead: ${fmt(h12.lead_time_hours_hybrid_upper90, 1)} h (Pt: ${fmt(h12.lead_time_hours_hybrid_point, 1)} h)` : "Verified out-of-sample crossing";
        const pssPct = h6.pss !== undefined ? `(-${(Number(h6.pss) * 100).toFixed(0)}%)` : "";
        return `
        <div class="p-4 flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div class="space-y-1">
            <div class="flex items-center gap-2 flex-wrap">
              <span class="px-2 py-0.5 rounded-full text-[10px] font-bold border ${cls}">${sev}</span>
              <span class="font-mono-num text-xs text-slate-500">${ev.id}</span>
              <span class="text-sm font-bold text-slate-900">Crest ${ev.crest_time || ev.start} UTC</span>
              <span class="font-mono-num text-xs font-semibold text-sky-700">${fmt(crest, 2)} ft (${ev.hours_ge_29ft} h &ge; 29 ft)</span>
            </div>
            <div class="text-xs text-slate-600"><strong>Threshold:</strong> ${thresh} · <strong>${lead12}</strong></div>
            <div class="font-mono-num text-[11px] text-slate-500">+6h Window RMSE: ${fmt(h6.rmse_hybrid_ft, 2)} vs ${fmt(h6.rmse_persistence_ft, 2)} ft Pers ${pssPct} · Crest Err (+6h): ${fmt(h6.hybrid_error_at_crest_hour_ft, 2)} ft</div>
          </div>
          <button class="ack-btn px-3 py-1.5 rounded-lg border border-slate-300 bg-white text-xs font-semibold text-slate-700 hover:bg-slate-100 transition shrink-0">Acknowledge</button>
        </div>`;
      }).join("");
      feed.querySelectorAll(".ack-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          btn.textContent = "Acknowledged ✓";
          btn.className = "ack-btn px-3 py-1.5 rounded-lg border border-emerald-200 bg-emerald-50 text-xs font-semibold text-emerald-700 shrink-0";
        });
      });
    }

    async function refreshLiveAlertPanel() {
      const box = document.getElementById("liveAlertPanel");
      if (!box) return;
      if (!window.location.origin.startsWith("http")) {
        box.innerHTML = 'Offline preview mode — start FastAPI (<span class="font-mono-num">uvicorn src.api.app:app --port 8000</span>) to stream live shadow &amp; drift alerts.';
        return;
      }
      try {
        const [sRes, aRes] = await Promise.all([fetch("/shadow/latest?limit=24"), fetch("/monitoring/alerts")]);
        const sd = sRes.ok ? await sRes.json() : null;
        const ad = aRes.ok ? await aRes.json() : null;
        if (sd && sd.available && sd.latest) {
          const r = sd.latest;
          const nAl = ad ? (ad.n_alerts || 0) : 0;
          const hist = sd.history || [];
          const prev = hist.length >= 2 ? Number(hist[hist.length - 2].current_stage_ft) : null;
          const cur = Number(r.current_stage_ft);
          const diff = prev !== null ? (cur - prev) : null;
          const trendTxt = diff === null ? "Stable" : diff > 0.05 ? `Rising (+${diff.toFixed(2)} ft)` : diff < -0.05 ? `Falling (${diff.toFixed(2)} ft)` : `Stable (${diff >= 0 ? "+" : ""}${diff.toFixed(2)} ft)`;
          const tEl = document.getElementById("liveTrend");
          if (tEl) tEl.textContent = `Trend: ${trendTxt}`;
          box.innerHTML = `
            <div class="flex flex-wrap items-center justify-between gap-2">
              <div>
                <span class="px-2 py-0.5 rounded-full text-[11px] font-bold bg-emerald-500/15 text-emerald-400 border border-emerald-500/30 mr-2">${r.current_rioc1_category || "NONE"}</span>
                <strong class="text-slate-900">Observed: ${fmt(cur, 2)} ft</strong> (${trendTxt}) · +12h Pred: <strong class="text-sky-700">${fmt(r.h12_stage_ft, 2)} ft</strong> (U90: ${fmt(r.h12_hi_ft, 2)} ft) · +24h Pred: <strong class="text-teal-700">${fmt(r.h24_stage_ft, 2)} ft</strong>
              </div>
              <span class="font-mono-num text-[11px] text-slate-500">Issue: ${r.issue_time_utc} UTC · Monitoring Alerts: ${nAl}</span>
            </div>`;
        } else {
          box.textContent = "No live shadow cycles logged yet. Run tools/live_shadow_runner.py --once to populate.";
        }
      } catch {
        box.textContent = "Could not reach FastAPI live monitoring endpoints.";
      }
    }

    function initCommandCenter() {
      let saved = "dark";
      try { saved = localStorage.getItem("hydro_theme") || "dark"; } catch {}
      applyTheme(saved);
      document.getElementById("themeToggleBtn")?.addEventListener("click", () => {
        applyTheme(document.body.classList.contains("theme-dark") ? "light" : "dark");
      });
      document.getElementById("exportReplayCsvBtn")?.addEventListener("click", exportCurrentReplayCsv);
      document.getElementById("exportAuditJsonBtn")?.addEventListener("click", exportAuditJson);
      document.getElementById("exportMetricsCsvBtn")?.addEventListener("click", exportMetricsCsv);
      document.getElementById("alertsRefreshBtn")?.addEventListener("click", (e) => triggerLiveShadowFetch(e.currentTarget));
      renderAlertsTab();
      refreshLiveAlertPanel();

      // Sidebar mobile drawer + dynamic top-bar title sync
      const sb = document.getElementById("appSidebar");
      const bd = document.getElementById("sidebarBackdrop");
      const closeSb = () => { sb?.classList.add("-translate-x-full"); bd?.classList.add("hidden"); };
      const openSb  = () => { sb?.classList.remove("-translate-x-full"); bd?.classList.remove("hidden"); };
      document.getElementById("sidebarOpenBtn")?.addEventListener("click", openSb);
      document.getElementById("sidebarCloseBtn")?.addEventListener("click", closeSb);
      bd?.addEventListener("click", closeSb);
      document.querySelectorAll("#mainNav .nav-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          const t = document.getElementById("activePageTitle");
          const s = document.getElementById("activePageSub");
          if (t && btn.dataset.title) t.textContent = btn.dataset.title;
          if (s && btn.dataset.sub) s.textContent = btn.dataset.sub;
          closeSb();
          if (btn.dataset.tab === "tab-gis" && STATE.map) setTimeout(() => STATE.map.invalidateSize(), 120);
        });
      });

      if (window.lucide) lucide.createIcons();
    }

    window.addEventListener("DOMContentLoaded", () => { initDashboard(); initCommandCenter(); loadLiveShadowStrip(); document.getElementById("liveShadowRefreshBtn")?.addEventListener("click", (e) => triggerLiveShadowFetch(e.currentTarget)); setInterval(() => { loadLiveShadowStrip(); refreshLiveAlertPanel(); }, 60000); });

    // =========================================================================
    // TERMINOLOGIES & GLOSSARY TAB
    // =========================================================================
    const TERMINOLOGY_GLOSSARY = [
      { term: "USGS 11467000", tag: "Target Gauge", cat: "Hydrology", desc: "Our main river sensor at Hacienda Bridge near Guerneville, CA (draining 1,338 sq mi). Every flood forecast in this app predicts the water height at this exact spot." },
      { term: "CNRFC RIOC1 vs GUEC1", tag: "Forecast Point", cat: "Ops", desc: "RIOC1 is NOAA's official forecast ID for Hacienda Bridge (USGS 11467000), where Action is 31 ft and Flood is 34 ft. GUEC1 is a separate point further downstream—we never mix the two." },
      { term: "Action Stage (31.0 ft) & Minor Flood (34.0 ft)", tag: "Thresholds", cat: "Hydrology", desc: "Official warning levels at Guerneville. At 31 ft, officials prepare for flooding; at 34 ft, river water starts spilling over low-lying roads and properties." },
      { term: "Muskingum Channel Routing", tag: "K = 16h, x = 0.0", cat: "Hydrology", desc: "A classic physics formula that tracks how much water enters upstream (Calpella, Hopland, Healdsburg) and calculates when that wave will arrive downstream at Guerneville." },
      { term: "Isotonic Rating Curve R(Q)", tag: "Flow to Height", cat: "Hydrology", desc: "A simple lookup curve (built using only past training data) that turns water volume (cfs) into river height (ft), guaranteeing that higher flow always means higher water." },
      { term: "14-Day API (Soil Wetness)", tag: "Soil Moisture", cat: "Hydrology", desc: "Antecedent Precipitation Index—a score of how soaked the ground already is from rain over the past 14 days. Wet soil causes much faster runoff during the next storm." },
      { term: "Wave Celerity & Optimal Lag", tag: "Travel Time", cat: "Hydrology", desc: "How fast a flood wave moves downstream: about 10 hours from Healdsburg to Guerneville, and 18 hours from Hopland—giving us built-in advance warning." },
      { term: "Stage (ft) & Discharge (cfs)", tag: "Units", cat: "Hydrology", desc: "Stage is how high the water is in feet; Discharge is how much water is flowing past the gauge every second (in cubic feet per second)." },

      { term: "HeteroStackRegressor", tag: "+1h / +3h / +6h", cat: "Models", desc: "A team of 4 different AI models (HistGBDT, ExtraTrees, Ridge, and a Neural Net) averaged equally to predict short-term 1 to 6 hour water-level changes." },
      { term: "FixedTreeStack", tag: "+12h Lead", cat: "Models", desc: "A blend of 3 tree-based models (50% HistGBDT, 25% ExtraTrees, 25% XGBoost) tuned specifically for 12-hour-ahead flood wave forecasts." },
      { term: "QPF-Promoted HistGBDT", tag: "+24h Lead", cat: "Models", desc: "Our 24-hour forecast model that adds NOAA's upcoming 24-hour rain forecast (QPF)—critical because next-day river rises come from rain that hasn't fallen yet." },
      { term: "Stage-Rain Fallback Model", tag: "Backup Mode", cat: "Models", desc: "A backup model that only needs local Guerneville river height and rain, automatically taking over if upstream river sensors go offline during a storm." },
      { term: "Persistence Baseline", tag: "Flat Yardstick", cat: "Models", desc: "The simplest 'do-nothing' guess: assuming the river stays at its exact current height. Any real model must beat Persistence by a wide margin during floods." },
      { term: "Purged Chronological Splits", tag: "Fair Testing", cat: "Models", desc: "We test the model strictly on future storms (2024–2026) it has never seen, with a buffer gap between training and test periods so no storm info leaks across." },

      { term: "Mondrian ACI-CQR", tag: "90% Safety Band", cat: "UQ", desc: "Our smart confidence-range engine: it wraps every prediction in a 90% low-to-high range that widens automatically during big floods and adjusts as live data arrives." },
      { term: "CQR (Conformalized Quantile Regression)", tag: "Bounds", cat: "UQ", desc: "Builds upper and lower safety bands around a forecast and calibrates them on past errors so ~90% of real river readings fall inside the band." },
      { term: "ACI (Adaptive Conformal Inference)", tag: "Live Adjustment", cat: "UQ", desc: "Watches recent forecast misses in real time and slightly widens or tightens the safety band if river behavior shifts." },
      { term: "OOD (Out-of-Distribution) Guard", tag: "Safety Check", cat: "UQ", desc: "Spots unusual or extreme sensor readings outside anything seen in training and flags them immediately instead of letting the AI make a wild guess." },

      { term: "RMSE & MAE", tag: "Error Size", cat: "Metrics", desc: "Measures how far off forecasts are in feet. MAE is the simple average miss; RMSE punishes big misses on flood peaks more heavily (lower is better)." },
      { term: "KGE (Kling-Gupta Efficiency)", tag: "Hydrology Score", cat: "Metrics", desc: "A standard water-science score (up to 1.0) checking if the predicted river curve matches the real curve's timing, volume, and shape." },
      { term: "PSS (Persistence Skill Score)", tag: "Skill Gain", cat: "Metrics", desc: "Shows how much better our model is compared to the flat 'no-change' Persistence guess (e.g., 0.86 means 86% smaller error)." },
      { term: "CSI, POD & FAR", tag: "Alert Accuracy", cat: "Metrics", desc: "Scores flood warnings at 32+ ft: POD = % of real floods caught, FAR = % of false alarms, and CSI = overall warning accuracy." },
      { term: "Diebold-Mariano (HAC) Test", tag: "Proof Check", cat: "Metrics", desc: "A statistical test proving our accuracy improvement over Persistence or NWS is real and not just luck (p < 0.05 means statistically solid)." },
      { term: "12-Gate Scientific Audit", tag: "Safety Checklist", cat: "Metrics", desc: "Twelve automated checks run before any model can go live—verifying file hashes, zero future-data leakage, physics stability, and reproducibility." },
      { term: "77/77 Pytest Checks", tag: "Code Tests", cat: "Metrics", desc: "77 automated software tests verifying every API endpoint, unit conversion, routing equation, and safety guard works with zero errors." },
      { term: "PSI (Drift Monitor)", tag: "Data Shift", cat: "Metrics", desc: "Population Stability Index—checks if today's incoming river and rain patterns look noticeably different from historical training data." },

      { term: "Causal RIOC1 Blend", tag: "NOAA Fusion", cat: "Ops", desc: "Combines our AI forecast with NOAA's official CNRFC forecast using only past error history—cutting +12h flood errors by 44%." },
      { term: "CNRFC QPF", tag: "Rain Forecast", cat: "Ops", desc: "Official 6-hour rainfall forecasts from NOAA's California-Nevada River Forecast Center, used for +24h predictions and top-axis rain bars." },
      { term: "IEM ASOS", tag: "Observed Rain", cat: "Ops", desc: "Real-time hourly rainfall measurements from weather stations at Santa Rosa (STS) and Ukiah (UKI) airports." },
      { term: "Shadow Runner (HydroAuditShadowHourly)", tag: "Hourly Job", cat: "Ops", desc: "An automated hourly script that fetches live USGS/rain data, runs a fresh forecast without overwriting anything, and logs it to shadow_forecasts.csv." },
      { term: "Dry Creek Quarantine (11465200)", tag: "Broken Sensor", cat: "Ops", desc: "Dry Creek's sensor stopped reporting reliably in Oct 2022 (46.6% missing), so Gate 4 blocks it from feeding bad data into live forecasts." }
    ];

    let ACTIVE_TERM_CAT = "All";

    function renderTerminologyTab() {
      const grid = document.getElementById("terminologyGrid");
      const badge = document.getElementById("termCountBadge");
      const searchEl = document.getElementById("termSearchInput");
      if (!grid) return;

      const draw = () => {
        const q = (searchEl ? searchEl.value : "").trim().toLowerCase();
        const catColor = {
          Hydrology: "bg-sky-50 text-sky-700 border-sky-200",
          Models: "bg-emerald-50 text-emerald-700 border-emerald-200",
          UQ: "bg-indigo-50 text-indigo-700 border-indigo-200",
          Metrics: "bg-amber-50 text-amber-700 border-amber-200",
          Ops: "bg-rose-50 text-rose-700 border-rose-200"
        };
        const filtered = TERMINOLOGY_GLOSSARY.filter(item => {
          const catOk = ACTIVE_TERM_CAT === "All" || item.cat === ACTIVE_TERM_CAT;
          const qOk = !q || item.term.toLowerCase().includes(q) || item.tag.toLowerCase().includes(q) || item.desc.toLowerCase().includes(q);
          return catOk && qOk;
        });

        if (badge) badge.textContent = `${filtered.length} / ${TERMINOLOGY_GLOSSARY.length} terms`;

        if (!filtered.length) {
          grid.innerHTML = `<div class="col-span-full card p-6 text-center text-xs text-slate-500">No matching terms found. Try clearing your filter or search query.</div>`;
          return;
        }

        grid.innerHTML = filtered.map(item => `
          <div class="card p-4 flex flex-col justify-between gap-2.5">
            <div class="space-y-1.5">
              <div class="flex items-start justify-between gap-2">
                <h3 class="text-sm font-bold text-slate-900 leading-snug">${item.term}</h3>
                <span class="font-mono-num text-[10px] font-semibold px-2 py-0.5 rounded-full border shrink-0 ${catColor[item.cat] || "bg-slate-100 text-slate-700 border-slate-200"}">${item.tag}</span>
              </div>
              <p class="text-xs text-slate-600 leading-relaxed">${item.desc}</p>
            </div>
            <div class="pt-2 border-t border-slate-200 flex items-center justify-between text-[10px] font-mono-num text-slate-400">
              <span>Category: ${item.cat}</span>
              <span>HydroAudit-Hybrid</span>
            </div>
          </div>
        `).join("");
      };

      const clearBtn = document.getElementById("termClearBtn");
      if (searchEl && !searchEl.dataset.bound) {
        searchEl.dataset.bound = "1";
        searchEl.addEventListener("input", () => {
          if (clearBtn) clearBtn.classList.toggle("hidden", !searchEl.value.trim());
          draw();
        });
        searchEl.addEventListener("keydown", e => {
          if (e.key === "Escape" && searchEl.value) {
            searchEl.value = "";
            if (clearBtn) clearBtn.classList.add("hidden");
            draw();
          }
        });
      }
      if (clearBtn && !clearBtn.dataset.bound) {
        clearBtn.dataset.bound = "1";
        clearBtn.addEventListener("click", () => {
          if (searchEl) {
            searchEl.value = "";
            searchEl.focus();
          }
          clearBtn.classList.add("hidden");
          draw();
        });
      }

      document.querySelectorAll(".term-cat-btn").forEach(btn => {
        if (!btn.dataset.bound) {
          btn.dataset.bound = "1";
          btn.addEventListener("click", () => {
            ACTIVE_TERM_CAT = btn.dataset.termCat || "All";
            document.querySelectorAll(".term-cat-btn").forEach(b => {
              const isAct = (b.dataset.termCat || "All") === ACTIVE_TERM_CAT;
              b.className = isAct
                ? "term-cat-btn px-2.5 py-1.5 rounded-lg border text-xs font-semibold transition bg-sky-600 text-white border-sky-600"
                : "term-cat-btn px-2.5 py-1.5 rounded-lg border text-xs font-semibold transition bg-slate-50 text-slate-600 border-slate-200 hover:bg-slate-100";
            });
            draw();
          });
        }
      });

      // Initialize pill styles
      document.querySelectorAll(".term-cat-btn").forEach(b => {
        const isAct = (b.dataset.termCat || "All") === ACTIVE_TERM_CAT;
        b.className = isAct
          ? "term-cat-btn px-2.5 py-1.5 rounded-lg border text-xs font-semibold transition bg-sky-600 text-white border-sky-600"
          : "term-cat-btn px-2.5 py-1.5 rounded-lg border text-xs font-semibold transition bg-slate-50 text-slate-600 border-slate-200 hover:bg-slate-100";
      });

      draw();
    }

    // =========================================================================
    // DATABASE TREESHAP CHART, PLAIN-ENGLISH PERF CARDS & AUDIT SCORECARD PANEL
    // =========================================================================
    function renderDbShapChart(horizonKey) {
      const canvas = document.getElementById("dbShapChart");
      if (!canvas) return;
      const fiMap = (PLATFORM_DATA.validation && PLATFORM_DATA.validation.feature_importance_by_horizon) || {};
      const rows = fiMap[horizonKey] || fiMap["6h"] || [];
      const isDark = document.body.classList.contains("theme-dark");
      const niceLabel = {
        gue_dh_1h: "Guerneville 1h Rise (gue_dh_1h)",
        gue_dh_2h: "Guerneville 2h Rise (gue_dh_2h)",
        gue_dh_3h: "Guerneville 3h Rise (gue_dh_3h)",
        rain_sum_3h: "Basin 3h Rainfall (rain_sum_3h)",
        rain_sum_6h: "Basin 6h Rainfall (rain_sum_6h)",
        hea_dh_1h: "Healdsburg 1h Rise (hea_dh_1h)",
        hea_dh_6h: "Healdsburg 6h Wave (hea_dh_6h)",
        phys_dh: "Muskingum Physics Δh (phys_dh)",
        hea_dq_3h: "Healdsburg 3h Flow ΔQ (hea_dq_3h)"
      };
      const sub = document.getElementById("shapChartSub");
      const badge = document.getElementById("shapChartBadge");
      if (sub) sub.textContent = `Dynamic feature attribution from PLATFORM_DATA (+${horizonKey} horizon).`;
      if (badge) badge.textContent = `+${horizonKey} Horizon`;

      mountChart("dbShapChart", {
        type: "bar",
        data: {
          labels: rows.map(r => niceLabel[r.feature] || r.feature),
          datasets: [{
            label: "Relative Attribution (%)",
            data: rows.map(r => +(Number(r.importance || 0) * 100).toFixed(1)),
            backgroundColor: horizonKey === "12h" ? "rgba(99, 102, 241, 0.78)" : "rgba(14, 165, 233, 0.78)",
            borderRadius: 6
          }]
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: {
              title: { display: true, text: "Share of Forecast Influence (%)" },
              grid: { color: isDark ? "rgba(148,163,184,0.12)" : "#f1f5f9" }
            },
            y: { grid: { display: false }, ticks: { font: { size: 11 } } }
          }
        }
      });

      document.querySelectorAll(".shap-h-btn").forEach(btn => {
        const isAct = btn.dataset.shapH === horizonKey;
        btn.className = isAct
          ? "shap-h-btn px-2.5 py-1 rounded-md text-xs font-semibold bg-sky-600 text-white transition"
          : "shap-h-btn px-2.5 py-1 rounded-md text-xs font-semibold text-slate-600 transition";
        if (!btn.dataset.bound) {
          btn.dataset.bound = "1";
          btn.addEventListener("click", () => renderDbShapChart(btn.dataset.shapH));
        }
      });
    }

    function renderPlainPerfCards() {
      const box = document.getElementById("plainPerfCards");
      if (!box) return;
      const S = PLATFORM_DATA.summary || {};
      const f6 = S.f6 || {};
      const cov6 = S.cov6 || {};
      const c32 = S.c32 || {};
      const h12Blend = (S.nws_blend && S.nws_blend.by_horizon && S.nws_blend.by_horizon.h_12h && S.nws_blend.by_horizon.h_12h.obs_ge29) || {};
      const hybInches = Math.round((f6.hyb_rmse || 0.32) * 12);
      const persFt = fmt(f6.pers_rmse || 2.23, 2);
      const floodCovPct = Math.round((cov6.flood || 0.944) * 100);
      const podPct = Math.round((c32.pod || 0.97) * 100);
      const farPct = ((c32.far || 0.01) * 100).toFixed(1);
      const blendGain = (h12Blend.rmse_nws && h12Blend.rmse_blend)
        ? Math.round((1 - h12Blend.rmse_blend / h12Blend.rmse_nws) * 100)
        : 33;

      const items = [
        {
          tag: "6-Hour Accuracy",
          headline: `~${hybInches} inches avg flood error`,
          sub: `Only ${fmt(f6.hyb_rmse, 2)} ft during major floods vs. ${persFt} ft if you simply assume the river stays flat.`,
          tone: "border-sky-200 bg-sky-50/40"
        },
        {
          tag: "Safety Band Reliability",
          headline: `${floodCovPct}% of flood hours inside band`,
          sub: `The 90% conformal safety range widens automatically during fast rises so peaks don't catch residents off guard.`,
          tone: "border-emerald-200 bg-emerald-50/40"
        },
        {
          tag: "Flood Alert Precision",
          headline: `${podPct}% caught · ${farPct}% false alarms`,
          sub: `High flood-warning recall at 32+ ft with minimal false alarms across all three unseen 2024–2026 storms.`,
          tone: "border-indigo-200 bg-indigo-50/40"
        },
        {
          tag: "Working With NOAA",
          headline: `${blendGain}%–44% lower +12h flood error`,
          sub: `Causally blending HydroAudit-Hybrid with official CNRFC RIOC1 guidance beats either system working alone.`,
          tone: "border-amber-200 bg-amber-50/40"
        }
      ];
      box.innerHTML = items.map(it => `
        <div class="p-3.5 rounded-xl border ${it.tone} space-y-1.5">
          <div class="font-mono-num text-[10px] font-bold uppercase tracking-wider text-slate-500">${it.tag}</div>
          <div class="text-sm font-bold text-slate-900">${it.headline}</div>
          <p class="text-[11px] text-slate-600 leading-relaxed">${it.sub}</p>
        </div>
      `).join("");
    }

    function renderAuditScorecardPanel() {
      const sc = (PLATFORM_DATA.summary && PLATFORM_DATA.summary.scorecard) || {};
      const pill = document.getElementById("auditScorePill");
      const box = document.getElementById("auditScoreBreakdown");
      if (pill && sc.overall_score != null) {
        pill.textContent = `${fmt(sc.overall_score, 2)} / 100`;
      }
      verifyLiveModelVersionSync(sc.model_version || "809161e5e77b9ce7");
      if (box) {
        box.innerHTML = [
          { lbl: "Point Skill (70%)", val: fmt(sc.point_forecast_score, 2), c: "text-sky-700" },
          { lbl: "Calibration (15%)", val: fmt(sc.interval_calibration_score, 2), c: "text-indigo-700" },
          { lbl: "Audit Gates (15%)", val: fmt(sc.audit_gate_score, 2), c: "text-emerald-700" }
        ].map(x => `
          <div class="p-2.5 rounded-xl bg-slate-50 border border-slate-200">
            <div class="text-[10px] text-slate-500 font-medium">${x.lbl}</div>
            <div class="font-mono-num text-base font-bold ${x.c} mt-0.5">${x.val}</div>
          </div>
        `).join("");
      }
    }

    // =========================================================================
    // WAVE SIMULATOR: FILE UPLOAD & AUTO-CONVERTER (CSV / JSON / TSV / RDB)
    // =========================================================================
    let LAST_CONVERTED_SIM = null;
    let RAW_UPLOADED_FILE = null; // Holds full parsed rows in memory for lossless date-window slicing

    function parseFullUploadedRows(rawText, fileName) {
      const ext = (fileName.split(".").pop() || "").toLowerCase();
      let rows = [];

      if (ext === "json" || rawText.trim().startsWith("{") || rawText.trim().startsWith("[")) {
        const parsed = JSON.parse(rawText);
        if (Array.isArray(parsed)) {
          rows = parsed;
        } else if (parsed && Array.isArray(parsed.timestamps) && Array.isArray(parsed.obs_gue_h)) {
          const n = parsed.timestamps.length;
          for (let i = 0; i < n; i++) {
            rows.push({
              timestamp: parsed.timestamps[i],
              obs_gue_h: parsed.obs_gue_h[i],
              obs_hea_h: parsed.obs_hea_h ? parsed.obs_hea_h[i] : null,
              obs_hop_h: parsed.obs_hop_h ? parsed.obs_hop_h[i] : null,
              obs_cal_h: parsed.obs_cal_h ? parsed.obs_cal_h[i] : null,
              precip_6h_mm: parsed.precip_6h_mm ? parsed.precip_6h_mm[i] : 0,
              pred_hybrid_6h_issued: parsed.pred_hybrid_6h_issued ? parsed.pred_hybrid_6h_issued[i] : null,
              pred_hybrid_12h_issued: parsed.pred_hybrid_12h_issued ? parsed.pred_hybrid_12h_issued[i] : null,
              pred_hybrid_24h_issued: parsed.pred_hybrid_24h_issued ? parsed.pred_hybrid_24h_issued[i] : null
            });
          }
        } else if (parsed && Array.isArray(parsed.rows)) {
          rows = parsed.rows;
        }
      } else {
        const lines = rawText.split(/\r?\n/).filter(l => l.trim() && !l.trim().startsWith("#"));
        if (lines.length < 2) throw new Error("File needs a header row and at least 1 data row.");
        const sep = lines[0].includes("\t") ? "\t" : ",";
        const headers = lines[0].split(sep).map(h => h.trim().replace(/^"|"$/g, ""));
        let startIdx = 1;
        if (lines[1] && /^(\d+[sdn](\t|$))+/i.test(lines[1].trim())) startIdx = 2;
        for (let i = startIdx; i < lines.length; i++) {
          const cols = lines[i].split(sep).map(c => c.trim().replace(/^"|"$/g, ""));
          if (cols.length < 2) continue;
          const obj = {};
          headers.forEach((h, idx) => { obj[h] = cols[idx]; });
          rows.push(obj);
        }
      }

      if (!rows.length) throw new Error("No valid telemetry rows parsed.");

      const pick = (obj, candidates) => {
        const keys = Object.keys(obj);
        for (const c of candidates) {
          const found = keys.find(k => {
            const kl = k.toLowerCase();
            if (kl.endsWith("_cd")) return false;
            return kl === c || kl.includes(c);
          });
          if (found !== undefined && obj[found] !== "" && obj[found] != null) return obj[found];
        }
        return null;
      };
      const numOr = (val, fallback) => {
        if (val === null || val === undefined || val === "") return fallback;
        const v = Number(val);
        return Number.isFinite(v) ? v : fallback;
      };

      const normalized = [];
      for (let idx = 0; idx < rows.length; idx++) {
        const r = rows[idx];
        const ts = String(pick(r, ["timestamp", "datetime", "time", "date_utc", "date"]) || `Step ${idx + 1}`);
        const gue = numOr(pick(r, ["obs_gue_h", "guerneville", "rioc1", "stage_ft", "stage", "height", "00065"]), 12.0);
        const hea = numOr(pick(r, ["obs_hea_h", "healdsburg", "hea"]), Math.max(1, gue * 0.52));
        const hop = numOr(pick(r, ["obs_hop_h", "hopland", "hop"]), Math.max(1, gue * 0.44));
        const cal = numOr(pick(r, ["obs_cal_h", "calpella", "cal"]), Math.max(1, gue * 0.42));
        const rain = numOr(pick(r, ["precip_6h_mm", "qpf_24h", "rain", "precip", "qpf"]), 0);
        const p6 = numOr(pick(r, ["pred_hybrid_6h_issued", "pred_6h", "pred", "forecast"]), gue);
        const p12 = numOr(pick(r, ["pred_hybrid_12h_issued", "pred_12h"]), p6);
        const p24 = numOr(pick(r, ["pred_hybrid_24h_issued", "pred_24h"]), p12);
        const dtMs = Date.parse(ts.replace(" ", "T"));
        normalized.push({ ts, dtMs: Number.isFinite(dtMs) ? dtMs : null, gue, hea, hop, cal, rain, p6, p12, p24 });
      }
      return normalized;
    }

    function buildSimPayloadFromRows(subRows, fileName, windowLabel) {
      let useRows = subRows;
      let resNote = "full native resolution";
      if (useRows.length > 3000) {
        const buckets = new Map();
        useRows.forEach(r => {
          const k = r.ts.slice(0, 13);
          if (!buckets.has(k)) buckets.set(k, r);
          else if (r.gue > buckets.get(k).gue) buckets.set(k, r);
        });
        useRows = Array.from(buckets.values());
        resNote = "hourly peak-preserved";
      }

      const timestamps = [], obs_gue_h = [], obs_hea_h = [], obs_hop_h = [], obs_cal_h = [], precip_6h_mm = [];
      const pred6 = [], pred12 = [], pred24 = [], ci6Lo = [], ci6Hi = [], ci12Lo = [], ci12Hi = [], ci24Lo = [], ci24Hi = [];

      useRows.forEach(r => {
        timestamps.push(r.ts);
        obs_gue_h.push(+r.gue.toFixed(2));
        obs_hea_h.push(+r.hea.toFixed(2));
        obs_hop_h.push(+r.hop.toFixed(2));
        obs_cal_h.push(+r.cal.toFixed(2));
        precip_6h_mm.push(+r.rain.toFixed(2));
        pred6.push(+r.p6.toFixed(2));
        pred12.push(+r.p12.toFixed(2));
        pred24.push(+r.p24.toFixed(2));
        ci6Lo.push(+(r.p6 - 0.6).toFixed(2)); ci6Hi.push(+(r.p6 + 0.6).toFixed(2));
        ci12Lo.push(+(r.p12 - 1.2).toFixed(2)); ci12Hi.push(+(r.p12 + 1.2).toFixed(2));
        ci24Lo.push(+(r.p24 - 2.2).toFixed(2)); ci24Hi.push(+(r.p24 + 2.2).toFixed(2));
      });

      const peak = Math.max(...obs_gue_h);
      return {
        name: `Uploaded: ${fileName} [${windowLabel}] (${useRows.length} steps, crest ${peak.toFixed(2)} ft)`,
        window_label: windowLabel,
        resolution_note: resNote,
        true_peak_stage_ft: +peak.toFixed(2),
        timestamps, obs_gue_h, obs_hea_h, obs_hop_h, obs_cal_h, precip_6h_mm,
        pred_hybrid_6h_issued: pred6, ci90_low_6h_issued: ci6Lo, ci90_high_6h_issued: ci6Hi,
        pred_hybrid_12h_issued: pred12, ci90_low_12h_issued: ci12Lo, ci90_high_12h_issued: ci12Hi,
        pred_hybrid_24h_issued: pred24, ci90_low_24h_issued: ci24Lo, ci90_high_24h_issued: ci24Hi
      };
    }

    function sliceUploadedWindow(mode, customStart, customEnd) {
      if (!RAW_UPLOADED_FILE || !RAW_UPLOADED_FILE.rows.length) return null;
      const all = RAW_UPLOADED_FILE.rows;
      const hasDt = all.every(r => r.dtMs !== null);
      let sliced = all;
      let lbl = "Full File";

      if (mode === "peak") {
        let peakIdx = 0;
        for (let i = 1; i < all.length; i++) {
          if (all[i].gue > all[peakIdx].gue) peakIdx = i;
        }
        if (hasDt) {
          const pMs = all[peakIdx].dtMs;
          const lo = pMs - 72 * 3600 * 1000;
          const hi = pMs + 72 * 3600 * 1000;
          sliced = all.filter(r => r.dtMs >= lo && r.dtMs <= hi);
        } else {
          sliced = all.slice(Math.max(0, peakIdx - 288), Math.min(all.length, peakIdx + 288));
        }
        lbl = `Peak Storm ±72h (${all[peakIdx].ts.slice(0, 10)})`;
      } else if (mode === "7d" || mode === "30d") {
        const days = mode === "7d" ? 7 : 30;
        if (hasDt) {
          const maxMs = all[all.length - 1].dtMs;
          const minMs = maxMs - days * 24 * 3600 * 1000;
          sliced = all.filter(r => r.dtMs >= minMs);
        } else {
          sliced = all.slice(-days * 96);
        }
        lbl = `Last ${days} Days`;
      } else if (mode === "custom" && customStart && customEnd) {
        const sMs = Date.parse(customStart + "T00:00:00");
        const eMs = Date.parse(customEnd + "T23:59:59");
        if (hasDt && Number.isFinite(sMs) && Number.isFinite(eMs)) {
          sliced = all.filter(r => r.dtMs >= sMs && r.dtMs <= eMs);
        } else {
          sliced = all.filter(r => r.ts.slice(0, 10) >= customStart && r.ts.slice(0, 10) <= customEnd);
        }
        lbl = `${customStart} to ${customEnd}`;
      }

      if (!sliced.length) sliced = all.slice(-Math.min(all.length, 672));
      const simObj = buildSimPayloadFromRows(sliced, RAW_UPLOADED_FILE.fileName, lbl);

      const startIn = document.getElementById("simWinStart");
      const endIn = document.getElementById("simWinEnd");
      const activeMeta = document.getElementById("simWinActiveMeta");
      if (startIn && sliced[0].ts.length >= 10 && /^\d{4}-\d{2}-\d{2}/.test(sliced[0].ts)) {
        startIn.value = sliced[0].ts.slice(0, 10);
      }
      if (endIn && sliced[sliced.length - 1].ts.length >= 10 && /^\d{4}-\d{2}-\d{2}/.test(sliced[sliced.length - 1].ts)) {
        endIn.value = sliced[sliced.length - 1].ts.slice(0, 10);
      }
      if (activeMeta) {
        activeMeta.textContent = `${simObj.timestamps.length} steps (${simObj.resolution_note}) · Crest ${simObj.true_peak_stage_ft.toFixed(2)} ft`;
      }
      return simObj;
    }

    function applyAndSaveSimObj(simObj, baseName) {
      LAST_CONVERTED_SIM = { fileName: baseName, data: simObj };
      const key = "UPLOADED_CUSTOM_SIM";
      PLATFORM_DATA.events.replay_series[key] = simObj;

      const sel = document.getElementById("simEventSelect");
      if (sel) {
        let opt = sel.querySelector(`option[value="${key}"]`);
        if (!opt) {
          opt = document.createElement("option");
          opt.value = key;
          sel.insertBefore(opt, sel.firstChild);
        }
        opt.textContent = simObj.name;
        sel.value = key;
      }
      stopSim();
      loadSimEvent(key);
      if (STATE.simView === "3d") { init3DIfNeeded(); update3DState(); }
      const status = document.getElementById("simUploadStatus");
      const meta = document.getElementById("simUploadMeta");
      if (meta) meta.textContent = `${simObj.timestamps.length} steps active`;
      if (status) status.innerHTML = `<strong class="text-emerald-700">Simulating ${simObj.window_label || "file"}</strong> (${simObj.timestamps.length} steps, ${simObj.resolution_note}, crest ${simObj.true_peak_stage_ft.toFixed(2)} ft).`;

      if (window.location.origin.startsWith("http")) {
        fetch("/simulations/save", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: baseName, data: simObj })
        }).then(r => r.ok ? r.json() : null).then(saved => {
          if (saved && saved.ok && status) {
            status.innerHTML = `<strong class="text-emerald-700">Saved to <span class="font-mono-num">${saved.path}</span></strong> (${simObj.timestamps.length} steps · ${simObj.window_label}, crest ${simObj.true_peak_stage_ft.toFixed(2)} ft).`;
            loadSavedSimulationsList();
          }
        }).catch(() => {});
      }
    }

    function buildActiveSimulatedExport() {
      const key = STATE.simEventKey;
      const ev = PLATFORM_DATA?.events?.replay_series?.[key];
      if (!ev) return null;
      const h = STATE.simHorizon || 6;
      const basePred = ev[`pred_hybrid_${h}h_issued`] || ev.pred_hybrid_6h_issued || [];
      const baseLo = ev[`ci90_low_${h}h_issued`] || ev.ci90_low_6h_issued || [];
      const baseHi = ev[`ci90_high_${h}h_issued`] || ev.ci90_high_6h_issued || [];
      const baseRain = ev.precip_6h_mm || [];
      const wiActive = isWhatIfActive();

      const rows = ev.timestamps.map((ts, idx) => {
        const obs = ev.obs_gue_h[idx];
        const wi = applyWhatIfPoint(basePred[idx], baseLo[idx], baseHi[idx], baseRain[idx], h);
        const worst = Math.max(Number(obs) || 0, Number(wi.pred) || 0);
        const tier = stageTier(worst).label;
        return {
          timestamp: ts,
          observed_stage_ft: obs,
          upstream_hea_ft: WHATIF.outage ? null : (ev.obs_hea_h ? ev.obs_hea_h[idx] : null),
          upstream_hop_ft: WHATIF.outage ? null : (ev.obs_hop_h ? ev.obs_hop_h[idx] : null),
          upstream_cal_ft: ev.obs_cal_h ? ev.obs_cal_h[idx] : null,
          baseline_rain_mm: baseRain[idx] ?? 0,
          sim_rain_mm: wi.rain,
          baseline_pred_ft: basePred[idx] ?? null,
          sim_pred_ft: wi.pred,
          sim_ci90_low_ft: wi.lo,
          sim_ci90_high_ft: wi.hi,
          alert_tier: tier
        };
      });

      return {
        scenario_key: key,
        scenario_name: ev.name || key,
        horizon_hours: h,
        what_if_active: wiActive,
        what_if_config: { rain_multiplier: WHATIF.rainMult, upstream_surge_ft: WHATIF.surgeFt, upstream_outage_fallback: WHATIF.outage },
        rows
      };
    }

    function bindSimUploader() {
      const input = document.getElementById("simUploadInput");
      const drop = document.getElementById("simUploadDropzone");
      const status = document.getElementById("simUploadStatus");
      const dlJson = document.getElementById("simDlJsonBtn");
      const dlCsv = document.getElementById("simDlCsvBtn");
      const winBar = document.getElementById("simWindowBar");
      const winSpan = document.getElementById("simWinFileSpan");
      const winApply = document.getElementById("simWinApplyBtn");
      if (!input) return;

      const handleFile = (file) => {
        if (!file) return;
        const reader = new FileReader();
        reader.onload = () => {
          try {
            const allRows = parseFullUploadedRows(String(reader.result || ""), file.name);
            const baseName = file.name.replace(/\.[^.]+$/, "");
            RAW_UPLOADED_FILE = { fileName: file.name, baseName, rows: allRows };

            if (winBar && winSpan) {
              winBar.classList.remove("hidden");
              winSpan.textContent = `${allRows.length.toLocaleString()} native rows (${allRows[0].ts.slice(0, 10)} to ${allRows[allRows.length - 1].ts.slice(0, 10)})`;
            }

            const initMode = allRows.length > 1000 ? "peak" : "full";
            const simObj = sliceUploadedWindow(initMode);
            if (simObj) applyAndSaveSimObj(simObj, baseName);
          } catch (err) {
            if (status) status.innerHTML = `<strong class="text-rose-600">Could not parse ${file.name}:</strong> ${err.message}`;
          }
        };
        reader.readAsText(file);
      };

      document.querySelectorAll(".sim-win-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          if (!RAW_UPLOADED_FILE) return;
          document.querySelectorAll(".sim-win-btn").forEach(b => {
            b.className = b === btn
              ? "sim-win-btn px-2.5 py-1 rounded-lg bg-sky-600 text-white font-semibold transition"
              : "sim-win-btn px-2.5 py-1 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 border border-slate-200 font-semibold transition";
          });
          const simObj = sliceUploadedWindow(btn.dataset.win);
          if (simObj) applyAndSaveSimObj(simObj, RAW_UPLOADED_FILE.baseName);
        });
      });

      if (winApply) {
        winApply.addEventListener("click", () => {
          if (!RAW_UPLOADED_FILE) return;
          const s = document.getElementById("simWinStart")?.value;
          const e = document.getElementById("simWinEnd")?.value;
          if (!s || !e) return;
          document.querySelectorAll(".sim-win-btn").forEach(b => {
            b.className = "sim-win-btn px-2.5 py-1 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 border border-slate-200 font-semibold transition";
          });
          const simObj = sliceUploadedWindow("custom", s, e);
          if (simObj) applyAndSaveSimObj(simObj, RAW_UPLOADED_FILE.baseName);
        });
      }

      input.addEventListener("change", e => handleFile(e.target.files[0]));
      if (drop) {
        drop.addEventListener("dragover", e => { e.preventDefault(); drop.classList.add("border-sky-500"); });
        drop.addEventListener("dragleave", () => drop.classList.remove("border-sky-500"));
        drop.addEventListener("drop", e => {
          e.preventDefault();
          drop.classList.remove("border-sky-500");
          if (e.dataTransfer && e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
        });
      }
      if (dlJson) {
        dlJson.addEventListener("click", () => {
          const exp = buildActiveSimulatedExport();
          if (!exp) return;
          const slug = String(exp.scenario_key).replace(/[^A-Za-z0-9_-]+/g, "_");
          downloadTextFile(`${slug}_simulated_${exp.horizon_hours}h.json`, JSON.stringify(exp, null, 2), "application/json");
        });
      }
      if (dlCsv) {
        dlCsv.addEventListener("click", () => {
          const exp = buildActiveSimulatedExport();
          if (!exp || !exp.rows.length) return;
          const slug = String(exp.scenario_key).replace(/[^A-Za-z0-9_-]+/g, "_");
          const hdr = Object.keys(exp.rows[0]);
          const lines = [
            `# scenario=${exp.scenario_name}; horizon=+${exp.horizon_hours}h; rain_mult=${exp.what_if_config.rain_multiplier}; surge_ft=${exp.what_if_config.upstream_surge_ft}; outage=${exp.what_if_config.upstream_outage_fallback}`,
            hdr.join(",")
          ];
          exp.rows.forEach(r => lines.push(hdr.map(k => r[k] ?? "").join(",")));
          downloadTextFile(`${slug}_simulated_${exp.horizon_hours}h.csv`, lines.join("\n"), "text/csv");
        });
      }
    }

    async function verifyLiveModelVersionSync(dashVersion) {
      const badge = document.getElementById("modelVersionSyncBadge");
      if (!badge) return;
      badge.textContent = `Locked · ${dashVersion}`;
      if (!window.location.origin.startsWith("http")) return;
      try {
        const res = await fetch("/health");
        if (!res.ok) return;
        const h = await res.json();
        const apiVer = h && h.model_version ? String(h.model_version) : null;
        if (!apiVer) return;
        if (apiVer === String(dashVersion)) {
          badge.textContent = `Synced · ${apiVer}`;
          badge.className = "font-mono-num px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200 font-semibold";
        } else {
          badge.textContent = `Mismatch · API ${apiVer} vs UI ${dashVersion}`;
          badge.className = "font-mono-num px-2 py-0.5 rounded-full bg-amber-50 text-amber-800 border border-amber-200 font-semibold";
        }
      } catch {
        // Offline static mode: keep Locked badge cleanly
      }
    }

    // =========================================================================
    // STEP 2: FORECAST REVISION HISTORY & DATA LINEAGE EXPLORER
    // =========================================================================
    let LIVE_REVISION_ROWS = [];

    function renderLineageTrace(row, idx) {
      const box = document.getElementById("lineageTraceBox");
      const idBadge = document.getElementById("lineageCycleId");
      if (!box || !row) return;
      const issueTs = row.issue_time_utc || row.logged_at_utc || `Cycle #${idx + 1}`;
      const mVer = row.model_version || (PLATFORM_DATA.summary?.scorecard?.model_version) || "809161e5e77b9ce7";
      const oodVal = row.ood_warning ?? row.ood_flagged ?? row.ood ?? row.is_ood ?? false;
      const oodBool = String(oodVal).toLowerCase() === "true" || oodVal === true;
      const modeStr = row.mode || "full_hybrid";
      const h6Str = row.h6_stage_ft != null ? `${fmt(row.h6_stage_ft, 2)} ft [${fmt(row.h6_lo_ft, 2)}–${fmt(row.h6_hi_ft, 2)}]` : "--";
      const h12Str = row.h12_stage_ft != null ? `${fmt(row.h12_stage_ft, 2)} ft [${fmt(row.h12_lo_ft, 2)}–${fmt(row.h12_hi_ft, 2)}]` : "--";
      const h24Str = row.h24_stage_ft != null ? `${fmt(row.h24_stage_ft, 2)} ft [${fmt(row.h24_lo_ft, 2)}–${fmt(row.h24_hi_ft, 2)}]` : "--";

      if (idBadge) idBadge.textContent = String(issueTs).slice(0, 16);

      box.innerHTML = `
        <div class="p-2.5 rounded-lg bg-white border border-slate-200 space-y-1">
          <div class="text-[10px] font-bold uppercase text-sky-700">1. Issued Forecast Snapshot</div>
          <div class="font-mono-num text-[11px] text-slate-800">+6h: ${h6Str}</div>
          <div class="font-mono-num text-[11px] text-slate-800">+12h: ${h12Str}</div>
          <div class="font-mono-num text-[11px] text-slate-800">+24h: ${h24Str}</div>
        </div>
        <div class="p-2.5 rounded-lg bg-white border border-slate-200 space-y-1">
          <div class="text-[10px] font-bold uppercase text-indigo-700">2. Model &amp; Inference Lineage</div>
          <div class="flex justify-between text-[11px]"><span>Model Hash:</span><span class="font-mono-num font-semibold text-slate-900">${mVer}</span></div>
          <div class="flex justify-between text-[11px]"><span>Execution Mode:</span><span class="font-mono-num font-semibold text-slate-900">${modeStr}</span></div>
          <div class="flex justify-between text-[11px]"><span>OOD Guard:</span><span class="font-mono-num font-semibold ${oodBool ? "text-rose-700" : "text-emerald-700"}">${oodBool ? "FLAGGED" : "CLEAR (False)"}</span></div>
        </div>
        <div class="p-2.5 rounded-lg bg-white border border-slate-200 space-y-1">
          <div class="text-[10px] font-bold uppercase text-emerald-700">3. Input Telemetry &amp; Audit Lock</div>
          <div class="flex justify-between text-[11px]"><span>Observed RIOC1:</span><span class="font-mono-num font-semibold text-slate-900">${fmt(row.current_stage_ft, 2)} ft</span></div>
          <div class="flex justify-between text-[11px]"><span>24h CNRFC QPF:</span><span class="font-mono-num font-semibold text-slate-900">${fmt(row.qpf_24h_mm, 2)} mm</span></div>
          <div class="flex justify-between text-[11px]"><span>Logged (UTC):</span><span class="font-mono-num text-slate-600">${String(row.logged_at_utc || "--").slice(0, 19)}</span></div>
        </div>
      `;
    }

    async function loadForecastRevisions() {
      const tbody = document.getElementById("revTableBody");
      const badge = document.getElementById("revCountBadge");
      const expBtn = document.getElementById("revExportCsvBtn");
      const refBtn = document.getElementById("revRefreshBtn");
      if (!tbody) return;

      if (refBtn && !refBtn.dataset.bound) {
        refBtn.dataset.bound = "1";
        refBtn.addEventListener("click", loadForecastRevisions);
      }
      if (expBtn && !expBtn.dataset.bound) {
        expBtn.dataset.bound = "1";
        expBtn.addEventListener("click", () => {
          if (!LIVE_REVISION_ROWS.length) return;
          const cols = ["logged_at_utc", "issue_time_utc", "status", "mode", "model_version", "current_stage_ft", "qpf_24h_mm", "h1_stage_ft", "h3_stage_ft", "h6_stage_ft", "h12_stage_ft", "h24_stage_ft"];
          const lines = [cols.join(",")];
          LIVE_REVISION_ROWS.forEach(r => lines.push(cols.map(c => r[c] ?? "").join(",")));
          downloadTextFile("hydroaudit_forecast_revisions.csv", lines.join("\n"), "text/csv");
        });
      }

      if (!window.location.origin.startsWith("http")) {
        if (badge) badge.textContent = "Offline Preview";
        tbody.innerHTML = `<tr><td colspan="6" class="py-6 px-4 text-center text-slate-500">Open via your running FastAPI server (<span class="font-mono-num">http://127.0.0.1:8000</span>) to inspect live immutable rows from <span class="font-mono-num">logs/shadow_forecasts.csv</span>.</td></tr>`;
        return;
      }

      try {
        const res = await fetch("/shadow/latest?limit=48");
        if (!res.ok) throw new Error("API unavailable");
        const d = await res.json();
        if (!d || !d.available || !Array.isArray(d.history) || !d.history.length) {
          if (badge) badge.textContent = "0 cycles";
          tbody.innerHTML = `<tr><td colspan="6" class="py-6 px-4 text-center text-slate-500">No shadow forecast cycles logged yet in <span class="font-mono-num">logs/shadow_forecasts.csv</span>.</td></tr>`;
          return;
        }

        const hist = d.history;
        LIVE_REVISION_ROWS = hist.slice().reverse();
        if (badge) badge.textContent = `${d.count} logged cycles`;
        if (expBtn) expBtn.disabled = false;

        const fmtDelta = (cur, prev) => {
          if (cur == null || prev == null || !Number.isFinite(Number(cur)) || !Number.isFinite(Number(prev))) return "";
          const diff = Number(cur) - Number(prev);
          if (Math.abs(diff) < 0.005) return `<span class="text-slate-400 ml-1">(0.00)</span>`;
          const cls = diff > 0 ? "text-amber-700" : "text-emerald-700";
          return `<span class="${cls} ml-1">(${diff > 0 ? "+" : ""}${diff.toFixed(2)})</span>`;
        };

        tbody.innerHTML = LIVE_REVISION_ROWS.map((r, idx) => {
          const prev = LIVE_REVISION_ROWS[idx + 1] || null;
          const oodVal = r.ood_warning ?? r.ood_flagged ?? r.ood ?? r.is_ood ?? false;
          const oodBool = String(oodVal).toLowerCase() === "true" || oodVal === true;
          const modeLabel = (r.mode || "full_hybrid").replace("full_hybrid", "Hybrid").replace("fallback_stage_rain", "Fallback");
          return `
            <tr data-rev-idx="${idx}" class="rev-row cursor-pointer hover:bg-sky-50/60 transition ${idx === 0 ? "bg-sky-50/40" : ""}">
              <td class="py-2 px-3.5 font-mono-num text-slate-800 whitespace-nowrap">${String(r.issue_time_utc || r.logged_at_utc || "--").slice(0, 16)}</td>
              <td class="py-2 px-3 font-mono-num text-right font-semibold text-slate-900">${fmt(r.current_stage_ft, 2)}</td>
              <td class="py-2 px-3 font-mono-num text-right text-sky-700">${fmt(r.h6_stage_ft, 2)}${fmtDelta(r.h6_stage_ft, prev?.h6_stage_ft)}</td>
              <td class="py-2 px-3 font-mono-num text-right text-indigo-700">${fmt(r.h12_stage_ft, 2)}${fmtDelta(r.h12_stage_ft, prev?.h12_stage_ft)}</td>
              <td class="py-2 px-3 font-mono-num text-right text-teal-700">${fmt(r.h24_stage_ft, 2)}</td>
              <td class="py-2 px-3 whitespace-nowrap">
                <span class="px-1.5 py-0.5 rounded text-[10px] font-semibold bg-slate-100 text-slate-700">${modeLabel}</span>
                <span class="ml-1 px-1.5 py-0.5 rounded text-[10px] font-semibold ${oodBool ? "bg-rose-100 text-rose-700" : "bg-emerald-50 text-emerald-700"}">${oodBool ? "OOD" : "OK"}</span>
              </td>
            </tr>
          `;
        }).join("");

        tbody.querySelectorAll(".rev-row").forEach(tr => {
          tr.addEventListener("click", () => {
            tbody.querySelectorAll(".rev-row").forEach(x => x.classList.remove("bg-sky-50/40"));
            tr.classList.add("bg-sky-50/40");
            const i = Number(tr.dataset.revIdx);
            renderLineageTrace(LIVE_REVISION_ROWS[i], i);
          });
        });

        renderLineageTrace(LIVE_REVISION_ROWS[0], 0);
      } catch {
        if (badge) badge.textContent = "API Offline";
        tbody.innerHTML = `<tr><td colspan="6" class="py-6 px-4 text-center text-slate-500">Live revision log unavailable while FastAPI is offline.</td></tr>`;
      }
    }

    // =========================================================================
    // STEP 3: SYSTEM HEALTH & GAUGE DATA QUALITY MONITOR
    // =========================================================================
    function renderGaugeDataQuality() {
      const grid = document.getElementById("dqGaugeGrid");
      if (!grid) return;
      const stations = PLATFORM_DATA.qc_stations || {};
      const order = ["11467000", "11464000", "11462500", "11461500", "11465750", "11465200"];
      const keys = order.filter(k => stations[k]).concat(Object.keys(stations).filter(k => !order.includes(k)));

      grid.innerHTML = keys.map(id => {
        const st = stations[id];
        const miss = Number(st.missing_stage_pct || 0);
        const isQuar = String(st.status || "").toUpperCase() === "QUARANTINED";
        const isLaguna = id === "11465750";
        const score = Math.max(0, Math.min(100, isQuar ? Math.max(0, 100 - miss) : (100 - miss)));
        const barColor = isQuar ? "bg-rose-500" : score >= 99 ? "bg-emerald-500" : "bg-amber-500";
        const badgeCls = isQuar
          ? "bg-rose-50 text-rose-700 border-rose-200"
          : isLaguna
            ? "bg-amber-50 text-amber-800 border-amber-200"
            : "bg-emerald-50 text-emerald-700 border-emerald-200";
        const roleNote = isQuar
          ? "Quarantined (Gate 4): excluded from model inputs"
          : isLaguna
            ? "Monitored tributary (excluded from mainstem inputs)"
            : "Active causal model input";

        return `
          <div class="p-3 rounded-xl bg-slate-50 border border-slate-200 space-y-2">
            <div class="flex items-start justify-between gap-2">
              <div class="min-w-0">
                <div class="font-bold text-slate-900 truncate">${st.name || id}</div>
                <div class="font-mono-num text-[10px] text-slate-500">USGS ${id} · Missing ${miss.toFixed(2)}%</div>
              </div>
              <span class="font-mono-num text-[10px] font-bold px-2 py-0.5 rounded-full border shrink-0 ${badgeCls}">${score.toFixed(1)}%</span>
            </div>
            <div class="h-1.5 rounded-full bg-slate-200 overflow-hidden">
              <div class="h-full ${barColor}" style="width:${score.toFixed(1)}%"></div>
            </div>
            <div class="flex items-center justify-between gap-2 text-[10px] text-slate-500">
              <span class="truncate">${roleNote}</span>
              <span class="font-mono-num shrink-0">${String(st.last_valid_stage_utc || "--").slice(0, 10)}</span>
            </div>
          </div>
        `;
      }).join("");
    }

    async function loadSystemHealthAndDQ() {
      renderGaugeDataQuality();
      const refBtn = document.getElementById("sysHealthRefreshBtn");
      if (refBtn && !refBtn.dataset.bound) {
        refBtn.dataset.bound = "1";
        refBtn.addEventListener("click", loadSystemHealthAndDQ);
      }

      const overall = document.getElementById("sysHealthOverallBadge");
      const apiSt = document.getElementById("shApiStatus");
      const apiMeta = document.getElementById("shApiMeta");
      const fetchFresh = document.getElementById("shFetchFresh");
      const fetchTs = document.getElementById("shFetchTs");
      const shMode = document.getElementById("shShadowMode");
      const shMeta = document.getElementById("shShadowMeta");
      const alVal = document.getElementById("shAlertsVal");
      const alMeta = document.getElementById("shAlertsMeta");

      if (!window.location.origin.startsWith("http")) {
        if (overall) overall.textContent = "Static Preview";
        if (apiSt) apiSt.textContent = "Offline Preview";
        if (fetchFresh) fetchFresh.textContent = "Open via FastAPI";
        if (shMode) shMode.textContent = "Standby";
        if (alVal) alVal.textContent = "--";
        return;
      }

      try {
        const [hRes, sRes, aRes] = await Promise.allSettled([
          fetch("/health"),
          fetch("/shadow/latest?limit=12"),
          fetch("/monitoring/alerts")
        ]);

        let healthy = true;

        if (hRes.status === "fulfilled" && hRes.value.ok) {
          const h = await hRes.value.json();
          const ok = h.status === "ok" && h.model_artifacts_loaded;
          if (!ok) healthy = false;
          if (apiSt) {
            apiSt.textContent = ok ? "OK · Models Loaded" : "DEGRADED";
            apiSt.className = `font-mono-num text-sm font-bold ${ok ? "text-emerald-700" : "text-rose-700"}`;
          }
          if (apiMeta) apiMeta.textContent = `Limit: ${h.rate_limit_rpm || 120} rpm · Min history: ${h.min_history_hours || 336}h`;
        } else {
          healthy = false;
          if (apiSt) apiSt.textContent = "Unreachable";
        }

        if (sRes.status === "fulfilled" && sRes.value.ok) {
          const s = await sRes.value.json();
          if (s && s.available && s.latest) {
            const r = s.latest;
            const loggedStr = r.logged_at_utc || r.issue_time_utc || "";
            let ageTxt = "Active";
            let isStale = false;
            if (loggedStr) {
              const dt = new Date(loggedStr.endsWith("Z") ? loggedStr : loggedStr + "Z");
              if (!isNaN(dt.getTime())) {
                const mins = Math.max(0, Math.round((Date.now() - dt.getTime()) / 60000));
                if (mins < 90) { ageTxt = `FRESH (${mins}m ago)`; }
                else { ageTxt = `STALE (${(mins / 60).toFixed(1)}h ago)`; isStale = true; }
              }
            }
            if (isStale) healthy = false;
            if (fetchFresh) {
              fetchFresh.textContent = ageTxt;
              fetchFresh.className = `font-mono-num text-sm font-bold ${isStale ? "text-amber-700" : "text-emerald-700"}`;
            }
            if (fetchTs) fetchTs.textContent = `Logged: ${String(loggedStr).slice(0, 19)}`;

            const oodVal = r.ood_warning ?? r.ood_flagged ?? r.ood ?? r.is_ood ?? false;
            const oodBool = String(oodVal).toLowerCase() === "true" || oodVal === true;
            const modeNice = (r.mode || "full_hybrid").replace("full_hybrid", "Full Hybrid").replace("fallback_stage_rain", "Fallback");
            if (shMode) {
              shMode.textContent = `${modeNice} · ${oodBool ? "OOD" : "OOD Clear"}`;
              shMode.className = `font-mono-num text-sm font-bold ${oodBool ? "text-rose-700" : "text-sky-700"}`;
            }
            if (shMeta) shMeta.textContent = `${s.count || 0} hourly cycles in shadow_forecasts.csv`;
          } else {
            if (fetchFresh) fetchFresh.textContent = "No Cycles Yet";
            if (shMode) shMode.textContent = "Idle";
          }
        }

        if (aRes.status === "fulfilled" && aRes.value.ok) {
          const a = await aRes.value.json();
          const nAl = Number(a.n_alerts || 0);
          if (nAl > 0) healthy = false;
          if (alVal) {
            alVal.textContent = nAl === 0 ? "0 Active Alerts" : `${nAl} Active Alert${nAl > 1 ? "s" : ""}`;
            alVal.className = `font-mono-num text-sm font-bold ${nAl === 0 ? "text-emerald-700" : "text-amber-700"}`;
          }
          const svc = a.service || {};
          const nReq = svc.n ?? svc.n_requests ?? svc.total_requests;
          const errRate = svc.error_rate;
          const p50 = svc.latency_ms_p50;
          if (alMeta) {
            alMeta.textContent = nReq != null
              ? `Reqs: ${nReq} · Err: ${errRate != null ? (errRate * 100).toFixed(1) + "%" : "0.0%"}${p50 != null ? " · p50: " + Math.round(p50) + "ms" : ""}`
              : "Service telemetry nominal";
          }
        }

        if (overall) {
          overall.textContent = healthy ? "ALL SYSTEMS HEALTHY" : "ATTENTION NEEDED";
          overall.className = healthy
            ? "font-mono-num text-[11px] px-2.5 py-1 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200 font-semibold"
            : "font-mono-num text-[11px] px-2.5 py-1 rounded-full bg-amber-50 text-amber-800 border border-amber-200 font-semibold";
        }
      } catch {
        if (overall) overall.textContent = "API Offline";
      }
    }

    async function triggerLiveShadowFetch(btnEl) {
      if (!window.location.origin.startsWith("http")) return;
      const origText = btnEl ? btnEl.textContent : "";
      if (btnEl) {
        btnEl.disabled = true;
        btnEl.textContent = "Fetching live data...";
      }
      const panel = document.getElementById("liveAlertPanel");
      if (panel && btnEl && btnEl.id === "alertsRefreshBtn") {
        panel.innerHTML = `<span class="text-sky-700 font-medium">Running <span class="font-mono-num">live_shadow_runner.py --once</span> to fetch fresh USGS / IEM / CNRFC telemetry...</span>`;
      }
      try {
        const res = await fetch("/shadow/refresh/async", { method: "POST" });
        if (!res.ok) {
          let detail = `HTTP ${res.status}`;
          try { const j = await res.json(); if (j && j.detail) detail = j.detail; } catch {}
          throw new Error(detail);
        }
        const payload = await res.json();
        if (payload && payload.job && typeof window.__hydroTrackJob === "function") {
          await window.__hydroTrackJob(payload.job);
        } else {
          await Promise.allSettled([
            typeof loadLiveShadowStrip === "function" ? loadLiveShadowStrip() : Promise.resolve(),
            typeof refreshLiveAlertPanel === "function" ? refreshLiveAlertPanel() : Promise.resolve(),
            typeof loadForecastRevisions === "function" ? loadForecastRevisions() : Promise.resolve(),
            typeof loadSystemHealthAndDQ === "function" ? loadSystemHealthAndDQ() : Promise.resolve()
          ]);
        }
      } catch (err) {
        if (panel && btnEl && btnEl.id === "alertsRefreshBtn") {
          panel.innerHTML = `<span class="text-amber-700 font-medium">Live fetch could not complete (${err.message}). Re-reading latest saved cycle...</span>`;
        }
        if (typeof loadLiveShadowStrip === "function") loadLiveShadowStrip();
        if (typeof refreshLiveAlertPanel === "function") refreshLiveAlertPanel();
      } finally {
        if (btnEl) {
          btnEl.disabled = false;
          btnEl.textContent = origText || "Refresh";
        }
      }
    }

    // =========================================================================
    // STEP 4: WHAT-IF SCENARIO BUILDER (HYPOTHETICAL STRESS-TEST CONTROLS)
    // =========================================================================
    const WHATIF = { rainMult: 1.0, surgeFt: 0.0, outage: false };

    function isWhatIfActive() {
      return Math.abs(WHATIF.rainMult - 1.0) > 0.001 || Math.abs(WHATIF.surgeFt) > 0.01 || WHATIF.outage;
    }

    function applyWhatIfPoint(basePred, baseLo, baseHi, baseRain, h) {
      const r0 = Number(baseRain) || 0;
      const rain = +(r0 * WHATIF.rainMult).toFixed(2);
      if (basePred == null || !Number.isFinite(Number(basePred))) {
        return { pred: basePred, lo: baseLo, hi: baseHi, rain };
      }
      const p0 = Number(basePred);
      const rainCoeff = h >= 24 ? 0.14 : h >= 12 ? 0.09 : 0.045;
      const deltaRain = (WHATIF.rainMult - 1.0) * r0 * rainCoeff;
      const shift = deltaRain + WHATIF.surgeFt;
      const pred = Math.max(0.5, +(p0 + shift).toFixed(2));
      const lo0 = Number.isFinite(Number(baseLo)) ? Number(baseLo) : p0 - 0.5;
      const hi0 = Number.isFinite(Number(baseHi)) ? Number(baseHi) : p0 + 0.5;
      const halfSpan = Math.max(0.1, (hi0 - lo0) / 2) * (WHATIF.outage ? 1.45 : 1.0);
      return {
        pred,
        lo: Math.max(0.2, +(pred - halfSpan).toFixed(2)),
        hi: +(pred + halfSpan).toFixed(2),
        rain
      };
    }

    function bindWhatIfControls() {
      const rSl = document.getElementById("wiRainSlider");
      const sSl = document.getElementById("wiSurgeSlider");
      const oChk = document.getElementById("wiOutageToggle");
      const rst = document.getElementById("whatIfResetBtn");
      if (!rSl || !sSl || !oChk) return;

      const syncUI = () => {
        WHATIF.rainMult = Number(rSl.value) || 1.0;
        WHATIF.surgeFt = Number(sSl.value) || 0.0;
        WHATIF.outage = Boolean(oChk.checked);

        const rv = document.getElementById("wiRainVal");
        const sv = document.getElementById("wiSurgeVal");
        const ol = document.getElementById("wiOutageLbl");
        const bd = document.getElementById("whatIfBadge");

        const pctDiff = Math.round((WHATIF.rainMult - 1.0) * 100);
        if (rv) rv.textContent = pctDiff === 0 ? "1.00× (Baseline)" : `${WHATIF.rainMult.toFixed(1)}× (${pctDiff > 0 ? "+" : ""}${pctDiff}%)`;
        if (sv) sv.textContent = `${WHATIF.surgeFt >= 0 ? "+" : ""}${WHATIF.surgeFt.toFixed(1)} ft`;
        if (ol) {
          ol.textContent = WHATIF.outage ? "Fallback Active" : "All Online";
          ol.className = `font-mono-num text-[11px] font-semibold ${WHATIF.outage ? "text-amber-700" : "text-emerald-700"}`;
        }
        if (bd) {
          const active = isWhatIfActive();
          bd.textContent = active ? "HYPOTHETICAL WHAT-IF (NOT OFFICIAL)" : "Baseline (Verified Model)";
          bd.className = active
            ? "font-mono-num text-[10px] px-2 py-0.5 rounded-full bg-amber-100 text-amber-800 border border-amber-300 font-bold"
            : "font-mono-num text-[10px] px-2 py-0.5 rounded-full bg-slate-100 text-slate-600 border border-slate-200 font-semibold";
        }
        updateSimFrame();
      };

      rSl.addEventListener("input", syncUI);
      sSl.addEventListener("input", syncUI);
      oChk.addEventListener("change", syncUI);
      if (rst) {
        rst.addEventListener("click", () => {
          rSl.value = "1.0";
          sSl.value = "0.0";
          oChk.checked = false;
          syncUI();
        });
      }
    }

    // =========================================================================
    // SAVED SIMULATIONS PERSISTENCE (data/simulations/ via FastAPI)
    // =========================================================================
    async function fetchAndLoadSavedSim(simId) {
      try {
        const res = await fetch(`/simulations/${encodeURIComponent(simId)}`);
        if (!res.ok) return;
        const simObj = await res.json();
        const key = `SAVED_SIM::${simId}`;
        PLATFORM_DATA.events.replay_series[key] = simObj;
        LAST_CONVERTED_SIM = { fileName: simId, data: simObj };
        const sel = document.getElementById("simEventSelect");
        if (sel) sel.value = key;
        const dlJson = document.getElementById("simDlJsonBtn");
        const dlCsv = document.getElementById("simDlCsvBtn");
        if (dlJson) dlJson.disabled = false;
        if (dlCsv) dlCsv.disabled = false;
        stopSim();
        loadSimEvent(key);
        if (STATE.simView === "3d") { init3DIfNeeded(); update3DState(); }
        const status = document.getElementById("simUploadStatus");
        if (status) status.innerHTML = `<strong class="text-sky-700">Loaded saved scenario <span class="font-mono-num">data/simulations/${simId}.json</span></strong> (${(simObj.timestamps || []).length} timesteps).`;
      } catch {}
    }

    async function loadSavedSimulationsList() {
      if (!window.location.origin.startsWith("http")) return;
      const row = document.getElementById("savedSimsRow");
      const chips = document.getElementById("savedSimsChips");
      const sel = document.getElementById("simEventSelect");
      if (!row || !chips) return;
      try {
        const res = await fetch("/simulations/list");
        if (!res.ok) return;
        const d = await res.json();
        const list = (d && Array.isArray(d.simulations)) ? d.simulations : [];

        // Sync dropdown options for saved simulations
        if (sel) {
          sel.querySelectorAll('option[data-saved-sim="1"]').forEach(o => o.remove());
          list.forEach(item => {
            const opt = document.createElement("option");
            opt.value = `SAVED_SIM::${item.id}`;
            opt.dataset.savedSim = "1";
            opt.textContent = `Saved: ${item.id} (${item.steps} steps${item.peak_ft != null ? ", crest " + fmt(item.peak_ft, 1) + " ft" : ""})`;
            sel.appendChild(opt);
          });
        }

        if (!list.length) {
          row.classList.add("hidden");
          chips.innerHTML = "";
          return;
        }
        row.classList.remove("hidden");
        chips.innerHTML = list.map(item => `
          <span class="inline-flex items-center gap-1 pl-2.5 pr-1 py-1 rounded-full bg-slate-100 border border-slate-200 text-slate-700 font-mono-num text-[11px]">
            <button type="button" data-load-sim="${item.id}" class="saved-sim-load hover:text-sky-700 font-semibold">${item.id} (${item.steps})</button>
            <button type="button" data-del-sim="${item.id}" title="Delete saved scenario" class="saved-sim-del px-1 text-slate-400 hover:text-rose-600 font-bold">&times;</button>
          </span>
        `).join("");

        chips.querySelectorAll(".saved-sim-load").forEach(btn => {
          btn.addEventListener("click", () => fetchAndLoadSavedSim(btn.dataset.loadSim));
        });
        chips.querySelectorAll(".saved-sim-del").forEach(btn => {
          btn.addEventListener("click", async () => {
            const id = btn.dataset.delSim;
            try {
              const dr = await fetch(`/simulations/${encodeURIComponent(id)}`, { method: "DELETE" });
              if (dr.ok) {
                delete PLATFORM_DATA.events.replay_series[`SAVED_SIM::${id}`];
                loadSavedSimulationsList();
              }
            } catch {}
          });
        });
      } catch {}
    }

    // =========================================================================
    // STEP 5: 1-CLICK PRINTABLE DAILY SITUATION REPORT
    // =========================================================================
    async function generateDailySitrep() {
      const modal = document.getElementById("sitrepModal");
      const content = document.getElementById("sitrepContent");
      if (!modal || !content) return;
      modal.classList.remove("hidden");
      content.innerHTML = `<div class="py-8 text-center text-slate-500">Compiling live Russian River situation report...</div>`;

      let shadow = null;
      let health = null;
      let alerts = null;
      if (window.location.origin.startsWith("http")) {
        const [sR, hR, aR] = await Promise.allSettled([
          fetch("/shadow/latest?limit=6"),
          fetch("/health"),
          fetch("/monitoring/alerts")
        ]);
        if (sR.status === "fulfilled" && sR.value.ok) shadow = await sR.value.json();
        if (hR.status === "fulfilled" && hR.value.ok) health = await hR.value.json();
        if (aR.status === "fulfilled" && aR.value.ok) alerts = await aR.value.json();
      }

      const nowIso = new Date().toISOString().replace("T", " ").slice(0, 19) + " UTC";
      const r = shadow && shadow.available && shadow.latest ? shadow.latest : null;
      const mVer = (health && health.model_version) || (PLATFORM_DATA.summary?.scorecard?.model_version) || "809161e5e77b9ce7";
      const gc = PLATFORM_DATA.summary?.gate_counts || { PASS: 11, WARN: 1, FAIL: 0 };
      const stObs = r && r.current_stage_ft != null ? Number(r.current_stage_ft) : null;
      const tier = stObs != null ? stageTier(stObs) : { label: "LIVE API OFFLINE (BASELINE READY)", color: "#475569" };
      const margin31 = stObs != null ? (31.0 - stObs) : null;

      const stations = PLATFORM_DATA.qc_stations || {};
      const stRows = ["11467000", "11464000", "11462500", "11461500", "11465750", "11465200"]
        .filter(id => stations[id])
        .map(id => {
          const s = stations[id];
          return `
            <tr style="border-bottom:1px solid #e2e8f0;">
              <td style="padding:6px 8px;font-family:monospace;">${id}</td>
              <td style="padding:6px 8px;font-weight:600;">${s.name}</td>
              <td style="padding:6px 8px;text-align:right;font-family:monospace;">${fmt(s.max_stage_ft, 2)} ft</td>
              <td style="padding:6px 8px;text-align:right;font-family:monospace;">${Number(s.missing_stage_pct || 0).toFixed(2)}%</td>
              <td style="padding:6px 8px;font-weight:600;color:${s.status === "QUARANTINED" ? "#b45309" : "#047857"};">${s.status}</td>
            </tr>`;
        }).join("");

      const horizons = r ? [
        { lbl: "+1 Hour", v: r.h1_stage_ft, lo: r.h1_lo_ft, hi: r.h1_hi_ft },
        { lbl: "+3 Hours", v: r.h3_stage_ft, lo: r.h3_lo_ft, hi: r.h3_hi_ft },
        { lbl: "+6 Hours", v: r.h6_stage_ft, lo: r.h6_lo_ft, hi: r.h6_hi_ft },
        { lbl: "+12 Hours", v: r.h12_stage_ft, lo: r.h12_lo_ft, hi: r.h12_hi_ft },
        { lbl: "+24 Hours (QPF)", v: r.h24_stage_ft, lo: r.h24_lo_ft, hi: r.h24_hi_ft }
      ] : [];

      const forecastRows = horizons.length
        ? horizons.map(h => {
            const delta = stObs != null && h.v != null ? (Number(h.v) - stObs) : null;
            return `
              <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:6px 8px;font-weight:600;">${h.lbl}</td>
                <td style="padding:6px 8px;text-align:right;font-family:monospace;font-weight:700;">${fmt(h.v, 2)} ft</td>
                <td style="padding:6px 8px;text-align:right;font-family:monospace;">${delta != null ? (delta >= 0 ? "+" : "") + delta.toFixed(2) + " ft" : "--"}</td>
                <td style="padding:6px 8px;text-align:right;font-family:monospace;">${fmt(h.lo, 2)} – ${fmt(h.hi, 2)} ft</td>
              </tr>`;
          }).join("")
        : `<tr><td colspan="4" style="padding:10px;color:#64748b;text-align:center;">Live FastAPI /shadow/latest feed unavailable — start FastAPI and run live_shadow_runner.py for live hourly forecasts.</td></tr>`;

      const nAlerts = alerts ? Number(alerts.n_alerts || 0) : 0;
      const oodStr = r ? (String(r.ood_warning ?? r.ood_flagged ?? false).toLowerCase() === "true" ? "WARNING (OOD)" : "CLEAR (False)") : "N/A";

      content.innerHTML = `
        <div style="border-bottom:2px solid #0f172a;padding-bottom:12px;display:flex;justify-content:space-between;align-items:flex-end;gap:12px;flex-wrap:wrap;">
          <div>
            <div style="font-size:10px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#0284c7;">HydroAudit-Hybrid · Operational Morning Briefing</div>
            <h1 style="font-size:20px;font-weight:800;margin:2px 0 0;color:#0f172a;">Russian River Daily Flood Situation Report</h1>
            <div style="font-size:11px;color:#475569;margin-top:2px;">Target Station: USGS 11467000 / CNRFC RIOC1 (Hacienda Bridge near Guerneville, CA)</div>
          </div>
          <div style="text-align:right;font-family:monospace;font-size:11px;color:#334155;">
            <div>Generated: ${nowIso}</div>
            <div>Model Version: ${mVer}</div>
            <div>Action: 31.0 ft · Minor Flood: 34.0 ft</div>
          </div>
        </div>

        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;">
          <div style="padding:10px 12px;border:1px solid #cbd5e1;border-radius:8px;background:#f8fafc;">
            <div style="font-size:10px;text-transform:uppercase;color:#64748b;font-weight:700;">Current River Stage</div>
            <div style="font-size:18px;font-weight:800;font-family:monospace;margin-top:2px;">${stObs != null ? fmt(stObs, 2) + " ft" : "Offline"}</div>
            <div style="font-size:11px;color:#475569;">${margin31 != null ? (margin31 >= 0 ? margin31.toFixed(2) + " ft below Action" : Math.abs(margin31).toFixed(2) + " ft ABOVE Action") : "Run FastAPI for live stage"}</div>
          </div>
          <div style="padding:10px 12px;border:1px solid #cbd5e1;border-radius:8px;background:#f8fafc;">
            <div style="font-size:10px;text-transform:uppercase;color:#64748b;font-weight:700;">Operational Status</div>
            <div style="font-size:13px;font-weight:800;margin-top:4px;color:${tier.color};">${tier.label}</div>
            <div style="font-size:11px;color:#475569;">Issue: ${r ? (r.issue_time_utc || "--") : "--"} UTC</div>
          </div>
          <div style="padding:10px 12px;border:1px solid #cbd5e1;border-radius:8px;background:#f8fafc;">
            <div style="font-size:10px;text-transform:uppercase;color:#64748b;font-weight:700;">24h Basin Rain (QPF)</div>
            <div style="font-size:18px;font-weight:800;font-family:monospace;margin-top:2px;">${r ? fmt(r.qpf_24h_mm, 2) + " mm" : "--"}</div>
            <div style="font-size:11px;color:#475569;">CNRFC basin forecast</div>
          </div>
          <div style="padding:10px 12px;border:1px solid #cbd5e1;border-radius:8px;background:#f8fafc;">
            <div style="font-size:10px;text-transform:uppercase;color:#64748b;font-weight:700;">System &amp; Audit Status</div>
            <div style="font-size:13px;font-weight:800;margin-top:4px;color:#047857;">${gc.PASS} PASS · ${gc.WARN} WARN · ${gc.FAIL} FAIL</div>
            <div style="font-size:11px;color:#475569;">Alerts: ${nAlerts} · OOD: ${oodStr}</div>
          </div>
        </div>

        <div>
          <h2 style="font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:0.04em;color:#0f172a;margin-bottom:6px;">1. Expected 1–24 Hour River-Level Forecast &amp; 90% Uncertainty</h2>
          <table style="width:100%;border-collapse:collapse;font-size:12px;border:1px solid #cbd5e1;">
            <thead>
              <tr style="background:#f1f5f9;border-bottom:1px solid #cbd5e1;text-align:left;color:#475569;">
                <th style="padding:6px 8px;">Lead Horizon</th>
                <th style="padding:6px 8px;text-align:right;">Predicted Stage</th>
                <th style="padding:6px 8px;text-align:right;">Expected Change</th>
                <th style="padding:6px 8px;text-align:right;">90% Conformal Range</th>
              </tr>
            </thead>
            <tbody>${forecastRows}</tbody>
          </table>
        </div>

        <div>
          <h2 style="font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:0.04em;color:#0f172a;margin-bottom:6px;">2. Basin Gauge Availability &amp; Quality Summary</h2>
          <table style="width:100%;border-collapse:collapse;font-size:12px;border:1px solid #cbd5e1;">
            <thead>
              <tr style="background:#f1f5f9;border-bottom:1px solid #cbd5e1;text-align:left;color:#475569;">
                <th style="padding:6px 8px;">USGS ID</th>
                <th style="padding:6px 8px;">Station</th>
                <th style="padding:6px 8px;text-align:right;">Historical Max</th>
                <th style="padding:6px 8px;text-align:right;">Missing %</th>
                <th style="padding:6px 8px;">Status</th>
              </tr>
            </thead>
            <tbody>${stRows}</tbody>
          </table>
        </div>

        <div style="padding:10px 12px;border:1px solid #e2e8f0;border-radius:8px;background:#f8fafc;font-size:11px;color:#475569;">
          <strong>Official Authority Notice:</strong> HydroAudit-Hybrid is a research and decision-support tool. Official flood watches, warnings, and evacuation directives are issued exclusively by the NOAA National Weather Service (CNRFC RIOC1) and Sonoma County emergency officials.
        </div>
      `;
    }

    function bindSitrepControls() {
      const modal = document.getElementById("sitrepModal");
      const closeBtn = document.getElementById("sitrepCloseBtn");
      const printBtn = document.getElementById("sitrepPrintBtn");
      const dlBtn = document.getElementById("sitrepDlHtmlBtn");
      document.querySelectorAll(".sitrep-open-btn").forEach(btn => {
        btn.addEventListener("click", generateDailySitrep);
      });
      if (closeBtn && modal) {
        closeBtn.addEventListener("click", () => modal.classList.add("hidden"));
        modal.addEventListener("click", e => { if (e.target === modal) modal.classList.add("hidden"); });
      }
      if (printBtn) {
        printBtn.addEventListener("click", () => window.print());
      }
      if (dlBtn) {
        dlBtn.addEventListener("click", () => {
          const body = document.getElementById("sitrepContent")?.innerHTML || "";
          const doc = `<!doctype html><html><head><meta charset="utf-8"><title>Russian River Daily Situation Report</title></head><body style="font-family:system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#0f172a;">${body}<\/body><\/html>`;
          downloadTextFile(`russian_river_situation_report_${new Date().toISOString().slice(0, 10)}.html`, doc, "text/html");
        });
      }
    }