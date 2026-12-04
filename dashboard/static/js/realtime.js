/* HydroAudit-Hybrid Real-Time SSE, Async Progress Bar & Flood Threshold Alerts (Step 5 Modular) */
(function initHydroRealtime() {
  const badge = document.getElementById("sseStatusBadge");
  const dot = document.getElementById("sseStatusDot");
  const txt = document.getElementById("sseStatusText");
  const jobBar = document.getElementById("asyncJobBar");
  const jobStage = document.getElementById("asyncJobStage");
  const jobPct = document.getElementById("asyncJobPct");
  const jobFill = document.getElementById("asyncJobFill");
  const jobMsg = document.getElementById("asyncJobMsg");
  const toast = document.getElementById("floodAlertToast");
  const toastTitle = document.getElementById("floodAlertTitle");
  const toastBody = document.getElementById("floodAlertBody");
  const toastClose = document.getElementById("floodAlertClose");
  const notifyBtn = document.getElementById("enableNotifyBtn");
  const notifyText = document.getElementById("notifyBtnText");

  let hideBarTimer = null;
  let es = null;

  function setSseState(state) {
    if (!dot || !txt || !badge) return;
    if (state === "connected") {
      dot.className = "w-2 h-2 rounded-full bg-emerald-500 animate-pulse";
      txt.textContent = "Live SSE";
      badge.className = "inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-700 font-semibold";
    } else if (state === "offline") {
      dot.className = "w-2 h-2 rounded-full bg-slate-400";
      txt.textContent = "Offline";
      badge.className = "inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-100 border border-slate-300 text-slate-600 font-semibold";
    } else {
      dot.className = "w-2 h-2 rounded-full bg-amber-400";
      txt.textContent = "Reconnecting";
      badge.className = "inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-amber-50 border border-amber-200 text-amber-700 font-semibold";
    }
  }

  function renderJobProgress(job) {
    if (!job || !jobBar) return;
    if (hideBarTimer) { clearTimeout(hideBarTimer); hideBarTimer = null; }
    jobBar.classList.remove("hidden");
    const pct = Math.max(0, Math.min(100, Number(job.progress_pct || 0)));
    jobStage.textContent = job.stage_label || job.status || "Running";
    jobPct.textContent = `${pct}%`;
    jobFill.style.width = `${pct}%`;
    if (job.status === "failed") {
      jobFill.className = "h-full bg-rose-500 transition-all duration-300";
      jobMsg.textContent = job.error || "Background refresh failed.";
      hideBarTimer = setTimeout(() => jobBar.classList.add("hidden"), 7000);
    } else if (job.status === "completed") {
      jobFill.className = "h-full bg-emerald-400 transition-all duration-300";
      jobMsg.textContent = job.message || "Forecast updated across all open tabs.";
      hideBarTimer = setTimeout(() => jobBar.classList.add("hidden"), 4500);
    } else {
      jobFill.className = "h-full bg-gradient-to-r from-sky-400 to-emerald-400 transition-all duration-300";
      jobMsg.textContent = job.message || "Processing live telemetry...";
    }
  }

  function refreshAllLivePanels() {
    return Promise.allSettled([
      typeof loadLiveShadowStrip === "function" ? loadLiveShadowStrip() : Promise.resolve(),
      typeof refreshLiveAlertPanel === "function" ? refreshLiveAlertPanel() : Promise.resolve(),
      typeof loadForecastRevisions === "function" ? loadForecastRevisions() : Promise.resolve(),
      typeof loadSystemHealthAndDQ === "function" ? loadSystemHealthAndDQ() : Promise.resolve()
    ]);
  }

  function showThresholdAlert(alert) {
    if (!alert || !toast) return;
    const isMinor = alert.severity === "MINOR_FLOOD";
    toast.className = isMinor
      ? "fixed top-16 right-4 z-50 max-w-sm rounded-xl shadow-2xl border border-rose-400 bg-rose-50 text-rose-900 p-4 text-xs"
      : "fixed top-16 right-4 z-50 max-w-sm rounded-xl shadow-2xl border border-amber-400 bg-amber-50 text-amber-900 p-4 text-xs";
    toastTitle.textContent = (isMinor ? "MINOR FLOOD ALERT (>=34.0 ft)" : "ACTION STAGE ALERT (>=31.0 ft)") + (alert.demo ? " [Demo]" : "");
    toastBody.textContent = alert.message || `RIOC1 stage reached ${alert.stage_ft} ft.`;
    toast.classList.remove("hidden");
    if ("Notification" in window && Notification.permission === "granted") {
      try { new Notification(toastTitle.textContent, { body: toastBody.textContent }); } catch {}
    }
  }

  if (toastClose) toastClose.addEventListener("click", () => toast.classList.add("hidden"));

  if (notifyBtn) {
    const updateNotifyLabel = () => {
      if (!("Notification" in window)) { notifyText.textContent = "No Push"; return; }
      notifyText.textContent = Notification.permission === "granted" ? "Alerts On" : "Alerts";
    };
    updateNotifyLabel();
    notifyBtn.addEventListener("click", async () => {
      if (!("Notification" in window)) return;
      if (Notification.permission !== "granted") {
        await Notification.requestPermission();
      }
      updateNotifyLabel();
    });
  }

  window.__hydroTrackJob = async function(initialJob) {
    renderJobProgress(initialJob);
    if (!initialJob || !initialJob.job_id) return;
    for (let i = 0; i < 90; i++) {
      await new Promise(r => setTimeout(r, 1200));
      try {
        const j = await window.HydroApi.getJob(initialJob.job_id);
        renderJobProgress(j);
        if (j.status === "completed") {
          await refreshAllLivePanels();
          return;
        }
        if (j.status === "failed") {
          throw new Error(j.error || "Background refresh failed");
        }
      } catch (e) {
        if (e && e.message && e.message.includes("failed")) throw e;
        break;
      }
    }
  };

  function connectSse() {
    if (!window.location.protocol.startsWith("http") || typeof EventSource === "undefined") {
      if (txt) txt.textContent = "Static File";
      return;
    }
    if (!navigator.onLine) {
      setSseState("offline");
      return;
    }
    if (es) { try { es.close(); } catch {} es = null; }
    es = new EventSource("/stream/events");
    es.addEventListener("connected", () => setSseState("connected"));
    es.addEventListener("job_progress", (ev) => {
      try { renderJobProgress(JSON.parse(ev.data)); } catch {}
    });
    es.addEventListener("forecast_update", () => {
      refreshAllLivePanels();
    });
    es.addEventListener("threshold_alert", (ev) => {
      try { showThresholdAlert(JSON.parse(ev.data)); } catch {}
    });
    es.onerror = () => {
      if (!navigator.onLine) {
        try { es.close(); } catch {}
        es = null;
        setSseState("offline");
      } else {
        setSseState("reconnecting");
      }
    };
  }

  window.addEventListener("offline", () => {
    if (es) { try { es.close(); } catch {} es = null; }
    setSseState("offline");
  });
  window.addEventListener("online", () => {
    connectSse();
    refreshAllLivePanels();
  });

  connectSse();
})();
