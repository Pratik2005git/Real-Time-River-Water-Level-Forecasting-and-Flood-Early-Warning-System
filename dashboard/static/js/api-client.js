/* HydroAudit-Hybrid Modular API Client (Step 5) */
(function initHydroApiClient(global) {
  async function requestJson(url, options = {}) {
    const res = await fetch(url, options);
    let data = null;
    try { data = await res.json(); } catch {}
    if (!res.ok) {
      const msg = (data && data.detail) ? data.detail : `HTTP ${res.status}`;
      const err = new Error(msg);
      err.status = res.status;
      err.requestId = res.headers.get("X-Request-ID") || (data && data.request_id) || null;
      throw err;
    }
    return data;
  }

  global.HydroApi = {
    getHealth: () => requestJson("/health"),
    getDbStats: () => requestJson("/db/stats"),
    getAuditStatus: () => requestJson("/audit/status"),
    getMonitoringAlerts: () => requestJson("/monitoring/alerts"),
    getShadowLatest: (limit = 24) => requestJson(`/shadow/latest?limit=${encodeURIComponent(limit)}`),
    triggerShadowRefreshAsync: (limit = 24) => requestJson(`/shadow/refresh/async?limit=${encodeURIComponent(limit)}`, { method: "POST" }),
    getJob: (jobId) => requestJson(`/jobs/${encodeURIComponent(jobId)}`),
    listJobs: (limit = 20) => requestJson(`/jobs?limit=${encodeURIComponent(limit)}`),
    listSimulations: () => requestJson("/simulations/list"),
    getSimulation: (simId) => requestJson(`/simulations/${encodeURIComponent(simId)}`),
    saveSimulation: (name, data) => requestJson("/simulations/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, data }),
    }),
    deleteSimulation: (simId) => requestJson(`/simulations/${encodeURIComponent(simId)}`, { method: "DELETE" }),
    triggerTestAlert: (stageFt = 34.8, driver = "+12h 90% Upper (Demo)") => requestJson("/alerts/test", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stage_ft: stageFt, driver }),
    }),
  };
})(window);
