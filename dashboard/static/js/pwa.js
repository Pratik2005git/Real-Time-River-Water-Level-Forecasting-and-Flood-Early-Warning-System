(function initHydroPwaStep4() {
      const installBtn = document.getElementById("pwaInstallBtn");
      const offlineBanner = document.getElementById("offlineStormBanner");
      let deferredPrompt = null;

      function syncOnlineBanner() {
        if (!offlineBanner) return;
        if (navigator.onLine) {
          offlineBanner.classList.add("hidden");
        } else {
          offlineBanner.classList.remove("hidden");
        }
      }

      window.addEventListener("online", syncOnlineBanner);
      window.addEventListener("offline", syncOnlineBanner);
      syncOnlineBanner();

      window.addEventListener("beforeinstallprompt", (e) => {
        e.preventDefault();
        deferredPrompt = e;
        if (installBtn) installBtn.classList.remove("hidden");
      });

      window.addEventListener("appinstalled", () => {
        deferredPrompt = null;
        if (installBtn) installBtn.classList.add("hidden");
      });

      if (installBtn) {
        installBtn.addEventListener("click", async () => {
          if (!deferredPrompt) return;
          deferredPrompt.prompt();
          try { await deferredPrompt.userChoice; } catch {}
          deferredPrompt = null;
          installBtn.classList.add("hidden");
        });
      }

      if ("serviceWorker" in navigator && window.location.protocol.startsWith("http")) {
        window.addEventListener("load", () => {
          navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(() => {});
        });
      }
    })();
