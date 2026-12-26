(function () {
  "use strict";

  const THEME_KEY = "traffic_guard_theme";
  let typeChart = null;
  let trendChart = null;
  let pollTimer = null;
  let evidenceModal = null;

  function $(id) {
    return document.getElementById(id);
  }

  function escapeHtml(text) {
    return String(text ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function violationBadge(type) {
    if (type === "Helmet Violation") return '<span class="badge text-bg-warning">Helmet Violation</span>';
    if (type === "Triple Riding") return '<span class="badge text-bg-info">Triple Riding</span>';
    if (type === "Red Light Violation") return '<span class="badge text-bg-danger">Red Light Violation</span>';
    return `<span class="badge text-bg-secondary">${escapeHtml(type)}</span>`;
  }

  /* ================= THEME SWITCHING ================= */
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(THEME_KEY, theme);
    const isDark = theme === "dark";
    $("themeIcon").className = isDark ? "bi bi-sun-fill" : "bi bi-moon-stars-fill";
    $("themeLabel").textContent = isDark ? "Light Mode" : "Dark Mode";
    updateChartTheme();
  }

  function updateChartTheme() {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const textColor = isDark ? "#cbd5e1" : "#334155";
    const gridColor = isDark ? "rgba(148,163,184,0.12)" : "rgba(15,23,42,0.08)";

    [typeChart, trendChart].forEach((ch) => {
      if (!ch) return;
      if (ch.options.plugins?.legend?.labels) {
        ch.options.plugins.legend.labels.color = textColor;
      }
      if (ch.options.scales) {
        Object.values(ch.options.scales).forEach((axis) => {
          if (axis.ticks) axis.ticks.color = textColor;
          if (axis.grid) axis.grid.color = gridColor;
        });
      }
      ch.update();
    });
  }

  /* ================= NAVIGATION ================= */
  function switchSection(sectionId) {
    document.querySelectorAll(".page-section").forEach((sec) => {
      sec.classList.toggle("d-none", sec.id !== sectionId);
    });
    document.querySelectorAll(".sidebar-nav .nav-item, .mobile-bottom-nav .mobile-tab-btn").forEach((link) => {
      link.classList.toggle("active", link.getAttribute("data-target") === sectionId);
    });
    $("sidebar").classList.remove("is-open");
  }

  /* ================= MODEL STATUS ================= */
  async function loadModelStatus() {
    try {
      const res = await fetch("/api/model-status");
      const data = await res.json();
      const det = data.detector || {};
      const ocr = data.ocr || {};

      const dot = $("yoloStatusDot");
      const txt = $("yoloStatusText");
      if (det.yolo_ready) {
        dot.className = "status-dot ready";
        txt.textContent = "YOLO AI Ready";
      } else {
        dot.className = "status-dot error";
        txt.textContent = "YOLO Unavailable";
      }

      $("helmetAvailHint").textContent = det.helmet_model_loaded
        ? "(Active)"
        : "(Requires helmet_yolov8.pt)";

      const warnings = [];
      if (!det.yolo_ready) warnings.push(`<strong>YOLO Detector:</strong> ${escapeHtml(det.yolo_error || "Not loaded")}`);
      if (!det.helmet_model_loaded) warnings.push(`<strong>Helmet Detection:</strong> ${escapeHtml(det.helmet_instructions)}`);
      if (!ocr.easyocr_ready) warnings.push("<strong>OCR:</strong> EasyOCR is not installed/ready; plates will record as UNREADABLE until EasyOCR is installed.");

      const banner = $("modelWarningBanner");
      if (warnings.length) {
        banner.innerHTML = warnings.join("<br />");
        banner.classList.remove("d-none");
      } else {
        banner.classList.add("d-none");
      }

      $("modelStatusDetails").innerHTML = `
        <div class="col-md-4">
          <div class="p-3 rounded border" style="border-color: var(--border-color) !important;">
            <h3 class="h6 fw-bold">YOLOv8 Vehicle &amp; Signal</h3>
            <p class="small mb-1">Status: <strong>${det.yolo_ready ? "Loaded ✅" : "Unavailable ❌"}</strong></p>
            <p class="small text-muted-custom mb-0">${escapeHtml(det.yolo_error || det.yolo_source)}</p>
          </div>
        </div>
        <div class="col-md-4">
          <div class="p-3 rounded border" style="border-color: var(--border-color) !important;">
            <h3 class="h6 fw-bold">Helmet Classifier</h3>
            <p class="small mb-1">Status: <strong>${det.helmet_model_loaded ? "Loaded ✅" : "Not Configured ⚠️"}</strong></p>
            <p class="small text-muted-custom mb-0">${escapeHtml(det.helmet_instructions)}</p>
          </div>
        </div>
        <div class="col-md-4">
          <div class="p-3 rounded border" style="border-color: var(--border-color) !important;">
            <h3 class="h6 fw-bold">EasyOCR Plate Recognition</h3>
            <p class="small mb-1">Status: <strong>${ocr.easyocr_ready ? "Ready ✅" : "Unavailable ⚠️"}</strong></p>
            <p class="small text-muted-custom mb-0">${escapeHtml(ocr.easyocr_error || (ocr.plate_model_loaded ? "Using license_plate.pt + EasyOCR" : "Using OpenCV contour plate finder + EasyOCR"))}</p>
          </div>
        </div>
      `;
    } catch (err) {
      console.error("Model status error:", err);
    }
  }

  /* ================= DASHBOARD & CHARTS ================= */
  async function refreshDashboard() {
    const res = await fetch("/api/dashboard");
    const data = await res.json();
    if (!data.ok) return;

    const s = data.stats;
    $("kpiTotalVehicles").textContent = s.total_vehicles_detected ?? 0;
    $("kpiTotalViolations").textContent = s.total_violations_detected ?? 0;
    $("kpiHelmet").textContent = s.helmet_violations ?? 0;
    $("kpiTriple").textContent = s.triple_riding_violations ?? 0;
    $("kpiRedLight").textContent = s.red_light_violations ?? 0;

    renderCharts(s);
    renderRecentTable(data.recent_violations || []);
  }

  function renderCharts(stats) {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const textColor = isDark ? "#cbd5e1" : "#334155";
    const gridColor = isDark ? "rgba(148,163,184,0.12)" : "rgba(15,23,42,0.08)";

    const typeData = [
      stats.helmet_violations || 0,
      stats.triple_riding_violations || 0,
      stats.red_light_violations || 0,
    ];

    if (typeChart) typeChart.destroy();
    typeChart = new Chart($("typeBreakdownChart"), {
      type: "doughnut",
      data: {
        labels: ["Helmet Violation", "Triple Riding", "Red Light Violation"],
        datasets: [
          {
            data: typeData,
            backgroundColor: ["#f59e0b", "#0ea5e9", "#ef4444"],
            borderWidth: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom", labels: { color: textColor } } },
      },
    });

    const trend = stats.daily_trend || [];
    if (trendChart) trendChart.destroy();
    trendChart = new Chart($("dailyTrendChart"), {
      type: "line",
      data: {
        labels: trend.length ? trend.map((d) => d.date) : ["Today"],
        datasets: [
          {
            label: "Violations Detected",
            data: trend.length ? trend.map((d) => d.count) : [0],
            borderColor: "#3b82f6",
            backgroundColor: "rgba(59, 130, 246, 0.18)",
            fill: true,
            tension: 0.35,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: textColor } } },
        scales: {
          x: { ticks: { color: textColor }, grid: { color: gridColor } },
          y: { beginAtZero: true, ticks: { precision: 0, color: textColor }, grid: { color: gridColor } },
        },
      },
    });
  }

  function openEvidenceModal(row) {
    $("evidenceModalTitle").textContent = `Violation #${row.violation_id} — ${row.violation_type}`;
    $("evidenceModalImg").src = `/evidence/${encodeURIComponent(row.evidence_image)}`;
    $("evidenceModalMeta").textContent = `Plate: ${row.vehicle_number} • Date: ${row.date} ${row.time} • Confidence: ${(Number(row.detection_confidence) * 100).toFixed(1)}%`;
    evidenceModal.show();
  }

  function renderRecentTable(rows) {
    const tbody = $("recentViolationsBody");
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="text-center py-4 text-muted-custom">No violations recorded yet. Upload a traffic video to begin analysis.</td></tr>';
      return;
    }

    tbody.innerHTML = rows
      .map(
        (r) => `
      <tr>
        <td>#${r.violation_id}</td>
        <td><span class="badge text-bg-dark border">${escapeHtml(r.vehicle_number)}</span></td>
        <td>${violationBadge(r.violation_type)}</td>
        <td>${escapeHtml(r.date)} <small class="text-muted-custom">${escapeHtml(r.time)}</small></td>
        <td>${(Number(r.detection_confidence) * 100).toFixed(1)}%</td>
        <td>
          <img class="evidence-thumb" src="/evidence/${encodeURIComponent(r.evidence_image)}" alt="Evidence" data-ev-idx="${r.violation_id}" />
        </td>
      </tr>`
      )
      .join("");

    tbody.querySelectorAll("[data-ev-idx]").forEach((img, idx) => {
      img.addEventListener("click", () => openEvidenceModal(rows[idx]));
    });
  }

  /* ================= VIOLATION HISTORY ================= */
  function getHistoryFilterParams() {
    const params = new URLSearchParams();
    const search = $("filterSearchInput").value.trim();
    const type = $("filterTypeSelect").value;
    const date = $("filterDateInput").value;
    if (search) params.set("search", search);
    if (type && type !== "all") params.set("type", type);
    if (date) params.set("date", date);
    return params;
  }

  async function refreshHistory() {
    const params = getHistoryFilterParams();
    const q = params.toString();
    $("exportCsvFilteredBtn").href = `/api/reports/csv${q ? `?${q}` : ""}`;
    $("exportJsonFilteredBtn").href = `/api/reports/json${q ? `?${q}` : ""}`;

    const res = await fetch(`/api/violations?${q}`);
    const data = await res.json();
    const rows = data.violations || [];
    const tbody = $("historyTableBody");

    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="8" class="text-center py-4 text-muted-custom">No matching violation records found.</td></tr>';
      return;
    }

    tbody.innerHTML = rows
      .map(
        (r) => `
      <tr>
        <td>#${r.violation_id}</td>
        <td><span class="badge text-bg-dark border">${escapeHtml(r.vehicle_number)}</span></td>
        <td>${violationBadge(r.violation_type)}</td>
        <td>${escapeHtml(r.date)}</td>
        <td>${escapeHtml(r.time)}</td>
        <td>${(Number(r.detection_confidence) * 100).toFixed(1)}%</td>
        <td><img class="evidence-thumb" src="/evidence/${encodeURIComponent(r.evidence_image)}" alt="Evidence" data-hist-ev="${r.violation_id}" /></td>
        <td><button type="button" class="btn btn-sm btn-outline-danger" data-del-id="${r.violation_id}"><i class="bi bi-trash"></i></button></td>
      </tr>`
      )
      .join("");

    tbody.querySelectorAll("[data-hist-ev]").forEach((img, idx) => {
      img.addEventListener("click", () => openEvidenceModal(rows[idx]));
    });
    tbody.querySelectorAll("[data-del-id]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.getAttribute("data-del-id");
        await fetch(`/api/violations/${id}`, { method: "DELETE" });
        refreshHistory();
        refreshDashboard();
      });
    });
  }

  /* ================= VIDEO DETECTION & LIVE CAMERA ================= */
  async function pollJob(jobId) {
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(async () => {
      try {
        const res = await fetch(`/api/jobs/${jobId}`);
        const data = await res.json();
        if (!data.ok) return;

        const job = data.job;
        $("jobProgressBar").style.width = `${job.progress}%`;
        $("jobPercentLabel").textContent = `${job.progress}%`;
        $("jobStatusLabel").textContent = job.status === "completed" ? "Completed ✅" : `Processing frame ${job.frames_processed}…`;
        $("jobVehiclesCount").textContent = job.total_vehicles_detected;
        $("jobViolationsCount").textContent = job.total_violations_detected;

        if (job.preview_image_url && job.status === "processing") {
          $("stagePlaceholder").classList.add("d-none");
          $("annotatedVideoPlayer").classList.add("d-none");
          const img = $("liveStreamPreview");
          img.src = `${job.preview_image_url}?t=${Date.now()}`;
          img.classList.remove("d-none");
        }

        const list = job.recent_violations || [];
        if (list.length) {
          $("liveRunViolations").innerHTML = list
            .map(
              (v) => `
            <div class="col-md-6">
              <div class="p-2 rounded border d-flex align-items-center gap-2" style="border-color: var(--border-color) !important;">
                <img src="/evidence/${encodeURIComponent(v.evidence_image)}" class="evidence-thumb" alt="Violation" />
                <div class="small">
                  <div>${violationBadge(v.violation_type)}</div>
                  <div>Plate: <strong>${escapeHtml(v.vehicle_number)}</strong> • ${(v.detection_confidence * 100).toFixed(0)}%</div>
                </div>
              </div>
            </div>`
            )
            .join("");
        }

        if (job.status === "completed" || job.status === "failed") {
          clearInterval(pollTimer);
          pollTimer = null;
          $("startDetectionBtn").disabled = false;

          if (job.status === "failed") {
            $("jobStatusLabel").textContent = `Error: ${job.error}`;
            return;
          }

          if (job.annotated_video_url) {
            const dl = $("downloadAnnotatedBtn");
            dl.href = job.annotated_video_url;
            dl.classList.remove("d-none");
            const player = $("annotatedVideoPlayer");
            player.src = job.annotated_video_url;
            player.classList.remove("d-none");
            $("liveStreamPreview").classList.add("d-none");
          }

          refreshDashboard();
          refreshHistory();
        }
      } catch (err) {
        console.error("Polling error:", err);
      }
    }, 800);
  }

  function bindEvents() {
    $("themeToggleBtn").addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme");
      applyTheme(current === "dark" ? "light" : "dark");
    });

    $("openSidebarBtn").addEventListener("click", () => $("sidebar").classList.add("is-open"));
    $("closeSidebarBtn").addEventListener("click", () => $("sidebar").classList.remove("is-open"));

    document.querySelectorAll(".sidebar-nav .nav-item, .mobile-bottom-nav .mobile-tab-btn").forEach((link) => {
      link.addEventListener("click", (e) => {
        e.preventDefault();
        switchSection(link.getAttribute("data-target"));
      });
    });

    $("viewAllHistoryBtn").addEventListener("click", () => switchSection("section-history"));

    $("stopLineRange").addEventListener("input", (e) => {
      $("stopLineValueLabel").textContent = `${e.target.value}%`;
    });

    $("videoUploadForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const file = $("videoFileInput").files[0];
      if (!file) return;

      const fd = new FormData();
      fd.append("video", file);
      fd.append("stop_line_y_pct", String(Number($("stopLineRange").value) / 100));
      fd.append("enable_helmet", String($("chkHelmet").checked));
      fd.append("enable_triple", String($("chkTriple").checked));
      fd.append("enable_red_light", String($("chkRedLight").checked));

      $("startDetectionBtn").disabled = true;
      $("jobProgressCard").classList.remove("d-none");
      $("downloadAnnotatedBtn").classList.add("d-none");
      $("jobStatusLabel").textContent = "Uploading video…";
      $("jobProgressBar").style.width = "5%";

      const res = await fetch("/api/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        $("startDetectionBtn").disabled = false;
        $("jobStatusLabel").textContent = data.error || "Upload failed.";
        return;
      }
      pollJob(data.job_id);
    });

    $("startCameraBtn").addEventListener("click", async () => {
      const res = await fetch("/api/camera/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source: $("cameraSourceInput").value.trim() || "0",
          stop_line_y_pct: Number($("stopLineRange").value) / 100,
          enable_helmet: $("chkHelmet").checked,
          enable_triple: $("chkTriple").checked,
          enable_red_light: $("chkRedLight").checked,
        }),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        alert(data.error || "Could not start live camera.");
        return;
      }
      $("stagePlaceholder").classList.add("d-none");
      $("annotatedVideoPlayer").classList.add("d-none");
      const img = $("liveStreamPreview");
      img.src = `/api/camera/feed?t=${Date.now()}`;
      img.classList.remove("d-none");
      $("startCameraBtn").classList.add("d-none");
      $("stopCameraBtn").classList.remove("d-none");
    });

    $("stopCameraBtn").addEventListener("click", async () => {
      await fetch("/api/camera/stop", { method: "POST" });
      $("liveStreamPreview").src = "";
      $("startCameraBtn").classList.remove("d-none");
      $("stopCameraBtn").classList.add("d-none");
      refreshDashboard();
      refreshHistory();
    });

    ["filterSearchInput", "filterTypeSelect", "filterDateInput"].forEach((id) => {
      $(id).addEventListener("input", refreshHistory);
    });

    $("clearHistoryBtn").addEventListener("click", async () => {
      if (!confirm("Delete all violation records from the database?")) return;
      await fetch("/api/violations/clear", { method: "POST" });
      refreshHistory();
      refreshDashboard();
    });

    const phoneBtn = $("phoneModeBtn");
    if (phoneBtn) {
      phoneBtn.addEventListener("click", async () => {
        try {
          const res = await fetch("/api/server-info");
          const info = await res.json();
          if (info.lan_url) $("phoneLanUrlInput").value = info.lan_url;
        } catch (err) {
          console.error(err);
        }
        new bootstrap.Modal($("phoneModeModal")).show();
      });
    }

    const copyPhoneBtn = $("copyPhoneUrlBtn");
    if (copyPhoneBtn) {
      copyPhoneBtn.addEventListener("click", () => {
        const val = $("phoneLanUrlInput").value;
        navigator.clipboard?.writeText(val);
        copyPhoneBtn.textContent = "Copied!";
        setTimeout(() => { copyPhoneBtn.textContent = "Copy"; }, 1800);
      });
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    evidenceModal = new bootstrap.Modal($("evidenceModal"));
    const savedTheme = localStorage.getItem(THEME_KEY) || "dark";
    applyTheme(savedTheme);
    bindEvents();
    loadModelStatus();
    refreshDashboard();
    refreshHistory();
  });
})();
