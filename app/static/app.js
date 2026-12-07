const CLASS_COLORS = {
  Biscuits: "#eb8228",
  Cereal: "#eab308",
  Juice: "#22c55e",
  Soap: "#38bdf8",
  Noodles: "#ef4444",
  Tea: "#a855f7",
  gap: "#f43f5e",
};

const state = {
  bays: [],
  currentBay: null,
  currentImage: null,
  restockTasks: [],
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Request failed");
  }
  return res.json();
}

// --- Tabs ---
function initTabs() {
  $$(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      $$(".tab").forEach((t) => {
        const active = t === btn;
        t.classList.toggle("is-active", active);
        t.setAttribute("aria-selected", String(active));
      });
      $$(".tab-panel").forEach((panel) => {
        const show = panel.id === `tab-${target}`;
        panel.classList.toggle("is-active", show);
        panel.hidden = !show;
      });
      if (target === "restock") loadRestockQueue();
      if (target === "history") loadHistory();
    });
  });
}

// --- Overview & Dashboard ---
async function loadHealthAndDashboard() {
  try {
    const [health, dash] = await Promise.all([api("/api/health"), api("/api/dashboard")]);
    const badge = $("#dataset-badge");
    if (health.dataset_ready) {
      badge.textContent = `Dataset: ${health.image_count} bays ready`;
      badge.className = "badge badge-restocked";
    } else {
      badge.textContent = "Dataset not generated";
      badge.className = "badge badge-pending";
    }

    const { stats } = dash;
    $("#kpi-pending").textContent = stats.pending_tasks;
    $("#kpi-restocked").textContent = stats.restocked_tasks;
    $("#kpi-speed").textContent = stats.latest_run
      ? `${stats.latest_run.avg_ms_per_photo} ms`
      : "—";

    renderProductBars(stats.gaps_by_product || []);
  } catch (err) {
    $("#dataset-badge").textContent = "API Error";
  }
}

function renderProductBars(items) {
  const container = $("#product-bars");
  if (!items.length) {
    container.innerHTML = '<p class="muted">No pending gaps in database yet. Run a scan above.</p>';
    return;
  }
  const max = Math.max(...items.map((i) => i.gaps), 1);
  container.innerHTML = items
    .map(
      (i) => `
      <div class="bar-row">
        <span>${i.product}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(i.gaps / max) * 100}%"></div></div>
        <strong>${i.gaps} gaps</strong>
      </div>`
    )
    .join("");
}

function initOverviewActions() {
  $$("[data-scan]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const split = btn.dataset.scan;
      const status = $("#scan-status");
      status.textContent = `Running detection on ${split} bays…`;
      $$("[data-scan]").forEach((b) => (b.disabled = true));
      try {
        const res = await api("/api/scans/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ split }),
        });
        status.textContent = `Run #${res.run_id} saved: ${res.image_count} bays scanned (${res.avg_ms_per_photo} ms/photo), ${res.restock_count} restock tasks created.`;
        await loadHealthAndDashboard();
      } catch (err) {
        status.textContent = `Error: ${err.message}`;
      } finally {
        $$("[data-scan]").forEach((b) => (b.disabled = false));
      }
    });
  });

  $("#btn-evaluate").addEventListener("click", async () => {
    const btn = $("#btn-evaluate");
    btn.disabled = true;
    btn.textContent = "Evaluating…";
    try {
      const res = await api("/api/evaluate");
      $("#kpi-map").textContent = res.map50.toFixed(4);
      $("#kpi-gap-acc").textContent = `Gap count: ${(res.shelf_gap_accuracy * 100).toFixed(1)}% (${res.shelf_correct}/${res.shelf_total} shelves)`;
      $("#eval-summary").innerHTML = `Evaluated <strong>${res.num_images}</strong> unseen photos in <strong>${res.total_time_s}s</strong> (${res.ms_per_photo} ms/photo). Exact restock lines: <strong>${res.restock_exact_lines}/${res.restock_gt_count}</strong>.`;
      const entries = Object.entries(res.per_class_ap || {});
      $("#eval-classes").innerHTML = entries
        .map(
          ([cls, ap]) => `
          <div class="bar-row">
            <span>${cls}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${ap * 100}%; background:${CLASS_COLORS[cls] || "var(--accent)"}"></div></div>
            <strong>${(ap * 100).toFixed(1)}%</strong>
          </div>`
        )
        .join("");
    } catch (err) {
      $("#eval-summary").textContent = `Error: ${err.message}`;
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Benchmark";
    }
  });
}

// --- Bay Inspector ---
async function loadBayList(query = "") {
  try {
    const data = await api(`/api/shelves?q=${encodeURIComponent(query)}&limit=60`);
    state.bays = data.items;
    const ul = $("#bay-list");
    if (!state.bays.length) {
      ul.innerHTML = '<li class="muted" style="padding:0.5rem">No bays found.</li>';
      return;
    }
    ul.innerHTML = state.bays
      .map(
        (b) => `
        <li>
          <button class="bay-item ${state.currentBay?.image_name === b.image_name ? "is-selected" : ""}" data-bay="${b.image_name}" type="button">
            <span class="bay-item-title">${b.location}</span>
            <span class="bay-item-sub">${b.image_name} · ${b.shelf_count} shelves · ${b.products.join(", ")}</span>
          </button>
        </li>`
      )
      .join("");

    $$("#bay-list .bay-item").forEach((btn) => {
      btn.addEventListener("click", () => selectBay(btn.dataset.bay));
    });

    if (!state.currentBay && state.bays.length) {
      selectBay(state.bays[0].image_name);
    }
  } catch (err) {
    console.error(err);
  }
}

async function selectBay(imageName) {
  try {
    const data = await api(`/api/shelves/${encodeURIComponent(imageName)}`);
    state.currentBay = data;
    $$("#bay-list .bay-item").forEach((b) =>
      b.classList.toggle("is-selected", b.dataset.bay === imageName)
    );
    await displayBayResult(data);
  } catch (err) {
    $("#stage-meta").textContent = `Error: ${err.message}`;
  }
}

async function displayBayResult(data) {
  const packs = data.detections.filter((d) => d.label !== "gap").length;
  const gaps = data.detections.filter((d) => d.label === "gap" && d.score >= 0.5).length;
  $("#stage-title").textContent = `${data.location} (${data.image_name})`;
  $("#stage-meta").textContent = `${packs} packs detected · ${gaps} empty facings (gaps) · ${data.inference_ms} ms CPU`;
  $("#btn-open-json").disabled = false;

  const linesUl = $("#bay-restock-lines");
  if (data.restock_lines && data.restock_lines.length) {
    linesUl.innerHTML = data.restock_lines.map((l) => `<li>${l}</li>`).join("");
  } else {
    linesUl.innerHTML = '<li class="muted">No restock needed on this bay.</li>';
  }

  const img = new Image();
  img.onload = () => {
    state.currentImage = img;
    drawCanvas();
  };
  img.src = data.image_url;
}

function drawCanvas() {
  const canvas = $("#shelf-canvas");
  const ctx = canvas.getContext("2d");
  if (!state.currentImage || !state.currentBay) return;

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(state.currentImage, 0, 0, canvas.width, canvas.height);

  const showPacks = $("#toggle-packs").checked;
  const showGaps = $("#toggle-gaps").checked;
  const showPlan = $("#toggle-plan").checked;

  if (showPlan && state.currentBay.planogram?.shelves) {
    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.5;
    for (const sh of state.currentBay.planogram.shelves) {
      for (const sec of sh.sections) {
        ctx.strokeRect(sec.x1, sh.y1, sec.x2 - sec.x1, sh.y2 - sh.y1);
        ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
        ctx.fillRect(sec.x1 + 2, sh.y1 + 2, 74, 15);
        ctx.fillStyle = "#e0f2fe";
        ctx.font = "10px system-ui, sans-serif";
        ctx.fillText(sec.product, sec.x1 + 5, sh.y1 + 13);
      }
    }
    ctx.restore();
  }

  for (const det of state.currentBay.detections) {
    const isGap = det.label === "gap";
    if (isGap && !showGaps) continue;
    if (!isGap && !showPacks) continue;

    const [x1, y1, x2, y2] = det.box;
    const color = CLASS_COLORS[det.label] || "#ffffff";
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = isGap ? 2.5 : 2;
    if (isGap) {
      ctx.setLineDash([6, 3]);
      ctx.fillStyle = "rgba(244, 63, 94, 0.22)";
      ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
    }
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const tag = `${det.label} ${Math.round(det.score * 100)}%`;
    ctx.font = "bold 10px system-ui, sans-serif";
    const tw = ctx.measureText(tag).width + 8;
    ctx.fillStyle = color;
    ctx.fillRect(x1, Math.max(0, y1 - 15), tw, 15);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(tag, x1 + 4, Math.max(11, y1 - 4));
    ctx.restore();
  }
}

function initInspector() {
  const legend = $("#class-legend");
  legend.innerHTML = Object.entries(CLASS_COLORS)
    .map(
      ([cls, col]) =>
        `<span class="legend-item"><span class="legend-swatch" style="background:${col}"></span>${cls}</span>`
    )
    .join("");

  let searchTimer;
  $("#bay-search").addEventListener("input", (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => loadBayList(e.target.value), 200);
  });

  ["#toggle-packs", "#toggle-gaps", "#toggle-plan"].forEach((id) => {
    $(id).addEventListener("change", drawCanvas);
  });

  $("#upload-input").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    $("#stage-meta").textContent = "Uploading and running detection…";
    try {
      const res = await api("/api/scans/upload", { method: "POST", body: form });
      state.currentBay = {
        ...res,
        location: "Uploaded Bay",
        restock_lines: res.gap_count
          ? [`Uploaded Bay: ${res.gap_count} gap${res.gap_count !== 1 ? "s" : ""} detected`]
          : [],
      };
      await displayBayResult(state.currentBay);
      await loadHealthAndDashboard();
    } catch (err) {
      $("#stage-meta").textContent = `Upload error: ${err.message}`;
    } finally {
      e.target.value = "";
    }
  });
}

// --- Restock Queue ---
async function loadRestockQueue() {
  const status = $("#filter-status").value;
  const url = status ? `/api/restock?status=${encodeURIComponent(status)}` : "/api/restock";
  const data = await api(url);
  state.restockTasks = data.items;
  renderRestockTable();
}

function renderRestockTable() {
  const q = $("#filter-restock-q").value.trim().toLowerCase();
  const rows = state.restockTasks.filter(
    (t) =>
      !q ||
      t.location.toLowerCase().includes(q) ||
      t.product.toLowerCase().includes(q) ||
      t.line_text.toLowerCase().includes(q)
  );
  const tbody = $("#restock-tbody");
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="7" class="muted">No matching restock tasks. Run a scan on the Overview tab first.</td></tr>';
    return;
  }
  tbody.innerHTML = rows
    .map(
      (t) => `
      <tr>
        <th>${t.location}</th>
        <td>Shelf ${t.shelf_num}</td>
        <td>${t.product}</td>
        <td>${t.gap_count}</td>
        <td><code>${t.line_text}</code></td>
        <td><span class="badge ${t.status === "restocked" ? "badge-restocked" : "badge-pending"}">${t.status}</span></td>
        <td>
          <div class="action-row">
            <button class="btn btn-sm ${t.status === "pending" ? "btn-primary" : "btn-ghost"}" data-toggle-task="${t.id}" data-next="${t.status === "pending" ? "restocked" : "pending"}" type="button">
              ${t.status === "pending" ? "Mark Restocked" : "Reopen"}
            </button>
            <button class="btn btn-sm btn-secondary" data-inspect-bay="${t.image_name}" type="button">View Bay</button>
          </div>
        </td>
      </tr>`
    )
    .join("");

  $$("[data-inspect-bay]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const imgName = btn.dataset.inspectBay;
      const inspectorTab = $$(".tab").find((t) => t.dataset.tab === "inspector");
      if (inspectorTab) inspectorTab.click();
      await selectBay(imgName);
    });
  });

  $$("[data-toggle-task]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.dataset.toggleTask;
      const next = btn.dataset.next;
      btn.disabled = true;
      await api(`/api/restock/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: next }),
      });
      await Promise.all([loadRestockQueue(), loadHealthAndDashboard()]);
    });
  });
}

function initRestockFilters() {
  $("#filter-status").addEventListener("change", loadRestockQueue);
  $("#filter-restock-q").addEventListener("input", renderRestockTable);
}

// --- History ---
async function loadHistory() {
  const data = await api("/api/dashboard");
  const tbody = $("#history-tbody");
  if (!data.runs.length) {
    tbody.innerHTML = '<tr><td colspan="8" class="muted">No scan runs recorded yet.</td></tr>';
    return;
  }
  tbody.innerHTML = data.runs
    .map(
      (r) => `
      <tr>
        <th>#${r.id}</th>
        <td>${new Date(r.created_at).toLocaleString()}</td>
        <td>${r.source}</td>
        <td>${r.image_count}</td>
        <td>${r.total_packs}</td>
        <td>${r.total_gaps}</td>
        <td>${r.avg_ms_per_photo} ms</td>
        <td>${r.notes}</td>
      </tr>`
    )
    .join("");
}

// --- Light-dismiss dialog ---
function initDialog() {
  const dialog = $("#details-dialog");
  $("#btn-open-json").addEventListener("click", () => {
    if (!state.currentBay) return;
    $("#dialog-title").textContent = `Detections · ${state.currentBay.location}`;
    $("#dialog-body").textContent = JSON.stringify(
      {
        image_name: state.currentBay.image_name,
        detections: state.currentBay.detections,
        restock_lines: state.currentBay.restock_lines,
      },
      null,
      2
    );
    dialog.showModal();
  });
  $("#dialog-close").addEventListener("click", () => dialog.close());

  // Fallback for browsers without closedBy support (e.g., Safari)
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    dialog.addEventListener("click", (event) => {
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const inside =
        rect.top <= event.clientY &&
        event.clientY <= rect.top + rect.height &&
        rect.left <= event.clientX &&
        event.clientX <= rect.left + rect.width;
      if (!inside) dialog.close();
    });
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  initOverviewActions();
  initInspector();
  initRestockFilters();
  initDialog();
  $("#btn-refresh-history").addEventListener("click", loadHistory);
  loadHealthAndDashboard();
  loadBayList();
});

