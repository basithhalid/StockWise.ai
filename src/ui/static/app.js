/**
 * src/ui/static/app.js
 * Clean, shop-owner-friendly UI controller for StockWise AI.
 */

let currentState = null;
let currentThreadId = "web_dashboard_session";
let chatHistory = [];
let currentExpiryPromo = "";
let whatsappSupplierMessages = [];
let pendingSupplierUpdates = [];
let receiptCardCounter = 0;
const pendingReceiptsByCardId = new Map();
let customInventoryNeedsSync = false;
let hasSyncedCustomInventory = false;
let customSalesNeedsSync = false;
let hasSyncedCustomSales = false;
let currentModelHealth = {
  provider: "Google Gemini",
  model: "—",
  status: "unknown",
  connection_status: "Not checked yet",
  last_checked: null,
  last_successful_check: null,
};
let lastTokenUsage = null;
const sessionTokenLog = [];
let currentExecutionRecord = null;
let execPanelCollapsed = false;
let execTimerInterval = null;
const expandedExecSteps = new Set();

const PIPELINE_STEPS_TEMPLATE = [
  { step_id: "inventory_analysis", title: "Analyzing inventory", tool_name: "calculate_inventory_deficits", description: "Scanning current SKU stock levels, safety thresholds, expiry risk, and margins" },
  { step_id: "sales_history_retrieval", title: "Retrieving sales history", tool_name: "load_sales_records", description: "Preparing historical daily sales records for velocity analysis" },
  { step_id: "demand_forecasting", title: "Calculating demand forecasts", tool_name: "analyze_demand_trends", description: "Computing 7-day and 30-day demand trends and spike anomalies" },
  { step_id: "supplier_availability", title: "Checking supplier availability", tool_name: "compare_suppliers_for_skus", description: "Querying vendor quotes, stock availability, and delivery policies" },
  { step_id: "moq_evaluation", title: "Evaluating minimum order quantities (MOQ)", tool_name: "evaluate_supplier_moqs", description: "Checking semi-continuous MOQ floors and lead times per SKU" },
  { step_id: "budget_constraints", title: "Checking budget constraints", tool_name: "apply_rules_and_calibration", description: "Loading standing merchant rules, demand calibration, and LKR budget bounds" },
  { step_id: "allocation_optimization", title: "Optimizing product allocation", tool_name: "optimize_purchasing_plan", description: "Solving MILP knapsack allocation within budget and MOQ constraints" },
  { step_id: "shopping_list_generation", title: "Generating the shopping list", tool_name: "generate_purchase_order_document", description: "Synthesizing supplier trade-off rationale and draft purchase order" },
  { step_id: "recommendation_validation", title: "Validating the final recommendations", tool_name: "audit_purchase_order", description: "Running deterministic PO self-audit for budget, expiry, and confidence checks" },
];

function toggleTheme() {
  const root = document.documentElement;
  const isDark = root.classList.toggle("dark");
  try {
    localStorage.setItem("stockwise_theme", isDark ? "dark" : "light");
  } catch (e) {}
  const icon = document.getElementById("theme-toggle-icon");
  if (icon) icon.setAttribute("data-lucide", isDark ? "sun" : "moon");
  refreshIcons();
}

function initTheme() {
  try {
    if (localStorage.getItem("stockwise_theme") === "dark") {
      document.documentElement.classList.add("dark");
      const icon = document.getElementById("theme-toggle-icon");
      if (icon) icon.setAttribute("data-lucide", "sun");
    }
  } catch (e) {}
}

function fmtTimestampShort(iso) {
  if (!iso) return "—";
  try {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  } catch (e) {
    return String(iso);
  }
}

async function readSSEStream(response, onEvent) {
  if (!response.body || typeof response.body.getReader !== "function") {
    const text = await response.text();
    for (const chunk of text.split(/\r?\n\r?\n/)) {
      const dataLines = chunk.split(/\r?\n/).filter((l) => l.startsWith("data:"));
      if (!dataLines.length) continue;
      const jsonStr = dataLines.map((l) => l.slice(5).trim()).join("\n");
      if (jsonStr) onEvent(JSON.parse(jsonStr));
    }
    return;
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() || "";
    for (const frame of frames) {
      const dataLines = frame.split(/\r?\n/).filter((l) => l.startsWith("data:"));
      if (!dataLines.length) continue;
      const jsonStr = dataLines.map((l) => l.slice(5).trim()).join("\n");
      if (!jsonStr) continue;
      try {
        onEvent(JSON.parse(jsonStr));
      } catch (err) {
        console.error("Failed to parse SSE event:", err);
      }
    }
  }
  if (buffer.trim()) {
    const dataLines = buffer.split(/\r?\n/).filter((l) => l.startsWith("data:"));
    if (dataLines.length) {
      const jsonStr = dataLines.map((l) => l.slice(5).trim()).join("\n");
      if (jsonStr) onEvent(JSON.parse(jsonStr));
    }
  }
}

function renderModelTransparencyUI() {
  const dot = document.getElementById("chat-model-dot");
  const label = document.getElementById("chat-model-label");
  const pill = document.getElementById("popover-model-status-pill");
  const provEl = document.getElementById("popover-model-provider");
  const nameEl = document.getElementById("popover-model-name");
  const connEl = document.getElementById("popover-model-connection");
  const checkedEl = document.getElementById("popover-model-checked");
  const lastOkEl = document.getElementById("popover-model-last-ok");

  const status = String(currentModelHealth.status || "unknown").toLowerCase();
  const dotClass =
    status === "online"
      ? "w-2 h-2 rounded-full bg-emerald-500"
      : status === "degraded"
      ? "w-2 h-2 rounded-full bg-amber-500"
      : status === "offline"
      ? "w-2 h-2 rounded-full bg-rose-500"
      : "w-2 h-2 rounded-full bg-slate-400";
  const pillStyle =
    status === "online"
      ? "px-2 py-0.5 rounded-md text-[10px] font-semibold bg-emerald-100 text-emerald-800"
      : status === "degraded"
      ? "px-2 py-0.5 rounded-md text-[10px] font-semibold bg-amber-100 text-amber-800"
      : status === "offline"
      ? "px-2 py-0.5 rounded-md text-[10px] font-semibold bg-rose-100 text-rose-800"
      : "px-2 py-0.5 rounded-md text-[10px] font-semibold bg-slate-100 text-slate-700";

  const statusText = status.charAt(0).toUpperCase() + status.slice(1);
  const modelDisplay = currentModelHealth.model || currentModelHealth.configured_model || "Unknown";

  if (dot) dot.className = dotClass;
  if (label) label.innerText = `${modelDisplay} · ${statusText}`;
  if (pill) {
    pill.className = pillStyle;
    pill.innerText = statusText;
  }
  if (provEl) provEl.innerText = currentModelHealth.provider || "—";
  if (nameEl) nameEl.innerText = modelDisplay;
  if (connEl) connEl.innerText = currentModelHealth.connection_status || "—";
  if (checkedEl) checkedEl.innerText = fmtTimestampShort(currentModelHealth.last_checked);
  if (lastOkEl) lastOkEl.innerText = fmtTimestampShort(currentModelHealth.last_successful_check);
}

async function fetchModelHealth(force = false) {
  try {
    const res = await fetch(`/api/model-health?force=${force ? "true" : "false"}`);
    if (!res.ok) throw new Error("Health check failed");
    currentModelHealth = await res.json();
  } catch (err) {
    currentModelHealth = {
      provider: "Google Gemini",
      model: currentModelHealth.model || "Unknown",
      status: "offline",
      connection_status: `Health endpoint unreachable (${err.message})`,
      last_checked: new Date().toISOString(),
      last_successful_check: currentModelHealth.last_successful_check || null,
    };
  }
  renderModelTransparencyUI();
}

function toggleModelPopover(forceState) {
  const pop = document.getElementById("model-info-popover");
  if (!pop) return;
  if (typeof forceState === "boolean") {
    pop.classList.toggle("hidden", !forceState);
  } else {
    pop.classList.toggle("hidden");
  }
}

function recordModelUsage(usage, sourceLabel) {
  if (!usage || typeof usage !== "object") return;
  lastTokenUsage = usage;
  sessionTokenLog.push({
    timestamp: new Date().toISOString(),
    source: sourceLabel || "chat",
    provider: usage.provider || "—",
    model: usage.model || "local",
    input_tokens: usage.input_tokens,
    output_tokens: usage.output_tokens,
    total_tokens: usage.total_tokens,
    estimated_cost: usage.estimated_cost,
    usage_available: Boolean(usage.usage_available),
  });
  updateTokenBadgeUI();
  renderTokenSheet();
}

function updateTokenBadgeUI() {
  const el = document.getElementById("chat-token-label");
  if (!el) return;
  if (!lastTokenUsage) {
    el.innerText = "Tokens: —";
    return;
  }
  if (!lastTokenUsage.usage_available) {
    el.innerText = "Tokens: Usage unavailable";
    return;
  }
  const inp = Number(lastTokenUsage.input_tokens).toLocaleString();
  const out = Number(lastTokenUsage.output_tokens).toLocaleString();
  const tot = Number(lastTokenUsage.total_tokens).toLocaleString();
  el.innerText = `In ${inp} · Out ${out} · Total ${tot}`;
}

function openTokenSheet() {
  renderTokenSheet();
  const bd = document.getElementById("token-sheet-backdrop");
  if (bd) bd.classList.remove("hidden");
}

function closeTokenSheet() {
  const bd = document.getElementById("token-sheet-backdrop");
  if (bd) bd.classList.add("hidden");
}

function renderTokenSheet() {
  const container = document.getElementById("token-sheet-content");
  if (!container) return;
  const availableEntries = sessionTokenLog.filter((e) => e.usage_available);
  const cumIn = availableEntries.reduce((a, e) => a + Number(e.input_tokens || 0), 0);
  const cumOut = availableEntries.reduce((a, e) => a + Number(e.output_tokens || 0), 0);
  const cumTot = availableEntries.reduce((a, e) => a + Number(e.total_tokens || 0), 0);
  const costEntries = availableEntries.filter((e) => e.estimated_cost !== null && e.estimated_cost !== undefined);
  const cumCost = costEntries.length
    ? `$${costEntries.reduce((a, e) => a + Number(e.estimated_cost || 0), 0).toFixed(6)}`
    : "Pricing not configured";

  const lastHtml = !lastTokenUsage
    ? `<div class="p-3 rounded-lg border border-slate-200 bg-slate-50 text-slate-500">No model request executed yet in this session.</div>`
    : !lastTokenUsage.usage_available
    ? `<div class="p-3 rounded-lg border border-slate-200 bg-slate-50 text-slate-700 space-y-1">
         <div class="font-semibold text-slate-900">Last Request: Usage unavailable</div>
         <div class="text-[11px] text-slate-500">Provider (${escapedUserText(lastTokenUsage.provider || "Local")}) did not return token counts (offline, local action, or metadata omitted).</div>
       </div>`
    : `<div class="grid grid-cols-3 gap-2">
         <div class="p-3 rounded-lg border border-slate-200 bg-slate-50">
           <div class="text-[11px] text-slate-500">Input Tokens</div>
           <div class="text-base font-bold text-slate-900">${Number(lastTokenUsage.input_tokens).toLocaleString()}</div>
         </div>
         <div class="p-3 rounded-lg border border-slate-200 bg-slate-50">
           <div class="text-[11px] text-slate-500">Output Tokens</div>
           <div class="text-base font-bold text-slate-900">${Number(lastTokenUsage.output_tokens).toLocaleString()}</div>
         </div>
         <div class="p-3 rounded-lg border border-slate-200 bg-slate-50">
           <div class="text-[11px] text-slate-500">Total Tokens</div>
           <div class="text-base font-bold text-blue-600">${Number(lastTokenUsage.total_tokens).toLocaleString()}</div>
         </div>
       </div>`;

  const rowsHtml = sessionTokenLog.length === 0
    ? `<tr><td colspan="6" class="py-4 text-center text-slate-400">No requests logged yet.</td></tr>`
    : sessionTokenLog
        .slice()
        .reverse()
        .map((entry) => {
          const tokIn = entry.usage_available ? Number(entry.input_tokens).toLocaleString() : "—";
          const tokOut = entry.usage_available ? Number(entry.output_tokens).toLocaleString() : "—";
          const tokTot = entry.usage_available ? Number(entry.total_tokens).toLocaleString() : "Usage unavailable";
          const costStr =
            entry.estimated_cost !== null && entry.estimated_cost !== undefined
              ? `$${Number(entry.estimated_cost).toFixed(6)}`
              : "—";
          return `
            <tr class="border-t border-slate-100">
              <td class="py-2 pr-2 font-mono text-[11px] text-slate-500">${escapedUserText(fmtTimestampShort(entry.timestamp))}</td>
              <td class="py-2 px-2 font-medium text-slate-800">${escapedUserText(entry.model || "local")}</td>
              <td class="py-2 px-2 text-right">${tokIn}</td>
              <td class="py-2 px-2 text-right">${tokOut}</td>
              <td class="py-2 px-2 text-right font-semibold">${escapedUserText(tokTot)}</td>
              <td class="py-2 pl-2 text-right text-slate-500">${escapedUserText(costStr)}</td>
            </tr>`;
        })
        .join("");

  container.innerHTML = `
    <div class="space-y-2">
      <div class="font-semibold text-slate-900">Latest Request Breakdown</div>
      ${lastHtml}
    </div>
    <div class="space-y-2 pt-2 border-t border-slate-200">
      <div class="font-semibold text-slate-900">Cumulative Session Usage (${availableEntries.length} metered request${availableEntries.length === 1 ? "" : "s"})</div>
      <div class="grid grid-cols-2 sm:grid-cols-4 gap-2">
        <div class="p-2.5 rounded-lg border border-slate-200">
          <div class="text-[11px] text-slate-500">Session Input</div>
          <div class="font-bold text-slate-900">${availableEntries.length ? cumIn.toLocaleString() : "Usage unavailable"}</div>
        </div>
        <div class="p-2.5 rounded-lg border border-slate-200">
          <div class="text-[11px] text-slate-500">Session Output</div>
          <div class="font-bold text-slate-900">${availableEntries.length ? cumOut.toLocaleString() : "Usage unavailable"}</div>
        </div>
        <div class="p-2.5 rounded-lg border border-slate-200">
          <div class="text-[11px] text-slate-500">Session Total</div>
          <div class="font-bold text-blue-600">${availableEntries.length ? cumTot.toLocaleString() : "Usage unavailable"}</div>
        </div>
        <div class="p-2.5 rounded-lg border border-slate-200">
          <div class="text-[11px] text-slate-500">Estimated Cost</div>
          <div class="font-bold text-slate-800">${escapedUserText(cumCost)}</div>
        </div>
      </div>
    </div>
    <div class="space-y-2 pt-2 border-t border-slate-200">
      <div class="font-semibold text-slate-900">Per-Request History</div>
      <div class="overflow-x-auto">
        <table class="w-full text-left text-[11px]">
          <thead>
            <tr class="text-slate-500 border-b border-slate-200">
              <th class="py-1.5 pr-2">Time</th>
              <th class="py-1.5 px-2">Model</th>
              <th class="py-1.5 px-2 text-right">In</th>
              <th class="py-1.5 px-2 text-right">Out</th>
              <th class="py-1.5 px-2 text-right">Total</th>
              <th class="py-1.5 pl-2 text-right">Cost</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    </div>`;
}

function isStrictOfflineMode() {
  const el = document.getElementById("input-strict-offline");
  return Boolean(el && el.checked);
}

function updatePrivacyPill(privacyMode) {
  const pill = document.getElementById("chat-privacy-pill");
  if (!pill) return;
  if (privacyMode === "STRICT_OFFLINE" || (!privacyMode && isStrictOfflineMode())) {
    pill.innerText = "Strict Offline Mode";
    pill.className = "px-2.5 py-1 rounded-full text-[11px] font-bold bg-slate-200 text-slate-800";
  } else if (privacyMode === "LOCAL_RECEIPT_PREVIEW") {
    pill.innerText = "Local Receipt Check (0 Cloud Bytes)";
    pill.className = "px-2.5 py-1 rounded-full text-[11px] font-bold bg-sky-100 text-sky-800";
  } else if (privacyMode === "LOCAL_CSV_EXPORT") {
    pill.innerText = "Local CSV Export (0 Cloud Bytes)";
    pill.className = "px-2.5 py-1 rounded-full text-[11px] font-bold bg-sky-100 text-sky-800";
  } else if (privacyMode === "LOCAL_FALLBACK") {
    pill.innerText = "Local Fallback (Privacy Shield)";
    pill.className = "px-2.5 py-1 rounded-full text-[11px] font-bold bg-amber-100 text-amber-800";
  } else {
    pill.innerText = "Privacy Shield Active";
    pill.className = "px-2.5 py-1 rounded-full text-[11px] font-bold bg-emerald-100 text-emerald-800";
  }
}

function toggleMaskedPreview() {
  const panel = document.getElementById("masked-preview-panel");
  if (panel) panel.classList.toggle("hidden");
}

function copyTextWithFeedback(text, btnEl, defaultHtml) {
  if (!text) return;
  const origHtml = (btnEl && btnEl.dataset.origHtml) || defaultHtml;
  if (btnEl && !btnEl.dataset.origHtml) {
    btnEl.dataset.origHtml = origHtml;
  }
  const done = () => {
    if (!btnEl) return;
    btnEl.innerText = "Copied!";
    setTimeout(() => {
      btnEl.innerHTML = origHtml;
      refreshIcons();
    }, 1800);
  };

  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(done).catch(() => {
      fallbackCopyText(text);
      done();
    });
  } else {
    fallbackCopyText(text);
    done();
  }
}

function fallbackCopyText(text) {
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  try { document.execCommand("copy"); } catch (e) {}
  document.body.removeChild(ta);
}

function refreshIcons() {
  if (typeof window.lucide !== "undefined" && window.lucide && typeof window.lucide.createIcons === "function") {
    try {
      window.lucide.createIcons();
    } catch (e) {}
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const invInput = document.getElementById("file-inventory");
  if (invInput) {
    invInput.addEventListener("change", () => {
      customInventoryNeedsSync = Boolean(invInput.files && invInput.files.length > 0);
    });
  }
  const salesInput = document.getElementById("file-sales");
  if (salesInput) {
    salesInput.addEventListener("change", () => {
      customSalesNeedsSync = Boolean(salesInput.files && salesInput.files.length > 0);
    });
  }
  const sampleToggle = document.getElementById("input-sample");
  if (sampleToggle) {
    sampleToggle.addEventListener("change", () => {
      if (sampleToggle.checked) {
        hasSyncedCustomInventory = false;
        hasSyncedCustomSales = false;
      } else {
        if (invInput) {
          customInventoryNeedsSync = Boolean(invInput.files && invInput.files.length > 0);
        }
        if (salesInput) {
          customSalesNeedsSync = Boolean(salesInput.files && salesInput.files.length > 0);
        }
      }
    });
  }
  initTheme();
  refreshIcons();
  updatePrivacyPill();
  renderModelTransparencyUI();
  updateTokenBadgeUI();
  fetchModelHealth(false);
  toggleUploaders();
  loadOrderHistory();
  loadMerchantRules();

  document.addEventListener("click", (ev) => {
    const pop = document.getElementById("model-info-popover");
    const badge = document.getElementById("chat-model-badge");
    if (pop && !pop.classList.contains("hidden") && !pop.contains(ev.target) && badge && !badge.contains(ev.target)) {
      pop.classList.add("hidden");
    }
  });
  let lastSheetTrigger = null;
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      const exOpen = !document.getElementById("execution-sheet-backdrop")?.classList.contains("hidden");
      const tkOpen = !document.getElementById("token-sheet-backdrop")?.classList.contains("hidden");
      if (typeof closeExecutionSheet === "function") closeExecutionSheet();
      if (typeof closeTokenSheet === "function") closeTokenSheet();
      const mPop = document.getElementById("model-info-popover");
      if (mPop) mPop.classList.add("hidden");
      if ((exOpen || tkOpen) && lastSheetTrigger && typeof lastSheetTrigger.focus === "function") {
        lastSheetTrigger.focus();
        lastSheetTrigger = null;
      }
    }
  });
  const tablist = document.getElementById("main-tablist");
  if (tablist) {
    tablist.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
      const idx = tabs.indexOf(document.activeElement);
      if (idx === -1) return;
      event.preventDefault();
      const next = tabs[(idx + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
      next.click();
      next.focus();
    });
  }
});

function setBudget(val) {
  document.getElementById("input-budget").value = val;
  document.querySelectorAll(".budget-preset-btn").forEach((btn) => {
    const active = Number(btn.dataset.budgetPreset) === Number(val);
    btn.classList.toggle("bg-emerald-900/10", active);
    btn.classList.toggle("text-[#14532D]", active);
    btn.classList.toggle("border-[#14532D]/40", active);
    btn.classList.toggle("font-semibold", active);
    btn.classList.toggle("bg-[#F7F8F5]", !active);
    btn.classList.toggle("text-[#4B5563]", !active);
    btn.classList.toggle("border-[#DCE1D8]", !active);
    btn.classList.toggle("font-medium", !active);
  });
  if (!currentState) {
    const lbl = document.getElementById("budget-bar-label");
    if (lbl) lbl.innerText = `LKR 0 / LKR ${Number(val || 30000).toLocaleString("en-US")}`;
  }
}

function toggleUploaders() {
  const useSample = document.getElementById("input-sample").checked;
  const box = document.getElementById("custom-uploaders");
  if (useSample) {
    box.classList.add("hidden");
  } else {
    box.classList.remove("hidden");
  }
}

function switchTab(tabId) {
  document.querySelectorAll(".tab-panel").forEach((el) => el.classList.add("hidden"));
  const target = document.getElementById(tabId);
  if (target) target.classList.remove("hidden");

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.classList.remove("bg-[#14532D]", "text-white", "font-bold");
    btn.classList.add("text-[#4B5563]", "font-semibold");
    btn.setAttribute("aria-selected", "false");
    btn.setAttribute("tabindex", "-1");
  });

  const activeBtn = document.getElementById("btn-" + tabId);
  if (activeBtn) {
    activeBtn.classList.remove("text-[#4B5563]", "font-semibold");
    activeBtn.classList.add("bg-[#14532D]", "text-white", "font-bold");
    activeBtn.setAttribute("aria-selected", "true");
    activeBtn.setAttribute("tabindex", "0");
  }
  if (tabId === "tab-chat") {
    fetchModelHealth(false);
    loadProactiveAlerts();
  }
}

function hideGuardrailBanner() {
  document.getElementById("guardrail-banner").classList.add("hidden");
}

function showGuardrailBanner(title, msg) {
  const banner = document.getElementById("guardrail-banner");
  document.getElementById("guardrail-title").innerText = title;
  document.getElementById("guardrail-msg").innerText = msg;
  banner.classList.remove("hidden");
  banner.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function updateOrderStatusHeader(isApproved) {
  const dot = document.getElementById("status-dot");
  const lbl = document.getElementById("status-label");
  if (!dot || !lbl) return;

  if (isApproved) {
    dot.className = "w-2.5 h-2.5 rounded-full bg-emerald-500";
    lbl.innerText = "Step 3 of 3: Order Approved & Ready";
  } else {
    dot.className = "w-2.5 h-2.5 rounded-full bg-amber-500";
    lbl.innerText = "Step 2 of 3: Waiting for Your Approval";
  }
}

function initExecutionMonitor() {
  if (execTimerInterval) {
    clearInterval(execTimerInterval);
    execTimerInterval = null;
  }
  expandedExecSteps.clear();
  execPanelCollapsed = true;
  currentExecutionRecord = {
    execution_id: null,
    status: "running",
    startedAtMs: performance.now(),
    elapsedMs: 0,
    summary: null,
    error: null,
    steps: PIPELINE_STEPS_TEMPLATE.map((s) => ({
      ...s,
      status: "pending",
      duration_ms: null,
      timestamp: null,
      detail: null,
    })),
  };

  const panel = document.getElementById("execution-monitor-panel");
  if (panel) panel.classList.remove("hidden");
  const errEl = document.getElementById("exec-error-alert");
  if (errEl) errEl.classList.add("hidden");
  const bodyEl = document.getElementById("exec-timeline-body");
  if (bodyEl) bodyEl.classList.add("hidden");
  const toggleBtn = document.getElementById("btn-toggle-exec-panel");
  if (toggleBtn) toggleBtn.innerText = "Expand";
  const summaryEl = document.getElementById("exec-final-summary");
  if (summaryEl) {
    summaryEl.classList.add("hidden");
    summaryEl.innerHTML = "";
  }

  execTimerInterval = setInterval(() => {
    if (!currentExecutionRecord || currentExecutionRecord.status !== "running") return;
    currentExecutionRecord.elapsedMs = performance.now() - currentExecutionRecord.startedAtMs;
    const durEl = document.getElementById("exec-duration-label");
    if (durEl) {
      const span = durEl.querySelector("span");
      if (span) span.innerText = `${(currentExecutionRecord.elapsedMs / 1000).toFixed(2)}s`;
    }
  }, 100);

  renderExecutionMonitor();
}

function setExecutionPanelCollapsed(collapsed) {
  execPanelCollapsed = Boolean(collapsed);
  const bodyEl = document.getElementById("exec-timeline-body");
  const btn = document.getElementById("btn-toggle-exec-panel");
  if (bodyEl) bodyEl.classList.toggle("hidden", execPanelCollapsed);
  if (btn) btn.innerText = execPanelCollapsed ? "Expand" : "Collapse";
}

function toggleExecutionPanel() {
  setExecutionPanelCollapsed(!execPanelCollapsed);
}

function toggleExecStepDetail(stepId) {
  if (expandedExecSteps.has(stepId)) {
    expandedExecSteps.delete(stepId);
  } else {
    expandedExecSteps.add(stepId);
  }
  renderExecutionMonitor();
}

function openExecutionSheet() {
  renderExecutionSheet();
  const bd = document.getElementById("execution-sheet-backdrop");
  if (bd) bd.classList.remove("hidden");
}

function closeExecutionSheet() {
  const bd = document.getElementById("execution-sheet-backdrop");
  if (bd) bd.classList.add("hidden");
}

function renderExecutionSheet() {
  const idEl = document.getElementById("exec-sheet-id");
  const bodyEl = document.getElementById("exec-sheet-content");
  if (!bodyEl) return;
  if (!currentExecutionRecord) {
    if (idEl) idEl.innerText = "No execution recorded yet";
    bodyEl.innerHTML = `<p class="text-slate-500">Run "Create My Shopping Plan" to inspect step timings and metrics.</p>`;
    return;
  }
  if (idEl) {
    idEl.innerText = `${currentExecutionRecord.execution_id || "pending"} · ${currentExecutionRecord.status.toUpperCase()} · ${(currentExecutionRecord.elapsedMs / 1000).toFixed(2)}s`;
  }
  bodyEl.innerHTML = currentExecutionRecord.steps
    .map((s, idx) => `
      <div class="p-3 rounded-lg border border-slate-200 space-y-1">
        <div class="flex items-center justify-between gap-2">
          <span class="font-semibold text-slate-900">${idx + 1}. ${escapedUserText(s.title)}</span>
          <span class="px-2 py-0.5 rounded text-[10px] font-semibold uppercase ${
            s.status === "completed" ? "bg-emerald-100 text-emerald-800" :
            s.status === "running" ? "bg-blue-100 text-blue-800" :
            s.status === "failed" ? "bg-rose-100 text-rose-800" :
            s.status === "skipped" ? "bg-slate-200 text-slate-700" :
            "bg-slate-100 text-slate-500"
          }">${escapedUserText(s.status)}</span>
        </div>
        <div class="text-[11px] text-slate-500 font-mono">${escapedUserText(s.tool_name)} · ${s.duration_ms !== null ? `${Number(s.duration_ms).toFixed(1)} ms` : "—"} · ${escapedUserText(fmtTimestampShort(s.timestamp))}</div>
        <div class="text-[11px] text-slate-600">${escapedUserText(s.detail || s.description)}</div>
      </div>
    `)
    .join("");
}

function handlePipelineExecutionEvent(ev) {
  if (!currentExecutionRecord || !ev || typeof ev !== "object") return;
  if (ev.execution_id) currentExecutionRecord.execution_id = ev.execution_id;

  if (ev.event_type === "model_usage") {
    recordModelUsage(ev, "shopping_plan");
    return;
  }
  if (ev.event_type === "execution_summary") {
    currentExecutionRecord.summary = ev;
    renderExecutionMonitor();
    return;
  }
  if (ev.event_type === "error") {
    currentExecutionRecord.status = "failed";
    currentExecutionRecord.error = ev.error_message || "Execution failed.";
    finishExecutionTimer();
    const errBox = document.getElementById("exec-error-alert");
    const errMsg = document.getElementById("exec-error-alert-msg");
    if (errBox && errMsg) {
      errMsg.innerText = currentExecutionRecord.error;
      errBox.classList.remove("hidden");
    }
    renderExecutionMonitor();
    return;
  }

  const target = currentExecutionRecord.steps.find((s) => s.step_id === ev.step_id);
  if (target) {
    if (ev.status) target.status = ev.status;
    if (ev.timestamp) target.timestamp = ev.timestamp;
    if (ev.duration_ms !== undefined && ev.duration_ms !== null) target.duration_ms = ev.duration_ms;
    if (ev.detail) target.detail = ev.detail;
    if (ev.tool_name) target.tool_name = ev.tool_name;
    if (ev.status === "failed") {
      currentExecutionRecord.status = "failed";
      currentExecutionRecord.error = ev.detail || "Step failed.";
    }
  }
  renderExecutionMonitor();
}

function finishExecutionTimer(finalStatus = "completed") {
  if (execTimerInterval) {
    clearInterval(execTimerInterval);
    execTimerInterval = null;
  }
  if (currentExecutionRecord) {
    currentExecutionRecord.elapsedMs = performance.now() - currentExecutionRecord.startedAtMs;
    if (currentExecutionRecord.status === "running") {
      currentExecutionRecord.status = finalStatus;
    }
  }
}

function renderExecutionMonitor() {
  if (!currentExecutionRecord) return;
  const steps = currentExecutionRecord.steps;
  const doneCount = steps.filter((s) => s.status === "completed" || s.status === "skipped").length;
  const pct = Math.round((doneCount / steps.length) * 100);

  const badge = document.getElementById("exec-status-badge");
  if (badge) {
    const st = currentExecutionRecord.status;
    badge.className =
      st === "completed"
        ? "inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium bg-emerald-100 text-emerald-800 border border-emerald-200"
        : st === "failed"
        ? "inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium bg-rose-100 text-rose-800 border border-rose-200"
        : "inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium bg-blue-100 text-blue-800 border border-blue-200";
    badge.innerText = st === "completed" ? "Completed" : st === "failed" ? "Failed" : "Running";
  }
  const progText = document.getElementById("exec-progress-text");
  if (progText) progText.innerText = `${doneCount}/${steps.length} steps`;
  const progBar = document.getElementById("exec-progress-bar");
  if (progBar) {
    progBar.style.width = `${pct}%`;
    progBar.className =
      currentExecutionRecord.status === "failed"
        ? "h-full bg-rose-600 transition-all duration-300"
        : currentExecutionRecord.status === "completed"
        ? "h-full bg-emerald-600 transition-all duration-300"
        : "h-full bg-blue-600 transition-all duration-300";
  }
  const durEl = document.getElementById("exec-duration-label");
  if (durEl) {
    const span = durEl.querySelector("span");
    if (span) span.innerText = `${(currentExecutionRecord.elapsedMs / 1000).toFixed(2)}s`;
  }

  const listEl = document.getElementById("exec-timeline-list");
  if (listEl) {
    listEl.innerHTML = steps
      .map((s, idx) => {
        const isLast = idx === steps.length - 1;
        const isExpanded = expandedExecSteps.has(s.step_id);
        const iconHtml =
          s.status === "completed"
            ? `<i data-lucide="check-circle-2" class="w-4 h-4 text-emerald-600"></i>`
            : s.status === "running"
            ? `<span class="inline-block w-3.5 h-3.5 border-2 border-blue-600 border-t-transparent rounded-full animate-spin"></span>`
            : s.status === "failed"
            ? `<i data-lucide="alert-circle" class="w-4 h-4 text-rose-600"></i>`
            : `<i data-lucide="clock" class="w-3.5 h-3.5 text-slate-400"></i>`;
        const rowTone = s.status === "pending" ? "opacity-60" : "";
        const durLabel = s.duration_ms !== null ? `${Number(s.duration_ms).toFixed(1)} ms` : s.status === "running" ? "running..." : s.status === "skipped" ? "skipped" : "pending";
        const detailHtml = isExpanded
          ? `<div class="mt-1.5 px-2.5 py-2 rounded-md bg-slate-50 border border-slate-200 text-[11px] text-slate-600 space-y-0.5">
               <div><span class="font-semibold">Tool:</span> <code class="font-mono">${escapedUserText(s.tool_name)}</code></div>
               <div><span class="font-semibold">Timestamp:</span> <span class="font-mono">${escapedUserText(s.timestamp || "—")}</span></div>
               <div><span class="font-semibold">Result:</span> ${escapedUserText(s.detail || s.description)}</div>
             </div>`
          : "";
        return `
          <div class="relative flex items-start gap-3 ${rowTone}">
            ${isLast ? "" : '<span class="absolute left-[11px] top-6 bottom-[-8px] w-px bg-slate-200"></span>'}
            <div class="w-6 h-6 rounded-full bg-white border border-slate-200 flex items-center justify-center shrink-0 z-10 mt-0.5">
              ${iconHtml}
            </div>
            <div class="flex-1 min-w-0">
              <div class="flex flex-wrap items-center justify-between gap-2">
                <button type="button" onclick="toggleExecStepDetail('${escapedUserText(s.step_id)}')" class="text-left text-xs font-medium text-slate-900 hover:text-blue-600 transition">
                  ${escapedUserText(s.title)}
                </button>
                <div class="flex items-center gap-2 text-[11px]">
                  <span class="px-1.5 py-0.5 rounded bg-slate-100 border border-slate-200 font-mono text-[10px] text-slate-600">${escapedUserText(s.tool_name)}</span>
                  <span class="font-mono text-slate-500 tabular-nums">${escapedUserText(durLabel)}</span>
                </div>
              </div>
              <p class="text-[11px] text-slate-500 truncate">${escapedUserText(s.detail || s.description)}</p>
              ${detailHtml}
            </div>
          </div>`;
      })
      .join("");
  }

  const summaryEl = document.getElementById("exec-final-summary");
  if (summaryEl && currentExecutionRecord.summary) {
    const sm = currentExecutionRecord.summary;
    summaryEl.classList.remove("hidden");
    summaryEl.innerHTML = `
      <div class="py-1">
        <div class="text-[11px] text-slate-500">Products Analyzed</div>
        <div class="font-bold text-slate-900">${Number(sm.products_analyzed || 0)}</div>
      </div>
      <div class="py-1">
        <div class="text-[11px] text-slate-500">Recommended</div>
        <div class="font-bold text-slate-900">${Number(sm.products_recommended || 0)}</div>
      </div>
      <div class="py-1">
        <div class="text-[11px] text-slate-500">Budget Utilization</div>
        <div class="font-bold text-slate-900">${Number(sm.budget_utilization_pct || 0).toFixed(1)}%</div>
      </div>
      <div class="py-1">
        <div class="text-[11px] text-slate-500">Estimated Cost</div>
        <div class="font-bold text-emerald-700">LKR ${fmtLKR(sm.total_estimated_cost || 0)}</div>
      </div>
      <div class="py-1">
        <div class="text-[11px] text-slate-500">Validation</div>
        <div class="font-bold text-slate-900">${escapedUserText(sm.validation_status || "UNKNOWN")}</div>
      </div>`;
  }
  refreshIcons();
}

async function runAnalysis() {
  hideGuardrailBanner();
  const btn = document.getElementById("btn-run");
  const origHtml = btn.innerHTML;
  btn.disabled = true;
  btn.innerHTML = `<span class="animate-spin inline-block w-4 h-4 border-2 border-white border-t-transparent rounded-full"></span><span>Running AI Pipeline...</span>`;
  initExecutionMonitor();

  try {
    const budget = parseFloat(document.getElementById("input-budget").value || "30000");
    const horizon = parseInt(document.getElementById("input-horizon").value || "7", 10);
    const useSample = document.getElementById("input-sample").checked;
    const strictOffline = isStrictOfflineMode();

    const formData = new FormData();
    formData.append("budget_lkr", budget);
    formData.append("planning_horizon_days", horizon);
    formData.append("use_sample_data", useSample);
    formData.append("strict_offline_mode", strictOffline);
    formData.append("thread_id", currentThreadId);

    let uploadedCustomInventoryThisRun = false;
    let uploadedCustomSalesThisRun = false;
    if (!useSample) {
      const invFile = document.getElementById("file-inventory").files[0];
      const salesFile = document.getElementById("file-sales").files[0];
      if (!invFile && !salesFile && !hasSyncedCustomInventory && !hasSyncedCustomSales) {
        throw new Error('Select "Use sample grocery shop data" or upload your stock and sales CSV files first.');
      }
      if (invFile && (customInventoryNeedsSync || !hasSyncedCustomInventory)) {
        formData.append("inventory_csv", invFile);
        uploadedCustomInventoryThisRun = true;
      }
      if (salesFile && (customSalesNeedsSync || !hasSyncedCustomSales)) {
        formData.append("sales_csv", salesFile);
        uploadedCustomSalesThisRun = true;
      }
      const supEl = document.getElementById("file-suppliers");
      const supFile = supEl && supEl.files ? supEl.files[0] : null;
      if (supFile) {
        const supForm = new FormData();
        supForm.append("suppliers_json", supFile);
        const supRes = await fetch("/api/suppliers/upload", { method: "POST", body: supForm });
        if (!supRes.ok) {
          let errData = {};
          try { errData = await supRes.json(); } catch (e) {}
          throw new Error(errData.detail || "Invalid suppliers JSON file.");
        }
      }
    }

    const res = await fetch("/api/analyze/stream", {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      let data = {};
      try { data = await res.json(); } catch (e) {}
      finishExecutionTimer("failed");
      const msg = data.error_message || data.detail || "Please enter a budget between LKR 1,000 and LKR 1,000,000.";
      handlePipelineExecutionEvent({ event_type: "error", error_message: msg });
      showGuardrailBanner("Please Check Your Budget", msg);
      return;
    }

    let finalPayload = null;
    await readSSEStream(res, (ev) => {
      if (ev.event_type === "final_result") {
        finalPayload = ev.payload;
      } else {
        handlePipelineExecutionEvent(ev);
      }
    });

    if (!finalPayload) {
      finishExecutionTimer("failed");
      handlePipelineExecutionEvent({ event_type: "error", error_message: "Execution stream closed before final result arrived." });
      showGuardrailBanner("Incomplete Execution", "The agent stream closed unexpectedly. Please retry.");
      return;
    }

    finishExecutionTimer("completed");
    renderExecutionMonitor();
    setExecutionPanelCollapsed(true);

    if (uploadedCustomInventoryThisRun) {
      customInventoryNeedsSync = false;
      hasSyncedCustomInventory = true;
    } else if (useSample) {
      hasSyncedCustomInventory = false;
    }
    if (uploadedCustomSalesThisRun) {
      customSalesNeedsSync = false;
      hasSyncedCustomSales = true;
    } else if (useSample) {
      hasSyncedCustomSales = false;
    }

    currentState = finalPayload.state;
    currentExpiryPromo = finalPayload.expiry_promo_whatsapp || "";
    updatePrivacyPill();
    renderDashboard(currentState);
    loadOrderHistory();
  } catch (err) {
    finishExecutionTimer("failed");
    handlePipelineExecutionEvent({ event_type: "error", error_message: err.message });
    showGuardrailBanner("Something went wrong", err.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = origHtml;
    refreshIcons();
  }
}

async function submitDecision(approved) {
  if (!currentState) return;
  hideGuardrailBanner();

  const noteInput = document.getElementById("input-replan-note");
  const saveRuleInput = document.getElementById("input-save-rule");
  const reason = noteInput.value.trim();
  const saveAsRule = Boolean(!approved && saveRuleInput && saveRuleInput.checked);

  if (!approved && !reason) {
    showGuardrailBanner("Tell Us What to Change", "Please write a short note in the box before clicking 'Update My Order'.");
    return;
  }

  const btnApprove = document.getElementById("btn-approve");
  const btnReplan = document.getElementById("btn-replan");
  if (btnApprove) btnApprove.disabled = true;
  if (btnReplan) btnReplan.disabled = true;
  try {
    const res = await fetch("/api/decision", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        thread_id: currentThreadId,
        approved: approved,
        rejection_reason: approved ? null : reason,
        save_as_rule: saveAsRule,
      }),
    });

    const data = await res.json();
    if (!res.ok) {
      showGuardrailBanner("Could Not Update Order", data.detail || "Please try again.");
      return;
    }

    if (data.guardrail_triggered) {
      showGuardrailBanner("Safety Check", data.guardrail_message || "That instruction could not be processed.");
    }

    currentState = data.state;
    renderDashboard(currentState);
    if (approved) {
      loadOrderHistory();
    }
    if (saveAsRule) {
      if (saveRuleInput) saveRuleInput.checked = false;
      loadMerchantRules();
    }
  } catch (err) {
    showGuardrailBanner("Connection Error", err.message);
  } finally {
    if (btnApprove) btnApprove.disabled = false;
    if (btnReplan) btnReplan.disabled = false;
  }
}

function fmtLKR(num) {
  return Number(num || 0).toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
}

function renderConfidenceBadge(level, score) {
  const norm = String(level || "").toUpperCase();
  if (!norm) return "";
  const style =
    norm === "HIGH"
      ? "bg-emerald-100 text-emerald-800"
      : norm === "MEDIUM"
      ? "bg-amber-100 text-amber-800"
      : norm === "LOW"
      ? "bg-rose-100 text-rose-800"
      : "bg-slate-100 text-slate-600";
  const pctText = score !== undefined && score !== null ? ` ${Number(score)}%` : "";
  return `<span class="inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-bold ${style}">${escapedUserText(norm)}${escapedUserText(pctText)}</span>`;
}

function renderAuditBanner(auditReport) {
  const box = document.getElementById("audit-banner-box");
  if (!box) return;
  if (!auditReport || !auditReport.status) {
    box.classList.add("hidden");
    box.innerHTML = "";
    return;
  }
  const status = String(auditReport.status);
  const checks = auditReport.checks || [];
  const palette =
    status === "CRITICAL_FLAGS"
      ? "bg-rose-50 border-rose-200 text-rose-900"
      : status === "WARNINGS"
      ? "bg-amber-50 border-amber-200 text-amber-900"
      : "bg-emerald-50 border-emerald-200 text-emerald-900";
  const pillStyle =
    status === "CRITICAL_FLAGS"
      ? "bg-rose-100 text-rose-800"
      : status === "WARNINGS"
      ? "bg-amber-100 text-amber-800"
      : "bg-emerald-100 text-emerald-800";

  const statusLabel =
    status === "CRITICAL_FLAGS"
      ? "Action Needed"
      : status === "WARNINGS"
      ? "Review Note"
      : "All Clear";

  const checksHtml =
    checks.length === 0
      ? `<p class="text-xs opacity-90">Everything looks good — ready for your approval.</p>`
      : `<ul class="space-y-1 text-xs list-disc pl-4">${checks
          .map((c) => {
            const sevLabel = c.severity === "CRITICAL" ? "Important" : "Note";
            return `<li><span class="font-bold">${escapedUserText(sevLabel)}:</span> ${escapedUserText(c.message)}</li>`;
          })
          .join("")}</ul>`;

  const fmtWholeLKR = (n) => Number(Math.round(Number(n || 0))).toLocaleString("en-US");
  const guidance = auditReport.budget_guidance || null;
  const hasBudgetWarning =
    guidance &&
    (Number(guidance.unallocated_feasible_count || 0) > 0 ||
      checks.some((c) => c.code === "budget_concentration" || c.code === "budget_shortfall"));
  const guidanceHtml = hasBudgetWarning
    ? `<div class="grid grid-cols-1 sm:grid-cols-3 gap-2 pt-2 border-t border-current/15 text-[11px]">
         <div class="bg-white/70 rounded-lg px-2.5 py-1.5">
           <div class="opacity-75 font-medium">Minimum Safe Spend</div>
           <div class="font-bold">LKR ${escapedUserText(fmtWholeLKR(guidance.recommended_item_budget_lkr))}</div>
         </div>
         <div class="bg-white/70 rounded-lg px-2.5 py-1.5">
           <div class="opacity-75 font-medium">Add 1 More / All Minimums</div>
           <div class="font-bold">LKR ${escapedUserText(fmtWholeLKR(guidance.min_unlock_next_budget_lkr))} / LKR ${escapedUserText(fmtWholeLKR(guidance.min_moq_all_deficits_budget_lkr))}</div>
         </div>
         <div class="bg-white/70 rounded-lg px-2.5 py-1.5">
           <div class="opacity-75 font-medium">Full Restock (${escapedUserText(String(Number(guidance.unallocated_feasible_count || 0)))} left out)</div>
           <div class="font-bold">LKR ${escapedUserText(fmtWholeLKR(guidance.full_horizon_budget_lkr))}</div>
         </div>
       </div>`
    : "";

  box.className = `rounded-2xl border p-4 space-y-2 shadow-sm ${palette}`;
  box.innerHTML = `
    <div class="flex items-center justify-between gap-2">
      <span class="text-xs font-bold uppercase tracking-wide">Order Check</span>
      <span class="px-2.5 py-0.5 rounded-full text-[11px] font-bold ${pillStyle}">${escapedUserText(statusLabel)}</span>
    </div>
    ${checksHtml}
    ${guidanceHtml}`;
}

function renderAppliedRulesBox(appliedRules) {
  const box = document.getElementById("applied-rules-box");
  if (!box) return;
  const rules = appliedRules || [];
  if (rules.length === 0) {
    box.classList.add("hidden");
    box.innerHTML = "";
    return;
  }
  box.classList.remove("hidden");
  box.innerHTML = `
    <div class="flex items-center justify-between">
      <span class="text-xs font-bold uppercase tracking-wide text-indigo-900">Active Standing Rules Applied (${Number(rules.length)})</span>
    </div>
    <div class="flex flex-wrap gap-1.5">
      ${rules
        .map(
          (r) =>
            `<span class="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-white border border-indigo-200 text-[11px] text-indigo-900"><strong class="font-bold">${escapedUserText(r.sku_id)}</strong>: ${escapedUserText(r.detail || r.action)}</span>`
        )
        .join("")}
    </div>`;
}

function renderCalibrationNotesBox(calibrationNotes) {
  const box = document.getElementById("calibration-notes-box");
  if (!box) return;
  const notes = (calibrationNotes || []).filter((n) => n && typeof n === "object");
  if (notes.length === 0) {
    box.classList.add("hidden");
    box.innerHTML = "";
    return;
  }
  box.classList.remove("hidden");
  box.innerHTML = `
    <div class="flex items-center justify-between">
      <span class="text-xs font-bold uppercase tracking-wide text-sky-900">Demand Calibration Applied (${Number(notes.length)})</span>
    </div>
    <div class="flex flex-wrap gap-1.5">
      ${notes
        .map((n) => {
          const mult = Number(n.multiplier ?? 1).toFixed(2);
          const samples = Number(n.samples ?? 0);
          const baseUnits = Number(n.base_units ?? 0);
          const calUnits = Number(n.calibrated_units ?? 0);
          const productName = escapedUserText(n.product_name || n.sku_id);
          const skuId = escapedUserText(n.sku_id);
          const direction = escapedUserText(n.direction);
          const message = escapedUserText(n.message);
          return `<span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-white border border-sky-200 text-[11px] text-sky-900" title="${message}"><strong class="font-bold">${productName}</strong> (${skuId}) ${mult}x [${direction}] · ${baseUnits} &rarr; ${calUnits} units (${samples} approvals)</span>`;
        })
        .join("")}
    </div>`;
}

function renderReconciliationBanner(recon) {
  const box = document.getElementById("reconciliation-banner");
  if (!box) return;
  const flags = (recon && Array.isArray(recon.flags)) ? recon.flags : [];
  if (flags.length === 0) {
    box.classList.add("hidden");
    box.innerHTML = "";
    return;
  }
  const flagLabels = {
    NO_SUPPLIER_FOUND: "No supplier linked",
    NOT_IN_INVENTORY: "Not in inventory",
    POSSIBLE_SKU_MISMATCH: "Name mismatch",
  };
  const counts = recon.counts || {};
  const summaryParts = [];
  if (counts.NO_SUPPLIER_FOUND) summaryParts.push(`${counts.NO_SUPPLIER_FOUND} without supplier`);
  if (counts.NOT_IN_INVENTORY) summaryParts.push(`${counts.NOT_IN_INVENTORY} not in stock list`);
  if (counts.POSSIBLE_SKU_MISMATCH) summaryParts.push(`${counts.POSSIBLE_SKU_MISMATCH} name mismatch`);
  box.classList.remove("hidden");
  box.innerHTML = `
    <div class="text-xs font-bold text-amber-900">Supplier &amp; Stock Check (${escapedUserText(summaryParts.join(", "))})</div>
    <ul class="list-disc pl-4 space-y-0.5 text-xs text-amber-800">
      ${flags.slice(0, 6).map((f) => `<li><strong>${escapedUserText(flagLabels[f.flag] || f.flag)}</strong>: ${escapedUserText(f.message)}</li>`).join("")}
    </ul>`;
}

function renderDashboard(state) {
  const deficits = state.deficits || [];
  const overstock = state.overstock_items || [];
  const trends = state.demand_trends || [];
  const expiry = state.expiry_alerts || [];
  const profit = state.profitability_report || [];
  const items = state.optimized_items || [];
  const budget = state.budget_lkr || 30000;
  const spent = state.total_allocated_cost || 0;
  const po = state.final_purchase_order || {};
  const isApproved = state.is_approved || po.status === "APPROVED";
  const auditReport = state.audit_report || po.audit_report || null;
  const appliedRules = state.applied_rules || [];
  const calibrationNotes = state.calibration_notes || [];

  updateOrderStatusHeader(isApproved);
  renderAppliedRulesBox(appliedRules);
  renderCalibrationNotesBox(calibrationNotes);
  renderReconciliationBanner(state.reconciliation);
  renderAuditBanner(auditReport);

  // 1. Update 4 Summary Cards
  document.getElementById("kpi-spent").innerText = `LKR ${Number(spent).toLocaleString()}`;
  document.getElementById("kpi-remaining").innerText = `LKR ${fmtLKR(budget - spent)} left from LKR ${Number(budget).toLocaleString()}`;

  document.getElementById("kpi-deficits").innerText = `${deficits.length} Products`;
  const critCount = deficits.filter((d) => d.urgency === "CRITICAL").length;
  document.getElementById("kpi-critical").innerText = `${critCount} urgent (< 2 days left)`;

  document.getElementById("kpi-expiry").innerText = `${expiry.length} Products`;
  const expiryLoss = expiry.reduce((acc, e) => acc + (e.estimated_loss_lkr || 0), 0);
  document.getElementById("kpi-expiry-sub").innerText = `Save LKR ${Number(expiryLoss).toLocaleString()} with discounts`;

  const lowMarginCount = profit.filter((p) => p.is_low_profitability).length;
  document.getElementById("kpi-lowmargin").innerText = `${lowMarginCount} Products`;

  // 2. Update Tab 1: Next Order
  document.getElementById("rationale-text").innerText =
    state.agent_rationale || "Your shopping list is ready and fits strictly within your budget.";
  document.getElementById("po-id-label").innerText = po.po_id || "Draft Order";

  const statusPill = document.getElementById("po-status-pill");
  const dlBox = document.getElementById("download-actions");
  const waOrdersBox = document.getElementById("whatsapp-orders-box");
  whatsappSupplierMessages = po.whatsapp_supplier_messages || [];
  if (isApproved) {
    statusPill.innerText = "Approved & Ready";
    statusPill.className = "px-2.5 py-0.5 rounded-full text-xs font-bold bg-emerald-100 text-emerald-800";
    dlBox.classList.remove("hidden");
    if (waOrdersBox) {
      waOrdersBox.innerHTML = whatsappSupplierMessages
        .map(
          (msgObj, idx) => `
          <button type="button" onclick="copySupplierWhatsAppOrder(${idx}, this)"
            class="w-full py-2 px-3 rounded-lg bg-emerald-50 hover:bg-emerald-100 border border-emerald-200 text-xs font-semibold text-emerald-800 flex items-center justify-center gap-1.5 transition">
            <i data-lucide="message-square" class="w-3.5 h-3.5"></i>
            <span>Copy WhatsApp Order — ${escapedUserText(msgObj.supplier_name)}</span>
          </button>`
        )
        .join("");
    }
  } else {
    statusPill.innerText = "Waiting for Approval";
    statusPill.className = "px-2.5 py-0.5 rounded-full text-xs font-bold bg-amber-100 text-amber-800";
    dlBox.classList.add("hidden");
    if (waOrdersBox) waOrdersBox.innerHTML = "";
  }

  const pct = budget > 0 ? Math.min(100, ((spent / budget) * 100).toFixed(1)) : 0;
  document.getElementById("budget-bar-label").innerText = `LKR ${fmtLKR(spent)} of LKR ${fmtLKR(budget)} (${pct}%)`;
  document.getElementById("budget-bar-fill").style.width = `${pct}%`;

  const quotes = state.supplier_quotes || [];
  const poBody = document.getElementById("po-table-body");
  if (items.length === 0) {
    poBody.innerHTML = `<tr><td colspan="5" class="py-6 text-center text-slate-400">No items selected.</td></tr>`;
  } else {
    poBody.innerHTML = items
      .map((item) => {
        const oosCheaper = quotes.find(
          (q) =>
            String(q.sku_id) === String(item.sku_id) &&
            String(q.supplier_id) !== String(item.supplier_id) &&
            !q.in_stock &&
            Number(q.unit_price_lkr || 0) <= Number(item.unit_price_lkr || 0)
        );
        const note = oosCheaper
          ? `<span class="ml-2 px-2 py-0.5 text-[10px] rounded-full bg-amber-100 text-amber-800 font-semibold">Switched: ${escapedUserText(oosCheaper.supplier_name || oosCheaper.supplier_id)} out of stock</span>`
          : "";
        const confPill = renderConfidenceBadge(item.confidence_level, item.confidence_score);
        return `
        <tr class="hover:bg-slate-50">
          <td class="py-3 px-4 font-semibold text-slate-900">
            <div class="flex flex-wrap items-center gap-1.5">
              <span>${escapedUserText(item.product_name)}</span>
              ${confPill}
            </div>
          </td>
          <td class="py-3 px-4 text-slate-600">${escapedUserText(item.supplier_name)}${note}</td>
          <td class="py-3 px-4 text-right font-bold text-slate-900">
            <span>${item.units_ordered} units</span>
            <button type="button" onclick="prefillOrderAdjust('${escapedUserText(item.product_name)}', ${Number(item.units_ordered)})" class="ml-1.5 text-[10px] font-semibold text-blue-600 hover:underline">Adjust</button>
          </td>
          <td class="py-3 px-4 text-right text-slate-600">LKR ${fmtLKR(item.unit_price_lkr)}</td>
          <td class="py-3 px-4 text-right font-bold text-emerald-700">LKR ${fmtLKR(item.total_cost_lkr)}</td>
        </tr>`;
      })
      .join("");
  }

  // 3. Update Tab 3: Stock & Demand
  const defBody = document.getElementById("deficits-table-body");
  if (deficits.length === 0) {
    defBody.innerHTML = `<tr><td colspan="8" class="py-6 text-center text-slate-400">No low-stock deficits detected.</td></tr>`;
  } else {
    defBody.innerHTML = deficits
      .map((d) => {
        const urgBadge =
          d.urgency === "CRITICAL"
            ? `<span class="px-2.5 py-0.5 rounded-full text-[11px] font-bold bg-rose-100 text-rose-700">Urgent</span>`
            : `<span class="px-2.5 py-0.5 rounded-full text-[11px] font-bold bg-amber-100 text-amber-700">Low Stock</span>`;
        const rng = d.projected_7d_range;
        const rangeText =
          rng && rng.min != null && rng.max != null
            ? `${Number(rng.min)}–${Number(rng.max)} units`
            : "—";
        const confBadge = renderConfidenceBadge(d.confidence_level || "N/A", d.confidence_score);
        return `
        <tr class="hover:bg-slate-50">
          <td class="py-3 px-4 font-semibold text-slate-900">${escapedUserText(d.product_name)}</td>
          <td class="py-3 px-4 text-right text-slate-700">${d.current_stock} units</td>
          <td class="py-3 px-4 text-right text-slate-600">${d.daily_velocity} / day</td>
          <td class="py-3 px-4 text-right font-bold ${d.days_left <= 2 ? "text-rose-600" : "text-slate-800"}">${d.days_left} days</td>
          <td class="py-3 px-4 text-right font-bold text-blue-700">${d.units_needed} units</td>
          <td class="py-3 px-4 text-right text-slate-600">${escapedUserText(rangeText)}</td>
          <td class="py-3 px-4 text-center">${confBadge}</td>
          <td class="py-3 px-4 text-center">${urgBadge}</td>
        </tr>`;
      })
      .join("");
  }

  const demBody = document.getElementById("demand-table-body");
  demBody.innerHTML = trends
    .map((t) => {
      const dirBadge =
        t.trend_direction === "INCREASING"
          ? `<span class="px-2.5 py-0.5 rounded-full text-[11px] font-bold bg-emerald-100 text-emerald-700">Up +${t.wow_change_pct}%</span>`
          : t.trend_direction === "DECREASING"
          ? `<span class="px-2.5 py-0.5 rounded-full text-[11px] font-bold bg-amber-100 text-amber-700">Down ${t.wow_change_pct}%</span>`
          : `<span class="px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-slate-100 text-slate-600">Steady</span>`;
      return `
      <tr class="hover:bg-slate-50">
        <td class="py-3 px-4 font-semibold text-slate-900">${escapedUserText(t.product_name)}</td>
        <td class="py-3 px-4 text-right">${dirBadge}</td>
        <td class="py-3 px-4 text-right font-bold text-slate-800">${t.forecast_7d_units} units</td>
        <td class="py-3 px-4 text-right font-bold text-slate-800">${t.forecast_30d_units} units</td>
        <td class="py-3 px-4 text-slate-600">${escapedUserText(t.agent_insight)}</td>
      </tr>`;
    })
    .join("");

  const tiedCash = overstock.reduce((acc, o) => acc + (o.tied_up_capital_lkr || 0), 0);
  document.getElementById("overstock-summary-badge").innerText = `LKR ${fmtLKR(tiedCash)} tied up in extra stock`;
  const ovBody = document.getElementById("overstock-table-body");
  ovBody.innerHTML = overstock
    .map(
      (o) => `
      <tr class="hover:bg-slate-50">
        <td class="py-3 px-4 font-semibold text-slate-900">${escapedUserText(o.product_name)}</td>
        <td class="py-3 px-4 text-right text-slate-700">${o.current_stock} units</td>
        <td class="py-3 px-4 text-right font-bold text-amber-700">+${o.excess_units} extra</td>
        <td class="py-3 px-4 text-right font-bold text-rose-600">LKR ${fmtLKR(o.tied_up_capital_lkr)}</td>
        <td class="py-3 px-4 text-slate-600">${escapedUserText(o.recommendation)}</td>
      </tr>`
    )
    .join("");

  // 4. Update Tab 4: Expiry & Discounts
  const expCards = document.getElementById("expiry-cards-container");
  expCards.innerHTML = expiry
    .map((e) => {
      const isExpired = e.days_to_expiry <= 0;
      const boxStyle = isExpired ? "bg-rose-50 border-rose-200" : "bg-orange-50 border-orange-200";
      const badgeStyle = isExpired ? "bg-rose-100 text-rose-800" : "bg-orange-100 text-orange-800";
      const statusText = isExpired ? "Already Expired" : `Expires in ${e.days_to_expiry} day(s)`;
      return `
      <div class="rounded-2xl border ${boxStyle} p-4 space-y-2 shadow-sm">
        <div class="flex items-center justify-between">
          <span class="text-sm font-bold text-slate-900">${escapedUserText(e.product_name)}</span>
          <span class="px-2.5 py-0.5 rounded-full text-xs font-bold ${badgeStyle}">${statusText}</span>
        </div>
        <p class="text-xs text-slate-700 leading-relaxed">${escapedUserText(e.agent_recommendation)}</p>
        <div class="text-xs font-semibold text-orange-900">💡 Tip: ${escapedUserText(e.promotional_bundle)}</div>
      </div>`;
    })
    .join("");

  const expBody = document.getElementById("expiry-table-body");
  expBody.innerHTML = expiry
    .map((e) => {
      const statusText = e.days_to_expiry <= 0 ? "Expired" : `${e.days_to_expiry} day(s) left`;
      return `
      <tr class="hover:bg-slate-50">
        <td class="py-3 px-4 font-semibold text-slate-900">${escapedUserText(e.product_name)}</td>
        <td class="py-3 px-4 text-slate-600">${escapedUserText(e.expiry_date)}</td>
        <td class="py-3 px-4 text-center font-bold ${e.days_to_expiry <= 1 ? "text-rose-600" : "text-orange-600"}">${statusText}</td>
        <td class="py-3 px-4 text-right font-bold text-emerald-700">${e.recommended_discount_pct}% Off</td>
        <td class="py-3 px-4 text-right font-semibold text-slate-800">LKR ${fmtLKR(e.discounted_price_lkr)}</td>
        <td class="py-3 px-4 text-right font-bold text-rose-600">LKR ${fmtLKR(e.estimated_loss_lkr)}</td>
        <td class="py-3 px-4 text-slate-600">${escapedUserText(e.promotional_bundle)}</td>
      </tr>`;
    })
    .join("");

  // 5. Update Tab 5: Profit & Prices
  const lowProfitItems = profit.filter((p) => p.is_low_profitability);
  document.getElementById("pricing-alerts-container").innerHTML = lowProfitItems
    .map(
      (p) => `
      <div class="rounded-2xl border border-purple-200 bg-purple-50 p-4 space-y-1.5 shadow-sm">
        <div class="flex items-center justify-between">
          <span class="text-sm font-bold text-slate-900">${escapedUserText(p.product_name)}</span>
          <span class="px-2.5 py-0.5 rounded-full text-xs font-bold bg-purple-100 text-purple-800">Low Profit: ${p.profit_margin_pct}%</span>
        </div>
        <p class="text-xs text-slate-700 leading-relaxed">${escapedUserText(p.agent_pricing_advice)}</p>
      </div>`
    )
    .join("");

  const profBody = document.getElementById("profit-table-body");
  profBody.innerHTML = profit
    .map(
      (p) => `
      <tr class="hover:bg-slate-50">
        <td class="py-3 px-4 font-semibold text-slate-900">${escapedUserText(p.product_name)}</td>
        <td class="py-3 px-4 text-right text-slate-600">LKR ${fmtLKR(p.unit_cost_lkr)}</td>
        <td class="py-3 px-4 text-right font-semibold text-slate-900">LKR ${fmtLKR(p.selling_price_lkr)}</td>
        <td class="py-3 px-4 text-right font-bold text-emerald-700">+LKR ${fmtLKR(p.unit_profit_lkr)}</td>
        <td class="py-3 px-4 text-right font-bold ${p.is_low_profitability ? "text-rose-600" : "text-emerald-700"}">${p.profit_margin_pct}%</td>
        <td class="py-3 px-4 text-right font-bold text-blue-700">LKR ${fmtLKR(p.recommended_selling_price_lkr)}</td>
      </tr>`
    )
    .join("");

  refreshIcons();
}

function downloadPO(format) {
  if (!currentState || !currentState.final_purchase_order) return;
  const po = currentState.final_purchase_order;
  const filename = `${po.po_id || "PO-StockWise"}.${format}`;
  const content = format === "md" ? po.markdown_report || "" : JSON.stringify(po, null, 2);
  const mime = format === "md" ? "text/markdown" : "application/json";

  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function formatChatMarkdown(text) {
  const escaped = (text || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
  return escaped
    .replace(/\*\*(.*?)\*\*/g, "<strong class='text-slate-900 font-bold'>$1</strong>")
    .replace(/\*(.*?)\*/g, "<em class='text-slate-600'>$1</em>")
    .replace(/\n/g, "<br/>");
}

function renderPendingReceiptCard(cardId, pendingReceipt) {
  const items = Array.isArray(pendingReceipt.items) ? pendingReceipt.items : [];
  const rowsHtml = items.length === 0
    ? `<div class="text-xs text-slate-500 py-2">No line items found on this purchase order.</div>`
    : items
        .map((item, idx) => {
          const stored = Math.max(0, parseInt(item.current_stock ?? 0, 10) || 0);
          const ordered = Math.max(0, parseInt(item.units_ordered ?? 0, 10) || 0);
          const soldDefault = Math.max(0, parseInt(item.sold_since_order ?? 0, 10) || 0);
          const recvDefault = Math.max(0, parseInt(item.received_qty ?? ordered, 10) || 0);
          const projected = Math.max(0, stored - soldDefault + recvDefault);
          return `
            <div class="p-2.5 rounded-xl bg-white border border-slate-200 space-y-2" data-receipt-row="${idx}">
              <div class="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div class="font-bold text-slate-900 text-xs">${escapedUserText(item.product_name || item.sku_id)}</div>
                  <div class="text-[11px] text-slate-500">SKU: ${escapedUserText(item.sku_id)} · Stored: <strong>${stored}</strong> · Ordered: <strong>${ordered}</strong></div>
                </div>
                <div class="text-xs font-semibold text-slate-700">
                  New Stock: <span data-receipt-projected-idx="${idx}" class="font-bold text-emerald-700">${projected} units</span>
                </div>
              </div>
              <div class="grid grid-cols-2 gap-2">
                <label class="block text-[11px] text-slate-600">
                  <span class="block font-semibold mb-0.5">Sold Since Order</span>
                  <input type="number" min="0" step="1" value="${soldDefault}"
                    data-receipt-input="sold" data-item-idx="${idx}"
                    class="receipt-qty-input w-full px-2.5 py-1.5 bg-slate-50 border border-slate-300 rounded-lg text-xs text-slate-900 focus:outline-none focus:border-blue-600 focus:bg-white" />
                </label>
                <label class="block text-[11px] text-slate-600">
                  <span class="block font-semibold mb-0.5">Received Qty</span>
                  <input type="number" min="0" step="1" value="${recvDefault}"
                    data-receipt-input="received" data-item-idx="${idx}"
                    class="receipt-qty-input w-full px-2.5 py-1.5 bg-slate-50 border border-slate-300 rounded-lg text-xs text-slate-900 focus:outline-none focus:border-blue-600 focus:bg-white" />
                </label>
              </div>
            </div>`;
        })
        .join("");

  return `
    <div id="${escapedUserText(cardId)}" class="mt-3 p-3.5 rounded-xl bg-slate-50 border border-slate-200 space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div class="text-xs font-bold text-slate-900">Confirm Order Receipt: ${escapedUserText(pendingReceipt.po_id)}</div>
          <div class="text-[11px] text-slate-500">Created: ${escapedUserText(pendingReceipt.created_at || "N/A")}</div>
        </div>
        <span data-receipt-badge="${escapedUserText(cardId)}" class="px-2 py-0.5 rounded-full text-[10px] font-bold bg-emerald-100 text-emerald-800">${escapedUserText(pendingReceipt.status || "APPROVED")}</span>
      </div>
      <div class="space-y-2">${rowsHtml}</div>
      <div data-receipt-status="${escapedUserText(cardId)}" class="hidden rounded-lg px-3 py-2 text-xs font-semibold"></div>
      <button type="button" data-receipt-confirm="${escapedUserText(cardId)}"
        class="w-full py-2 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white font-bold text-xs shadow-sm transition flex items-center justify-center gap-1.5">
        Confirm Receipt &amp; Update Stock
      </button>
    </div>`;
}

function wirePendingReceiptCard(cardEl, cardId, pendingReceipt) {
  if (!cardEl || !pendingReceipt) return;
  const items = Array.isArray(pendingReceipt.items) ? pendingReceipt.items : [];

  const updateRowPreview = (idx) => {
    const item = items[idx];
    if (!item) return;
    const stored = Math.max(0, parseInt(item.current_stock ?? 0, 10) || 0);
    const soldEl = cardEl.querySelector(`input[data-receipt-input="sold"][data-item-idx="${idx}"]`);
    const recvEl = cardEl.querySelector(`input[data-receipt-input="received"][data-item-idx="${idx}"]`);
    const projEl = cardEl.querySelector(`[data-receipt-projected-idx="${idx}"]`);
    const sold = Math.max(0, parseInt((soldEl && soldEl.value) || "0", 10) || 0);
    const received = Math.max(0, parseInt((recvEl && recvEl.value) || "0", 10) || 0);
    const projected = Math.max(0, stored - sold + received);
    if (projEl) {
      projEl.innerText = `${projected} units`;
    }
  };

  cardEl.querySelectorAll("input.receipt-qty-input").forEach((inputEl) => {
    inputEl.addEventListener("input", () => {
      const idx = parseInt(inputEl.dataset.itemIdx || "-1", 10);
      if (idx >= 0) updateRowPreview(idx);
    });
  });

  const confirmBtn = cardEl.querySelector(`[data-receipt-confirm="${cardId}"]`);
  if (confirmBtn) {
    confirmBtn.addEventListener("click", () => confirmOrderReceipt(cardId));
  }
}

async function confirmOrderReceipt(cardId) {
  const pendingReceipt = pendingReceiptsByCardId.get(cardId);
  const cardEl = document.getElementById(cardId);
  if (!pendingReceipt || !cardEl) return;

  const statusEl = cardEl.querySelector(`[data-receipt-status="${cardId}"]`);
  const confirmBtn = cardEl.querySelector(`[data-receipt-confirm="${cardId}"]`);
  const badgeEl = cardEl.querySelector(`[data-receipt-badge="${cardId}"]`);
  const inputs = Array.from(cardEl.querySelectorAll("input.receipt-qty-input"));
  const items = Array.isArray(pendingReceipt.items) ? pendingReceipt.items : [];

  const showCardStatus = (msg, isError) => {
    if (!statusEl) return;
    statusEl.className = isError
      ? "rounded-lg px-3 py-2 text-xs font-semibold bg-rose-50 border border-rose-200 text-rose-700"
      : "rounded-lg px-3 py-2 text-xs font-semibold bg-sky-50 border border-sky-200 text-sky-800";
    statusEl.innerText = msg;
    statusEl.classList.remove("hidden");
  };

  const adjustments = [];
  for (let idx = 0; idx < items.length; idx++) {
    const item = items[idx];
    const soldEl = cardEl.querySelector(`input[data-receipt-input="sold"][data-item-idx="${idx}"]`);
    const recvEl = cardEl.querySelector(`input[data-receipt-input="received"][data-item-idx="${idx}"]`);
    const soldNum = Number((soldEl && soldEl.value !== "") ? soldEl.value : "0");
    const recvNum = Number((recvEl && recvEl.value !== "") ? recvEl.value : "0");
    if (!Number.isInteger(soldNum) || soldNum < 0 || !Number.isInteger(recvNum) || recvNum < 0) {
      showCardStatus("Sold Since Order and Received Qty must be non-negative whole numbers.", true);
      return;
    }
    adjustments.push({
      sku_id: String(item.sku_id),
      sold_since_order: soldNum,
      received_qty: recvNum,
    });
  }

  inputs.forEach((inp) => { inp.disabled = true; });
  if (confirmBtn) {
    confirmBtn.disabled = true;
    confirmBtn.innerText = "Confirming Receipt...";
  }
  if (statusEl) statusEl.classList.add("hidden");

  try {
    const res = await fetch(`/api/orders/${encodeURIComponent(pendingReceipt.po_id)}/receive`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items: adjustments }),
    });
    const data = await res.json();
    if (!res.ok) {
      inputs.forEach((inp) => { inp.disabled = false; });
      if (confirmBtn) {
        confirmBtn.disabled = false;
        confirmBtn.innerText = "Confirm Receipt & Update Stock";
      }
      const detail = Array.isArray(data.detail)
        ? data.detail.map((d) => d.msg).join("; ")
        : (data.detail || "Could not confirm order receipt.");
      showCardStatus(detail, true);
      return;
    }

    if (badgeEl) {
      badgeEl.innerText = "RECEIVED";
      badgeEl.className = "px-2 py-0.5 rounded-full text-[10px] font-bold bg-sky-100 text-sky-800";
    }
    if (confirmBtn) {
      confirmBtn.disabled = true;
      confirmBtn.className = "w-full py-2 px-3 rounded-lg bg-slate-200 text-slate-600 font-bold text-xs cursor-not-allowed flex items-center justify-center gap-1.5";
      confirmBtn.innerText = "Confirmed & Stock Updated";
    }
    showCardStatus(`Order ${data.po_id} marked RECEIVED (${data.received_at}). Live inventory updated.`, false);

    const updatedSummary = (data.updated_items || [])
      .map((it) => `- **${it.product_name} (${it.sku_id})**: ${it.before_stock} -> **${it.after_stock}** units (sold ${it.sold_since_order}, received ${it.received_qty})`)
      .join("\n");
    const confirmReply = `Confirmed receipt of **${data.po_id}** (${data.received_at}).${updatedSummary ? "\n" + updatedSummary : ""}`;
    appendChatBubble("assistant", confirmReply, false, null);
    chatHistory.push({ role: "assistant", content: confirmReply });

    await loadOrderHistory();
    await runAnalysis();
  } catch (err) {
    inputs.forEach((inp) => { inp.disabled = false; });
    if (confirmBtn) {
      confirmBtn.disabled = false;
      confirmBtn.innerText = "Confirm Receipt & Update Stock";
    }
    showCardStatus(`Connection error confirming receipt: ${err.message}`, true);
  }
}

function renderCsvExportCard(csvExport) {
  if (!csvExport || typeof csvExport !== "object") return "";
  const invCount = Number(csvExport.inventory_count ?? 0);
  const salesCount = Number(csvExport.sales_count ?? 0);
  const asOf = escapedUserText(csvExport.as_of || "");
  const isSafeRelativeExportUrl = (url) =>
    typeof url === "string" && url.startsWith("/api/export/") && !url.startsWith("//");
  const rawInvUrl = isSafeRelativeExportUrl(csvExport.inventory_url) ? csvExport.inventory_url : "";
  const rawSalesUrl = isSafeRelativeExportUrl(csvExport.sales_url) ? csvExport.sales_url : "";
  const invUrl = rawInvUrl ? escapedUserText(rawInvUrl) : "";
  const salesUrl = rawSalesUrl ? escapedUserText(rawSalesUrl) : "";

  const invAction = invUrl
    ? `<a href="${invUrl}" download="inventory_live.csv"
         class="flex-1 py-2 px-3 rounded-lg bg-sky-600 hover:bg-sky-700 text-white font-bold text-xs shadow-sm transition flex items-center justify-center gap-1.5">
         Download inventory_live.csv
       </a>`
    : `<span class="flex-1 py-2 px-3 rounded-lg bg-slate-200 text-slate-500 font-semibold text-xs flex items-center justify-center cursor-not-allowed">
         Inventory CSV Empty (Unavailable)
       </span>`;

  const salesAction = salesUrl
    ? `<a href="${salesUrl}" download="sales_live.csv"
         class="flex-1 py-2 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white font-bold text-xs shadow-sm transition flex items-center justify-center gap-1.5">
         Download sales_live.csv
       </a>`
    : `<span class="flex-1 py-2 px-3 rounded-lg bg-slate-200 text-slate-500 font-semibold text-xs flex items-center justify-center cursor-not-allowed">
         Sales CSV Empty (Unavailable)
       </span>`;

  return `
    <div class="mt-3 p-3.5 rounded-xl bg-slate-50 border border-slate-200 space-y-2.5">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="text-xs font-bold text-slate-900">Live CSV Export Snapshot</div>
        <span class="px-2 py-0.5 rounded-full text-[10px] font-bold bg-sky-100 text-sky-800">0 Cloud Bytes</span>
      </div>
      <div class="text-[11px] text-slate-600">
        As of: <strong>${asOf}</strong> · Inventory: <strong>${escapedUserText(String(invCount))}</strong> SKU rows · Sales: <strong>${escapedUserText(String(salesCount))}</strong> rows
      </div>
      <div class="flex flex-col sm:flex-row gap-2">
        ${invAction}
        ${salesAction}
      </div>
    </div>`;
}

function renderChatExecutionSection(steps, isRunning, isExpanded, modelMeta) {
  if (!steps || steps.length === 0) return "";
  const totalMs = steps.reduce((acc, s) => acc + Number(s.duration_ms || 0), 0);
  const statusGlyph = (st) => {
    if (st === "completed") return `<i data-lucide="check-circle-2" class="w-3.5 h-3.5 text-emerald-600 shrink-0"></i>`;
    if (st === "running") return `<span class="inline-block w-3 h-3 border-2 border-blue-600 border-t-transparent rounded-full animate-spin shrink-0"></span>`;
    if (st === "failed" || st === "blocked") return `<i data-lucide="alert-circle" class="w-3.5 h-3.5 text-rose-600 shrink-0"></i>`;
    return `<i data-lucide="clock" class="w-3.5 h-3.5 text-slate-400 shrink-0"></i>`;
  };
  const headerLabel = isRunning
    ? `AI Execution (${steps.filter((s) => s.status === "completed").length}/${steps.length} steps)`
    : `AI Execution · ${steps.length} tool${steps.length === 1 ? "" : "s"} · ${totalMs.toFixed(0)} ms`;

  const listHtml = isExpanded
    ? `<div class="mt-2 pt-2 border-t border-slate-200 space-y-1.5">
         ${steps
           .map(
             (s) => `
             <div class="flex items-start justify-between gap-2 text-[11px]">
               <div class="flex items-start gap-1.5 min-w-0">
                 <div class="mt-0.5">${statusGlyph(s.status)}</div>
                 <div class="min-w-0">
                   <div class="font-medium text-slate-800">${escapedUserText(s.title || s.tool_name)} <code class="font-mono text-[10px] text-slate-500">(${escapedUserText(s.tool_name)})</code></div>
                   <div class="text-slate-500 truncate">${escapedUserText(s.detail || s.description || "")}</div>
                 </div>
               </div>
               <span class="font-mono text-[10px] text-slate-500 shrink-0 tabular-nums">${s.duration_ms !== null && s.duration_ms !== undefined ? `${Number(s.duration_ms).toFixed(1)} ms` : s.status}</span>
             </div>`
           )
           .join("")}
       </div>`
    : "";

  const metaFooter = modelMeta
    ? `<div class="mt-2 pt-2 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-[10px] text-slate-500">
         <span>${escapedUserText(modelMeta.provider || "Local")} · <code class="font-mono">${escapedUserText(modelMeta.model || "deterministic")}</code> · ${modelMeta.isLive ? '<strong class="text-emerald-700">LIVE</strong>' : '<strong class="text-slate-600">OFFLINE</strong>'}</span>
         <span class="tabular-nums">${
           modelMeta.usage && modelMeta.usage.usage_available
             ? `In ${Number(modelMeta.usage.input_tokens).toLocaleString()} · Out ${Number(modelMeta.usage.output_tokens).toLocaleString()} · Total ${Number(modelMeta.usage.total_tokens).toLocaleString()}`
             : "Usage unavailable"
         }</span>
       </div>`
    : "";

  return `
    <div class="mb-2.5 rounded-lg border border-slate-200 bg-slate-50/80 px-3 py-2">
      <button type="button" data-chat-exec-toggle="true" class="w-full flex items-center justify-between gap-2 text-left text-[11px] font-semibold text-slate-700 hover:text-slate-900">
        <span class="inline-flex items-center gap-1.5">
          <i data-lucide="activity" class="w-3.5 h-3.5 text-blue-600"></i>
          <span>${escapedUserText(headerLabel)}</span>
        </span>
        <span class="text-[10px] font-medium text-blue-600">${isExpanded ? "Hide steps" : "Inspect tools"}</span>
      </button>
      ${listHtml}
      ${metaFooter}
    </div>`;
}

let addActionCardCounter = 0;

function prefillOrderAdjust(productName, currentQty) {
  const noteInput = document.getElementById("input-replan-note");
  if (!noteInput) return;
  noteInput.value = `Adjust ${productName} from ${currentQty} units to `;
  noteInput.focus();
  noteInput.scrollIntoView({ behavior: "smooth", block: "center" });
}

function renderPendingAddInventoryCard(actionId, pendingAction) {
  const item = (pendingAction && pendingAction.item) || {};
  const fid = (f) => `${actionId}-${f}`;
  return `
    <div id="${actionId}" class="mt-3 rounded-xl border border-blue-200 bg-blue-50/70 p-3.5 space-y-2.5 text-xs">
      <div class="flex items-center justify-between gap-2">
        <div class="font-bold text-slate-900">Add New Item to Inventory (Confirm Before Saving)</div>
        <span class="px-2 py-0.5 rounded-full text-[10px] font-bold bg-amber-100 text-amber-800">Confirmation Required</span>
      </div>
      <div class="grid grid-cols-2 sm:grid-cols-3 gap-2">
        <div>
          <label for="${fid("product_name")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">Product Name</label>
          <input id="${fid("product_name")}" data-add-field="product_name" type="text" value="${escapedUserText(item.product_name || "")}" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs" />
        </div>
        <div>
          <label for="${fid("category")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">Category</label>
          <input id="${fid("category")}" data-add-field="category" type="text" value="${escapedUserText(item.category || "Groceries")}" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs" />
        </div>
        <div>
          <label for="${fid("sku_id")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">SKU ID (Optional)</label>
          <input id="${fid("sku_id")}" data-add-field="sku_id" type="text" value="${escapedUserText(item.sku_id || "")}" placeholder="Auto" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs" />
        </div>
        <div>
          <label for="${fid("current_stock")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">Current Stock</label>
          <input id="${fid("current_stock")}" data-add-field="current_stock" type="number" min="0" value="${Number(item.current_stock ?? 0)}" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs" />
        </div>
        <div>
          <label for="${fid("min_safety_stock")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">Safety Stock</label>
          <input id="${fid("min_safety_stock")}" data-add-field="min_safety_stock" type="number" min="0" value="${Number(item.min_safety_stock ?? 10)}" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs" />
        </div>
        <div>
          <label for="${fid("unit_cost_lkr")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">Unit Cost (LKR)</label>
          <input id="${fid("unit_cost_lkr")}" data-add-field="unit_cost_lkr" type="number" min="0" step="0.01" value="${Number(item.unit_cost_lkr ?? 0)}" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs" />
        </div>
        <div>
          <label for="${fid("selling_price_lkr")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">Selling Price (LKR)</label>
          <input id="${fid("selling_price_lkr")}" data-add-field="selling_price_lkr" type="number" min="0" step="0.01" value="${Number(item.selling_price_lkr ?? 0)}" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs" />
        </div>
        <div>
          <label for="${fid("expiry_date")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">Expiry (YYYY-MM-DD)</label>
          <input id="${fid("expiry_date")}" data-add-field="expiry_date" type="text" value="${escapedUserText(item.expiry_date || "")}" placeholder="Optional" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs" />
        </div>
        <div>
          <label for="${fid("supplier_mode")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">Supplier Assignment</label>
          <select id="${fid("supplier_mode")}" data-add-field="supplier_mode" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs">
            <option value="none">No Supplier Yet</option>
            <option value="existing">Existing Supplier</option>
            <option value="new">New Supplier</option>
          </select>
        </div>
      </div>
      <div data-add-sup-existing="true" class="hidden grid grid-cols-1 sm:grid-cols-3 gap-2 pt-2 border-t border-blue-200">
        <div>
          <label for="${fid("existing_supplier_id")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">Select Supplier</label>
          <select id="${fid("existing_supplier_id")}" data-add-field="existing_supplier_id" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs"></select>
        </div>
        <div>
          <label for="${fid("existing_unit_price")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">Wholesale Price (LKR)</label>
          <input id="${fid("existing_unit_price")}" data-add-field="existing_unit_price" type="number" min="0.01" step="0.01" value="${Number(item.unit_cost_lkr || 0)}" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs" />
        </div>
        <div>
          <label for="${fid("existing_moq")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">MOQ</label>
          <input id="${fid("existing_moq")}" data-add-field="existing_moq" type="number" min="1" value="1" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs" />
        </div>
      </div>
      <div data-add-sup-new="true" class="hidden grid grid-cols-2 sm:grid-cols-3 gap-2 pt-2 border-t border-blue-200">
        <div>
          <label for="${fid("new_supplier_id")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">New Supplier ID *</label>
          <input id="${fid("new_supplier_id")}" data-add-field="new_supplier_id" type="text" placeholder="e.g. SUP-03" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs" />
        </div>
        <div>
          <label for="${fid("new_supplier_name")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">Supplier Name *</label>
          <input id="${fid("new_supplier_name")}" data-add-field="new_supplier_name" type="text" placeholder="e.g. Lanka Foods" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs" />
        </div>
        <div>
          <label for="${fid("new_delivery_days")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">Delivery Days *</label>
          <input id="${fid("new_delivery_days")}" data-add-field="new_delivery_days" type="text" placeholder="Monday, Thursday" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs" />
        </div>
        <div>
          <label for="${fid("new_lead_time_days")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">Lead Time (Days) *</label>
          <input id="${fid("new_lead_time_days")}" data-add-field="new_lead_time_days" type="number" min="0" value="2" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs" />
        </div>
        <div>
          <label for="${fid("new_unit_price")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">Wholesale Price (LKR) *</label>
          <input id="${fid("new_unit_price")}" data-add-field="new_unit_price" type="number" min="0.01" step="0.01" value="${Number(item.unit_cost_lkr || 0)}" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs" />
        </div>
        <div>
          <label for="${fid("new_moq")}" class="block text-[10px] font-semibold text-slate-600 mb-0.5">MOQ *</label>
          <input id="${fid("new_moq")}" data-add-field="new_moq" type="number" min="1" value="1" class="w-full px-2 py-1 rounded border border-slate-300 bg-white text-slate-900 text-xs" />
        </div>
      </div>
      <div data-add-warning="true" class="hidden rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[11px] font-medium text-amber-800"></div>
      <div data-add-status="true" class="hidden text-xs font-medium"></div>
      <div class="flex justify-end">
        <button type="button" data-add-confirm="true" class="px-3.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white font-bold text-xs transition">
          Confirm &amp; Add to Inventory
        </button>
      </div>
    </div>`;
}

function wirePendingAddInventoryCard(cardEl) {
  if (!cardEl) return;
  const btn = cardEl.querySelector('[data-add-confirm="true"]');
  const statusEl = cardEl.querySelector('[data-add-status="true"]');
  const warnEl = cardEl.querySelector('[data-add-warning="true"]');
  const modeSel = cardEl.querySelector('[data-add-field="supplier_mode"]');
  const exBox = cardEl.querySelector('[data-add-sup-existing="true"]');
  const newBox = cardEl.querySelector('[data-add-sup-new="true"]');
  const exSel = cardEl.querySelector('[data-add-field="existing_supplier_id"]');

  const refreshPriceWarning = () => {
    if (!warnEl) return;
    const cost = Number((cardEl.querySelector('[data-add-field="unit_cost_lkr"]') || {}).value || 0);
    const sell = Number((cardEl.querySelector('[data-add-field="selling_price_lkr"]') || {}).value || 0);
    const mode = modeSel ? modeSel.value : "none";
    const supField = mode === "existing" ? "existing_unit_price" : mode === "new" ? "new_unit_price" : null;
    const supPrice = supField ? Number((cardEl.querySelector(`[data-add-field="${supField}"]`) || {}).value || 0) : null;
    const msgs = [];
    if (sell >= 0 && cost >= 0 && sell < cost) {
      msgs.push(`Selling price (LKR ${fmtLKR(sell)}) is lower than unit cost (LKR ${fmtLKR(cost)}).`);
    }
    if (supPrice !== null && supPrice > 0 && sell >= 0 && sell < supPrice) {
      msgs.push(`Selling price (LKR ${fmtLKR(sell)}) is lower than supplier wholesale price (LKR ${fmtLKR(supPrice)}).`);
    }
    if (msgs.length > 0) {
      warnEl.textContent = `Warning: ${msgs.join(" ")}`;
      warnEl.classList.remove("hidden");
    } else {
      warnEl.textContent = "";
      warnEl.classList.add("hidden");
    }
  };
  ["unit_cost_lkr", "selling_price_lkr", "existing_unit_price", "new_unit_price"].forEach((fname) => {
    const inp = cardEl.querySelector(`[data-add-field="${fname}"]`);
    if (inp) inp.addEventListener("input", refreshPriceWarning);
  });
  refreshPriceWarning();

  if (modeSel) {
    modeSel.addEventListener("change", async () => {
      const m = modeSel.value;
      if (exBox) exBox.classList.toggle("hidden", m !== "existing");
      if (newBox) newBox.classList.toggle("hidden", m !== "new");
      if (m === "existing" && exSel && exSel.options.length === 0) {
        try {
          const r = await fetch("/api/suppliers");
          const d = await r.json();
          const sups = d.suppliers || [];
          exSel.innerHTML = sups.length
            ? sups.map((s) => `<option value="${escapedUserText(s.supplier_id)}">${escapedUserText(s.supplier_id)} — ${escapedUserText(s.supplier_name)}</option>`).join("")
            : `<option value="">No suppliers in DB</option>`;
        } catch (e) {}
      }
    });
  }

  if (!btn) return;
  btn.addEventListener("click", async () => {
    const val = (name) => {
      const el = cardEl.querySelector(`[data-add-field="${name}"]`);
      return el ? el.value.trim() : "";
    };
    const supMode = val("supplier_mode") || "none";
    const payload = {
      product_name: val("product_name"),
      category: val("category") || "Groceries",
      sku_id: val("sku_id") || null,
      current_stock: Number(val("current_stock") || 0),
      min_safety_stock: Number(val("min_safety_stock") || 10),
      unit_cost_lkr: Number(val("unit_cost_lkr") || 0),
      selling_price_lkr: Number(val("selling_price_lkr") || 0),
      expiry_date: val("expiry_date") || null,
      supplier_mode: supMode,
    };
    const showErr = (msg) => {
      if (statusEl) {
        statusEl.textContent = msg;
        statusEl.className = "text-xs font-medium text-rose-700";
      }
    };
    if (!payload.product_name) return showErr("Product Name is required.");
    if (payload.current_stock < 0 || payload.min_safety_stock < 0) return showErr("Stock quantities cannot be negative.");
    if (payload.unit_cost_lkr < 0 || payload.selling_price_lkr < 0) return showErr("Unit Cost and Selling Price cannot be negative.");
    if (payload.expiry_date) {
      if (!/^\d{4}-\d{2}-\d{2}$/.test(payload.expiry_date)) return showErr("Expiry Date must use YYYY-MM-DD format.");
      const parsed = new Date(`${payload.expiry_date}T00:00:00`);
      const [yy, mm, dd] = payload.expiry_date.split("-").map(Number);
      if (Number.isNaN(parsed.getTime()) || parsed.getFullYear() !== yy || parsed.getMonth() + 1 !== mm || parsed.getDate() !== dd) {
        return showErr("Expiry Date is not a valid calendar date.");
      }
      const today = new Date();
      today.setHours(0, 0, 0, 0);
      if (parsed < today) return showErr("Expiry Date cannot be in the past.");
    }
    if (supMode === "existing") {
      payload.supplier_id = val("existing_supplier_id");
      payload.supplier_unit_price_lkr = Number(val("existing_unit_price") || 0);
      payload.moq = Number(val("existing_moq") || 0);
      if (!payload.supplier_id) return showErr("Please select an existing supplier.");
      if (!(payload.supplier_unit_price_lkr > 0)) return showErr("Wholesale Price must be greater than 0.");
      if (!Number.isInteger(payload.moq) || payload.moq < 1) return showErr("MOQ must be an integer >= 1.");
    } else if (supMode === "new") {
      payload.supplier_id = val("new_supplier_id");
      payload.supplier_name = val("new_supplier_name");
      const daysRaw = val("new_delivery_days");
      payload.delivery_days = daysRaw ? daysRaw.split(",").map((d) => d.trim()).filter(Boolean) : [];
      payload.lead_time_days = Number(val("new_lead_time_days"));
      payload.supplier_unit_price_lkr = Number(val("new_unit_price") || 0);
      payload.moq = Number(val("new_moq") || 0);
      if (!payload.supplier_id || !payload.supplier_name) return showErr("New Supplier ID and Supplier Name are required.");
      if (payload.delivery_days.length === 0) return showErr("Delivery Days are required (e.g. Monday, Thursday).");
      if (!Number.isInteger(payload.lead_time_days) || payload.lead_time_days < 0) return showErr("Lead Time must be an integer >= 0.");
      if (!(payload.supplier_unit_price_lkr > 0)) return showErr("Wholesale Price must be greater than 0.");
      if (!Number.isInteger(payload.moq) || payload.moq < 1) return showErr("MOQ must be an integer >= 1.");
    }
    btn.disabled = true;
    btn.textContent = "Saving...";
    try {
      const res = await fetch("/api/inventory/add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to add inventory item.");
      if (currentState && Array.isArray(data.inventory_records)) {
        currentState.inventory_records = data.inventory_records;
      }
      if (statusEl) {
        statusEl.textContent = data.message || `Added ${payload.product_name} (${data.item?.sku_id}).`;
        statusEl.className = "text-xs font-medium text-emerald-700";
      }
      btn.textContent = "Added to Inventory";
    } catch (err) {
      if (statusEl) {
        statusEl.textContent = err.message;
        statusEl.className = "text-xs font-medium text-rose-700";
      }
      btn.disabled = false;
      btn.textContent = "Confirm & Add to Inventory";
    }
  });
}

function renderCopilotUiCards(uiPayload, evidencePanel) {
  let html = "";
  if (uiPayload && Array.isArray(uiPayload.kpis) && uiPayload.kpis.length) {
    html += `<div class="mt-2.5 grid grid-cols-2 sm:grid-cols-4 gap-2">`;
    for (const k of uiPayload.kpis.slice(0, 4)) {
      html += `
        <div class="rounded-xl bg-slate-50 border border-slate-200 px-2.5 py-2">
          <div class="text-[10px] font-semibold text-slate-400 uppercase">${escapedUserText(k.label)}</div>
          <div class="text-xs font-extrabold text-slate-800 mt-0.5 tabular-nums">${escapedUserText(k.value)}</div>
        </div>`;
    }
    html += `</div>`;
  }

  if (uiPayload && uiPayload.simulation && uiPayload.simulation.is_simulated) {
    const sim = uiPayload.simulation;
    const cur = sim.current_scenario || {};
    const nxt = sim.simulated_scenario || {};
    html += `
      <div class="mt-2.5 rounded-xl border border-emerald-200 bg-emerald-50/60 p-2.5 text-[11px]">
        <div class="font-bold text-emerald-800 mb-1">Simulated Scenario (Live Records Unchanged)</div>
        <div class="grid grid-cols-2 gap-2 text-slate-700">
          <div>Current: <strong>LKR ${Number(cur.allocated_cost_lkr || 0).toLocaleString()}</strong> (${cur.fulfilled_skus_count || 0} SKUs)</div>
          <div>Simulated: <strong>LKR ${Number(nxt.allocated_cost_lkr || 0).toLocaleString()}</strong> (${nxt.fulfilled_skus_count || 0} SKUs)</div>
        </div>
      </div>`;
  }

  if (uiPayload && Array.isArray(uiPayload.tables) && uiPayload.tables.length) {
    const tbl = uiPayload.tables[0];
    if (tbl && Array.isArray(tbl.rows) && tbl.rows.length) {
      const cols = Object.keys(tbl.rows[0]).filter((c) => c !== "store_id").slice(0, 4);
      if (cols.length) {
        html += `<div class="mt-2.5 overflow-x-auto rounded-xl border border-slate-200 bg-white">
          <div class="px-2.5 py-1.5 bg-slate-50 border-b border-slate-200 text-[10px] font-bold text-slate-600 uppercase">${escapedUserText(tbl.title || "Details")}</div>
          <table class="w-full text-[11px] text-left"><thead><tr class="border-b border-slate-100 text-slate-500">`;
        for (const c of cols) html += `<th class="px-2 py-1 font-semibold">${escapedUserText(c.replace(/_/g, " "))}</th>`;
        html += `</tr></thead><tbody>`;
        for (const r of tbl.rows.slice(0, 6)) {
          html += `<tr class="border-b border-slate-50 last:border-none">`;
          for (const c of cols) html += `<td class="px-2 py-1 text-slate-700">${escapedUserText(r[c] ?? "—")}</td>`;
          html += `</tr>`;
        }
        html += `</tbody></table></div>`;
      }
    }
  }

  if (evidencePanel && (evidencePanel.calculation_summary || (evidencePanel.source_records || []).length)) {
    const srcList = (evidencePanel.source_records || []).map((s) => `<li>${escapedUserText(s)}</li>`).join("");
    const asmList = (evidencePanel.assumptions || []).map((a) => `<li>${escapedUserText(a)}</li>`).join("");
    html += `
      <details class="mt-2.5 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-[11px] text-slate-600">
        <summary class="cursor-pointer font-bold text-slate-700">How did StockWise reach this decision?</summary>
        <div class="mt-2 space-y-1.5">
          <div><span class="font-semibold text-slate-700">Calculation:</span> ${escapedUserText(evidencePanel.calculation_summary || "Deterministic")}</div>
          <div><span class="font-semibold text-slate-700">Confidence:</span> ${Math.round(Number(evidencePanel.confidence || 1) * 100)}%</div>
          ${srcList ? `<div><span class="font-semibold text-slate-700">Sources:</span><ul class="list-disc pl-4">${srcList}</ul></div>` : ""}
          ${asmList ? `<div><span class="font-semibold text-slate-700">Assumptions:</span><ul class="list-disc pl-4">${asmList}</ul></div>` : ""}
        </div>
      </details>`;
  }
  return html;
}

function clearChatConversation() {
  if (chatHistory.length > 0 && !window.confirm("Start a new chat and clear this conversation?")) return;
  chatHistory = [];
  const container = document.getElementById("chat-messages");
  if (container) {
    container.innerHTML = `
      <div class="flex items-start gap-3">
        <div class="w-7 h-7 rounded-lg bg-blue-600 flex items-center justify-center shrink-0 mt-0.5">
          <i data-lucide="bot" class="w-4 h-4 text-white"></i>
        </div>
        <div class="bg-white border border-slate-200 rounded-2xl rounded-tl-sm px-4 py-3 text-slate-700 max-w-2xl leading-relaxed shadow-sm">
          Started a fresh conversation. Ask about revenue, inventory health, procurement, expiry risks, suppliers, or what-if simulations!
        </div>
      </div>`;
    refreshIcons();
  }
}

async function loadProactiveAlerts() {
  const bar = document.getElementById("chat-proactive-alerts");
  if (!bar) return;
  try {
    const res = await fetch("/api/alerts");
    if (!res.ok) return;
    const data = await res.json();
    const alerts = data.alerts || [];
    if (!alerts.length) {
      bar.classList.add("hidden");
      return;
    }
    bar.innerHTML = `<span class="font-bold text-amber-800">Proactive Alerts:</span>` + alerts.slice(0, 3).map((a) => {
      const btn = a.category === "EXPIRY_EXPOSURE"
        ? ` <button type="button" onclick="window.copyExpiryPromoFromAlert(this)" class="ml-1.5 underline font-semibold text-amber-700 hover:text-amber-900">Copy WhatsApp Promo</button>`
        : "";
      return `<span class="px-2 py-0.5 rounded-full bg-white border border-amber-300 text-amber-900 font-medium">${escapedUserText(a.description)}${btn}</span>`;
    }).join("");
    bar.classList.remove("hidden");
  } catch (_) {}
}

window.copyExpiryPromoFromAlert = async function(btn) {
  try {
    const res = await fetch("/api/expiry-promo");
    if (!res.ok) return;
    const data = await res.json();
    if (data.promo_message && navigator.clipboard) {
      await navigator.clipboard.writeText(data.promo_message);
      btn.textContent = "Copied!";
      setTimeout(() => { btn.textContent = "Copy WhatsApp Promo"; }, 2000);
    }
  } catch (_) {}
};

window.confirmPriceUpdate = async function(cardId, skuId, newPrice) {
  const card = document.getElementById(cardId);
  try {
    const res = await fetch("/api/inventory/update-price", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sku_id: skuId, new_price_lkr: newPrice }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Price update failed");
    if (card) card.innerHTML = `<span class="text-xs font-semibold text-emerald-700">Updated ${escapedUserText(skuId)} price to LKR ${Number(newPrice).toFixed(2)}.</span>`;
  } catch (err) {
    if (card) card.innerHTML = `<span class="text-xs font-semibold text-rose-700">${escapedUserText(err.message)}</span>`;
  }
};

function appendChatBubble(role, text, isGuardrail = false, pendingReceipt = null, csvExport = null, execData = null, pendingAction = null, opts = {}) {
  const container = document.getElementById("chat-messages");
  if (!container) return null;

  const wrapper = document.createElement("div");
  let cardId = null;
  let addActionId = null;
  if (role === "user") {
    wrapper.className = "flex items-start justify-end gap-3";
    wrapper.innerHTML = `
      <div class="bg-blue-600 text-white rounded-2xl rounded-tr-sm px-4 py-2.5 max-w-2xl leading-relaxed shadow-sm">
        ${ escapedUserText(text) }
      </div>`;
  } else {
    const borderClass = isGuardrail
      ? "bg-rose-50 border-rose-200 text-rose-800"
      : "bg-white border-slate-200 text-slate-700";
    let receiptCardHtml = "";
    if (pendingReceipt && pendingReceipt.po_id && Array.isArray(pendingReceipt.items)) {
      cardId = `receipt-card-${++receiptCardCounter}`;
      pendingReceiptsByCardId.set(cardId, pendingReceipt);
      receiptCardHtml = renderPendingReceiptCard(cardId, pendingReceipt);
    }
    let addActionHtml = "";
    if (pendingAction && pendingAction.action_type === "add_inventory_item") {
      addActionId = `add-inv-card-${++addActionCardCounter}`;
      addActionHtml = renderPendingAddInventoryCard(addActionId, pendingAction);
    } else if (pendingAction && pendingAction.action_type === "price_update") {
      const pid = `price-upd-${++addActionCardCounter}`;
      addActionHtml = `
        <div id="${pid}" class="mt-3 p-3 rounded-xl bg-amber-50 border border-amber-200 flex items-center justify-between gap-3">
          <div class="text-xs text-slate-700">
            <strong>${escapedUserText(pendingAction.product_name || pendingAction.sku_id)}</strong>:
            LKR ${Number(pendingAction.current_price_lkr || 0).toFixed(2)} &rarr;
            <strong class="text-emerald-700">LKR ${Number(pendingAction.new_price_lkr || 0).toFixed(2)}</strong>
          </div>
          <button type="button" onclick="window.confirmPriceUpdate('${pid}', '${escapedUserText(pendingAction.sku_id)}', ${Number(pendingAction.new_price_lkr || 0)})" class="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-semibold shrink-0">Confirm &amp; Update Price</button>
        </div>`;
    }
    const csvExportHtml = csvExport ? renderCsvExportCard(csvExport) : "";
    const uiCardsHtml = renderCopilotUiCards(opts.uiPayload || null, opts.evidencePanel || null);
    const execHtml = execData
      ? renderChatExecutionSection(execData.steps, execData.isRunning, execData.isExpanded, execData.modelMeta)
      : "";
    wrapper.className = "flex items-start gap-3";
    wrapper.innerHTML = `
      <div class="w-7 h-7 rounded-lg bg-blue-600 flex items-center justify-center shrink-0 mt-0.5">
        <i data-lucide="bot" class="w-4 h-4 text-white"></i>
      </div>
      <div class="border ${borderClass} rounded-2xl rounded-tl-sm px-4 py-3 max-w-2xl leading-relaxed shadow-sm flex-1">
        ${execHtml}
        <div>${formatChatMarkdown(text)}</div>
        ${uiCardsHtml}
        ${receiptCardHtml}
        ${addActionHtml}
        ${csvExportHtml}
      </div>`;
  }

  container.appendChild(wrapper);
  if (cardId && pendingReceipt) {
    const cardEl = document.getElementById(cardId);
    wirePendingReceiptCard(cardEl, cardId, pendingReceipt);
  }
  if (addActionId && pendingAction) {
    wirePendingAddInventoryCard(document.getElementById(addActionId));
  }
  if (execData) {
    const wireExecToggle = (hostRoot) => {
      const toggleBtn = hostRoot && hostRoot.querySelector('[data-chat-exec-toggle="true"]');
      if (!toggleBtn) return;
      toggleBtn.addEventListener("click", () => {
        execData.isExpanded = !execData.isExpanded;
        const execHost = toggleBtn.closest("div.mb-2\\.5");
        if (execHost) {
          const fresh = document.createElement("div");
          fresh.innerHTML = renderChatExecutionSection(execData.steps, execData.isRunning, execData.isExpanded, execData.modelMeta);
          const nextEl = fresh.firstElementChild;
          execHost.replaceWith(nextEl);
          wireExecToggle(nextEl);
          refreshIcons();
        }
      });
    };
    wireExecToggle(wrapper);
  }
  container.scrollTop = container.scrollHeight;
  refreshIcons();
  return wrapper;
}

function escapedUserText(t) {
  return String(t ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function sendQuickChat(promptText) {
  switchTab("tab-chat");
  submitChatMessage(promptText);
}

function handleChatSubmit(event) {
  event.preventDefault();
  const input = document.getElementById("chat-input");
  const msg = (input.value || "").trim();
  if (!msg) return;
  input.value = "";
  submitChatMessage(msg);
}

async function submitChatMessage(message) {
  appendChatBubble("user", message);
  chatHistory.push({ role: "user", content: message });

  const btn = document.getElementById("btn-chat-send");
  if (btn) btn.disabled = true;

  const liveExecState = {
    steps: [],
    isRunning: true,
    isExpanded: true,
    modelMeta: null,
  };
  const liveBubble = appendChatBubble("assistant", "Running agent tools...", false, null, null, liveExecState);

  const rerenderLiveExec = () => {
    if (!liveBubble) return;
    const cardBox = liveBubble.querySelector(".border.rounded-2xl");
    if (!cardBox) return;
    const existingExec = cardBox.querySelector('[data-chat-exec-toggle="true"]')?.closest("div.mb-2\\.5");
    const tmp = document.createElement("div");
    tmp.innerHTML = renderChatExecutionSection(liveExecState.steps, liveExecState.isRunning, liveExecState.isExpanded, liveExecState.modelMeta);
    const freshEl = tmp.firstElementChild;
    if (existingExec && freshEl) {
      existingExec.replaceWith(freshEl);
    } else if (freshEl) {
      cardBox.prepend(freshEl);
    }
    const container = document.getElementById("chat-messages");
    if (container) container.scrollTop = container.scrollHeight;
    refreshIcons();
  };

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        thread_id: currentThreadId,
        message: message,
        history: chatHistory,
        strict_offline_mode: isStrictOfflineMode(),
      }),
    });

    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }

    let finalData = null;
    await readSSEStream(res, (ev) => {
      if (ev.event_type === "final_result") {
        finalData = ev.payload;
        return;
      }
      if (ev.event_type === "error") {
        throw new Error(ev.error_message || "Chat execution failed.");
      }
      if (ev.event_type === "tool_started" || ev.event_type === "tool_completed" || ev.event_type === "tool_failed" || ev.event_type === "tool_skipped") {
        let step = liveExecState.steps.find((s) => s.step_id === ev.step_id);
        if (!step) {
          step = {
            step_id: ev.step_id,
            tool_name: ev.tool_name,
            title: ev.title,
            description: ev.description,
            status: ev.status || "running",
            duration_ms: ev.duration_ms ?? null,
            detail: ev.detail || null,
          };
          liveExecState.steps.push(step);
        } else {
          step.status = ev.status || step.status;
          if (ev.duration_ms !== undefined && ev.duration_ms !== null) step.duration_ms = ev.duration_ms;
          if (ev.detail) step.detail = ev.detail;
        }
        rerenderLiveExec();
      }
    });

    if (liveBubble && liveBubble.parentNode) liveBubble.parentNode.removeChild(liveBubble);
    if (!finalData) {
      throw new Error("Stream ended before response arrived.");
    }

    const reply = finalData.reply || "Unable to generate response.";
    const modelUsage = finalData.model_usage || null;
    if (modelUsage) {
      recordModelUsage(modelUsage, "chat");
    }
    if (finalData.is_live && finalData.model_name) {
      currentModelHealth = {
        ...currentModelHealth,
        provider: finalData.provider || "Google Gemini",
        model: finalData.model_name,
        status:
          currentModelHealth.configured_model && finalData.model_name !== currentModelHealth.configured_model
            ? "degraded"
            : "online",
        connection_status: `Verified on latest chat (${finalData.model_name})`,
        last_checked: new Date().toISOString(),
        last_successful_check: new Date().toISOString(),
      };
      renderModelTransparencyUI();
    } else if (finalData.privacy_mode === "LOCAL_FALLBACK") {
      currentModelHealth = {
        ...currentModelHealth,
        status: "degraded",
        connection_status: "Cloud LLM fallback triggered; deterministic reply used",
        last_checked: new Date().toISOString(),
      };
      renderModelTransparencyUI();
    }

    const collapsedExecData = {
      steps: Array.isArray(finalData.tools_executed) && finalData.tools_executed.length
        ? finalData.tools_executed
        : liveExecState.steps,
      isRunning: false,
      isExpanded: false,
      modelMeta: {
        provider: finalData.provider || (finalData.is_live ? "Google Gemini" : "Local Deterministic"),
        model: finalData.model_name || (finalData.is_live ? "gemini" : "deterministic-local"),
        isLive: Boolean(finalData.is_live),
        usage: modelUsage,
      },
    };

    appendChatBubble(
      "assistant",
      reply,
      Boolean(finalData.guardrail_triggered),
      finalData.pending_receipt || null,
      finalData.csv_export || null,
      collapsedExecData,
      finalData.pending_action || null,
      {
        uiPayload: finalData.ui_payload || null,
        evidencePanel: finalData.evidence_panel || null,
      }
    );
    chatHistory.push({ role: "assistant", content: reply });
    updatePrivacyPill(finalData.privacy_mode);
    const previewEl = document.getElementById("masked-preview-text");
    if (previewEl) {
      previewEl.innerText = finalData.masked_prompt_preview || "No external payload generated.";
    }
  } catch (err) {
    if (liveBubble && liveBubble.parentNode) liveBubble.parentNode.removeChild(liveBubble);
    appendChatBubble("assistant", `Error contacting assistant: ${err.message}`, true);
  } finally {
    if (btn) btn.disabled = false;
  }
}

function copySupplierWhatsAppOrder(idx, btnEl) {
  const item = whatsappSupplierMessages[idx];
  if (!item || !item.message) return;
  copyTextWithFeedback(item.message, btnEl, btnEl.innerHTML);
}

async function copyExpiryPromo() {
  const btnEl = document.getElementById("btn-copy-promo");
  let promo = currentExpiryPromo;
  if (!promo) {
    try {
      const res = await fetch("/api/expiry-promo");
      const data = await res.json();
      promo = data.promo_message || "";
    } catch (e) {}
  }
  if (!promo) {
    showGuardrailBanner("No Active Promo", "There are no expiring items eligible for a clearance promo right now.");
    return;
  }
  copyTextWithFeedback(promo, btnEl, btnEl ? btnEl.innerHTML : "");
}

async function loadOrderHistory() {
  const tbody = document.getElementById("orders-history-body");
  if (!tbody) return;
  try {
    const res = await fetch("/api/orders");
    const data = await res.json();
    const orders = data.orders || [];
    if (orders.length === 0) {
      tbody.innerHTML = `<tr><td colspan="6" class="py-6 text-center text-slate-400">No past approved orders yet.</td></tr>`;
      return;
    }
    tbody.innerHTML = orders
      .map((o) => {
        const statusNorm = String(o.status || "").toUpperCase();
        const statusClass =
          statusNorm === "RECEIVED"
            ? "bg-sky-100 text-sky-800"
            : statusNorm === "APPROVED"
            ? "bg-emerald-100 text-emerald-800"
            : "bg-slate-100 text-slate-700";
        return `
        <tr class="hover:bg-slate-50">
          <td class="py-3 px-4 font-semibold text-slate-900">${escapedUserText(o.po_id)}</td>
          <td class="py-3 px-4 text-slate-600">${escapedUserText(o.created_at)}</td>
          <td class="py-3 px-4 text-right text-slate-600">LKR ${fmtLKR(o.budget_lkr)}</td>
          <td class="py-3 px-4 text-right font-bold text-emerald-700">LKR ${fmtLKR(o.total_spent_lkr)}</td>
          <td class="py-3 px-4 text-center"><span class="px-2 py-0.5 rounded-full text-[11px] font-bold ${statusClass}">${escapedUserText(o.status)}</span></td>
          <td class="py-3 px-4 text-right text-slate-700">${(o.items || []).length} items</td>
        </tr>`;
      })
      .join("");
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="6" class="py-6 text-center text-slate-400">Unable to load order history.</td></tr>`;
  }
}

async function parseSupplierWhatsApp() {
  const input = document.getElementById("wa-supplier-input");
  const statusEl = document.getElementById("wa-status-msg");
  const previewBox = document.getElementById("wa-preview-box");
  const previewBody = document.getElementById("wa-preview-body");
  const rawText = (input ? input.value : "").trim();
  if (!rawText) {
    if (statusEl) statusEl.innerText = "Please paste a supplier message first.";
    return;
  }

  try {
    const res = await fetch("/api/suppliers/parse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ raw_text: rawText }),
    });
    const data = await res.json();
    if (!res.ok || data.guardrail_blocked) {
      if (previewBox) previewBox.classList.add("hidden");
      if (statusEl) statusEl.innerText = data.error || "Message blocked by safety check.";
      return;
    }

    pendingSupplierUpdates = data.proposed_updates || [];
    if (pendingSupplierUpdates.length === 0) {
      if (previewBox) previewBox.classList.add("hidden");
      if (statusEl) statusEl.innerText = "No matching product updates found in that message.";
      return;
    }

    if (previewBody) {
      previewBody.innerHTML = pendingSupplierUpdates
        .map(
          (u) => `
          <tr>
            <td class="py-2 px-3 font-semibold text-slate-900">${escapedUserText(u.product_name)}</td>
            <td class="py-2 px-3 text-slate-600">${escapedUserText(u.supplier_name)}</td>
            <td class="py-2 px-3 text-right text-slate-500">LKR ${fmtLKR(u.old_price)}</td>
            <td class="py-2 px-3 text-right font-bold text-blue-700">LKR ${fmtLKR(u.new_price)}</td>
            <td class="py-2 px-3 text-center">${u.new_in_stock ? '<span class="text-emerald-700 font-semibold">In Stock</span>' : '<span class="text-rose-600 font-semibold">Out of Stock</span>'}</td>
          </tr>`
        )
        .join("");
    }
    if (previewBox) previewBox.classList.remove("hidden");
    if (statusEl) statusEl.innerText = `Found ${pendingSupplierUpdates.length} update(s) for ${data.supplier_name}. Review and confirm below.`;
  } catch (err) {
    if (statusEl) statusEl.innerText = `Error parsing message: ${err.message}`;
  }
}

async function applySupplierWhatsApp() {
  const statusEl = document.getElementById("wa-status-msg");
  const previewBox = document.getElementById("wa-preview-box");
  if (!pendingSupplierUpdates.length) return;

  try {
    const res = await fetch("/api/suppliers/apply", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ updates: pendingSupplierUpdates }),
    });
    const data = await res.json();
    if (!res.ok) {
      if (statusEl) statusEl.innerText = "Could not save supplier updates.";
      return;
    }
    pendingSupplierUpdates = [];
    if (previewBox) previewBox.classList.add("hidden");
    if (statusEl) {
      statusEl.innerText = `Saved ${data.applied_count} supplier update(s). Click "Create My Shopping Plan" to recalculate with new prices.`;
    }
  } catch (err) {
    if (statusEl) statusEl.innerText = `Error saving updates: ${err.message}`;
  }
}

function showRulesStatus(msg, isError = false) {
  const el = document.getElementById("rules-status-msg");
  if (!el) return;
  if (!msg) {
    el.classList.add("hidden");
    el.innerText = "";
    return;
  }
  el.className = `px-5 py-2 text-xs font-semibold ${isError ? "bg-rose-50 text-rose-700" : "bg-emerald-50 text-emerald-700"}`;
  el.innerText = msg;
}

async function populateRuleDatalists() {
  const skuList = document.getElementById("sku-datalist");
  if (skuList && currentState) {
    const seen = new Map();
    [...(currentState.deficits || []), ...(currentState.demand_trends || []), ...(currentState.profitability_report || []), ...(currentState.optimized_items || [])]
      .forEach((item) => {
        if (item && item.sku_id && !seen.has(item.sku_id)) {
          seen.set(item.sku_id, item.product_name || item.sku_id);
        }
      });
    skuList.innerHTML = Array.from(seen.entries())
      .map(([sku, name]) => `<option value="${escapedUserText(sku)}">${escapedUserText(name)}</option>`)
      .join("");
  }
  const supList = document.getElementById("supplier-datalist");
  if (supList && supList.children.length === 0) {
    try {
      const res = await fetch("/api/suppliers");
      if (res.ok) {
        const data = await res.json();
        supList.innerHTML = (data.suppliers || [])
          .map((s) => `<option value="${escapedUserText(s.supplier_id)}">${escapedUserText(s.supplier_name)}</option>`)
          .join("");
      }
    } catch (_) {}
  }
}

async function loadMerchantRules() {
  populateRuleDatalists();
  const tbody = document.getElementById("merchant-rules-body");
  if (!tbody) return;
  try {
    const res = await fetch("/api/rules");
    if (!res.ok) throw new Error("Failed to load rules");
    const data = await res.json();
    const rules = data.rules || [];
    if (rules.length === 0) {
      tbody.innerHTML = `<tr><td colspan="5" class="py-5 text-center text-slate-400">No standing rules saved yet.</td></tr>`;
      return;
    }
    tbody.innerHTML = rules
      .map((r) => {
        const limits = [];
        if (r.blocked_sku) limits.push(`<span class="px-2 py-0.5 rounded-full bg-rose-100 text-rose-700 font-bold">Blocked SKU</span>`);
        if (r.max_order_qty !== null && r.max_order_qty !== undefined) {
          limits.push(`<span class="px-2 py-0.5 rounded-full bg-blue-100 text-blue-800 font-semibold">Max ${Number(r.max_order_qty)} units</span>`);
        }
        const sups = [];
        if (r.preferred_supplier_id) sups.push(`Prefer: ${escapedUserText(r.preferred_supplier_id)}`);
        if (r.blocked_supplier_id) sups.push(`Avoid: ${escapedUserText(r.blocked_supplier_id)}`);
        return `
        <tr class="hover:bg-slate-50">
          <td class="py-2.5 px-4 font-bold text-slate-900">${escapedUserText(r.sku_id)}</td>
          <td class="py-2.5 px-4 space-x-1">${limits.length ? limits.join(" ") : '<span class="text-slate-400">—</span>'}</td>
          <td class="py-2.5 px-4 text-slate-700">${sups.length ? sups.join(" | ") : '<span class="text-slate-400">—</span>'}</td>
          <td class="py-2.5 px-4 text-slate-600">${r.notes ? escapedUserText(r.notes) : '<span class="text-slate-400">—</span>'}</td>
          <td class="py-2.5 px-4 text-right">
            <button type="button" data-sku="${escapedUserText(r.sku_id)}" onclick="removeMerchantRule(this.dataset.sku)"
              class="px-2.5 py-1 rounded-lg bg-rose-50 hover:bg-rose-100 text-rose-700 font-semibold text-[11px] transition">
              Delete
            </button>
          </td>
        </tr>`;
      })
      .join("");
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="5" class="py-5 text-center text-slate-400">Unable to load standing rules.</td></tr>`;
  }
}

async function saveMerchantRule(event) {
  event.preventDefault();
  showRulesStatus("");
  const sku = (document.getElementById("rule-sku-input")?.value || "").trim();
  const maxQtyRaw = (document.getElementById("rule-max-qty-input")?.value || "").trim();
  const prefSup = (document.getElementById("rule-pref-sup-input")?.value || "").trim();
  const blockSup = (document.getElementById("rule-block-sup-input")?.value || "").trim();
  const notes = (document.getElementById("rule-notes-input")?.value || "").trim();
  const blockedSku = Boolean(document.getElementById("rule-blocked-sku")?.checked);

  if (!sku) {
    showRulesStatus("Please enter a SKU ID (e.g. SKU-002).", true);
    return;
  }

  const payload = {
    sku_id: sku,
    max_order_qty: maxQtyRaw ? parseInt(maxQtyRaw, 10) : null,
    blocked_sku: blockedSku,
    preferred_supplier_id: prefSup || null,
    blocked_supplier_id: blockSup || null,
    notes: notes || null,
    enabled: true,
  };

  try {
    const res = await fetch("/api/rules", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      const detail = Array.isArray(data.detail)
        ? data.detail.map((d) => d.msg).join("; ")
        : data.detail || "Invalid rule.";
      showRulesStatus(detail, true);
      return;
    }
    showRulesStatus(`Saved standing rule for ${data.rule.sku_id}. Click "Create My Shopping Plan" to apply it.`);
    document.getElementById("rule-sku-input").value = "";
    document.getElementById("rule-max-qty-input").value = "";
    document.getElementById("rule-pref-sup-input").value = "";
    document.getElementById("rule-block-sup-input").value = "";
    document.getElementById("rule-notes-input").value = "";
    document.getElementById("rule-blocked-sku").checked = false;
    await loadMerchantRules();
  } catch (err) {
    showRulesStatus(`Error saving rule: ${err.message}`, true);
  }
}

async function removeMerchantRule(skuId) {
  if (!skuId) return;
  if (!window.confirm(`Delete standing rule for ${skuId}?`)) return;
  showRulesStatus("");
  try {
    const res = await fetch(`/api/rules/${encodeURIComponent(skuId)}`, { method: "DELETE" });
    const data = await res.json();
    if (!res.ok) {
      showRulesStatus(data.detail || "Could not delete rule.", true);
      return;
    }
    showRulesStatus(`Deleted standing rule for ${data.sku_id}.`);
    await loadMerchantRules();
  } catch (err) {
    showRulesStatus(`Error deleting rule: ${err.message}`, true);
  }
}
