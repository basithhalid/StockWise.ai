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
  refreshIcons();
  updatePrivacyPill();
  runAnalysis();
  loadOrderHistory();
  loadMerchantRules();
});

function setBudget(val) {
  document.getElementById("input-budget").value = val;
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
    btn.classList.remove("bg-blue-600", "text-white", "font-bold");
    btn.classList.add("text-slate-600", "font-semibold");
  });

  const activeBtn = document.getElementById("btn-" + tabId);
  if (activeBtn) {
    activeBtn.classList.remove("text-slate-600", "font-semibold");
    activeBtn.classList.add("bg-blue-600", "text-white", "font-bold");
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

async function runAnalysis() {
  hideGuardrailBanner();
  const btn = document.getElementById("btn-run");
  const origHtml = btn.innerHTML;
  btn.disabled = true;
  btn.innerHTML = `<span class="animate-spin inline-block w-4 h-4 border-2 border-white border-t-transparent rounded-full"></span><span>Checking Shop Stock...</span>`;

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

    if (!useSample) {
      const invFile = document.getElementById("file-inventory").files[0];
      const salesFile = document.getElementById("file-sales").files[0];
      if (invFile) formData.append("inventory_csv", invFile);
      if (salesFile) formData.append("sales_csv", salesFile);
    }

    const res = await fetch("/api/analyze", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();

    if (!res.ok || data.guardrail_triggered) {
      showGuardrailBanner(
        "Please Check Your Budget",
        data.error_message || data.detail || "Please enter a budget between LKR 1,000 and LKR 1,000,000."
      );
      return;
    }

    currentState = data.state;
    currentExpiryPromo = data.expiry_promo_whatsapp || "";
    updatePrivacyPill();
    renderDashboard(currentState);
    loadOrderHistory();
  } catch (err) {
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

  const checksHtml =
    checks.length === 0
      ? `<p class="text-xs opacity-90">All deterministic budget, expiry, concentration, and confidence checks passed.</p>`
      : `<ul class="space-y-1 text-xs list-disc pl-4">${checks
          .map(
            (c) =>
              `<li><span class="font-bold">[${escapedUserText(c.severity)}]</span> ${escapedUserText(c.message)}</li>`
          )
          .join("")}</ul>`;

  box.className = `rounded-2xl border p-4 space-y-2 shadow-sm ${palette}`;
  box.innerHTML = `
    <div class="flex items-center justify-between gap-2">
      <span class="text-xs font-bold uppercase tracking-wide">Pre-Approval PO Self-Audit</span>
      <span class="px-2.5 py-0.5 rounded-full text-[11px] font-bold ${pillStyle}">${escapedUserText(status)}</span>
    </div>
    ${checksHtml}`;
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

  const poBody = document.getElementById("po-table-body");
  if (items.length === 0) {
    poBody.innerHTML = `<tr><td colspan="5" class="py-6 text-center text-slate-400">No items selected.</td></tr>`;
  } else {
    poBody.innerHTML = items
      .map((item) => {
        const isSwitch = item.sku_id === "SKU-001" && item.supplier_id === "SUP-02";
        const note = isSwitch
          ? `<span class="ml-2 px-2 py-0.5 text-[10px] rounded-full bg-amber-100 text-amber-800 font-semibold">Switched: Kumara out of stock</span>`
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
          <td class="py-3 px-4 text-right font-bold text-slate-900">${item.units_ordered} units</td>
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
        <td class="py-3 px-4 text-slate-600">${escapedUserText(p.profitable_combo_pairing)}</td>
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

function appendChatBubble(role, text, isGuardrail = false) {
  const container = document.getElementById("chat-messages");
  if (!container) return;

  const wrapper = document.createElement("div");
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
    wrapper.className = "flex items-start gap-3";
    wrapper.innerHTML = `
      <div class="w-7 h-7 rounded-lg bg-blue-600 flex items-center justify-center shrink-0 mt-0.5">
        <i data-lucide="bot" class="w-4 h-4 text-white"></i>
      </div>
      <div class="border ${borderClass} rounded-2xl rounded-tl-sm px-4 py-3 max-w-2xl leading-relaxed shadow-sm">
        ${formatChatMarkdown(text)}
      </div>`;
  }

  container.appendChild(wrapper);
  container.scrollTop = container.scrollHeight;
  refreshIcons();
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

  // Show temporary typing indicator bubble
  const container = document.getElementById("chat-messages");
  const loadingEl = document.createElement("div");
  loadingEl.className = "flex items-start gap-3";
  loadingEl.innerHTML = `
    <div class="w-7 h-7 rounded-lg bg-blue-600 flex items-center justify-center shrink-0 mt-0.5">
      <i data-lucide="bot" class="w-4 h-4 text-white"></i>
    </div>
    <div class="border bg-white border-slate-200 text-slate-500 rounded-2xl rounded-tl-sm px-4 py-3 text-xs italic shadow-sm">
      Checking your shop records...
    </div>`;
  if (container) {
    container.appendChild(loadingEl);
    container.scrollTop = container.scrollHeight;
    refreshIcons();
  }

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        thread_id: currentThreadId,
        message: message,
        history: chatHistory,
        strict_offline_mode: isStrictOfflineMode(),
      }),
    });
    if (loadingEl && loadingEl.parentNode) loadingEl.parentNode.removeChild(loadingEl);
    const data = await res.json();
    const reply = data.reply || "Unable to generate response.";
    appendChatBubble("assistant", reply, Boolean(data.guardrail_triggered));
    chatHistory.push({ role: "assistant", content: reply });
    updatePrivacyPill(data.privacy_mode);
    const previewEl = document.getElementById("masked-preview-text");
    if (previewEl) {
      previewEl.innerText = data.masked_prompt_preview || "No external payload generated.";
    }
  } catch (err) {
    if (loadingEl && loadingEl.parentNode) loadingEl.parentNode.removeChild(loadingEl);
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
      .map(
        (o) => `
        <tr class="hover:bg-slate-50">
          <td class="py-3 px-4 font-semibold text-slate-900">${escapedUserText(o.po_id)}</td>
          <td class="py-3 px-4 text-slate-600">${escapedUserText(o.created_at)}</td>
          <td class="py-3 px-4 text-right text-slate-600">LKR ${fmtLKR(o.budget_lkr)}</td>
          <td class="py-3 px-4 text-right font-bold text-emerald-700">LKR ${fmtLKR(o.total_spent_lkr)}</td>
          <td class="py-3 px-4 text-center"><span class="px-2 py-0.5 rounded-full text-[11px] font-bold bg-emerald-100 text-emerald-800">${escapedUserText(o.status)}</span></td>
          <td class="py-3 px-4 text-right text-slate-700">${(o.items || []).length} items</td>
        </tr>`
      )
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

async function loadMerchantRules() {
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
