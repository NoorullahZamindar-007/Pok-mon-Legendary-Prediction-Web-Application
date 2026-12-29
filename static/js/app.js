(function () {
  // Chart.js loads in the dashboard's extra_js block, after this file,
  // so wait for DOMContentLoaded: by then every script has executed.
  const initChart = () => {
  const el = document.getElementById("importanceChart");
  if (!el) return;

  const data = window.__IMPORTANCE__;
  if (!data || !data.labels || !data.values) return;

  if (typeof Chart === "undefined") {
    // The Chart.js CDN failed (offline, blocked): without this guard
    // the ReferenceError below leaves a blank card with no message.
    const note = document.createElement("div");
    note.className = "alert alert-warning mb-0";
    note.textContent = "Chart library could not be loaded — check your connection and reload.";
    el.replaceWith(note);
    return;
  }

  new Chart(el, {
    type: "bar",
    data: {
      labels: data.labels,
      datasets: [{
        label: "Importance",
        data: data.values
      }]
    },
    options: {
      responsive: true,
      plugins: {
        legend: { display: false }
      },
      scales: {
        y: { beginAtZero: true }
      }
    }
  });
  };
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initChart);
  } else {
    initChart();
  }
})();

(function () {
  // The server keeps only the first two selected types, so a third
  // ticked box used to be silently dropped. Prevent selecting a third.
  const boxes = document.querySelectorAll('input[type="checkbox"][name="types"]');
  if (!boxes.length) return;
  const status = document.getElementById("types-status");
  // Sync on load too (like Pr_Male/Total below): browsers can restore
  // three ticked type boxes on back-navigation without firing change,
  // and the form then showed three types while the server silently
  // kept only the first two. Uncheck extras beyond the first two —
  // the ones the server would keep — and say so.
  const restored = document.querySelectorAll(
    'input[type="checkbox"][name="types"]:checked'
  );
  if (restored.length > 2) {
    restored.forEach((box, index) => {
      if (index >= 2) box.checked = false;
    });
    if (status) {
      status.textContent =
        "Only two types can be selected. Extra types were unchecked.";
    }
  }
  boxes.forEach((box) => {
    box.addEventListener("change", () => {
      const checked = document.querySelectorAll('input[type="checkbox"][name="types"]:checked');
      if (checked.length > 2) {
        box.checked = false;
        // Announce the rejection: silently flipping the box back off
        // left screen-reader users with no reason for it.
        if (status) {
          status.textContent =
            "Only two types can be selected. Uncheck one before choosing another.";
        }
      } else if (status) {
        status.textContent = "";
      }
    });
  });
})();
(function () {
  // Total is the sum of the six base stats by definition, but the form
  // used to accept any Total, so a self-contradictory vector (e.g.
  // Total 900 with stats summing to 300) reached the model. Auto-fill
  // Total from the stats until the user edits Total by hand.
  const total = document.getElementById("Total");
  if (!total) return;
  const stats = ["HP", "Attack", "Defense", "Sp_Atk", "Sp_Def", "Speed"]
    .map((name) => document.getElementById(name))
    .filter(Boolean);
  if (stats.length !== 6) return;
  // Clamp each stat to 0..255, the same range the server clamps
  // them to: typing HP 999 (or -50) used to auto-fill a Total that
  // disagreed with the clamped stats the model actually predicts
  // on, because an explicitly sent Total is honoured as-is.
  const clampedSum = () => stats.reduce(
    (sum, el) => sum + Math.min(255, Math.max(0, Number(el.value) || 0)),
    0
  );
  // A Total restored by the browser (back-navigation without bfcache)
  // that is neither the page default nor the stats' sum is a manual
  // override from before submitting: the initial sync used to
  // overwrite it with the sum. A stale default (stats restored, Total
  // reset) still auto-fills, as does a blank Total.
  let manualTotal =
    total.value.trim() !== "" &&
    total.value !== total.defaultValue &&
    Number(total.value) !== clampedSum();
  total.addEventListener("input", () => {
    // Clearing a manual Total hands control back to the auto-fill:
    // manualTotal used to stay true forever, so the field stayed
    // blank (or stale) however the stats changed afterwards. Do not
    // refill immediately, so the user can type a replacement value
    // into the empty field; the next stat edit refills it.
    manualTotal = total.value.trim() !== "";
  });
  const syncTotal = () => {
    if (manualTotal) return;
    total.value = clampedSum();
  };
  stats.forEach((el) => el.addEventListener("input", syncTotal));
  syncTotal();
})();
(function () {
  // The server encodes a genderless Pokemon's Pr_Male as the 0.5 the
  // notebook imputed, whatever the field holds. Leaving the field
  // editable after unticking hasGender let users type e.g. 0.875 and
  // believe it was used, while the result page showed 0.5. Disable it
  // (and show 0.5) until hasGender is ticked again; a disabled field
  // is not submitted, which the server already defaults the same way.
  // Sync on load too: browsers restore an unticked hasGender on
  // back-navigation without firing change.
  const hasGender = document.getElementById("hasGender");
  const prMale = document.getElementById("Pr_Male");
  if (!hasGender || !prMale) return;
  const syncPrMale = () => {
    prMale.disabled = !hasGender.checked;
    if (!hasGender.checked) prMale.value = "0.5";
  };
  hasGender.addEventListener("change", syncPrMale);
  syncPrMale();
})();
