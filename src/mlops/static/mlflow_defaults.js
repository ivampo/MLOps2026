// Set the native Runs columns before MLflow reads its browser preferences.
(() => {
  const prefix = "MLflowLocalStorage-1.1-ExperimentPage-";
  const suffix = "-ReactComponentState";
  const columns = [
    "attributes.`Models`",
    "metrics.`val_f1_macro`",
    "metrics.`val_accuracy`",
    "metrics.`val_log_loss`",
    "metrics.`train_f1_macro`",
  ];

  function initialize(key) {
    const marker = `${key}-mlops-metrics-v1`;
    if (localStorage.getItem(marker)) return;
    const state = JSON.parse(localStorage.getItem(key) || "{}");
    const existing = state.selectedColumns || [];
    if (!existing.some(column => column.startsWith("metrics."))) {
      state.selectedColumns = columns;
      state.columnOrder = [];
      state.columnWidths = {};
      state.orderByKey = "metrics.`val_f1_macro`";
      state.orderByAsc = false;
      localStorage.setItem(key, JSON.stringify(state));
    }
    localStorage.setItem(marker, "1");
  }

  function prepare(url = location.href) {
    try {
      const hash = new URL(url, location.href).hash;
      const match = hash.match(/^#\/experiments\/(\d+)(?:[/?]|$)/);
      if (match) initialize(`${prefix}${JSON.stringify([match[1]])}${suffix}`);
    } catch (error) {
      console.warn("Could not initialize MLflow metric columns", error);
    }
  }

  // Migrate existing preferences and handle both direct links and SPA navigation.
  try {
    Object.keys(localStorage)
      .filter(key => key.startsWith(prefix) && key.endsWith(suffix))
      .forEach(initialize);
  } catch (error) {
    console.warn("Could not migrate MLflow metric columns", error);
  }
  prepare();
  addEventListener("hashchange", () => prepare());
  for (const name of ["pushState", "replaceState"]) {
    const original = history[name];
    history[name] = function (state, title, url) {
      prepare(url || location.href);
      return original.call(this, state, title, url);
    };
  }
})();
