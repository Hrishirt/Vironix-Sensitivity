/* api.js — bridge between the React studio UI and the FastAPI backend */
(function () {
  "use strict";

  function fmtIc50(um) {
    if (um == null || Number.isNaN(um)) return "—";
    if (um < 0.01) return um.toExponential(2);
    if (um < 10) return um.toFixed(3);
    return um.toFixed(1);
  }

  function clean(v) {
    if (v == null) return null;
    const s = String(v).trim();
    if (!s || s.toLowerCase() === "nan" || s.toLowerCase() === "none") return null;
    return s;
  }

  function mapResult(data) {
    return {
      ic50_uM: fmtIc50(data.predicted_ic50_um),
      lnIC50: data.predicted_ln_ic50,
      threshold: data.threshold_ln_ic50,
      classification: String(data.sensitivity || "").toUpperCase(),
      pathway: clean(data.target_pathway) || "—",
      target: clean(data.target),
      geneDrivers: (data.top_genes || []).map((g) => ({
        name: g.name,
        shap: g.shap,
      })),
      structureDrivers: (data.top_drug_features || []).map((f) => ({
        name: f.name,
        shap: f.shap,
      })),
      rationale: data.summary || "Summary unavailable.",
    };
  }

  async function fetchJson(url) {
    const r = await fetch(url);
    if (!r.ok) {
      let detail = r.statusText;
      try {
        const j = await r.json();
        detail = j.detail || JSON.stringify(j);
      } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    return r.json();
  }

  const DDStudio = {
    CELL_LINES: [],
    DRUG_PRESETS: [],
    health: null,
    ready: false,
    error: null,

    async init() {
      try {
        const [health, lines, drugs] = await Promise.all([
          fetchJson("/health"),
          fetchJson("/cell-lines?limit=5000"),
          fetchJson("/drugs?limit=1000"),
        ]);
        this.health = health;
        this.CELL_LINES = lines.cell_lines || [];
        this.DRUG_PRESETS = (drugs.drugs || [])
          .filter((d) => d.smiles && String(d.smiles).toLowerCase() !== "nan")
          .map((d) => ({
            name: d.drug_name,
            smiles: d.smiles,
            pathway: clean(d.target_pathway) || clean(d.target) || "—",
            target: clean(d.target),
          }))
          .sort((a, b) => a.name.localeCompare(b.name));
        this.ready = Boolean(health.models_loaded);
        this.error = this.ready ? null : "Models not trained. Run `make train` first.";
      } catch (e) {
        this.error = e.message || String(e);
        this.ready = false;
      }
      return this;
    },

    async predict({ cellLine, drugName, smiles, model, topFeatures, llm }) {
      const apiModel = model === "gb" ? "gbm" : "mlp";
      const body = {
        cell_line: cellLine,
        smiles: smiles,
        model: apiModel,
        drug_name: drugName || null,
        include_summary: llm !== false,
        top_k: topFeatures || 8,
      };
      const r = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!r.ok) {
        let detail = r.statusText;
        try {
          const j = await r.json();
          detail = j.detail || JSON.stringify(j);
        } catch (_) { /* ignore */ }
        throw new Error(detail);
      }
      return mapResult(await r.json());
    },
  };

  window.DDStudio = DDStudio;
})();
