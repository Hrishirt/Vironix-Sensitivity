/* app.jsx — Drug Sensitivity Studio (wired to FastAPI) */
const { useState: useS, useEffect: useE, useMemo: useM, useCallback: useC } = React;

function App() {
  const [booted, setBooted]       = useS(false);
  const [bootError, setBootError] = useS(null);
  const [health, setHealth]       = useS(null);
  const [cellLines, setCellLines] = useS([]);
  const [presets, setPresets]     = useS([]);

  const [cellLine, setCellLine]   = useS("");
  const [preset, setPreset]       = useS(null);
  const [drugName, setDrugName]   = useS("");
  const [smiles, setSmiles]       = useS("");
  const [model, setModel]         = useS("gb");
  const [topFeatures, setTopFeat] = useS(8);
  const [llm, setLlm]             = useS(true);

  const [result, setResult]   = useS(null);
  const [loading, setLoading] = useS(false);
  const [predictError, setPredictError] = useS(null);
  const [animKey, setAnimKey] = useS(0);
  const [dirty, setDirty]     = useS(false);

  /* bootstrap: load cell lines + drug presets from API */
  useE(() => {
    window.DDStudio.init().then((dd) => {
      setHealth(dd.health);
      setCellLines(dd.CELL_LINES);
      setPresets(dd.DRUG_PRESETS);
      setBootError(dd.error);
      if (dd.CELL_LINES.length) {
        const preferred = dd.CELL_LINES.includes("MCF7") ? "MCF7" : dd.CELL_LINES[0];
        setCellLine(preferred);
      }
      if (dd.DRUG_PRESETS.length) {
        const p0 = dd.DRUG_PRESETS.find((p) => p.name === "Erlotinib") || dd.DRUG_PRESETS[0];
        setPreset(p0);
        setDrugName(p0.name);
        setSmiles(p0.smiles);
      }
      setBooted(true);
    }).catch((e) => {
      setBootError(e.message || String(e));
      setBooted(true);
    });
  }, []);

  const runPredict = useC(async () => {
    if (!cellLine || !smiles.trim()) return;
    setLoading(true);
    setDirty(false);
    setPredictError(null);
    try {
      const r = await window.DDStudio.predict({
        cellLine, drugName, smiles, model, topFeatures, llm,
      });
      setResult(r);
      setAnimKey((k) => k + 1);
    } catch (e) {
      setPredictError(e.message || String(e));
    } finally {
      setLoading(false);
    }
  }, [cellLine, drugName, smiles, model, topFeatures, llm]);

  /* auto-predict once boot completes */
  useE(() => {
    if (booted && !bootError && cellLine && smiles && !result && !loading) {
      runPredict();
    }
  }, [booted, bootError, cellLine, smiles]); // eslint-disable-line react-hooks/exhaustive-deps

  useE(() => { if (result) setDirty(true); }, [cellLine, drugName, smiles, model, topFeatures, llm]); // eslint-disable-line react-hooks/exhaustive-deps

  const choosePreset = (p) => { setPreset(p); setDrugName(p.name); setSmiles(p.smiles); };

  const canPredict = cellLine && drugName.trim() && smiles.trim() && !bootError;
  const visGenes = result ? result.geneDrivers.slice(0, topFeatures) : [];
  const visStruct = result ? result.structureDrivers.slice(0, topFeatures) : [];

  const statusLabel = useM(() => {
    if (!booted) return "connecting…";
    if (bootError) return bootError;
    if (!health) return "offline";
    const mode = health.data_mode === "real" ? "GDSC2" : "synthetic";
    return `ready · ${health.n_cell_lines} lines · ${health.n_drugs} drugs · ${mode}`;
  }, [booted, bootError, health]);

  if (!booted) {
    return (
      <div className="min-h-screen flex items-center justify-center text-slate-400">
        <svg className="animate-spin mr-3 text-teal-300" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5"><path d="M21 12a9 9 0 1 1-6.2-8.5" strokeLinecap="round"/></svg>
        Loading models &amp; reference data…
      </div>
    );
  }

  return (
    <div className="min-h-screen w-full text-slate-200">
      {/* top bar */}
      <header className="flex items-center justify-between px-8 py-5 border-b border-white/[0.06]">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-teal-300/10 border border-teal-300/30">
            <svg className="text-teal-300" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M10 2v6.3a2 2 0 0 1-.4 1.2L4 17a2 2 0 0 0 1.6 3.2h12.8A2 2 0 0 0 20 17l-5.6-7.5a2 2 0 0 1-.4-1.2V2"/><path d="M8.5 2h7M7 16h10"/></svg>
          </div>
          <div>
            <div className="text-[15px] font-bold tracking-tight text-white">Vironix <span className="text-teal-300">Sensitivity</span></div>
            <div className="text-[11.5px] font-medium text-slate-500">Cell-line drug response predictor</div>
          </div>
        </div>
        <div className="flex items-center gap-3">
          <div className={"flex items-center gap-2 rounded-full border px-3.5 py-1.5 text-[12.5px] font-medium " +
            (bootError ? "border-red-400/30 bg-red-400/10 text-red-300" : "border-white/[0.07] bg-white/[0.03] text-slate-400")}>
            <span className={"h-1.5 w-1.5 rounded-full " + (bootError ? "bg-red-400" : "bg-teal-300 shadow-[0_0_8px_2px_rgba(45,212,191,0.5)]")}></span>
            {statusLabel}
          </div>
          <div className="hidden sm:flex items-center gap-2 rounded-full bg-white/[0.03] border border-white/[0.07] px-3.5 py-1.5 text-[12.5px] font-medium text-slate-500">
            Research demonstration · not medical advice
          </div>
        </div>
      </header>

      {health && health.data_mode === "real" && (
        <div className="mx-auto max-w-[1680px] px-6 lg:px-8 pt-4">
          <div className="rounded-xl border border-teal-300/25 bg-teal-300/10 px-4 py-2.5 text-[13px] text-teal-100">
            <b>Real GDSC2 data</b> — predictions use genuine cancer cell lines and gene-expression profiles.
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-[400px_1fr] gap-6 p-6 lg:p-8 max-w-[1680px] mx-auto">
        {/* ---------------- QUERY PANEL ---------------- */}
        <aside className="glass rounded-2xl p-7 flex flex-col gap-7 self-start lg:sticky lg:top-8">
          <div className="flex items-center justify-between">
            <h2 className="text-[18px] font-bold text-white">Query</h2>
            <span className="text-[12px] font-medium text-slate-500">{cellLines.length} lines</span>
          </div>

          <div>
            <Label hint={cellLine ? "selected" : ""}>Cancer cell line</Label>
            <CellLineSearch list={cellLines} value={cellLine} onChange={setCellLine} />
          </div>

          <div>
            <Label hint="optional — fills SMILES">Drug preset</Label>
            <PresetSelect presets={presets} value={preset && drugName === preset.name ? preset.name : ""} onChange={choosePreset} />
          </div>

          <div>
            <Label>Drug name</Label>
            <input className={fieldBase} value={drugName} onChange={(e) => setDrugName(e.target.value)} placeholder="e.g. Erlotinib" />
          </div>

          <div>
            <Label hint="canonical">SMILES</Label>
            <textarea rows={3} value={smiles} onChange={(e) => setSmiles(e.target.value)}
              className={fieldBase + " resize-none font-mono text-[13px] leading-relaxed"} placeholder="Paste SMILES string…" />
          </div>

          <div>
            <Label>Model</Label>
            <Segmented value={model} onChange={setModel}
              options={[{ value: "gb", label: "Gradient Boosting" }, { value: "mlp", label: "PyTorch MLP" }]} />
          </div>

          <div className="flex items-end justify-between gap-4">
            <div>
              <Label>Top SHAP features</Label>
              <Stepper value={topFeatures} onChange={setTopFeat} />
            </div>
            <div className="pb-3">
              <Switch checked={llm} onChange={setLlm} label="LLM summary" />
            </div>
          </div>

          <button
            onClick={runPredict}
            disabled={!canPredict || loading}
            className={"group relative mt-1 w-full overflow-hidden rounded-xl py-4 text-[15px] font-bold transition disabled:opacity-50 disabled:cursor-not-allowed " +
              (loading ? "bg-teal-300/20 text-teal-100" : "bg-teal-300 text-slate-950 hover:bg-teal-200 hover:shadow-[0_0_30px_-6px_rgba(45,212,191,0.7)]")}
          >
            {loading ? (
              <span className="flex items-center justify-center gap-2.5">
                <svg className="animate-spin" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5"><path d="M21 12a9 9 0 1 1-6.2-8.5" strokeLinecap="round"/></svg>
                Running inference…
              </span>
            ) : (
              <span className="flex items-center justify-center gap-2">
                Predict sensitivity
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" className="transition group-hover:translate-x-0.5"><path d="M5 12h14M13 6l6 6-6 6"/></svg>
              </span>
            )}
          </button>
          {dirty && !loading && (
            <div className="-mt-3 flex items-center justify-center gap-1.5 text-[12.5px] font-medium text-amber-300/90">
              <span className="h-1.5 w-1.5 rounded-full bg-amber-300"></span> inputs changed — re-run to update
            </div>
          )}
          {predictError && (
            <div className="rounded-xl border border-red-400/30 bg-red-400/10 px-4 py-3 text-[13px] text-red-200">{predictError}</div>
          )}
        </aside>

        {/* ---------------- PREDICTION PANEL ---------------- */}
        <main className="flex flex-col gap-6">
          <div className="flex items-center justify-between">
            <h2 className="text-[18px] font-bold text-white">Prediction</h2>
            {result && !dirty && <span className="text-[12.5px] font-medium text-slate-500">up to date</span>}
          </div>

          {!result && !loading ? (
            <div className="glass rounded-2xl p-20 text-center text-slate-500">
              {bootError ? bootError : "Run a prediction to see results."}
            </div>
          ) : loading && !result ? (
            <div className="glass rounded-2xl p-20 text-center text-slate-400 flex flex-col items-center gap-3">
              <svg className="animate-spin text-teal-300" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M21 12a9 9 0 1 1-6.2-8.5" strokeLinecap="round"/></svg>
              Computing SHAP attributions…
            </div>
          ) : result ? (
            <div className={"flex flex-col gap-6 transition " + (dirty ? "opacity-60" : "opacity-100")}>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <IC50Hero result={result} animKey={animKey} />
                <Classification result={result} cellLine={cellLine} drugName={drugName} model={model} animKey={animKey} />
              </div>

              <div className="glass rounded-2xl p-7">
                <div className="grid grid-cols-1 xl:grid-cols-2 gap-x-10 gap-y-8">
                  <ShapPanel title="Top gene drivers" hint="expression" data={visGenes} mono={false} animKey={"g" + animKey} />
                  <ShapPanel title="Top drug-structure drivers" hint="Morgan bits" data={visStruct} mono={true} animKey={"s" + animKey} />
                </div>
                <div className="mt-7 pt-5 border-t border-white/[0.06]">
                  <ShapLegend />
                </div>
              </div>

              {llm && result.rationale && <RationaleCard text={result.rationale} animKey={animKey} />}

              <div className="text-center text-[12.5px] text-slate-600 pb-2">
                Predictions are model estimates for research only — not validated clinical guidance.
              </div>
            </div>
          ) : null}
        </main>
      </div>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(<App />);
