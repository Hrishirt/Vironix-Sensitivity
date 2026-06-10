/* dashboard.jsx — prediction result components */
const { useState: useStateD, useEffect: useEffectD } = React;

const SENS = "#2DE0B0"; // sensitive / lower IC50
const RESI = "#FF5C7C"; // resistant / higher IC50

/* IC50 hero stat */
function IC50Hero({ result, animKey }) {
  return (
    <div className="glass rounded-2xl p-7 flex flex-col justify-between">
      <div className="flex items-center gap-2 text-[12px] font-semibold uppercase tracking-[0.14em] text-slate-400">
        <span className="h-1.5 w-1.5 rounded-full bg-teal-300"></span> Predicted IC50
      </div>
      <div key={animKey} className="mt-4 fade-up">
        <div className="flex items-end gap-2">
          <span className="font-display text-[58px] leading-[0.9] font-semibold text-white tabular-nums tracking-tight">{result.ic50_uM}</span>
          <span className="mb-2 text-[20px] font-medium text-teal-300">µM</span>
        </div>
        <div className="mt-3 flex items-center gap-3 font-mono text-[13px] text-slate-400">
          <span>ln(IC50) = {result.lnIC50.toFixed(3)}</span>
          <span className="text-slate-600">•</span>
          <span>threshold {result.threshold.toFixed(2)}</span>
        </div>
      </div>
    </div>
  );
}

/* classification card */
function Classification({ result, cellLine, drugName, model, animKey }) {
  const resistant = result.classification === "RESISTANT";
  const c = resistant ? RESI : SENS;
  return (
    <div className="glass rounded-2xl p-7 flex flex-col justify-between"
         style={{ boxShadow: `inset 0 0 0 1px rgba(255,255,255,0.04), 0 0 60px -30px ${c}` }}>
      <div className="text-[12px] font-semibold uppercase tracking-[0.14em] text-slate-400">Classification</div>
      <div key={animKey} className="mt-4 fade-up">
        <div className="inline-flex items-center gap-2.5 rounded-full px-4 py-2"
             style={{ background: `${c}1a`, boxShadow: `inset 0 0 0 1px ${c}55` }}>
          <span className="relative flex h-2.5 w-2.5">
            <span className="absolute inline-flex h-full w-full rounded-full opacity-60 animate-ping" style={{ background: c }}></span>
            <span className="relative inline-flex h-2.5 w-2.5 rounded-full" style={{ background: c }}></span>
          </span>
          <span className="text-[16px] font-bold tracking-wide" style={{ color: c }}>{result.classification}</span>
        </div>
        <div className="mt-4 flex flex-wrap items-center gap-x-2 gap-y-1 text-[14px] text-slate-300">
          <span className="font-semibold text-white">{drugName}</span>
          <span className="text-slate-600">·</span>
          <span>{cellLine}</span>
          <span className="text-slate-600">·</span>
          <span className="font-mono text-[12.5px] text-slate-400">{model === "gb" ? "GBM" : "MLP"}</span>
        </div>
        {result.pathway && result.pathway !== "—" && (
          <div className="mt-3 inline-flex items-center gap-2 rounded-lg bg-white/[0.04] border border-white/[0.06] px-3 py-1.5 text-[13px] font-medium text-teal-200">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M9 3v4M15 3v4M9 21v-4M15 21v-4M5 9H1M23 9h-4M5 15H1M23 15h-4M7 7h10v10H7z"/></svg>
            {result.pathway}
          </div>
        )}
      </div>
    </div>
  );
}

/* one diverging SHAP row */
function ShapRow({ d, max, mono, animKey }) {
  const resistant = d.shap > 0;
  const c = resistant ? RESI : SENS;
  const pct = Math.min(100, (Math.abs(d.shap) / max) * 100);
  return (
    <div className="flex items-center gap-3 group">
      <div className={"w-[78px] shrink-0 text-right text-[13px] " + (mono ? "font-mono text-slate-400" : "font-semibold text-slate-200")}>{d.name}</div>
      <div className="relative h-[26px] flex-1 rounded-md bg-slate-950/50 border border-white/[0.05] overflow-hidden">
        <div className="absolute left-1/2 top-0 h-full w-px bg-white/15"></div>
        <div
          key={animKey}
          className="bar absolute top-1/2 -translate-y-1/2 h-[14px] rounded-[4px]"
          style={{
            [resistant ? "left" : "right"]: "50%",
            width: `calc(${pct / 2}% )`,
            background: resistant
              ? `linear-gradient(90deg, ${c}33, ${c})`
              : `linear-gradient(270deg, ${c}33, ${c})`,
            boxShadow: `0 0 14px -4px ${c}`,
          }}
        ></div>
      </div>
      <div className="w-[46px] shrink-0 text-left font-mono text-[12px] tabular-nums" style={{ color: c }}>
        {d.shap > 0 ? "+" : ""}{d.shap.toFixed(2)}
      </div>
    </div>
  );
}

function ShapPanel({ title, hint, data, mono, animKey }) {
  const max = Math.max(...data.map(d => Math.abs(d.shap)), 0.01);
  return (
    <div>
      <div className="mb-4 flex items-baseline gap-2">
        <h3 className="text-[15px] font-bold text-white">{title}</h3>
        <span className="text-[12.5px] text-slate-500">{hint}</span>
      </div>
      <div className="flex flex-col gap-2">
        {data.map((d, i) => <ShapRow key={d.name + i} d={d} max={max} mono={mono} animKey={animKey + "-" + i} />)}
      </div>
    </div>
  );
}

function ShapLegend() {
  return (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-[12.5px] text-slate-400">
      <span className="flex items-center gap-2"><span className="h-2.5 w-4 rounded-sm" style={{ background: `linear-gradient(270deg, ${SENS}33, ${SENS})` }}></span> pushes toward sensitive <span className="text-slate-600">(lower IC50)</span></span>
      <span className="flex items-center gap-2"><span className="h-2.5 w-4 rounded-sm" style={{ background: `linear-gradient(90deg, ${RESI}33, ${RESI})` }}></span> pushes toward resistant <span className="text-slate-600">(higher IC50)</span></span>
    </div>
  );
}

/* LLM rationale card */
function RationaleCard({ text, animKey }) {
  return (
    <div className="relative overflow-hidden rounded-2xl glass p-7">
      <div className="absolute left-0 top-0 h-full w-1" style={{ background: `linear-gradient(180deg, #00D4FF, #2DE0B0)` }}></div>
      <div className="flex items-center gap-2.5 mb-3">
        <svg className="text-teal-300" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M12 3v2M5.6 5.6l1.4 1.4M3 12h2M19 12h2M17 7l1.4-1.4M9 18h6M10 21h4M9 18a5 5 0 1 1 6 0z"/></svg>
        <span className="text-[12px] font-bold uppercase tracking-[0.16em] text-teal-300">AI Rationale</span>
      </div>
      <p key={animKey} className="fade-up text-[15.5px] leading-[1.7] text-slate-300 max-w-[78ch]">{text}</p>
    </div>
  );
}

Object.assign(window, { IC50Hero, Classification, ShapPanel, ShapLegend, RationaleCard, SENS, RESI });
