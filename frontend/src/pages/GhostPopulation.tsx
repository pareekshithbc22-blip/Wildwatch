import { useEffect, useState } from "react";

// Same base as lib/api.ts: relative by default, so requests go through the Vite proxy to the backend port.
const API_BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") ?? "";

interface RegionalRow {
  region: string;
  any_reported_det_w0: number;
  any_reported_det_w3: number;
  naive_delta: number;
  occ_prob_w0: number;
  occ_prob_w3: number;
  true_delta: number;
  uncertainty: number;
}

interface SelectedSite {
  site_id: string;
  region: string;
  audit_cost: number;
  mean_uncertainty: number;
  weighted_loss_risk: number;
  ghost_discrepancy: number;
  priority_score: number;
}

interface GhostReport {
  metrics: {
    cal_cv_roc_auc: number;
    cal_cv_brier: number;
    cal_cv_accuracy: number;
  };
  regional_summary: RegionalRow[];
  trend_counts: Record<string, number>;
  verification_budget_used: number;
  verification_budget_limit: number;
  selected_sites_count: number;
  selected_sites_by_region: Record<string, number>;
  selected_sites: SelectedSite[];
}

async function fetchReport(path: string, init?: RequestInit): Promise<GhostReport> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}/api/ghost-population/${path}`, init);
  } catch {
    throw new Error("Cannot reach the backend. Check that the backend window is still running.");
  }
  // A stopped backend (proxy error) or a wrong route can answer with text or HTML instead of JSON.
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    if (typeof body?.detail === "string") throw new Error(body.detail);
    throw new Error(`The backend returned HTTP ${res.status}. Check that the backend window is still running.`);
  }
  if (!body?.metrics || !body.trend_counts || !body.selected_sites_by_region
    || !Array.isArray(body.regional_summary) || !Array.isArray(body.selected_sites)) {
    throw new Error("The backend did not return a valid Ghost Population report.");
  }
  return body as GhostReport;
}

export default function GhostPopulation() {
  const [report, setReport] = useState<GhostReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [recomputing, setRecomputing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadReport = async () => {
    setLoading(true);
    setError(null);
    try {
      setReport(await fetchReport("report"));
    } catch (e: any) {
      setError(e.message || "Failed to load Ghost Population report");
    } finally {
      setLoading(false);
    }
  };

  const handleRecompute = async () => {
    setRecomputing(true);
    setError(null);
    try {
      setReport(await fetchReport("recompute", { method: "POST" }));
    } catch (e: any) {
      setError(e.message || "Failed to recompute");
    } finally {
      setRecomputing(false);
    }
  };

  useEffect(() => {
    loadReport();
  }, []);

  if (loading) return <div className="p-8 text-slate-600">Loading Mission 02: Ghost Population analysis...</div>;
  if (error) return (
    <div className="p-8 space-y-3">
      <p className="text-red-600">Error: {error}</p>
      <button onClick={loadReport} className="px-4 py-2 rounded-lg bg-emerald-700 text-white text-sm font-medium hover:bg-emerald-800">
        Try again
      </button>
    </div>
  );
  if (!report) return <div className="p-8 text-slate-600">No Ghost Population report is available yet.</div>;

  const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-emerald-700">
            Mission 02 · Offline Ecological Intelligence
          </p>
          <h1 className="text-2xl font-bold text-slate-900">The Ghost Population</h1>
          <p className="text-sm text-slate-600">
            Sampling-bias correction separating genuine local species losses from undetected ghost populations.
          </p>
        </div>
        <button
          onClick={handleRecompute}
          disabled={recomputing}
          className="px-4 py-2 rounded-lg bg-emerald-700 text-white text-sm font-medium hover:bg-emerald-800 disabled:opacity-50"
        >
          {recomputing ? "Recomputing Offline..." : "Recompute Offline Pipeline"}
        </button>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="p-4 bg-white rounded-xl border border-slate-200 shadow-sm">
          <div className="text-xs text-slate-500">CAL 5-Fold ROC-AUC</div>
          <div className="text-2xl font-bold text-emerald-700">{report.metrics.cal_cv_roc_auc.toFixed(4)}</div>
          <div className="text-xs text-slate-500">Brier: {report.metrics.cal_cv_brier.toFixed(4)}</div>
        </div>
        <div className="p-4 bg-white rounded-xl border border-slate-200 shadow-sm">
          <div className="text-xs text-slate-500">Genuine Local Losses</div>
          <div className="text-2xl font-bold text-red-600">{report.trend_counts.GENUINE_LOCAL_LOSS ?? 0}</div>
          <div className="text-xs text-slate-500">BLIND site-species pairs</div>
        </div>
        <div className="p-4 bg-white rounded-xl border border-slate-200 shadow-sm">
          <div className="text-xs text-slate-500">Ghost Populations (False Declines)</div>
          <div className="text-2xl font-bold text-amber-600">
            {report.trend_counts.GHOST_POPULATION_FALSE_DECLINE ?? 0}
          </div>
          <div className="text-xs text-slate-500">
            False increases: {report.trend_counts.MISLEADING_FALSE_INCREASE ?? 0}
          </div>
        </div>
        <div className="p-4 bg-white rounded-xl border border-slate-200 shadow-sm">
          <div className="text-xs text-slate-500">Field-Verification Plan (MILP)</div>
          <div className="text-2xl font-bold text-slate-900">
            {report.selected_sites_count} sites ({report.verification_budget_used}/{report.verification_budget_limit})
          </div>
          <div className="text-xs text-slate-500">
            {Object.entries(report.selected_sites_by_region)
              .map(([r, c]) => `${r}: ${c}`)
              .join(" · ")}
          </div>
        </div>
      </div>

      {/* Regional Bias vs True Occupancy Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200">
          <h2 className="font-semibold text-slate-900">Regional Trends: Naive Detections vs. Bias-Corrected Occupancy (W0 → W3)</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="bg-slate-50 text-slate-600 text-xs uppercase">
              <tr>
                <th className="px-4 py-3">Region</th>
                <th className="px-4 py-3">Naive W0 → W3</th>
                <th className="px-4 py-3">Naive Δ</th>
                <th className="px-4 py-3">True Occ. W0 → W3</th>
                <th className="px-4 py-3">True Δ</th>
                <th className="px-4 py-3">Mean Uncertainty</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {report.regional_summary.map((row) => (
                <tr key={row.region}>
                  <td className="px-4 py-3 font-semibold text-slate-900">{row.region}</td>
                  <td className="px-4 py-3">{pct(row.any_reported_det_w0)} → {pct(row.any_reported_det_w3)}</td>
                  <td className={`px-4 py-3 font-medium ${row.naive_delta < 0 ? "text-red-600" : "text-emerald-700"}`}>
                    {row.naive_delta >= 0 ? "+" : ""}{pct(row.naive_delta)}
                  </td>
                  <td className="px-4 py-3">{pct(row.occ_prob_w0)} → {pct(row.occ_prob_w3)}</td>
                  <td className={`px-4 py-3 font-semibold ${row.true_delta < -0.05 ? "text-red-600" : "text-slate-700"}`}>
                    {row.true_delta >= 0 ? "+" : ""}{pct(row.true_delta)}
                  </td>
                  <td className="px-4 py-3">{row.uncertainty.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* MILP Selected Verification Sites */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200">
          <h2 className="font-semibold text-slate-900">
            Optimal Field-Verification Sites (Budget: {report.verification_budget_used}/{report.verification_budget_limit} units · ≥2 per region)
          </h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="bg-slate-50 text-slate-600 text-xs uppercase">
              <tr>
                <th className="px-4 py-3">Site ID</th>
                <th className="px-4 py-3">Region</th>
                <th className="px-4 py-3">Audit Cost</th>
                <th className="px-4 py-3">Uncertainty</th>
                <th className="px-4 py-3">Weighted Loss Risk</th>
                <th className="px-4 py-3">Priority Score</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {report.selected_sites.map((s) => (
                <tr key={s.site_id}>
                  <td className="px-4 py-3 font-mono font-semibold text-slate-900">{s.site_id}</td>
                  <td className="px-4 py-3">{s.region}</td>
                  <td className="px-4 py-3">{s.audit_cost}</td>
                  <td className="px-4 py-3">{s.mean_uncertainty.toFixed(3)}</td>
                  <td className="px-4 py-3">{s.weighted_loss_risk.toFixed(2)}</td>
                  <td className="px-4 py-3 font-semibold text-emerald-700">{s.priority_score.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}