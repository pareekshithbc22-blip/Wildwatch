import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score
from scipy.optimize import milp, LinearConstraint, Bounds


def clean_str_col(s, upper=False):
    s = s.astype(str).str.strip()
    return s.str.upper() if upper else s.str.lower()


def parse_model_score(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    try:
        v = float(s[:-1]) / 100.0 if s.endswith("%") else float(s)
        return float(np.clip(v, 0.0, 1.0))
    except ValueError:
        return np.nan


def parse_detection(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if s in {"1", "1.0", "true", "yes"}:
        return 1.0
    if s in {"0", "0.0", "false", "no"}:
        return 0.0
    return np.nan


def run_ghost_population_pipeline(data_dir="."):
    sites = pd.read_csv(os.path.join(data_dir, "sites.csv"))
    species = pd.read_csv(os.path.join(data_dir, "species.csv"))
    hab = pd.read_csv(os.path.join(data_dir, "habitat_by_wave.csv"))
    surv = pd.read_csv(os.path.join(data_dir, "surveys.csv"))
    det = pd.read_csv(os.path.join(data_dir, "detector_outputs.csv"))
    ref = pd.read_csv(os.path.join(data_dir, "reference_occupancy.csv"))

    # 1. Clean IDs & Categoricals
    sites["site_id"] = clean_str_col(sites["site_id"], upper=True)
    sites["region"] = clean_str_col(sites["region"], upper=True)
    species["species_id"] = clean_str_col(species["species_id"], upper=True)
    ref["site_id"] = clean_str_col(ref["site_id"], upper=True)
    ref["species_id"] = clean_str_col(ref["species_id"], upper=True)
    ref["wave"] = clean_str_col(ref["wave"], upper=True)

    # 2. Clean & Deduplicate Habitat
    hab["site_id"] = clean_str_col(hab["site_id"], upper=True)
    hab["wave"] = clean_str_col(hab["wave"], upper=True)
    hab_cols = ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]
    for col in hab_cols:
        hab[col] = pd.to_numeric(hab[col], errors="coerce")
        hab.loc[(hab[col] < 0.0) | (hab[col] > 1.0), col] = np.nan
    hab = hab.groupby(["site_id", "wave"], as_index=False).mean(numeric_only=True)
    for col in hab_cols:
        hab[col] = hab.groupby("site_id")[col].transform(lambda x: x.fillna(x.mean()))
        hab[col] = hab[col].fillna(hab[col].median())

    # 3. Clean & Deduplicate Surveys
    surv["survey_id"] = clean_str_col(surv["survey_id"], upper=True)
    surv["site_id"] = clean_str_col(surv["site_id"], upper=True)
    surv["wave"] = clean_str_col(surv["wave"], upper=True)
    surv["modality"] = clean_str_col(surv["modality"], upper=False)
    surv["firmware"] = clean_str_col(surv["firmware"], upper=True)
    surv["time_of_day"] = clean_str_col(surv["time_of_day"], upper=False)

    surv["active_minutes"] = pd.to_numeric(surv["active_minutes"], errors="coerce")
    surv.loc[(surv["active_minutes"] < 0) | (surv["active_minutes"] > surv["scheduled_minutes"]), "active_minutes"] = np.nan
    for col in ["noise_index", "obstruction_index", "rain_index"]:
        surv[col] = pd.to_numeric(surv[col], errors="coerce")
        surv.loc[(surv[col] < 0.0) | (surv[col] > 1.0), col] = np.nan

    surv = surv.groupby("survey_id", as_index=False).agg({
        "site_id": "first", "wave": "first", "replicate": "first",
        "modality": "first", "scheduled_minutes": "first",
        "active_minutes": "mean", "noise_index": "mean",
        "obstruction_index": "mean", "rain_index": "mean",
        "firmware": "first", "time_of_day": "first",
    })
    for col in ["active_minutes", "noise_index", "obstruction_index", "rain_index"]:
        surv[col] = surv[col].fillna(surv.groupby(["wave", "modality"])[col].transform("median"))
        surv[col] = surv[col].fillna(surv[col].median())
    surv["effort_ratio"] = np.clip(surv["active_minutes"] / surv["scheduled_minutes"].replace(0, np.nan), 0.0, 1.0).fillna(0.0)
    surv["is_active"] = (surv["active_minutes"] > 0).astype(float)

    # 4. Clean & Deduplicate Detector Outputs
    det["survey_id"] = clean_str_col(det["survey_id"], upper=True)
    det["species_id"] = clean_str_col(det["species_id"], upper=True)
    det["reported_detection"] = det["reported_detection"].map(parse_detection)
    det["model_score"] = det["model_score"].map(parse_model_score)
    det["event_count"] = pd.to_numeric(det["event_count"], errors="coerce")
    det.loc[det["event_count"] < 0, "event_count"] = np.nan

    det = det.groupby(["survey_id", "species_id"], as_index=False).agg({
        "reported_detection": "max",
        "model_score": "mean",
        "event_count": "mean",
    })

    # 5. Feature Engineering (Sampling-Bias & Firmware Shift Features)
    waves = ["W0", "W1", "W2", "W3"]
    wave_num_map = {"W0": 0, "W1": 1, "W2": 2, "W3": 3}

    ds = det.merge(surv, on="survey_id", how="inner").merge(species, on="species_id", how="left")
    ds["is_audio"] = (ds["modality"] == "audio").astype(float)
    ds["is_camera"] = (ds["modality"] == "camera").astype(float)
    ds["is_f2"] = (ds["firmware"] == "F2").astype(float)
    ds["modality_suitability"] = np.where(ds["modality"] == "audio", ds["audio_suitability"], ds["camera_suitability"])
    ds["effective_effort"] = (
        ds["effort_ratio"] * ds["modality_suitability"]
        * (1.0 - 0.5 * ds["noise_index"] * ds["is_audio"] - 0.5 * ds["obstruction_index"] * ds["is_camera"])
        * (1.0 - 0.3 * ds["rain_index"])
    )
    ds["high_score_flag"] = (ds["model_score"] >= 0.5).astype(float)
    ds["mid_score_flag"] = (ds["model_score"] >= 0.3).astype(float)

    agg = ds.groupby(["site_id", "species_id", "wave"], as_index=False).agg(
        n_surveys=("survey_id", "count"),
        n_active_surveys=("is_active", "sum"),
        total_active_min=("active_minutes", "sum"),
        mean_effort_ratio=("effort_ratio", "mean"),
        sum_effective_effort=("effective_effort", "sum"),
        mean_noise=("noise_index", "mean"),
        mean_obstruction=("obstruction_index", "mean"),
        mean_rain=("rain_index", "mean"),
        frac_audio=("is_audio", "mean"),
        frac_f2=("is_f2", "mean"),
        n_reported_det=("reported_detection", "sum"),
        any_reported_det=("reported_detection", "max"),
        mean_reported_det=("reported_detection", "mean"),
        max_score=("model_score", "max"),
        mean_score=("model_score", "mean"),
        std_score=("model_score", "std"),
        sum_score=("model_score", "sum"),
        sum_high_score=("high_score_flag", "sum"),
        sum_mid_score=("mid_score_flag", "sum"),
        sum_events=("event_count", "sum"),
        max_events=("event_count", "max"),
        n_missing_score=("model_score", lambda x: x.isna().sum()),
    )
    f1_agg = ds[ds["firmware"] == "F1"].groupby(["site_id", "species_id", "wave"], as_index=False).agg(
        f1_max_score=("model_score", "max"), f1_mean_score=("model_score", "mean"), f1_det=("reported_detection", "sum")
    )
    f2_agg = ds[ds["firmware"] == "F2"].groupby(["site_id", "species_id", "wave"], as_index=False).agg(
        f2_max_score=("model_score", "max"), f2_mean_score=("model_score", "mean"), f2_det=("reported_detection", "sum")
    )

    grid = pd.MultiIndex.from_product(
        [sites["site_id"].unique(), species["species_id"].unique(), waves],
        names=["site_id", "species_id", "wave"]
    ).to_frame(index=False)

    panel = (
        grid.merge(sites, on="site_id", how="left")
        .merge(species, on="species_id", how="left")
        .merge(hab, on=["site_id", "wave"], how="left")
        .merge(agg, on=["site_id", "species_id", "wave"], how="left")
        .merge(f1_agg, on=["site_id", "species_id", "wave"], how="left")
        .merge(f2_agg, on=["site_id", "species_id", "wave"], how="left")
        .merge(ref, on=["site_id", "species_id", "wave"], how="left")
    )
    panel["wave_num"] = panel["wave"].map(wave_num_map)
    panel["canopy_delta"] = panel["canopy_fraction"] - panel["initial_canopy"]

    panel = panel.sort_values(["site_id", "species_id", "wave_num"]).reset_index(drop=True)
    for col in ["max_score", "mean_score", "any_reported_det", "sum_events", "canopy_fraction", "disturbance_index"]:
        panel[f"{col}_prev"] = panel.groupby(["site_id", "species_id"])[col].shift(1)
        panel[f"{col}_next"] = panel.groupby(["site_id", "species_id"])[col].shift(-1)
        panel[f"{col}_site_sp_mean"] = panel.groupby(["site_id", "species_id"])[col].transform("mean")

    panel_enc = pd.get_dummies(panel, columns=["region", "guild", "species_id"], drop_first=False, dtype=float)
    feature_cols = [c for c in panel_enc.columns if c not in {"site_id", "wave", "occupied"}]

    # 6. Train 5-Fold GroupKFold Ensemble on CAL Sites Only
    cal_mask = panel["occupied"].notna()
    X_cal = panel_enc.loc[cal_mask, feature_cols]
    y_cal = panel.loc[cal_mask, "occupied"].astype(int).values
    groups_cal = panel.loc[cal_mask, "site_id"].values

    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(X_cal))
    models = []
    for tr_idx, va_idx in gkf.split(X_cal, y_cal, groups_cal):
        clf = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.04, max_depth=5,
            min_samples_leaf=20, l2_regularization=1.0, random_state=42
        )
        clf.fit(X_cal.iloc[tr_idx], y_cal[tr_idx])
        oof_preds[va_idx] = clf.predict_proba(X_cal.iloc[va_idx])[:, 1]
        models.append(clf)

    metrics = {
        "cal_cv_roc_auc": round(float(roc_auc_score(y_cal, oof_preds)), 4),
        "cal_cv_brier": round(float(brier_score_loss(y_cal, oof_preds)), 4),
        "cal_cv_accuracy": round(float(accuracy_score(y_cal, oof_preds >= 0.5)), 4),
    }

    # 7. Predict Independently on BLIND Sites + Quantify Uncertainty
    blind_mask = ~cal_mask
    X_blind = panel_enc.loc[blind_mask, feature_cols]
    fold_preds = np.column_stack([m.predict_proba(X_blind)[:, 1] for m in models])
    p_mean = fold_preds.mean(axis=1)
    p_std = fold_preds.std(axis=1)
    entropy = -(p_mean * np.log(np.clip(p_mean, 1e-6, 1 - 1e-6)) + (1 - p_mean) * np.log(np.clip(1 - p_mean, 1e-6, 1 - 1e-6)))

    blind_df = panel.loc[blind_mask, [
        "site_id", "region", "species_id", "wave", "wave_num",
        "conservation_weight", "audit_cost", "any_reported_det"
    ]].copy()
    blind_df["occ_prob"] = p_mean
    blind_df["uncertainty"] = entropy + 2.0 * p_std

    # 8. Separate Genuine Loss vs. Ghost Populations (W0 -> W3)
    w0 = blind_df[blind_df["wave"] == "W0"].set_index(["site_id", "species_id"])
    w3 = blind_df[blind_df["wave"] == "W3"].set_index(["site_id", "species_id"])
    trend = w0[["region", "conservation_weight", "audit_cost", "any_reported_det", "occ_prob"]].join(
        w3[["any_reported_det", "occ_prob", "uncertainty"]], lsuffix="_w0", rsuffix="_w3"
    ).reset_index()
    trend["naive_delta"] = trend["any_reported_det_w3"].fillna(0) - trend["any_reported_det_w0"].fillna(0)
    trend["true_delta"] = trend["occ_prob_w3"] - trend["occ_prob_w0"]
    trend["weighted_loss_risk"] = np.maximum(0.0, -trend["true_delta"]) * trend["conservation_weight"]
    trend["ghost_discrepancy"] = np.abs(trend["naive_delta"] - trend["true_delta"]) * trend["conservation_weight"]

    def classify_trend(row):
        if row["true_delta"] <= -0.25:
            return "GENUINE_LOCAL_LOSS"
        if row["naive_delta"] <= -0.5 and row["true_delta"] > -0.15:
            return "GHOST_POPULATION_FALSE_DECLINE"
        if row["naive_delta"] >= 0.5 and row["true_delta"] < 0.15:
            return "MISLEADING_FALSE_INCREASE"
        return "STABLE_OR_MODERATE"

    trend["trend_label"] = trend.apply(classify_trend, axis=1)

    regional_summary = (
        trend.groupby("region", as_index=False)[
            ["any_reported_det_w0", "any_reported_det_w3", "naive_delta", "occ_prob_w0", "occ_prob_w3", "true_delta", "uncertainty"]
        ].mean().round(4)
    )

    # 9. Constrained MILP Field-Verification Optimizer (Budget <= 30, >= 2 sites per region)
    site_prio = trend.groupby(["site_id", "region", "audit_cost"], as_index=False).agg(
        mean_uncertainty=("uncertainty", "mean"),
        weighted_loss_risk=("weighted_loss_risk", "sum"),
        ghost_discrepancy=("ghost_discrepancy", "sum"),
    )
    site_prio["priority_score"] = (
        site_prio["mean_uncertainty"] * 2.0
        + site_prio["weighted_loss_risk"] * 1.5
        + site_prio["ghost_discrepancy"] * 0.5
    )

    n = len(site_prio)
    constraints = [LinearConstraint(site_prio["audit_cost"].values.reshape(1, -1), lb=[-np.inf], ub=[30])]
    for reg in sorted(site_prio["region"].unique()):
        mask = (site_prio["region"] == reg).astype(float).values.reshape(1, -1)
        constraints.append(LinearConstraint(mask, lb=[2], ub=[np.inf]))

    res = milp(
        c=-site_prio["priority_score"].values,
        integrality=np.ones(n),
        bounds=Bounds(lb=np.zeros(n), ub=np.ones(n)),
        constraints=constraints,
    )
    selected_sites = site_prio[res.x > 0.5].sort_values(["region", "priority_score"], ascending=[True, False])

    # Export offline deliverables
    blind_df.to_csv(os.path.join(data_dir, "blind_occupancy_predictions.csv"), index=False)
    selected_sites.to_csv(os.path.join(data_dir, "selected_verification_sites.csv"), index=False)

    report = {
        "metrics": metrics,
        "regional_summary": regional_summary.to_dict(orient="records"),
        "trend_counts": trend["trend_label"].value_counts().to_dict(),
        "verification_budget_used": int(selected_sites["audit_cost"].sum()),
        "verification_budget_limit": 30,
        "selected_sites_count": int(len(selected_sites)),
        "selected_sites_by_region": selected_sites.groupby("region")["site_id"].count().to_dict(),
        "selected_sites": selected_sites.round(4).to_dict(orient="records"),
    }
    with open(os.path.join(data_dir, "ghost_population_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    out = run_ghost_population_pipeline(".")
    print("CAL CV Metrics:", out["metrics"])
    print("Trend Counts:", out["trend_counts"])
    print(f"MILP Selected Sites: {out['selected_sites_count']} | Budget Used: {out['verification_budget_used']}/30")
    print("By Region:", out["selected_sites_by_region"])
    print("Saved: blind_occupancy_predictions.csv, selected_verification_sites.csv, ghost_population_report.json")