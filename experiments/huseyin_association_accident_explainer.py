"""huseyin_association_accident_explainer.py - Kaza duzeyinde sayim + ilginc birliktelikler: Turkce anlatim (HTML) + ozet
=========================================================================================================================
Uc kosunun ciktilarini OKUR, analiz yapmaz (sadece tablolari birlestirir / sayar):
    outputs/huseyin_association_v2_accident/   (huseyin_association_rules.py --unit accident)  -> ana sonuc
    outputs/huseyin_association_v2/            (huseyin_association_rules.py --unit row)       -> satir sayimi, kiyas
    outputs/huseyin_association_v2_insights/   (huseyin_association_insights.py)               -> kesif bolumu
Grafikler HTML'e gomulur; dosya tek basina her tarayicida acilir. Metindeki iddialar assert ile veriye karsi kontrol
edilir: sonuclar degisirse script durur ve metnin guncellenmesi gerektigini soyler.

Satir sayimli v2 sayfasi (huseyin_association_explainer.py -> huseyin_association_v2_explainer.html) ayri kalir.

Calistirma (proje klasorunden, once uc kosu calismis olmali):
    python experiments/huseyin_association_accident_explainer.py

Ciktilar:
    experiments/results/huseyin_association_v2_accident_explainer.html
    experiments/results/huseyin_association_v2_accident_summary_tr.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import experiments.huseyin_association_explainer as E  # noqa: E402
from experiments.huseyin_association_explainer import (CSS, esc, find_rule, img, items_of, n_, num, ov_row,  # noqa: E402
                                                       pct, rule_tr, rule_tr_plain, table)

RESULTS_DIR = ROOT / "experiments" / "results"
ACC_RUN, ROW_RUN, INS_RUN = "huseyin_association_v2_accident", "huseyin_association_v2", "huseyin_association_v2_insights"
SER, FAT = "target=Serious", "severity_original=Fatal injury"
GROUPED, ROWLEVEL = "accident-grouped", "row-level"
ONE_VEH, TWO_VEH = "Number_of_vehicles_involved=1", "Number_of_vehicles_involved=2"
DARK_NL, DARK_LIT = "Light_conditions=Darkness - no lighting", "Light_conditions=Darkness - lights lit"
NO_JUNC, NIGHT, U18 = "Types_of_Junction=No junction", "Time_period=Night (00-06)", "Age_band_of_driver=Under 18"
SAT, RESID = "Day_of_week=Saturday", "Area_accident_occured=Residential areas"
VWV = "Type_of_collision=Vehicle with vehicle collision"

E.GLOSS.update({
    "Age_band_of_driver=31-50": "Sürücü 31–50 yaş",
    "Area_accident_occured=Office areas": "Ofis bölgesi",
    "Area_accident_occured=Residential areas": "Yerleşim alanı",
    "Cause_of_accident=Driving carelessly": "Neden: dikkatsiz sürüş",
    "Cause_of_accident=No priority to vehicle": "Neden: araca yol vermeme",
    "Day_of_week=Wednesday": "Çarşamba",
    "Driving_experience=2-5yr": "Sürücü deneyimi 2–5 yıl",
    "Lanes_or_Medians=Two-way (divided with broken lines road marking)": "İki yönlü yol (kesikli çizgiyle ayrılmış)",
    "Light_conditions=Daylight": "Gün ışığı",
    "Owner_of_vehicle=Owner": "Aracı sahibi kullanıyor",
    "Time_period=Morning (06-12)": "Sabah (06–12)",
    "Type_of_collision=Collision with pedestrians": "Yaya çarpması",
    "Type_of_vehicle=Automobile": "Otomobil",
    "Type_of_vehicle=Other": "Araç türü: diğer",
    "Type_of_vehicle=Pick up upto 10Q": "Pikap (≤10 q)",
    "Types_of_Junction=Crossing": "Kavşak: dört yol",
    "Weather_conditions=Raining": "Yağmurlu",
    "Weather_conditions=Other": "Hava: diğer",
    "Day_of_week=Tuesday": "Salı",
    "Day_of_week=Thursday": "Perşembe",
    "Day_of_week=Friday": "Cuma",
})
COL_TR = {"Cause_of_accident": "Kaza nedeni", "Owner_of_vehicle": "Araç sahipliği", "Driving_experience": "Sürücü deneyimi",
          "Type_of_vehicle": "Araç türü", "Road_surface_type": "Yol kaplaması", "Educational_level": "Eğitim",
          "Area_accident_occured": "Kaza bölgesi", "Lanes_or_Medians": "Şerit / refüj", "Pedestrian_movement": "Yaya hareketi",
          "Type_of_collision": "Çarpışma türü", "Age_band_of_driver": "Sürücü yaşı", "Vehicle_movement": "Araç hareketi",
          "Sex_of_driver": "Sürücü cinsiyeti", "Road_allignment": "Yol geometrisi",
          "Vehicle_driver_relation": "Sürücü–araç ilişkisi", "Defect_of_vehicle": "Araç kusuru",
          "Types_of_Junction": "Kavşak tipi", "severity_original": "Kaza şiddeti"}


def pv(p) -> str:
    p = float(p)
    return "&lt; 0,001" if p < 0.001 else num(p, 3)


def peq(p) -> str:
    """'p &lt; 0,001' veya 'p = 0,123' (Turkce metinde sayidan sonra ek kullanmamak icin cumleler eksiz kuruldu)."""
    return "p &lt; 0,001" if float(p) < 0.001 else f"p = {num(p, 3)}"


def has(antecedent: str, item: str) -> bool:
    return item in items_of(antecedent)


def rng(lo, hi) -> str:
    if pd.isna(lo):
        return ""
    return num(lo) if abs(lo - hi) < 5e-3 else f"{num(lo)}–{num(hi)}"


# -----------------------------------------------------------------------------
# Veri
# -----------------------------------------------------------------------------
def load() -> dict:
    def csv(run, name):
        return pd.read_csv(ROOT / "outputs" / run / f"{name}.csv", encoding="utf-8-sig")

    def js(run, name):
        return json.loads((ROOT / "outputs" / run / name).read_text(encoding="utf-8"))
    acc = {k: csv(ACC_RUN, v) for k, v in [
        ("R", "dev_rules_target_Serious"), ("F", "dev_rules_severity_original_Fatal_injury"), ("OV", "crossfit_overall"),
        ("S", "sensitivity_summary"), ("P", "permutation_null"), ("X", "extra_rule_pairs"), ("SR", "sensitivity_rules"),
        ("CR", "crossfit_rules")]}
    acc["CFG"] = js(ACC_RUN, "experiment_config.json")
    row = {k: csv(ROW_RUN, v) for k, v in [
        ("R", "dev_rules_target_Serious"), ("F", "dev_rules_severity_original_Fatal_injury"), ("OV", "crossfit_overall"),
        ("P", "permutation_null"), ("S", "sensitivity_summary")]}
    row["CFG"] = js(ROW_RUN, "experiment_config.json")
    ins = {k: csv(INS_RUN, k) for k in [
        "unit_by_vehicles", "unit_cross_measurement", "unit_cross_measurement_pairs", "subgroups_risk",
        "subgroups_protective", "subgroups_replication", "light_by_vehicles", "context_by_vehicles",
        "single_vehicle_modifiers", "severity_ladder", "stratified_effects", "interaction_scan",
        "interaction_scan_replication", "within_accident_variation"]}
    ins["J"] = js(INS_RUN, "insights.json")
    for name, cfg in (("accident", acc["CFG"]), ("row", row["CFG"]), ("insights", ins["J"])):
        if cfg["split"]["split_sha256_lf"] != acc["CFG"]["split"]["split_sha256_lf"]:
            raise ValueError(f"{name} run used a different split file")
    return {"acc": acc, "row": row, "ins": ins}


def perm_table(P: pd.DataFrame) -> pd.DataFrame:
    g = P.groupby("setting", sort=False)["n_rules"]
    return pd.DataFrame({"mean": g.mean(), "max": g.max(), "any": g.apply(lambda v: int((v > 0).sum())), "n": g.size()})


def facts(d: dict) -> dict:
    """Metindeki butun rakamlar tek yerde + metnin iddialarinin veriyle kontrolu."""
    A, W, I = d["acc"], d["row"], d["ins"]
    R, F, Rw, Fw, cfg, J = A["R"], A["F"], W["R"], W["F"], A["CFG"], I["J"]
    sp, tc, a = cfg["split"], cfg["target_counts"], cfg["association_settings"]
    f = {"cfg": cfg, "a": a, "acc": cfg["accidents"], "N_rows": sp["n_development"], "N_acc": sp["n_accidents_development"],
         "N_hold": sp["n_holdout_not_used"], "A_hold": sp["n_accidents_holdout_not_used"], "n_items": cfg["n_items"],
         "n_feats": len(cfg["features_used"]), "J": J}
    f["S_acc"], f["S_rows"] = tc[SER]["accidents"], tc[SER]["rows"]
    f["F_acc"], f["F_rows"] = tc[FAT]["accidents"], tc[FAT]["rows"]
    f["pS_acc"], f["pS_row"] = f["S_acc"] / f["N_acc"], f["S_rows"] / f["N_rows"]
    f["pF_acc"], f["pF_row"] = f["F_acc"] / f["N_acc"], f["F_rows"] / f["N_rows"]
    U = I["unit_by_vehicles"].set_index("vehicles")
    f["U"] = U
    multi = U.loc[["2", "3", "4+"]]
    f["multi_share_acc"], f["multi_share_rows"] = float(multi["share_of_accidents"].sum()), float(multi["share_of_rows"].sum())
    f["multi_rate_acc"] = float(multi["serious_accidents"].sum() / multi["accidents"].sum())

    # --- Kurallar: kaza sayimi (ana) ve satir sayimi (kiyas) ---
    def strong(df):
        return df[df["productive"] & (df["folds_found"] >= 4)]
    f["n_rules"], f["n_prod"], f["strong"] = len(R), int(R["productive"].sum()), strong(R)
    f["n_rules_row"], f["n_prod_row"], f["strong_row"] = len(Rw), int(Rw["productive"].sum()), strong(Rw)
    f["nv1_rules"] = int(R["antecedent"].map(lambda x: has(x, ONE_VEH)).sum())
    f["nv1_rules_row"] = int(Rw["antecedent"].map(lambda x: has(x, ONE_VEH)).sum())
    key = lambda s: frozenset(items_of(s))  # noqa: E731
    ka, kr = set(R["antecedent"].map(key)), set(Rw["antecedent"].map(key))
    f["common"], f["only_acc"], f["only_row"] = ka & kr, ka - kr, kr - ka
    f["only_row_names"] = [x for x in Rw["antecedent"] if key(x) in f["only_row"]]
    f["one"], f["one_row"] = find_rule(R, ONE_VEH), find_rule(Rw, ONE_VEH)
    f["dnl1"], f["dnl1_row"] = find_rule(R, DARK_NL, ONE_VEH), find_rule(Rw, DARK_NL, ONE_VEH)
    f["lit1"] = find_rule(R, DARK_LIT, ONE_VEH)
    f["sat1"], f["res1"] = find_rule(R, SAT, ONE_VEH), find_rule(R, RESID, ONE_VEH)
    f["top"] = R.iloc[0]
    f["nonprod"] = R[~R["productive"]]
    f["non_nv1"] = R[~R["antecedent"].map(lambda x: has(x, ONE_VEH))]
    f["lift_ratio"] = (R["row_lift"] / R["lift"])
    # --- Cross-fit ve permutasyon ---
    OV, OVw = A["OV"], W["OV"]
    f["cf"], f["cf_rl"] = ov_row(OV, "baseline", GROUPED, SER), ov_row(OV, "baseline", ROWLEVEL, SER)
    f["cfw"], f["cfw_rl"] = ov_row(OVw, "baseline", GROUPED, SER), ov_row(OVw, "baseline", ROWLEVEL, SER)
    f["cf_fat"], f["cf_fat_rl"] = ov_row(OV, "baseline", GROUPED, FAT), ov_row(OV, "baseline", ROWLEVEL, FAT)
    f["cfw_fat"] = ov_row(OVw, "baseline", GROUPED, FAT)
    f["cf_fat_scaled"] = ov_row(OV, "improvement_scaled", GROUPED, FAT)
    f["perm"], f["perm_row"] = perm_table(A["P"]), perm_table(W["P"])
    f["X"] = A["X"].set_index("setting")
    f["SS"], f["SF"] = A["S"][A["S"]["target"] == SER].set_index("variant"), A["S"][A["S"]["target"] == FAT].set_index("variant")
    SR = A["SR"][A["SR"]["target"] == SER]
    variants = list(f["SS"].index)
    f["n_variants"] = len(variants)
    f["theme_counts"] = {k: int(sum(SR[SR["variant"] == v]["antecedent"].map(lambda an: has(an, k)).any() for v in variants))
                         for k in [ONE_VEH, DARK_LIT, DARK_NL, NIGHT, U18, NO_JUNC, SAT, RESID]}
    shares = f["SS"]["cf_share_val_lift_gt1"].dropna()
    f["share_min"], f["share_max"] = float(shares.min()), float(shares.max())
    # Fatal: ana kural ve fold'larda cikan digerleri
    CR = A["CR"]
    cr = CR[(CR["scheme"] == GROUPED) & (CR["target"] == FAT)]
    is_main = cr["antecedent"].map(lambda an: key(an) == key(F.iloc[0]["antecedent"]))
    oth = cr[~is_main]
    f["fat_main_pairs"], f["fat_oth_pairs"], f["fat_oth_gt1"] = int(is_main.sum()), len(oth), int((oth["val_lift"] > 1).sum())
    f["fat_oth_rules"] = int(oth["antecedent"].nunique())
    f["imp_lift_S"], f["imp_lift_F"] = a["min_improvement"] / f["pS_acc"], a["min_improvement"] / f["pF_acc"]
    # --- Birim karsilastirmasi (secim birimi x olcum birimi) ---
    XM = I["unit_cross_measurement"].set_index(["selected_by", "measured_in"])
    f["XM"] = XM
    XP = I["unit_cross_measurement_pairs"]
    grp = XP.groupby(["selected_by", "has_single_vehicle"])
    f["XP"] = pd.DataFrame({"pairs": grp.size(),
                            "gt1_acc": grp["held_out_lift_accidents"].apply(lambda v: float((v > 1).mean())),
                            "gt1_rows": grp["held_out_lift_rows"].apply(lambda v: float((v > 1).mean())),
                            "med_acc": grp["held_out_lift_accidents"].median()})
    # --- Kesif ---
    f["sub"] = J["subgroups"]
    f["LB"] = J["light_by_vehicles"]
    lt = I["light_by_vehicles"].set_index(["vehicles", "light"])
    f["lt"] = lt
    f["risk"], f["prot"] = I["subgroups_risk"], I["subgroups_protective"]
    f["risk_rob"], f["prot_rob"] = f["risk"][f["risk"]["robust"]], f["prot"][f["prot"]["robust"]]
    rep = I["subgroups_replication"]
    f["rep"] = {k: rep[rep["direction"] == k] for k in ("risk", "protective")}
    f["mod"] = I["single_vehicle_modifiers"].set_index("subgroup_in_single_vehicle")
    f["lad"] = I["severity_ladder"].set_index("condition")
    f["strat"] = I["stratified_effects"].set_index("condition")
    f["ctx"] = I["context_by_vehicles"]
    f["inter"], f["inter_rep"] = I["interaction_scan"], I["interaction_scan_replication"]
    f["var"] = I["within_accident_variation"].set_index("column")
    f["dq"] = J["data_consistency"]
    f["fatal_cov"] = J["fatal_rule_coverage"]
    top5 = f["inter"].sort_values("p").head(5)
    is_lv = lambda x, y: ({x.split("=", 1)[0], y.split("=", 1)[0]} == {"Light_conditions", "Number_of_vehicles_involved"})  # noqa: E731
    f["inter_top5_lv"] = int(sum(is_lv(x, y) for x, y in zip(top5["item_a"], top5["item_b"])))
    f["inter_top5_other"] = [f"{x} × {y}" for x, y in zip(top5["item_a"], top5["item_b"]) if not is_lv(x, y)]
    # Isik x arac sayisi etkilesimi 164 ciftlik taramanin icinde: oradaki BH q'su (gun isigi x tek arac = ayni test)
    dl = f["inter"][(f["inter"]["item_a"].isin(["Light_conditions=Daylight", ONE_VEH]))
                    & (f["inter"]["item_b"].isin(["Light_conditions=Daylight", ONE_VEH]))]
    f["lv_q"], f["lv_p_scan"] = float(dl["q"].iloc[0]), float(dl["p"].iloc[0])
    ir = f["inter_rep"]
    f["rep_sig"] = ir[ir["training_q"] < 0.05]
    f["rep_sig_flipped"] = int((~f["rep_sig"]["same_direction"]).sum())
    f["prot_max_single"] = float(f["prot_rob"]["share_single_vehicle"].max())
    f["prot_no_nv"] = f["prot_rob"][~f["prot_rob"]["itemset"].map(lambda x: has(x, TWO_VEH) or has(x, ONE_VEH))]

    # ------------------------- Metnin iddialari -------------------------
    c = assert_claims
    c(U.loc["all", "serious_accidents"] == f["S_acc"] and U.loc["all", "serious_rows"] == f["S_rows"]
      and U.loc["all", "accidents"] == f["N_acc"] and U.loc["all", "rows"] == f["N_rows"],
      "unit table does not match the run's target counts")
    c(f["pS_acc"] > f["pS_row"], "'kaza sayiminda taban orani daha yuksek' outdated")
    c(U.loc["1", "rows_per_accident"] < U.loc["2", "rows_per_accident"] < U.loc["3", "rows_per_accident"], "rows per accident order")
    c(U.loc["1", "serious_rate_accidents"] > 2 * f["multi_rate_acc"], "'tek arac cok daha ciddi' outdated")
    c(f["multi_share_rows"] > f["multi_share_acc"], "multi-vehicle row share")
    for r_acc, r_row in ((f["one"], f["one_row"]), (f["dnl1"], f["dnl1_row"])):
        c(abs(r_acc["row_lift"] - r_row["lift"]) < 1e-3, "row lift in the accident run != lift in the row run")
        c(r_acc["lift"] < r_acc["row_lift"], "'satir lift'i sisiriyor' outdated")
    c(f["lift_ratio"].median() > 1, "median row/accident lift ratio")
    c(f["nv1_rules"] >= f["n_rules"] - 2 and f["nv1_rules_row"] < f["n_rules_row"] / 2, "single-vehicle share of rules")
    c(f["n_prod"] < f["n_prod_row"], "'kaza sayiminda daha az productive kural' outdated")
    c(f["cf"]["share_val_lift_gt1"] > f["cfw"]["share_val_lift_gt1"] + 0.1, "'kaza sayimi daha iyi tekrar' outdated")
    c(f["cf_rl"]["share_val_lift_gt1"] > f["cf"]["share_val_lift_gt1"], "leakage optimism claim outdated")
    for meas in ("accidents", "rows"):
        c(XM.loc[("accident", meas), "share_lift_gt1"] > XM.loc[("row", meas), "share_lift_gt1"] + 0.1,
          "'secim birimi fark yaratiyor' outdated")
    for sel in ("row", "accident"):
        c(abs(XM.loc[(sel, "accidents"), "share_lift_gt1"] - XM.loc[(sel, "rows"), "share_lift_gt1"]) < 0.05,
          "'olcum birimi fark yaratmiyor' outdated")
        c(f["XP"].loc[(sel, True), "gt1_acc"] == 1.0, "'tek arac iceren kurallarin hepsi tutuyor' outdated")
    c(f["XP"].loc[("accident", False), "gt1_acc"] < f["XP"].loc[("row", False), "gt1_acc"] < 0.6, "non-single-vehicle claim")
    c(f["perm"].loc["baseline", "any"] == 0 and f["perm_row"].loc["baseline", "any"] == 0, "permutation claim")
    c(len(F) == 1 and key(F.iloc[0]["antecedent"]) == {DARK_LIT, ONE_VEH}, "Fatal rule text outdated")
    c(f["fat_main_pairs"] == F.iloc[0]["folds_found"] and (cr[is_main]["val_lift"] > 1).all(), "Fatal main rule replication")
    c(f["fat_oth_pairs"] == 0 or f["fat_oth_gt1"] <= f["fat_oth_pairs"], "fatal others")
    c(f["cfw_fat"]["median_val_lift"] < 1 < f["cf_fat"]["median_val_lift"], "Fatal row vs accident claim outdated")
    c(f["top"]["folds_found"] <= 1 and f["dnl1"]["folds_found"] <= 2, "'en yuksek lift'li kurallar az tekrar' outdated")
    c(f["one"]["folds_found"] == 5 and f["lit1"]["folds_found"] == 5, "'5/5' claims")
    c(f["theme_counts"][ONE_VEH] == f["n_variants"], "'tek arac her ayarda' outdated")
    LB = f["LB"]
    c(LB["interaction_dark_x_single"]["p"] < 0.01 and LB["folds"]["interaction_gt1"] == 5, "light x vehicles interaction")
    c(LB["dark_vs_day_single"]["ci"][0] > 1 and LB["dark_vs_day_multi"]["ci"][0] < 1 < LB["dark_vs_day_multi"]["ci"][1],
      "dark OR single / multi claims")
    c(LB["interaction_no_lighting_x_single"]["p"] < 0.01, "no-lighting interaction")
    c(0.8 < LB["interaction_night_x_single"]["or_ratio"] < 1.25 and LB["interaction_night_x_single"]["p"] > 0.5, "'saat degil isik'")
    c(LB["dark_time_adjusted_all"]["p"] > 0.05 and LB["dark_time_adjusted_single"]["p"] < 0.05, "time-adjusted darkness")
    lad = f["lad"]
    c(lad.loc["Single vehicle", "p_value_serious"] < 1e-3 and lad.loc["Single vehicle", "p_value_fatal_given_serious"] > 0.5,
      "ladder: single vehicle")
    c(lad.loc["Dark, lights lit", "p_value_fatal_given_serious"] < 0.01 and lad.loc["Dark, lights lit", "p_value_serious"] > 0.05,
      "ladder: dark lit")
    st = f["strat"]
    c(st.loc["Driver under 18", "crude_p"] > 0.05 and st.loc["Driver under 18", "p_adjusted"] < 0.01
      and st.loc["Driver under 18", "folds_adjusted_or_gt1"] == 5, "under-18 confounding claim")
    c(st.loc["Lorry (11-40 q)", "or_adjusted_for_vehicles"] > 1 and st.loc["Lorry (11-40 q)", "folds_adjusted_or_gt1"] == 5
      and st.loc["Lorry (41-100 q)", "or_adjusted_for_vehicles"] < 1 and st.loc["Lorry (41-100 q)", "folds_adjusted_or_gt1"] == 0
      and st.loc["Any lorry", "p_adjusted"] > 0.05, "lorry claims")
    c(J["interaction_scan"]["q_lt_alpha"] == 0 and f["inter_top5_lv"] >= 2, "interaction scan claims")
    c(len(dl) == 1 and abs(f["lv_p_scan"] - LB["interaction_dark_x_single"]["p"]) < 1e-6 and f["lv_q"] >= 0.05,
      "'isik x arac etkilesimi BH sonrasi anlamli degil' outdated")
    c(f["sub"]["risk"]["inside_single_vehicle_robust"] >= f["sub"]["risk"]["robust"] - 2
      and f["sub"]["protective"]["inside_single_vehicle_full"] == 0, "subgroup single-vehicle claims")
    c(f["prot_max_single"] < 0.2 and len(f["prot_no_nv"]) >= 1, "'koruyucu gruplar neredeyse tamamen cok aracli' outdated")
    rk, pk = (f["sub"][k]["selection_aware_kept"] / f["sub"][k]["selection_aware_pairs"] for k in ("risk", "protective"))
    f["sel_share_risk"], f["sel_share_prot"] = rk, pk
    c(rk > pk + 0.1, "risk vs protective replication claim")
    mod = f["mod"]
    for lbl in ("Residential area + dark, lights lit", "Pedestrian collision + no junction", "Saturday", "Driver under 18"):
        c(mod.loc[lbl, "q"] < 0.05 and mod.loc[lbl, "same_items_in_multi_vehicle_rate"] < f["pS_acc"]
          and abs(mod.loc[lbl, "same_items_in_multi_vehicle_rate"] - mod.loc[lbl, "rest_of_multi_vehicle_rate"]) < 0.05
          and mod.loc[lbl, "serious_rate"] - mod.loc[lbl, "rest_of_single_vehicle_rate"] > 0.08, f"modifier {lbl}")
    var = f["var"]
    c(var.loc["severity_original", "ratio_to_random"] < 0.05 and var.loc["Types_of_Junction", "ratio_to_random"] < 0.1,
      "within-accident consistency claim")
    for col in ("Area_accident_occured", "Lanes_or_Medians", "Type_of_collision", "Road_surface_type"):
        c(var.loc[col, "ratio_to_random"] > 0.8, f"'{col} rastgele gibi' outdated")
    dq = f["dq"]
    c(dq["vwv_share_single_vehicle_rows"] > 0.5 and dq["age_missing_share_female"] > 0.5 > 0.15 > dq["age_missing_share_male"]
      and dq["cramers_v_age_experience"] < 0.1 and dq["age_missing_folds_or_lt1"] == 5, "data quality claims")
    return f


def assert_claims(ok, msg):
    if not ok:
        raise AssertionError(f"Text claim no longer matches the outputs: {msg}. Update the explainer text.")


# -----------------------------------------------------------------------------
# HTML
# -----------------------------------------------------------------------------
def build_html(d: dict, f: dict) -> str:
    A = d["acc"]
    R, F = A["R"], A["F"]
    a, acc, U, XM, XP = f["a"], f["acc"], f["U"], f["XM"], f["XP"]
    one, one_r, dnl1, lit1, top = f["one"], f["one_row"], f["dnl1"], f["lit1"], f["top"]
    g, grl, gw, gwrl = f["cf"], f["cf_rl"], f["cfw"], f["cfw_rl"]
    pb, pn, pr = f["perm"].loc["baseline"], f["perm"].loc["no_significance_filter"], f["perm"].loc["raw_p_no_bh"]
    pwb, pwn = f["perm_row"].loc["baseline"], f["perm_row"].loc["no_significance_filter"]
    xb, xr, xn = f["X"].loc["baseline rules"], f["X"].loc["raw_p_no_bh"], f["X"].loc["no_significance_filter"]
    SS, SF = f["SS"], f["SF"]
    LB, lt, lad, st, mod, var, dq, sub = f["LB"], f["lt"], f["lad"], f["strat"], f["mod"], f["var"], f["dq"], f["sub"]
    fr = F.iloc[0]
    fg, fgw = f["cf_fat"], f["cfw_fat"]
    figs_a = ROOT / "outputs" / ACC_RUN / "figures"
    figs_i = ROOT / "outputs" / INS_RUN / "figures"
    tcn = f["theme_counts"]
    xa_a, xa_r = XM.loc[("accident", "accidents")], XM.loc[("accident", "rows")]
    xr_a, xr_r = XM.loc[("row", "accidents")], XM.loc[("row", "rows")]
    sv = lambda veh, light: lt.loc[(veh, light)]  # noqa: E731
    s_day, s_lit, s_nl = sv("single vehicle", "Daylight"), sv("single vehicle", "Darkness - lights lit"), sv("single vehicle", "Darkness - no lighting")
    m_day, m_lit, m_nl = sv("2+ vehicles", "Daylight"), sv("2+ vehicles", "Darkness - lights lit"), sv("2+ vehicles", "Darkness - no lighting")
    ds, dm, it = LB["dark_vs_day_single"], LB["dark_vs_day_multi"], LB["interaction_dark_x_single"]
    u18, l11, l41, lany = (st.loc[k] for k in ("Driver under 18", "Lorry (11-40 q)", "Lorry (41-100 q)", "Any lorry"))
    l_one, l_lit, l_lit1 = lad.loc["Single vehicle"], lad.loc["Dark, lights lit"], lad.loc["Dark, lights lit + single vehicle"]
    H = []

    # --- Hero ---
    H.append(f"""
<header class="hero">
  <p class="eyebrow">DS 581 · Road Traffic Accident Severity · Birliktelik kuralları · kaza düzeyinde sayım (split v2)</p>
  <h1>Kazaları saydığımızda ne değişti, hangi birliktelikler gerçekten tutuyor?</h1>
  <p class="lead">İki iş: (1) birliktelik kurallarını <b>satır yerine kaza sayarak</b> yeniden kurduk ve iki sayımı
  metrik metrik karşılaştırdık; (2) development verisinde <b>daha ilginç birliktelikler</b> aradık. Tüm rakamlar
  <code>{ACC_RUN}</code>, <code>{ROW_RUN}</code> ve <code>{INS_RUN}</code> çıktılarından otomatik alındı.</p>
</header>

<div class="stats">
  <div class="stat"><div class="v">{f['n_rules']}</div><div class="l">Serious kuralı (kaza sayımı)</div></div>
  <div class="stat"><div class="v">{len(f['strong'])}</div><div class="l">güçlü kural (her koşulu katkılı + 5 tekrarın ≥4'ünde yeniden bulundu); satır sayımında {len(f['strong_row'])}</div></div>
  <div class="stat"><div class="v">{pct(g['share_val_lift_gt1'])}</div><div class="l">görülmemiş kazalarda da lift &gt; 1 (satır sayımıyla seçilen kurallarda {pct(xr_a['share_lift_gt1'])})</div></div>
  <div class="stat"><div class="v">{num(pb['mean'], 0)} / {num(pn['mean'], 1)}</div><div class="l">rastgele hedefte sahte kural: filtreli / filtresiz</div></div>
</div>

<div class="callout info">
  <h3>30 saniyelik özet</h3>
  <ul>
    <li><b>Birim artık kaza:</b> {n_(f['N_rows'])} satır = {n_(f['N_acc'])} kaza. Çok araçlı (çoğu hafif) kazalar satır
      sayımında 2–3 kez sayılıyordu; ciddi kaza oranı satırda {pct(f['pS_row'], 1)}, kazada {pct(f['pS_acc'], 1)}.
      Bu yüzden satır sayımı tek araçlı kuralların lift'ini şişiriyordu (tek araç: {num(one['row_lift'])} → {num(one['lift'])}).</li>
    <li><b>Kaza sayımıyla seçilen kurallar daha iyi tekrar ediyor:</b> görülmemiş kazalarda lift &gt; 1 oranı
      {pct(xa_a['share_lift_gt1'])}, satır sayımıyla seçilenlerde {pct(xr_a['share_lift_gt1'])}. İki kural kümesi aynı
      parçalarda hem kazada hem satırda ölçüldü: fark <i>seçimden</i> geliyor, ölçüm biriminden değil.</li>
    <li><b>Tek araçlı kaza her şeyin merkezinde:</b> {f['n_rules']} kuraldan {f['nv1_rules']} tanesi tek araç içeriyor. Çapraz tekrarda
      seçilen tek araçlı kuralların hepsi ({int(XP.loc[('accident', True), 'pairs'])} kural×parça) görülmemiş kazalarda
      lift &gt; 1 verdi; tek araç içermeyenlerin çoğu vermedi.</li>
    <li><b>İlginç bulgu 1 – karanlık tek araçlı kazada tehlikeli, çok araçlıda etkisi görülmüyor:</b> karanlıkta (gün ışığına
      göre) tek araçta OR {num(ds['or'])}, çok araçta {num(dm['or'])}; etkileşim OR {num(it['or_ratio'])} ({peq(it['p'])}),
      5 fold'un 5'inde aynı yönde. Aydınlatmasız karanlıkta ciddi oranı tek araçta {pct(s_nl['serious_rate'])}, çok araçta
      {pct(m_nl['serious_rate'])} (küçük gruplar). Bu bir keşif bulgusu: 164 çiftlik taramada BH sonrası q = {num(f['lv_q'], 2)}.</li>
    <li><b>İlginç bulgu 2 – şiddet basamağı:</b> tek araç bir kazanın <i>ciddi</i> olma olasılığını artırıyor (OR
      {num(l_one['or_serious'])}), ama ciddi bir kazanın <i>ölümlü</i> olma olasılığını artırmıyor (OR
      {num(l_one['or_fatal_given_serious'])}). Lambalı karanlıkta durum tersi: ciddi kazalar içinde ölümlü payı
      {pct(l_lit['p_fatal_given_serious_with'], 1)}, diğer ciddi kazalarda {pct(l_lit['p_fatal_given_serious_without'], 1)} (OR {num(l_lit['or_fatal_given_serious'])}).</li>
    <li><b>İlginç bulgu 3 – gizlenen etkiler:</b> 18 yaş altı sürücü tek başına anlamsız görünüyor (OR {num(u18['crude_or'])},
      {peq(u18['crude_p'])}); araç sayısına göre düzeltince OR {num(u18['or_adjusted_for_vehicles'])}, 5/5 fold. Kamyon
      türleri zıt yönde etkili ve "herhangi bir kamyon" diye birleştirince etki kayboluyor.</li>
    <li><b>Gizli sinerji yok:</b> {sub_pairs(f)} bağlam çiftinde çoklu test sonrası anlamlı etkileşim çıkmadı.</li>
    <li><b>Veri kalitesi:</b> aynı kazanın satırlarında kaza bölgesi, şerit ve çarpışma türü neredeyse rastgele
      değişiyor. Bu sütunlarla kurulan kurallar dikkatle okunmalı.</li>
  </ul>
</div>

<nav class="toc"><b>İçindekiler</b><ol>
  <li><a href="#neden">Neden kaza düzeyinde sayım?</a></li><li><a href="#olculer">Ölçüler kaza düzeyinde</a></li>
  <li><a href="#serious">Sonuç: ciddi kaza kuralları</a></li><li><a href="#karsilastirma">Satır sayımı vs kaza sayımı</a></li>
  <li><a href="#tekrar">Çapraz tekrar ve sızıntı</a></li><li><a href="#coklu">Sahte kural deneyi</a></li>
  <li><a href="#fatal">Ölümlü kazalar</a></li><li><a href="#duyarlilik">Parametre duyarlılığı</a></li>
  <li><a href="#ilginc">İlginç birliktelikler (keşif)</a></li><li><a href="#veri">Veri kalitesi bulguları</a></li>
  <li><a href="#sinir">Sınırlamalar ve sıradaki adım</a></li><li><a href="#sunum">Sunum akışı ve olası sorular</a></li>
  <li><a href="#dosyalar">Dosyalar ve çalıştırma</a></li>
</ol></nav>
""")

    # --- 1. Neden ---
    urows = []
    for k, lbl in (("1", "1 araç"), ("2", "2 araç"), ("3", "3 araç"), ("4+", "4+ araç"), ("all", "<b>Toplam</b>")):
        u = U.loc[k]
        urows.append([lbl, n_(u['accidents']), n_(u['rows']), num(u['rows_per_accident']), pct(u['share_of_accidents']),
                      pct(u['share_of_rows']), pct(u['serious_rate_accidents'], 1), pct(u['serious_rate_rows'], 1)])
    H.append(f"""
<h2 id="neden">1. Neden kaza düzeyinde sayım?</h2>
<p>Veri setinde bir satır bir kaza değil, kazaya karışan bir <b>sürücü / araç</b>. Split v2 bir kazanın bütün satırlarını
zaten aynı tarafa koyuyordu; ama kurallar hâlâ satır sayıyordu. Bunun iki sonucu var:</p>
{table(["Araç sayısı", "Kaza", "Satır", "Satır / kaza", "Kazaların payı", "Satırların payı", "Ciddi oranı (kaza)", "Ciddi oranı (satır)"],
       urows, num_cols=(1, 2, 3, 4, 5, 6, 7))}
<div class="grid2">
  <div class="card"><b>1. Taban oranı ve lift kayıyor</b><br>Çok araçlı kazaların payı kazalarda {pct(f['multi_share_acc'])},
    satırlarda {pct(f['multi_share_rows'])}; çoğu hafif (ciddi oranı {pct(f['multi_rate_acc'], 1)}). Satır sayımında
    bunlar birden fazla kez sayılıyor ve ciddi kaza oranını düşürüyor: kazada {pct(f['pS_acc'], 1)}, satırda {pct(f['pS_row'], 1)}.
    Tek araçlı kazalar neredeyse tek satır olduğu için oranları değişmiyor; bu yüzden onların lift'i satır sayımında
    büyük görünüyordu: tek araç {num(one['row_lift'])} → {num(one['lift'])}, en yüksek lift'li kural
    {num(dnl1['row_lift'])} → {num(dnl1['lift'])}. {f['n_rules']} kuralın hepsinde satır lift'i / kaza lift'i medyanı
    {num(f['lift_ratio'].median())}.</div>
  <div class="card"><b>2. Testler fazla emin oluyordu</b><br>Fisher testi her satırı bağımsız bir gözlem sayıyordu. Aynı
    kazanın 2–3 satırı neredeyse hep aynı şiddete sahip ({pct(acc['severity_agreement_same_accident_pairs'], 1)}); yani
    aynı kanıt 2–3 kez sayılıyordu. p-değerleri olduğundan küçük çıkıyor, zayıf kurallar da filtreden geçebiliyordu.
    Kaza sayımında her kaza bir kez sayılıyor.</div>
</div>
<div class="callout good"><b>Kaza düzeyinde tanım.</b> Her kaza bir "sepet".
<ul>
  <li>Bir kaza X'i içerir ⇔ kazanın <b>en az bir satırı</b> X'in bütün koşullarını taşır. Koşullar aynı sürücü / araç
    satırından gelmeli; farklı satırlardan birleştirilmez (örneğin "18 yaş altı + otomobil" için 18 yaş altı sürücü
    o otomobilde olmalı).</li>
  <li>Kaza ciddi ⇔ en az bir satırı ciddi (kazanın en kötü sonucu). Development setinde {n_(f['S_acc'])} ciddi kaza
    ({pct(f['pS_acc'], 1)}) ve {f['F_acc']} ölümlü kaza ({pct(f['pF_acc'], 2)}).</li>
  <li>N, support, confidence, lift, MMS eşikleri, n(X) ≥ {a['min_antecedent_count']} kaza filtresi, Fisher + BH, productive
    testi, çapraz tekrar ve sahte kural deneyi <b>hepsi kaza sayıyor</b>. Algoritma ve ayarlar aynı
    (<code>config.ASSOCIATION</code>); değişen sadece sayım birimi.</li>
  <li>Kontrol: kaza = satır olduğunda (her kaza tek satır) yeni kod eski kodla birebir aynı kuralları veriyor; satır modu
    commit'lenmiş satır sayımı çıktılarını (bütün CSV'ler, grafikler, rapor) birebir yeniden üretiyor; kaza sayıları pandas
    ile bağımsız olarak yeniden hesaplanıp karşılaştırıldı (13 otomatik kontrol).</li>
</ul></div>
<p class="why">Dikkat: çok araçlı bir kazada "kaza X'i içerir" demek "kazadaki sürücülerden <i>birinde</i> X var" demek;
o sürücü kazanın sorumlusu ya da yaralanan olmayabilir. Ayrıca çok sürücülü kazaların herhangi bir sürücü koşulunu
taşıma şansı daha yüksek (bölüm 4).</p>
""")

    # --- 2. Olculer ---
    H.append(f"""
<h2 id="olculer">2. Ölçüler kaza düzeyinde</h2>
<p>Örnek kural: <b>{esc(rule_tr_plain(dnl1['antecedent']))}</b>. Bu koşullar {n_(dnl1['count_X'])} kazada
({n_(dnl1['rows_X'])} satır) görülüyor; bunların {n_(dnl1['count_XT'])} tanesi ciddi.</p>
<div class="formula">support    = {n_(dnl1['count_XT'])} / {n_(f['N_acc'])} kaza = {pct(dnl1['support'], 2)}</div>
<div class="formula">confidence = {n_(dnl1['count_XT'])} / {n_(dnl1['count_X'])} = {pct(dnl1['confidence'], 1)}</div>
<div class="formula">lift       = {pct(dnl1['confidence'], 1)} / {pct(f['pS_acc'], 1)} = {num(dnl1['lift'])}</div>
<p>Satır sayımıyla aynı kural: {n_(dnl1['rows_XT'])} / {n_(dnl1['rows_X'])} satır = {pct(dnl1['row_confidence'], 1)},
taban oranı {pct(f['pS_row'], 1)} → lift {num(dnl1['row_lift'])}. Kural aynı, ama satır sayımında hem pay biraz değişiyor
hem de payda (taban oranı) küçülüyor.</p>
""")

    # --- 3. Serious ---
    rows = []
    for i, r in enumerate(R.itertuples(index=False), 1):
        strong = r.productive and r.folds_found >= 4
        badge = ("<span class='badge b-good'>güçlü</span>" if strong else
                 "<span class='badge b-warn'>koşul fazlası</span>" if not r.productive else
                 "<span class='badge b-muted'>az tekrar</span>")
        rows.append([str(i), rule_tr(r.antecedent), f"{n_(r.count_X)} ({n_(r.rows_X)})", pct(r.confidence, 1), num(r.lift),
                     num(r.row_lift), f"{int(r.folds_found)}/5", rng(r.heldout_lift_min, r.heldout_lift_max), badge])
    non_nv1 = "; ".join(esc(rule_tr_plain(x)) for x in f["non_nv1"]["antecedent"])
    H.append(f"""
<h2 id="serious">3. Sonuç: ciddi kaza kuralları (kaza sayımı)</h2>
<p>{f['n_rules']} kural bulundu; productive olan {f['n_prod']}, hem productive hem en az 4/5 tekrarda yeniden bulunan
{len(f['strong'])} (<span class="badge b-good">güçlü</span>). Genel ciddi kaza oranı (kaza) {pct(f['pS_acc'], 1)}.</p>
{table(["#", "Koşullar (X)", "Kaza (satır)", "Ciddi oranı", "Lift", "Satır lift'i", "Tekrar", "Görülmemiş kazada lift", "Değerlendirme"],
       rows, num_cols=(2, 3, 4, 5, 6, 7))}
<p class="why">"Satır lift'i" = aynı kuralın eski yöntemle (satır sayarak) lift'i, sadece kıyas için.
<span class="badge b-warn">koşul fazlası</span> = en az bir koşul anlamlı katkı yapmıyor ·
<span class="badge b-muted">az tekrar</span> = productive ama en fazla 3/5 tekrarda bulundu.</p>
<figure><div class="frame">{img(figs_a / 'top_rules_target_Serious.png', 'En yüksek lift değerli kurallar')}</div>
<figcaption>En yüksek lift'li kurallar (kaza sayımı). Kesikli çizgi lift = 1.</figcaption></figure>
<h3>Ne söylüyor?</h3>
<div class="card"><ul>
  <li><b>Tek araçlı kaza neredeyse her kuralda:</b> {f['n_rules']} kuraldan {f['nv1_rules']} tanesi tek araç içeriyor (satır
    sayımında {f['n_rules_row']} kuraldan {f['nv1_rules_row']} tanesi). Tek başına lift {num(one['lift'])}, {n_(one['count_X'])} kaza, 5/5 tekrar,
    {f['n_variants']} duyarlılık ayarının hepsinde listede. Tek araç içermeyen kural: {non_nv1}.</li>
  <li><b>Tek araçlı kazayı daha da riskli yapan koşullar (güçlü):</b> lambalı karanlık (lift {num(lit1['lift'])},
    {int(lit1['folds_found'])}/5), cumartesi ({num(f['sat1']['lift'])}, {int(f['sat1']['folds_found'])}/5), yerleşim alanı
    ({num(f['res1']['lift'])}, {int(f['res1']['folds_found'])}/5), akşam saatleri.</li>
  <li><b>En yüksek lift'ler küçük gruplarda:</b> "{esc(rule_tr_plain(top['antecedent']))}" lift {num(top['lift'])} ama
    {n_(top['count_X'])} kaza ve {int(top['folds_found'])}/5 tekrar; "{esc(rule_tr_plain(dnl1['antecedent']))}" lift
    {num(dnl1['lift'])}, {n_(dnl1['count_X'])} kaza, {int(dnl1['folds_found'])}/5. Yön güçlü (bölüm 9.2), ama bu kadar küçük
    gruplar 4 parçalık eğitimde çoğu zaman eşiğin altında kalıyor.</li>
  <li><b>Satır sayımındaki bazı kurallar artık yok:</b> tek başına "18 yaş altı", "gece 00–06", "aydınlatmasız karanlık"
    gibi tek araç içermeyen kurallar. Bölüm 4 ve 9 nedenini gösteriyor: bu etkiler ya araç sayısına bağlı (karanlık
    sadece tek araçta etkili) ya da kaza düzeyinde anlamlı değil (18 yaş altı tek başına: OR {num(u18['crude_or'])},
    {peq(u18['crude_p'])}).</li>
</ul></div>
""")

    # --- 4. Karsilastirma ---
    cmp_rows = [
        ["Sayılan birim (N)", f"{n_(f['N_rows'])} satır", f"{n_(f['N_acc'])} kaza"],
        ["Ciddi kaza taban oranı", pct(f['pS_row'], 1), pct(f['pS_acc'], 1)],
        ["Ölümlü kaza taban oranı", pct(f['pF_row'], 2), pct(f['pF_acc'], 2)],
        ["Serious kuralı", str(f['n_rules_row']), str(f['n_rules'])],
        ["… productive", str(f['n_prod_row']), str(f['n_prod'])],
        ["… güçlü (productive + ≥4/5 tekrar)", str(len(f['strong_row'])), str(len(f['strong']))],
        ["… tek araç içeren", str(f['nv1_rules_row']), str(f['nv1_rules'])],
        ["Görülmemiş parçada lift &gt; 1 (kaza bazlı fold'lar, kendi biriminde ölçüldü)", pct(gw['share_val_lift_gt1']), pct(g['share_val_lift_gt1'])],
        ["Görülmemiş kazalarda p &lt; 0,05", pct(gw['share_val_raw_p05']), pct(g['share_val_raw_p05'])],
        ["Medyan lift (bulunan → görülmemiş, kendi biriminde)", f"{num(gw['median_disc_lift'])} → {num(gw['median_val_lift'])}",
         f"{num(g['median_disc_lift'])} → {num(g['median_val_lift'])}"],
        ["Kazaları bölen satır bazlı fold'larda lift &gt; 1 (sızıntılı kıyas)", pct(gwrl['share_val_lift_gt1']), pct(grl['share_val_lift_gt1'])],
        ["Sahte kural deneyi: bizim ayar (ortalama)", num(pwb['mean'], 1), num(pb['mean'], 1)],
        ["Sahte kural deneyi: filtresiz (ortalama)", num(pwn['mean'], 1), num(pn['mean'], 1)],
        ["Fatal kuralı / görülmemiş kazada medyan lift", f"{len(d['row']['F'])} / {num(fgw['median_val_lift'])}",
         f"{len(F)} / {num(fg['median_val_lift'])}"],
    ]
    xm_rows = [["Satır sayımıyla seçilen", str(int(xr_a['rule_fold_pairs'])), pct(xr_a['share_with_single_vehicle']),
                pct(xr_a['share_lift_gt1']), pct(xr_r['share_lift_gt1']), num(xr_a['median_held_out_lift']), num(xr_r['median_held_out_lift'])],
               ["Kaza sayımıyla seçilen", str(int(xa_a['rule_fold_pairs'])), pct(xa_a['share_with_single_vehicle']),
                pct(xa_a['share_lift_gt1']), pct(xa_r['share_lift_gt1']), num(xa_a['median_held_out_lift']), num(xa_r['median_held_out_lift'])]]
    xp = XP
    nv_rows = [["Satır sayımıyla seçilen", f"{int(xp.loc[('row', True), 'pairs'])}: {pct(xp.loc[('row', True), 'gt1_acc'])}",
                f"{int(xp.loc[('row', False), 'pairs'])}: {pct(xp.loc[('row', False), 'gt1_acc'])}"],
               ["Kaza sayımıyla seçilen", f"{int(xp.loc[('accident', True), 'pairs'])}: {pct(xp.loc[('accident', True), 'gt1_acc'])}",
                f"{int(xp.loc[('accident', False), 'pairs'])}: {pct(xp.loc[('accident', False), 'gt1_acc'])}"]]
    H.append(f"""
<h2 id="karsilastirma">4. Satır sayımı vs kaza sayımı: metrik karşılaştırması</h2>
<p>Aynı development verisi, aynı split, aynı algoritma ve ayarlar; tek fark sayım birimi. Satır sayımı sonuçları
(<code>{ROW_RUN}</code>) saklanıyor, burada sadece kıyas için.</p>
{table(["Ölçü", "Satır sayımı", "Kaza sayımı"], cmp_rows, num_cols=(1, 2))}
<p>İki kural kümesi çok farklı: sadece {len(f['common'])} kural ortak; {len(f['only_row'])} kural sadece satır
sayımında, {len(f['only_acc'])} kural sadece kaza sayımında var. Kaza sayımında productive kural daha az
({f['n_prod']} vs {f['n_prod_row']}): her koşulun katkısı artık kaza sayısıyla test ediliyor, yani daha az birimle ve daha
katı. Güçlü kural sayısı aynı kaldı ({len(f['strong'])}), ama içerikleri farklı.</p>

<h3>Fark nereden geliyor? Seçim mi, ölçüm mü?</h3>
<p>Görülmemiş kazalardaki oranlar farklı birimlerle ölçüldüğü için doğrudan kıyaslanamaz gibi görünebilir. Bu yüzden iki
yöntemin çapraz tekrarda seçtiği kuralları <b>aynı görülmemiş parçalarda iki birimle de</b> ölçtük:</p>
{table(["Kurallar", "Kural×parça", "Tek araç içeren", "Lift &gt; 1 (kazada ölçüldü)", "Lift &gt; 1 (satırda ölçüldü)",
        "Medyan lift (kaza)", "Medyan lift (satır)"], xm_rows, num_cols=(1, 2, 3, 4, 5, 6))}
<div class="callout good"><b>Sonuç:</b> ölçüm birimi neredeyse fark etmiyor; fark kuralların <b>hangi sayımla seçildiğinden</b>
geliyor. Kaza sayımıyla seçilen kurallar görülmemiş kazalarda {pct(xa_a['share_lift_gt1'])} tutuyor, satır sayımıyla
seçilenler {pct(xr_a['share_lift_gt1'])}.</div>
<p>Kural×parçaları tek araç içerip içermemesine göre ayırınca (görülmemiş kazalarda lift &gt; 1):</p>
{table(["Kurallar", "Tek araç içeren: sayı: oran", "Tek araç içermeyen: sayı: oran"], nv_rows)}
<div class="card"><ul>
  <li>Tek araç içeren kurallar iki yöntemde de <b>her seferinde</b> tutuyor. Kaza sayımının üstünlüğü büyük ölçüde bu tür
    kuralları seçmesinden geliyor ({pct(xa_a['share_with_single_vehicle'])} vs {pct(xr_a['share_with_single_vehicle'])}).</li>
  <li>Tek araç içermeyen kurallar iki yöntemde de zayıf, kaza sayımında daha da zayıf. Nedeni "en az bir satır" tanımı:
    çok sürücülü bir kazanın herhangi bir sürücü koşulunu taşıma şansı daha yüksek, ve çok araçlı kazalar genelde hafif.
    Bu tür kurallarda araç sayısı karıştırıcı (bölüm 9.5).</li>
  <li>Satır sayımının seçtiği tek araç içermeyen kuralların bir kısmı kaza düzeyinde anlamlı değil; örneğin tek başına
    18 yaş altı sürücü (OR {num(u18['crude_or'])}, {peq(u18['crude_p'])}). Satır testleri aynı kazanın satırlarını bağımsız
    saydığı için bu kurallarda fazla emindi.</li>
</ul></div>
""")

    # --- 5. Tekrar ---
    H.append(f"""
<h2 id="tekrar">5. Çapraz tekrar ve sızıntı (kaza sayımı)</h2>
<p>Development seti split v2'nin 5 parçasına (outer fold) bölünmüş; kurallar 4 parçada aranıp 5. parçada ölçüldü. Bir
kazanın bütün satırları tek parçada.</p>
<div class="stats">
  <div class="stat"><div class="v">{pct(g['share_val_lift_gt1'])}</div><div class="l">görülmemiş parçada da lift &gt; 1 ({int(g['rule_fold_pairs'])} kural×parça)</div></div>
  <div class="stat"><div class="v">{num(g['median_disc_lift'])} → {num(g['median_val_lift'])}</div><div class="l">medyan lift: bulunduğu veri → görülmemiş veri</div></div>
  <div class="stat"><div class="v">{pct(g['share_val_raw_p05'])}</div><div class="l">görülmemiş parçada tek başına anlamlı (p &lt; 0,05)</div></div>
</div>
<p>Her görülmemiş parçada ~{n_(g['validation_target_accidents_per_fold'])} ciddi kaza var; küçük kurallar orada tek başına anlamlı
çıkamıyor. Bu yüzden "lift &gt; 1" yön kontrolü, "p &lt; 0,05" katı kontrol olarak okunmalı.</p>
{table(["Fold türü", "Kural×parça", "Lift &gt; 1", "p &lt; 0,05", "Medyan lift (bulunan → görülmemiş)"], [
        ["<b>Kaza bazlı (asıl sonuç)</b>", str(int(g['rule_fold_pairs'])), pct(g['share_val_lift_gt1']), pct(g['share_val_raw_p05']),
         f"{num(g['median_disc_lift'])} → {num(g['median_val_lift'])}"],
        ["Satır bazlı (sadece kıyas)", str(int(grl['rule_fold_pairs'])), pct(grl['share_val_lift_gt1']), pct(grl['share_val_raw_p05']),
         f"{num(grl['median_disc_lift'])} → {num(grl['median_val_lift'])}"],
    ], num_cols=(1, 2, 3, 4))}
<div class="callout warm">Kazaları gözetmeyen fold'larda {n_(acc['accidents_spanning_row_level_folds'])} kaza birden fazla
parçaya bölünüyor; test parçası kuralı bulan tarafın "kopyasını" görüyor. Kaza sayımında da sızıntı sonuçları
{num((grl['share_val_lift_gt1'] - g['share_val_lift_gt1']) * 100, 0)} puan iyimser gösterirdi.</div>
<figure><div class="frame">{img(figs_a / 'crossfit_lift.png', 'Bulunan ve görülmemiş veride lift')}</div>
<figcaption>Her nokta bir kural×parça (kaza sayımı).</figcaption></figure>
""")

    # --- 6. Coklu test ---
    H.append(f"""
<h2 id="coklu">6. Sahte kural deneyi (kaza düzeyinde karıştırma)</h2>
<p>"Ciddi" etiketi <b>kazalar arasında</b> rastgele karıştırıldı ({int(pb['n'])} kez; bir kazanın bütün satırları aynı
karışık etiketi alıyor, ciddi kaza sayısı sabit). Artık hiçbir koşul gerçekten ciddi kazayla ilişkili değil.</p>
{table(["Ayar", "Gerçek veride kural", "Karışık hedefte ortalama", "En çok", "En az 1 sahte kural çıkan deneme"], [
        ["Bizim ayar (Fisher + BH)", str(int(SS.loc['baseline', 'dev_rules'])), num(pb['mean'], 1), str(int(pb['max'])), f"{int(pb['any'])}/{int(pb['n'])}"],
        ["Fisher, düzeltmesiz", str(int(SS.loc['raw_p_no_bh', 'dev_rules'])), num(pr['mean'], 1), str(int(pr['max'])), f"{int(pr['any'])}/{int(pr['n'])}"],
        ["Hiç anlamlılık testi yok", str(int(SS.loc['no_significance_filter', 'dev_rules'])), num(pn['mean'], 1), str(int(pn['max'])), f"{int(pn['any'])}/{int(pn['n'])}"],
    ], num_cols=(1, 2, 3, 4))}
<div class="callout good">Bizim ayar {int(pb['n'])} denemenin hiçbirinde sahte kural bulmadı. Filtresiz yöntem rastgele
veride ortalama {num(pn['mean'], 1)} kural buluyor: gerçek veride bulduğundan ({int(SS.loc['no_significance_filter', 'dev_rules'])})
bile fazla. Gevşek ayarların <i>fazladan</i> bulduğu kurallarda görülmemiş kazalarda lift &gt; 1 oranı düzeltmesizde
{pct(xr['share_val_lift_gt1'])}, filtresizde {pct(xn['share_val_lift_gt1'])} (bizim kurallarda {pct(xb['share_val_lift_gt1'])}).</div>
<p class="why">Kaza sayımında filtresiz yöntemin sahte kural sayısı satır sayımındakinden ({num(pwn['mean'], 1)}) çok daha
yüksek. Olası neden: birim (kaza) sayısı daha az olduğu için küçük grupların oranları daha oynak ve şans eseri yüksek
lift daha kolay çıkıyor. Anlamlılık filtresi kaza düzeyinde daha da önemli.</p>
""")

    # --- 7. Fatal ---
    fs = SF.loc["improvement_scaled"]
    fsg = f["cf_fat_scaled"]
    H.append(f"""
<h2 id="fatal">7. Ölümlü (Fatal) kazalar</h2>
<p>Development setinde {f['F_acc']} ölümlü kaza ({n_(f['F_rows'])} satır). Bulunan tek kural:</p>
{table(["Koşullar", "Kaza (satır)", "Ölümlü oranı", "Lift", "Satır lift'i", "Tekrar", "Görülmemiş kazada lift"], [[
        rule_tr(fr['antecedent']), f"{n_(fr['count_X'])} ({n_(fr['rows_X'])})", pct(fr['confidence'], 1), num(fr['lift']),
        num(fr['row_lift']), f"{int(fr['folds_found'])}/5", rng(fr['heldout_lift_min'], fr['heldout_lift_max'])]],
       num_cols=(1, 2, 3, 4, 5, 6))}
<p>Kural {int(fr['folds_found'])}/5 tekrarda bulundu ve bulunduğu her parçada görülmemiş kazalarda da lift &gt; 1. Bu kural
{f['F_acc']} ölümlü kazadan {f['fatal_cov']['fatal_accidents_covered']} tanesini kapsıyor.
Satır sayımında fold'larda çıkan Fatal kuralları görülmemiş parçalarda tutmuyordu (satırda ölçülen medyan lift
{num(fgw['median_val_lift'])}); kaza sayımında {int(fg['rule_fold_pairs'])} kural×parçanın medyan lift'i
{num(fg['median_val_lift'])} (kazada ölçüldü). Bunların {f['fat_main_pairs']} tanesi bu kural; kalan {f['fat_oth_pairs']}
kural×parçanın {f['fat_oth_gt1']} tanesinde lift &gt; 1.</p>
<div class="callout warn">Neden tek kural? improvement filtresi mutlak bir fark ({num(a['min_improvement'])}): Serious için
{num(f['imp_lift_S'])} lift birimi, taban oranı {pct(f['pF_acc'], 2)} olan Fatal için {num(f['imp_lift_F'])} lift birimi.
Filtre Fatal'ın oranına göre ölçeklenince {int(fs['dev_rules'])} kural çıkıyor. Görülmemiş kazalarda lift &gt; 1 oranı
{pct(fsg['share_val_lift_gt1'])}, ama tek başına anlamlı olanların oranı sadece {pct(fsg['share_val_raw_p05'])}: her parçada
~{n_(fsg['validation_target_accidents_per_fold'])} ölümlü kaza var, tek tek güvenilir kural çıkarmak için çok az.</div>
<p>Ölümlü kazalar için daha bilgilendirici bakış, bölüm 9.4'teki <b>şiddet basamağı</b>.</p>
""")

    # --- 8. Duyarlilik ---
    def sc_(v):
        return int(SS.loc[v, "dev_rules"])
    H.append(f"""
<h2 id="duyarlilik">8. Parametre duyarlılığı ({f['n_variants']} ayar, kaza sayımı)</h2>
<div class="card"><ul>
  <li>Kural sayısı ayarlara bağlı: MMS beta 0,05 → {sc_('mis_beta_0.05')}, 0,1 (bizim) → {sc_('baseline')}, 0,2 → {sc_('mis_beta_0.2')};
    tek eşik %1 → {sc_('single_minsup_0.01')}; en fazla 2 koşul → {sc_('max_len_2')}, 4 koşul → {sc_('max_len_4')}.</li>
  <li>Görülmemiş kazalarda lift &gt; 1 oranı ayarlar arasında {pct(f['share_min'])}–{pct(f['share_max'])}. En düşük değerler
    anlamlılık filtresi kapatılınca ya da beta 0,2 ile çok az kural kalınca çıkıyor.</li>
  <li>Temalar {f['n_variants']} ayarın kaçında listede: tek araç {tcn[ONE_VEH]}, lambalı karanlık {tcn[DARK_LIT]},
    aydınlatmasız karanlık {tcn[DARK_NL]}, cumartesi {tcn[SAT]}, yerleşim alanı {tcn[RESID]}, gece {tcn[NIGHT]},
    kavşak yok {tcn[NO_JUNC]}, 18 yaş altı {tcn[U18]}.</li>
  <li>Ayarlar (config.ASSOCIATION) satır sayımı için seçilmişti; kaza sayımında değiştirilmedi. Örneğin "n(X) ≥
    {a['min_antecedent_count']}" artık {a['min_antecedent_count']} kaza demek.</li>
</ul></div>
<figure><div class="frame">{img(figs_a / 'sensitivity_target_Serious.png', 'Serious için parametre duyarlılığı')}</div>
<figcaption>Sol: development setinde kural sayısı. Orta ve sağ: görülmemiş kazalarda tutma oranları.</figcaption></figure>
""")

    # --- 9. Ilginc birliktelikler ---
    def sub_rows(tab):
        out = []
        for r in tab.itertuples(index=False):
            out.append([rule_tr(r.itemset), n_(r.n), pct(r.rate, 1), num(r.lift), f"{int(r.selected_in_training_runs)}/5",
                        f"{int(r.confirmed_on_held_out)}/5"])
        return out
    rep_r, rep_p = f["rep"]["risk"], f["rep"]["protective"]
    rob_non_nv1 = [x for x in f["risk_rob"]["itemset"] if not has(x, ONE_VEH)]
    mod_rows = []
    for lbl, tr in (("Residential area", "Yerleşim alanı"), ("Residential area + dark, lights lit", "Yerleşim alanı + lambalı karanlık"),
                    ("Saturday", "Cumartesi"), ("Pedestrian collision", "Yaya çarpması"),
                    ("Pedestrian collision + no junction", "Yaya çarpması + kavşak yok"), ("Dark, lights lit", "Lambalı karanlık"),
                    ("Dark, no lighting", "Aydınlatmasız karanlık"), ("Night (00-06)", "Gece 00–06"), ("Driver under 18", "Sürücü 18 yaş altı")):
        m = mod.loc[lbl]
        mod_rows.append([tr, n_(m['accidents']), pct(m['serious_rate'], 1), pct(m['rest_of_single_vehicle_rate'], 1),
                         num(m['or_vs_rest_of_single']), pv(m['q']), f"{int(m['folds_higher_than_rest'])}/5",
                         f"{pct(m['same_items_in_multi_vehicle_rate'], 1)} ({n_(m['same_items_in_multi_vehicle_accidents'])})",
                         pct(m['rest_of_multi_vehicle_rate'], 1)])
    lad_rows = []
    for lbl, tr in (("Single vehicle", "Tek araç"), ("Dark, lights lit", "Lambalı karanlık"), ("Dark, no lighting", "Aydınlatmasız karanlık"),
                    ("Dark, lights lit + single vehicle", "Lambalı karanlık + tek araç"), ("Driver under 18", "Sürücü 18 yaş altı")):
        x = lad.loc[lbl]
        lad_rows.append([tr, n_(x['accidents']), f"{pct(x['p_serious_with'], 1)} vs {pct(x['p_serious_without'], 1)}",
                         f"{num(x['or_serious'])} ({peq(x['p_value_serious'])}, {int(x['folds_or_serious_gt1'])}/5)",
                         f"{int(x['fatal_with'])}/{int(x['serious_accidents_with'])}",
                         f"{pct(x['p_fatal_given_serious_with'], 1)} vs {pct(x['p_fatal_given_serious_without'], 1)}",
                         f"{num(x['or_fatal_given_serious'])} ({peq(x['p_value_fatal_given_serious'])}, {int(x['folds_or_fatal_given_serious_gt1'])}/5)"])
    st_rows = []
    for lbl, tr in (("Driver under 18", "Sürücü 18 yaş altı"), ("Lorry (11-40 q)", "Kamyon 11–40 q"), ("Lorry (41-100 q)", "Kamyon 41–100 q"),
                    ("Long lorry", "Uzun kamyon"), ("Any lorry", "Herhangi bir kamyon")):
        x = st.loc[lbl]
        st_rows.append([tr, n_(x['accidents']), pct(x['share_single_vehicle']), f"{num(x['crude_or'])} ({peq(x['crude_p'])})",
                        f"{num(x['or_adjusted_for_vehicles'])} ({peq(x['p_adjusted'])})", f"{int(x['folds_adjusted_or_gt1'])}/5"])
    lrows = []
    for veh, vtr in (("single vehicle", "Tek araç"), ("2+ vehicles", "2+ araç")):
        cells = [vtr]
        for light in ("Daylight", "Darkness - lights lit", "Darkness - no lighting"):
            x = lt.loc[(veh, light)]
            cells.append(f"{pct(x['serious_rate'])} <span class='raw'>{int(x['serious'])}/{int(x['accidents'])} kaza</span>")
        lrows.append(cells)
    inter = f["inter"].sort_values("p").head(5)
    irows = [[f"{esc(rule_tr_plain(r.item_a))} × {esc(rule_tr_plain(r.item_b))}", n_(r.acc_ab), num(r.or_interaction), pv(r.p), num(r.q, 2)]
             for r in inter.itertuples(index=False)]
    ir = f["inter_rep"]
    H.append(f"""
<h2 id="ilginc">9. İlginç birliktelikler (keşif, kaza düzeyinde)</h2>
<div class="callout warn"><b>Bu bölüm keşif amaçlı.</b> Bazı sorular (9.2–9.5) development verisine baktıktan sonra
soruldu. Bu yüzden 5 fold'da aynı yönde çıkması bir <b>istikrar kontrolü</b>, bağımsız bir doğrulama değil. Bağımsız
doğrulama ancak holdout'ta, bütün kararlar dondurulduktan sonra bir kez yapılabilir. Sadece 9.1 ve 9.6'da seçim
4 parçada yapılıp 5. parçada ölçüldü (seçime duyarlı tekrar).</div>

<h3>9.1 Sistematik tarama: hangi alt gruplar gerçekten farklı?</h3>
<p>1–3 koşullu, en az {f['J']['settings']['min_accidents']} kazalı bütün kombinasyonlar ({n_(sub['family_size'])} alt grup) iki
yönde tarandı: ciddi kaza oranı yüksek (risk, lift ≥ {num(f['J']['settings']['risk_lift'], 1)}) ve düşük (koruyucu, lift ≤
{num(f['J']['settings']['protective_lift'], 1)}); tek yönlü Fisher + BH, her koşul katkılı (productive). Sonra her parça için
seçim diğer 4 parçada yapıldı ve o parçada ölçüldü. <b>Sağlam</b> = 5 parçanın en az 4'ünde, o parçayı görmeden seçildi
ve o parçada aynı yönde kaldı.</p>
{table(["Yön", "Tam veride seçilen", "Sağlam", "Sağlamların tek araç içereni", "Seçime duyarlı tekrar: yönü koruyan"], [
        ["Risk (ciddi oranı yüksek)", str(sub['risk']['selected_full']), str(sub['risk']['robust']), str(sub['risk']['inside_single_vehicle_robust']),
         f"{sub['risk']['selection_aware_kept']}/{sub['risk']['selection_aware_pairs']} ({pct(f['sel_share_risk'])})"],
        ["Koruyucu (ciddi oranı düşük)", str(sub['protective']['selected_full']), str(sub['protective']['robust']),
         str(sub['protective']['inside_single_vehicle_robust']),
         f"{sub['protective']['selection_aware_kept']}/{sub['protective']['selection_aware_pairs']} ({pct(f['sel_share_prot'])})"],
    ], num_cols=(1, 2, 3))}
<p>Risk grupları görülmemiş parçalarda büyük ölçüde tutuyor (birleşik lift parça başına
{num(rep_r['pooled_held_out_lift'].min())}–{num(rep_r['pooled_held_out_lift'].max())}); koruyucu gruplar zayıf
({num(rep_p['pooled_held_out_lift'].min())}–{num(rep_p['pooled_held_out_lift'].max())}, 1'e yakın).</p>
<details open><summary>Sağlam risk grupları ({len(f['risk_rob'])})</summary>
{table(["Koşullar", "Kaza", "Ciddi oranı", "Lift", "Eğitimde seçildi", "Görülmemiş parçada doğrulandı"], sub_rows(f['risk_rob']), num_cols=(1, 2, 3, 4, 5))}
<p class="why">{len(f['risk_rob'])} gruptan {len(f['risk_rob']) - len(rob_non_nv1)} tanesi tek araç içeriyor. İçermeyenler:
{'; '.join(esc(rule_tr_plain(x)) for x in rob_non_nv1) or 'yok'}. Bunların açık bir yorumu yok; şans olabilirler.</p></details>
<details><summary>Sağlam koruyucu gruplar ({len(f['prot_rob'])})</summary>
{table(["Koşullar", "Kaza", "Ciddi oranı", "Lift", "Eğitimde seçildi", "Görülmemiş parçada doğrulandı"], sub_rows(f['prot_rob']), num_cols=(1, 2, 3, 4, 5))}
<p class="why">Hepsi çok araçlı çarpışma bağlamı (iki araç, araç–araç çarpışması, kavşak): her grupta tek araçlı kaza payı
en fazla {pct(f['prot_max_single'])}. Araç sayısı koşulu içermeyen grup ({'; '.join(esc(rule_tr_plain(x)) for x in f['prot_no_nv']['itemset'])})
da çoğunlukla çok araçlı kazalardan oluşuyor; "araç–araç çarpışması" tek başına çok araçlı demek değil (bölüm 10).
Tek araçlı hiçbir grup koruyucu çıkmadı.</p></details>

<h3>9.2 Karanlık tek araçlı kazalarda tehlikeli, çok araçlıda etkisi görülmüyor</h3>
{table(["", "Gün ışığı", "Lambalı karanlık", "Aydınlatmasız karanlık"], lrows)}
<div class="grid2">
  <div class="card"><b>Tek araçlı kazalarda</b> karanlık (gün ışığına göre) OR {num(ds['or'])}
    (%95 GA {num(ds['ci'][0])}–{num(ds['ci'][1])}, {peq(ds['p'])}).</div>
  <div class="card"><b>Çok araçlı kazalarda</b> OR {num(dm['or'])} (%95 GA {num(dm['ci'][0])}–{num(dm['ci'][1])},
    {peq(dm['p'])}): etki görülmüyor (aralık hem küçük bir azalışı hem küçük bir artışı kapsıyor).</div>
</div>
<ul>
  <li>Etkileşim (iki OR'un oranı) {num(it['or_ratio'])}, {peq(it['p'])}; aynı yönde olan parça: {LB['folds']['interaction_gt1']}/5. Aydınlatmasız karanlıkta fark daha da büyük (oran {num(LB['interaction_no_lighting_x_single']['or_ratio'], 1)},
    {peq(LB['interaction_no_lighting_x_single']['p'])}), ama {int(s_nl['accidents'])} ve {int(m_nl['accidents'])} kazaya dayanıyor.</li>
  <li><b>Çoklu test:</b> bu soru development verisine bakıldıktan sonra soruldu. Aynı test bölüm 9.6'daki 164 çiftlik
    taramanın içinde (gün ışığı × tek araç) ve orada BH sonrası q = {num(f['lv_q'], 2)}: tek başına güçlü, ama tarama
    düzeltmesinden geçmiyor. Tutarlılık (5/5 parça, saat düzeltmesi) destekliyor; kesin doğrulama holdout'ta.</li>
  <li><b>Saat değil ışık:</b> saat dilimine göre düzeltince karanlığın etkisi bütün kazalarda OR
    {num(LB['dark_time_adjusted_all']['or'])} ({peq(LB['dark_time_adjusted_all']['p'])}), tek araçlı kazalarda
    {num(LB['dark_time_adjusted_single']['or'])} ({peq(LB['dark_time_adjusted_single']['p'])}). Gece 00–06'nın etkisi ise tek
    ve çok araçlı kazalarda aynı (OR {num(LB['interaction_night_x_single']['or_single'])} vs
    {num(LB['interaction_night_x_single']['or_multi'])}).</li>
  <li>Bu yüzden "karanlık" tek başına zayıf bir kural; "karanlık + tek araç" güçlü. Satır sayımında görülen "aydınlatmasız
    karanlık" kuralı aslında tek araçlı kazaların etkisiydi.</li>
</ul>
<p class="why">Olası yorum (bu veride test edilemez): genel trafik bilgisine göre tek araçlı kazalar çoğunlukla yoldan çıkma,
sabit bir cisme ya da yayaya çarpma; karanlıkta görüş ve hız bunları ağırlaştırıyor olabilir. Bu veride çarpışma türü
sütunu güvenilir olmadığı için (bölüm 10) kaza tipini doğrudan kontrol edemiyoruz. Çok araçlı kazalar karanlıkta daha ağır değil.</p>
<figure><div class="frame">{img(figs_i / 'light_by_vehicles.png', 'Işık ve araç sayısına göre ciddi kaza oranı')}</div>
<figcaption>Işık ve araç sayısına göre ciddi kaza oranı (development kazaları; "lambalar yanmıyor" 20 kaza olduğu için grafikte yok).</figcaption></figure>

<h3>9.3 Tek araçlı kazaları daha da ağırlaştıran koşullar</h3>
<p>Tek araçlı kazaların genel ciddi oranı {pct(U.loc['1', 'serious_rate_accidents'], 1)}. İçlerinde:</p>
{table(["Koşul (tek araçlı kazalarda)", "Kaza", "Ciddi oranı", "Diğer tek araçlılar", "OR", "q (BH)", "Fold'larda yüksek",
        "Aynı koşul çok araçlı kazada (kaza)", "Diğer çok araçlılar"], mod_rows, num_cols=(1, 2, 3, 4, 5, 6, 7, 8))}
<p>Yerleşim alanı, cumartesi, yaya çarpması (özellikle kavşak dışında) ve 18 yaş altı sürücü tek araçlı kazaları belirgin
şekilde daha ağır yapıyor. <b>Çok araçlı kazalarda aynı koşulların etkisi ya yok ya da çok daha küçük</b> (son iki sütun:
oranlar birkaç puan içinde ve genel oranın, {pct(f['pS_acc'], 1)}, altında). Yani bunlar her kaza için değil, asıl
tek araçlı kaza bağlamında risk faktörü.</p>

<h3>9.4 Şiddet basamağı: ciddi olmak vs. ölümlü olmak</h3>
<p>İki ayrı soru: (1) kaza ciddi mi? (2) ciddi bir kaza ölümlü mü? Fatal kuralını bu ikisine ayırınca:</p>
{table(["Koşul", "Kaza", "P(ciddi): var vs yok", "OR (ciddi)", "Ölümlü / ciddi", "P(ölümlü | ciddi): var vs yok", "OR (ölümlü | ciddi)"],
       lad_rows, num_cols=(1,))}
<ul>
  <li><b>Tek araç</b> kazayı ciddi yapıyor (OR {num(l_one['or_serious'])}) ama ciddi kazanın ölümlü olma payını değiştirmiyor
    (OR {num(l_one['or_fatal_given_serious'])}, {peq(l_one['p_value_fatal_given_serious'])}).</li>
  <li><b>Lambalı karanlık</b> kazayı belirgin şekilde daha ciddi yapmıyor (OR {num(l_lit['or_serious'])},
    {peq(l_lit['p_value_serious'])}), ama ciddi kazalar içinde ölümlü payını artırıyor (OR {num(l_lit['or_fatal_given_serious'])},
    {peq(l_lit['p_value_fatal_given_serious'])}, {int(l_lit['folds_or_fatal_given_serious_gt1'])}/5 fold).</li>
  <li>Fatal kuralı (lambalı karanlık + tek araç) iki basamağı birleştiriyor: tek araç "ciddi", lambalı karanlık "ölümlü"
    basamağını taşıyor (aydınlatmasız karanlıkta bu görülmüyor, ama orada sadece
    {int(lad.loc['Dark, no lighting', 'serious_accidents_with'])} ciddi kaza var). Bu kombinasyonda ölümlü kaza oranı {pct(l_lit1['p_fatal_with'], 1)}, diğer kazalarda {pct(l_lit1['p_fatal_without'], 1)}.</li>
</ul>
<figure><div class="frame">{img(figs_i / 'severity_ladder.png', 'Şiddet basamağı')}</div>
<figcaption>Sol: kazanın ciddi olma olasılığı. Sağ: ciddi bir kazanın ölümlü olma olasılığı.</figcaption></figure>

<h3>9.5 Araç sayısının gizlediği etkiler</h3>
{table(["Koşul", "Kaza", "Tek araçlı payı", "Ham OR (p)", "Araç sayısına göre düzeltilmiş OR (p)", "Fold'larda OR &gt; 1"], st_rows,
       num_cols=(1, 2))}
<ul>
  <li><b>18 yaş altı sürücü:</b> bu kazalarda tek araçlı payı sadece {pct(u18['share_single_vehicle'])} (bütün kazalarda
    {pct(U.loc['1', 'share_of_accidents'])}): çok araçlı, yani genelde hafif kazalarda daha sık görülüyorlar. Ham bakışta etki
    anlamsız; araç sayısına göre katmanlayınca (Mantel–Haenszel) OR {num(u18['or_adjusted_for_vehicles'])}, 5/5 fold.</li>
  <li><b>Kamyonlar:</b> 11–40 q kamyonlar riski artırıyor (düzeltilmiş OR {num(l11['or_adjusted_for_vehicles'])}, 5/5),
    41–100 q kamyonlar azaltıyor ({num(l41['or_adjusted_for_vehicles'])}, 5 fold'un hiçbirinde &gt; 1). Hepsini "kamyon" diye
    birleştirince OR {num(lany['or_adjusted_for_vehicles'])} ({peq(lany['p_adjusted'])}): zıt etkiler birbirini götürüyor.
    Kategorileri birleştirmeden önce bakmak gerekiyor.</li>
</ul>

<h3>9.6 Gizli sinerji var mı?</h3>
<p>Kaza düzeyindeki bağlam koşullarının (gün, saat, ışık, hava, yol yüzeyi, araç sayısı) {f['J']['interaction_scan']['pairs']}
çiftinde "ikisi birlikte, tek tek etkilerinden beklenenden farklı mı?" testi yapıldı. Ham p &lt; 0,05 olan
{f['J']['interaction_scan']['p_lt_alpha']} çift var, ama BH sonrası <b>hiçbiri</b> anlamlı değil. En küçük p'li 5 çiftten
{f['inter_top5_lv']} tanesi ışık × araç sayısı (9.2'deki hikâye); diğerleri: {'; '.join(esc(rule_tr_plain(x.replace(' × ', ' AND ')).replace(' + ', ' × ')) for x in f['inter_top5_other'])}.</p>
{table(["Çift", "İkisi birlikte (kaza)", "Etkileşim OR", "p", "q (BH)"], irows, num_cols=(1, 2, 3, 4))}
<p class="why">Seçime duyarlı tekrar: her parçada eğitimdeki en güçlü 10 çift seçilip o parçada ölçüldü;
{int(ir['same_direction'].sum())}/{len(ir)} aynı yönde. Eğitimde BH sonrası q &lt; 0,05 olan {len(f['rep_sig'])} çiftten
{f['rep_sig_flipped']} tanesi görülmemiş parçada yön değiştirdi. Sonuç: taramada çoklu test sonrası ayakta kalan
"gizli kombinasyon" yok; en güçlü aday ışık × araç sayısı (9.2), o da keşif düzeyinde.</p>
""")

    # --- 10. Veri kalitesi ---
    vrows = []
    for col in ["severity_original", "Types_of_Junction", "Defect_of_vehicle", "Road_allignment", "Area_accident_occured",
                "Lanes_or_Medians", "Type_of_collision", "Road_surface_type", "Cause_of_accident"]:
        v = var.loc[col]
        vrows.append([COL_TR.get(col, col) + f"<span class='raw'>{esc(col)}</span>", pct(v['share_multi_row_accidents_varying']),
                      pct(v['expected_if_rows_were_random']), num(v['ratio_to_random'])])
    H.append(f"""
<h2 id="veri">10. Veri kalitesi bulguları</h2>
<p>Kaza düzeyine geçerken veri hakkında hocaya söylenmesi gereken birkaç şey çıktı.</p>
<h3>Bir kazanın satırları arasında değişen "kaza düzeyi" sütunlar</h3>
{table(["Sütun", "Çok satırlı kazalarda değişen", "Satırlar rastgele olsaydı", "Oran"], vrows, num_cols=(1, 2, 3))}
<ul>
  <li><b>Kaza gruplaması doğru görünüyor:</b> kaza şiddeti ve kavşak tipi aynı kazanın satırlarında neredeyse hiç değişmiyor
    (bu iki sütun gruplamada kullanılmadı).</li>
  <li><b>Ama bazı sütunlar rastgele gibi:</b> kaza bölgesi, şerit / refüj, yol kaplaması ve çarpışma türü gerçekte bir kaza için
    tek değer olmalı; yine de aynı kazanın satırlarında, satırlar rastgele karıştırılsaydı beklenene yakın oranda değişiyor.
    Bu sütunlarla kurulan kurallar (örneğin "yerleşim alanı") dikkatle okunmalı.</li>
  <li><b>Çarpışma türü ile araç sayısı tutarsız:</b> tek araçlı satırlarda "araç–araç çarpışması" payı
    {pct(dq['vwv_share_single_vehicle_rows'])} (çok araçlılarda {pct(dq['vwv_share_multi_vehicle_rows'])}); Cramér's V
    {num(dq['cramers_v_collision_vehicles'])}.</li>
  <li><b>Yaş ve deneyim bağımsız:</b> 18 yaş altı sürücülerde 5+ yıl deneyim payı
    {pct(dq['under18_rows_with_5plus_years_experience'])} (bütün sürücülerde {pct(dq['all_rows_with_5plus_years_experience'])}); Cramér's V
    {num(dq['cramers_v_age_experience'])}. Karşılaştırma: hava × yol yüzeyi {num(dq['cramers_v_weather_surface'])}, ışık × saat
    {num(dq['cramers_v_light_time'])} (beklendiği gibi güçlü).</li>
  <li><b>Eksik yaş rastgele değil:</b> yaşı kayıtsız olanların payı kadın sürücülerde {pct(dq['age_missing_share_female'])},
    erkeklerde {pct(dq['age_missing_share_male'])}. Yaşı kayıtsız sürücülü kazalar daha az ciddi ({pct(dq['age_missing_serious_rate'], 1)} vs
    {pct(dq['age_recorded_serious_rate'], 1)}; araç sayısına göre düzeltilmiş OR {num(dq['age_missing_or_adjusted'])},
    5/5 fold). Cinsiyet ve yaş içeren kurallar kayıt biçimini yansıtıyor olabilir.</li>
</ul>
<figure><div class="frame">{img(figs_i / 'within_accident_variation.png', 'Kaza içinde değişen sütunlar')}</div>
<figcaption>Çubuk: çok satırlı kazalarda sütunun birden fazla değer aldığı kaza payı. Çizgi: satırlar rastgele dağıtılsaydı
beklenen pay. Turuncu: gruplamada kullanılan (tanım gereği sabit) sütunlar.</figcaption></figure>
""")

    # --- 11. Sinirlamalar ---
    H.append(f"""
<h2 id="sinir">11. Sınırlamalar ve sıradaki adım</h2>
<div class="card"><ul>
  <li><b>Nedensellik değil:</b> kurallar birlikte görülmeyi gösterir.</li>
  <li><b>Keşif bölümü doğrulama değil:</b> 9.2–9.5'teki sorular development verisine bakıldıktan sonra soruldu. Bağımsız
    doğrulama ancak holdout'ta, bir kez.</li>
  <li><b>"En az bir satır" tanımı:</b> çok araçlı kazada sürücü / araç koşulu kazadaki herhangi bir sürücüye ait; sorumlu
    sürücü bilinmiyor. Tek araç içermeyen sürücü kuralları bu yüzden zayıf.</li>
  <li><b>Kaza gruplaması bir tahmin:</b> veri setinde kaza numarası yok; ardışık satırların ortak alanlarından çıkarıldı
    (şiddet ve kavşak tutarlılığı bunu destekliyor).</li>
  <li><b>Ayarlar satır sayımı için seçilmişti:</b> kaza sayımında değiştirilmedi, sadece duyarlılık analiziyle sınandı.</li>
  <li><b>Fatal için veri az:</b> {f['F_acc']} ölümlü kaza.</li>
  <li><b>Karar ağacı karşılaştırması yok:</b> ağacın yaprakları satır sayıyor ve ağaç eski split'te eğitildi.</li>
  <li><b>Holdout açılmadı:</b> v2 holdout'u ({n_(f['N_hold'])} satır, {n_(f['A_hold'])} kaza) ekipçe bütün kararlar v2'de
    dondurulduktan sonra bir kez açılmalı.</li>
</ul></div>
""")

    # --- 12. Sunum ---
    H.append(f"""
<h2 id="sunum">12. Sunum akışı ve olası sorular</h2>
<div class="steps">
  <div class="step"><b>Satır ≠ kaza</b> Tablo (bölüm 1): çok araçlı kazalar satır sayımında fazla sayılıyor; taban oranı
    {pct(f['pS_row'], 1)} vs {pct(f['pS_acc'], 1)}.</div>
  <div class="step"><b>Kaza düzeyinde kurallar</b> {f['n_rules']} kural, {len(f['strong'])} güçlü; neredeyse hepsi tek araç içeriyor.</div>
  <div class="step"><b>Satır vs kaza karşılaştırması</b> Görülmemiş kazalarda {pct(xr_a['share_lift_gt1'])} → {pct(xa_a['share_lift_gt1'])};
    fark seçimden geliyor (çapraz ölçüm tablosu).</div>
  <div class="step"><b>İlginç bulgu: karanlık × tek araç</b> Grafik 9.2; saat değil ışık.</div>
  <div class="step"><b>Şiddet basamağı ve gizlenen etkiler</b> Tek araç ciddiyeti, lambalı karanlık ölümcüllüğü taşıyor; 18 yaş altı ve
    kamyon türleri araç sayısına göre düzeltilince ortaya çıkıyor.</div>
  <div class="step"><b>Güvenilirlik ve veri kalitesi</b> Sahte kural deneyi ({num(pb['mean'], 0)} vs {num(pn['mean'], 1)}), gizli sinerji
    yok, tutarsız sütunlar.</div>
</div>
<h3>Olası sorular</h3>
<details><summary>Satır sayımı yanlış mıydı?</summary>
<p>Yanlış değil ama başka bir soruyu cevaplıyor: "rastgele seçilen bir sürücü / araç kaydı ciddi bir kazaya mı ait?".
Kaza sorusu için birim kaza olmalı. Ayrıca satır sayımında aynı kazanın satırları bağımsız sayıldığı için testler fazla
emin; bu yüzden seçtiği kurallar görülmemiş kazalarda daha kötü tutuyor ({pct(xr_a['share_lift_gt1'])} vs
{pct(xa_a['share_lift_gt1'])}).</p></details>
<details><summary>Kaza düzeyinde sürücü özelliklerini nasıl sayıyorsunuz?</summary>
<p>Kaza, en az bir sürücüsü / aracı koşulların hepsini taşıyorsa X'i içerir. Koşullar farklı sürücülerden birleştirilmez.
Tek araçlı kazalarda bu tam olarak o sürücü; çok araçlı kazalarda "sürücülerden biri".</p></details>
<details><summary>Karanlık neden tek araçlı kazalarda etkili, çok araçlıda değil?</summary>
<p>Veri sadece birlikte görülmeyi gösteriyor: tek araçta {pct(s_day['serious_rate'])} (gün ışığı) → {pct(s_lit['serious_rate'])}
(lambalı) → {pct(s_nl['serious_rate'])} (aydınlatmasız); çok araçta {pct(m_day['serious_rate'])} → {pct(m_lit['serious_rate'])}
→ {pct(m_nl['serious_rate'])}. Bir hipotez (bu veride test edilemez): tek araçlı kazalar genellikle yoldan çıkma, sabit
cisme ya da yayaya çarpma; karanlıkta görüş ve hız bunları ağırlaştırıyor olabilir. Saat dilimine göre düzeltince etki
sürüyor, yani gece trafiği değil ışık.</p></details>
<details><summary>Bu bulgular keşif mi, doğrulama mı?</summary>
<p>Kurallar (bölüm 3–8) ve sistematik tarama (9.1) seçime duyarlı çapraz tekrarla sınandı. 9.2–9.5 development verisine
bakıldıktan sonra soruldu; fold'lardaki tutarlılık istikrar gösteriyor, bağımsız doğrulama değil. Holdout bütün kararlar
dondurulunca bir kez açılacak.</p></details>
<details><summary>Neden en yüksek lift'li kural "güçlü" değil?</summary>
<p>"{esc(rule_tr_plain(top['antecedent']))}" lift {num(top['lift'])} ama {n_(top['count_X'])} kaza; 4 parçalık eğitimde
eşiklerin altında kalıyor ({int(top['folds_found'])}/5). Daha geniş ve sağlam kural "lambalı karanlık + tek araç": lift
{num(lit1['lift'])}, {n_(lit1['count_X'])} kaza, 5/5.</p></details>
<details><summary>Holdout'u kullandınız mı?</summary>
<p>Hayır. Holdout satırları sadece split dosyasını doğrulamak için okundu; işlenmedi, kural aranmadı.</p></details>
""")

    # --- 13. Dosyalar ---
    H.append(f"""
<h2 id="dosyalar">13. Dosyalar ve çalıştırma</h2>
{table(["Dosya", "İçerik"], [
        ["<code>experiments/huseyin_association_rules.py</code>", "Deney; <code>--unit accident</code> (varsayılan) veya <code>--unit row</code>"],
        ["<code>experiments/huseyin_association_insights.py</code>", "Keşif analizleri (bölüm 1 tablosu, 4 çapraz ölçüm, 9, 10)"],
        ["<code>experiments/huseyin_association_checks.py</code>", "13 otomatik doğrulama kontrolü"],
        ["<code>experiments/huseyin_association_accident_explainer.py</code>", "Bu sayfa ve kısa özet"],
        [f"<code>experiments/results/{ACC_RUN}.md</code>", "Ayrıntılı İngilizce rapor (kaza sayımı)"],
        [f"<code>outputs/{ACC_RUN}/</code>, <code>outputs/{INS_RUN}/</code>", "Bütün CSV'ler ve grafikler"],
        [f"<code>outputs/{ROW_RUN}/</code>, <code>experiments/results/{ROW_RUN}_explainer.html</code>", "Satır sayımı (kıyas için saklanıyor)"],
    ])}
<div class="formula">python experiments/huseyin_association_rules.py --unit accident &nbsp;# ~18 dk<br>
python experiments/huseyin_association_rules.py --unit row &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# kıyas<br>
python experiments/huseyin_association_insights.py &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# ~1,5 dk<br>
python experiments/huseyin_association_checks.py<br>
python experiments/huseyin_association_accident_explainer.py</div>
<footer>Kaynaklar: Liu, Hsu &amp; Ma (1999) · Webb (2007) · Benjamini &amp; Hochberg (1995) · Mantel &amp; Haenszel (1959) ·
Bedane (2020) RTA Dataset. Sayfa <code>huseyin_association_accident_explainer.py</code> tarafından üretildi; rakamları elle
değiştirmeyin.</footer>
""")
    body = "\n".join(H)
    return (f"<!doctype html>\n<html lang='tr'>\n<head>\n<meta charset='utf-8'>\n"
            f"<meta name='viewport' content='width=device-width, initial-scale=1'>\n"
            f"<title>Birliktelik Kuralları: kaza düzeyinde sayım ve ilginç birliktelikler</title>\n<style>{CSS}</style>\n"
            f"</head>\n<body>\n<main>\n{body}\n</main>\n</body>\n</html>\n")


def sub_pairs(f: dict) -> str:
    return str(f["J"]["interaction_scan"]["pairs"])


# -----------------------------------------------------------------------------
# Kisa Turkce ozet
# -----------------------------------------------------------------------------
def build_summary(d: dict, f: dict) -> str:
    g, gw, XM = f["cf"], f["cfw"], f["XM"]
    xa, xr = XM.loc[("accident", "accidents")], XM.loc[("row", "accidents")]
    pb, pn = f["perm"].loc["baseline"], f["perm"].loc["no_significance_filter"]
    LB, lt, lad, st, sub = f["LB"], f["lt"], f["lad"], f["strat"], f["sub"]
    one, lit1, fr = f["one"], f["lit1"], d["acc"]["F"].iloc[0]
    it = LB["interaction_dark_x_single"]
    s_nl, m_nl = lt.loc[("single vehicle", "Darkness - no lighting")], lt.loc[("2+ vehicles", "Darkness - no lighting")]
    u18 = st.loc["Driver under 18"]
    L = [f"# Birliktelik kuralları: kaza düzeyinde sayım ve ilginç birliktelikler ({ACC_RUN})", "",
         f"Ayrıntılı anlatım: `experiments/results/{ACC_RUN}_explainer.html` · Tüm tablolar: `experiments/results/{ACC_RUN}.md`. "
         "Bu dosya `huseyin_association_accident_explainer.py` ile üretildi.", "",
         "## Ne değişti?", "",
         f"- Sayım birimi satırdan kazaya geçti: {n_(f['N_rows'])} development satırı = {n_(f['N_acc'])} kaza. Kaza X'i içerir ⇔ "
         "en az bir satırı X'in bütün koşullarını taşır; kaza ciddi ⇔ en az bir satırı ciddi. Support, lift, Fisher + BH, "
         "productive testi, çapraz tekrar ve permütasyon hepsi kaza sayıyor. Holdout kullanılmadı.",
         f"- Ciddi kaza taban oranı satırda {pct(f['pS_row'], 1)}, kazada {pct(f['pS_acc'], 1)}: çok araçlı (çoğu hafif) kazalar "
         f"satır sayımında birden fazla kez sayılıyordu. Tek araç kuralının lift'i {num(one['row_lift'])} → {num(one['lift'])}.", "",
         "## Satır vs kaza sayımı", "",
         f"- Kural: {f['n_rules_row']} → {f['n_rules']}; güçlü (productive + ≥4/5 tekrar): {len(f['strong_row'])} → {len(f['strong'])}; "
         f"ortak kural sadece {len(f['common'])}.",
         f"- Görülmemiş parçada lift > 1 (her biri kendi biriminde): {pct(gw['share_val_lift_gt1'])} → {pct(g['share_val_lift_gt1'])}; medyan lift "
         f"{num(gw['median_disc_lift'])} → {num(gw['median_val_lift'])} yerine {num(g['median_disc_lift'])} → {num(g['median_val_lift'])}.",
         f"- İki kural kümesi aynı parçalarda iki birimle de ölçüldü: kaza sayımıyla seçilenler {pct(xa['share_lift_gt1'])}, satır "
         f"sayımıyla seçilenler {pct(xr['share_lift_gt1'])} tutuyor. Fark seçimden geliyor; çapraz tekrarda seçilen tek araçlı kuralların "
         "hepsi görülmemiş kazalarda lift > 1 verdi.",
         f"- Sahte kural deneyi (kaza düzeyinde karıştırma): bizim ayar {num(pb['mean'], 0)}, filtresiz {num(pn['mean'], 1)} sahte kural.",
         f"- Fatal: tek kural (lambalı karanlık + tek araç, lift {num(fr['lift'])}, {int(fr['folds_found'])}/5 tekrar).", "",
         "## İlginç birliktelikler (keşif)", "",
         f"- Karanlık tek araçlı kazalarda tehlikeli, çok araçlıda etkisi görülmüyor: karanlık OR tek araçta {num(LB['dark_vs_day_single']['or'])}, "
         f"çok araçta {num(LB['dark_vs_day_multi']['or'])}; etkileşim OR {num(it['or_ratio'])} ({peq(it['p']).replace('&lt;', '<')}), 5/5 fold. "
         f"Saat değil ışık. Keşif bulgusu: 164 çiftlik taramada BH sonrası q = {num(f['lv_q'], 2)}.",
         f"- Şiddet basamağı: tek araç ciddiyeti artırıyor (OR {num(lad.loc['Single vehicle', 'or_serious'])}) ama ciddi kazanın ölümlü "
         f"olma payını değil (OR {num(lad.loc['Single vehicle', 'or_fatal_given_serious'])}); lambalı karanlık ölümlü payını artırıyor "
         f"(OR {num(lad.loc['Dark, lights lit', 'or_fatal_given_serious'])}).",
         f"- 18 yaş altı sürücü: ham OR {num(u18['crude_or'])} (anlamsız), araç sayısına göre düzeltilmiş {num(u18['or_adjusted_for_vehicles'])} "
         "(5/5 fold). Kamyon türleri zıt yönde; birleştirince etki kayboluyor.",
         f"- Sistematik tarama ({n_(sub['family_size'])} alt grup): {sub['risk']['robust']} sağlam risk grubu (seçime duyarlı tekrar), "
         f"bunlardan {sub['risk']['inside_single_vehicle_robust']} tanesi tek araç içeriyor; koruyucu gruplar zayıf tekrar ediyor.",
         f"- Gizli sinerji yok: {f['J']['interaction_scan']['pairs']} bağlam çiftinde BH sonrası anlamlı etkileşim 0.",
         "- Veri kalitesi: aynı kazanın satırlarında kaza bölgesi, şerit, çarpışma türü neredeyse rastgele değişiyor; tek araçlı "
         f"satırlarda \"araç–araç çarpışması\" payı {pct(f['dq']['vwv_share_single_vehicle_rows'])}; yaş ile deneyim bağımsız.", "",
         "## Dikkat", "",
         "- Keşif bölümündeki soruların bir kısmı development verisine bakıldıktan sonra soruldu; fold tutarlılığı doğrulama değil.",
         "- Ayarlar (config.ASSOCIATION) satır sayımı için seçilmişti; değiştirilmedi.",
         "- Kurallar birlikte görülmeyi gösterir, nedensellik değil. Holdout bütün kararlar dondurulduktan sonra bir kez açılmalı.", ""]
    return "\n".join(L)


def main() -> None:
    d = load()
    f = facts(d)
    html_path = RESULTS_DIR / f"{ACC_RUN}_explainer.html"
    md_path = RESULTS_DIR / f"{ACC_RUN}_summary_tr.md"
    html_path.write_text(build_html(d, f), encoding="utf-8")
    md_path.write_text(build_summary(d, f), encoding="utf-8")
    print(f"Wrote {html_path.relative_to(ROOT)} ({html_path.stat().st_size / 1024:.0f} KB)")
    print(f"Wrote {md_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
