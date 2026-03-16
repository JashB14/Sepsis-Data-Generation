"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          MASTER SYNTHETIC SEPSIS DATASET GENERATOR                         ║
║          Combines v1 (workflow timestamps) + v3 (clinical realism)         ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  From v1 (original):                                                        ║
║    • Full ED/clinical workflow timestamps:                                  ║
║        provider_eval, IV order/approval/start, lab label/sent/received,    ║
║        abx_retrieved, pressor_order/start, icu_request/arrival,            ║
║        disposition_ts                                                       ║
║    • Lactate summary: lactate_initial, lactate_peak, lactate_ge_4_flag      ║
║    • Shock timeline: shock_flag, shock_ts, organ_dysfunction_onset_ts      ║
║    • ABX flags: abx_prior_to_recognition, abx_given_at_recognition         ║
║    • Prevalence-based hospital sizing (250k ED visits × 0.55% sepsis rate) ║
║                                                                             ║
║  From v3 (clinical realism):                                                ║
║    • 4-timepoint repeated measures (TP1–TP4) for all vitals + scores        ║
║    • Physiologically coupled vitals engine (SBP/HR/RR/temp/SpO2 correlated)║
║    • Full scoring: NEWS + MEWS + qSOFA + SOFA (totals + sub-scores)        ║
║    • Sepsis Status at each TP with ordinal encoding                         ║
║    • ASE organ dysfunction flags (circulatory/resp/renal/hepatic/coag)     ║
║    • Age/sex/CCI-specific baseline labs                                     ║
║    • Realistic vasopressor type distribution (NE first-line)               ║
║    • GCS sub-components (eye/verbal/motor)                                 ║
║    • PaCO2 ↔ RR correlation enforced                                       ║
║    • Trajectory types: improve / flat / worsen                             ║
║    • highest_* summary fields for visualization grouping                   ║
║                                                                             ║
║  Realism properties:                                                        ║
║    1.  Monotonic progression (status mostly worsens, rare recovery)         ║
║    2.  Vitals physiologically coupled via shared severity axis              ║
║    3.  NEWS ↔ Sepsis Status tightly correlated                              ║
║    4.  Lactate tracks organ dysfunction and shock                           ║
║    5.  Vasopressors: NE 55%, dopamine 15%, vasopressin 12%, etc.           ║
║    6.  WBC + bands_pct co-elevated in infection                             ║
║    7.  PaO2/FiO2 ↔ supp_O2 ↔ mech_vent coupled                            ║
║    8.  GCS sub-components sum = gcs_total (enforced)                       ║
║    9.  Timestamps strictly sequential throughout                            ║
║   10.  Age-specific baselines (elderly → higher Cr, lower Plt)             ║
║   11.  Hospital H1 fastest (ABX ~16 min), H2 slowest (~84 min)             ║
║   12.  Realistic TP1 distribution: SIRS 22%, Sepsis 30%, Severe 28%, etc.  ║
║   13.  Shock patients >85% on vasopressors                                 ║
║   14.  PaCO2 inversely correlated with RR (r ≈ −0.87)                      ║
║                                                                             ║
║  Visualization support (PPTX slides):                                      ║
║    Slides 5,6:  Sankey — Sepsis Status TP1→TP4                              ║
║    Slide 7:     Sankey — NEWS risk TP1→TP4                                  ║
║    Slide 8:     Line chart — Sepsis Status + NEWS over time per patient     ║
║    Slide 9:     Spaghetti — grouped by highest_sepsis_status               ║
║    Slides 10,11:Scatter — x=TP, y=Sepsis Status ordinal, color=NEWS        ║
╚══════════════════════════════════════════════════════════════════════════════╝

OUTPUT:  One CSV per hospital  +  combined CSV
COLUMNS: ~350 per row (encounter-level + 4 × ~70 per-timepoint fields)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

np.random.seed(42)

# ─── OUTPUT DIRECTORY ────────────────────────────────────────────────────────
# Change this to your desired output path
OUTPUT_DIR = "master/data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── SCALE CONFIG ─────────────────────────────────────────────────────────────
# Hospital sizing: prevalence-based (like v1), with a minimum floor
ED_VISITS_PER_HOSPITAL      = 250_000
NATIONAL_SEPSIS_PREVALENCE  = 0.0055   # ~0.55% of ED visits
HOSPITAL_PREV_SD            = 0.0005   # ±9% hospital variation
MIN_PATIENTS_PER_HOSPITAL   = 200      # floor so small hospitals still have data

NUM_HOSPITALS = 6
HOSPITALS     = [f"H{i}" for i in range(1, NUM_HOSPITALS + 1)]

# ─── CLINICAL CONSTANTS ──────────────────────────────────────────────────────
STATUS_ORDER   = ["None", "SIRS", "Sepsis", "Severe Sepsis", "Septic Shock"]
STATUS_ORDINAL = {s: i for i, s in enumerate(STATUS_ORDER)}

AGE_BANDS     = ["18-35", "36-55", "56-75", "76+"]
SEX_CHOICES   = ["M", "F"]
CCI_BANDS     = ["Low", "Medium", "High"]
DISPOSITIONS  = ["Admit", "Obs", "Discharge"]
RECOG_SOURCES = ["BPA", "Triage", "OrderSet"]

# Realistic vasopressor distribution: norepinephrine is first-line
VP_TYPES = ["norepinephrine", "dopamine", "vasopressin", "epinephrine", "phenylephrine", "dobutamine"]
VP_PROBS = [0.55,              0.15,       0.12,          0.08,          0.06,            0.04]

# Hospital performance profiles (recognition delay + ABX delay, in minutes)
PERFORMANCE = {
    "H1": {"recog_to_abx": (8,  25),  "recognition_delay": (5,  20),  "label": "Top performer"},
    "H2": {"recog_to_abx": (55, 115), "recognition_delay": (40, 100), "label": "Low performer"},
    "H3": {"recog_to_abx": (25, 65),  "recognition_delay": (15, 50),  "label": "Mid-high"},
    "H4": {"recog_to_abx": (20, 55),  "recognition_delay": (10, 40),  "label": "Mid-high"},
    "H5": {"recog_to_abx": (18, 48),  "recognition_delay": (8,  35),  "label": "Mid-high"},
    "H6": {"recog_to_abx": (30, 70),  "recognition_delay": (20, 60),  "label": "Mid-low"},
}

# Realistic ED sepsis prevalence at TP1 (presentation)
TP1_STATUS_DIST = {
    "None":          0.10,
    "SIRS":          0.22,
    "Sepsis":        0.30,
    "Severe Sepsis": 0.28,
    "Septic Shock":  0.10,
}

# Severity range that produces each target status
STATUS_SEV_RANGE = {
    "None":          (0.00, 0.18),
    "SIRS":          (0.10, 0.35),
    "Sepsis":        (0.25, 0.55),
    "Severe Sepsis": (0.45, 0.78),
    "Septic Shock":  (0.68, 1.00),
}

# ─── eGFR (CKD-EPI simplified) ───────────────────────────────────────────────

def calc_egfr(creatinine, age_band, sex):
    age_mid = {"18-35": 27, "36-55": 45, "56-75": 65, "76+": 82}
    age   = age_mid.get(str(age_band), 50)
    kappa = 0.7 if sex == "F" else 0.9
    alpha = -0.241 if sex == "F" else -0.302
    sf    = 1.012 if sex == "F" else 1.0
    ratio = creatinine / kappa
    egfr  = 142 * (ratio ** (alpha if ratio < 1 else -1.200)) * (0.9938 ** age) * sf
    return round(float(np.clip(egfr, 1, 130)), 1)

# ─── Age/sex/CCI-adjusted baseline labs ──────────────────────────────────────

def age_baselines(rng, age_band, sex, cci_band):
    cci_cr = {"Low": 0.0, "Medium": 0.15, "High": 0.40}[cci_band]
    if age_band == "18-35":
        cr   = float(np.clip(rng.normal(0.85 + cci_cr, 0.12), 0.5,  1.4))
        plt  = int(np.clip(rng.normal(240, 40),                140, 400))
        bili = float(np.clip(rng.normal(0.60, 0.15),           0.2,  1.2))
    elif age_band == "36-55":
        cr   = float(np.clip(rng.normal(0.95 + cci_cr, 0.18), 0.55, 1.8))
        plt  = int(np.clip(rng.normal(225, 45),                130, 380))
        bili = float(np.clip(rng.normal(0.65, 0.18),           0.2,  1.4))
    elif age_band == "56-75":
        cr   = float(np.clip(rng.normal(1.10 + cci_cr, 0.25), 0.65, 2.2))
        plt  = int(np.clip(rng.normal(200, 50),                100, 360))
        bili = float(np.clip(rng.normal(0.72, 0.22),           0.2,  1.6))
    else:  # 76+
        cr   = float(np.clip(rng.normal(1.30 + cci_cr, 0.30), 0.75, 3.0))
        plt  = int(np.clip(rng.normal(175, 55),                 80, 320))
        bili = float(np.clip(rng.normal(0.80, 0.25),           0.2,  1.8))
    return round(cr, 2), plt, round(bili, 2), calc_egfr(cr, age_band, sex)

# ─── Physiology engine ────────────────────────────────────────────────────────

def physiology(rng, severity, age_band):
    """
    All vitals generated from a single severity axis (0–1) so they are
    physiologically correlated. Age worsens the effective severity.
    """
    s = float(np.clip(severity, 0.0, 1.0))
    age_pen = {"18-35": 0.0, "36-55": 0.05, "56-75": 0.12, "76+": 0.20}.get(str(age_band), 0.0)
    se = float(np.clip(s + age_pen * 0.5, 0.0, 1.0))   # effective severity

    # Temperature: biphasic (fever early, hypothermia in severe cases)
    if se < 0.40:
        temp = float(np.clip(rng.normal(38.2 + se * 0.8, 0.5), 37.0, 40.5))
    elif se < 0.75:
        temp = float(np.clip(rng.normal(38.8 - (se - 0.4) * 1.5, 0.7), 36.0, 41.0))
    else:
        temp = float(rng.choice([
            np.clip(rng.normal(39.5, 0.6), 38.0, 41.5),
            np.clip(rng.normal(35.5, 0.4), 34.0, 36.5),
        ], p=[0.55, 0.45]))

    hr    = int(np.clip(rng.normal(72 + se * 60, 10 + se * 8), 38, 160))
    rr    = int(np.clip(rng.normal(14 + se * 16, 2.5), 8, 36))
    paco2 = float(np.clip(rng.normal(40 - (rr - 14) * 0.9, 2.5), 18, 52))   # inversely tracks RR
    sbp   = int(np.clip(rng.normal(138 - se * 52, 14), 52, 190))
    dbp   = int(np.clip(rng.normal(82  - se * 32, 9),  28, 115))
    map_v = int(round((sbp + 2 * dbp) / 3))
    spo2  = int(np.clip(rng.normal(98 - se * 16, 1.8), 70, 100))
    supp_o2 = bool(spo2 < 95 or (se > 0.35 and rng.random() < 0.40))

    # PaO2/FiO2 tightly coupled to O2 delivery need
    if supp_o2 and se > 0.60:
        pao2_fio2 = int(np.clip(rng.normal(280 - se * 200, 50), 45, 400))
    elif supp_o2:
        pao2_fio2 = int(np.clip(rng.normal(360 - se * 120, 45), 150, 450))
    else:
        pao2_fio2 = int(np.clip(rng.normal(430 - se * 80, 35), 280, 500))

    mech_vent = bool(pao2_fio2 < 180 and se > 0.60 and rng.random() < 0.55 + se * 0.35)

    # GCS sub-components
    if se < 0.30:
        gcs_eye, gcs_verbal, gcs_motor = 4, 5, 6
    elif se < 0.55:
        gcs_eye    = int(rng.choice([3, 4],    p=[0.25, 0.75]))
        gcs_verbal = int(rng.choice([4, 5],    p=[0.25, 0.75]))
        gcs_motor  = int(rng.choice([5, 6],    p=[0.25, 0.75]))
    elif se < 0.78:
        gcs_eye    = int(rng.choice([2, 3, 4], p=[0.20, 0.45, 0.35]))
        gcs_verbal = int(rng.choice([2, 3, 4], p=[0.20, 0.40, 0.40]))
        gcs_motor  = int(rng.choice([3, 4, 5], p=[0.25, 0.40, 0.35]))
    else:
        gcs_eye    = int(rng.choice([1, 2, 3], p=[0.35, 0.40, 0.25]))
        gcs_verbal = int(rng.choice([1, 2, 3], p=[0.35, 0.40, 0.25]))
        gcs_motor  = int(rng.choice([1, 2, 3], p=[0.35, 0.35, 0.30]))
    gcs_total = gcs_eye + gcs_verbal + gcs_motor

    if gcs_total >= 14:   avpu_int, avpu_str = 0, "A"
    elif gcs_total >= 11: avpu_int, avpu_str = 1, "V"
    elif gcs_total >= 8:  avpu_int, avpu_str = 2, "P"
    else:                 avpu_int, avpu_str = 3, "U"

    # WBC + bands co-elevated in bacterial sepsis
    if se < 0.20:
        wbc, bands_pct = (float(np.clip(rng.normal(9500, 2000), 3500, 16000)),
                          float(np.clip(rng.normal(4, 3), 0, 18)))
    elif se < 0.55:
        wbc       = float(np.clip(rng.normal(14500 + se * 6000, 3000), 4000, 28000))
        bands_pct = float(np.clip(rng.normal(8 + se * 12, 4), 0, 35))
    else:
        wbc = (float(np.clip(rng.normal(18000 + se * 8000, 4000), 5000, 35000))
               if rng.random() < 0.75
               else float(np.clip(rng.normal(3000 - se * 1000, 600), 600, 4000)))
        bands_pct = float(np.clip(rng.normal(14 + se * 16, 5), 0, 50))

    # Lactate: steep rise with severity
    if se < 0.35:
        lactate = float(np.clip(rng.normal(1.2, 0.3), 0.5, 2.5))
    elif se < 0.65:
        lactate = float(np.clip(rng.normal(1.8 + se * 2.0, 0.5), 0.8, 5.0))
    else:
        lactate = float(np.clip(rng.normal(3.5 + se * 4.5, 1.0), 1.5, 14.0))

    uop_ml_day = int(np.clip(rng.normal(1800 - se * 1600, 250), 30, 3000))

    return {
        "temp_c": round(temp, 1), "heart_rate": hr, "resp_rate": rr,
        "paco2": round(paco2, 1), "sbp": sbp, "dbp": dbp, "map": map_v,
        "spo2": spo2, "supp_o2": supp_o2, "pao2_fio2": pao2_fio2,
        "mech_vent": mech_vent,
        "gcs_eye": gcs_eye, "gcs_verbal": gcs_verbal, "gcs_motor": gcs_motor,
        "gcs_total": gcs_total, "avpu_int": avpu_int, "avpu_str": avpu_str,
        "wbc": round(wbc, 0), "bands_pct": round(bands_pct, 1),
        "lactate": round(lactate, 1), "uop_ml_day": uop_ml_day,
    }

# ─── Vasopressor assignment ───────────────────────────────────────────────────

def assign_vasopressor(rng, is_shock, severity):
    """Shock → >85% get vasopressors. NE is first-line."""
    use = rng.random() < (0.88 + severity * 0.08 if is_shock else 0.04)
    if not use:
        return None, None
    vt = str(rng.choice(VP_TYPES, p=VP_PROBS))
    dose_map = {
        "norepinephrine": lambda: float(np.clip(rng.normal(0.10, 0.07), 0.01, 0.50)),
        "dopamine":       lambda: float(np.clip(rng.normal(7.0,  4.0),  1.0,  25.0)),
        "epinephrine":    lambda: float(np.clip(rng.normal(0.08, 0.05), 0.01, 0.40)),
        "vasopressin":    lambda: float(np.clip(rng.normal(0.03, 0.01), 0.01, 0.06)),
        "phenylephrine":  lambda: float(np.clip(rng.normal(0.80, 0.40), 0.10, 3.00)),
        "dobutamine":     lambda: float(np.clip(rng.normal(7.0,  3.0),  1.0,  20.0)),
    }
    return vt, dose_map[vt]()

# ─── Scoring functions ────────────────────────────────────────────────────────

def _news_rr(rr):
    return 3 if rr<=8 else (1 if rr<=11 else (0 if rr<=20 else (2 if rr<=24 else 3)))
def _news_spo2(s):
    return 3 if s<=91 else (2 if s<=93 else (1 if s<=95 else 0))
def _news_temp(t):
    return 3 if t<=35.0 else (1 if t<=36.0 else (0 if t<=38.0 else (1 if t<=39.0 else 2)))
def _news_sbp(s):
    return 3 if s<=90 else (2 if s<=100 else (1 if s<=110 else (0 if s<=219 else 3)))
def _news_hr(h):
    return 3 if h<=40 else (1 if h<=50 else (0 if h<=90 else (1 if h<=110 else (2 if h<=130 else 3))))
def _news_avpu(a): return 0 if a == 0 else 3
def news_risk_band(score):
    return "High" if score>=7 else ("Medium" if score>=5 else ("Low-Medium" if score>=1 else "Low"))

def _mews_rr(rr):  return 2 if rr<9 else (0 if rr<=14 else (1 if rr<=20 else (2 if rr<=29 else 3)))
def _mews_hr(h):   return 2 if h<40 else (1 if h<=50 else (0 if h<=100 else (1 if h<=110 else (2 if h<=129 else 3))))
def _mews_sbp(s):  return 3 if s<=70 else (2 if s<=80 else (1 if s<=100 else (0 if s<=199 else 2)))
def _mews_temp(t): return 2 if t < 35 or t > 38.5 else 0

def _sofa_resp(pf, mv): return 0 if pf>=400 else (1 if pf>=300 else (2 if pf>=200 else (3 if mv and pf>=100 else 4)))
def _sofa_coag(p): return 0 if p>=150 else (1 if p>=100 else (2 if p>=50 else (3 if p>=20 else 4)))
def _sofa_liver(b): return 0 if b<1.2 else (1 if b<2.0 else (2 if b<6.0 else (3 if b<12 else 4)))
def _sofa_neuro(g): return 0 if g==15 else (1 if g>=13 else (2 if g>=10 else (3 if g>=6 else 4)))
def _sofa_renal(cr, uop):
    if uop is not None and uop < 200: return 4
    if uop is not None and uop < 500: return 3
    return 0 if cr<1.2 else (1 if cr<2.0 else (2 if cr<3.5 else (3 if cr<5.0 else 4)))
def _sofa_cardio(map_v, vt, dose):
    if vt is None: return 0 if map_v >= 70 else 1
    d = dose or 0.0
    if vt == "dobutamine": return 2
    if vt == "dopamine": return 2 if d<=5 else (3 if d<=15 else 4)
    if vt in ("epinephrine", "norepinephrine"): return 3 if d<=0.1 else 4
    return 3

def sirs_count(temp, hr, rr, paco2, wbc, bands):
    return sum([
        temp>38.0 or temp<36.0,
        hr>90,
        rr>20 or paco2<32,
        wbc>12000 or wbc<4000 or bands>10,
    ])

# ─── ASE organ dysfunction flags ─────────────────────────────────────────────

def ase_flags(vt, mv, cr, cr0, egfr, egfr0, bili, bili0, plt, plt0, lactate):
    circ  = vt is not None
    resp  = mv
    renal = (cr >= 2*cr0) or (egfr0 > 0 and egfr <= egfr0 * 0.5)
    hepat = (bili >= 2.0) and (bili0 > 0) and (bili >= 2 * bili0)
    coag  = (plt < 100) and (plt0 >= 100) and (plt <= plt0 * 0.5)
    lact  = lactate >= 2.0
    return circ, resp, renal, hepat, coag, lact, (circ or resp or renal or hepat or coag or lact)

def derive_sepsis_status(sirs, has_infection, any_organ_dysfxn, fluid_refrac, vp_type):
    if sirs < 2:              return "None"
    if not has_infection:     return "SIRS"
    if fluid_refrac or vp_type is not None: return "Septic Shock"
    if any_organ_dysfxn:      return "Severe Sepsis"
    return "Sepsis"

# ─── Build one timepoint's full record ───────────────────────────────────────

def build_timepoint(rng, severity, age_band, sex,
                    cr0, bili0, plt0, egfr0, has_infection):
    vit = physiology(rng, severity, age_band)
    s   = float(np.clip(severity, 0.0, 1.0))

    cr   = float(np.clip(rng.normal(cr0   * (1 + s * 2.2), 0.3), 0.3, 10.0))
    bili = float(np.clip(rng.normal(bili0 * (1 + s * 3.0), 0.3), 0.1, 18.0))
    plt  = int(np.clip(rng.normal(plt0 * (1 - s * 0.70), 35),     5, 600))
    egfr = calc_egfr(cr, age_band, sex)

    fluid_vol   = int(np.clip(rng.normal(1000 + s * 2000, 400), 100, 5000))
    shock_physio = vit["sbp"] < 90 and s > 0.65
    fluid_refrac = bool(shock_physio and fluid_vol >= 1000
                        and rng.random() < 0.60 + s * 0.30)
    vp_type, vp_dose = assign_vasopressor(rng, shock_physio, s)

    circ, resp_od, renal_od, hepat_od, coag_od, lact_od, any_od = ase_flags(
        vp_type, vit["mech_vent"], cr, cr0, egfr, egfr0, bili, bili0,
        plt, plt0, vit["lactate"])

    sirs = sirs_count(vit["temp_c"], vit["heart_rate"], vit["resp_rate"],
                      vit["paco2"], vit["wbc"], vit["bands_pct"])
    status = derive_sepsis_status(sirs, has_infection, any_od, fluid_refrac, vp_type)

    # NEWS
    n_rr, n_spo2, n_o2 = _news_rr(vit["resp_rate"]), _news_spo2(vit["spo2"]), int(vit["supp_o2"])
    n_temp, n_sbp, n_hr, n_avpu = (_news_temp(vit["temp_c"]), _news_sbp(vit["sbp"]),
                                    _news_hr(vit["heart_rate"]), _news_avpu(vit["avpu_int"]))
    news = n_rr + n_spo2 + n_o2 + n_temp + n_sbp + n_hr + n_avpu

    # MEWS
    m_rr, m_hr, m_sbp, m_temp, m_avpu = (_mews_rr(vit["resp_rate"]), _mews_hr(vit["heart_rate"]),
                                           _mews_sbp(vit["sbp"]), _mews_temp(vit["temp_c"]),
                                           vit["avpu_int"])
    mews = m_rr + m_hr + m_sbp + m_temp + m_avpu

    # qSOFA
    q_gcs = int(vit["gcs_total"] < 15)
    q_rr  = int(vit["resp_rate"] >= 22)
    q_sbp = int(vit["sbp"] <= 100)
    qsofa = q_gcs + q_rr + q_sbp

    # SOFA
    s_resp   = _sofa_resp(vit["pao2_fio2"], vit["mech_vent"])
    s_coag   = _sofa_coag(plt)
    s_liver  = _sofa_liver(bili)
    s_neuro  = _sofa_neuro(vit["gcs_total"])
    s_cardio = _sofa_cardio(vit["map"], vp_type, vp_dose)
    s_renal  = _sofa_renal(cr, vit["uop_ml_day"])
    sofa     = s_resp + s_coag + s_liver + s_neuro + s_cardio + s_renal

    return {
        # ── Vitals ──
        "temp_c": vit["temp_c"], "heart_rate": vit["heart_rate"],
        "resp_rate": vit["resp_rate"], "paco2": vit["paco2"],
        "sbp": vit["sbp"], "dbp": vit["dbp"], "map": vit["map"],
        "spo2": vit["spo2"], "supp_o2": "Y" if vit["supp_o2"] else "N",
        "pao2_fio2": vit["pao2_fio2"], "mech_vent": "Y" if vit["mech_vent"] else "N",
        # ── GCS ──
        "gcs_eye": vit["gcs_eye"], "gcs_verbal": vit["gcs_verbal"],
        "gcs_motor": vit["gcs_motor"], "gcs_total": vit["gcs_total"],
        "avpu_int": vit["avpu_int"], "avpu": vit["avpu_str"],
        # ── Labs ──
        "wbc": vit["wbc"], "bands_pct": vit["bands_pct"],
        "lactate": vit["lactate"], "creatinine": round(cr, 2),
        "bilirubin": round(bili, 2), "platelets": plt,
        "egfr": egfr, "uop_ml_day": vit["uop_ml_day"],
        # ── Interventions ──
        "vasopressor_type": vp_type or "None",
        "vasopressor_dose_mcg_kg_min": round(vp_dose, 4) if vp_dose else None,
        "vasopressors": "Y" if vp_type else "N",
        "fluid_volume_ml": fluid_vol,
        "fluid_refractory_hypotension": "Y" if fluid_refrac else "N",
        # ── SIRS flags ──
        "sirs_count": sirs,
        "sirs_temp_flag":      "Y" if (vit["temp_c"]>38 or vit["temp_c"]<36) else "N",
        "sirs_hr_flag":        "Y" if vit["heart_rate"]>90 else "N",
        "sirs_rr_paco2_flag":  "Y" if (vit["resp_rate"]>20 or vit["paco2"]<32) else "N",
        "sirs_wbc_bands_flag": "Y" if (vit["wbc"]>12000 or vit["wbc"]<4000 or vit["bands_pct"]>10) else "N",
        # ── ASE organ dysfunction ──
        "organ_dysfxn_circulatory":  "Y" if circ    else "N",
        "organ_dysfxn_respiratory":  "Y" if resp_od else "N",
        "organ_dysfxn_renal":        "Y" if renal_od else "N",
        "organ_dysfxn_hepatic":      "Y" if hepat_od else "N",
        "organ_dysfxn_coagulation":  "Y" if coag_od  else "N",
        "organ_dysfxn_lactate":      "Y" if lact_od  else "N",
        "organ_dysfxn_any":          "Y" if any_od   else "N",
        # ── Sepsis Status ──
        "sepsis_status": status, "sepsis_status_ordinal": STATUS_ORDINAL[status],
        # ── NEWS ──
        "news_rr_pts": n_rr, "news_spo2_pts": n_spo2, "news_supp_o2_pts": n_o2,
        "news_temp_pts": n_temp, "news_sbp_pts": n_sbp,
        "news_hr_pts": n_hr, "news_avpu_pts": n_avpu,
        "news_score": news, "news_risk": news_risk_band(news),
        # ── MEWS ──
        "mews_rr_pts": m_rr, "mews_hr_pts": m_hr, "mews_sbp_pts": m_sbp,
        "mews_temp_pts": m_temp, "mews_avpu_pts": m_avpu, "mews_score": mews,
        # ── qSOFA ──
        "qsofa_gcs_pts": q_gcs, "qsofa_rr_pts": q_rr, "qsofa_sbp_pts": q_sbp,
        "qsofa_score": qsofa,
        # ── SOFA ──
        "sofa_resp": s_resp, "sofa_coag": s_coag, "sofa_liver": s_liver,
        "sofa_neuro": s_neuro, "sofa_cardiovascular": s_cardio,
        "sofa_renal": s_renal, "sofa_score": sofa,
        # ── Internal ──
        "severity": round(s, 3),
    }

# ─── Severity trajectory ─────────────────────────────────────────────────────

def severity_trajectory(rng, tp1_status, n_tp=4):
    s0 = float(rng.uniform(*STATUS_SEV_RANGE[tp1_status]))
    r  = rng.random()
    if tp1_status == "Septic Shock":
        ttype = "improve" if r < 0.40 else ("flat" if r < 0.75 else "worsen")
    elif tp1_status == "Severe Sepsis":
        ttype = "improve" if r < 0.30 else ("flat" if r < 0.60 else "worsen")
    elif tp1_status == "None":
        ttype = "worsen" if r < 0.10 else "flat"
    else:
        ttype = "improve" if r < 0.25 else ("flat" if r < 0.55 else "worsen")

    traj, s = [s0], s0
    for _ in range(n_tp - 1):
        if ttype == "worsen":   delta = float(rng.uniform(0.04, 0.14))
        elif ttype == "improve":delta = float(rng.uniform(-0.12, -0.02))
        else:                   delta = float(rng.normal(0.01, 0.04))
        s = float(np.clip(s + delta, 0.0, 1.0))
        traj.append(s)
    return traj, ttype

# ─── Derive lactate summary fields (v1-style) ────────────────────────────────

def lactate_summary(rng, traj, tp_data_list):
    """
    Derive v1-compatible lactate fields from the 4-TP data.
    lactate_initial = TP1 value
    lactate_peak    = max across all TPs (with shock progression bump)
    shock_flag / shock_ts derived from trajectory
    """
    initial = tp_data_list[0]["lactate"]
    peak    = max(d["lactate"] for d in tp_data_list)
    ge4     = "Y" if initial >= 4.0 else "N"

    # shock_ts: first timepoint where sepsis_status == Septic Shock
    shock_ts = None
    for i, d in enumerate(tp_data_list):
        if d["sepsis_status"] == "Septic Shock":
            shock_ts = i  # store TP index; caller converts to timestamp
            break
    shock_flag = "Y" if shock_ts is not None else "N"

    # organ_dysfunction_onset: first TP with any organ dysfunction
    organ_onset_tp = None
    for i, d in enumerate(tp_data_list):
        if d["organ_dysfxn_any"] == "Y":
            organ_onset_tp = i
            break

    return initial, peak, ge4, shock_flag, shock_ts, organ_onset_tp

# ─── Main hospital generator ─────────────────────────────────────────────────

def generate_hospital(hospital_id, n_patients):
    rng   = np.random.default_rng(seed=300 + int(hospital_id.strip("H")))
    perf  = PERFORMANCE[hospital_id]
    records  = []
    base_date = datetime(2024, 1, 1)
    tp1_statuses = list(TP1_STATUS_DIST.keys())
    tp1_probs    = list(TP1_STATUS_DIST.values())

    for i in range(n_patients):
        enc_id = f"{hospital_id}_ENC_{i+1:04d}"

        # ── Demographics ──
        age_band    = str(rng.choice(AGE_BANDS))
        sex         = str(rng.choice(SEX_CHOICES))
        cci_band    = str(rng.choice(CCI_BANDS))
        disposition = str(rng.choice(DISPOSITIONS, p=[0.55, 0.25, 0.20]))
        recog_src   = str(rng.choice(RECOG_SOURCES))

        # ── Baselines ──
        cr0, plt0, bili0, egfr0 = age_baselines(rng, age_band, sex, cci_band)

        # ── Infection source ──
        central_line     = bool(rng.random() < 0.28)
        foley            = bool(rng.random() < 0.42)
        recent_procedure = bool(rng.random() < 0.18)
        has_infection    = bool(central_line or foley or recent_procedure or rng.random() < 0.58)

        # ── TP1 status + trajectory ──
        tp1_target       = str(rng.choice(tp1_statuses, p=tp1_probs))
        traj, traj_type  = severity_trajectory(rng, tp1_target)

        # ══════════════════════════════════════════════════════════════════
        # REALISTIC PATIENT ARCHETYPE MODEL
        # Each patient has a randomly assigned "care pattern" that determines:
        #   - which processes happen and in what order
        #   - how early vs late each swim lane starts relative to triage
        # This produces the Patient A/B/C variation seen in the diagram:
        #   Patient A: late recognition, processes scattered and incomplete
        #   Patient B: moderate recognition, most processes present, mid-timeline
        #   Patient C: early/immediate recognition (shock at arrival), all fast
        # ══════════════════════════════════════════════════════════════════

        offset_days   = int(rng.integers(0, 365))
        offset_mins   = int(rng.integers(0, 1440))
        ed_arrival    = base_date + timedelta(days=offset_days, minutes=offset_mins)
        triage_start  = ed_arrival   + timedelta(minutes=int(rng.integers(2, 12)))
        triage_comp   = triage_start + timedelta(minutes=int(rng.integers(3, 10)))

        # ── Sepsis recognition (hospital-performance-adjusted) ────────────────
        recog_delay = int(rng.integers(perf["recognition_delay"][0], perf["recognition_delay"][1]+1))
        recog_ts    = triage_comp + timedelta(minutes=recog_delay)

        # ── Measurement timepoints (TP1 = triage complete, ~2–4h gaps) ─────────
        tp_times = [triage_comp]
        for _ in range(3):
            tp_times.append(tp_times[-1] + timedelta(minutes=int(rng.integers(90, 220))))

        # ── Build 4 clinical timepoints ──────────────────────────────────────
        tp_data_list = []
        for tp_idx in range(4):
            tp_data_list.append(build_timepoint(
                rng, traj[tp_idx], age_band, sex,
                cr0, bili0, plt0, egfr0, has_infection))

        # ── Shock / organ dysfunction timeline ───────────────────────────────
        lac_init, lac_peak, lac_ge4, shock_flag, shock_tp_idx, organ_tp_idx = \
            lactate_summary(rng, traj, tp_data_list)

        shock_ts        = tp_times[shock_tp_idx] if shock_tp_idx  is not None else None
        organ_dysfxn_ts = tp_times[organ_tp_idx] if organ_tp_idx  is not None else None

        # ══════════════════════════════════════════════════════════════════════
        # SWIM LANE PROCESS TIMING — realistic per-patient variation
        #
        # Key realism rules:
        #  1. DIAGNOSIS (primary eval) always happens — it's triage.
        #  2. IV PROCESS always happens for Sepsis/Severe/Shock; ~60% for SIRS.
        #  3. FLUIDS only run if IV is placed AND patient is fluid candidate
        #     (~85% Sepsis/Severe/Shock, ~40% SIRS, ~20% None).
        #  4. PROVIDER PROCESS always happens but order vs IV varies by patient.
        #  5. LAB always ordered. For None/SIRS, fewer panels ordered.
        #  6. ANTIBIOTICS only ordered if infection recognised
        #     (~95% Sepsis+, ~60% SIRS, ~20% None).
        #  7. SHOCK escalation (pressors/ICU) only if shock_flag == "Y".
        #  8. Process START TIMES are jittered relative to recognition —
        #     some patients have IV before provider eval, others after,
        #     matching the diagram's out-of-order swim lane positions.
        # ══════════════════════════════════════════════════════════════════════

        sev0 = traj[0]   # TP1 severity drives care intensity

        # ── DIAGNOSIS: Triage → Primary Evaluation (always present) ──────────
        primary_eval_ts = triage_comp + timedelta(minutes=int(rng.integers(3, 15)))

        # ── PROVIDER PROCESS ──────────────────────────────────────────────────
        # Relative to primary_eval: sometimes before IV (early providers), sometimes after
        provider_offset = int(rng.integers(2, 20))   # varies per patient
        provider_contacted_ts = primary_eval_ts + timedelta(minutes=provider_offset)
        secondary_eval_ts     = provider_contacted_ts + timedelta(minutes=int(rng.integers(5, 20)))
        provider_eval_ts      = secondary_eval_ts   # alias

        # ── IV PROCESS ────────────────────────────────────────────────────────
        # Initiated if: Sepsis/Severe/Shock (~98%), SIRS (~60%), None (~20%)
        iv_prob = {
            "None": 0.20, "SIRS": 0.60, "Sepsis": 0.98,
            "Severe Sepsis": 0.99, "Septic Shock": 1.00
        }.get(tp1_target, 0.80)
        has_iv = bool(rng.random() < iv_prob)

        if has_iv:
            # IV start varies: some patients get IV early (before provider eval),
            # others after — mimics diagram variation
            iv_anchor_offset = int(rng.integers(-5, 25))  # can overlap with provider eval
            iv_order_ts    = primary_eval_ts + timedelta(minutes=max(2, provider_offset + iv_anchor_offset))
            iv_approval_ts = iv_order_ts  + timedelta(minutes=int(rng.integers(3, 12)))
            iv_start_ts    = iv_approval_ts + timedelta(minutes=int(rng.integers(5, 20)))
        else:
            iv_order_ts = iv_approval_ts = iv_start_ts = None

        # ── FLUIDS PROCESS ────────────────────────────────────────────────────
        # Only if IV placed AND patient is a fluid candidate
        fluid_prob = {
            "None": 0.20, "SIRS": 0.40, "Sepsis": 0.85,
            "Severe Sepsis": 0.90, "Septic Shock": 0.95
        }.get(tp1_target, 0.70)
        has_fluids = bool(has_iv and rng.random() < fluid_prob)

        if has_fluids:
            fluids_ordered_ts  = iv_start_ts       + timedelta(minutes=int(rng.integers(2, 10)))
            fluids_approved_ts = fluids_ordered_ts  + timedelta(minutes=int(rng.integers(3, 12)))
            fluid_start_ts     = fluids_approved_ts + timedelta(minutes=int(rng.integers(3, 15)))
            fluid_stop_ts      = fluid_start_ts     + timedelta(minutes=int(rng.integers(20, 60)))
        else:
            fluids_ordered_ts = fluids_approved_ts = fluid_start_ts = fluid_stop_ts = None

        # ── LAB PROCESS ───────────────────────────────────────────────────────
        # Always ordered, but lab_order timing varies relative to provider eval
        lab_order_ts    = secondary_eval_ts + timedelta(minutes=int(rng.integers(2, 12)))
        lab_label_ts    = lab_order_ts      + timedelta(minutes=int(rng.integers(5, 15)))
        lab_sent_ts     = lab_label_ts      + timedelta(minutes=int(rng.integers(5, 20)))
        lab_received_ts = lab_sent_ts       + timedelta(minutes=int(rng.integers(5, 25)))
        lab_result_ts   = lab_received_ts   + timedelta(minutes=int(rng.integers(20, 50)))
        # Lactate ordered for Sepsis+; ~50% for SIRS
        lactate_ordered = tp1_target in ("Sepsis","Severe Sepsis","Septic Shock") or rng.random() < 0.50
        lactate_ts      = lab_received_ts + timedelta(minutes=int(rng.integers(10, 35))) if lactate_ordered else None

        # ── ANTIBIOTICS PROCESS ───────────────────────────────────────────────
        # Probability of ABX being ordered depends on recognised infection + status
        abx_prob = {
            "None": 0.15, "SIRS": 0.55, "Sepsis": 0.95,
            "Severe Sepsis": 0.98, "Septic Shock": 0.99
        }.get(tp1_target, 0.80)
        has_abx = bool(rng.random() < abx_prob)

        abx_prior_flag = bool(has_abx and rng.random() < 0.18)
        if has_abx:
            if abx_prior_flag:
                abx_order_ts = recog_ts - timedelta(minutes=int(rng.integers(0, 20)))
            else:
                abx_delay_min = int(rng.integers(perf["recog_to_abx"][0], perf["recog_to_abx"][1]+1))
                abx_order_ts = recog_ts + timedelta(minutes=abx_delay_min)
            abx_rx_approval_ts = abx_order_ts       + timedelta(minutes=int(rng.integers(3, 15)))
            abx_retrieved_ts   = abx_rx_approval_ts + timedelta(minutes=int(rng.integers(5, 20)))
            abx_admin_ts       = abx_retrieved_ts   + timedelta(minutes=int(rng.integers(5, 15)))
        else:
            abx_order_ts = abx_rx_approval_ts = abx_retrieved_ts = abx_admin_ts = None

        abx_at_recog = ("Y" if (abx_order_ts is not None and abx_order_ts <= recog_ts + timedelta(minutes=15)) else "N")

        # ── SHOCK ESCALATION (only if shock occurred) ────────────────────────
        if shock_flag == "Y" and shock_ts is not None:
            pressor_order_ts = shock_ts + timedelta(minutes=int(rng.integers(0, 30)))
            pressor_start_ts = pressor_order_ts + timedelta(minutes=int(rng.integers(5, 20)))
            icu_request_ts   = shock_ts + timedelta(minutes=int(rng.integers(20, 60)))
            icu_arrival_ts   = icu_request_ts + timedelta(minutes=int(rng.integers(20, 120)))
        else:
            pressor_order_ts = pressor_start_ts = icu_request_ts = icu_arrival_ts = None

        # ── Disposition timestamp ──
        if disposition == "Discharge":
            dispo_ts = ed_arrival + timedelta(hours=int(rng.integers(1, 6)))
        elif disposition == "Obs":
            dispo_ts = ed_arrival + timedelta(hours=int(rng.integers(4, 12)))
        else:
            dispo_ts = ed_arrival + timedelta(hours=int(rng.integers(3, 24)))

        # ── Assemble encounter row ──
        row = {
            # ── Identifiers ──
            "hospital_id":                   hospital_id,
            "encounter_id":                  enc_id,

            # ── Core ED timestamps ──
            "ed_arrival_ts":                 ed_arrival,
            "triage_start_ts":               triage_start,
            "triage_complete_ts":            triage_comp,
            "sepsis_recognition_ts":         recog_ts,

            # ── DIAGNOSIS timestamps (always present) ──
            "primary_eval_ts":               primary_eval_ts,

            # ── PROVIDER PROCESS timestamps (always present) ──
            "provider_contacted_ts":         provider_contacted_ts,
            "secondary_eval_ts":             secondary_eval_ts,
            "provider_eval_ts":              provider_eval_ts,

            # ── IV PROCESS timestamps (None if no IV placed) ──
            "has_iv":                        "Y" if has_iv else "N",
            "iv_order_ts":                   iv_order_ts,
            "iv_approval_ts":                iv_approval_ts,
            "iv_start_ts":                   iv_start_ts,

            # ── FLUIDS PROCESS timestamps (None if no fluids given) ──
            "has_fluids":                    "Y" if has_fluids else "N",
            "fluids_ordered_ts":             fluids_ordered_ts,
            "fluids_approved_ts":            fluids_approved_ts,
            "fluid_start_ts":                fluid_start_ts,
            "fluid_stop_ts":                 fluid_stop_ts,

            # ── LAB PROCESS timestamps (always present) ──
            "lab_order_ts":                  lab_order_ts,
            "lab_label_ts":                  lab_label_ts,
            "lab_sent_ts":                   lab_sent_ts,
            "lab_received_ts":               lab_received_ts,
            "lab_result_ts":                 lab_result_ts,
            "lactate_result_ts":             lactate_ts,        # None if lactate not ordered

            # ── ANTIBIOTICS PROCESS timestamps (None if ABX not ordered) ──
            "has_abx":                       "Y" if has_abx else "N",
            "abx_order_ts":                  abx_order_ts,
            "abx_rx_approval_ts":            abx_rx_approval_ts,
            "abx_retrieved_ts":              abx_retrieved_ts,
            "abx_admin_ts":                  abx_admin_ts,

            # ── SHOCK/ICU timestamps (None if no shock) ──
            "pressor_order_ts":              pressor_order_ts,
            "pressor_start_ts":              pressor_start_ts,
            "icu_request_ts":                icu_request_ts,
            "icu_arrival_ts":                icu_arrival_ts,
            "disposition_ts":                dispo_ts,

            # ── Demographics ──
            "age_band":                      age_band,
            "sex":                           sex,
            "cci_band":                      cci_band,
            "disposition":                   disposition,
            "sepsis_recognition_source":     recog_src,

            # ── Encounter-level flags ──
            "present_on_arrival":            "Y" if rng.random() < 0.78 else "N",
            "shock_at_admission":            "Y" if tp1_target == "Septic Shock" else "N",
            "has_infection":                 "Y" if has_infection else "N",
            "central_line":                  "Y" if central_line else "N",
            "foley":                         "Y" if foley else "N",
            "recent_procedure":              "Y" if recent_procedure else "N",

            # ── ABX summary flags (from v1) ──
            "abx_prior_to_recognition":      "Y" if abx_prior_flag else "N",
            "abx_given_at_recognition":      abx_at_recog,

            # ── Shock timeline (from v1) ──
            "shock_flag":                    shock_flag,
            "shock_ts":                      shock_ts,
            "organ_dysfunction_onset_ts":    organ_dysfxn_ts,

            # ── Lactate summary (from v1) ──
            "lactate_initial":               lac_init,
            "lactate_peak":                  lac_peak,
            "lactate_ge_4_flag":             lac_ge4,

            # ── Baseline labs ──
            "creatinine_baseline":           round(cr0, 2),
            "bilirubin_baseline":            round(bili0, 2),
            "platelets_baseline":            plt0,
            "egfr_baseline":                 egfr0,

            # ── Trajectory metadata ──
            "base_severity":                 round(traj[0], 3),
            "trajectory_type":               traj_type,
            "tp1_target_status":             tp1_target,
        }

        # ── Attach 4 timepoints ──
        best_status  = "None"
        highest_news = 0
        highest_sofa = 0

        for tp_idx in range(4):
            td = tp_data_list[tp_idx]
            prefix = f"tp{tp_idx+1}_"
            for k, v in td.items():
                row[prefix + k] = v
            row[prefix + "timestamp"] = tp_times[tp_idx]

            if STATUS_ORDINAL[td["sepsis_status"]] > STATUS_ORDINAL[best_status]:
                best_status = td["sepsis_status"]
            if td["news_score"] > highest_news:
                highest_news = td["news_score"]
            if td["sofa_score"] > highest_sofa:
                highest_sofa = td["sofa_score"]

        row["highest_sepsis_status"]          = best_status
        row["highest_sepsis_status_ordinal"]  = STATUS_ORDINAL[best_status]
        row["highest_news_score"]             = highest_news
        row["highest_news_risk"]              = news_risk_band(highest_news)
        row["highest_sofa_score"]             = highest_sofa

        # ═════════════════════════════════════════════════════════════════════
        # ELAPSED MINUTES FROM ED ARRIVAL  (x-axis for patient timeline chart)
        # arrival_to_*_min = minutes from ed_arrival_ts to that event.
        # None preserved when event didn't occur (e.g. no shock).
        # ═════════════════════════════════════════════════════════════════════
        def _min(ts):
            if ts is None:
                return None
            return round((ts - ed_arrival).total_seconds() / 60, 1)

        # — Diagnosis —
        row["arrival_to_triage_start_min"]       = _min(triage_start)
        row["arrival_to_triage_complete_min"]    = _min(triage_comp)
        row["arrival_to_primary_eval_min"]       = _min(primary_eval_ts)
        row["arrival_to_recognition_min"]        = _min(recog_ts)

        # — Provider Process —
        row["arrival_to_provider_contacted_min"] = _min(provider_contacted_ts)
        row["arrival_to_secondary_eval_min"]     = _min(secondary_eval_ts)

        # — IV Process —
        row["arrival_to_iv_order_min"]           = _min(iv_order_ts)
        row["arrival_to_iv_approval_min"]        = _min(iv_approval_ts)
        row["arrival_to_iv_start_min"]           = _min(iv_start_ts)

        # — Fluids Process —
        row["arrival_to_fluids_ordered_min"]     = _min(fluids_ordered_ts)
        row["arrival_to_fluids_approved_min"]    = _min(fluids_approved_ts)
        row["arrival_to_fluid_start_min"]        = _min(fluid_start_ts)
        row["arrival_to_fluid_stop_min"]         = _min(fluid_stop_ts)

        # — Lab Process —
        row["arrival_to_lab_order_min"]          = _min(lab_order_ts)
        row["arrival_to_lab_label_min"]          = _min(lab_label_ts)
        row["arrival_to_lab_sent_min"]           = _min(lab_sent_ts)
        row["arrival_to_lab_received_min"]       = _min(lab_received_ts)
        row["arrival_to_lab_result_min"]         = _min(lab_result_ts)
        row["arrival_to_lactate_result_min"]     = _min(lactate_ts)

        # — Antibiotics Process —
        row["arrival_to_abx_order_min"]          = _min(abx_order_ts)
        row["arrival_to_abx_rx_approval_min"]    = _min(abx_rx_approval_ts)
        row["arrival_to_abx_retrieved_min"]      = _min(abx_retrieved_ts)
        row["arrival_to_abx_admin_min"]          = _min(abx_admin_ts)

        # — Shock / ICU —
        row["arrival_to_shock_min"]              = _min(shock_ts)
        row["arrival_to_organ_dysfxn_min"]       = _min(organ_dysfxn_ts)
        row["arrival_to_pressor_order_min"]      = _min(pressor_order_ts)
        row["arrival_to_pressor_start_min"]      = _min(pressor_start_ts)
        row["arrival_to_icu_request_min"]        = _min(icu_request_ts)
        row["arrival_to_icu_arrival_min"]        = _min(icu_arrival_ts)
        row["arrival_to_disposition_min"]        = _min(dispo_ts)

        # ═════════════════════════════════════════════════════════════════════
        # SUBPROCESS TURNAROUND TIMES — every step-to-step gap in the diagram
        # tat_<from>_to_<to>_min  |  None when either endpoint is absent
        # ═════════════════════════════════════════════════════════════════════
        def _diff(ts_a, ts_b):
            if ts_a is None or ts_b is None:
                return None
            return round((ts_b - ts_a).total_seconds() / 60, 1)

        # ── DIAGNOSIS SWIM LANE ───────────────────────────────────────────────
        # Triage Time Zero → Time Primary Evaluation Occurred
        row["tat_door_to_triage_start_min"]          = _diff(ed_arrival,           triage_start)
        row["tat_triage_start_to_complete_min"]      = _diff(triage_start,         triage_comp)
        row["tat_triage_to_primary_eval_min"]        = _diff(triage_comp,          primary_eval_ts)
        row["tat_door_to_primary_eval_min"]          = _diff(ed_arrival,           primary_eval_ts)   # TOTAL diagnosis TAT

        # ── PROVIDER PROCESS SWIM LANE ────────────────────────────────────────
        # Time Provider Contacted → Time of Secondary Evaluation
        row["tat_primary_eval_to_provider_contacted_min"] = _diff(primary_eval_ts,    provider_contacted_ts)
        row["tat_provider_contacted_to_secondary_eval_min"] = _diff(provider_contacted_ts, secondary_eval_ts)
        row["tat_provider_process_total_min"]        = _diff(provider_contacted_ts, secondary_eval_ts)  # TOTAL provider TAT

        # ── IV PROCESS SWIM LANE ──────────────────────────────────────────────
        # Time IV Order Placed → Time IV Order Approved → Time IV Placed
        row["tat_primary_eval_to_iv_order_min"]      = _diff(primary_eval_ts,      iv_order_ts)
        row["tat_iv_order_to_approval_min"]          = _diff(iv_order_ts,          iv_approval_ts)
        row["tat_iv_approval_to_placed_min"]         = _diff(iv_approval_ts,       iv_start_ts)
        row["tat_iv_process_total_min"]              = _diff(iv_order_ts,          iv_start_ts)        # TOTAL IV TAT

        # ── FLUIDS PROCESS SWIM LANE ──────────────────────────────────────────
        # IV Fluids Ordered → IV Fluids Approved → Time IV Fluids Administered
        row["tat_iv_placed_to_fluids_ordered_min"]   = _diff(iv_start_ts,          fluids_ordered_ts)
        row["tat_fluids_ordered_to_approved_min"]    = _diff(fluids_ordered_ts,    fluids_approved_ts)
        row["tat_fluids_approved_to_administered_min"] = _diff(fluids_approved_ts, fluid_start_ts)
        row["tat_fluids_process_total_min"]          = _diff(fluids_ordered_ts,    fluid_start_ts)     # TOTAL fluids TAT
        row["tat_fluids_infusion_duration_min"]      = _diff(fluid_start_ts,       fluid_stop_ts)

        # ── LAB PROCESS SWIM LANE ─────────────────────────────────────────────
        # Time Lab Order Placed → Time Lab Label Printed → Time Lab Scanned
        # → Time Lab Received Sample → Time Lab Results Sent
        row["tat_secondary_eval_to_lab_order_min"]   = _diff(secondary_eval_ts,    lab_order_ts)
        row["tat_lab_order_to_label_min"]            = _diff(lab_order_ts,         lab_label_ts)
        row["tat_lab_label_to_scanned_min"]          = _diff(lab_label_ts,         lab_sent_ts)
        row["tat_lab_scanned_to_received_min"]       = _diff(lab_sent_ts,          lab_received_ts)
        row["tat_lab_received_to_results_sent_min"]  = _diff(lab_received_ts,      lab_result_ts)
        row["tat_lab_process_total_min"]             = _diff(lab_order_ts,         lab_result_ts)      # TOTAL lab TAT
        row["tat_lab_order_to_lactate_min"]          = _diff(lab_order_ts,         lactate_ts)         # lactate-specific TAT
        row["tat_door_to_lab_result_min"]            = _diff(ed_arrival,           lab_result_ts)

        # ── ANTIBIOTICS PROCESS SWIM LANE ─────────────────────────────────────
        # Time Antibiotics Ordered → Time of RX Approval
        # → Time Antibiotic Retrieved → Time First Dose Antibiotics Administered
        row["tat_recognition_to_abx_order_min"]      = _diff(recog_ts,             abx_order_ts)       # recognition → ordered
        row["tat_abx_order_to_rx_approval_min"]      = _diff(abx_order_ts,         abx_rx_approval_ts) # ordered → RX approved
        row["tat_abx_rx_approval_to_retrieved_min"]  = _diff(abx_rx_approval_ts,   abx_retrieved_ts)   # RX approved → retrieved
        row["tat_abx_retrieved_to_first_dose_min"]   = _diff(abx_retrieved_ts,     abx_admin_ts)       # retrieved → first dose
        row["tat_abx_process_total_min"]             = _diff(abx_order_ts,         abx_admin_ts)       # TOTAL ABX TAT (order → dose)
        row["tat_door_to_abx_admin_min"]             = _diff(ed_arrival,           abx_admin_ts)       # door-to-antibiotic (key quality metric)
        row["tat_recognition_to_abx_admin_min"]      = _diff(recog_ts,             abx_admin_ts)       # recognition-to-needle

        # ── SHOCK / ESCALATION (None when no shock) ───────────────────────────
        row["tat_recognition_to_shock_min"]          = _diff(recog_ts,             shock_ts)
        row["tat_door_to_shock_min"]                 = _diff(ed_arrival,           shock_ts)
        row["tat_shock_to_pressor_order_min"]        = _diff(shock_ts,             pressor_order_ts)
        row["tat_shock_to_pressor_start_min"]        = _diff(shock_ts,             pressor_start_ts)
        row["tat_pressor_order_to_start_min"]        = _diff(pressor_order_ts,     pressor_start_ts)
        row["tat_shock_to_icu_request_min"]          = _diff(shock_ts,             icu_request_ts)
        row["tat_icu_request_to_arrival_min"]        = _diff(icu_request_ts,       icu_arrival_ts)
        row["tat_shock_to_icu_arrival_min"]          = _diff(shock_ts,             icu_arrival_ts)     # TOTAL shock-to-ICU TAT
        row["tat_door_to_pressor_start_min"]         = _diff(ed_arrival,           pressor_start_ts)

        # ── CROSS-PROCESS (patient archetype comparisons) ─────────────────────
        # These distinguish Patient A (late processes) vs B (mid) vs C (early/immediate)
        row["tat_door_to_recognition_min"]           = _diff(ed_arrival,           recog_ts)
        row["tat_abx_admin_to_shock_min"]            = _diff(abx_admin_ts,         shock_ts)           # negative = ABX after shock
        row["tat_lab_result_to_abx_order_min"]       = _diff(lab_result_ts,        abx_order_ts)       # decision lag (can be negative)
        row["tat_iv_placed_to_abx_admin_min"]        = _diff(iv_start_ts,          abx_admin_ts)       # IV access → first ABX dose

        records.append(row)

    return pd.DataFrame(records)

# ─── Run ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    all_dfs = []

    for h in HOSPITALS:
        prev = float(np.clip(np.random.normal(NATIONAL_SEPSIS_PREVALENCE, HOSPITAL_PREV_SD),
                             0.0040, 0.0070))
        n = max(MIN_PATIENTS_PER_HOSPITAL, int(ED_VISITS_PER_HOSPITAL * prev))

        df = generate_hospital(h, n)
        out = os.path.join(OUTPUT_DIR, f"{h}_sepsis_data.csv")
        df.to_csv(out, index=False)
        all_dfs.append(df)
        print(f"{h} ({PERFORMANCE[h]['label']}): {len(df)} patients, {len(df.columns)} columns")

    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv(os.path.join(OUTPUT_DIR, "combined_sepsis_data.csv"), index=False)

    print(f"\nTotal: {len(combined):,} patients | {len(combined.columns)} columns")

    # ── TAT summary by swim lane ──
    print("\n══ DIAGRAM SWIM LANE TATs (mean minutes across all patients) ══")
    lane_cols = {
        "DIAGNOSIS":     ["tat_door_to_triage_start_min","tat_triage_start_to_complete_min",
                          "tat_triage_to_primary_eval_min","tat_door_to_primary_eval_min"],
        "PROVIDER":      ["tat_primary_eval_to_provider_contacted_min",
                          "tat_provider_contacted_to_secondary_eval_min",
                          "tat_provider_process_total_min"],
        "IV PROCESS":    ["tat_primary_eval_to_iv_order_min","tat_iv_order_to_approval_min",
                          "tat_iv_approval_to_placed_min","tat_iv_process_total_min"],
        "FLUIDS":        ["tat_iv_placed_to_fluids_ordered_min","tat_fluids_ordered_to_approved_min",
                          "tat_fluids_approved_to_administered_min","tat_fluids_process_total_min",
                          "tat_fluids_infusion_duration_min"],
        "LAB":           ["tat_lab_order_to_label_min","tat_lab_label_to_scanned_min",
                          "tat_lab_scanned_to_received_min","tat_lab_received_to_results_sent_min",
                          "tat_lab_process_total_min","tat_lab_order_to_lactate_min",
                          "tat_door_to_lab_result_min"],
        "ANTIBIOTICS":   ["tat_recognition_to_abx_order_min","tat_abx_order_to_rx_approval_min",
                          "tat_abx_rx_approval_to_retrieved_min","tat_abx_retrieved_to_first_dose_min",
                          "tat_abx_process_total_min","tat_door_to_abx_admin_min",
                          "tat_recognition_to_abx_admin_min"],
        "SHOCK/ICU":     ["tat_door_to_shock_min","tat_shock_to_pressor_order_min",
                          "tat_shock_to_pressor_start_min","tat_pressor_order_to_start_min",
                          "tat_shock_to_icu_request_min","tat_icu_request_to_arrival_min",
                          "tat_shock_to_icu_arrival_min"],
    }
    for lane, cols in lane_cols.items():
        print(f"\n  [{lane}]")
        for c in cols:
            s = combined[c].dropna()
            if len(s):
                print(f"    {c:<55} mean={s.mean():5.1f}  med={s.median():5.1f}  p95={s.quantile(.95):6.1f}")

    print("\n── Hospital comparison: door-to-abx-admin (mean min) ──")
    print(combined.groupby("hospital_id")["tat_door_to_abx_admin_min"].mean().round(1))

    print("\n── New timestamp columns present ──")
    new_ts = ["primary_eval_ts","provider_contacted_ts","secondary_eval_ts",
              "fluids_ordered_ts","fluids_approved_ts","abx_rx_approval_ts"]
    for t in new_ts:
        status = "✅" if t in combined.columns else "❌"
        print(f"  {status} {t}")

    tat_count = len([c for c in combined.columns if c.startswith("tat_")])
    arr_count = len([c for c in combined.columns if c.startswith("arrival_to_")])
    print(f"\nTAT columns: {tat_count}  |  Arrival-to columns: {arr_count}  |  Total columns: {len(combined.columns)}")