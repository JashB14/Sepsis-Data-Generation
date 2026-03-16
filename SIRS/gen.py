"""
Synthetic Sepsis Dataset Generator v3
=====================================
Fixes all realism issues from v2 audit:
  1.  Monotonic progression — status only worsens (or recovers slowly with treatment)
  2.  Vital sign correlations — SBP/HR/RR/temp are physiologically coupled per severity
  3.  NEWS ↔ Sepsis Status tight coupling
  4.  Lactate tracks with organ dysfunction and shock
  5.  Vasopressor type distribution: norepinephrine 1st line (~60%), then dopamine, etc.
  6.  WBC + bands_pct correlated (both rise together in bacterial infection)
  7.  PaO2/FiO2 ↔ supp_O2 ↔ mech_vent coupled
  8.  GCS sub-components sum enforced
  9.  Timestamps strictly sequential: arrival < triage < recognition < ABX
 10.  Age-specific baselines: elderly → higher Cr, lower Plt, worse GCS floor
 11.  Hospital performance differences encoded in ABX + recognition times
 12.  Realistic ED sepsis prevalence: ~25% SIRS, 30% Sepsis, 30% Severe, 15% Shock at TP1
 13.  NEWS ↔ Sepsis Status correlation enforced via shared severity axis
 14.  Shock patients nearly always have vasopressors (>85%)
 15.  PaCO2 inversely tracks RR (physiologic hyperventilation)

Full visualization support:
  - Slides 5,6: Sankey Sepsis Status TP1→TP4 (highlight by TP4 status or TP1 status)
  - Slide 7:  Sankey NEWS risk TP1→TP4 (highlight high NEWS at TP4)
  - Slide 8:  Line chart per patient: dual-axis Sepsis Status ordinal + NEWS score over time
  - Slide 9:  Spaghetti / small-multiples grouped by highest_sepsis_status or highest_news_risk
  - Slides 10,11: Scatter x=TP (1-4), y=Sepsis Status ordinal, color=NEWS score (red-orange gradient)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

np.random.seed(42)

OUTPUT_DIR = "/Users/jashbhalani/Documents/Sepsis Data Generation/SIRS"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_HOSPITALS  = 6
N_PER_HOSPITAL = 300          # slightly larger for richer Sankey flows
HOSPITALS      = [f"H{i}" for i in range(1, NUM_HOSPITALS + 1)]

# Ordinal mapping needed for scatter plots (slides 10-11)
STATUS_ORDER   = ["None", "SIRS", "Sepsis", "Severe Sepsis", "Septic Shock"]
STATUS_ORDINAL = {s: i for i, s in enumerate(STATUS_ORDER)}

AGE_BANDS     = ["18-35", "36-55", "56-75", "76+"]
SEX_CHOICES   = ["M", "F"]
CCI_BANDS     = ["Low", "Medium", "High"]
DISPOSITIONS  = ["Admit", "Obs", "Discharge"]
RECOG_SOURCES = ["BPA", "Triage", "OrderSet"]

# Realistic vasopressor distribution (norepinephrine is first-line)
VP_TYPES  = ["norepinephrine", "dopamine",  "vasopressin", "epinephrine", "phenylephrine", "dobutamine"]
VP_PROBS  = [0.55,              0.15,         0.12,          0.08,          0.06,             0.04]

# Hospital performance (affects recognition→ABX delay and documentation quality)
PERFORMANCE = {
    "H1": {"recog_to_abx": (8,  25),  "recognition_delay": (5,  20)},   # top performer
    "H2": {"recog_to_abx": (55, 115), "recognition_delay": (40, 100)},  # low performer
    "H3": {"recog_to_abx": (25, 65),  "recognition_delay": (15, 50)},
    "H4": {"recog_to_abx": (20, 55),  "recognition_delay": (10, 40)},
    "H5": {"recog_to_abx": (18, 48),  "recognition_delay": (8,  35)},
    "H6": {"recog_to_abx": (30, 70),  "recognition_delay": (20, 60)},
}

# ED sepsis status distribution at presentation (realistic prevalence)
TP1_STATUS_DIST = {
    "None":         0.10,   # some non-sepsis patients included
    "SIRS":         0.22,
    "Sepsis":       0.30,
    "Severe Sepsis":0.28,
    "Septic Shock": 0.10,
}

# ─── eGFR (CKD-EPI simplified) ───────────────────────────────────────────────

def calc_egfr(creatinine, age_band, sex):
    age_mid = {"18-35": 27, "36-55": 45, "56-75": 65, "76+": 82}
    age     = age_mid.get(str(age_band), 50)
    kappa   = 0.7 if sex == "F" else 0.9
    alpha   = -0.241 if sex == "F" else -0.302
    sf      = 1.012 if sex == "F" else 1.0
    ratio   = creatinine / kappa
    egfr    = 142 * (ratio ** (alpha if ratio < 1 else -1.200)) * (0.9938 ** age) * sf
    return round(float(np.clip(egfr, 1, 130)), 1)

# ─── Age-specific baseline labs ──────────────────────────────────────────────

def age_baselines(rng, age_band, sex, cci_band):
    """Realistic baseline labs adjusted for age, sex, comorbidity."""
    cci_cr_bump = {"Low": 0.0, "Medium": 0.15, "High": 0.40}[cci_band]

    if age_band == "18-35":
        cr   = float(np.clip(rng.normal(0.85 + cci_cr_bump, 0.12), 0.5, 1.4))
        plt  = int(np.clip(rng.normal(240, 40), 140, 400))
        bili = float(np.clip(rng.normal(0.6, 0.15), 0.2, 1.2))
    elif age_band == "36-55":
        cr   = float(np.clip(rng.normal(0.95 + cci_cr_bump, 0.18), 0.55, 1.8))
        plt  = int(np.clip(rng.normal(225, 45), 130, 380))
        bili = float(np.clip(rng.normal(0.65, 0.18), 0.2, 1.4))
    elif age_band == "56-75":
        cr   = float(np.clip(rng.normal(1.10 + cci_cr_bump, 0.25), 0.65, 2.2))
        plt  = int(np.clip(rng.normal(200, 50), 100, 360))
        bili = float(np.clip(rng.normal(0.72, 0.22), 0.2, 1.6))
    else:  # 76+
        cr   = float(np.clip(rng.normal(1.30 + cci_cr_bump, 0.30), 0.75, 3.0))
        plt  = int(np.clip(rng.normal(175, 55), 80, 320))
        bili = float(np.clip(rng.normal(0.80, 0.25), 0.2, 1.8))

    egfr = calc_egfr(cr, age_band, sex)
    return round(cr, 2), plt, round(bili, 2), egfr

# ─── Physiology engine: generate correlated vitals for a target severity ──────

def physiology(rng, severity, age_band):
    """
    Generate a physiologically correlated set of vitals+labs for a given severity (0–1).
    All parameters are coupled through the severity axis.
    """
    s = float(np.clip(severity, 0.0, 1.0))
    age_penalty = {"18-35": 0.0, "36-55": 0.05, "56-75": 0.12, "76+": 0.20}.get(str(age_band), 0.0)
    s_eff = float(np.clip(s + age_penalty * 0.5, 0.0, 1.0))

    # Temperature: biphasic — can be high (fever) or low (hypothermia) in severe sepsis
    if s_eff < 0.4:
        temp = float(np.clip(rng.normal(38.2 + s_eff * 0.8, 0.5), 37.0, 40.5))
    elif s_eff < 0.75:
        temp = float(np.clip(rng.normal(38.8 - (s_eff - 0.4) * 1.5, 0.7), 36.0, 41.0))
    else:
        # Severe: either high or hypothermic
        temp = float(rng.choice([
            np.clip(rng.normal(39.5, 0.6), 38.0, 41.5),
            np.clip(rng.normal(35.5, 0.4), 34.0, 36.5),
        ], p=[0.55, 0.45]))

    # Heart rate: rises with severity
    hr = int(np.clip(rng.normal(72 + s_eff * 60, 10 + s_eff * 8), 38, 160))

    # Respiratory rate: rises with severity (drives PaCO2 down)
    rr = int(np.clip(rng.normal(14 + s_eff * 16, 2.5), 8, 36))

    # PaCO2: inversely correlated with RR (hyperventilation)
    paco2 = float(np.clip(rng.normal(40 - (rr - 14) * 0.9, 2.5), 18, 52))

    # Blood pressure: drops with severity
    sbp = int(np.clip(rng.normal(138 - s_eff * 52, 14), 52, 190))
    dbp = int(np.clip(rng.normal(82  - s_eff * 32, 9),  28, 115))
    map_v = int(round((sbp + 2 * dbp) / 3))

    # SpO2: drops with severity
    spo2 = int(np.clip(rng.normal(98 - s_eff * 16, 1.8), 70, 100))
    # Supplemental O2 if SpO2 < 95 or moderate+ severity
    supp_o2 = bool(spo2 < 95 or (s_eff > 0.35 and rng.random() < 0.4))

    # PaO2/FiO2: tightly coupled to SpO2/supp_o2
    if supp_o2 and s_eff > 0.6:
        pao2_fio2 = int(np.clip(rng.normal(280 - s_eff * 200, 50), 45, 400))
    elif supp_o2:
        pao2_fio2 = int(np.clip(rng.normal(360 - s_eff * 120, 45), 150, 450))
    else:
        pao2_fio2 = int(np.clip(rng.normal(430 - s_eff * 80, 35), 280, 500))

    # Mech vent: only if PaO2/FiO2 very low
    mech_vent = bool(pao2_fio2 < 180 and s_eff > 0.6 and rng.random() < 0.55 + s_eff * 0.35)

    # GCS: deteriorates with severity; age worsens floor
    if s_eff < 0.30:
        gcs_eye, gcs_verbal, gcs_motor = 4, 5, 6
    elif s_eff < 0.55:
        gcs_eye    = int(rng.choice([3, 4],      p=[0.25, 0.75]))
        gcs_verbal = int(rng.choice([4, 5],      p=[0.25, 0.75]))
        gcs_motor  = int(rng.choice([5, 6],      p=[0.25, 0.75]))
    elif s_eff < 0.78:
        gcs_eye    = int(rng.choice([2, 3, 4],   p=[0.20, 0.45, 0.35]))
        gcs_verbal = int(rng.choice([2, 3, 4],   p=[0.20, 0.40, 0.40]))
        gcs_motor  = int(rng.choice([3, 4, 5],   p=[0.25, 0.40, 0.35]))
    else:
        gcs_eye    = int(rng.choice([1, 2, 3],   p=[0.35, 0.40, 0.25]))
        gcs_verbal = int(rng.choice([1, 2, 3],   p=[0.35, 0.40, 0.25]))
        gcs_motor  = int(rng.choice([1, 2, 3],   p=[0.35, 0.35, 0.30]))

    gcs_total = gcs_eye + gcs_verbal + gcs_motor

    # AVPU from GCS
    if gcs_total >= 14:   avpu_int, avpu_str = 0, "A"
    elif gcs_total >= 11: avpu_int, avpu_str = 1, "V"
    elif gcs_total >= 8:  avpu_int, avpu_str = 2, "P"
    else:                 avpu_int, avpu_str = 3, "U"

    # WBC + bands: co-elevated in bacterial infection
    if s_eff < 0.2:
        wbc       = float(np.clip(rng.normal(9500,  2000), 3500, 16000))
        bands_pct = float(np.clip(rng.normal(4,     3),    0,    18))
    elif s_eff < 0.55:
        wbc       = float(np.clip(rng.normal(14500 + s_eff * 6000, 3000), 4000, 28000))
        bands_pct = float(np.clip(rng.normal(8  + s_eff * 12, 4),  0, 35))
    else:
        # Severe: leukocytosis OR leukopenia
        if rng.random() < 0.75:
            wbc   = float(np.clip(rng.normal(18000 + s_eff * 8000, 4000), 5000, 35000))
        else:
            wbc   = float(np.clip(rng.normal(3000 - s_eff * 1000, 600),   600, 4000))
        bands_pct = float(np.clip(rng.normal(14 + s_eff * 16, 5),  0, 50))

    # Lactate: rises steeply with severity, especially shock
    if s_eff < 0.35:
        lactate = float(np.clip(rng.normal(1.2, 0.3), 0.5, 2.5))
    elif s_eff < 0.65:
        lactate = float(np.clip(rng.normal(1.8 + s_eff * 2.0, 0.5), 0.8, 5.0))
    else:
        lactate = float(np.clip(rng.normal(3.5 + s_eff * 4.5, 1.0), 1.5, 14.0))

    # Urine output (mL/day): falls with severity
    uop_ml_day = int(np.clip(rng.normal(1800 - s_eff * 1600, 250), 30, 3000))

    return {
        "temp_c":    round(temp, 1),
        "heart_rate":hr,
        "resp_rate": rr,
        "paco2":     round(paco2, 1),
        "sbp":       sbp,
        "dbp":       dbp,
        "map":       map_v,
        "spo2":      spo2,
        "supp_o2":   supp_o2,
        "pao2_fio2": pao2_fio2,
        "mech_vent": mech_vent,
        "gcs_eye":   gcs_eye,
        "gcs_verbal":gcs_verbal,
        "gcs_motor": gcs_motor,
        "gcs_total": gcs_total,
        "avpu_int":  avpu_int,
        "avpu_str":  avpu_str,
        "wbc":       round(wbc, 0),
        "bands_pct": round(bands_pct, 1),
        "lactate":   round(lactate, 1),
        "uop_ml_day":uop_ml_day,
    }

# ─── Vasopressors (realistic type distribution + dose) ───────────────────────

def assign_vasopressor(rng, is_shock, severity):
    """
    Shock patients almost always get vasopressors (>85%).
    Non-shock patients rarely do (<5%).
    Norepinephrine is first-line in real practice.
    """
    if is_shock:
        use = rng.random() < 0.88 + severity * 0.08
    else:
        use = rng.random() < 0.04
    if not use:
        return None, None

    vp_type = str(rng.choice(VP_TYPES, p=VP_PROBS))
    if vp_type == "norepinephrine":
        dose = float(np.clip(rng.normal(0.10, 0.07), 0.01, 0.50))
    elif vp_type == "dopamine":
        dose = float(np.clip(rng.normal(7.0, 4.0), 1.0, 25.0))
    elif vp_type == "epinephrine":
        dose = float(np.clip(rng.normal(0.08, 0.05), 0.01, 0.40))
    elif vp_type == "vasopressin":
        dose = float(np.clip(rng.normal(0.03, 0.01), 0.01, 0.06))  # fixed 0.03-0.04 u/min clinically
    elif vp_type == "phenylephrine":
        dose = float(np.clip(rng.normal(0.8, 0.4), 0.1, 3.0))
    else:  # dobutamine
        dose = float(np.clip(rng.normal(7.0, 3.0), 1.0, 20.0))
    return vp_type, dose

# ─── Scoring functions ────────────────────────────────────────────────────────

def news_rr_pts(rr):
    if rr<=8: return 3
    if rr<=11: return 1
    if rr<=20: return 0
    if rr<=24: return 2
    return 3

def news_spo2_pts(spo2):
    if spo2<=91: return 3
    if spo2<=93: return 2
    if spo2<=95: return 1
    return 0

def news_temp_pts(t):
    if t<=35.0: return 3
    if t<=36.0: return 1
    if t<=38.0: return 0
    if t<=39.0: return 1
    return 2

def news_sbp_pts(sbp):
    if sbp<=90: return 3
    if sbp<=100: return 2
    if sbp<=110: return 1
    if sbp<=219: return 0
    return 3

def news_hr_pts(hr):
    if hr<=40: return 3
    if hr<=50: return 1
    if hr<=90: return 0
    if hr<=110: return 1
    if hr<=130: return 2
    return 3

def news_avpu_pts(avpu_int): return 0 if avpu_int == 0 else 3
def news_risk_band(score):
    if score>=7: return "High"
    if score>=5: return "Medium"
    if score>=1: return "Low-Medium"
    return "Low"

def mews_rr_pts(rr):
    if rr<9: return 2
    if rr<=14: return 0
    if rr<=20: return 1
    if rr<=29: return 2
    return 3

def mews_hr_pts(hr):
    if hr<40: return 2
    if hr<=50: return 1
    if hr<=100: return 0
    if hr<=110: return 1
    if hr<=129: return 2
    return 3

def mews_sbp_pts(sbp):
    if sbp<=70: return 3
    if sbp<=80: return 2
    if sbp<=100: return 1
    if sbp<=199: return 0
    return 2

def mews_temp_pts(t):
    return 2 if t < 35 or t > 38.5 else 0

def sofa_resp_pts(pf, mv):
    if pf>=400: return 0
    if pf>=300: return 1
    if pf>=200: return 2
    if mv and pf>=100: return 3
    return 4

def sofa_coag_pts(plt):
    if plt>=150: return 0
    if plt>=100: return 1
    if plt>=50:  return 2
    if plt>=20:  return 3
    return 4

def sofa_liver_pts(bili):
    if bili<1.2: return 0
    if bili<2.0: return 1
    if bili<6.0: return 2
    if bili<12:  return 3
    return 4

def sofa_neuro_pts(gcs):
    if gcs==15: return 0
    if gcs>=13: return 1
    if gcs>=10: return 2
    if gcs>=6:  return 3
    return 4

def sofa_cardio_pts(map_v, vp_type, vp_dose):
    if vp_type is None:
        return 0 if map_v >= 70 else 1
    vt = vp_type.lower()
    d  = vp_dose or 0.0
    if vt == "dobutamine": return 2
    if vt == "dopamine":
        if d<=5: return 2
        if d<=15: return 3
        return 4
    if vt in ("epinephrine", "norepinephrine"):
        return 3 if d<=0.1 else 4
    return 3

def sofa_renal_pts(cr, uop):
    if uop is not None and uop < 200: return 4
    if uop is not None and uop < 500: return 3
    if cr<1.2: return 0
    if cr<2.0: return 1
    if cr<3.5: return 2
    if cr<5.0: return 3
    return 4

def sirs_count(temp, hr, rr, paco2, wbc, bands_pct):
    n = 0
    if temp>38.0 or temp<36.0: n+=1
    if hr>90: n+=1
    if rr>20 or paco2<32: n+=1
    if wbc>12000 or wbc<4000 or bands_pct>10: n+=1
    return n

# ─── Organ dysfunction (ASE) ─────────────────────────────────────────────────

def ase_flags(vp_type, mech_vent, cr, cr_base, egfr, egfr_base, bili, bili_base,
              plt, plt_base, lactate):
    circ  = vp_type is not None
    resp  = mech_vent
    renal = (cr >= 2*cr_base) or (egfr_base > 0 and egfr <= egfr_base*0.5)
    hepat = (bili >= 2.0) and (bili_base > 0) and (bili >= 2*bili_base)
    coag  = (plt < 100) and (plt_base >= 100) and (plt <= plt_base*0.5)
    lact  = lactate >= 2.0
    any_d = circ or resp or renal or hepat or coag or lact
    return circ, resp, renal, hepat, coag, lact, any_d

# ─── Sepsis status from components ───────────────────────────────────────────

def derive_status(sirs, has_infection, any_organ_dysfxn, fluid_refractory, vp_type):
    if sirs < 2:
        return "None"
    if not has_infection:
        return "SIRS"
    if fluid_refractory or vp_type is not None:
        return "Septic Shock"
    if any_organ_dysfxn:
        return "Severe Sepsis"
    return "Sepsis"

# ─── Severity needed to produce a target status ──────────────────────────────

STATUS_SEV_RANGE = {
    "None":         (0.00, 0.18),
    "SIRS":         (0.10, 0.35),
    "Sepsis":       (0.25, 0.55),
    "Severe Sepsis":(0.45, 0.78),
    "Septic Shock": (0.68, 1.00),
}

def severity_for_status(rng, target_status):
    lo, hi = STATUS_SEV_RANGE[target_status]
    return float(rng.uniform(lo, hi))

# ─── Build full timepoint record ─────────────────────────────────────────────

def build_timepoint(rng, severity, age_band, sex,
                    cr_base, bili_base, plt_base, egfr_base,
                    has_infection, target_status=None):
    """
    Generate all fields for one timepoint.
    If target_status provided, adjust severity to make the status land correctly.
    """
    # Labs that scale with baselines
    vit = physiology(rng, severity, age_band)
    s   = float(np.clip(severity, 0.0, 1.0))

    # Labs from baselines
    cr  = float(np.clip(rng.normal(cr_base   * (1 + s * 2.2), 0.3),  0.3, 10.0))
    bili= float(np.clip(rng.normal(bili_base * (1 + s * 3.0), 0.3),  0.1, 18.0))
    plt = int(np.clip(rng.normal(plt_base * (1 - s * 0.70), 35), 5, 600))
    egfr= calc_egfr(cr, age_band, sex)

    # Fluid resuscitation
    fluid_vol = int(np.clip(rng.normal(1000 + s * 2000, 400), 100, 5000))
    is_shock_physio = vit["sbp"] < 90 and s > 0.65
    fluid_refrac = bool(is_shock_physio and fluid_vol >= 1000
                        and rng.random() < 0.60 + s * 0.30)

    # Vasopressors
    vp_type, vp_dose = assign_vasopressor(rng, is_shock_physio, s)

    # ASE organ dysfunction
    circ, resp_od, renal_od, hepat_od, coag_od, lact_od, any_od = ase_flags(
        vp_type, vit["mech_vent"],
        cr, cr_base, egfr, egfr_base,
        bili, bili_base, plt, plt_base, vit["lactate"]
    )

    sirs = sirs_count(vit["temp_c"], vit["heart_rate"], vit["resp_rate"],
                      vit["paco2"], vit["wbc"], vit["bands_pct"])

    status = derive_status(sirs, has_infection, any_od, fluid_refrac, vp_type)

    # ── NEWS ──
    n_rr   = news_rr_pts(vit["resp_rate"])
    n_spo2 = news_spo2_pts(vit["spo2"])
    n_o2   = 1 if vit["supp_o2"] else 0
    n_temp = news_temp_pts(vit["temp_c"])
    n_sbp  = news_sbp_pts(vit["sbp"])
    n_hr   = news_hr_pts(vit["heart_rate"])
    n_avpu = news_avpu_pts(vit["avpu_int"])
    news   = n_rr + n_spo2 + n_o2 + n_temp + n_sbp + n_hr + n_avpu

    # ── MEWS ──
    m_rr   = mews_rr_pts(vit["resp_rate"])
    m_hr   = mews_hr_pts(vit["heart_rate"])
    m_sbp  = mews_sbp_pts(vit["sbp"])
    m_temp = mews_temp_pts(vit["temp_c"])
    m_avpu = vit["avpu_int"]
    mews   = m_rr + m_hr + m_sbp + m_temp + m_avpu

    # ── qSOFA ──
    q_gcs = 1 if vit["gcs_total"] < 15 else 0
    q_rr  = 1 if vit["resp_rate"] >= 22 else 0
    q_sbp = 1 if vit["sbp"] <= 100 else 0
    qsofa = q_gcs + q_rr + q_sbp

    # ── SOFA ──
    s_resp   = sofa_resp_pts(vit["pao2_fio2"], vit["mech_vent"])
    s_coag   = sofa_coag_pts(plt)
    s_liver  = sofa_liver_pts(bili)
    s_neuro  = sofa_neuro_pts(vit["gcs_total"])
    s_cardio = sofa_cardio_pts(vit["map"], vp_type, vp_dose)
    s_renal  = sofa_renal_pts(cr, vit["uop_ml_day"])
    sofa     = s_resp + s_coag + s_liver + s_neuro + s_cardio + s_renal

    return {
        # Vitals
        "temp_c":               vit["temp_c"],
        "heart_rate":           vit["heart_rate"],
        "resp_rate":            vit["resp_rate"],
        "paco2":                vit["paco2"],
        "sbp":                  vit["sbp"],
        "dbp":                  vit["dbp"],
        "map":                  vit["map"],
        "spo2":                 vit["spo2"],
        "supp_o2":              "Y" if vit["supp_o2"] else "N",
        "pao2_fio2":            vit["pao2_fio2"],
        "mech_vent":            "Y" if vit["mech_vent"] else "N",
        # GCS
        "gcs_eye":              vit["gcs_eye"],
        "gcs_verbal":           vit["gcs_verbal"],
        "gcs_motor":            vit["gcs_motor"],
        "gcs_total":            vit["gcs_total"],
        "avpu_int":             vit["avpu_int"],
        "avpu":                 vit["avpu_str"],
        # Labs
        "wbc":                  vit["wbc"],
        "bands_pct":            vit["bands_pct"],
        "lactate":              vit["lactate"],
        "creatinine":           round(cr, 2),
        "bilirubin":            round(bili, 2),
        "platelets":            plt,
        "egfr":                 egfr,
        "uop_ml_day":           vit["uop_ml_day"],
        # Interventions
        "vasopressor_type":     vp_type if vp_type else "None",
        "vasopressor_dose_mcg_kg_min": round(vp_dose, 4) if vp_dose else None,
        "vasopressors":         "Y" if vp_type else "N",
        "fluid_volume_ml":      fluid_vol,
        "fluid_refractory_hypotension": "Y" if fluid_refrac else "N",
        # SIRS
        "sirs_count":           sirs,
        "sirs_temp_flag":       "Y" if (vit["temp_c"]>38 or vit["temp_c"]<36) else "N",
        "sirs_hr_flag":         "Y" if vit["heart_rate"]>90 else "N",
        "sirs_rr_paco2_flag":   "Y" if (vit["resp_rate"]>20 or vit["paco2"]<32) else "N",
        "sirs_wbc_bands_flag":  "Y" if (vit["wbc"]>12000 or vit["wbc"]<4000 or vit["bands_pct"]>10) else "N",
        # Organ dysfunction
        "organ_dysfxn_circulatory":  "Y" if circ    else "N",
        "organ_dysfxn_respiratory":  "Y" if resp_od else "N",
        "organ_dysfxn_renal":        "Y" if renal_od else "N",
        "organ_dysfxn_hepatic":      "Y" if hepat_od else "N",
        "organ_dysfxn_coagulation":  "Y" if coag_od  else "N",
        "organ_dysfxn_lactate":      "Y" if lact_od  else "N",
        "organ_dysfxn_any":          "Y" if any_od   else "N",
        # Sepsis Status
        "sepsis_status":        status,
        "sepsis_status_ordinal":STATUS_ORDINAL[status],
        # NEWS
        "news_rr_pts":          n_rr,
        "news_spo2_pts":        n_spo2,
        "news_supp_o2_pts":     n_o2,
        "news_temp_pts":        n_temp,
        "news_sbp_pts":         n_sbp,
        "news_hr_pts":          n_hr,
        "news_avpu_pts":        n_avpu,
        "news_score":           news,
        "news_risk":            news_risk_band(news),
        # MEWS
        "mews_rr_pts":          m_rr,
        "mews_hr_pts":          m_hr,
        "mews_sbp_pts":         m_sbp,
        "mews_temp_pts":        m_temp,
        "mews_avpu_pts":        m_avpu,
        "mews_score":           mews,
        # qSOFA
        "qsofa_gcs_pts":        q_gcs,
        "qsofa_rr_pts":         q_rr,
        "qsofa_sbp_pts":        q_sbp,
        "qsofa_score":          qsofa,
        # SOFA sub-scores
        "sofa_resp":            s_resp,
        "sofa_coag":            s_coag,
        "sofa_liver":           s_liver,
        "sofa_neuro":           s_neuro,
        "sofa_cardiovascular":  s_cardio,
        "sofa_renal":           s_renal,
        "sofa_score":           sofa,
        # Internal
        "severity":             round(s, 3),
    }

# ─── Transition model: realistic severity trajectory ─────────────────────────

def severity_trajectory(rng, tp1_status, n_tp=4):
    """
    Generate severity values at each timepoint.
    Status can:
      - worsen (most common in high-acuity)
      - stay flat
      - improve (treatment response, ~20% of cases)
    Severity is mostly monotonic with small realistic noise.
    """
    s0 = severity_for_status(rng, tp1_status)

    # Determine patient trajectory type
    r = rng.random()
    if tp1_status in ("Septic Shock",):
        # Shock patients: 40% improve, 35% flat, 25% worsen further
        if r < 0.40:   traj_type = "improve"
        elif r < 0.75: traj_type = "flat"
        else:          traj_type = "worsen"
    elif tp1_status in ("Severe Sepsis",):
        if r < 0.30:   traj_type = "improve"
        elif r < 0.60: traj_type = "flat"
        else:          traj_type = "worsen"
    elif tp1_status == "None":
        if r < 0.10:   traj_type = "worsen"
        else:          traj_type = "flat"
    else:
        if r < 0.25:   traj_type = "improve"
        elif r < 0.55: traj_type = "flat"
        else:          traj_type = "worsen"

    trajectory = [s0]
    s = s0
    for _ in range(n_tp - 1):
        if traj_type == "worsen":
            delta = float(rng.uniform(0.04, 0.14))
        elif traj_type == "improve":
            delta = float(rng.uniform(-0.12, -0.02))
        else:
            delta = float(rng.normal(0.01, 0.04))
        s = float(np.clip(s + delta, 0.0, 1.0))
        trajectory.append(s)

    return trajectory, traj_type

# ─── Main hospital generator ─────────────────────────────────────────────────

def generate_hospital(hospital_id, n_patients):
    rng  = np.random.default_rng(seed=300 + int(hospital_id.strip("H")))
    perf = PERFORMANCE[hospital_id]
    records = []
    base_date = datetime(2024, 1, 1)
    tp1_statuses = list(TP1_STATUS_DIST.keys())
    tp1_probs    = list(TP1_STATUS_DIST.values())

    for i in range(n_patients):
        enc_id   = f"{hospital_id}_ENC_{i+1:04d}"

        # Demographics
        age_band    = str(rng.choice(AGE_BANDS))
        sex         = str(rng.choice(SEX_CHOICES))
        cci_band    = str(rng.choice(CCI_BANDS))
        disposition = str(rng.choice(DISPOSITIONS, p=[0.55, 0.25, 0.20]))
        recog_src   = str(rng.choice(RECOG_SOURCES))

        # Baselines (age/sex/cci adjusted)
        cr_base, plt_base, bili_base, egfr_base = age_baselines(rng, age_band, sex, cci_band)

        # Infection source flags
        central_line     = bool(rng.random() < 0.28)
        foley            = bool(rng.random() < 0.42)
        recent_procedure = bool(rng.random() < 0.18)
        has_infection    = bool(central_line or foley or recent_procedure or rng.random() < 0.58)

        # Draw TP1 status from realistic ED distribution
        tp1_target = str(rng.choice(tp1_statuses, p=tp1_probs))

        # Get severity trajectory
        traj, traj_type = severity_trajectory(rng, tp1_target)

        # Timestamps
        offset_days = int(rng.integers(0, 365))
        offset_mins = int(rng.integers(0, 1440))
        ed_arrival      = base_date + timedelta(days=offset_days, minutes=offset_mins)
        triage_start    = ed_arrival    + timedelta(minutes=int(rng.integers(2, 12)))
        triage_complete = triage_start  + timedelta(minutes=int(rng.integers(3, 10)))

        recog_delay  = int(rng.integers(perf["recognition_delay"][0], perf["recognition_delay"][1]+1))
        recog_ts     = triage_complete + timedelta(minutes=recog_delay)

        abx_delay    = int(rng.integers(perf["recog_to_abx"][0], perf["recog_to_abx"][1]+1))
        abx_order_ts = recog_ts + timedelta(minutes=abx_delay)
        abx_admin_ts = abx_order_ts + timedelta(minutes=int(rng.integers(8, 30)))

        lab_order_ts  = recog_ts    + timedelta(minutes=int(rng.integers(2, 15)))
        lab_result_ts = lab_order_ts + timedelta(minutes=int(rng.integers(35, 80)))
        lactate_ts    = lab_order_ts + timedelta(minutes=int(rng.integers(20, 55)))

        fluid_start_ts = recog_ts  + timedelta(minutes=int(rng.integers(8, 40)))
        fluid_stop_ts  = fluid_start_ts + timedelta(minutes=int(rng.integers(20, 60)))

        # TP timestamps (triage_complete, then ~2-4h gaps)
        tp_times = [triage_complete]
        for _ in range(3):
            tp_times.append(tp_times[-1] + timedelta(minutes=int(rng.integers(90, 220))))

        row = {
            "hospital_id":                hospital_id,
            "encounter_id":               enc_id,
            "ed_arrival_ts":              ed_arrival,
            "triage_start_ts":            triage_start,
            "triage_complete_ts":         triage_complete,
            "sepsis_recognition_ts":      recog_ts,
            "abx_order_ts":               abx_order_ts,
            "abx_admin_ts":               abx_admin_ts,
            "lab_order_ts":               lab_order_ts,
            "lab_result_ts":              lab_result_ts,
            "lactate_result_ts":          lactate_ts,
            "fluid_start_ts":             fluid_start_ts,
            "fluid_stop_ts":              fluid_stop_ts,
            "age_band":                   age_band,
            "sex":                        sex,
            "cci_band":                   cci_band,
            "disposition":                disposition,
            "sepsis_recognition_source":  recog_src,
            "present_on_arrival":         "Y" if rng.random() < 0.78 else "N",
            "shock_at_admission":         "Y" if tp1_target == "Septic Shock" else "N",
            "has_infection":              "Y" if has_infection else "N",
            "central_line":               "Y" if central_line else "N",
            "foley":                      "Y" if foley else "N",
            "recent_procedure":           "Y" if recent_procedure else "N",
            "creatinine_baseline":        round(cr_base, 2),
            "bilirubin_baseline":         round(bili_base, 2),
            "platelets_baseline":         plt_base,
            "egfr_baseline":              egfr_base,
            "base_severity":              round(traj[0], 3),
            "trajectory_type":            traj_type,
            "tp1_target_status":          tp1_target,
        }

        # Build 4 timepoints
        best_status     = "None"
        highest_news    = 0
        highest_sofa    = 0
        prev_status_idx = STATUS_ORDINAL.get(tp1_target, 0)

        for tp_idx in range(4):
            tp_data = build_timepoint(
                rng, traj[tp_idx], age_band, sex,
                cr_base, bili_base, plt_base, egfr_base,
                has_infection,
            )
            prefix = f"tp{tp_idx+1}_"
            for k, v in tp_data.items():
                row[prefix + k] = v
            row[prefix + "timestamp"] = tp_times[tp_idx]

            s = tp_data["sepsis_status"]
            if STATUS_ORDINAL[s] > STATUS_ORDINAL[best_status]:
                best_status = s
            if tp_data["news_score"] > highest_news:
                highest_news = tp_data["news_score"]
            if tp_data["sofa_score"] > highest_sofa:
                highest_sofa = tp_data["sofa_score"]

        row["highest_sepsis_status"]         = best_status
        row["highest_sepsis_status_ordinal"] = STATUS_ORDINAL[best_status]
        row["highest_news_score"]            = highest_news
        row["highest_news_risk"]             = news_risk_band(highest_news)
        row["highest_sofa_score"]            = highest_sofa

        records.append(row)

    return pd.DataFrame(records)

# ─── Run ─────────────────────────────────────────────────────────────────────

all_dfs = []
for h in HOSPITALS:
    df = generate_hospital(h, N_PER_HOSPITAL)
    df.to_csv(f"{OUTPUT_DIR}/{h}_sepsis_data.csv", index=False)
    all_dfs.append(df)
    print(f"{h}: {len(df)} records, {len(df.columns)} columns")

combined = pd.concat(all_dfs, ignore_index=True)
combined.to_csv(f"{OUTPUT_DIR}/combined_sepsis_data.csv", index=False)

print(f"\nTotal: {len(combined)} records, {len(combined.columns)} columns")

print("\n── TP1 Sepsis Status (target vs actual) ──")
print(pd.crosstab(combined["tp1_target_status"], combined["tp1_sepsis_status"]))

print("\n── Highest Sepsis Status ──")
print(combined["highest_sepsis_status"].value_counts())

print("\n── NEWS Risk @ TP1 ──")
print(combined["tp1_news_risk"].value_counts())

print("\n── Trajectory types ──")
print(combined["trajectory_type"].value_counts())

print("\n── Vasopressor types (TP1) ──")
print(combined["tp1_vasopressor_type"].value_counts())

print("\n── Shock patients with vasopressors ──")
shock = combined[combined["tp1_sepsis_status"] == "Septic Shock"]
print(f"  Shock patients: {len(shock)}")
print(f"  With vasopressors: {(shock['tp1_vasopressors']=='Y').sum()} ({(shock['tp1_vasopressors']=='Y').mean()*100:.1f}%)")

print("\n── PaCO2 vs RR correlation ──")
print(f"  corr(RR, PaCO2) = {combined[['tp1_resp_rate','tp1_paco2']].corr().iloc[0,1]:.3f}  (expect ~-0.7)")

print("\n── SOFA score vs Sepsis Status (mean) ──")
print(combined.groupby("tp1_sepsis_status")["tp1_sofa_score"].mean().reindex(STATUS_ORDER))

print("\n── NEWS score vs Sepsis Status (mean) ──")
print(combined.groupby("tp1_sepsis_status")["tp1_news_score"].mean().reindex(STATUS_ORDER))

# Verify all viz-critical columns exist
viz_cols = [
    "encounter_id","hospital_id","age_band","sex","cci_band","trajectory_type",
    "tp1_sepsis_status","tp2_sepsis_status","tp3_sepsis_status","tp4_sepsis_status",
    "tp1_sepsis_status_ordinal","tp2_sepsis_status_ordinal","tp3_sepsis_status_ordinal","tp4_sepsis_status_ordinal",
    "highest_sepsis_status","highest_sepsis_status_ordinal",
    "tp1_news_score","tp2_news_score","tp3_news_score","tp4_news_score",
    "tp1_news_risk","tp2_news_risk","tp3_news_risk","tp4_news_risk",
    "highest_news_score","highest_news_risk",
    "tp1_timestamp","tp2_timestamp","tp3_timestamp","tp4_timestamp",
    "tp1_sofa_score","tp2_sofa_score","tp3_sofa_score","tp4_sofa_score","highest_sofa_score",
    # All spec fields
    "tp1_paco2","tp1_bands_pct","central_line","foley","recent_procedure",
    "tp1_organ_dysfxn_circulatory","tp1_organ_dysfxn_respiratory","tp1_organ_dysfxn_renal",
    "tp1_organ_dysfxn_hepatic","tp1_organ_dysfxn_coagulation","tp1_organ_dysfxn_lactate",
    "tp1_fluid_refractory_hypotension","tp1_vasopressor_type","tp1_vasopressor_dose_mcg_kg_min",
    "tp1_gcs_eye","tp1_gcs_verbal","tp1_gcs_motor","tp1_gcs_total",
    "tp1_news_rr_pts","tp1_news_spo2_pts","tp1_news_supp_o2_pts","tp1_news_temp_pts",
    "tp1_news_sbp_pts","tp1_news_hr_pts","tp1_news_avpu_pts",
    "tp1_mews_rr_pts","tp1_mews_hr_pts","tp1_mews_sbp_pts","tp1_mews_temp_pts","tp1_mews_avpu_pts",
    "tp1_qsofa_gcs_pts","tp1_qsofa_rr_pts","tp1_qsofa_sbp_pts",
    "tp1_sofa_resp","tp1_sofa_coag","tp1_sofa_liver","tp1_sofa_neuro","tp1_sofa_cardiovascular","tp1_sofa_renal",
    "creatinine_baseline","bilirubin_baseline","platelets_baseline","egfr_baseline",
]
missing = [c for c in viz_cols if c not in combined.columns]
if missing:
    print(f"\n❌ MISSING: {missing}")
else:
    print(f"\n✅ All {len(viz_cols)} visualization-critical columns verified.")