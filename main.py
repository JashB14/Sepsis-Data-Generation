# Updated synthetic sepsis generator (epidemiology-informed)
import pandas as pd
import numpy as np
from faker import Faker
from datetime import timedelta
import os

fake = Faker()
np.random.seed(42)
Faker.seed(42)

# -------------------------------
# CONFIG
# -------------------------------
OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_HOSPITALS = 6
ED_VISITS_PER_HOSPITAL = 2000   # simulate ED visits so you can subsample or filter sepsis if desired
TARGET_SEPSIS_PER_HOSPITAL = 300  # keep your original sepsis sample size if you prefer
HOSPITALS = [f"H{i}" for i in range(1, NUM_HOSPITALS + 1)]

# Performance profile (minutes) used to draw realistic recognition->abx and recog->shock times
PERFORMANCE = {
    "H1": {"recog_to_abx": (10, 30), "recog_to_shock": (20, 40)},  # high performer
    "H2": {"recog_to_abx": (60, 120), "recog_to_shock": (90, 150)},  # lower performer
    "H3": {"recog_to_abx": (30, 70), "recog_to_shock": (40, 90)},
    "H4": {"recog_to_abx": (25, 60), "recog_to_shock": (50, 100)},
    "H5": {"recog_to_abx": (20, 50), "recog_to_shock": (40, 80)},
    "H6": {"recog_to_abx": (35, 75), "recog_to_shock": (60, 110)},
}

# Epidemiologic anchors from literature you provided
# ED sepsis fraction ~0.55% overall — if you want to simulate ED visits use this.
NATIONAL_ED_SEPSIS_PREVALENCE = 0.0055

# Hospital-level realistic ranges based on literature:
# - POA fraction among sepsis: 75% - 87% (we'll sample hospital-specific)
# - Shock at admission among sepsis admissions: 10% - 35%
# - Progression in ED (>=4h after triage): 8% - 12%
HOSPITAL_EPI_PROFILE = {}
for h in HOSPITALS:
    HOSPITAL_EPI_PROFILE[h] = {
        "poa_rate": np.clip(np.random.normal(0.80, 0.03), 0.75, 0.87),
        "shock_at_adm_rate": np.clip(np.random.normal(0.20, 0.07), 0.10, 0.35),
        "progression_rate": np.clip(np.random.normal(0.10, 0.015), 0.08, 0.12)
    }

RECOG_SOURCES = ["BPA", "Triage", "OrderSet"]
SHOCK_SOURCES = ["Pressors", "Lactate>=4", "Both"]
DISPOSITIONS = ["Admit", "Obs", "Discharge"]
SEX = ["M", "F"]
CCI_BANDS = ["Low", "Medium", "High"]
AGE_BANDS = ["18-35", "36-55", "56-75", "76+"]

# Helper: random timestamp within last 30 days
def random_time_within_day():
    base_date = fake.date_time_between(start_date="-30d", end_date="now")
    return base_date.replace(minute=np.random.randint(0, 60), second=0, microsecond=0)

# -------------------------------
# GENERATION: sepsis encounters (epidemiology-informed)
# -------------------------------

def generate_sepsis_for_hospital(hospital_id, n_sepsis):
    """
    Generate 'n_sepsis' sepsis encounters for a hospital, respecting
    hospital-level POA, shock-at-admission, progression and performance.
    """
    rng = np.random.default_rng(seed=42 + int(hospital_id.strip("H")))
    perf = PERFORMANCE[hospital_id]
    epi = HOSPITAL_EPI_PROFILE[hospital_id]

    records = []
    for i in range(n_sepsis):
        encounter_id = f"{hospital_id}_{i+1:04d}"

        # ED arrival & triage
        ed_arrival = random_time_within_day()
        triage_start = ed_arrival + timedelta(minutes=int(rng.integers(2, 15)))
        triage_complete = triage_start + timedelta(minutes=int(rng.integers(3, 12)))
        triage_gap = (triage_complete - triage_start).total_seconds() / 60.0

        # Determine if case is POA (present on arrival) using hospital poa_rate
        present_on_arrival = rng.random() < epi["poa_rate"]

        # Recognition: if POA -> recognized early (0-6h); otherwise later (6-96h)
        if present_on_arrival:
            # Uniform within 0–6 hours after triage_complete (matches early-window Sepsis-3 studies)
            recog_offset_mins = int(rng.integers(0, 6 * 60))
        else:
            # Non-POA (hospital-onset / delayed recognition) — sample 6–96h
            recog_offset_mins = int(rng.integers(6 * 60, 96 * 60))
        sepsis_recognition_ts = triage_complete + timedelta(minutes=recog_offset_mins)

        recog_source = rng.choice(RECOG_SOURCES)

        # Shock at admission? If so, occurs at/near recognition (<=6h window); else may progress later
        shock_at_adm = rng.random() < epi["shock_at_adm_rate"]

        shock_ts = None
        vasopressors_used = False
        lactate_value_first = round(rng.uniform(0.8, 6.5), 1)

        if shock_at_adm:
            # create shock timestamp near recognition (within 0-180 minutes)
            shock_offset = int(rng.integers(0, min(180, max(30, perf["recog_to_shock"][0]))))
            shock_ts = sepsis_recognition_ts + timedelta(minutes=shock_offset)
            # decide shock definition source: lactate>=4, pressors, or both
            if lactate_value_first >= 4 and rng.random() < 0.5:
                shock_def = "Lactate>=4"
            else:
                # often shock at admission has vasopressor given
                vasopressors_used = rng.random() < 0.7
                shock_def = "Pressors" if vasopressors_used else ("Both" if lactate_value_first >= 4 else "Pressors")
        else:
            # Not shock at recognition — maybe progress to shock during ED
            will_progress = rng.random() < epi["progression_rate"]
            if will_progress:
                # progression defined as shock >=4h after triage (>=240 mins)
                # draw time from recog_to_shock distribution in PERFORMANCE but ensure >=240
                low = max(240, perf["recog_to_shock"][0])
                high = perf["recog_to_shock"][1]
                # safety clamp
                if high <= low:
                    high = low + 1  # make sure high > low
                shock_delay = int(rng.integers(low, high))
                shock_ts = sepsis_recognition_ts + timedelta(minutes=shock_delay)
                vasopressors_used = rng.random() < 0.6
                # sometimes lactate rises >4 on progression
                if rng.random() < 0.25:
                    lactate_value_first = round(rng.uniform(4.0, 8.0), 1)
                shock_def = "Pressors" if vasopressors_used and lactate_value_first < 4 else ("Lactate>=4" if lactate_value_first >= 4 else "Pressors")
            else:
                shock_def = None

        # Lactate flag for lactate >= 4 (SEP-1 threshold)
        lactate_ge_4_flag = lactate_value_first >= 4.0

        # -----------------------------
        # Antibiotic timing logic (enhanced)
        # -----------------------------
        abx_order_ts = None
        abx_prior_to_recognition = "N"

        # Some fraction given empirically before sepsis confirmation
        # Higher rate in high-performing hospitals (like H1)
        preemptive_prob = 0.25 if hospital_id in ["H1", "H3", "H5"] else 0.10

        if rng.random() < preemptive_prob:
            # Give antibiotics before or at recognition
            abx_prior_to_recognition = "Y"
            # Timing: between triage_complete and recognition
            abx_order_ts = sepsis_recognition_ts - timedelta(minutes=int(rng.integers(0, 30)))
        else:
            # Standard timing model (after recognition)
            if shock_ts and shock_ts <= sepsis_recognition_ts + timedelta(minutes=60):
                # early shock → antibiotics quick
                delta = int(rng.integers(perf["recog_to_abx"][0], perf["recog_to_abx"][1] + 1))
                abx_order_ts = sepsis_recognition_ts + timedelta(minutes=delta)
            else:
                # chance fast vs delayed
                if rng.random() < 0.5:
                    delta = int(rng.integers(max(0, perf["recog_to_abx"][0] - 5), perf["recog_to_abx"][1] + 1))
                    abx_order_ts = sepsis_recognition_ts + timedelta(minutes=delta)
                else:
                    # delayed (60–240 min after recognition)
                    abx_order_ts = sepsis_recognition_ts + timedelta(minutes=int(rng.integers(60, 240)))

        # Derive timing metrics to be computed later
        disposition = rng.choice(DISPOSITIONS)
        age_band = rng.choice(AGE_BANDS)
        sex = rng.choice(SEX)
        cci_band = rng.choice(CCI_BANDS)

        # Progression to shock in-ED flag: true if shock_ts exists and shock_ts >= triage_complete + 240 minutes
        progression_to_shock_inED = False
        if shock_ts:
            progression_to_shock_inED = (shock_ts - triage_complete).total_seconds() / 60.0 >= 240

        records.append({
            "hospital_id": hospital_id,
            "encounter_id": encounter_id,
            "ed_arrival_ts": ed_arrival,
            "triage_start_ts": triage_start,
            "triage_complete_ts": triage_complete,
            "sepsis_recognition_source": recog_source,
            "sepsis_recognition_ts": sepsis_recognition_ts,
            "present_on_arrival": "Y" if present_on_arrival else "N",
            "shock_flag": "Y" if shock_ts else "N",
            "shock_definition_source": shock_def,
            "shock_ts": shock_ts,
            "lactate_value_first": lactate_value_first,
            "lactate_ge_4_flag": "Y" if lactate_ge_4_flag else "N",
            "vasopressors_used": "Y" if vasopressors_used else "N",
            "abx_order_ts": abx_order_ts,
            "abx_prior_to_recognition": abx_prior_to_recognition,
            "abx_given_at_recognition": "Y" if (abx_order_ts <= sepsis_recognition_ts + timedelta(minutes=15)) else "N",
            "progression_to_shock_inED": "Y" if progression_to_shock_inED else "N",
            "disposition": disposition,
            "age_band": age_band,
            "sex": sex,
            "cci_band": cci_band,
        })

    return pd.DataFrame(records)

# -------------------------------
# GENERATE DATA and SAVE
# -------------------------------

dfs = []
for h in HOSPITALS:
    df = generate_sepsis_for_hospital(h, TARGET_SEPSIS_PER_HOSPITAL)
    df.to_csv(os.path.join(OUTPUT_DIR, f"{h}_synthetic_sepsis_epidemiologic.csv"), index=False)
    dfs.append(df)

combined = pd.concat(dfs, ignore_index=True)
combined.to_csv(os.path.join(OUTPUT_DIR, "combined_synthetic_sepsis_epidemiologic.csv"), index=False)

# -------------------------------
# DATA DICTIONARY (updated fields)
# -------------------------------
data_dict = pd.DataFrame([
    ["hospital_id", "string", "Hospital identifier (H1–H6)"],
    ["encounter_id", "string", "Unique encounter ID per hospital"],
    ["ed_arrival_ts", "datetime", "Emergency Department arrival timestamp"],
    ["triage_start_ts", "datetime", "Start of triage"],
    ["triage_complete_ts", "datetime", "End of triage"],
    ["sepsis_recognition_source", "string", "Recognition pathway (BPA, Triage, OrderSet)"],
    ["sepsis_recognition_ts", "datetime", "Timestamp when sepsis was recognized"],
    ["present_on_arrival", "string (Y/N)", "Sepsis present on arrival to ED (POA) using early-window <=6h"],
    ["shock_flag", "string (Y/N)", "Whether patient developed septic shock during ED"],
    ["shock_definition_source", "string", "Shock defined by Pressors and/or Lactate>=4"],
    ["shock_ts", "datetime", "Timestamp of shock identification (if any)"],
    ["lactate_value_first", "float", "First lactate measurement (mmol/L)"],
    ["lactate_ge_4_flag", "string (Y/N)", "Flag if initial lactate >= 4 mmol/L (SEP-1 threshold)"],
    ["vasopressors_used", "string (Y/N)", "Simulated vasopressor use during ED (proxy for SEP-1 shock)"],
    ["abx_order_ts", "datetime", "Timestamp of first antibiotic order"],
    ["abx_given_at_recognition", "string (Y/N)", "Antibiotics given within 15 minutes of recognition (binary)"],
    ["progression_to_shock_inED", "string (Y/N)", "Progression to shock >=4h after triage (ED timeframe)"],
    ["disposition", "string", "ED disposition (Admit, Obs, Discharge)"],
    ["age_band", "string", "Patient age group"],
    ["sex", "string", "M/F"],
    ["cci_band", "string", "Charlson Comorbidity Index band"],
])
data_dict.columns = ["Field", "Type", "Description"]
data_dict.to_csv(os.path.join(OUTPUT_DIR, "data_dictionary_epidemiologic.csv"), index=False)

# -------------------------------
# SUMMARY METRICS COMPUTATION (epidemiology-aligned)
# -------------------------------
def compute_epidemiologic_metrics(df):
    df = df.copy()
    # time diffs (minutes)
    df["recog_to_abx_mins"] = (df["abx_order_ts"] - df["sepsis_recognition_ts"]).dt.total_seconds() / 60.0
    df["triage_closure_gap"] = (df["triage_complete_ts"] - df["triage_start_ts"]).dt.total_seconds() / 60.0
    df["time_from_triage_to_shock_mins"] = np.where(df["shock_ts"].notnull(), (df["shock_ts"] - df["triage_complete_ts"]).dt.total_seconds() / 60.0, np.nan)

    summary = df.groupby("hospital_id").agg(
        n_sepsis=("encounter_id", "count"),
        pct_poa=("present_on_arrival", lambda x: np.mean(x == "Y") * 100),
        pct_shock_at_admission=("shock_flag", lambda x: np.mean(x == "Y") * 100),  # includes shock at admission and progression
        pct_progression_inED=("progression_to_shock_inED", lambda x: np.mean(x == "Y") * 100),
        median_recog_to_abx=("recog_to_abx_mins", "median"),
        median_time_triage_to_shock=("time_from_triage_to_shock_mins", "median"),
        median_triage_gap=("triage_closure_gap", "median"),
        pct_lactate_ge_4=("lactate_ge_4_flag", lambda x: np.mean(x == "Y") * 100),
        pct_vasopressors=("vasopressors_used", lambda x: np.mean(x == "Y") * 100),
        pct_abx_within_15min=("abx_given_at_recognition", lambda x: np.mean(x == "Y") * 100)
    ).reset_index()

    # round
    for col in summary.columns:
        if summary[col].dtype.kind in 'f':
            summary[col] = summary[col].round(2)
    return summary

metrics = compute_epidemiologic_metrics(combined)
metrics.to_csv(os.path.join(OUTPUT_DIR, "summary_metrics_epidemiologic.csv"), index=False)

print("Generation complete. Files saved under:", os.path.abspath(OUTPUT_DIR))
print("\nSample hospital-level metrics:")
print(metrics)