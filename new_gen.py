# --------------------------------
# MINI-SCALE SYNTHETIC SEPSIS GENERATOR (~100 ED visits total)
# --------------------------------
import pandas as pd
import numpy as np
from faker import Faker
from datetime import timedelta
import os

fake = Faker()
np.random.seed(42)
Faker.seed(42)

# -------------------------------
# CONFIG (DOWNSCALED)
# -------------------------------
OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_HOSPITALS = 6
ED_VISITS_PER_HOSPITAL = 250000
NATIONAL_ED_SEPSIS_PREVALENCE = 0.0055  # ~0.55%

HOSPITALS = [f"H{i}" for i in range(1, NUM_HOSPITALS + 1)]
FORCE_MIN_ONE_SEPSIS = True

# -------------------------------
# Hospital performance profile
# -------------------------------
PERFORMANCE = {
    "H1": {"recog_to_abx": (10, 30), "recog_to_shock": (20, 40)},  # high performer
    "H2": {"recog_to_abx": (60, 120), "recog_to_shock": (90, 150)},  # lower performer
    "H3": {"recog_to_abx": (30, 70), "recog_to_shock": (40, 90)},
    "H4": {"recog_to_abx": (25, 60), "recog_to_shock": (50, 100)},
    "H5": {"recog_to_abx": (20, 50), "recog_to_shock": (40, 80)},
    "H6": {"recog_to_abx": (35, 75), "recog_to_shock": (60, 110)},
}

# -------------------------------
# Hospital epidemiologic profile
# -------------------------------
HOSPITAL_EPI_PROFILE = {}
for h in HOSPITALS:
    HOSPITAL_EPI_PROFILE[h] = {
        "poa_rate": np.clip(np.random.normal(0.80, 0.03), 0.75, 0.87),
        "shock_at_adm_rate": np.clip(np.random.normal(0.20, 0.07), 0.10, 0.35),
        "progression_rate": np.clip(np.random.normal(0.10, 0.015), 0.08, 0.12)
    }

# -------------------------------
# CHOICES
# -------------------------------
RECOG_SOURCES = ["BPA", "Triage", "OrderSet"]
DISPOSITIONS = ["Admit", "Obs", "Discharge"]
SEX = ["M", "F"]
CCI_BANDS = ["Low", "Medium", "High"]
AGE_BANDS = ["18-35", "36-55", "56-75", "76+"]

# -------------------------------
# Helpers
# -------------------------------
def random_time_within_day():
    base_date = fake.date_time_between(start_date="-365d", end_date="now")
    return base_date.replace(minute=np.random.randint(0, 60), second=0, microsecond=0)

# -------------------------------
# Main generator
# -------------------------------
def generate_sepsis_for_hospital(hospital_id, n_sepsis):
    rng = np.random.default_rng(seed=200 + int(hospital_id.strip("H")))
    perf = PERFORMANCE[hospital_id]
    epi = HOSPITAL_EPI_PROFILE[hospital_id]

    records = []

    for i in range(n_sepsis):
        encounter_id = f"{hospital_id}_SEPSIS_{i+1:03d}"

        # ---- timestamps ----
        ed_arrival = random_time_within_day()
        triage_start = ed_arrival + timedelta(minutes=int(rng.integers(2, 15)))
        triage_complete = triage_start + timedelta(minutes=int(rng.integers(3, 12)))

        # ---- POA vs non-POA ----
      # ---- POA vs non-POA ----
        present_on_arrival = rng.random() < epi["poa_rate"]

        # Scale sepsis recognition based on hospital performance
        if hospital_id == "H1":  # high performer
            recog_offset = rng.integers(5, 30)  # minutes from triage complete
        elif hospital_id == "H2":  # low performer
            recog_offset = rng.integers(60, 120)
        else:  # intermediate hospitals
            recog_offset = rng.integers(30, 75)

        sepsis_recognition_ts = triage_complete + timedelta(minutes=int(recog_offset))
        recog_source = rng.choice(RECOG_SOURCES)

        # ---- ABX timing based on hospital performance ----
        if rng.random() < 0.20:  # ABX prior
            abx_order_ts = sepsis_recognition_ts - timedelta(minutes=int(rng.integers(0, 20)))
            abx_prior = "Y"
        else:
            delay = rng.integers(perf["recog_to_abx"][0], perf["recog_to_abx"][1] + 1)
            abx_order_ts = sepsis_recognition_ts + timedelta(minutes=int(delay))
            abx_prior = "N"

        abx_at_recog = "Y" if abx_order_ts <= sepsis_recognition_ts + timedelta(minutes=15) else "N"

        # -------------------------------
        # NEW: Lactate + severity + deterioration model
        # -------------------------------
        shock_at_adm = rng.random() < epi["shock_at_adm_rate"]
        

        # 1. Initial lactate
        if shock_at_adm:
            initial_lactate = round(rng.normal(3.5, 1.0), 1)
        else:
            initial_lactate = round(rng.normal(1.8, 0.7), 1)
        initial_lactate = max(0.5, min(initial_lactate, 8.0))

        lactate_ge_4_flag = "Y" if initial_lactate >= 4 else "N"

        # 2. Severity
        severity_score = rng.beta(5, 2) if shock_at_adm else rng.beta(2, 5)

        # 3. Peak lactate (shock worsens faster)
        if shock_at_adm:
            lactate_increase = 1 + 4 * severity_score
        else:
            if rng.random() < 0.20:
                lactate_increase = 0.1 + 1.0 * severity_score
            else:
                lactate_increase = 0
        lactate_peak = round(initial_lactate + lactate_increase, 1)
        lactate_peak = max(0.5, min(lactate_peak, 12.0))

        # 4. Organ dysfunction onset
        if shock_at_adm:
            organ_ts = sepsis_recognition_ts + timedelta(
                minutes=int(rng.integers(30, 120) * (1 - 0.7 * severity_score))
            )
        else:
            if rng.random() < 0.15:
                organ_ts = sepsis_recognition_ts + timedelta(
                    minutes=int(rng.integers(120, 480))
                )
            else:
                organ_ts = None

        # 5. Shock progression
        shock_ts = None
        if shock_at_adm:
            shock_ts = sepsis_recognition_ts + timedelta(minutes=int(rng.integers(0, 120)))
        else:
            if rng.random() < epi["progression_rate"]:
                # realistic physiologic shock progression window
                MIN_SHOCK_DELAY = 120   # 2 hours
                MAX_SHOCK_DELAY = 720   # 12 hours

                shock_delay = rng.integers(MIN_SHOCK_DELAY, MAX_SHOCK_DELAY + 1)

                shock_ts = sepsis_recognition_ts + timedelta(minutes=int(shock_delay))

                # high lactate if progression is severe
                vasopressors_used = rng.random() < 0.5

                # 25% get severe lactate bump (≥4) during deterioration
                
                if rng.random() < 0.25:
                    lactate_val = round(rng.uniform(4, 8), 1)
                    shock_def = "Lactate>=4"
                else:
                    lactate_val = 0
                    shock_def = "Pressors"

        shock_flag = "Y" if shock_ts else "N"

        # 6. Vasopressors: higher in shock + severity
        if shock_flag == "Y":
            vasopressors_used = "Y" if rng.random() < (0.4 + 0.6 * severity_score) else "N"
        else:
            vasopressors_used = "Y" if rng.random() < 0.05 else "N"

        # ABX timing
        if rng.random() < 0.20:
            abx_order_ts = sepsis_recognition_ts - timedelta(minutes=int(rng.integers(0, 20)))
            abx_prior = "Y"
        else:
            delay = rng.integers(perf["recog_to_abx"][0], perf["recog_to_abx"][1] + 1)
            abx_order_ts = sepsis_recognition_ts + timedelta(minutes=int(delay))
            abx_prior = "N"

        abx_at_recog = "Y" if abx_order_ts <= sepsis_recognition_ts + timedelta(minutes=15) else "N"

                # ---------------------------------------------------------------
        # FULL WORKFLOW TIMESTAMPS FOR ALL METRICS
        # ---------------------------------------------------------------

        # ----- Provider evaluation -----
        provider_eval_ts = sepsis_recognition_ts + timedelta(
            minutes=int(rng.integers(5, 25))
        )

        # ----- IV workflow -----
        iv_order_ts = sepsis_recognition_ts + timedelta(
            minutes=int(rng.integers(5, 20))
        )
        iv_approval_ts = iv_order_ts + timedelta(
            minutes=int(rng.integers(3, 12))
        )
        iv_start_ts = iv_approval_ts + timedelta(
            minutes=int(rng.integers(5, 20))
        )

        # ----- Lab workflow -----
        lab_order_ts = provider_eval_ts + timedelta(
            minutes=int(rng.integers(3, 15))
        )
        lab_label_ts = lab_order_ts + timedelta(
            minutes=int(rng.integers(5, 15))
        )
        lab_sent_ts = lab_label_ts + timedelta(
            minutes=int(rng.integers(5, 20))
        )
        lab_received_ts = lab_sent_ts + timedelta(
            minutes=int(rng.integers(5, 25))
        )
        lab_result_ts = lab_received_ts + timedelta(
            minutes=int(rng.integers(20, 50))
        )

        # specific lactate result
        lactate_result_ts = lab_received_ts + timedelta(
            minutes=int(rng.integers(10, 35))
        )

        # ----- Antibiotic workflow -----
        abx_retrieved_ts = abx_order_ts + timedelta(
            minutes=int(rng.integers(5, 20))
        )
        abx_admin_ts = abx_retrieved_ts + timedelta(
            minutes=int(rng.integers(5, 15))
        )

        # ----- Fluid resuscitation -----
        fluid_start_ts = sepsis_recognition_ts + timedelta(
            minutes=int(rng.integers(10, 40))
        )
        fluid_stop_ts = fluid_start_ts + timedelta(
            minutes=int(rng.integers(20, 60))
        )

        # ----- Vasopressors (if needed) -----
        if shock_flag == "Y":
            pressor_order_ts = shock_ts + timedelta(
                minutes=int(rng.integers(0, 30))
            )
            pressor_start_ts = pressor_order_ts + timedelta(
                minutes=int(rng.integers(5, 20))
            )
        else:
            pressor_order_ts = None
            pressor_start_ts = None

        # ----- ICU escalation workflow -----
        if shock_flag == "Y":
            icu_request_ts = shock_ts + timedelta(
                minutes=int(rng.integers(20, 60))
            )
            icu_arrival_ts = icu_request_ts + timedelta(
                minutes=int(rng.integers(20, 120))
            )
        else:
            icu_request_ts = None
            icu_arrival_ts = None

        disposition = rng.choice(DISPOSITIONS)  
         
        # ----- Disposition -----
        if disposition == "Discharge":
            dispo_ts = ed_arrival + timedelta(hours=int(rng.integers(1, 6)))
        elif disposition == "Obs":
            dispo_ts = ed_arrival + timedelta(hours=int(rng.integers(4, 12)))
        else:  # Admit
            dispo_ts = ed_arrival + timedelta(hours=int(rng.integers(3, 24)))



        records.append({
            "hospital_id": hospital_id,
            "encounter_id": encounter_id,

            # Core timestamps
            "ed_arrival_ts": ed_arrival,
            "triage_start_ts": triage_start,
            "triage_complete_ts": triage_complete,
            "sepsis_recognition_ts": sepsis_recognition_ts,

            # Workflow timestamps
            "provider_eval_ts": provider_eval_ts,

            "iv_order_ts": iv_order_ts,
            "iv_approval_ts": iv_approval_ts,
            "iv_start_ts": iv_start_ts,

            "lab_order_ts": lab_order_ts,
            "lab_label_ts": lab_label_ts,
            "lab_sent_ts": lab_sent_ts,
            "lab_received_ts": lab_received_ts,
            "lab_result_ts": lab_result_ts,
            "lactate_result_ts": lactate_result_ts,

            "abx_order_ts": abx_order_ts,
            "abx_retrieved_ts": abx_retrieved_ts,
            "abx_admin_ts": abx_admin_ts,

            "fluid_start_ts": fluid_start_ts,
            "fluid_stop_ts": fluid_stop_ts,

            "pressor_order_ts": pressor_order_ts,
            "pressor_start_ts": pressor_start_ts,

            "icu_request_ts": icu_request_ts,
            "icu_arrival_ts": icu_arrival_ts,

            "disposition_ts": dispo_ts,

            # recognition
            "present_on_arrival": "Y" if present_on_arrival else "N",
            "sepsis_recognition_source": recog_source,

            # shock + deterioration
            "shock_flag": shock_flag,
            "shock_ts": shock_ts,
            "severity_score": severity_score,
            "organ_dysfunction_onset_ts": organ_ts,

            # lactate
            "lactate_initial": initial_lactate,
            "lactate_ge_4_flag": lactate_ge_4_flag,
            "lactate_peak": lactate_peak,

            # vasopressors
            "vasopressors_used": vasopressors_used,

            # ABX summary
            "abx_prior_to_recognition": abx_prior,
            "abx_given_at_recognition": abx_at_recog,

            # demographics
            "age_band": rng.choice(AGE_BANDS),
            "sex": rng.choice(SEX),
            "cci_band": rng.choice(CCI_BANDS),

            "disposition": disposition
        })

    return pd.DataFrame(records)

# -------------------------------
# Generate all hospitals
# -------------------------------
all_sepsis = []

for h in HOSPITALS:
    # ±10% hospital-level prevalence variation
    hospital_prevalence = np.random.normal(
        loc=NATIONAL_ED_SEPSIS_PREVALENCE,
        scale=0.0005  # ~9% SD
    )
    hospital_prevalence = np.clip(hospital_prevalence, 0.0045, 0.0065)

    expected = int(ED_VISITS_PER_HOSPITAL * hospital_prevalence)
    n_sepsis = max(1, expected) if FORCE_MIN_ONE_SEPSIS else expected

    df = generate_sepsis_for_hospital(h, n_sepsis)
    df.to_csv(os.path.join(OUTPUT_DIR, f"{h}_mini_synthetic_sepsis.csv"), index=False)
    all_sepsis.append(df)


combined = pd.concat(all_sepsis)
combined.to_csv(os.path.join(OUTPUT_DIR, "combined_mini_synthetic_sepsis.csv"), index=False)
