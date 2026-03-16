import pandas as pd
import numpy as np
import plotly.express as px
from dash import Dash, html, dcc

# ------------------------------
# Load Dataset
# ------------------------------
df = pd.read_csv("data/combined_synthetic_sepsis_epidemiologic.csv")

# Convert timestamps to datetime
time_cols = [
    "ed_arrival_ts", "triage_start_ts", "triage_complete_ts",
    "sepsis_recognition_ts", "shock_ts", "abx_order_ts"
]
for col in time_cols:
    df[col] = pd.to_datetime(df[col], errors="coerce")

# ------------------------------
# Derived Metrics
# ------------------------------

# Sepsis vs Shock classification
df["shock_stage"] = np.where(df["shock_flag"] == "Y", "Septic Shock", "Sepsis Only")

# Time from recognition → antibiotic order
df["recog_to_abx_mins"] = (
    df["abx_order_ts"] - df["sepsis_recognition_ts"]
).dt.total_seconds() / 60

# Time from triage → shock onset
df["time_from_triage_to_shock_mins"] = np.where(
    df["shock_ts"].notnull(),
    (df["shock_ts"] - df["triage_complete_ts"]).dt.total_seconds() / 60,
    np.nan
)

# Clean up negative or impossible times
df["recog_to_abx_mins"] = df["recog_to_abx_mins"].clip(lower=0)
df["time_from_triage_to_shock_mins"] = df["time_from_triage_to_shock_mins"].clip(lower=0)

# Hospital-level summary metrics
metrics = df.groupby("hospital_id").agg(
    total_cases=("encounter_id", "count"),
    pct_poa=("present_on_arrival", lambda x: np.mean(x == "Y") * 100),
    pct_shock=("shock_flag", lambda x: np.mean(x == "Y") * 100),
    median_recog_to_abx=("recog_to_abx_mins", "median"),
    pct_abx_within_15min=("recog_to_abx_mins", lambda x: np.mean(x <= 15) * 100),
    pct_abx_prior_to_recognition=("abx_prior_to_recognition", lambda x: np.mean(x == "Y") * 100)
).reset_index()


# ------------------------------
# Figures
# ------------------------------

# 1️⃣ Sepsis vs. Shock Cases
fig1 = px.histogram(
    df, x="hospital_id", color="shock_stage", barmode="group",
    title="Sepsis vs Septic Shock Cases by Hospital", text_auto=True
)

# 2️⃣ Present on Arrival (POA) vs Acquired in ED
fig2 = px.histogram(
    df, x="hospital_id", color="present_on_arrival", barmode="group",
    title="Sepsis Present on Arrival (POA) vs Acquired in ED"
)

# 3️⃣ Recognition → Antibiotic Order Time
fig3 = px.box(
    df, x="hospital_id", y="recog_to_abx_mins", points="all",
    title="Recognition → Antibiotic Order Time (minutes)"
)

# 4️⃣ Shock Definition Source
fig4 = px.histogram(
    df[df["shock_flag"] == "Y"],
    x="hospital_id", color="shock_definition_source", barmode="stack",
    title="Shock Definition Source (Pressors vs Lactate ≥4)"
)

# 5️⃣ Antibiotic Timing Compliance
fig5 = px.bar(
    metrics, x="hospital_id", y="pct_abx_within_15min",
    title="Antibiotic Given Within 15 Minutes of Recognition (%)",
    text="pct_abx_within_15min"
)

# 5b️⃣ Antibiotics Given Prior to Recognition
fig5b = px.bar(
    metrics, x="hospital_id", y="pct_abx_prior_to_recognition",
    title="Antibiotics Given Prior to Recognition (%)",
    text="pct_abx_prior_to_recognition",
    color="hospital_id"
)


# 6️⃣ Lactate ≥4 vs Vasopressor Use
lact_vaso = df.groupby("hospital_id").agg(
    lactate_ge_4_rate=("lactate_ge_4_flag", lambda x: np.mean(x == "Y") * 100),
    vaso_rate=("vasopressors_used", lambda x: np.mean(x == "Y") * 100)
).reset_index()

fig6 = px.imshow(
    lact_vaso.set_index("hospital_id"),
    title="Lactate ≥4 vs Vasopressor Use (%) by Hospital",
    color_continuous_scale="Blues", text_auto=True
)

# 7️⃣ Time from Triage → Shock Onset
fig7 = px.histogram(
    df[df["shock_flag"] == "Y"],
    x="time_from_triage_to_shock_mins", color="hospital_id", nbins=40,
    title="Time from Triage Completion → Shock Onset (minutes)"
)

# 8️⃣ Age Distribution
fig8 = px.histogram(
    df, x="age_band", color="shock_flag", barmode="group",
    title="Age Distribution: Sepsis vs Septic Shock"
)

# 9️⃣ Comorbidity (CCI) vs Shock
fig9 = px.histogram(
    df, x="cci_band", color="shock_flag", barmode="group",
    title="Comorbidity Level vs Shock Incidence"
)

# 🔟 Disposition by Severity
fig10 = px.histogram(
    df, x="disposition", color="shock_flag", barmode="group",
    title="ED Disposition by Sepsis Severity"
)

# 11️⃣ Performance Comparison
fig11 = px.scatter(
    metrics,
    x="pct_poa", y="median_recog_to_abx",
    color="hospital_id", size="pct_abx_prior_to_recognition",
    title="Hospital Performance: POA Rate vs Recognition → Abx Time",
    labels={
        "pct_poa": "POA (%)",
        "median_recog_to_abx": "Median Recognition→Abx (min)",
        "pct_abx_prior_to_recognition": "Antibiotics Before Recognition (%)"
    }
)

# ------------------------------
# Dashboard Layout
# ------------------------------

app = Dash(__name__)
app.title = "UT-HIP Sepsis Dashboard"

app.layout = html.Div([
    html.H1("UT-HIP Synthetic Sepsis & Shock Dashboard", style={"textAlign": "center"}),

    dcc.Tabs([
        dcc.Tab(label="Overview", children=[
            html.H3("Overall Hospital-Level Metrics"),
            dcc.Graph(figure=fig1),
            dcc.Graph(figure=fig2),
        ]),

        dcc.Tab(label="Recognition & Treatment", children=[
            html.H3("Recognition and Antibiotic Timings"),
            dcc.Graph(figure=fig3),
            dcc.Graph(figure=fig5),
            dcc.Graph(figure=fig5b),
        ]),

        dcc.Tab(label="Shock Details", children=[
            html.H3("Shock Identification and Progression"),
            dcc.Graph(figure=fig4),
            dcc.Graph(figure=fig6),
            dcc.Graph(figure=fig7),
        ]),

        dcc.Tab(label="Demographics & Disposition", children=[
            html.H3("Patient Demographics and Dispositions"),
            dcc.Graph(figure=fig8),
            dcc.Graph(figure=fig9),
            dcc.Graph(figure=fig10),
        ]),

        

        dcc.Tab(label="Performance Comparison", children=[
            html.H3("Hospital Performance Quadrant"),
            dcc.Graph(figure=fig11),
        ])
    ])
])

if __name__ == "__main__":
    app.run(debug=True, port=8050)
