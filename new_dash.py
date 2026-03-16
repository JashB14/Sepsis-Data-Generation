# Revamped Sepsis Quality Dashboard
# - Writes an assets/custom.css file for styling (so you get a separate CSS file)
# - Adds more professional KPI cards, trend line charts, targets, and export
# - Consolidates UI into clearer sections and improves accessibility
# Drop-in replacement for your original app_metrics.py

import os
from datetime import timedelta
import numpy as np
import pandas as pd
import textwrap

import dash
from dash import Dash, dcc, html, dash_table, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go

# ----------------------------
# WRITE ASSETS/CUSTOM CSS (single source file)
# ----------------------------
ASSETS_DIR = "assets"
CSS_PATH = os.path.join(ASSETS_DIR, "custom.css")
if not os.path.isdir(ASSETS_DIR):
    os.makedirs(ASSETS_DIR, exist_ok=True)

CUSTOM_CSS = textwrap.dedent('''
:root{
  --bg: #f7f9fb;
  --card: #ffffff;
  --muted: #6b7280;
  --text: #061224;
  --accent: #005EB8;
  --success: #16a34a;
  --warning: #f59e0b;
  --danger: #ef4444;
  --glass: rgba(255,255,255,0.6);
}

html, body {
  background: var(--bg);
  font-family: 'Inter', 'Segoe UI', Roboto, Arial, sans-serif;
  color: var(--text);
}

.header-row{ padding: 18px 0; }

.kpi-grid{ gap: 0.8rem; }
.kpi-card{ border-radius: 10px; box-shadow: 0 6px 18px rgba(8,20,48,0.06); background: var(--card); padding:14px; }
.kpi-title{ color:var(--muted); font-weight:600; font-size:0.88rem; }
.kpi-value{ font-size:1.6rem; font-weight:800; margin-top:6px; }
.kpi-sub{ font-size:0.82rem; color:var(--muted); }

.section-title{ color:var(--text); font-weight:700; margin-bottom:0.6rem; }
.card-muted{ color:var(--muted); }

.process-btn{ text-align:left; width:100%; padding:12px; border-radius:8px; font-weight:700; }
.process-btn .badge{ float:right; }

.dash-footer{ color:var(--muted); padding:18px 0; text-align:center; }

.table-wrapper{ max-height:420px; overflow:auto; }

/* Responsive tweaks */
@media (max-width: 768px){
  .kpi-value{ font-size:1.25rem; }
}
''')

# write css file (overwrite to keep consistent)
with open(CSS_PATH, 'w') as f:
    f.write(CUSTOM_CSS)

# ----------------------------
# Constants & colors
# ----------------------------
PROCESS_COLORS = {
    "provider": "#4F81BD",
    "iv": "#9BBB59",
    "lab": "#8064A2",
    "abx": "#F79646",
    "fluids": "#C0504D"
}

# ----------------------------
# DATA LOAD
# ----------------------------
CSV_PATH = "data/combined_mini_synthetic_sepsis.csv"
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"{CSV_PATH} not found. Run generator to produce it first.")

# minimal safe parse
parse_dates = [
    "ed_arrival_ts", "triage_start_ts", "triage_complete_ts",
    "sepsis_recognition_ts", "provider_eval_ts",
    "iv_order_ts", "iv_approval_ts", "iv_start_ts",
    "lab_order_ts", "lab_label_ts", "lab_sent_ts", "lab_received_ts", "lab_result_ts", "lactate_result_ts",
    "abx_order_ts", "abx_retrieved_ts", "abx_admin_ts",
    "fluid_start_ts", "fluid_stop_ts",
    "pressor_order_ts", "pressor_start_ts",
    "shock_ts", "organ_dysfunction_onset_ts",
    "icu_request_ts", "icu_arrival_ts",
    "disposition_ts"
]
existing_cols = pd.read_csv(CSV_PATH, nrows=0).columns
parse_dates = [c for c in parse_dates if c in existing_cols]

df = pd.read_csv(CSV_PATH, parse_dates=parse_dates)

# clean hospital_id
if 'hospital_id' not in df.columns:
    df['hospital_id'] = 'HOSP-1'

hospitals = sorted(df['hospital_id'].unique())

# ----------------------------
# UTIL FUNCTIONS
# ----------------------------
def minutes(a, b):
    try:
        return (b - a).dt.total_seconds() / 60.0
    except Exception:
        return pd.Series(np.nan, index=df.index)


def safe_median(series):
    try:
        if series is None:
            return np.nan
        s = series.dropna()
        if s.empty:
            return np.nan
        return float(s.median())
    except Exception:
        return np.nan


def pct_true(series):
    try:
        s = series.dropna()
        if s.empty:
            return np.nan
        return float((s==True).mean() * 100)
    except Exception:
        return np.nan

# ----------------------------
# DERIVATIONS
# ----------------------------
# (same derivations as original with a couple extras)

# Core
df['door_to_triage'] = minutes(df.get('ed_arrival_ts'), df.get('triage_start_ts'))
df['triage_to_alert'] = minutes(df.get('triage_complete_ts'), df.get('sepsis_recognition_ts'))
df['alert_to_provider'] = minutes(df.get('sepsis_recognition_ts'), df.get('provider_eval_ts'))

# IV
df['alert_to_iv_order'] = minutes(df.get('sepsis_recognition_ts'), df.get('iv_order_ts'))
df['iv_order_to_approval'] = minutes(df.get('iv_order_ts'), df.get('iv_approval_ts'))
df['iv_approval_to_start'] = minutes(df.get('iv_approval_ts'), df.get('iv_start_ts'))

# Labs
df['lab_order_to_label'] = minutes(df.get('lab_order_ts'), df.get('lab_label_ts'))
df['label_to_sent'] = minutes(df.get('lab_label_ts'), df.get('lab_sent_ts'))
df['sent_to_received'] = minutes(df.get('lab_sent_ts'), df.get('lab_received_ts'))
df['received_to_result'] = minutes(df.get('lab_received_ts'), df.get('lab_result_ts'))
df['lab_order_to_result'] = minutes(df.get('lab_order_ts'), df.get('lab_result_ts'))

# ABX
df['alert_to_abx_order'] = minutes(df.get('sepsis_recognition_ts'), df.get('abx_order_ts'))
df['abx_order_to_retrieve'] = minutes(df.get('abx_order_ts'), df.get('abx_retrieved_ts'))
df['abx_retrieve_to_admin'] = minutes(df.get('abx_retrieved_ts'), df.get('abx_admin_ts'))
df['door_to_abx'] = minutes(df.get('ed_arrival_ts'), df.get('abx_admin_ts'))
df['abx_within_60'] = df['door_to_abx'] <= 60

# Other
df['alert_to_fluid_start'] = minutes(df.get('sepsis_recognition_ts'), df.get('fluid_start_ts'))
df['ed_los_minutes'] = minutes(df.get('ed_arrival_ts'), df.get('disposition_ts'))

# Shock flag
if 'shock_flag' in df.columns:
    df['shock_flag_bool'] = df['shock_flag'].map({'Y':True,'N':False})
else:
    df['shock_flag_bool'] = False

# compliance proxies
if 'abx_given_at_recognition' in df.columns:
    df['abx_given_at_recognition_bool'] = df['abx_given_at_recognition'].map({'Y':True,'N':False})
else:
    df['abx_given_at_recognition_bool'] = (df['alert_to_abx_order'] <= 15)

if 'lactate_initial' in df.columns:
    df['lactate_ge_4_flag_bool'] = df['lactate_initial'] >= 4
else:
    df['lactate_ge_4_flag_bool'] = False

# date for trends
if 'ed_arrival_ts' in df.columns:
    df['arrival_date'] = pd.to_datetime(df['ed_arrival_ts']).dt.date
    df['arrival_month'] = pd.to_datetime(df['ed_arrival_ts']).dt.to_period('M').dt.to_timestamp()
else:
    df['arrival_date'] = pd.NaT
    df['arrival_month'] = pd.NaT

# ----------------------------
# METRICS per hospital
# ----------------------------

def compute_hospital_metrics(dff):
    m = {}
    m['n_cases'] = int(len(dff))
    m['pct_shock'] = round(100.0 * dff['shock_flag_bool'].mean(), 2) if len(dff)>0 else np.nan
    m['pct_abx_within_60min'] = round(100.0 * dff['abx_within_60'].mean(), 2) if 'abx_within_60' in dff else np.nan
    m['pct_abx_at_recognition'] = round(100.0 * dff['abx_given_at_recognition_bool'].mean(), 2) if 'abx_given_at_recognition_bool' in dff else np.nan
    m['pct_lactate_ge_4'] = round(100.0 * dff['lactate_ge_4_flag_bool'].mean(), 2) if 'lactate_ge_4_flag_bool' in dff else np.nan

    # medians
    cols = {
        'door_to_triage':'Median Door→Triage (min)',
        'triage_to_alert':'Median Triage→Alert (min)',
        'alert_to_provider':'Median Alert→Provider (min)',
        'door_to_abx':'Median Door→ABX (min)',
        'lab_order_to_result':'Median Lab order→Result (min)',
        'ed_los_minutes':'Median ED LOS (min)'
    }
    for c,label in cols.items():
        m[label] = round(safe_median(dff.get(c)),1) if c in dff else np.nan

    # process-compliance counts
    m['pct_triage_over_60min'] = round(100.0 * (dff['triage_to_alert']>60).mean(),2) if 'triage_to_alert' in dff else np.nan
    m['pct_door_to_abx_over_60min'] = round(100.0 * (dff['door_to_abx']>60).mean(),2) if 'door_to_abx' in dff else np.nan

    return m

metrics_list = []
for h in hospitals:
    metrics_list.append({'hospital_id':h, **compute_hospital_metrics(df[df['hospital_id']==h])})
metrics_df = pd.DataFrame(metrics_list)

# ----------------------------
# DASH APP
# ----------------------------
app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP,
                                           "https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap"], suppress_callback_exceptions=True)
server = app.server

# top header
header = dbc.Row([
    dbc.Col(html.H2('Sepsis Quality Dashboard', style={'marginBottom':0}), width=8),
    dbc.Col(html.Div(['High-quality QI dashboard • benchmarking • trends'], className='card-muted', style={'textAlign':'right'}), width=4)
], align='center', className='header-row')

# KPI helper
def kpi_card(title, id_val, subtitle=None, color=None):
    accent = color if color else '#005EB8'
    return dbc.Card([
        html.Div(title, className='kpi-title'),
        html.Div(id=id_val, className='kpi-value'),
        html.Div(subtitle if subtitle else '', className='kpi-sub')
    ], className='kpi-card')

card_metrics = [
    ('Cases','card-n-cases','Total cases (selected hospital)'),
    ('Median Door → Triage (min)','card-door-triage','Median time from ED arrival to triage'),
    ('Median Triage → Alert (min)','card-triage-alert','Median time from triage complete to alert'),
    ('Median Door → ABX (min)','card-door-abx','Median time from ED arrival to first antibiotic'),
    ('% ABX ≤ 60 min','card-abx-60','Percent of patients receiving antibiotics within 60 min'),
    ('Median Lab TAT (min)','card-lab-tat','Median lab order→result'),
]

# Layout
app.layout = dbc.Container([header,
    dbc.Row([
        dbc.Col(html.Div([
            html.Label('Select hospital', className='kpi-sub'),
            dcc.Dropdown(id='hospital-select', options=[{'label':h,'value':h} for h in hospitals], value=hospitals[0], clearable=False)
        ]), width=4),
        dbc.Col(html.Div([
            html.Label('Compare to', className='kpi-sub'),
            dcc.Dropdown(id='compare-select', options=[{'label':'All hospitals (pooled)','value':'ALL'}]+[{'label':h,'value':h} for h in hospitals], value='ALL', clearable=False)
        ]), width=4),
        dbc.Col(html.Div(dbc.Button('Export CSV', id='export-btn', color='secondary', outline=True), style={'textAlign':'right'}), width=4)
    ], className='mb-3'),

    # KPI grid
    dbc.Row([dbc.Col(kpi_card(*c), width=2) for c in card_metrics], className='kpi-grid mb-3'),

    dbc.Row([
        dbc.Col(dbc.Card([dbc.CardBody([
            html.H5('Performance Percentiles', className='section-title'),
            html.Div(id='percentile-section')
        ])]), width=4),

        dbc.Col(dbc.Card([dbc.CardBody([
            html.H5('Trends — Monthly medians', className='section-title'),
            dcc.Graph(id='monthly-trends', style={'height':'320px'})
        ])]), width=8)
    ], className='mb-3'),


    dbc.Row([
        dbc.Col(dbc.Card([dbc.CardHeader('Hospital summary metrics (table)'), dbc.CardBody(html.Div(dash_table.DataTable(id='metrics-table', columns=[{'name':c,'id':c} for c in metrics_df.columns], data=metrics_df.to_dict('records'), page_size=8, style_table={'overflowX':'auto'}, style_cell={'fontFamily':'Inter, Arial','fontSize':12}) , className='table-wrapper'))]), width=12)
    ], className='mb-3'),

    dbc.Row([
        dbc.Col(dbc.Card(dbc.CardBody([html.H5('Median key times', className='section-title'), dcc.Graph(id='median-times-bar')])), width=6),
        dbc.Col(dbc.Card(dbc.CardBody([html.H5('Shock vs No Shock', className='section-title'), dcc.Graph(id='shock-pie')])), width=6),
    ], className='mb-3'),

    dbc.Row([
        dbc.Col(dbc.Card(dbc.CardBody([html.H5('Door → Antibiotic: distribution', className='section-title'), dcc.Graph(id='door-to-abx-dist')])), width=6),
        dbc.Col(dbc.Card(dbc.CardBody([html.H5('Lab turnaround: distribution', className='section-title'), dcc.Graph(id='lab-turnaround-dist')])), width=6),
    ], className='mb-3'),

    dbc.Row([
        dbc.Col(dbc.Card(dbc.CardBody([html.H5('Workflow processes', className='section-title'),
            html.Div(id='process-accordion')
        ])), width=12)
    ], className='mb-3'),

    html.Div('Data simulated — metrics computed from synthetic timestamps.', className='dash-footer')
], fluid=True)

# ----------------------------
# CALLBACKS
# ----------------------------
@app.callback(
    [Output('card-n-cases','children'),
     Output('card-door-triage','children'),
     Output('card-triage-alert','children'),
     Output('card-door-abx','children'),
     Output('card-abx-60','children'),
     Output('card-lab-tat','children'),
     Output('metrics-table','data'),
     Output('median-times-bar','figure'),
     Output('shock-pie','figure'),
     Output('door-to-abx-dist','figure'),
     Output('lab-turnaround-dist','figure'),
     Output('percentile-section','children'),
     Output('monthly-trends','figure')],
    [Input('hospital-select','value'), Input('compare-select','value')]
)
def update_all(selected_hospital, compare_to):
    compare_df = df.copy() if compare_to=='ALL' else df[df['hospital_id']==compare_to]
    dff = df[df['hospital_id']==selected_hospital]

    # KPI values
    n_cases = int(dff.shape[0])
    door_triage_med = safe_median(dff['door_to_triage'])
    triage_alert_med = safe_median(dff['triage_to_alert'])
    door_abx_med = safe_median(dff['door_to_abx'])
    abx_60_pct = round(100.0 * dff['abx_within_60'].mean(),2) if 'abx_within_60' in dff else np.nan
    lab_tat_med = safe_median(dff['lab_order_to_result'])

    # metrics table
    metrics_list = []
    for h in hospitals:
        metrics_list.append({'hospital_id':h, **compute_hospital_metrics(df[df['hospital_id']==h])})

    # median times bar
    time_cols = {
        'Door→Triage':'door_to_triage',
        'Triage→Alert':'triage_to_alert',
        'Alert→Provider':'alert_to_provider',
        'Alert→ABX order':'alert_to_abx_order',
        'Door→ABX':'door_to_abx',
        'Lab order→Result':'lab_order_to_result'
    }
    med_vals = []
    for label,col in time_cols.items():
        med_vals.append({'metric':label,'value':safe_median(dff.get(col))})
    med_df = pd.DataFrame(med_vals)
    fig_bar = px.bar(med_df, x='metric', y='value', text='value')
    fig_bar.update_layout(title=f'Median key times — {selected_hospital}', yaxis_title='Minutes', plot_bgcolor='white')

    # shock pie
    if 'shock_flag_bool' in dff:
        sc = dff['shock_flag_bool'].map({True:'Shock', False:'No Shock'}).value_counts().reset_index()
        sc.columns=['shock','count']
        fig_pie = px.pie(sc, names='shock', values='count', title='Shock vs No Shock')
    else:
        fig_pie = px.pie(names=['No data'], values=[1], title='Shock vs No Shock')

    # distributions
    fig_door_abx = px.box(dff, y='door_to_abx', points='all', title=f'Door→ABX distribution ({selected_hospital})')
    fig_lab_turn = px.box(dff, y='lab_order_to_result', points='all', title=f'Lab order→Result distribution ({selected_hospital})')

    # percentiles (against hospital medians)
    percentile_metrics = {
        'Door → Triage (min)':'Median Door→Triage (min)',
        'Triage → Alert (min)':'Median Triage→Alert (min)',
        'Alert → Provider (min)':'Median Alert→Provider (min)',
        'Door → ABX (min)':'Median Door→ABX (min)',
        'Lab Order → Result (min)':'Median Lab order→Result (min)'
    }
    percentile_rows = []
    metrics_df_local = pd.DataFrame(metrics_list)
    for label_display, metrics_df_col in percentile_metrics.items():
        sel_row = metrics_df_local[metrics_df_local['hospital_id']==selected_hospital]
        sel_val = sel_row.get(metrics_df_col).values[0] if not sel_row.empty and metrics_df_col in sel_row else np.nan
        all_vals = metrics_df_local[metrics_df_col].values if metrics_df_col in metrics_df_local else np.array([np.nan])
        # compute percentile
        arr = np.array([v for v in all_vals if not np.isnan(v)])
        if len(arr)==0 or np.isnan(sel_val):
            pct = np.nan
        else:
            pct = round(100.0 * (np.sum(arr <= sel_val)/len(arr)),1)

        if np.isnan(pct):
            color='secondary'; bar_pct=0; pct_label='N/A'
        else:
            bar_pct = pct
            if pct>=75:
                color='success'
            elif pct>=50:
                color='warning'
            else:
                color='danger'
            pct_label = f"{pct}th"
        percentile_rows.append(dbc.Row([dbc.Col(html.Div(label_display), width=6), dbc.Col(html.Div(pct_label, style={'textAlign':'right','fontWeight':700}), width=2), dbc.Col(dbc.Progress(value=bar_pct, color=color, style={'height':'12px','marginTop':'6px'}), width=4)], align='center', className='mb-2'))

    percentile_block = dbc.Card(dbc.CardBody(percentile_rows))

    # Monthly trends
    if 'arrival_month' in dff and not dff['arrival_month'].isna().all():
        grp = dff.groupby('arrival_month').agg(
            door_to_triage_med = ('door_to_triage','median'),
            door_to_abx_med = ('door_to_abx','median'),
            lab_tat_med = ('lab_order_to_result','median')
        ).reset_index()
        fig_trend = go.Figure()
        if not grp.empty:
            fig_trend.add_trace(go.Scatter(x=grp['arrival_month'], y=grp['door_to_triage_med'], mode='lines+markers', name='Door→Triage'))
            fig_trend.add_trace(go.Scatter(x=grp['arrival_month'], y=grp['door_to_abx_med'], mode='lines+markers', name='Door→ABX'))
            fig_trend.update_layout(xaxis_title='Month', yaxis_title='Median minutes', template='plotly_white')
        else:
            fig_trend = px.line(title='No trend data')
    else:
        fig_trend = px.line(title='No trend data')

    return (
        f"{n_cases}",
        f"{door_triage_med if not np.isnan(door_triage_med) else '—'}",
        f"{triage_alert_med if not np.isnan(triage_alert_med) else '—'}",
        f"{door_abx_med if not np.isnan(door_abx_med) else '—'}",
        f"{abx_60_pct if not np.isnan(abx_60_pct) else '—'}%",
        f"{lab_tat_med if not np.isnan(lab_tat_med) else '—'}",
        metrics_list,
        fig_bar,
        fig_pie,
        fig_door_abx,
        fig_lab_turn,
        percentile_block,
        fig_trend
    )


# Workflow processes -> build accordion dynamically
@app.callback(Output('process-accordion','children'), Input('hospital-select','value'))
def build_process_accordion(hospital):
    dff = df[df['hospital_id']==hospital]
    items = []
    # provide the same PROCESS_GROUPS logic but inline for clarity
    PROCESS_GROUPS = {
        'provider':{
            'title':'Provider Process', 'summary_metric':'alert_to_provider', 'substeps':['triage_start_ts','provider_eval_ts','sepsis_recognition_ts'], 'intervals':['door_to_triage','triage_to_alert','alert_to_provider']
        },
        'iv':{'title':'IV Process','summary_metric':'iv_order_to_approval','substeps':['iv_order_ts','iv_approval_ts','iv_start_ts'],'intervals':['alert_to_iv_order','iv_order_to_approval','iv_approval_to_start']},
        'lab':{'title':'Lab Process','summary_metric':'lab_order_to_result','substeps':['lab_order_ts','lab_label_ts','lab_sent_ts','lab_received_ts','lab_result_ts'],'intervals':['lab_order_to_label','label_to_sent','sent_to_received','received_to_result','lab_order_to_result']},
        'abx':{'title':'Antibiotics Process','summary_metric':'door_to_abx','substeps':['abx_order_ts','abx_retrieved_ts','abx_admin_ts'],'intervals':['alert_to_abx_order','abx_order_to_retrieve','abx_retrieve_to_admin','door_to_abx']},
        'fluids':{'title':'Fluids Process','summary_metric':'alert_to_fluid_start','substeps':['fluid_start_ts'],'intervals':['alert_to_fluid_start']}
    }
    for k,cfg in PROCESS_GROUPS.items():
        med = safe_median(dff.get(cfg['summary_metric']))
        # intervals list
        interval_list = [html.Li(f"{i}: {round(safe_median(dff.get(i)),1) if not np.isnan(safe_median(dff.get(i))) else '—'} min") for i in cfg['intervals']]
        substeps_list = [html.Li(s) for s in cfg['substeps']]
        # small sparkline
        spark = px.box(dff, y=cfg['summary_metric'], points='outliers') if cfg['summary_metric'] in dff else px.line(title='No data')
        card = dbc.Card([
            dbc.CardBody([
                html.H5(cfg['title']),
                html.Div(f"Median: {round(med,1) if not np.isnan(med) else '—'} min", className='card-muted'),
                dbc.Row([dbc.Col(html.Div([html.H6('Substeps'), html.Ul(substeps_list)]), width=4), dbc.Col(html.Div([html.H6('Intervals'), html.Ul(interval_list)]), width=4), dbc.Col(dcc.Graph(figure=spark, style={'height':'180px'}), width=4)])
            ])
        ], className='mb-3')
        items.append(dbc.AccordionItem(card, title=cfg['title']))
    return dbc.Accordion(children=items, start_collapsed=True)

# simple export
@app.callback(Output('export-btn','href'), Input('hospital-select','value'))
def export_csv_link(hospital):
    dff = df[df['hospital_id']==hospital]
    path = f"/download/{hospital}.csv"
    # write to assets for quick access; in production use secure endpoints
    outdir = 'assets/exports'
    os.makedirs(outdir, exist_ok=True)
    fn = os.path.join(outdir, f"{hospital}.csv")
    dff.to_csv(fn, index=False)
    return fn

# ----------------------------
# RUN
# ----------------------------
if __name__ == '__main__':
    app.run(debug=True, port=8050)
