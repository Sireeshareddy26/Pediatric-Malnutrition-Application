import streamlit as st
import torch
import timm
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import gdown
import os
import sqlite3
import json
import math
from datetime import date, datetime
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Child Malnutrition Detector",
    page_icon="👶",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .block-container { padding-top: 1.2rem; }
  .result-box {
    padding: 18px; border-radius: 12px;
    border: 2px solid; text-align: center; margin: 8px 0;
  }
  .r-healthy  { border-color:#22c55e; background:rgba(34,197,94,.08); }
  .r-warn     { border-color:#f59e0b; background:rgba(245,158,11,.08); }
  .r-severe   { border-color:#ef4444; background:rgba(239,68,68,.08); }
  .sam-box {
    padding:14px; border-radius:10px;
    border:2px solid #ef4444; background:rgba(239,68,68,.08); margin:8px 0;
  }
  .photo-tip {
    background:rgba(59,130,246,.06);
    border:1px solid rgba(59,130,246,.2);
    border-radius:8px; padding:10px; font-size:.85rem;
  }
  div[data-testid="stMetricValue"] { font-size: 1.25rem; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Model — unchanged from original
# ─────────────────────────────────────────────────────────────
MODEL_URL  = "https://drive.google.com/uc?id=15gx3S_tp2HEF8sXawQi8-PuPNh2RqQ0Y"
MODEL_PATH = "best_multiclass_4view_anthrovision.pth"
CLASS_NAMES = ['Healthy', 'Underweight', 'Stunted', 'Stunted and Underweight']

class MultiModalNet(torch.nn.Module):
    def __init__(self, clinical_dim=13, num_classes=4):
        super().__init__()
        self.backbone = timm.create_model(
            'efficientnet_b2', pretrained=False, num_classes=256)
        self.image_fc = torch.nn.Sequential(
            torch.nn.Linear(256, 128), torch.nn.ReLU(), torch.nn.Dropout(0.3))
        self.clinical_net = torch.nn.Sequential(
            torch.nn.Linear(clinical_dim, 128), torch.nn.ReLU(),
            torch.nn.Dropout(0.3), torch.nn.Linear(128, 128))
        self.fusion = torch.nn.Sequential(
            torch.nn.Linear(256, 64), torch.nn.ReLU(),
            torch.nn.Dropout(0.2), torch.nn.Linear(64, num_classes))

    def forward(self, imgs4, clinical):
        B, V, C, H, W = imgs4.shape
        imgs_flat = imgs4.view(B * V, C, H, W)
        img_feats = self.backbone(imgs_flat).view(B, V, 256).mean(1)
        img_feats = self.image_fc(img_feats)
        clin_feats = self.clinical_net(clinical)
        combined = torch.cat([img_feats, clin_feats], dim=1)
        return self.fusion(combined)


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading model from Google Drive..."):
            gdown.download(MODEL_URL, MODEL_PATH, quiet=False)
    device = torch.device("cpu")
    model = MultiModalNet()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model, device


def predict_category(imgs, model, device):
    transform = transforms.Compose([
        transforms.Resize((288, 288)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    while len(imgs) < 4:
        imgs.append(imgs[-1] if imgs else Image.new("RGB", (288, 288), (128, 128, 128)))
    imgs4    = torch.stack([transform(img) for img in imgs[:4]]).unsqueeze(0)
    clinical = torch.zeros(1, 13).to(device)
    with torch.no_grad():
        logits     = model(imgs4.to(device), clinical.to(device))
        probs      = torch.softmax(logits, 1)[0]
        pred_idx   = torch.argmax(logits, 1).item()
        confidence = probs.max().item() * 100
    return CLASS_NAMES[pred_idx], confidence, probs.cpu().numpy()


# ─────────────────────────────────────────────────────────────
# WHO anthropometric helpers
# ─────────────────────────────────────────────────────────────
def _lms_z(x, L, M, S):
    if x <= 0 or M <= 0:
        return float("nan")
    z = math.log(x / M) / S if abs(L) < 1e-6 else ((x / M) ** L - 1) / (L * S)
    return max(-6.0, min(6.0, z))

# LMS tables: (age_months, L, M, S)  sex 1=Male 2=Female
_WFA = {
    1: [(0,.349,3.346,.146),(3,.238,6.376,.118),(6,.382,7.934,.107),
        (9,.431,9.180,.106),(12,.402,9.968,.117),(18,.259,11.296,.123),
        (24,.065,12.456,.128),(30,-.116,13.676,.133),(36,-.258,14.869,.136),
        (42,-.370,16.022,.139),(48,-.460,17.154,.141),(54,-.530,18.277,.143),
        (60,-.594,19.375,.145),(72,-.676,21.442,.148),(84,-.739,23.511,.153),
        (96,-.790,25.630,.158),(108,-.834,27.862,.163),(120,-.873,30.267,.168),
        (132,-.908,32.948,.174),(144,-.941,35.974,.181)],
    2: [(0,.381,3.232,.142),(3,.237,5.846,.126),(6,.384,7.297,.116),
        (9,.427,8.380,.115),(12,.389,9.172,.122),(18,.243,10.539,.128),
        (24,.056,11.748,.132),(30,-.127,12.939,.138),(36,-.269,14.102,.142),
        (42,-.382,15.244,.144),(48,-.473,16.374,.147),(54,-.548,17.496,.149),
        (60,-.611,18.594,.151),(72,-.692,20.627,.156),(84,-.756,22.700,.161),
        (96,-.808,24.853,.167),(108,-.853,27.257,.174),(120,-.893,29.980,.182),
        (132,-.929,33.104,.191),(144,-.963,36.749,.201)],
}
_HFA = {
    1: [(0,1,49.88,.038),(3,1,61.44,.036),(6,1,67.62,.035),(9,1,72.74,.034),
        (12,1,76.99,.033),(18,1,84.19,.034),(24,1,91.20,.034),(30,1,95.45,.034),
        (36,1,99.11,.036),(42,1,102.74,.036),(48,1,106.27,.036),(54,1,109.64,.036),
        (60,1,112.86,.035),(72,1,119.29,.036),(84,1,125.40,.038),(96,1,131.49,.039),
        (108,1,137.23,.041),(120,1,143.49,.042),(132,1,149.85,.044),(144,1,155.67,.046)],
    2: [(0,1,49.15,.038),(3,1,59.80,.036),(6,1,65.73,.037),(9,1,70.82,.036),
        (12,1,75.26,.035),(18,1,82.69,.035),(24,1,89.95,.034),(30,1,94.38,.035),
        (36,1,98.15,.036),(42,1,101.84,.036),(48,1,105.35,.036),(54,1,108.70,.036),
        (60,1,111.94,.035),(72,1,118.14,.037),(84,1,124.51,.040),(96,1,130.94,.042),
        (108,1,137.20,.045),(120,1,143.46,.047),(132,1,149.64,.050),(144,1,155.36,.053)],
}

def _interp(table, key):
    pts = sorted(table, key=lambda r: r[0])
    if key <= pts[0][0]:  return pts[0][1], pts[0][2], pts[0][3]
    if key >= pts[-1][0]: return pts[-1][1], pts[-1][2], pts[-1][3]
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if a[0] <= key <= b[0]:
            f = (key - a[0]) / (b[0] - a[0])
            return (a[1]+f*(b[1]-a[1]), a[2]+f*(b[2]-a[2]), a[3]+f*(b[3]-a[3]))

def calc_waz(wt, age, sex):
    L, M, S = _interp(_WFA[sex], age);  return _lms_z(wt, L, M, S)

def calc_haz(ht, age, sex):
    L, M, S = _interp(_HFA[sex], age);  return _lms_z(ht, L, M, S)

def calc_wfh(wt, ht, sex):
    age_proxy = max(0, min(144, (ht - 49) * 1.2))
    L, M, S = _interp(_WFA[sex], age_proxy)
    return _lms_z(wt, L, M * 0.95, S)

def calc_baz(bmi, age, sex):
    L, M, S = _interp(_WFA[sex], age)
    bmi_M = 13.5 + age * 0.04
    return _lms_z(bmi, L, bmi_M, S)

def classify_z(z, idx="waz"):
    if z is None or (isinstance(z, float) and math.isnan(z)):
        return "Unknown", "gray"
    if idx == "wfh":
        if z > 3:   return "Obese", "purple"
        if z > 2:   return "Overweight", "blue"
        if z >= -2: return "Normal", "green"
        if z >= -3: return "Moderate Wasting / MAM", "orange"
        return "Severe Wasting / SAM", "red"
    if z >= -2: return "Normal", "green"
    if z >= -3: return "Moderate", "orange"
    return "Severe", "red"

def classify_muac(v):
    if not v or v <= 0: return "Not recorded", "gray", "⚪"
    if v >= 12.5: return "Normal  (Green Zone  ≥ 12.5 cm)", "green",  "🟢"
    if v >= 11.5: return "MAM  (Yellow Zone  11.5 – 12.4 cm)", "orange", "🟡"
    return "SAM  (Red Zone  < 11.5 cm)", "red", "🔴"

def sam_criteria(wfh_z, muac, edema):
    out = []
    if wfh_z and not math.isnan(wfh_z) and wfh_z < -3:
        out.append(f"WFH z-score < −3 SD  (z = {wfh_z:.2f})")
    if muac and muac < 11.5:
        out.append(f"MUAC < 11.5 cm  ({muac:.1f} cm measured)")
    if edema:
        out.append("Bilateral pitting oedema present (pathognomonic of SAM)")
    return out

def full_anthro(wt, ht, age, sex, muac=None, edema=False):
    bmi = wt / (ht / 100) ** 2
    waz = calc_waz(wt, age, sex)
    haz = calc_haz(ht, age, sex)
    wfh = calc_wfh(wt, ht, sex)
    baz = calc_baz(bmi, age, sex)
    return dict(
        bmi=round(bmi, 2), waz=round(waz, 3), haz=round(haz, 3),
        wfh=round(wfh, 3), baz=round(baz, 3), muac=muac or 0,
        sam=sam_criteria(wfh, muac, edema),
    )

def overall_label(haz, waz):
    s = haz < -2;  u = waz < -2
    if s and u: return "Stunted + Underweight", "#dc2626"
    if s:       return "Stunted",               "#d97706"
    if u:       return "Underweight",           "#d97706"
    return "Healthy", "#16a34a"


# ─────────────────────────────────────────────────────────────
# WHO reference curves for plotting
# ─────────────────────────────────────────────────────────────
def _ref_curves(table, sex, ages):
    rows = []
    for a in ages:
        L, M, S = _interp(table[sex], a)
        row = {"age": a}
        for sd in [-3, -2, 0, 2, 3]:
            if abs(L) < 1e-6:
                x = M * math.exp(sd * S)
            else:
                x = M * (1 + L * S * sd) ** (1 / L)
            row[f"sd{sd}"] = round(x, 3)
        rows.append(row)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# SQLite database
# ─────────────────────────────────────────────────────────────
DB = "pmda.db"

def db_init():
    with sqlite3.connect(DB) as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL COLLATE NOCASE,
            sex  INTEGER NOT NULL,
            created_at TEXT DEFAULT (datetime('now','localtime'))
        );
        CREATE TABLE IF NOT EXISTS records (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL REFERENCES patients(id),
            rec_date   TEXT NOT NULL,
            age_months REAL, weight_kg REAL, height_cm REAL,
            muac_cm    REAL, edema INTEGER DEFAULT 0,
            bmi REAL, waz REAL, haz REAL, wfh REAL, baz REAL,
            sam_json   TEXT, overall_label TEXT,
            ai_label TEXT, ai_conf REAL, ai_probs TEXT,
            created_at TEXT DEFAULT (datetime('now','localtime'))
        );
        CREATE UNIQUE INDEX IF NOT EXISTS uq_rec
            ON records(patient_id, rec_date);
        """)

db_init()

def upsert_patient(name, sex):
    with sqlite3.connect(DB) as c:
        row = c.execute(
            "SELECT id FROM patients WHERE name=?", (name,)).fetchone()
        if row: return row[0]
        cur = c.execute("INSERT INTO patients(name,sex) VALUES(?,?)", (name, sex))
        return cur.lastrowid

def save_record(pid, rec_date, age, wt, ht, anthro,
                muac, edema, ai_label, ai_conf, ai_probs):
    lbl, _ = overall_label(anthro["haz"], anthro["waz"])
    probs_json = None
    if ai_probs is not None:
        probs_json = json.dumps(
            ai_probs.tolist() if hasattr(ai_probs, 'tolist') else list(ai_probs))
    with sqlite3.connect(DB) as c:
        c.execute("""
            INSERT OR REPLACE INTO records
              (patient_id, rec_date, age_months, weight_kg, height_cm,
               muac_cm, edema, bmi, waz, haz, wfh, baz,
               sam_json, overall_label, ai_label, ai_conf, ai_probs)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (pid, str(rec_date), age, wt, ht,
              muac or 0, int(edema),
              anthro["bmi"], anthro["waz"], anthro["haz"],
              anthro["wfh"], anthro["baz"],
              json.dumps(anthro["sam"]), lbl,
              ai_label, ai_conf, probs_json))

def get_patients():
    with sqlite3.connect(DB) as c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in
                c.execute("SELECT * FROM patients ORDER BY name").fetchall()]

def get_records(pid):
    with sqlite3.connect(DB) as c:
        c.row_factory = sqlite3.Row
        rows = c.execute(
            "SELECT * FROM records WHERE patient_id=? ORDER BY rec_date",
            (pid,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        for k in ["sam_json", "ai_probs"]:
            if d.get(k):
                try: d[k] = json.loads(d[k])
                except: pass
        out.append(d)
    return out


# ─────────────────────────────────────────────────────────────
# Plotly chart helpers
# ─────────────────────────────────────────────────────────────
_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Arial", size=11),
    margin=dict(l=52, r=16, t=38, b=46),
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02,
                xanchor="right", x=1),
)

def _add_ref_bands(fig, ref):
    ages = list(ref["age"])
    for hi, lo, col in [
        ("sd2",  "sd-2", "rgba(34,197,94,0.10)"),
        ("sd3",  "sd2",  "rgba(245,158,11,0.10)"),
        ("sd-2", "sd-3", "rgba(245,158,11,0.10)"),
    ]:
        if hi in ref.columns and lo in ref.columns:
            fig.add_trace(go.Scatter(
                x=ages + ages[::-1],
                y=list(ref[hi]) + list(ref[lo])[::-1],
                fill="toself", fillcolor=col,
                line=dict(color="rgba(0,0,0,0)"),
                showlegend=False, hoverinfo="skip",
            ))

def _add_ref_lines(fig, ref):
    for sd, lbl, dash, col in [
        ("sd-3", "−3 SD", "dot",   "#ef4444"),
        ("sd-2", "−2 SD", "dash",  "#f59e0b"),
        ("sd0",  "Median","solid", "#9ca3af"),
        ("sd2",  "+2 SD", "dash",  "#22c55e"),
        ("sd3",  "+3 SD", "dot",   "#3b82f6"),
    ]:
        if sd in ref.columns:
            fig.add_trace(go.Scatter(
                x=ref["age"], y=ref[sd], mode="lines",
                line=dict(color=col, width=1.1, dash=dash),
                name=lbl, hoverinfo="skip",
            ))

def chart_wfa(records, sex, name):
    ref = _ref_curves(_WFA, sex, list(range(0, 145)))
    fig = go.Figure()
    _add_ref_bands(fig, ref)
    _add_ref_lines(fig, ref)
    if records:
        xs = [r["age_months"] for r in records]
        ys = [r["weight_kg"]  for r in records]
        ht = [f"Date: {r['rec_date']}<br>Age: {r['age_months']:.1f} m<br>"
              f"Weight: {r['weight_kg']:.1f} kg<br>WAZ: {r.get('waz', 0):.2f}"
              for r in records]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines+markers", name=name,
            line=dict(color="#2563eb", width=2),
            marker=dict(size=8, color="#2563eb", line=dict(color="white", width=1.5)),
            text=ht, hoverinfo="text"))
    fig.update_layout(**_LAYOUT,
        title=dict(text="Weight-for-Age (WFA)", x=.5),
        xaxis=dict(title="Age (months)", gridcolor="rgba(0,0,0,.05)"),
        yaxis=dict(title="Weight (kg)",  gridcolor="rgba(0,0,0,.05)"), height=370)
    return fig

def chart_hfa(records, sex, name):
    ref = _ref_curves(_HFA, sex, list(range(0, 145)))
    fig = go.Figure()
    _add_ref_bands(fig, ref)
    _add_ref_lines(fig, ref)
    if records:
        xs = [r["age_months"] for r in records]
        ys = [r["height_cm"]  for r in records]
        ht = [f"Date: {r['rec_date']}<br>Age: {r['age_months']:.1f} m<br>"
              f"Height: {r['height_cm']:.1f} cm<br>HAZ: {r.get('haz', 0):.2f}"
              for r in records]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines+markers", name=name,
            line=dict(color="#059669", width=2),
            marker=dict(size=8, color="#059669", line=dict(color="white", width=1.5)),
            text=ht, hoverinfo="text"))
    fig.update_layout(**_LAYOUT,
        title=dict(text="Height/Length-for-Age (HFA)", x=.5),
        xaxis=dict(title="Age (months)",       gridcolor="rgba(0,0,0,.05)"),
        yaxis=dict(title="Height/Length (cm)", gridcolor="rgba(0,0,0,.05)"), height=370)
    return fig

def chart_zscore_trend(records, name):
    if not records: return go.Figure()
    dates = [r["rec_date"] for r in records]
    fig   = go.Figure()
    for y, dash, col, ann in [
        (0,  "solid", "#9ca3af", "Median"),
        (-2, "dash",  "#f59e0b", "−2 SD"),
        (-3, "dot",   "#ef4444", "−3 SD"),
    ]:
        fig.add_hline(y=y, line_dash=dash, line_color=col, line_width=1.2,
                      annotation_text=ann, annotation_font_size=9)
    for key, lbl, col in [
        ("waz","WAZ","#3b82f6"), ("haz","HAZ","#059669"),
        ("wfh","WFH","#f97316"), ("baz","BAZ","#8b5cf6"),
    ]:
        vs = [r.get(key) for r in records]
        if any(v is not None for v in vs):
            fig.add_trace(go.Scatter(
                x=dates, y=vs, mode="lines+markers", name=lbl,
                line=dict(color=col, width=2),
                marker=dict(size=6, color=col, line=dict(color="white", width=1)),
                connectgaps=True))
    fig.update_layout(**_LAYOUT,
        title=dict(text="Z-Score Longitudinal Trends", x=.5),
        xaxis=dict(title="Date",    gridcolor="rgba(0,0,0,.05)"),
        yaxis=dict(title="Z-Score", gridcolor="rgba(0,0,0,.05)", range=[-5, 4]),
        height=390)
    return fig

def chart_muac(records, name):
    fig = go.Figure()
    fig.add_hrect(y0=12.5, y1=20,   fillcolor="rgba(34,197,94,.10)",  line_width=0,
                  annotation_text="Normal ≥12.5",   annotation_font_size=9)
    fig.add_hrect(y0=11.5, y1=12.5, fillcolor="rgba(245,158,11,.15)", line_width=0,
                  annotation_text="MAM 11.5–12.4",  annotation_font_size=9)
    fig.add_hrect(y0=0,    y1=11.5, fillcolor="rgba(239,68,68,.10)",  line_width=0,
                  annotation_text="SAM < 11.5",      annotation_font_size=9)
    fig.add_hline(y=12.5, line_dash="dash", line_color="#22c55e", line_width=1.2)
    fig.add_hline(y=11.5, line_dash="dash", line_color="#ef4444", line_width=1.2)
    rr = [r for r in records if r.get("muac_cm") and r["muac_cm"] > 0]
    if rr:
        xs = [r["rec_date"] for r in rr]
        ys = [r["muac_cm"]  for r in rr]
        mc = ["#22c55e" if v >= 12.5 else ("#f59e0b" if v >= 11.5 else "#ef4444") for v in ys]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines+markers", name="MUAC",
            line=dict(color="#374151", width=2),
            marker=dict(size=9, color=mc, line=dict(color="white", width=1.5))))
    fig.update_layout(**_LAYOUT,
        title=dict(text="MUAC Trend", x=.5),
        xaxis=dict(title="Date",      gridcolor="rgba(0,0,0,.05)"),
        yaxis=dict(title="MUAC (cm)", gridcolor="rgba(0,0,0,.05)", range=[9, 17]),
        height=340)
    return fig

def chart_wt_ht(records, name):
    if not records: return go.Figure()
    dates = [r["rec_date"]  for r in records]
    wts   = [r["weight_kg"] for r in records]
    hts   = [r["height_cm"] for r in records]
    fig   = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=dates, y=wts, mode="lines+markers",
        name="Weight (kg)", line=dict(color="#2563eb", width=2),
        marker=dict(size=7, color="#2563eb", line=dict(color="white", width=1))),
        secondary_y=False)
    fig.add_trace(go.Scatter(x=dates, y=hts, mode="lines+markers",
        name="Height (cm)", line=dict(color="#059669", width=2),
        marker=dict(size=7, color="#059669", line=dict(color="white", width=1))),
        secondary_y=True)
    fig.update_layout(**_LAYOUT,
        title=dict(text="Weight & Height Over Time", x=.5), height=360)
    fig.update_yaxes(title_text="Weight (kg)", secondary_y=False)
    fig.update_yaxes(title_text="Height (cm)", secondary_y=True)
    return fig

def chart_bmi(records, name):
    if not records: return go.Figure()
    fig = go.Figure()
    fig.add_hline(y=18.5, line_dash="dash", line_color="#f59e0b", line_width=1.2,
                  annotation_text="Underweight <18.5", annotation_font_size=9)
    fig.add_hline(y=25.0, line_dash="dash", line_color="#3b82f6", line_width=1.2,
                  annotation_text="Overweight >25", annotation_font_size=9)
    dates = [r["rec_date"] for r in records]
    bmis  = [r.get("bmi")  for r in records]
    fig.add_trace(go.Scatter(
        x=dates, y=bmis, mode="lines+markers", name="BMI",
        line=dict(color="#7c3aed", width=2),
        marker=dict(size=7, color="#7c3aed", line=dict(color="white", width=1)),
        connectgaps=True))
    fig.update_layout(**_LAYOUT,
        title=dict(text="BMI-for-Age Trend", x=.5),
        xaxis=dict(title="Date",        gridcolor="rgba(0,0,0,.05)"),
        yaxis=dict(title="BMI (kg/m²)", gridcolor="rgba(0,0,0,.05)"),
        height=320)
    return fig


# ─────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────
for k, v in [("cur_pid", None), ("cur_name", ""), ("last_res", None)]:
    if k not in st.session_state:
        st.session_state[k] = v


# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 👶 Malnutrition Detector")
    st.caption("AI screening + WHO anthropometric assessment")
    st.divider()
    st.markdown("**WHO Z-Score Thresholds**")
    st.dataframe(pd.DataFrame({
        "Index":    ["WAZ", "HAZ", "WFH", "MUAC"],
        "Moderate": ["< −2 SD", "< −2 SD", "< −2 SD", "11.5–12.4 cm"],
        "Severe":   ["< −3 SD", "< −3 SD", "< −3 SD", "< 11.5 cm"],
    }), hide_index=True, use_container_width=True)
    st.divider()
    st.markdown("**SAM Criteria (any one)**")
    st.markdown("• WFH < −3 SD\n• MUAC < 11.5 cm\n• Bilateral pitting oedema")
    st.divider()
    if st.session_state.cur_name:
        st.info(f"Current patient:\n**{st.session_state.cur_name}**")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
st.title("👶 Child Malnutrition Detector")
st.caption("AI classification using four-view photographs + anthropometry  |  "
           "WHO Growth Standards 2006 · IAP Guidelines 2026")

TAB1, TAB2, TAB3 = st.tabs(["🔍 Assessment", "📈 Growth Charts", "📋 History"])


# ══════════════════════════════════════════════════════════════
# TAB 1 — Assessment
# ══════════════════════════════════════════════════════════════
with TAB1:

    with st.expander("👤 Patient Details", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            pname = st.text_input("Child Name *", placeholder="Full name")
        with c2:
            sex_str = st.selectbox("Sex *", ["Male", "Female"])
            sex_int = 1 if sex_str == "Male" else 2
        with c3:
            age_type = st.radio("Age input",
                                ["Age in months", "Date of birth"], horizontal=True)
        if age_type == "Age in months":
            age_m = st.number_input("Age (months) *", 0.0, 216.0, 24.0, 1.0)
        else:
            dob   = st.date_input("Date of Birth", date(2022, 1, 1),
                                   min_value=date(2010, 1, 1), max_value=date.today())
            age_m = (date.today() - dob).days / 30.4375
            st.caption(f"Computed age: **{age_m:.1f} months**")
        rec_date = st.date_input("Visit Date", date.today())

    with st.expander("📏 Anthropometric Measurements", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            wt = st.number_input("Weight (kg) *",  0.5, 150.0, 10.0, 0.1, format="%.1f")
        with c2:
            ht = st.number_input("Height/Length (cm) *", 30.0, 220.0, 80.0, 0.1, format="%.1f")
        with c3:
            muac_v = st.number_input(
                "MUAC (cm)", 0.0, 30.0, 0.0, 0.1, format="%.1f",
                help="Mid-Upper Arm Circumference — for SAM screening (6–59 months)")
            muac_v = muac_v if muac_v > 0 else None
        with c4:
            edema = st.checkbox("Bilateral pitting oedema",
                                help="Pathognomonic of SAM regardless of other measurements")

    with st.expander("📸 Four-View Photographs", expanded=True):
        st.markdown("""<div class="photo-tip">
        <b>Photo guidelines:</b> Child in light clothing, plain background,
        arms slightly away from body. Standing (>2 yrs) or supine (infants).
        Upload all four views for AI classification.
        </div>""", unsafe_allow_html=True)
        st.markdown("")
        c1, c2, c3, c4 = st.columns(4)
        uploaded = {}
        for key, lbl, col in [
            ("front", "🔵 Front",         c1),
            ("back",  "🟠 Back",          c2),
            ("left",  "🟢 Left lateral",  c3),
            ("right", "🔴 Right lateral", c4),
        ]:
            with col:
                st.markdown(f"**{lbl}**")
                f = st.file_uploader(f"Upload {lbl}", type=["jpg", "jpeg", "png"],
                                      key=f"img_{key}", label_visibility="collapsed")
                if f:
                    uploaded[key] = Image.open(f).convert("RGB")
                    st.image(uploaded[key], use_column_width=True)
                else:
                    st.markdown(
                        '<div style="height:110px;background:rgba(0,0,0,.04);'
                        'border-radius:8px;display:flex;align-items:center;'
                        'justify-content:center;color:gray;font-size:2rem">📷</div>',
                        unsafe_allow_html=True)

    st.divider()
    run = st.button("🔍 PREDICT MALNUTRITION", type="primary",
                     disabled=not pname.strip())

    if run and pname.strip():
        anthro = full_anthro(wt, ht, age_m, sex_int, muac_v, edema)

        ai_label, ai_conf, ai_probs = None, None, None
        img_list = [uploaded[k] for k in ["front", "back", "left", "right"] if k in uploaded]
        if img_list:
            with st.spinner("Running AI classification…"):
                model, device = load_model()
                ai_label, ai_conf, ai_probs = predict_category(img_list, model, device)
        else:
            st.info("No photos uploaded — showing anthropometric assessment only.")

        pid = upsert_patient(pname.strip(), sex_int)
        save_record(pid, rec_date, age_m, wt, ht, anthro,
                    muac_v, edema, ai_label, ai_conf, ai_probs)
        st.session_state.cur_pid  = pid
        st.session_state.cur_name = pname.strip()
        st.session_state.last_res = dict(
            name=pname.strip(), sex=sex_int, age=age_m,
            wt=wt, ht=ht, muac=muac_v, edema=edema,
            anthro=anthro,
            ai_label=ai_label, ai_conf=ai_conf, ai_probs=ai_probs,
            date=str(rec_date))
        st.success(f"✅ Assessment saved for **{pname.strip()}**")
        st.rerun()

    res = st.session_state.last_res
    if res:
        st.divider()
        st.subheader(f"Results — {res['name']}")
        st.caption(f"{'Male' if res['sex']==1 else 'Female'}  |  "
                   f"{res['age']:.1f} months  |  {res['wt']:.1f} kg  |  "
                   f"{res['ht']:.1f} cm  |  {res['date']}")

        anthro = res["anthro"]

        # AI result
        if res["ai_label"]:
            lbl, conf = res["ai_label"], res["ai_conf"]
            css = "r-healthy" if lbl == "Healthy" else "r-severe"
            if lbl == "Healthy":
                st.balloons()
            st.markdown(
                f'<div class="result-box {css}">'
                f'<h2 style="margin:0">🤖 {lbl}</h2>'
                f'<p style="margin:4px 0">Confidence: {conf:.1f}%</p></div>',
                unsafe_allow_html=True)
            if res["ai_probs"] is not None:
                with st.expander("📊 All class probabilities"):
                    pdf = pd.DataFrame({
                        "Class": CLASS_NAMES,
                        "Probability %": [p * 100 for p in res["ai_probs"]],
                    })
                    st.bar_chart(pdf.set_index("Class"))

        # Anthropometric indices
        st.markdown("#### Anthropometric Assessment (WHO)")
        c1, c2, c3, c4, c5 = st.columns(5)
        for col, key, nm in [(c1,"waz","WAZ"),(c2,"haz","HAZ"),
                              (c3,"wfh","WFH"),(c4,"baz","BAZ"),(c5,"bmi","BMI")]:
            v = anthro[key]
            with col:
                st.metric(nm, f"{v:.2f}" if not math.isnan(float(v)) else "N/A")

        # Z-score table
        st.markdown("#### Z-Score Classification")
        rows = []
        for key, idx_t, nm in [
            ("waz","waz","Weight-for-Age (WAZ)"),
            ("haz","haz","Height/Length-for-Age (HAZ)"),
            ("wfh","wfh","Weight-for-Height/Length (WFH)"),
            ("baz","baz","BMI-for-Age (BAZ)"),
        ]:
            v = anthro[key]
            lbl, _ = classify_z(v, idx_t)
            rows.append([nm, f"{v:.3f}" if not math.isnan(float(v)) else "N/A", lbl])
        st.dataframe(
            pd.DataFrame(rows, columns=["Index", "Z-Score", "Classification"]),
            hide_index=True, use_container_width=True)

        # MUAC
        st.markdown("#### Mid-Upper Arm Circumference (MUAC)")
        if res["muac"]:
            lbl, _, icon = classify_muac(res["muac"])
            st.markdown(f"{icon} **{res['muac']:.1f} cm** — {lbl}")
        else:
            st.info("MUAC not recorded for this visit.")

        # SAM
        st.markdown("#### Assessment of Severe Acute Malnutrition (WHO Criteria)")
        sam = anthro["sam"]
        if sam:
            items = "<br>".join(f"• {c}" for c in sam)
            st.markdown(
                f'<div class="sam-box">'
                f'<b>⚠️ SAM CRITERIA MET — IMMEDIATE REFERRAL RECOMMENDED</b>'
                f'<br>{items}</div>', unsafe_allow_html=True)
        else:
            st.success("✅ Does not meet WHO SAM criteria for this visit.")

        # Overall
        st.markdown("#### Overall Nutritional Status")
        ol, oc = overall_label(anthro["haz"], anthro["waz"])
        st.markdown(f"<h3 style='color:{oc}'>{ol}</h3>", unsafe_allow_html=True)
        st.caption("⚠️ Screening tool only — clinical diagnosis by a qualified physician required.")


# ══════════════════════════════════════════════════════════════
# TAB 2 — Growth Charts
# ══════════════════════════════════════════════════════════════
with TAB2:
    st.subheader("Growth Charts & Longitudinal Trends")
    patients = get_patients()
    if not patients:
        st.info("No records yet. Complete an assessment first.")
    else:
        names   = [f"{p['name']}  (ID {p['id']})" for p in patients]
        def_idx = 0
        if st.session_state.cur_pid:
            for i, p in enumerate(patients):
                if p["id"] == st.session_state.cur_pid:
                    def_idx = i; break

        sel   = st.selectbox("Select patient", names, index=def_idx)
        pat   = patients[names.index(sel)]
        recs  = get_records(pat["id"])
        sex   = pat["sex"]
        pname = pat["name"]

        if not recs:
            st.warning("No growth records for this patient.")
        else:
            recs_s = sorted(recs, key=lambda r: r["rec_date"])

            c1, c2 = st.columns([2, 1])
            with c1:
                date_opts = ["📊 All visits — longitudinal view"] + [
                    f"{r['rec_date']}   Age {r['age_months']:.1f} m" for r in recs_s]
                chosen = st.selectbox("📅 Select visit", date_opts)
            with c2:
                st.metric("Total visits", len(recs))
                if len(recs) > 1:
                    st.caption(f"First:  {recs_s[0]['rec_date']}")
                    st.caption(f"Latest: {recs_s[-1]['rec_date']}")

            st.divider()

            # ── Single visit ──────────────────────────────────
            if not chosen.startswith("📊"):
                date_str = chosen.split("   ")[0]
                rec = next((r for r in recs_s if r["rec_date"] == date_str), None)
                if rec:
                    st.markdown(f"### Visit: {rec['rec_date']}  |  "
                                f"Age: {rec['age_months']:.1f} months")
                    c1, c2, c3, c4 = st.columns(4)
                    with c1: st.metric("Weight", f"{rec['weight_kg']:.1f} kg")
                    with c2: st.metric("Height", f"{rec['height_cm']:.1f} cm")
                    with c3: st.metric("BMI",   f"{rec['bmi']:.1f}" if rec.get("bmi") else "—")
                    with c4: st.metric("MUAC",  f"{rec['muac_cm']:.1f} cm" if rec.get("muac_cm") else "—")

                    st.markdown("#### Z-Score Classification")
                    rows = []
                    for key, idx_t, nm in [
                        ("waz","waz","Weight-for-Age (WAZ)"),
                        ("haz","haz","Height/Length-for-Age (HAZ)"),
                        ("wfh","wfh","Weight-for-Height/Length (WFH)"),
                        ("baz","baz","BMI-for-Age (BAZ)"),
                    ]:
                        v = rec.get(key)
                        lbl, _ = classify_z(v or float("nan"), idx_t)
                        rows.append([nm, f"{v:.3f}" if v is not None else "—", lbl])
                    st.dataframe(
                        pd.DataFrame(rows, columns=["Index","Z-Score","Classification"]),
                        hide_index=True, use_container_width=True)

                    st.markdown("#### MUAC Assessment")
                    if rec.get("muac_cm") and rec["muac_cm"] > 0:
                        lbl, _, icon = classify_muac(rec["muac_cm"])
                        st.markdown(f"{icon} **{rec['muac_cm']:.1f} cm** — {lbl}")
                    else:
                        st.info("MUAC not recorded for this visit.")

                    st.markdown("#### SAM Assessment (WHO Criteria)")
                    sam = rec.get("sam_json", [])
                    if isinstance(sam, str):
                        try: sam = json.loads(sam)
                        except: sam = []
                    if sam:
                        st.markdown(
                            '<div class="sam-box">⚠️ <b>SAM criteria met</b><br>'
                            + "<br>".join(f"• {c}" for c in sam) + "</div>",
                            unsafe_allow_html=True)
                    else:
                        st.success("✅ Does not meet SAM criteria at this visit")

                    if rec.get("ai_label"):
                        st.info(f"🤖 AI: **{rec['ai_label']}**  "
                                f"(confidence {rec['ai_conf']*100:.1f}%)")

                    st.markdown("#### WHO Growth Charts — This Visit")
                    c1, c2 = st.columns(2)
                    with c1:
                        st.plotly_chart(chart_wfa([rec], sex, pname),
                                        use_container_width=True)
                    with c2:
                        st.plotly_chart(chart_hfa([rec], sex, pname),
                                        use_container_width=True)

            # ── Longitudinal view ─────────────────────────────
            else:
                st.markdown(f"### All {len(recs_s)} Visits — {pname}")

                st.plotly_chart(chart_wt_ht(recs_s, pname), use_container_width=True)

                c1, c2 = st.columns(2)
                with c1:
                    st.plotly_chart(chart_wfa(recs_s, sex, pname), use_container_width=True)
                with c2:
                    st.plotly_chart(chart_hfa(recs_s, sex, pname), use_container_width=True)

                st.plotly_chart(chart_zscore_trend(recs_s, pname), use_container_width=True)

                c1, c2 = st.columns(2)
                with c1:
                    st.plotly_chart(chart_muac(recs_s, pname), use_container_width=True)
                with c2:
                    st.plotly_chart(chart_bmi(recs_s, pname), use_container_width=True)

                st.markdown("#### All Visit Records")
                disp = pd.DataFrame([{
                    "Date":      r["rec_date"],
                    "Age (m)":   f"{r['age_months']:.1f}",
                    "Wt (kg)":   r["weight_kg"],
                    "Ht (cm)":   r["height_cm"],
                    "BMI":       f"{r['bmi']:.1f}" if r.get("bmi") else "—",
                    "WAZ":       f"{r['waz']:.2f}" if r.get("waz") else "—",
                    "HAZ":       f"{r['haz']:.2f}" if r.get("haz") else "—",
                    "WFH":       f"{r['wfh']:.2f}" if r.get("wfh") else "—",
                    "BAZ":       f"{r['baz']:.2f}" if r.get("baz") else "—",
                    "MUAC(cm)":  f"{r['muac_cm']:.1f}" if r.get("muac_cm") else "—",
                    "Anthro":    r.get("overall_label","—"),
                    "AI Label":  r.get("ai_label","—"),
                    "AI Conf":   f"{r['ai_conf']*100:.1f}%" if r.get("ai_conf") else "—",
                } for r in recs_s])
                st.dataframe(disp, hide_index=True, use_container_width=True)
                st.download_button(
                    "⬇️ Download growth data (CSV)",
                    disp.to_csv(index=False).encode(),
                    f"{pname}_growth_records.csv", "text/csv")


# ══════════════════════════════════════════════════════════════
# TAB 3 — History
# ══════════════════════════════════════════════════════════════
with TAB3:
    st.subheader("Patient Records")
    patients = get_patients()
    if not patients:
        st.info("No patients yet. Run an assessment to get started.")
    else:
        summary = []
        for p in patients:
            recs   = get_records(p["id"])
            latest = recs[-1] if recs else {}
            summary.append({
                "Name":       p["name"],
                "Sex":        "Male" if p["sex"] == 1 else "Female",
                "Visits":     len(recs),
                "Last Visit": latest.get("rec_date","—"),
                "Age (m)":    f"{latest['age_months']:.1f}" if latest.get("age_months") else "—",
                "Wt (kg)":    f"{latest['weight_kg']:.1f}" if latest.get("weight_kg") else "—",
                "Ht (cm)":    f"{latest['height_cm']:.1f}" if latest.get("height_cm") else "—",
                "Status":     latest.get("overall_label","—"),
                "AI Label":   latest.get("ai_label","—"),
            })
        st.dataframe(pd.DataFrame(summary), hide_index=True, use_container_width=True)

        st.divider()
        sel_name = st.selectbox("View records for:", [p["name"] for p in patients])
        pat  = next(p for p in patients if p["name"] == sel_name)
        recs = get_records(pat["id"])
        if recs:
            all_dates = sorted([r["rec_date"] for r in recs], reverse=True)
            chosen    = st.selectbox("Select visit date:", all_dates)
            rec       = next(r for r in recs if r["rec_date"] == chosen)
            with st.expander(f"📋 Full record — {chosen}", expanded=True):
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.metric("Weight", f"{rec['weight_kg']:.1f} kg")
                    st.metric("WAZ",   f"{rec['waz']:.2f}" if rec.get("waz") else "—")
                with c2:
                    st.metric("Height", f"{rec['height_cm']:.1f} cm")
                    st.metric("HAZ",   f"{rec['haz']:.2f}" if rec.get("haz") else "—")
                with c3:
                    st.metric("BMI",   f"{rec['bmi']:.1f}" if rec.get("bmi") else "—")
                    st.metric("WFH",   f"{rec['wfh']:.2f}" if rec.get("wfh") else "—")
                with c4:
                    st.metric("MUAC",  f"{rec['muac_cm']:.1f} cm" if rec.get("muac_cm") else "—")
                    st.metric("Age",   f"{rec['age_months']:.1f} m")
                if rec.get("ai_label"):
                    st.info(f"🤖 **{rec['ai_label']}** ({rec['ai_conf']*100:.1f}% confidence)")
                sam = rec.get("sam_json", [])
                if isinstance(sam, str):
                    try: sam = json.loads(sam)
                    except: sam = []
                if sam:
                    st.error("⚠️ SAM criteria met: " + "  |  ".join(sam))
                else:
                    st.success("✅ No SAM criteria at this visit")
                if rec.get("muac_cm") and rec["muac_cm"] > 0:
                    lbl, _, icon = classify_muac(rec["muac_cm"])
                    st.markdown(f"{icon} MUAC: {rec['muac_cm']:.1f} cm — {lbl}")
