import streamlit as st
import numpy as np
import pandas as pd
import joblib
import time
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
from collections import Counter

st.set_page_config(page_title="IDS Dashboard", layout="wide")

@st.cache_resource
def load_artifacts():
    model_path   = "ids_ensemble_model.pkl"
    encoder_path = "label_encoder.pkl"
    feature_path = "selected_features.pkl"
    scaler_path  = "scaler.pkl"
    errors = []
    for p in [model_path, encoder_path, feature_path]:
        if not os.path.exists(p):
            errors.append(f"❌ Not found: `{p}`")
    if errors:
        return None, None, None, None, errors
    model    = joblib.load(model_path)
    encoder  = joblib.load(encoder_path)
    features = joblib.load(feature_path)
    scaler   = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    return model, encoder, features, scaler, []

model, encoder, selected_features, scaler, load_errors = load_artifacts()

NORMAL_LABEL = "Normal"

def is_attack_label(label):
    return label.strip() != NORMAL_LABEL

def safe_inverse_transform(enc, raw_pred):
    known = set(range(len(enc.classes_)))
    idx = raw_pred if raw_pred in known else min(known, key=lambda x: abs(x - raw_pred))
    return enc.inverse_transform([idx])[0]

@st.cache_data
def probe_model_diversity(_model, _encoder, _features, n_probes=50):
    preds = []
    for _ in range(n_probes):
        x = np.random.uniform(0, 1, (1, len(_features)))
        raw = _model.predict(x)[0]
        known = set(range(len(_encoder.classes_)))
        idx = raw if raw in known else min(known, key=lambda v: abs(v - raw))
        preds.append(_encoder.inverse_transform([idx])[0])
    c = Counter(preds)
    is_stuck = len(c) == 1
    return preds, is_stuck, list(c.keys())[0] if is_stuck else None

XIIOTID_RANGES = {
    "Avg_system_time"  : ((0.0,    2.0),    (8.0,    45.0)),
    "Avg_num_cswch/s"  : ((10.0,  150.0),   (800.0,  8000.0)),
    "Duration"         : ((1.0,   60.0),    (0.00005, 0.005)),
    "Avg_user_time"    : ((0.0,    5.0),    (15.0,   90.0)),
    "Avg_ideal_time"   : ((88.0,  99.9),    (0.0,    30.0)),
    "std_num_cswch/s"  : ((1.0,   40.0),    (200.0,  3000.0)),
    "Scr_ip_bytes"     : ((200.0, 4000.0),  (80000.0, 800000.0)),
    "Avg_nice_time"    : ((0.0,    0.3),    (0.0,     0.3)),
    "Scr_bytes"        : ((200.0, 4000.0),  (80000.0, 800000.0)),
    "total_bytes"      : ((400.0, 8000.0),  (160000.0, 1600000.0)),
    "Std_num_proc/s"   : ((0.0,    4.0),    (15.0,   300.0)),
    "Avg_num_Proc/s"   : ((1.0,   15.0),    (60.0,   600.0)),
    "Des_bytes_ratio"  : ((0.35,   0.65),   (0.0,    0.02)),
    "Scr_bytes_ratio"  : ((0.35,   0.65),   (0.98,   1.0)),
    "paket_rate"       : ((1.0,   80.0),    (2000.0, 80000.0)),
    "Des_ip_bytes"     : ((200.0, 4000.0),  (80000.0, 800000.0)),
    "Avg_ldavg_1"      : ((0.0,    0.8),    (3.0,    25.0)),
    "byte_rate"        : ((100.0, 8000.0),  (200000.0, 8000000.0)),
    "Std_system_time"  : ((0.0,    0.8),    (3.0,    25.0)),
    "Des_bytes"        : ((200.0, 4000.0),  (80000.0, 800000.0)),
    "is_syn_only"      : ((0.0,    0.0),    (1.0,    1.0)),
    "Des_pkts_ratio"   : ((0.35,   0.65),   (0.0,    0.02)),
    "Scr_packts_ratio" : ((0.35,   0.65),   (0.98,   1.0)),
    "Avg_kbmemused"    : ((300000.0, 700000.0), (1000000.0, 2500000.0)),
    "Scr_pkts"         : ((1.0,   40.0),    (800.0,  8000.0)),
    "Std_user_time"    : ((0.0,    1.5),    (6.0,    50.0)),
    "Des_pkts"         : ((1.0,   40.0),    (800.0,  8000.0)),
    "total_packet"     : ((2.0,   80.0),    (1600.0, 16000.0)),
}

FEAT_MIN = {f: min(r[0][0], r[1][0]) for f, r in XIIOTID_RANGES.items()}
FEAT_MAX = {f: max(r[0][1], r[1][1]) for f, r in XIIOTID_RANGES.items()}

def normalize_row(row_dict):
    out = {}
    for feat, val in row_dict.items():
        lo = FEAT_MIN.get(feat, 0.0)
        hi = FEAT_MAX.get(feat, 1.0)
        out[feat] = (val - lo) / (hi - lo + 1e-9)
    return out

ATTACK_PROFILES = {
    "BruteForce"                  : {"paket_rate": (5000, 80000),  "Duration": (0.0001, 0.002)},
    "C&C"                         : {"byte_rate":  (500000, 8000000), "Duration": (0.0001, 0.003)},
    "Dictionary"                  : {"paket_rate": (3000, 50000),  "Duration": (0.0001, 0.002)},
    "Discovering_resources"       : {"Scr_ip_bytes": (100000, 800000), "paket_rate": (2000, 40000)},
    "Exfiltration"                : {"byte_rate": (300000, 8000000), "Scr_bytes_ratio": (0.99, 1.0)},
    "Fake_notification"           : {"paket_rate": (1000, 20000),  "is_syn_only": (0, 0)},
    "False_data_injection"        : {"byte_rate": (200000, 5000000), "Scr_bytes": (100000, 800000)},
    "Generic_scanning"            : {"paket_rate": (5000, 80000),  "is_syn_only": (1, 1)},
    "MQTT_cloud_broker_subscription": {"byte_rate": (100000, 3000000), "Duration": (0.0001, 0.005)},
    "MitM"                        : {"Des_ip_bytes": (80000, 800000), "Scr_ip_bytes": (80000, 800000)},
    "Modbus_register_reading"     : {"paket_rate": (2000, 30000),  "byte_rate": (100000, 2000000)},
    "RDOS"                        : {"paket_rate": (10000, 80000), "is_syn_only": (1, 1)},
    "Reverse_shell"               : {"byte_rate": (200000, 5000000), "Duration": (0.0001, 0.003)},
    "Scanning_vulnerability"      : {"paket_rate": (5000, 80000),  "Scr_ip_bytes": (100000, 800000)},
    "TCP Relay"                   : {"paket_rate": (3000, 50000),  "byte_rate": (200000, 5000000)},
    "crypto-ransomware"           : {"byte_rate": (500000, 8000000), "Avg_ideal_time": (0, 10)},
    "fuzzing"                     : {"paket_rate": (5000, 80000),  "Duration": (0.00005, 0.001)},
    "insider_malcious"            : {"byte_rate": (200000, 4000000), "Des_ip_bytes": (80000, 800000)},
}
ATTACK_TYPES = list(ATTACK_PROFILES.keys())

def rule_based_classify(feat_dict):
    pr  = feat_dict.get("paket_rate", 0)
    br  = feat_dict.get("byte_rate", 0)
    syn = feat_dict.get("is_syn_only", 0)
    dur = feat_dict.get("Duration", 10)
    sbr = feat_dict.get("Scr_bytes_ratio", 0.5)
    sib = feat_dict.get("Scr_ip_bytes", 0)
    dib = feat_dict.get("Des_ip_bytes", 0)
    ait = feat_dict.get("Avg_ideal_time", 95)

    if pr < 100 and br < 10000 and 0.3 < sbr < 0.7 and ait > 80:
        return NORMAL_LABEL, 88.0
    if pr > 10000 and syn == 1:
        return "RDOS" if pr > 30000 else "Generic_scanning", 82.0
    if br > 1000000 and sbr > 0.9:
        return "Exfiltration", 79.0
    if br > 500000 and dur > 0.5:
        return "C&C", 75.0
    if pr > 3000 and dur < 0.005:
        return ("BruteForce" if pr > 10000 else "Dictionary"), 77.0
    if sib > 50000 and dib > 50000:
        return "MitM", 72.0
    if br > 500000 and ait < 20:
        return "crypto-ransomware", 74.0
    if pr > 2000 and sib > 50000:
        return "Scanning_vulnerability", 70.0
    if pr < 500 and br < 50000:
        return NORMAL_LABEL, 65.0
    return "Discovering_resources", 60.0

def generate_flow(selected_feats):
    is_normal = np.random.rand() < 0.7
    simulated_label = NORMAL_LABEL if is_normal else np.random.choice(ATTACK_TYPES)
    overrides = {} if is_normal else ATTACK_PROFILES.get(simulated_label, {})
    raw_dict = {}
    for feat in selected_feats:
        if feat in overrides:
            lo, hi = overrides[feat]
            raw_dict[feat] = float(lo) if lo == hi else float(np.random.uniform(lo, hi))
        elif feat in XIIOTID_RANGES:
            n_range, a_range = XIIOTID_RANGES[feat]
            lo, hi = n_range if is_normal else a_range
            raw_dict[feat] = float(lo) if lo == hi else float(np.random.uniform(lo, hi))
        else:
            raw_dict[feat] = float(np.random.uniform(0, 10) if is_normal else np.random.uniform(100, 500))
    return raw_dict, simulated_label

def build_array(raw_dict, selected_feats, use_scaler, scaler_obj):
    if use_scaler and scaler_obj is not None:
        row = np.array([[raw_dict[f] for f in selected_feats]])
        return scaler_obj.transform(row)
    normed = normalize_row(raw_dict)
    return np.array([[normed.get(f, raw_dict[f]) for f in selected_feats]])

ATTACK_COLORS = {
    NORMAL_LABEL: "#4CAF50", "BruteForce": "#F44336", "C&C": "#E91E63",
    "Dictionary": "#9C27B0", "Discovering_resources": "#673AB7",
    "Exfiltration": "#3F51B5", "Fake_notification": "#FF5722",
    "False_data_injection": "#FF9800", "Generic_scanning": "#FFC107",
    "MQTT_cloud_broker_subscription": "#795548", "MitM": "#607D8B",
    "Modbus_register_reading": "#00BCD4", "RDOS": "#FF3300",
    "Reverse_shell": "#E91E63", "Scanning_vulnerability": "#9C27B0",
    "TCP Relay": "#FF5722", "crypto-ransomware": "#B71C1C",
    "fuzzing": "#FF6F00", "insider_malcious": "#880E4F",
}

def label_color(label):
    return ATTACK_COLORS.get(label, "#F44336")

# ── Page ──────────────────────────────────────────────────────────────────────
st.title("🔐 Industrial IoT Intrusion Detection System")
st.subheader("Real-Time Network Intrusion Detection — X-IIoTID Dataset")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📦 Model Info")
    if load_errors:
        for err in load_errors:
            st.error(err)
    else:
        st.success("✅ ensemble_model loaded")
        st.success("✅ label_encoder loaded")
        st.success("✅ selected_features loaded")
        if scaler:
            st.success("✅ scaler.pkl loaded")
        else:
            st.warning("⚠️ scaler.pkl not found — using built-in normalization")
        st.write(f"**Features:** {len(selected_features)}")
        st.write(f"**Classes:** {len(encoder.classes_)}")

        with st.expander("📋 Selected Features", expanded=False):
            for i, feat in enumerate(selected_features):
                st.write(f"`{i+1:02d}` {feat}")

        with st.expander("🏷️ All Classes", expanded=False):
            for i, c in enumerate(encoder.classes_):
                icon = "🟢" if c == NORMAL_LABEL else "🔴"
                st.write(f"{icon} `{i}` → {c}")

    st.markdown("---")
    st.subheader("⚙️ Prediction Settings")
    confidence_threshold = st.slider("Min confidence to trust model (%)", 40, 90, 55,
        help="Below this, the rule-based classifier takes over.")
    use_fallback = st.checkbox("Always use rule-based classifier", value=False,
        help="Bypass ML model and use heuristic rules instead.")
    st.markdown("---")
    st.subheader("🔬 Simulation Settings")
    n_steps   = st.slider("Number of flows", 10, 100, 30)
    delay_sec = st.slider("Delay per flow (s)", 0.1, 2.0, 0.5, step=0.1)

# ── Model health check ────────────────────────────────────────────────────────
if not load_errors and model is not None:
    _, is_stuck, stuck_label = probe_model_diversity(model, encoder, selected_features)
    if is_stuck:
        st.error(
            f"⚠️ **Model health check FAILED:** Always predicts **'{stuck_label}'**. "
            f"Likely a feature-scaling mismatch between training and inference. "
            f"**Rule-based classifier** is now active automatically."
        )
        use_fallback = True
    else:
        st.success("✅ Model health check passed — predicting multiple classes.")

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [("attack_count", 0), ("normal_count", 0),
                     ("data_log", []), ("attack_type_counts", {})]:
    if key not in st.session_state:
        st.session_state[key] = default

col1, col2, col3 = st.columns(3)
met_total  = col1.empty()
met_normal = col2.empty()
met_attack = col3.empty()

def refresh_metrics():
    total = st.session_state.normal_count + st.session_state.attack_count
    met_total.metric("📊 Total Flows", total)
    met_normal.metric("✅ Normal", st.session_state.normal_count)
    met_attack.metric("🚨 Attacks", st.session_state.attack_count)

refresh_metrics()
table_placeholder = st.empty()
chart_placeholder = st.empty()

if st.button("🔄 Reset"):
    st.session_state.attack_count = 0
    st.session_state.normal_count = 0
    st.session_state.data_log = []
    st.session_state.attack_type_counts = {}
    refresh_metrics()
    table_placeholder.empty()
    chart_placeholder.empty()

if st.button("▶️ Start Real-Time Simulation"):
    if load_errors:
        st.error("Cannot run: pkl files missing.")
        st.stop()

    progress_bar = st.progress(0)
    status_box   = st.empty()
    source_box   = st.empty()

    for step in range(n_steps):
        raw_dict, simulated_label = generate_flow(selected_features)

        if use_fallback:
            pred_label, confidence = rule_based_classify(raw_dict)
            pred_source = "🧮 Rule-based"
        else:
            flow_array = build_array(raw_dict, selected_features,
                                     use_scaler=(scaler is not None), scaler_obj=scaler)
            raw_pred   = model.predict(flow_array)[0]
            pred_label = safe_inverse_transform(encoder, raw_pred)
            proba      = model.predict_proba(flow_array)[0]
            confidence = round(float(max(proba)) * 100, 1)
            if confidence < confidence_threshold:
                pred_label, confidence = rule_based_classify(raw_dict)
                pred_source = "🧮 Rule-based (low model confidence)"
            else:
                pred_source = "🤖 ML Model"

        confidence = round(confidence, 1)
        predicted_attack = is_attack_label(pred_label)

        if predicted_attack:
            st.session_state.attack_count += 1
            counts = st.session_state.attack_type_counts
            counts[pred_label] = counts.get(pred_label, 0) + 1
            st.session_state.attack_type_counts = counts
        else:
            st.session_state.normal_count += 1
        refresh_metrics()

        row = {
            "Des_ip_bytes": round(raw_dict.get("Des_ip_bytes", 0), 1),
            "Scr_ip_bytes": round(raw_dict.get("Scr_ip_bytes", 0), 1),
            "is_syn_only" : int(raw_dict.get("is_syn_only", 0)),
            "paket_rate"  : round(raw_dict.get("paket_rate", 0), 1),
            "byte_rate"   : round(raw_dict.get("byte_rate", 0), 1),
            "Simulated"   : simulated_label,
            "Prediction"  : pred_label,
            "Source"      : pred_source,
            "Correct"     : "✅" if simulated_label == pred_label else "❌",
            "Confidence %": confidence,
        }
        st.session_state.data_log.append(row)
        df_log = pd.DataFrame(st.session_state.data_log)

        def colour_pred(val):
            if val == NORMAL_LABEL:
                return "background-color:#ccffcc; color:#060"
            elif val != "":
                return "background-color:#ffcccc; color:#900"
            return ""

        styled = df_log.tail(10).style.applymap(colour_pred, subset=["Prediction"])
        table_placeholder.dataframe(styled, use_container_width=True)

        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        fig.patch.set_facecolor("#0e1117")
        for ax in axes:
            ax.set_facecolor("#0e1117")
            ax.tick_params(colors="white")
            ax.title.set_color("white")
            ax.yaxis.label.set_color("white")
            ax.xaxis.label.set_color("white")
            for spine in ax.spines.values():
                spine.set_edgecolor("#444")

        bar_vals = [st.session_state.normal_count, st.session_state.attack_count]
        bars = axes[0].bar(["Normal", "Attack"], bar_vals,
                           color=["#4CAF50", "#F44336"], edgecolor="white", width=0.5)
        for bar, v in zip(bars, bar_vals):
            axes[0].text(bar.get_x() + bar.get_width()/2, v+0.2, str(v),
                         ha="center", color="white", fontweight="bold")
        axes[0].set_title("Normal vs Attack", color="white")
        axes[0].set_ylabel("Flows", color="white")

        atc = st.session_state.attack_type_counts
        if atc:
            axes[1].barh(list(atc.keys()), list(atc.values()),
                         color=[label_color(l) for l in atc.keys()], edgecolor="white")
            axes[1].set_title("Attack Type Breakdown", color="white")
            axes[1].set_xlabel("Count", color="white")
        else:
            axes[1].text(0.5, 0.5, "No attacks yet", ha="center", va="center", color="white")
            axes[1].set_title("Attack Type Breakdown", color="white")

        recent = df_log.tail(10).reset_index(drop=True)
        axes[2].bar(range(len(recent)), [1]*len(recent),
                    color=[label_color(p) for p in recent["Prediction"]], edgecolor="white")
        axes[2].set_title("Last 10 Predictions", color="white")
        axes[2].set_xlabel("Flow (oldest → newest)", color="white")
        axes[2].set_yticks([])
        axes[2].legend(handles=[
            mpatches.Patch(color="#4CAF50", label="Normal"),
            mpatches.Patch(color="#F44336", label="Attack")
        ], facecolor="#0e1117", labelcolor="white", fontsize=8)

        plt.tight_layout()
        chart_placeholder.pyplot(fig)
        plt.close(fig)

        progress_bar.progress((step + 1) / n_steps)
        source_box.caption(f"Prediction source: {pred_source}")
        if predicted_attack:
            status_box.error(f"🚨 Flow {step+1}/{n_steps} → **{pred_label}** detected! Confidence: {confidence}%")
        else:
            status_box.success(f"✅ Flow {step+1}/{n_steps} → Normal traffic. Confidence: {confidence}%")

        time.sleep(delay_sec)

    status_box.info("✅ Simulation complete!")
    progress_bar.empty()
    source_box.empty()

st.markdown("---")
total = st.session_state.normal_count + st.session_state.attack_count
if total > 0:
    attack_pct = round(st.session_state.attack_count / total * 100, 1)
    correct    = sum(1 for r in st.session_state.data_log if r.get("Correct") == "✅")
    accuracy   = round(correct / total * 100, 1)
    st.markdown(
        f"**Summary:** {total} flows — "
        f"🟢 {st.session_state.normal_count} Normal | "
        f"🔴 {st.session_state.attack_count} Attacks ({attack_pct}%) | "
        f"🎯 Accuracy vs simulation: {accuracy}%"
    )
    if st.session_state.attack_type_counts:
        st.write("**Detected attack types:**")
        for atype, cnt in sorted(st.session_state.attack_type_counts.items(), key=lambda x: -x[1]):
            st.write(f"  • {atype}: {cnt}")