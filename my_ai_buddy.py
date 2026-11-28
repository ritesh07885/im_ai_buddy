import json
import random
import re
import sqlite3
import time
import urllib.error
import urllib.request
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter
import streamlit as st

try:
    import duckdb
    HAS_DUCKDB = True
except ImportError:
    HAS_DUCKDB = False

try:
    from google import genai
    from google.genai import types
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

st.set_page_config(
    page_title="I'm AI Buddy — Complete Data Science Studio",
    page_icon="🤖",
    layout="wide",
)

# ==============================================================================
# BILINGUAL HELPER (HINDI <-> ENGLISH ONE-TAP SWITCH)
# ==============================================================================
if "ui_lang" not in st.session_state:
    st.session_state.ui_lang = "Hindi"


def T(hi_text, en_text):
    return en_text if st.session_state.get("ui_lang", "Hindi") == "English" else hi_text


def is_en():
    return st.session_state.get("ui_lang", "Hindi") == "English"


# ==============================================================================
# PIN / PASSWORD LOCK SCREEN
# ==============================================================================
APP_ACCESS_PIN = "1234"

if "app_unlocked" not in st.session_state:
    st.session_state.app_unlocked = False
if "app_pin_error" not in st.session_state:
    st.session_state.app_pin_error = False


def _verify_app_pin():
    if st.session_state.get("app_pin_input", "") == APP_ACCESS_PIN:
        st.session_state.app_unlocked = True
        st.session_state.app_pin_error = False
    else:
        st.session_state.app_pin_error = True


if not st.session_state.app_unlocked:
    _, lock_col, _ = st.columns([1.2, 1.4, 1.2])
    with lock_col:
        st.markdown("<br><br>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("### 🔒 I'm AI Buddy — Access Locked")
            st.caption(
                T(
                    "इंटरफ़ेस शुरू करने के लिए कृपया अपना PIN / Password दर्ज करें।",
                    "Please enter your PIN / Password to unlock and start the interface.",
                )
            )
            st.text_input(
                T("PIN / Password डालें:", "Enter PIN / Password:"),
                type="password",
                key="app_pin_input",
                on_change=_verify_app_pin,
                placeholder="••••",
            )
            b_col1, b_col2 = st.columns([1.5, 1.0])
            with b_col1:
                st.button(
                    T("🔓 Unlock Interface", "🔓 Unlock Interface"),
                    type="primary",
                    use_container_width=True,
                    on_click=_verify_app_pin,
                )
            with b_col2:
                lock_lang = st.selectbox(
                    "Language",
                    ["Hindi", "English"],
                    index=0 if st.session_state.ui_lang == "Hindi" else 1,
                    label_visibility="collapsed",
                    key="lock_screen_lang",
                )
                if lock_lang != st.session_state.ui_lang:
                    st.session_state.ui_lang = lock_lang
                    st.rerun()

            if st.session_state.app_pin_error:
                st.error(
                    T(
                        "❌ गलत PIN / Password! कृपया सही PIN डालें।",
                        "❌ Incorrect PIN / Password! Please try again.",
                    )
                )
    st.stop()


# ==============================================================================
# DATA SCIENCE FUNCTION & ALGORITHM CATALOG
# ==============================================================================
DS_FUNCTION_CATALOG = {
    "1. Data Cleaning & Preprocessing": [
        "Drop Duplicates",
        "Trim Whitespace",
        "Missing Value Imputation (Mean / Median / Mode / Constant / KNN)",
        "Drop Rows/Columns with High Missing %",
        "Outlier Handling (IQR Clipping / Winsorization / Z-Score Filter)",
        "Data Type Casting (Numeric / String / Datetime / Category)",
        "Text Normalization (Lower / Upper / Title / Remove Special Chars)",
        "Rename Column / Drop Column / Reorder Columns",
        "Custom Formula / Calculated Column (Add / Edit)",
        "Row Filtering (Condition / Keyword / Range)",
        "USD Range to INR Conversion",
    ],
    "2. Feature Engineering & Selection": [
        "Log1p / Square Root / Power Transform",
        "Binning / Discretization (Equal Width / Quantile)",
        "Scaling (StandardScaler / MinMaxScaler / RobustScaler)",
        "Encoding (OneHotEncoder / OrdinalEncoder)",
        "Date/Time Feature Extraction (Year / Month / Day / DayOfWeek)",
        "Interaction / Ratio / Difference Feature Creation",
        "SelectKBest Statistical Feature Ranking",
        "PCA Dimensionality Reduction",
    ],
    "3. EDA & Statistical Analysis": [
        "Dataset Shape, Nulls & Duplicate Audit",
        "All-Columns Data Profile (Type, Unique, Missing %, Mean/Median/Top)",
        "Descriptive Statistics (Count, Mean, Std, Min, 25%, 50%, 75%, Max)",
        "Skewness & Kurtosis Check",
        "Correlation Matrix & Heatmap (Pearson / Spearman)",
        "Distribution Histogram + Boxplot",
        "Category Frequency Bar Chart",
        "Scatter / Pair Relationship Plot",
        "GroupBy Aggregations (Sum, Mean, Median, Min, Max, Count, Std)",
        "IQR Outlier Detection Table",
    ],
    "4. Regression Algorithms": [
        "Linear Regression",
        "Ridge Regression (L2)",
        "Lasso Regression (L1)",
        "Decision Tree Regressor",
        "Random Forest Regressor",
        "Extra Trees Regressor",
        "Gradient Boosting Regressor",
        "HistGradientBoosting Regressor",
        "AdaBoost Regressor",
        "K-Nearest Neighbors (KNN) Regressor",
        "Support Vector Regressor (SVR)",
        "MLP Neural Network Regressor",
    ],
    "5. Classification Algorithms": [
        "Logistic Regression",
        "Decision Tree Classifier",
        "Random Forest Classifier",
        "Extra Trees Classifier",
        "Gradient Boosting Classifier",
        "HistGradientBoosting Classifier",
        "AdaBoost Classifier",
        "K-Nearest Neighbors (KNN) Classifier",
        "Support Vector Classifier (SVC)",
        "Gaussian Naive Bayes",
        "MLP Neural Network Classifier",
    ],
    "6. Clustering & Anomaly Detection": [
        "K-Means Clustering (with Silhouette Score)",
        "Agglomerative Hierarchical Clustering",
        "DBSCAN Density Clustering",
        "Isolation Forest Anomaly / Outlier Detection",
    ],
    "7. Model Evaluation & Gen AI": [
        "Train / Test Split & Cross-Validation",
        "Regression Metrics (R2, MAE, RMSE)",
        "Classification Metrics (Accuracy, Precision, Recall, F1, Confusion Matrix)",
        "Feature Importance Ranking",
        "Live Single-Row Prediction",
        "One-Click AI Report + Download (.md)",
        "AI / ML Roadmap Generator + Download (.md)",
    ],
}

# ==============================================================================
# GLOBAL SESSION STATE
# ==============================================================================
defaults_state = {
    "uni_loaded_file": None,
    "uni_raw_df": None,
    "uni_df": None,
    "ds_action_log": [],
    "da_ai_summary": None,
    "sql_query_box_val": "SELECT * FROM dataset LIMIT 20;",
    "sql_text_area": "SELECT * FROM dataset LIMIT 20;",
    "sql_res_df": None,
    "sql_err_msg": None,
    "sql_ai_msg": None,
    "sql_last_preset": None,
    "bi_bg_img": None,
    "bi_bg_src": None,
    "bi_ai_review": None,
    "bi_dax_code": None,
    "ds_ml_report": None,
    "ds_full_ai_report": None,
    "ds_trained_bundle": None,
    "ds_cluster_res": None,
    "ds_feat_rank_df": None,
    "ds_aiml_roadmap": None,
    "dl_mlp_bundle": None,
    "dl_seq_res": None,
    "dl_ae_res": None,
    "dl_ai_report": None,
    "nlp_sent_df": None,
    "nlp_kw_df": None,
    "nlp_clf_bundle": None,
    "ts_fc_df": None,
    "nlp_ai_report": None,
}
for _k, _v in defaults_state.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ==============================================================================
# CACHED LOADERS & HELPER FUNCTIONS
# ==============================================================================
def log_ds_action(msg):
    st.session_state.ds_action_log.append(msg)


@st.cache_data(show_spinner=False)
def parse_table_from_bytes(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    bio = BytesIO(raw_bytes)
    if filename.lower().endswith(".xlsx"):
        return pd.read_excel(bio)
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        try:
            return pd.read_csv(bio, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            bio.seek(0)
            continue
    bio.seek(0)
    return pd.read_csv(bio, encoding="latin1", errors="replace", low_memory=False)


def set_sql_editor_query(q_text):
    st.session_state.sql_query_box_val = q_text
    st.session_state.sql_text_area = q_text


def _sync_sql_from_area():
    st.session_state.sql_query_box_val = st.session_state.sql_text_area


def get_1d_series(df_in, col_name):
    if col_name not in df_in.columns:
        return pd.Series(dtype="float64", index=df_in.index)
    extracted = df_in[col_name]
    if isinstance(extracted, pd.DataFrame):
        return extracted.iloc[:, 0]
    return extracted


def parse_usd_range_to_inr(val, rate, mode, unk_zero):
    if pd.isna(val):
        return 0.0 if unk_zero else np.nan
    txt = str(val).strip()
    if not txt or "unknown" in txt.lower() or "non-applicable" in txt.lower():
        return 0.0 if unk_zero else np.nan

    txt_low = txt.lower()
    if re.search(r"\b(?:b|billion)\b|\d+(?:\.\d+)?\s*b\b", txt_low):
        mult = 1e9
    elif re.search(r"\b(?:m|million)\b|\d+(?:\.\d+)?\s*m\b", txt_low):
        mult = 1e6
    elif re.search(r"\b(?:k|thousand)\b|\d+(?:\.\d+)?\s*k\b", txt_low):
        mult = 1e3
    else:
        mult = 1.0

    nums = [float(x.replace(",", "")) for x in re.findall(r"\d+(?:\.\d+)?", txt)]
    if not nums:
        return 0.0 if unk_zero else np.nan

    if len(nums) >= 2:
        low_v, high_v = nums[0] * mult, nums[1] * mult
    else:
        low_v = high_v = nums[0] * mult

    if mode.startswith("Lower"):
        usd_amt = low_v
    elif mode.startswith("Upper"):
        usd_amt = high_v
    else:
        usd_amt = (low_v + high_v) / 2.0

    return round(usd_amt * rate, 2)


def build_sql_analysis_library(cat_col, num_col):
    return {
        "1. Preview Top 20 Rows": "SELECT * FROM dataset LIMIT 20;",
        "2. Total Row Count": "SELECT COUNT(*) AS total_rows FROM dataset;",
        f"3. Group By Summary ({cat_col} -> {num_col})": (
            f'SELECT "{cat_col}", COUNT(*) AS row_count, SUM("{num_col}") AS total_val, '
            f'ROUND(AVG("{num_col}"), 2) AS avg_val, MIN("{num_col}") AS min_val, MAX("{num_col}") AS max_val\n'
            f'FROM dataset\nGROUP BY "{cat_col}"\nORDER BY total_val DESC;'
        ),
        f"4. Top 10 Highest ({num_col})": (
            f'SELECT * FROM dataset\nWHERE "{num_col}" IS NOT NULL\nORDER BY "{num_col}" DESC\nLIMIT 10;'
        ),
        f"5. Top 3 Per {cat_col} (ROW_NUMBER Window)": (
            f'WITH ranked AS (\n  SELECT *, ROW_NUMBER() OVER (PARTITION BY "{cat_col}" ORDER BY "{num_col}" DESC) AS rn\n  FROM dataset\n)\nSELECT * FROM ranked\nWHERE rn <= 3;'
        ),
        f"6. Dense Rank by {num_col} (DENSE_RANK)": (
            f'SELECT *, DENSE_RANK() OVER (ORDER BY "{num_col}" DESC) AS rank_num\nFROM dataset\nORDER BY "{num_col}" DESC;'
        ),
        f"7. Running Total of {num_col}": (
            f'SELECT *, SUM("{num_col}") OVER (ORDER BY "{num_col}" DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_total\nFROM dataset\nLIMIT 100;'
        ),
        f"8. Share % of Total ({cat_col} by {num_col})": (
            f'WITH totals AS (\n  SELECT "{cat_col}", SUM("{num_col}") AS grp_sum\n  FROM dataset\n  GROUP BY "{cat_col}"\n)\n'
            f'SELECT "{cat_col}", grp_sum, ROUND(100.0 * grp_sum / NULLIF(SUM(grp_sum) OVER (), 0), 2) AS pct_share\nFROM totals\nORDER BY grp_sum DESC;'
        ),
        f"9. Distinct Values in {cat_col}": (
            f'SELECT "{cat_col}", COUNT(*) AS freq\nFROM dataset\nGROUP BY "{cat_col}"\nORDER BY freq DESC;'
        ),
        f"10. Rows Above Average {num_col}": (
            f'SELECT * FROM dataset\nWHERE "{num_col}" > (SELECT AVG("{num_col}") FROM dataset)\nORDER BY "{num_col}" DESC;'
        ),
    }


def _compact_prompt_for_token_limit(prompt_text, max_chars=5500):
    if len(prompt_text) <= max_chars:
        return prompt_text
    lines = prompt_text.splitlines()
    kept = []
    total = 0
    for ln in lines:
        clean_ln = ln[:320] + ("..." if len(ln) > 320 else "")
        if total + len(clean_ln) + 1 > max_chars:
            kept.append("... [Prompt shortened to fit token limit] ...")
            break
        kept.append(clean_ln)
        total += len(clean_ln) + 1
    return "\n".join(kept)


def call_openai_compatible_chat(
    api_key_val, base_url, model_name, prompt_text, provider_label="OpenAI-Compatible", extra_headers=None
):
    if not api_key_val:
        return None, T(f"{provider_label} API Key खाली है।", f"{provider_label} API Key is empty.")

    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key_val.strip()}",
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
    }
    if extra_headers:
        headers.update(extra_headers)

    prompts_to_try = [prompt_text]
    if len(prompt_text) > 5500:
        prompts_to_try.append(_compact_prompt_for_token_limit(prompt_text, max_chars=5500))
    prompts_to_try.append(_compact_prompt_for_token_limit(prompt_text, max_chars=2400))

    last_err = None
    for idx_p, p_try in enumerate(prompts_to_try):
        payload = {
            "model": model_name.strip(),
            "messages": [
                {"role": "system", "content": "You are I'm AI Buddy, a concise data science and AI assistant."},
                {"role": "user", "content": p_try},
            ],
            "temperature": 0.3,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                choices = data.get("choices") or []
                if choices:
                    msg = choices[0].get("message") or {}
                    txt = (msg.get("content") or "").strip()
                    if txt:
                        suffix = " *(Auto-compacted for 413 token limit)*" if idx_p > 0 else ""
                        return f"{txt}\n\n*(Provider: {provider_label} — `{model_name}`{suffix})*", None
            return None, T(f"{provider_label} से खाली जवाब आया।", f"Empty response received from {provider_label}.")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            last_err = f"{provider_label} HTTP {e.code}: {body[:240]}"
            if e.code == 413 and idx_p < len(prompts_to_try) - 1:
                continue
            return None, last_err
        except Exception as exc:
            return None, T(f"{provider_label} एरर: {exc}", f"{provider_label} Error: {exc}")
    return None, last_err or T(f"{provider_label} अनुरोध विफल रहा।", f"{provider_label} request failed.")


def call_ollama_fallback(prompt_text, ollama_model="qwen2.5:3b", ollama_url="http://localhost:11434"):
    payload = {
        "model": ollama_model,
        "prompt": prompt_text,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            txt = (data.get("response") or "").strip()
            if txt:
                return f"{txt}\n\n*(Provider: Local Ollama — `{ollama_model}`)*", None
        return None, T("Ollama से खाली जवाब आया।", "Empty response received from Ollama.")
    except urllib.error.URLError as e:
        return None, T(f"Ollama कनेक्ट नहीं हो सका ({e.reason})", f"Could not connect to Ollama ({e.reason})")
    except Exception as e:
        return None, T(f"Ollama एरर: {e}", f"Ollama Error: {e}")


def call_ai_provider(ai_cfg, prompt_text):
    provider = ai_cfg.get("provider", "Google Gemini")
    enable_ollama = ai_cfg.get("enable_ollama", False)
    ollama_model = ai_cfg.get("ollama_model", "qwen2.5:3b")
    ollama_url = ai_cfg.get("ollama_url", "http://localhost:11434")

    if provider == "ChatGPT (OpenAI)":
        res, err = call_openai_compatible_chat(
            ai_cfg.get("openai_key", ""),
            "https://api.openai.com/v1",
            ai_cfg.get("openai_model", "gpt-4o-mini"),
            prompt_text,
            provider_label="ChatGPT (OpenAI)",
        )
        if res:
            return res, None
        if enable_ollama:
            ol_res, ol_err = call_ollama_fallback(prompt_text, ollama_model=ollama_model, ollama_url=ollama_url)
            if ol_res:
                return ol_res, None
            return None, f"{err} | {ol_err}"
        return None, err

    if provider == "Groq":
        res, err = call_openai_compatible_chat(
            ai_cfg.get("groq_key", ""),
            "https://api.groq.com/openai/v1",
            ai_cfg.get("groq_model", "openai/gpt-oss-120b"),
            prompt_text,
            provider_label="Groq",
        )
        if res:
            return res, None
        if enable_ollama:
            ol_res, ol_err = call_ollama_fallback(prompt_text, ollama_model=ollama_model, ollama_url=ollama_url)
            if ol_res:
                return ol_res, None
            return None, f"{err} | {ol_err}"
        return None, err

    if provider == "OpenRouter":
        res, err = call_openai_compatible_chat(
            ai_cfg.get("openrouter_key", ""),
            "https://openrouter.ai/api/v1",
            ai_cfg.get("openrouter_model", "openrouter/free"),
            prompt_text,
            provider_label="OpenRouter",
            extra_headers={"X-Title": "I'm AI Buddy"},
        )
        if res:
            return res, None
        if enable_ollama:
            ol_res, ol_err = call_ollama_fallback(prompt_text, ollama_model=ollama_model, ollama_url=ollama_url)
            if ol_res:
                return ol_res, None
            return None, f"{err} | {ol_err}"
        return None, err

    if provider == "Local Ollama":
        ol_res, ol_err = call_ollama_fallback(prompt_text, ollama_model=ollama_model, ollama_url=ollama_url)
        if ol_res:
            return ol_res, None
        return None, ol_err

    gem_key = ai_cfg.get("gemini_key", "")
    selected_gem_model = ai_cfg.get("gemini_model", "gemini-2.5-flash")
    models_to_try = []
    for m in [selected_gem_model, "gemini-2.5-flash", "gemini-2.0-flash", "gemini-3.8-flash"]:
        if m and m not in models_to_try:
            models_to_try.append(m)

    last_err = None
    if HAS_GENAI and gem_key:
        client = genai.Client(api_key=gem_key)
        for mdl in models_to_try:
            for attempt in range(3):
                try:
                    resp = client.models.generate_content(model=mdl, contents=prompt_text)
                    if resp and resp.text and resp.text.strip():
                        return f"{resp.text.strip()}\n\n*(Provider: Google Gemini — `{mdl}`)*", None
                except Exception as exc:
                    last_err = exc
                    err_str = str(exc)
                    is_transient = any(
                        code in err_str for code in ["503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "500", "504"]
                    )
                    if is_transient and attempt < 2:
                        time.sleep((2 ** attempt) + random.uniform(0.1, 0.5))
                        continue
                    if "401" in err_str or "API_KEY_INVALID" in err_str:
                        return None, f"Invalid Gemini API Key: {err_str}"
                    break

    if enable_ollama:
        ol_res, ol_err = call_ollama_fallback(prompt_text, ollama_model=ollama_model, ollama_url=ollama_url)
        if ol_res:
            return ol_res, None
        last_err = f"Gemini Err: {last_err} | {ol_err}"

    return None, str(last_err or T("AI सेवा अस्थायी रूप से उपलब्ध नहीं है।", "AI service is temporarily unavailable."))


def build_local_stats_summary(df_in):
    num_c = df_in.select_dtypes(include="number").columns.tolist()
    cat_c = df_in.select_dtypes(exclude="number").columns.tolist()
    if is_en():
        lines = [
            f"**Local Statistical Summary:** Total Rows = `{len(df_in)}`, Total Columns = `{len(df_in.columns)}`",
            f"- Numeric Columns ({len(num_c)}): {', '.join(num_c) if num_c else 'None'}",
            f"- Category/Text Columns ({len(cat_c)}): {', '.join(cat_c) if cat_c else 'None'}",
            f"- Missing Cells (Nulls): `{int(df_in.isna().sum().sum())}` | Duplicate Rows: `{int(df_in.duplicated().sum())}`",
        ]
    else:
        lines = [
            f"**लोकल स्टैटिस्टिकल समरी:** कुल पंक्तियाँ = `{len(df_in)}`, कुल कॉलम = `{len(df_in.columns)}`",
            f"- Numeric कॉलम्स ({len(num_c)}): {', '.join(num_c) if num_c else 'कोई नहीं'}",
            f"- Category/Text कॉलम्स ({len(cat_c)}): {', '.join(cat_c) if cat_c else 'कोई नहीं'}",
            f"- खाली सेल (Nulls): `{int(df_in.isna().sum().sum())}` | डुप्लीकेट पंक्तियाँ: `{int(df_in.duplicated().sum())}`",
        ]
    for c in num_c[:6]:
        s = pd.to_numeric(get_1d_series(df_in, c), errors="coerce").dropna()
        if not s.empty:
            lines.append(
                f"- **{c}**: Sum = `{s.sum():,.2f}`, Avg = `{s.mean():,.2f}`, "
                f"Min = `{s.min():,.2f}`, Max = `{s.max():,.2f}`"
            )
    return "\n".join(lines)


def build_all_columns_profile(df_in):
    rows = []
    total_r = max(len(df_in), 1)
    for col in df_in.columns:
        s = get_1d_series(df_in, col)
        null_cnt = int(s.isna().sum())
        uniq_cnt = int(s.nunique(dropna=True))
        is_num = pd.api.types.is_numeric_dtype(s)
        row_dict = {
            "Column": str(col),
            "Type": "Numeric" if is_num else "Category/Text",
            "Dtype": str(s.dtype),
            "Non-Null": len(s) - null_cnt,
            "Null Count": null_cnt,
            "Null %": round(100.0 * null_cnt / total_r, 1),
            "Unique": uniq_cnt,
            "Mean": "",
            "Median": "",
            "Min / Max": "",
        }
        if is_num:
            num_s = pd.to_numeric(s, errors="coerce").dropna()
            if not num_s.empty:
                row_dict["Mean"] = f"{num_s.mean():,.2f}"
                row_dict["Median"] = f"{num_s.median():,.2f}"
                row_dict["Min / Max"] = f"{num_s.min():,.2f} / {num_s.max():,.2f}"
        else:
            top_vals = s.dropna().astype(str).value_counts().head(2)
            if not top_vals.empty:
                row_dict["Min / Max"] = ", ".join([f"{k} ({v})" for k, v in top_vals.items()])
        rows.append(row_dict)
    return pd.DataFrame(rows)


def render_heatmap_fig(corr_df):
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=120)
    im = ax.imshow(corr_df.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(corr_df.columns)))
    ax.set_yticks(np.arange(len(corr_df.index)))
    ax.set_xticklabels(corr_df.columns, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticklabels(corr_df.index, fontsize=8.5)
    for i in range(len(corr_df.index)):
        for j in range(len(corr_df.columns)):
            val = corr_df.iloc[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="#111827", fontsize=8, fontweight="bold")
    ax.set_title("Correlation Heatmap", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    return fig


def render_dist_fig(series_in, col_name):
    s_1d = series_in.iloc[:, 0] if isinstance(series_in, pd.DataFrame) else series_in
    s_num = pd.to_numeric(s_1d, errors="coerce").dropna()
    fig, (ax_h, ax_b) = plt.subplots(2, 1, figsize=(6.2, 4.6), dpi=120, gridspec_kw={"height_ratios": [3, 1]})
    if len(s_num) > 1:
        ax_h.hist(s_num, bins=15, color="#2563EB", alpha=0.85, edgecolor="white", linewidth=0.7)
        ax_h.axvline(s_num.mean(), color="#DC2626", linestyle="--", linewidth=1.5, label=f"Mean: {s_num.mean():,.2f}")
        ax_h.axvline(s_num.median(), color="#059669", linestyle="-.", linewidth=1.5, label=f"Median: {s_num.median():,.2f}")
        ax_h.set_title(f"Distribution & Spread — {col_name}", fontsize=10.5, fontweight="bold")
        ax_h.set_ylabel("Frequency")
        ax_h.legend(fontsize=8)
        ax_h.grid(True, linestyle="--", alpha=0.3)

        ax_b.boxplot(
            s_num,
            vert=False,
            patch_artist=True,
            boxprops=dict(facecolor="#93C5FD", color="#1D4ED8"),
            medianprops=dict(color="#0F172A", linewidth=2),
        )
        ax_b.set_xlabel(str(col_name))
        ax_b.set_yticks([])
    else:
        ax_h.text(0.5, 0.5, T("पर्याप्त Numeric डेटा नहीं है।", "Not enough numeric data."), ha="center", va="center")
        ax_b.axis("off")
    plt.tight_layout()
    return fig


def render_cat_bar_fig(series_in, col_name, top_n=8):
    s_1d = series_in.iloc[:, 0] if isinstance(series_in, pd.DataFrame) else series_in
    vc = s_1d.dropna().astype(str).value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=120)
    if not vc.empty:
        vc_plot = vc.sort_values(ascending=True)
        ax.barh(vc_plot.index, vc_plot.values, color="#0D9488", alpha=0.85, edgecolor="white")
        ax.set_title(f"Top {len(vc_plot)} — {col_name}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Count")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    else:
        ax.text(0.5, 0.5, T("Category डेटा नहीं मिला।", "No category data found."), ha="center", va="center")
    plt.tight_layout()
    return fig


def build_local_soft_bg(width=900, height=520):
    img = Image.new("RGBA", (width, height), (246, 249, 253, 255))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse([-120, -90, 460, 340], fill=(214, 232, 255, 140))
    draw.ellipse([420, 140, 1020, 620], fill=(225, 245, 238, 140))
    draw.rounded_rectangle([60, 50, width - 60, height - 50], radius=28, outline=(190, 206, 228, 120), width=3)
    return img.filter(ImageFilter.GaussianBlur(radius=14))


def generate_ai_bg_image(gem_key_val, prompt_text):
    if not HAS_GENAI or not gem_key_val:
        return build_local_soft_bg(), T("Local Fallback (Gemini API Key नहीं है)", "Local Fallback (No Gemini API Key)")
    try:
        client = genai.Client(api_key=gem_key_val)
        resp = client.models.generate_content(
            model="gemini-2.5-flash-image",
            contents=prompt_text,
            config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
        )
        if resp and resp.candidates:
            for cand in resp.candidates:
                content = getattr(cand, "content", None)
                parts = getattr(content, "parts", None) or []
                for part in parts:
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "data", None):
                        pil_img = Image.open(BytesIO(inline.data)).convert("RGBA")
                        return pil_img, "AI Generated Image"
    except Exception as exc:
        return build_local_soft_bg(), f"Local Fallback ({exc})"
    return build_local_soft_bg(), "Local Fallback"


def aggregate_series(temp_df, x_col, y_col, agg_func):
    if agg_func == "Sum":
        return temp_df.groupby(x_col)[y_col].sum()
    if agg_func == "Avg":
        return temp_df.groupby(x_col)[y_col].mean()
    if agg_func == "Max":
        return temp_df.groupby(x_col)[y_col].max()
    return temp_df.groupby(x_col)[y_col].count()


def render_bi_chart_with_bg(
    df_sub, chart_type, x_col, y_col, stack_col, agg_func, top_n, bg_img, use_bg, opacity_val
):
    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=130)
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    rendered_ok = False

    s_x_raw = get_1d_series(df_sub, x_col) if x_col else None
    s_y_raw = get_1d_series(df_sub, y_col) if y_col else None
    s_st_raw = get_1d_series(df_sub, stack_col) if stack_col else None

    if chart_type == "Histogram" and y_col:
        s_num = pd.to_numeric(s_y_raw, errors="coerce").dropna()
        if len(s_num) > 1:
            ax.hist(s_num, bins=15, color="#2563EB", alpha=0.84, edgecolor="white", linewidth=0.8)
            ax.set_title(f"Distribution of {y_col}", fontsize=11, fontweight="bold")
            ax.set_xlabel(str(y_col))
            ax.set_ylabel("Count")
            rendered_ok = True

    elif chart_type == "Box" and y_col:
        s_num = pd.to_numeric(s_y_raw, errors="coerce").dropna()
        if not s_num.empty:
            ax.boxplot(
                s_num,
                vert=True,
                patch_artist=True,
                boxprops=dict(facecolor="#93C5FD", color="#1D4ED8", linewidth=1.3),
                medianprops=dict(color="#0F172A", linewidth=2),
            )
            ax.set_title(f"Box Plot of {y_col}", fontsize=11, fontweight="bold")
            ax.set_ylabel(str(y_col))
            rendered_ok = True

    elif chart_type == "Scatter" and x_col and y_col:
        sx = pd.to_numeric(s_x_raw, errors="coerce")
        sy = pd.to_numeric(s_y_raw, errors="coerce")
        pair = pd.DataFrame({"x": sx, "y": sy}).dropna()
        if len(pair) > 4000:
            pair = pair.sample(n=4000, random_state=42)
        if not pair.empty:
            ax.scatter(pair["x"], pair["y"], color="#0D9488", alpha=0.75, edgecolors="white", linewidth=0.5, s=45)
            ax.set_title(f"{y_col} vs {x_col}", fontsize=11, fontweight="bold")
            ax.set_xlabel(str(x_col))
            ax.set_ylabel(str(y_col))
            rendered_ok = True

    elif chart_type == "Donut" and x_col and y_col:
        temp = pd.DataFrame({"x_k": s_x_raw.astype(str), "y_v": pd.to_numeric(s_y_raw, errors="coerce")}).dropna(
            subset=["y_v"]
        )
        temp = temp[temp["y_v"] >= 0]
        if not temp.empty:
            grp = aggregate_series(temp, "x_k", "y_v", agg_func)
            grp = grp[grp > 0].sort_values(ascending=False).head(min(top_n, 8))
            if not grp.empty:
                wedges, _ = ax.pie(
                    grp.values,
                    labels=grp.index,
                    autopct="%1.1f%%",
                    startangle=140,
                    pctdistance=0.78,
                    wedgeprops=dict(width=0.42, edgecolor="white", linewidth=1.5),
                )
                for w in wedges:
                    w.set_alpha(0.88)
                ax.set_title(f"{agg_func} of {y_col} by {x_col} (Donut)", fontsize=11, fontweight="bold")
                rendered_ok = True

    elif chart_type == "Stacked Bar" and x_col and y_col and stack_col and stack_col != x_col:
        temp = pd.DataFrame({
            "x_k": s_x_raw.astype(str),
            "y_v": pd.to_numeric(s_y_raw, errors="coerce"),
            "s_k": s_st_raw.astype(str),
        }).dropna(subset=["y_v"])
        if not temp.empty:
            top_x = aggregate_series(temp, "x_k", "y_v", agg_func).sort_values(ascending=False).head(top_n).index
            top_s = temp[temp["x_k"].isin(top_x)]["s_k"].value_counts().head(6).index
            sub_st = temp[temp["x_k"].isin(top_x) & temp["s_k"].isin(top_s)]
            if not sub_st.empty:
                agg_map = {"Sum": "sum", "Avg": "mean", "Max": "max", "Count": "count"}
                piv = sub_st.pivot_table(
                    index="x_k",
                    columns="s_k",
                    values="y_v",
                    aggfunc=agg_map.get(agg_func, "sum"),
                    fill_value=0,
                ).reindex(top_x)
                piv.plot(kind="bar", stacked=True, ax=ax, alpha=0.86, edgecolor="white", linewidth=0.6)
                ax.set_title(f"Stacked {agg_func} of {y_col} by {x_col} ({stack_col})", fontsize=10.5, fontweight="bold")
                ax.set_xlabel(str(x_col))
                ax.set_ylabel(f"{agg_func} of {y_col}")
                plt.xticks(rotation=30, ha="right")
                ax.legend(title=str(stack_col), fontsize=8, title_fontsize=8)
                rendered_ok = True

    elif x_col and y_col:
        temp = pd.DataFrame({"x_k": s_x_raw.astype(str), "y_v": pd.to_numeric(s_y_raw, errors="coerce")}).dropna(
            subset=["y_v"]
        )
        if not temp.empty:
            grp = aggregate_series(temp, "x_k", "y_v", agg_func)
            grp = grp.sort_values(ascending=False).head(top_n)
            if not grp.empty:
                if chart_type == "Horizontal Bar":
                    grp_plot = grp.sort_values(ascending=True)
                    ax.barh(grp_plot.index, grp_plot.values, color="#1D4ED8", alpha=0.85, edgecolor="white")
                    ax.set_xlabel(f"{agg_func} of {y_col}")
                    ax.set_ylabel(str(x_col))
                elif chart_type == "Bar":
                    ax.bar(grp.index, grp.values, color="#2563EB", alpha=0.85, edgecolor="white")
                    ax.set_ylabel(f"{agg_func} of {y_col}")
                    ax.set_xlabel(str(x_col))
                    plt.xticks(rotation=30, ha="right")
                elif chart_type == "Line":
                    ax.plot(grp.index, grp.values, marker="o", linewidth=2.2, color="#0F766E")
                    ax.set_ylabel(f"{agg_func} of {y_col}")
                    ax.set_xlabel(str(x_col))
                    plt.xticks(rotation=30, ha="right")
                elif chart_type == "Area":
                    x_idx = np.arange(len(grp))
                    ax.fill_between(x_idx, grp.values, color="#3B82F6", alpha=0.35)
                    ax.plot(x_idx, grp.values, marker="o", linewidth=2.2, color="#1D4ED8")
                    ax.set_xticks(x_idx)
                    ax.set_xticklabels(grp.index, rotation=30, ha="right")
                    ax.set_ylabel(f"{agg_func} of {y_col}")
                    ax.set_xlabel(str(x_col))

                ax.set_title(f"{agg_func} of {y_col} by {x_col}", fontsize=11, fontweight="bold")
                rendered_ok = True

    if not rendered_ok:
        ax.text(
            0.5,
            0.5,
            T("इस कॉलम संयोजन के लिए उपयुक्त डेटा उपलब्ध नहीं है।", "No suitable data for this column combination."),
            ha="center",
            va="center",
            fontsize=10,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    elif chart_type != "Donut":
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    chart_buf = BytesIO()
    fig.savefig(chart_buf, format="png", transparent=True, dpi=130)
    plt.close(fig)
    chart_buf.seek(0)
    chart_rgba = Image.open(chart_buf).convert("RGBA")

    if use_bg and bg_img is not None:
        bg_resized = bg_img.resize(chart_rgba.size, Image.Resampling.LANCZOS).convert("RGBA")
        bg_faded = bg_resized.copy()
        alpha_channel = bg_faded.split()[3]
        alpha_scaled = alpha_channel.point(lambda p: int(p * opacity_val))
        bg_faded.putalpha(alpha_scaled)
        base_white = Image.new("RGBA", chart_rgba.size, (255, 255, 255, 255))
        composed = Image.alpha_composite(base_white, bg_faded)
        return Image.alpha_composite(composed, chart_rgba)

    white_canvas = Image.new("RGBA", chart_rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(white_canvas, chart_rgba)


def run_sql_engine(engine_name, df_main, query_str):
    q = query_str.strip()
    if not q:
        return None, T("कृपया SQL क्वेरी लिखें।", "Please enter an SQL query.")
    if engine_name.startswith("DuckDB") and HAS_DUCKDB:
        con = duckdb.connect(database=":memory:")
        try:
            con.register("dataset", df_main)
            res = con.execute(q).fetchdf()
            return res, None
        except Exception as exc:
            return None, str(exc)
        finally:
            con.close()
    else:
        conn = sqlite3.connect(":memory:")
        try:
            df_copy = df_main.copy()
            for col in df_copy.columns:
                if pd.api.types.is_datetime64_any_dtype(df_copy[col]):
                    df_copy[col] = df_copy[col].astype(str)
            df_copy.to_sql("dataset", conn, index=False, if_exists="replace")
            res = pd.read_sql_query(q, conn)
            return res, None
        except Exception as exc:
            return None, str(exc)
        finally:
            conn.close()


# ==============================================================================
# SIDEBAR (LOCK APP + ONE-TAP LANGUAGE SWITCH + MULTI-PLATFORM AI SETTINGS)
# ==============================================================================
if st.sidebar.button(T("🔒 App लॉक करें (Lock App)", "🔒 Lock App"), use_container_width=True):
    st.session_state.app_unlocked = False
    st.session_state.app_pin_error = False
    st.rerun()

st.sidebar.header(T("🌐 भाषा / Language (One-Tap)", "🌐 Language / भाषा (One-Tap)"))
lang_choice = st.sidebar.radio(
    T("इंटरफ़ेस व AI आउटपुट की भाषा:", "Interface & AI Output Language:"),
    ["Hindi", "English"],
    index=0 if st.session_state.ui_lang == "Hindi" else 1,
    horizontal=True,
    key="sidebar_lang_radio",
)
if lang_choice != st.session_state.ui_lang:
    st.session_state.ui_lang = lang_choice
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.header(T("🤖 I'm AI Buddy — सेटिंग्स", "🤖 I'm AI Buddy — Settings"))

selected_provider = st.sidebar.selectbox(
    T("AI Platform चुनें:", "Select AI Platform:"),
    ["Google Gemini", "ChatGPT (OpenAI)", "Groq", "OpenRouter", "Local Ollama"],
    key="ai_provider_sel",
)

gemini_key = ""
gemini_model = "gemini-2.5-flash"
openai_key = ""
openai_model = "gpt-4o-mini"
groq_key = ""
groq_model = "openai/gpt-oss-120b"
openrouter_key = ""
openrouter_model = "openrouter/free"
ollama_mdl_name = "qwen2.5:3b"
ollama_url = "http://localhost:11434"

if selected_provider == "Google Gemini":
    gemini_key = st.sidebar.text_input(
        T("Google Gemini API Key डालें:", "Enter Google Gemini API Key:"), type="password", key="gem_api_key_in"
    ).strip()
    gemini_model = st.sidebar.selectbox(
        T("Gemini Model चुनें:", "Select Gemini Model:"),
        ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-3.8-flash"],
        key="gem_model_sel",
    )
elif selected_provider == "ChatGPT (OpenAI)":
    openai_key = st.sidebar.text_input(
        T("OpenAI (ChatGPT) API Key डालें:", "Enter OpenAI (ChatGPT) API Key:"), type="password", key="oai_api_key_in"
    ).strip()
    openai_model = st.sidebar.selectbox(
        T("OpenAI Model चुनें:", "Select OpenAI Model:"),
        ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
        key="oai_model_sel",
    )
elif selected_provider == "Groq":
    groq_key = st.sidebar.text_input(
        T("Groq API Key डालें:", "Enter Groq API Key:"), type="password", key="groq_api_key_in"
    ).strip()
    groq_preset = st.sidebar.selectbox(
        T("Groq Model चुनें:", "Select Groq Model:"),
        ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant", "Custom Model Name"],
        key="groq_model_sel",
    )
    if groq_preset == "Custom Model Name":
        groq_model = st.sidebar.text_input(
            T("Custom Groq Model ID लिखें:", "Enter Custom Groq Model ID:"),
            value="openai/gpt-oss-120b",
            key="groq_custom_mdl_in",
        ).strip()
    else:
        groq_model = groq_preset
elif selected_provider == "OpenRouter":
    openrouter_key = st.sidebar.text_input(
        T("OpenRouter API Key डालें:", "Enter OpenRouter API Key:"), type="password", key="or_api_key_in"
    ).strip()
    openrouter_model = st.sidebar.text_input("OpenRouter Model Name:", value="openrouter/free", key="or_model_in").strip()
else:
    ollama_mdl_name = st.sidebar.text_input("Ollama Model Name:", value="qwen2.5:3b", key="ol_mdl_in").strip()
    ollama_url = st.sidebar.text_input("Ollama URL:", value="http://localhost:11434", key="ol_url_in").strip()

st.sidebar.markdown("---")
st.sidebar.caption(T("अन्य उपलब्ध Keys (Optional Backup):", "Other Available Keys (Optional Backup):"))
with st.sidebar.expander(T("🔑 बाकी Platforms की Keys भी सेव करें", "🔑 Save Keys for Other Platforms"), expanded=False):
    if selected_provider != "Google Gemini":
        gemini_key = st.text_input("Gemini API Key:", value=gemini_key, type="password", key="bk_gem_key").strip()
    if selected_provider != "ChatGPT (OpenAI)":
        openai_key = st.text_input("OpenAI API Key:", value=openai_key, type="password", key="bk_oai_key").strip()
    if selected_provider != "Groq":
        groq_key = st.text_input("Groq API Key:", value=groq_key, type="password", key="bk_groq_key").strip()
    if selected_provider != "OpenRouter":
        openrouter_key = st.text_input("OpenRouter API Key:", value=openrouter_key, type="password", key="bk_or_key").strip()
    if selected_provider != "Local Ollama":
        ollama_mdl_name = st.text_input("Ollama Model:", value=ollama_mdl_name, key="bk_ol_mdl").strip()

use_ollama_fb = st.sidebar.checkbox(
    T("Local Ollama Fallback चालू रखें (केवल लोकल मशीन पर)", "Enable Local Ollama Fallback (Local machine only)"),
    value=(selected_provider == "Local Ollama"),
    key="ol_fb_chk",
)

ai_config = {
    "provider": selected_provider,
    "gemini_key": gemini_key,
    "gemini_model": gemini_model,
    "openai_key": openai_key,
    "openai_model": openai_model,
    "groq_key": groq_key,
    "groq_model": groq_model,
    "openrouter_key": openrouter_key,
    "openrouter_model": openrouter_model,
    "ollama_model": ollama_mdl_name,
    "ollama_url": ollama_url,
    "enable_ollama": use_ollama_fb,
}

if st.sidebar.button(T("🔄 मूल डेटा पर रीसेट करें", "🔄 Reset to Original Dataset")):
    if st.session_state.uni_raw_df is not None:
        st.session_state.uni_df = st.session_state.uni_raw_df.copy()
        st.session_state.ds_trained_bundle = None
        st.session_state.ds_cluster_res = None
        st.session_state.ds_feat_rank_df = None
        st.session_state.dl_mlp_bundle = None
        st.session_state.dl_seq_res = None
        st.session_state.dl_ae_res = None
        st.session_state.dl_ai_report = None
        st.session_state.nlp_sent_df = None
        st.session_state.nlp_kw_df = None
        st.session_state.nlp_clf_bundle = None
        st.session_state.ts_fc_df = None
        st.session_state.nlp_ai_report = None
        st.session_state.ds_action_log = []
        st.rerun()

# ==============================================================================
# TOP HEADER & FILE UPLOADER (CSV & XLSX ONLY)
# ==============================================================================
st.title("🤖 I'm AI Buddy")
st.caption(
    T(
        f"सक्रिय AI इंजन: **{selected_provider}** — Complete Data Science Studio, Data Cleaning, Feature Engineering, SQL Studio, Power BI AI & ML/Gen AI।",
        f"Active AI Engine: **{selected_provider}** — Complete Data Science Studio, Data Cleaning, Feature Engineering, SQL Studio, Power BI AI & ML/Gen AI.",
    )
)

top_u1, top_u2 = st.columns([3, 1])
with top_u1:
    uploaded_file = st.file_uploader(
        T(
            "अपनी CSV या Excel (.xlsx) फ़ाइल अपलोड करें",
            "Upload your CSV or Excel (.xlsx) file",
        ),
        type=["csv", "xlsx"],
        key="uni_file_uploader",
    )

if uploaded_file is not None:
    try:
        raw_file_bytes = uploaded_file.getvalue()
        if not raw_file_bytes:
            st.warning(
                T(
                    "⚠️ फ़ाइल खाली मिली या अभी अपलोड पूरी नहीं हुई है। कृपया थोड़ा इंतज़ार करें या दोबारा चुनें।",
                    "⚠️ File is empty or upload has not finished yet. Please wait a moment or select again.",
                )
            )
            st.stop()

        file_sig = f"{uploaded_file.name}:{len(raw_file_bytes)}"
        if st.session_state.uni_loaded_file != file_sig or st.session_state.uni_df is None:
            with st.spinner(T("फ़ाइल पढ़ी जा रही है...", "Reading uploaded file...")):
                loaded = parse_table_from_bytes(raw_file_bytes, uploaded_file.name)
            st.session_state.uni_loaded_file = file_sig
            st.session_state.uni_raw_df = loaded
            st.session_state.uni_df = loaded.copy() if len(loaded) <= 50000 else loaded
            st.session_state.da_ai_summary = None
            st.session_state.sql_res_df = None
            st.session_state.bi_ai_review = None
            st.session_state.ds_ml_report = None
            st.session_state.ds_full_ai_report = None
            st.session_state.ds_trained_bundle = None
            st.session_state.ds_cluster_res = None
            st.session_state.ds_feat_rank_df = None
            st.session_state.ds_action_log = []
    except Exception as exc:
        st.error(T(f"❌ फ़ाइल प्रोसेस करने में एरर आई: {exc}", f"❌ Error processing uploaded file: {exc}"))
        st.stop()
else:
    st.session_state.uni_loaded_file = None
    st.session_state.uni_raw_df = None
    st.session_state.uni_df = None
    st.info(
        T(
            "📂 कृपया शुरू करने के लिए अपनी CSV या Excel (.xlsx) फ़ाइल अपलोड करें। अभी कोई सैंपल डेटा लोड नहीं है।",
            "📂 Please upload your CSV or Excel (.xlsx) file to get started. No sample dataset is preloaded.",
        )
    )
    st.stop()

active_df = st.session_state.uni_df
if active_df is None or active_df.empty:
    st.warning(T("⚠️ कृपया डेटा वाली CSV या Excel फ़ाइल अपलोड करें।", "⚠️ Please upload a non-empty CSV or Excel file."))
    st.stop()

with top_u2:
    st.metric(T("सक्रिय डेटा आकार", "Active Dataset Shape"), f"{active_df.shape[0]:,} × {active_df.shape[1]}")
    if st.button(T("📥 CSV डाउनलोड तैयार करें", "📥 Prepare CSV Download"), key="prep_top_csv_btn", use_container_width=True):
        st.download_button(
            T("⬇️ वर्तमान डेटा (.csv)", "⬇️ Current Dataset (.csv)"),
            data=active_df.to_csv(index=False).encode("utf-8"),
            file_name="im_ai_buddy_dataset.csv",
            mime="text/csv",
            use_container_width=True,
            key="dl_top_csv_ready",
        )

# ==============================================================================
# TOP NAVIGATION TABS (6 TABS: 1 TO 6)
# ==============================================================================
tab_da, tab_sql, tab_pbi, tab_ds, tab_dl, tab_nlp = st.tabs([
    "📊 Data Analysis",
    "🗄️ SQL Studio",
    "📈 Power BI AI",
    "🧠 Data Science & Gen AI",
    "🧬 Deep Learning Lab",
    "💬 NLP & Forecasting",
])

# ------------------------------------------------------------------------------
# TAB 1: ADVANCE DATA ANALYSIS & CLEANING + USD TO INR CONVERTER + REPORT EXPORT
# ------------------------------------------------------------------------------
with tab_da:
    st.header(T("📊 Advance Data Analysis और डेटा क्लीनिंग", "📊 Advanced Data Analysis & Data Cleaning"))

    da_nums = active_df.select_dtypes(include="number").columns.tolist()
    da_cats = active_df.select_dtypes(exclude="number").columns.tolist()
    da_all = active_df.columns.tolist()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(T("कुल पंक्तियाँ", "Total Rows"), f"{active_df.shape[0]:,}")
    m2.metric(T("कुल कॉलम", "Total Columns"), active_df.shape[1])
    m3.metric(T("खाली सेल (Nulls)", "Missing Cells (Nulls)"), int(active_df.isna().sum().sum()))
    m4.metric(T("डुप्लीकेट पंक्तियाँ", "Duplicate Rows"), int(active_df.duplicated().sum()))

    with st.expander(
        T("🧹 डेटा क्लीनिंग और कॉलम एडिटिंग (सभी Tabs पर लागू होगा)", "🧹 Data Cleaning & Column Editing (Applies across all tabs)"),
        expanded=False,
    ):
        c_clean1, c_clean2, c_clean3 = st.columns(3)
        with c_clean1:
            if st.button(T("🗑️ डुप्लीकेट पंक्तियाँ हटाएं", "🗑️ Drop Duplicate Rows"), key="da_drop_dups"):
                st.session_state.uni_df = active_df.drop_duplicates().reset_index(drop=True)
                log_ds_action("Data Analysis: Dropped duplicate rows")
                st.rerun()
            if st.button(T("✂️ टेक्स्ट से अतिरिक्त स्पेस हटाएं (Trim)", "✂️ Trim Whitespace from Text"), key="da_trim"):
                tmp = active_df.copy()
                for col in tmp.select_dtypes(include=["object", "string"]).columns:
                    tmp[col] = get_1d_series(tmp, col).apply(lambda x: x.strip() if isinstance(x, str) else x)
                st.session_state.uni_df = tmp
                log_ds_action("Data Analysis: Trimmed whitespace from text columns")
                st.rerun()

        with c_clean2:
            null_opts_hi = ["Numeric में Median, Text में 'Unknown'", "Null वाली पंक्तियाँ हटाएं"]
            null_opts_en = ["Fill Numeric with Median, Text with 'Unknown'", "Drop Rows with Nulls"]
            null_action = st.selectbox(
                T("Nulls संभालने का तरीका:", "Null Handling Method:"),
                null_opts_en if is_en() else null_opts_hi,
                key="da_null_sel",
            )
            if st.button(T("🩹 Nulls ठीक करें", "🩹 Fix Nulls"), key="da_fix_nulls"):
                tmp = active_df.copy()
                if null_action.startswith("Numeric") or null_action.startswith("Fill Numeric"):
                    for col in tmp.select_dtypes(include="number").columns:
                        s_n = pd.to_numeric(get_1d_series(tmp, col), errors="coerce")
                        tmp[col] = s_n.fillna(s_n.median())
                    for col in tmp.select_dtypes(exclude="number").columns:
                        tmp[col] = get_1d_series(tmp, col).fillna("Unknown")
                else:
                    tmp = tmp.dropna().reset_index(drop=True)
                st.session_state.uni_df = tmp
                log_ds_action(f"Data Analysis: Handled nulls ({null_action})")
                st.rerun()

        with c_clean3:
            ren_col = st.selectbox(T("कॉलम का नाम बदलें:", "Select Column to Rename:"), active_df.columns.tolist(), key="da_ren_col")
            ren_new = st.text_input(T("नया नाम:", "New Column Name:"), value=str(ren_col), key="da_ren_txt")
            if st.button(T("✏️ नाम अपडेट करें", "✏️ Update Name"), key="da_ren_btn"):
                if ren_new.strip() and ren_new.strip() != ren_col:
                    st.session_state.uni_df = active_df.rename(columns={ren_col: ren_new.strip()})
                    log_ds_action(f"Data Analysis: Renamed '{ren_col}' -> '{ren_new.strip()}'")
                    st.rerun()

    with st.expander(T("💱 USD Range कॉलम को Indian Rupee (INR) में बदलें", "💱 Convert USD Range Column to Indian Rupee (INR)"), expanded=False):
        c_fx1, c_fx2, c_fx3, c_fx4 = st.columns([1.4, 1.1, 1.2, 1.3])
        with c_fx1:
            none_lbl = "— Select —" if is_en() else "— चुनें —"
            fx_src_col = st.selectbox(T("USD कॉलम चुनें:", "Select USD Column:"), [none_lbl] + da_all, key="da_fx_col")
        with c_fx2:
            usd_inr_rate = st.number_input("1 USD = ₹ (Rate):", min_value=1.0, max_value=500.0, value=92.79, step=0.1, key="da_fx_rate")
        with c_fx3:
            range_opts = (
                ["Midpoint (Average)", "Lower Limit (Minimum)", "Upper Limit (Maximum)"]
                if is_en()
                else ["Midpoint (औसत)", "Lower Limit (न्यूनतम)", "Upper Limit (अधिकतम)"]
            )
            range_pick = st.selectbox(T("रेंज का कौन-सा मान लें?", "Range Value Extraction:"), range_opts, key="da_fx_mode")
        with c_fx4:
            unknown_as_zero = st.checkbox(T("Unknown को 0 मानें", "Treat Unknown as 0"), value=False, key="da_fx_unk")

        if fx_src_col != none_lbl:
            s_fx_raw = get_1d_series(active_df, fx_src_col)
            inr_vals = s_fx_raw.apply(lambda v: parse_usd_range_to_inr(v, usd_inr_rate, range_pick, unknown_as_zero))
            new_inr_col = f"{fx_src_col}_INR"

            prev_view = pd.DataFrame({fx_src_col: s_fx_raw.astype(str), new_inr_col: inr_vals}).drop_duplicates()
            prev_view["INR (K)"] = (prev_view[new_inr_col] / 1e3).round(2)
            prev_view["INR (Lakhs)"] = (prev_view[new_inr_col] / 1e5).round(2)
            st.dataframe(prev_view, use_container_width=True)

            if st.button(T("➕ नया INR कॉलम डेटासेट में जोड़ें", "➕ Add New INR Column to Dataset"), key="da_fx_add_btn"):
                tmp_df = active_df.copy()
                tmp_df[new_inr_col] = inr_vals.values
                st.session_state.uni_df = tmp_df
                log_ds_action(f"Data Analysis: Added INR column '{new_inr_col}'")
                st.rerun()

    st.subheader(T("🔎 इंटरएक्टिव फ़िल्टर और कॉलम एक्सप्लोरर", "🔎 Interactive Filter & Column Explorer"))
    f_col1, f_col2, f_col3 = st.columns([1.2, 1.4, 1.4])
    all_lbl = "All" if is_en() else "सभी"
    with f_col1:
        sel_cols_da = st.multiselect(T("देखने के लिए कॉलम चुनें:", "Select Columns to Display:"), da_all, default=da_all, key="da_show_cols")
    with f_col2:
        search_kw = st.text_input(
            T("कीवर्ड से पंक्तियाँ खोजें:", "Search Rows by Keyword:"),
            placeholder=T("किसी शब्द या नंबर से खोजें...", "Search by any word or number..."),
            key="da_search_kw",
        )
    with f_col3:
        if da_cats:
            flt_cat = st.selectbox(T("Category फ़िल्टर कॉलम:", "Category Filter Column:"), [all_lbl] + da_cats, key="da_flt_cat")
            if flt_cat != all_lbl:
                s_fcat = get_1d_series(active_df, flt_cat)
                cat_vals = sorted(s_fcat.dropna().astype(str).unique().tolist())
                flt_val = st.selectbox(T(f"{flt_cat} चुनें:", f"Select {flt_cat}:"), [all_lbl] + cat_vals, key="da_flt_val")
            else:
                flt_val = all_lbl
        else:
            flt_cat, flt_val = all_lbl, all_lbl

    da_view = active_df.copy()
    if flt_cat != all_lbl and flt_val != all_lbl:
        da_view = da_view[get_1d_series(da_view, flt_cat).astype(str) == flt_val]
    if search_kw.strip():
        kw_l = search_kw.strip().lower()
        mask = pd.Series(False, index=da_view.index)
        for c in da_view.columns:
            mask = mask | get_1d_series(da_view, c).astype(str).str.lower().str.contains(kw_l, na=False)
        da_view = da_view[mask]

    cols_to_show = sel_cols_da if sel_cols_da else da_all
    st.caption(
        T(
            f"फ़िल्टर परिणाम: **{len(da_view):,}** पंक्तियाँ × **{len(cols_to_show)}** कॉलम",
            f"Filtered Results: **{len(da_view):,}** rows × **{len(cols_to_show)}** columns",
        )
    )
    st.dataframe(da_view[cols_to_show].head(50), use_container_width=True)

    with st.expander(T("🩺 कॉलम स्वास्थ्य (Missing / Unique) और Numeric विवरण", "🩺 Column Health (Missing / Unique) & Numeric Summary"), expanded=False):
        st.dataframe(build_all_columns_profile(da_view), use_container_width=True)
        if da_nums:
            st.dataframe(da_view[da_nums].describe().round(2), use_container_width=True)

    with st.expander(T("📐 GroupBy विश्लेषण और चार्ट", "📐 GroupBy Analysis & Chart"), expanded=False):
        if da_all:
            gb_c1, gb_c2, gb_c3, gb_c4 = st.columns(4)
            gb_by = gb_c1.selectbox(T("Group By कॉलम:", "Group By Column:"), da_all, index=0, key="da_gb_by")
            val_choices = da_nums if da_nums else da_all
            gb_val = gb_c2.selectbox(T("Value कॉलम:", "Value Column:"), val_choices, index=0, key="da_gb_val")
            gb_fn = gb_c3.selectbox("Function:", ["sum", "mean", "count", "max", "min"], key="da_gb_fn")
            gb_ch = gb_c4.selectbox(T("Chart प्रकार:", "Chart Type:"), ["Bar Chart", "Line Chart"], key="da_gb_ch")

            s_grp_1d = get_1d_series(da_view, gb_by)
            s_val_1d = get_1d_series(da_view, gb_val)
            gb_temp = pd.DataFrame({
                "Group_Col": s_grp_1d.astype(str),
                "Val_Col": pd.to_numeric(s_val_1d, errors="coerce"),
            }).dropna(subset=["Val_Col"])

            if not gb_temp.empty:
                out_col_name = f"{gb_fn}_{gb_val}"
                grp_tbl = (
                    gb_temp.groupby("Group_Col")["Val_Col"]
                    .agg(gb_fn)
                    .reset_index()
                    .sort_values(by="Val_Col", ascending=False)
                )
                grp_tbl.columns = [str(gb_by), out_col_name]

                g_left, g_right = st.columns([1.1, 1.3])
                with g_left:
                    st.dataframe(grp_tbl, use_container_width=True)
                with g_right:
                    fig_gb, ax_gb = plt.subplots(figsize=(6.2, 3.8), dpi=120)
                    plot_top = grp_tbl.head(10)
                    if gb_ch == "Bar Chart":
                        ax_gb.bar(plot_top[str(gb_by)], plot_top[out_col_name], color="#2563EB", alpha=0.85, edgecolor="white")
                    else:
                        ax_gb.plot(plot_top[str(gb_by)], plot_top[out_col_name], marker="o", linewidth=2.2, color="#0F766E")
                    ax_gb.set_title(f"{gb_fn.upper()}({gb_val}) by {gb_by}", fontsize=10.5, fontweight="bold")
                    plt.xticks(rotation=30, ha="right")
                    ax_gb.grid(True, linestyle="--", alpha=0.3)
                    ax_gb.spines["top"].set_visible(False)
                    ax_gb.spines["right"].set_visible(False)
                    plt.tight_layout()
                    st.pyplot(fig_gb, use_container_width=True)
                    plt.close(fig_gb)
            else:
                st.info(
                    T(
                        f"'{gb_val}' कॉलम में Numeric डेटा नहीं मिला; 'count' चुनकर या दूसरा कॉलम चुनकर देखें।",
                        f"No numeric data found in '{gb_val}'; try selecting 'count' or another column.",
                    )
                )

    if st.button(T("🤖 AI से Data Analysis रिपोर्ट जनरेट करें", "🤖 Generate AI Data Analysis Report"), key="da_ai_btn"):
        local_rep = build_local_stats_summary(da_view)
        if is_en():
            p_da = (
                "You are I'm AI Buddy — a senior Data Analyst & Personal Decision Advisor. Write a clear, concise summary report in English "
                "covering:\n"
                "1. **Key Findings & Patterns**\n"
                "2. **Data Quality & Cleaning Notes**\n"
                "3. **What Matters Most for Me & What I Should Do Next (Practical Action Plan)** — clearly tell the user what is most important for their work/decisions from this result and exact next steps to take.\n\n"
                + local_rep
            )
        else:
            p_da = (
                "तुम I'm AI Buddy हो — एक सीनियर डेटा एनालिस्ट और प्रैक्टिकल एडवाइज़र। इस डेटासेट के लिए सरल हिंदी में संक्षिप्त रिपोर्ट दो जिसमें ये 3 हिस्से हों:\n"
                "1. **मुख्य बातें और पैटर्न (Key Findings)**\n"
                "2. **डेटा क्वालिटी और सुधार (Data Quality Notes)**\n"
                "3. **इस डेटा से मेरे लिए क्या ज़रूरी है और मुझे आगे क्या करना चाहिए (Next Steps & Useful Takeaways)** — साफ-साफ बताओ कि इस रिज़ल्ट में मेरे काम की सबसे ज़रूरी चीज़ क्या है और अगला कदम क्या होना चाहिए।\n\n"
                + local_rep
            )
        with st.spinner(T(f"{selected_provider} से एनालिसिस रिपोर्ट बन रही है...", f"Generating analysis report via {selected_provider}...")):
            ans, err = call_ai_provider(ai_config, p_da)
        st.session_state.da_ai_summary = ans if ans else f"{local_rep}\n\n*(AI Note: {err})*"

    if st.session_state.da_ai_summary:
        st.markdown(st.session_state.da_ai_summary)

    st.divider()
    report_sections = [
        "# I'm AI Buddy — Data Analysis Report",
        f"- **Dataset Shape:** {da_view.shape[0]} rows × {da_view.shape[1]} columns",
        f"- **Active Columns:** {', '.join(map(str, cols_to_show))}",
        "",
        "## Statistical Summary",
        build_local_stats_summary(da_view),
    ]
    if st.session_state.da_ai_summary:
        report_sections.extend(["", "## AI Analysis Insights", st.session_state.da_ai_summary])

    st.download_button(
        T("📄 पूरी Analysis रिपोर्ट डाउनलोड करें (.md)", "📄 Download Full Analysis Report (.md)"),
        data="\n".join(report_sections).encode("utf-8"),
        file_name="im_ai_buddy_analysis_report.md",
        mime="text/markdown",
        key="da_dl_report_btn",
    )

# ------------------------------------------------------------------------------
# TAB 2: SQL STUDIO
# ------------------------------------------------------------------------------
with tab_sql:
    st.header(T("🗄️ SQL एनालिस्ट स्टूडियो (टेबल नाम: `dataset`)", "🗄️ SQL Analyst Studio (Table Name: `dataset`)"))

    sql_cats = active_df.select_dtypes(exclude="number").columns.tolist()
    sql_nums = active_df.select_dtypes(include="number").columns.tolist()
    fc = sql_cats[0] if sql_cats else active_df.columns[0]
    fn = sql_nums[0] if sql_nums else active_df.columns[0]
    analysis_queries_map = build_sql_analysis_library(fc, fn)

    eng_opts = ["DuckDB (Window + CTE)", "SQLite3 (Built-in)"] if HAS_DUCKDB else ["SQLite3 (Built-in)"]
    s_top1, s_top2 = st.columns([2, 3])
    with s_top1:
        chosen_engine = st.selectbox(T("SQL इंजन:", "SQL Engine:"), eng_opts, key="sql_eng_sel")
    with s_top2:
        nl_sql = st.text_input(
            T("हिंदी/इंग्लिश में सवाल लिखें → AI SQL बनाएगा:", "Ask in English/Hindi → AI will write SQL:"),
            placeholder=T(
                "जैसे: हर Category का कुल Revenue और औसत निकालो",
                "e.g., Calculate total revenue and average per category",
            ),
            key="sql_nl_box",
        )
        if st.button(T("✨ AI से SQL लिखवाएं", "✨ Generate SQL with AI"), key="sql_gen_btn") and nl_sql.strip():
            cols_desc = ", ".join([f"{c} ({str(active_df[c].dtype)})" for c in active_df.columns])
            p_sql = (
                f"Write ONLY a valid SQL query for table `dataset` with columns: {cols_desc}.\n"
                f"User request: {nl_sql.strip()}\nNo markdown fences, no explanation."
            )
            with st.spinner(T(f"{selected_provider} से SQL तैयार हो रहा है...", f"Generating SQL via {selected_provider}...")):
                q_gen, q_err = call_ai_provider(ai_config, p_sql)
            if q_gen:
                q_clean = re.sub(r"\n\n\*\(Provider:.*?\)\*$", "", q_gen.strip())
                q_clean = re.sub(r"^```(?:sql)?\s*", "", q_clean, flags=re.I)
                q_clean = re.sub(r"\s*```$", "", q_clean).strip()
                set_sql_editor_query(q_clean)
                st.session_state.sql_ai_msg = T(
                    f"{selected_provider} ने SQL क्वेरी नीचे एडिटर में भर दी है।",
                    f"{selected_provider} has populated the SQL query in the editor below.",
                )
                st.rerun()
            else:
                st.warning(T(f"AI SQL जनरेट नहीं हो सका: {q_err}", f"Could not generate AI SQL: {q_err}"))

    if st.session_state.sql_ai_msg:
        st.info(st.session_state.sql_ai_msg)

    st.subheader(T("📚 सभी Analysis SQL Queries (बॉक्स से चुनें)", "📚 All Analysis SQL Queries (Select from Box)"))
    q_box_c1, q_box_c2 = st.columns([3, 1])
    with q_box_c1:
        selected_q_name = st.selectbox(
            T("तैयार Analysis SQL Query चुनें:", "Select Ready-to-Run SQL Query:"),
            list(analysis_queries_map.keys()),
            key="sql_all_queries_box",
        )
    with q_box_c2:
        st.write("")
        if st.button(T("📥 क्वेरी एडिटर में डालें", "📥 Load into Editor"), key="sql_load_box_btn"):
            set_sql_editor_query(analysis_queries_map[selected_q_name])
            st.rerun()

    if st.session_state.sql_last_preset != selected_q_name:
        st.session_state.sql_last_preset = selected_q_name
        set_sql_editor_query(analysis_queries_map[selected_q_name])
        st.rerun()

    st.text_area(T("SQL क्वेरी एडिटर:", "SQL Query Editor:"), height=175, key="sql_text_area", on_change=_sync_sql_from_area)

    if st.button(T("▶️ SQL क्वेरी चलाएं", "▶️ Run SQL Query"), type="primary", key="sql_run_btn"):
        r_df, r_err = run_sql_engine(chosen_engine, active_df, st.session_state.sql_text_area)
        st.session_state.sql_res_df = r_df
        st.session_state.sql_err_msg = r_err

    if st.session_state.sql_err_msg:
        st.error(f"SQL Error: {st.session_state.sql_err_msg}")

    if st.session_state.sql_res_df is not None:
        out_sql = st.session_state.sql_res_df
        st.success(
            T(
                f"परिणाम: {len(out_sql)} पंक्तियाँ × {len(out_sql.columns)} कॉलम",
                f"Result: {len(out_sql)} rows × {len(out_sql.columns)} columns",
            )
        )
        st.dataframe(out_sql, use_container_width=True)
        st.download_button(
            T("📥 SQL रिजल्ट डाउनलोड करें (.csv)", "📥 Download SQL Result (.csv)"),
            data=out_sql.to_csv(index=False).encode("utf-8"),
            file_name="im_ai_buddy_sql_output.csv",
            mime="text/csv",
            key="sql_dl_btn",
        )

# ------------------------------------------------------------------------------
# TAB 3: POWER BI AI STUDIO
# ------------------------------------------------------------------------------
with tab_pbi:
    st.header(T("📈 Power BI AI डैशबोर्ड स्टूडियो (9 Charts + AI Background)", "📈 Power BI AI Dashboard Studio (9 Charts + AI Background)"))

    if st.session_state.bi_bg_img is None:
        st.session_state.bi_bg_img = build_local_soft_bg()
        st.session_state.bi_bg_src = "Default Soft Background"

    p_cfg1, p_cfg2, p_cfg3, p_cfg4 = st.columns([1.2, 1.2, 1.2, 1.4])
    with p_cfg1:
        bi_chart_count = st.slider(T("चार्ट्स की संख्या:", "Number of Charts:"), 1, 9, 2, key="bi_num_charts")
    with p_cfg2:
        bi_top_n = st.slider(T("Top N कैटेगरी:", "Top N Categories:"), 3, 15, 7, key="bi_topn")
    with p_cfg3:
        bi_use_bg = st.checkbox(T("बैकग्राउंड इमेज दिखाएं", "Show Background Image"), value=True, key="bi_bg_chk")
        bi_opacity = st.slider(T("इमेज Opacity:", "Image Opacity:"), 0.06, 0.45, 0.16, 0.02, key="bi_opac")
    with p_cfg4:
        bi_bg_prompt = st.text_input(
            T("AI बैकग्राउंड थीम:", "AI Background Theme:"),
            value="Minimalist soft pastel geometric presentation background, no text",
            key="bi_bg_prm",
        )
        if st.button(T("🎨 नई AI बैकग्राउंड इमेज", "🎨 Generate New AI Background"), key="bi_new_bg_btn"):
            with st.spinner(T("बैकग्राउंड बन रहा है...", "Generating background...")):
                nim, nsrc = generate_ai_bg_image(gemini_key, bi_bg_prompt)
                st.session_state.bi_bg_img = nim
                st.session_state.bi_bg_src = nsrc
            st.rerun()

    with st.expander(T("✏️ Power BI डेटा सेल एडिट करें (Top 200 Rows Safe Mode)", "✏️ Edit Power BI Data Cells (Top 200 Rows Safe Mode)"), expanded=False):
        edit_slice = active_df.head(200).copy()
        edited_bi_grid = st.data_editor(edit_slice, num_rows="dynamic", use_container_width=True, key="bi_grid_edit")
        if st.button(T("💾 एडिट किया हुआ डेटा सेव करें", "💾 Save Edited Data"), key="bi_save_grid"):
            if len(active_df) > 200:
                st.session_state.uni_df = pd.concat([edited_bi_grid, active_df.iloc[200:]], ignore_index=True)
            else:
                st.session_state.uni_df = edited_bi_grid
            st.rerun()

    bi_nums = active_df.select_dtypes(include="number").columns.tolist()
    bi_cats = active_df.select_dtypes(exclude="number").columns.tolist()
    bi_all = active_df.columns.tolist()

    bi_view = active_df.copy()
    slicer_cols = [c for c in bi_cats if 1 < active_df[c].nunique(dropna=True) <= 50]
    if slicer_cols:
        st.subheader(T("🎛️ Slicers / फ़िल्टर्स", "🎛️ Slicers / Filters"))
        sc_boxes = st.columns(min(3, len(slicer_cols)))
        for i, sc in enumerate(slicer_cols[:3]):
            s_sl = get_1d_series(active_df, sc)
            u_opts = sorted(s_sl.dropna().astype(str).unique().tolist())
            sel_opts = sc_boxes[i].multiselect(f"{sc}:", u_opts, default=u_opts, key=f"pbi_sl_{sc}")
            if sel_opts:
                bi_view = bi_view[get_1d_series(bi_view, sc).astype(str).isin(sel_opts)]

    st.subheader("📌 KPI Cards")
    kc1, kc2, kc3, kc4 = st.columns(4)
    kc1.metric(T("कुल रिकॉर्ड्स", "Total Records"), f"{len(bi_view):,}")
    if bi_nums:
        kpi_num = st.selectbox(T("KPI Numeric कॉलम:", "KPI Numeric Column:"), bi_nums, key="pbi_kpi_num")
        s_kv = pd.to_numeric(get_1d_series(bi_view, kpi_num), errors="coerce").dropna()
        kc2.metric(T(f"कुल {kpi_num}", f"Total {kpi_num}"), f"{s_kv.sum():,.2f}" if not s_kv.empty else "0")
        kc3.metric(T(f"औसत {kpi_num}", f"Avg {kpi_num}"), f"{s_kv.mean():,.2f}" if not s_kv.empty else "0")
    else:
        kpi_num = None
        kc2.metric(T("Numeric कॉलम", "Numeric Columns"), "0")
        kc3.metric(T("Text कॉलम", "Text Columns"), str(len(bi_cats)))

    if bi_cats:
        kpi_cat = st.selectbox(T("KPI Category कॉलम:", "KPI Category Column:"), bi_cats, key="pbi_kpi_cat")
        vc_k = get_1d_series(bi_view, kpi_cat).dropna().astype(str).value_counts()
        kc4.metric(f"Top {kpi_cat}", f"{vc_k.index[0]} ({vc_k.iloc[0]})" if not vc_k.empty else "N/A")
    else:
        kc4.metric("Nulls", str(int(bi_view.isna().sum().sum())))

    st.subheader(T(f"📊 डैशबोर्ड विज़ुअल्स ({bi_chart_count} Charts)", f"📊 Dashboard Visuals ({bi_chart_count} Charts)"))
    all_9_charts = ["Horizontal Bar", "Bar", "Stacked Bar", "Line", "Area", "Donut", "Scatter", "Histogram", "Box"]
    agg_choices = ["Sum", "Avg", "Count", "Max"]

    for r_start in range(0, bi_chart_count, 2):
        grid_cols = st.columns(2)
        for offset in range(2):
            idx_c = r_start + offset
            if idx_c >= bi_chart_count:
                break
            with grid_cols[offset]:
                with st.container(border=True):
                    st.markdown(f"**Chart #{idx_c + 1}**")
                    ch_type = st.selectbox("Chart Type:", all_9_charts, index=idx_c % len(all_9_charts), key=f"pbi_ct_{idx_c}")
                    cc1, cc2, cc3 = st.columns(3)
                    def_x = bi_cats[idx_c % len(bi_cats)] if bi_cats else bi_all[idx_c % len(bi_all)]
                    def_y = bi_nums[idx_c % len(bi_nums)] if bi_nums else bi_all[idx_c % len(bi_all)]
                    x_c = cc1.selectbox("X / Category:", bi_all, index=bi_all.index(def_x), key=f"pbi_x_{idx_c}")
                    y_c = cc2.selectbox("Y / Metric:", bi_all, index=bi_all.index(def_y), key=f"pbi_y_{idx_c}")
                    ag_c = cc3.selectbox("Aggregation:", agg_choices, index=0, key=f"pbi_ag_{idx_c}")

                    st_c = None
                    if ch_type == "Stacked Bar":
                        st_opts = [c for c in bi_all if c != x_c]
                        if st_opts:
                            st_c = st.selectbox(T("Stack / Legend कॉलम:", "Stack / Legend Column:"), st_opts, key=f"pbi_st_{idx_c}")

                    img_out = render_bi_chart_with_bg(
                        bi_view,
                        chart_type=ch_type,
                        x_col=x_c,
                        y_col=y_c,
                        stack_col=st_c,
                        agg_func=ag_c,
                        top_n=bi_top_n,
                        bg_img=st.session_state.bi_bg_img,
                        use_bg=bi_use_bg,
                        opacity_val=bi_opacity,
                    )
                    st.image(img_out, use_container_width=True)

    st.divider()
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        dax_req = st.text_input(
            T("DAX फ़ॉर्मूला बनवाएं:", "Generate DAX Formula:"),
            placeholder=T("जैसे: Total Revenue, Profit Margin %, या Rank", "e.g., Total Revenue, Profit Margin %, or Rank"),
            key="pbi_dax_in",
        )
        if st.button(T("📐 DAX जनरेट करें", "📐 Generate DAX"), key="pbi_dax_btn") and dax_req.strip():
            lang_inst = "Give short English explanation + DAX code." if is_en() else "Give short Hindi explanation + DAX code."
            p_d = f"Write a clean Power BI DAX measure for columns {bi_all} and requirement: {dax_req.strip()}. {lang_inst}"
            with st.spinner(T(f"{selected_provider} से DAX बन रहा है...", f"Generating DAX via {selected_provider}...")):
                dt, de = call_ai_provider(ai_config, p_d)
            st.session_state.bi_dax_code = (
                dt
                if dt
                else T(
                    f"DAX जनरेट नहीं हो सका ({de})।\nउदाहरण: `Total {kpi_num or 'Value'} = SUM('Table'[{kpi_num or 'Amount'}])`",
                    f"Could not generate DAX ({de}).\nExample: `Total {kpi_num or 'Value'} = SUM('Table'[{kpi_num or 'Amount'}])`",
                )
            )
        if st.session_state.bi_dax_code:
            st.markdown(st.session_state.bi_dax_code)

    with d_col2:
        if st.button(T("🧠 AI डैशबोर्ड सुझाव लें", "🧠 Get AI Dashboard Insights"), key="pbi_rev_btn"):
            if is_en():
                p_r = (
                    f"You are I'm AI Buddy — a Power BI expert & Decision Advisor. Write 4 key dashboard KPI insights in English "
                    f"and end with a dedicated section **What Matters Most & What I Should Do Next** explaining the most useful takeaway and exact next action from this dashboard: "
                    f"columns = {bi_all}, rows = {len(bi_view)}"
                )
            else:
                p_r = (
                    f"तुम I'm AI Buddy — एक Power BI विशेषज्ञ हो। इस डैशबोर्ड डेटा के लिए सरल हिंदी में "
                    f"4 मुख्य KPI निष्कर्ष लिखो और अंत में **इस डैशबोर्ड से मेरे लिए क्या ज़रूरी है और आगे क्या करना चाहिए** शीर्षक से मेरे काम की सबसे महत्वपूर्ण बात और अगला प्रैक्टिकल कदम बताओ: "
                    f"कॉलम = {bi_all}, पंक्तियाँ = {len(bi_view)}"
                )
            with st.spinner(T(f"{selected_provider} से BI रिव्यू तैयार हो रहा है...", f"Generating BI review via {selected_provider}...")):
                rt, re_msg = call_ai_provider(ai_config, p_r)
            st.session_state.bi_ai_review = (
                rt
                if rt
                else T(
                    f"लोकल BI नोट: कुल पंक्तियाँ = {len(bi_view)} ({re_msg})",
                    f"Local BI Note: Total rows = {len(bi_view)} ({re_msg})",
                )
            )
        if st.session_state.bi_ai_review:
            st.markdown(st.session_state.bi_ai_review)
            pbi_rep_md = "# I'm AI Buddy — Power BI AI Report\n\n" + st.session_state.bi_ai_review
            if st.session_state.bi_dax_code:
                pbi_rep_md += "\n\n## DAX Formula\n" + st.session_state.bi_dax_code
            st.download_button(
                T("📥 Power BI AI Report डाउनलोड करें (.md)", "📥 Download Power BI AI Report (.md)"),
                data=pbi_rep_md.encode("utf-8"),
                file_name="im_ai_buddy_powerbi_ai_report.md",
                mime="text/markdown",
                key="pbi_dl_report_btn",
            )

# ------------------------------------------------------------------------------
# TAB 4: COMPLETE DATA SCIENCE STUDIO + ALL FUNCTIONS BOX + ONE-CLICK AI REPORT
# ------------------------------------------------------------------------------
with tab_ds:
    st.header(
        T(
            "🧠 Complete Data Science Studio (Cleaning, Features, Algorithms & One-Click AI Report)",
            "🧠 Complete Data Science Studio (Cleaning, Features, Algorithms & One-Click AI Report)",
        )
    )

    ds_nums = active_df.select_dtypes(include="number").columns.tolist()
    ds_cats = active_df.select_dtypes(exclude="number").columns.tolist()
    ds_all = active_df.columns.tolist()

    with st.expander(
        T("📦 Data Science Function & Algorithm Box (सभी उपलब्ध टूल्स की सूची)", "📦 Data Science Function & Algorithm Box (All Available Tools)"),
        expanded=False,
    ):
        all_fn_lbl = "All Functions (Show All)" if is_en() else "All Functions (सभी एक साथ)"
        cat_box_sel = st.selectbox(
            T("Data Science Category Box चुनें:", "Select Data Science Category Box:"),
            [all_fn_lbl] + list(DS_FUNCTION_CATALOG.keys()),
            key="ds_func_cat_box",
        )
        if cat_box_sel == all_fn_lbl:
            f_cols = st.columns(2)
            items_list = list(DS_FUNCTION_CATALOG.items())
            for idx_cat, (grp_title, fn_list) in enumerate(items_list):
                with f_cols[idx_cat % 2]:
                    st.markdown(f"**{grp_title}**")
                    st.selectbox(
                        f"{grp_title} — Function/Algorithm List:",
                        fn_list,
                        key=f"ds_fn_list_{idx_cat}",
                    )
        else:
            chosen_fn_item = st.selectbox(
                T(f"{cat_box_sel} — उपलब्ध Functions / Algorithms:", f"{cat_box_sel} — Available Functions / Algorithms:"),
                DS_FUNCTION_CATALOG[cat_box_sel],
                key="ds_fn_single_box",
            )
            st.info(
                T(
                    f"चयनित टूल: **{chosen_fn_item}** — नीचे संबंधित सेक्शन में जाकर इसे सीधे डेटा पर लागू करें।",
                    f"Selected Tool: **{chosen_fn_item}** — Use the corresponding section below to apply it directly to your data.",
                )
            )

        if st.session_state.ds_action_log:
            st.markdown(T("**📝 Applied Transformation Log:**", "**📝 Applied Transformation Log:**"))
            for act_item in st.session_state.ds_action_log[-8:]:
                st.caption(f"• {act_item}")

    st.subheader(
        T(
            "🛠️ 1. Data Cleaning & Custom Column/Row Builder (जो चाहें जोड़ें या बदलें)",
            "🛠️ 1. Data Cleaning & Custom Column/Row Builder (Add or Modify Anything)",
        )
    )
    with st.expander(
        T(
            "🧹 Cleaning, Type Casting, Outlier Clipping & Custom Column/Formula",
            "🧹 Cleaning, Type Casting, Outlier Clipping & Custom Column/Formula",
        ),
        expanded=False,
    ):
        cl_t1, cl_t2, cl_t3 = st.columns(3)

        with cl_t1:
            st.markdown("**A. Missing Value Imputation & Cleaning**")
            imp_cols = st.multiselect(T("कॉलम्स चुनें:", "Select Columns:"), ds_all, default=ds_all[: min(3, len(ds_all))], key="ds_imp_cols")
            imp_method = st.selectbox(
                T("Imputation / Cleaning तरीका:", "Imputation / Cleaning Method:"),
                [
                    "Median (Numeric)",
                    "Mean (Numeric)",
                    "Mode / Most Frequent",
                    "Constant Value",
                    "Drop Missing Rows",
                    "Drop Duplicates",
                    "Trim Text Spaces",
                ],
                key="ds_imp_method",
            )
            const_val = st.text_input(T("Constant मान (यदि Constant चुना है):", "Constant Value (if selected):"), value="0", key="ds_const_val")
            if st.button(T("✅ Cleaning लागू करें", "✅ Apply Cleaning"), key="ds_apply_clean_btn"):
                tmp = active_df.copy()
                if imp_method == "Drop Duplicates":
                    tmp = tmp.drop_duplicates().reset_index(drop=True)
                elif imp_method == "Trim Text Spaces":
                    target_c = imp_cols if imp_cols else tmp.select_dtypes(include=["object", "string"]).columns.tolist()
                    for c in target_c:
                        tmp[c] = get_1d_series(tmp, c).apply(lambda x: x.strip() if isinstance(x, str) else x)
                elif imp_method == "Drop Missing Rows":
                    tmp = tmp.dropna(subset=imp_cols if imp_cols else None).reset_index(drop=True)
                else:
                    target_c = imp_cols if imp_cols else ds_all
                    for c in target_c:
                        s_c = get_1d_series(tmp, c)
                        if imp_method == "Median (Numeric)" and pd.api.types.is_numeric_dtype(s_c):
                            s_num = pd.to_numeric(s_c, errors="coerce")
                            tmp[c] = s_num.fillna(s_num.median())
                        elif imp_method == "Mean (Numeric)" and pd.api.types.is_numeric_dtype(s_c):
                            s_num = pd.to_numeric(s_c, errors="coerce")
                            tmp[c] = s_num.fillna(s_num.mean())
                        elif imp_method == "Mode / Most Frequent":
                            mode_v = s_c.mode(dropna=True)
                            if not mode_v.empty:
                                tmp[c] = s_c.fillna(mode_v.iloc[0])
                        elif imp_method == "Constant Value":
                            tmp[c] = s_c.fillna(const_val)
                st.session_state.uni_df = tmp
                log_ds_action(f"Cleaning: {imp_method} on {imp_cols or 'all'}")
                st.rerun()

        with cl_t2:
            st.markdown("**B. Data Type Casting & Outlier Handling**")
            cast_col = st.selectbox(T("कॉलम चुनें:", "Select Column:"), ds_all, key="ds_cast_col")
            cast_type = st.selectbox(
                T("नया Data Type:", "New Data Type:"),
                ["Numeric (float/int)", "String / Text", "Datetime", "Category"],
                key="ds_cast_type",
            )
            if st.button(T("🔄 Type बदलें", "🔄 Convert Type"), key="ds_apply_cast_btn"):
                tmp = active_df.copy()
                s_c = get_1d_series(tmp, cast_col)
                if cast_type.startswith("Numeric"):
                    tmp[cast_col] = pd.to_numeric(s_c, errors="coerce")
                elif cast_type.startswith("String"):
                    tmp[cast_col] = s_c.astype(str)
                elif cast_type == "Datetime":
                    tmp[cast_col] = pd.to_datetime(s_c, errors="coerce")
                elif cast_type == "Category":
                    tmp[cast_col] = s_c.astype("category")
                st.session_state.uni_df = tmp
                log_ds_action(f"Type Cast: '{cast_col}' -> {cast_type}")
                st.rerun()

            if ds_nums:
                out_col = st.selectbox(T("Outlier कॉलम:", "Outlier Column:"), ds_nums, key="ds_out_col")
                out_opts = ["IQR Clip (Cap to Bounds)", "Remove IQR Outliers"] if is_en() else ["IQR Clip (सीमा में रखें)", "Remove IQR Outliers"]
                out_act = st.selectbox("Outlier Action:", out_opts, key="ds_out_act")
                if st.button(T("📉 Outlier ठीक करें", "📉 Handle Outliers"), key="ds_apply_out_btn"):
                    tmp = active_df.copy()
                    s_o = pd.to_numeric(get_1d_series(tmp, out_col), errors="coerce")
                    q1, q3 = s_o.quantile(0.25), s_o.quantile(0.75)
                    iqr = q3 - q1
                    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                    if out_act.startswith("IQR Clip"):
                        tmp[out_col] = s_o.clip(lower=low, upper=high)
                    else:
                        tmp = tmp[(s_o >= low) & (s_o <= high)].reset_index(drop=True)
                    st.session_state.uni_df = tmp
                    log_ds_action(f"Outlier ({out_act}): '{out_col}'")
                    st.rerun()

        with cl_t3:
            st.markdown("**C. Add Custom Column / Formula / Drop Columns**")
            new_col_name = st.text_input(
                T("नया कॉलम नाम:", "New Column Name:"),
                placeholder=T("जैसे: total_score या log_price", "e.g., total_score or log_price"),
                key="ds_new_col_name",
            )
            if len(ds_nums) >= 2:
                f_c1 = st.selectbox(T("कॉलम 1:", "Column 1:"), ds_nums, index=0, key="ds_f_c1")
                f_op = st.selectbox(T("ऑपरेटर:", "Operator:"), ["+", "-", "*", "/", "Percentage (c1/c2*100)", "Diff % ((c2-c1)/c1*100)"], key="ds_f_op")
                f_c2 = st.selectbox(T("कॉलम 2:", "Column 2:"), ds_nums, index=min(1, len(ds_nums) - 1), key="ds_f_c2")
                if st.button(T("➕ नया कॉलम जोड़ें", "➕ Add New Column"), key="ds_add_calc_btn") and new_col_name.strip():
                    tmp = active_df.copy()
                    a_s = pd.to_numeric(get_1d_series(tmp, f_c1), errors="coerce")
                    b_s = pd.to_numeric(get_1d_series(tmp, f_c2), errors="coerce")
                    if f_op == "+":
                        tmp[new_col_name.strip()] = a_s + b_s
                    elif f_op == "-":
                        tmp[new_col_name.strip()] = a_s - b_s
                    elif f_op == "*":
                        tmp[new_col_name.strip()] = a_s * b_s
                    elif f_op == "/":
                        tmp[new_col_name.strip()] = a_s / b_s.replace(0, np.nan)
                    elif f_op.startswith("Percentage"):
                        tmp[new_col_name.strip()] = (a_s / b_s.replace(0, np.nan)) * 100.0
                    else:
                        tmp[new_col_name.strip()] = ((b_s - a_s) / a_s.replace(0, np.nan)) * 100.0
                    st.session_state.uni_df = tmp
                    log_ds_action(f"Added Column '{new_col_name.strip()}' ({f_c1} {f_op} {f_c2})")
                    st.rerun()

            drop_c_sel = st.multiselect(T("हटाने योग्य कॉलम्स (Drop Columns):", "Columns to Drop:"), ds_all, key="ds_drop_cols_sel")
            if st.button(T("🗑️ चुने हुए कॉलम हटाएं", "🗑️ Drop Selected Columns"), key="ds_drop_cols_btn") and drop_c_sel:
                keep_c = [c for c in ds_all if c not in drop_c_sel]
                if keep_c:
                    st.session_state.uni_df = active_df[keep_c].copy()
                    log_ds_action(f"Dropped Columns: {drop_c_sel}")
                    st.rerun()

    with st.expander(T("🔮 ML & Predictive Modeling Studio (On-Demand Load)", "🔮 ML & Predictive Modeling Studio (On-Demand Load)"), expanded=False):
        if st.button(T("⚡ ML Studio मॉड्यूल लोड करें", "⚡ Load ML Studio Module"), key="ds_load_ml_btn"):
            st.session_state["ds_ml_loaded"] = True

        if st.session_state.get("ds_ml_loaded"):
            from sklearn.compose import ColumnTransformer
            from sklearn.ensemble import (
                AdaBoostClassifier, AdaBoostRegressor, ExtraTreesClassifier, ExtraTreesRegressor,
                GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier,
                HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
            )
            from sklearn.impute import SimpleImputer
            from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
            from sklearn.metrics import (
                accuracy_score, classification_report, confusion_matrix, f1_score,
                mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score,
            )
            from sklearn.model_selection import train_test_split
            from sklearn.naive_bayes import GaussianNB
            from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
            from sklearn.neural_network import MLPClassifier, MLPRegressor
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import OneHotEncoder, StandardScaler
            from sklearn.svm import SVC, SVR
            from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

            ml_c1, ml_c2, ml_c3, ml_c4 = st.columns([1.2, 1.2, 1.5, 1.0])
            with ml_c1:
                ml_task = st.selectbox(T("Prediction प्रकार चुनें:", "Select Prediction Task:"), ["Regression (Numeric)", "Classification (Category)"], key="ds_ml_task")
            with ml_c2:
                tgt_opts = ds_nums if ml_task.startswith("Regression") and ds_nums else ([c for c in ds_all if 1 < active_df[c].nunique(dropna=True) <= 25] or ds_all)
                ml_target = st.selectbox(T("Target कॉलम:", "Target Column:"), tgt_opts, key="ds_ml_target")
            with ml_c3:
                feat_cands = [c for c in ds_all if c != ml_target]
                ml_features = st.multiselect(T("Feature कॉलम्स (X):", "Feature Columns (X):"), feat_cands, default=feat_cands[: min(4, len(feat_cands))], key="ds_ml_feats")
            with ml_c4:
                ml_max_rows = st.number_input("Max Rows:", min_value=500, max_value=100000, value=15000, step=1000, key="ds_ml_max_rows")

            algo_list = (
                ["Linear Regression", "Ridge Regression", "Random Forest Regressor", "Gradient Boosting Regressor", "HistGradientBoosting Regressor"]
                if ml_task.startswith("Regression")
                else ["Logistic Regression", "Random Forest Classifier", "Gradient Boosting Classifier", "Gaussian Naive Bayes", "MLP Classifier"]
            )
            chosen_algos = st.multiselect(T("Algorithms चुनें:", "Select Algorithms:"), algo_list, default=algo_list[:2], key="ds_chosen_algos")

            if st.button(T("🚀 मॉडल ट्रेन करें", "🚀 Train Models"), type="primary", key="ds_train_btn") and ml_features and chosen_algos:
                work = active_df[ml_features + [ml_target]].copy()
                if len(work) > int(ml_max_rows):
                    work = work.sample(n=int(ml_max_rows), random_state=42)
                num_f = work[ml_features].select_dtypes(include="number").columns.tolist()
                cat_f = [c for c in ml_features if c not in num_f]
                parts = []
                if num_f:
                    parts.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_f))
                if cat_f:
                    parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=20, sparse_output=False))]), cat_f))
                prep = ColumnTransformer(parts)

                reg_map = {
                    "Linear Regression": LinearRegression(),
                    "Ridge Regression": Ridge(alpha=1.0),
                    "Random Forest Regressor": RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42),
                    "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42),
                    "HistGradientBoosting Regressor": HistGradientBoostingRegressor(random_state=42),
                }
                clf_map = {
                    "Logistic Regression": LogisticRegression(max_iter=300),
                    "Random Forest Classifier": RandomForestClassifier(n_estimators=50, max_depth=12, random_state=42),
                    "Gradient Boosting Classifier": GradientBoostingClassifier(random_state=42),
                    "Gaussian Naive Bayes": GaussianNB(),
                    "MLP Classifier": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=250, random_state=42),
                }

                if ml_task.startswith("Regression"):
                    work[ml_target] = pd.to_numeric(work[ml_target], errors="coerce")
                    work = work.dropna(subset=[ml_target])
                    if len(work) >= 8:
                        X_tr, X_te, y_tr, y_te = train_test_split(work[ml_features], work[ml_target].astype(float), test_size=0.25, random_state=42)
                        rows_m = []
                        for nm in chosen_algos:
                            est = reg_map[nm]
                            p = Pipeline([("prep", prep), ("m", est)])
                            p.fit(X_tr, y_tr)
                            pr = p.predict(X_te)
                            rows_m.append({"Model": nm, "R2": round(float(r2_score(y_te, pr)), 4), "MAE": round(float(mean_absolute_error(y_te, pr)), 2), "RMSE": round(float(np.sqrt(mean_squared_error(y_te, pr))), 2)})
                        st.dataframe(pd.DataFrame(rows_m), use_container_width=True)
                else:
                    work[ml_target] = work[ml_target].astype(str)
                    vc = work[ml_target].value_counts()
                    work = work[work[ml_target].isin(vc[vc >= 2].index)]
                    if len(work) >= 8 and work[ml_target].nunique() >= 2:
                        X_tr, X_te, y_tr, y_te = train_test_split(work[ml_features], work[ml_target], test_size=0.25, random_state=42)
                        rows_m = []
                        for nm in chosen_algos:
                            est = clf_map[nm]
                            p = Pipeline([("prep", prep), ("m", est)])
                            p.fit(X_tr, y_tr)
                            pr = p.predict(X_te)
                            rows_m.append({"Model": nm, "Accuracy": round(float(accuracy_score(y_te, pr)), 4), "F1": round(float(f1_score(y_te, pr, average="weighted", zero_division=0)), 4)})
                        st.dataframe(pd.DataFrame(rows_m), use_container_width=True)

    with st.expander(T("📋 One-Click AI Report (पूरे डेटा का उत्तर)", "📋 One-Click AI Report (Complete Dataset Summary)"), expanded=False):
        if st.button(T("⚡ One-Click AI Report जनरेट करें", "⚡ Generate One-Click AI Report"), type="primary", key="ds_one_click_report_btn"):
            local_summary = build_local_stats_summary(active_df)
            p_rep = (
                ("Write a concise 4-point Data Analysis & Action summary in English:\n" if is_en() else "इस डेटासेट की संक्षिप्त रिपोर्ट और अगले कदम हिंदी में लिखो:\n")
                + local_summary[:1800]
            )
            with st.spinner(T("रिपोर्ट बन रही है...", "Generating report...")):
                rep_ans, rep_err = call_ai_provider(ai_config, p_rep)
            st.session_state.ds_full_ai_report = rep_ans if rep_ans else f"{local_summary}\n\n*(AI Note: {rep_err})*"
            st.rerun()

        if st.session_state.ds_full_ai_report:
            st.markdown(st.session_state.ds_full_ai_report)
            st.download_button(
                T("📥 AI Report डाउनलोड करें (.md)", "📥 Download AI Report (.md)"),
                data=st.session_state.ds_full_ai_report.encode("utf-8"),
                file_name="im_ai_buddy_ds_ai_report.md",
                mime="text/markdown",
                key="ds_dl_one_click_btn",
            )

# ------------------------------------------------------------------------------
# TAB 5: DEEP LEARNING LAB (ON-DEMAND)
# ------------------------------------------------------------------------------
with tab_dl:
    st.header(T("🧬 Deep Learning Lab", "🧬 Deep Learning Lab"))
    st.info(
        T(
            "तेज़ लोडिंग के लिए Deep Learning टूल्स बटन दबाने पर लोड होते हैं।",
            "Deep Learning tools load on demand when you click below for fast app startup.",
        )
    )
    if st.button(T("⚡ Deep Learning Lab चालू करें", "⚡ Activate Deep Learning Lab"), key="dl_act_btn"):
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler

        dl_nums = active_df.select_dtypes(include="number").columns.tolist()
        if len(dl_nums) >= 1:
            seq_col = st.selectbox("Numeric Sequence Column:", dl_nums, key="dl_fast_seq_col")
            s_seq = pd.to_numeric(get_1d_series(active_df, seq_col), errors="coerce").dropna().to_numpy()[:2000]
            if len(s_seq) > 10:
                win = 5
                X_w = np.array([s_seq[i : i + win] for i in range(len(s_seq) - win)])
                y_w = np.array([s_seq[i + win] for i in range(len(s_seq) - win)])
                sc = StandardScaler().fit(X_w)
                net = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=200, random_state=42).fit(sc.transform(X_w), y_w)
                nxt = float(net.predict(sc.transform(s_seq[-win:].reshape(1, -1)))[0])
                st.metric(f"Next Step Forecast ({seq_col})", f"{nxt:,.2f}")

# ------------------------------------------------------------------------------
# TAB 6: NLP & TIME-SERIES FORECASTING
# ------------------------------------------------------------------------------
with tab_nlp:
    st.header(T("💬 NLP Studio & Time-Series Forecasting", "💬 NLP Studio & Time-Series Forecasting"))
    nlp_nums = active_df.select_dtypes(include="number").columns.tolist()
    if nlp_nums:
        ts_val_col = st.selectbox(T("Forecast Numeric कॉलम:", "Forecast Numeric Column:"), nlp_nums, key="ts_fast_col")
        ts_horizon = st.slider(T("Future Steps:", "Future Steps:"), 3, 20, 7, key="ts_fast_hor")
        if st.button(T("📊 Trend Forecast चलाएं", "📊 Run Trend Forecast"), key="ts_fast_btn"):
            vals = pd.to_numeric(get_1d_series(active_df, ts_val_col), errors="coerce").dropna().to_numpy()
            if len(vals) >= 4:
                slope, intercept = np.polyfit(np.arange(len(vals)), vals, 1)
                fut_x = np.arange(len(vals), len(vals) + ts_horizon)
                fut_y = np.round(intercept + slope * fut_x, 2)
                st.dataframe(pd.DataFrame({"Step": range(1, ts_horizon + 1), "Forecast": fut_y}), use_container_width=True)
    else:
        st.info(T("Forecasting के लिए Numeric कॉलम आवश्यक है।", "At least 1 numeric column is required for forecasting."))
