# app.py
"""
Deep Learning Keyword Spotting — Light Mode with CSS animations (CSS-based)
Single-file Streamlit app:
- Synthetic dataset generation
- TF-IDF vectorizer + small Keras MLP
- Training (Start Training) -> then animated metrics, curves, confusion matrix appear
- Live Prediction with per-sentence TP/TN/FP/FN
- Download vectorizer (pickle) and model (.h5)
"""

# Import Streamlit dynamically and provide a minimal headless stub if it's not installed,
# so editors/linters won't report an unresolved import and the module can still be imported.
try:
    st = __import__("streamlit")
except Exception:
    # Lightweight stub providing only the attributes used in this file.
    class _StreamlitStub:
        def __init__(self):
            # session_state should behave like a dict in this app
            self.session_state = {}
            self.sidebar = self._Sidebar(self)

        class _Sidebar:
            def __init__(self, parent):
                self.parent = parent
            def title(self, *a, **k): return None
            def radio(self, *a, **k):
                # return first option if provided, else a sensible default
                if len(a) >= 2 and isinstance(a[1], (list, tuple)):
                    return a[1][0]
                return k.get("value", None)
            def number_input(self, *a, **k):
                return k.get("value", k.get("default", 0))
            def slider(self, *a, **k):
                return k.get("value", k.get("default", 0))
            def button(self, *a, **k):
                return False

        def set_page_config(self, *a, **k): pass
        def markdown(self, *a, **k): pass
        def warning(self, msg): print("STREAMLIT WARNING:", msg)
        def info(self, msg): print("STREAMLIT INFO:", msg)
        def success(self, msg): print("STREAMLIT SUCCESS:", msg)
        def header(self, *a, **k): pass
        def subheader(self, *a, **k): pass
        def title(self, *a, **k): pass
        def dataframe(self, *a, **k): pass
        def columns(self, spec=(2,)):
            # Return dummy context managers to support "with c1:" usage
            class _DummyCol:
                def __enter__(self): return self
                def __exit__(self, exc_type, exc, tb): return False
            try:
                n = len(spec)
            except Exception:
                n = 2
            return tuple(_DummyCol() for _ in range(n))
        def text_area(self, *a, **k):
            return k.get("value", "")
        def radio(self, *a, **k):
            if len(a) >= 2 and isinstance(a[1], (list, tuple)):
                return a[1][0]
            return k.get("value", None)
        def button(self, *a, **k): return False
        def pyplot(self, *a, **k): pass
        def download_button(self, *a, **k): pass
        def __getattr__(self, name):
            # Generic no-op for any other Streamlit API used in the file
            def _no_op(*a, **k): return None
            return _no_op

    st = _StreamlitStub()
    st.warning("Streamlit not installed — running in headless mode; UI features are disabled.")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import tempfile
import os
import base64
from io import BytesIO

# Try dynamic import to avoid editor/linter errors when TensorFlow is not installed,
# while still attempting runtime imports and fallbacks.
import importlib

tf = None
Sequential = None
Dense = None
Dropout = None
class Callback:
    pass
KERAS_BACKEND = None

try:
    tf_mod = importlib.import_module("tensorflow")
    tf = tf_mod
    # obtain keras functionality from tensorflow.keras if available
    keras_mod = getattr(tf_mod, "keras", None)
    if keras_mod is not None:
        # try common locations for classes
        Sequential = getattr(getattr(keras_mod, "models", keras_mod), "Sequential", getattr(keras_mod, "Sequential", None))
        Dense = getattr(getattr(keras_mod, "layers", keras_mod), "Dense", None)
        Dropout = getattr(getattr(keras_mod, "layers", keras_mod), "Dropout", None)
        Callback = getattr(getattr(keras_mod, "callbacks", keras_mod), "Callback", Callback)
    KERAS_BACKEND = "tensorflow"
except Exception:
    try:
        # Fallback to standalone Keras if available
        keras_mod = importlib.import_module("keras")
        Sequential = getattr(getattr(keras_mod, "models", keras_mod), "Sequential", getattr(keras_mod, "Sequential", None))
        Dense = getattr(getattr(keras_mod, "layers", keras_mod), "Dense", None)
        Dropout = getattr(getattr(keras_mod, "layers", keras_mod), "Dropout", None)
        Callback = getattr(getattr(keras_mod, "callbacks", keras_mod), "Callback", Callback)
        tf = None
        KERAS_BACKEND = "keras"
    except Exception:
        # Keras/TensorFlow not available — provide safe placeholders so the module imports,
        # but training/prediction features will be disabled at runtime with a Streamlit warning.
        tf = None
        Sequential = None
        Dense = None
        Dropout = None
        class Callback:
            pass
        KERAS_BACKEND = None
        st.warning("TensorFlow/Keras not available — training and prediction features are disabled.")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# ---------------------------
# CSS (Light Mode + Animations)
# ---------------------------
ANIM_CSS = """
<style>
:root{
  --card:#ffffff;
  --muted:#6b7280;
  --accent1:#7f5af0;
  --accent2:#8bd3dd;
  --accent3:#ff7ab6;
  --bg:#fbf8ff;
}

/* Page background */
[data-testid="stAppViewContainer"] > .main {
  background: linear-gradient(180deg, var(--bg) 0%, #ffffff 60%);
  padding-bottom: 30px;
}

/* Fancy header */
.header {
  background: linear-gradient(90deg, rgba(127,90,240,0.95) 0%, rgba(139,211,221,0.95) 45%, rgba(255,122,182,0.95) 100%);
  border-radius: 16px;
  padding: 26px;
  color: white;
  box-shadow: 0 10px 30px rgba(2,6,23,0.08);
  margin-bottom: 16px;
  position: relative;
  overflow: hidden;
}
.header .title { font-size:28px; margin:0; font-weight:800; }
.header .subtitle { margin:6px 0 0 0; opacity:0.95; }

/* subtle floating blobs */
.header .blob {
  position: absolute;
  border-radius: 50%;
  filter: blur(28px);
  opacity: 0.28;
}
.header .b1 { width:200px; height:200px; right:-40px; top:-40px; background: radial-gradient(circle at 20% 20%, rgba(255,255,255,0.35), rgba(255,255,255,0));}
.header .b2 { width:140px; height:140px; left:-30px; bottom:-30px; background: radial-gradient(circle at 30% 30%, rgba(255,255,255,0.28), rgba(255,255,255,0));}

/* header content layout */
.header-row { display:flex; gap:18px; align-items:center; width:100%; }
.logo {
  width:88px; height:88px; border-radius:14px; background: rgba(255,255,255,0.13);
  display:flex; align-items:center; justify-content:center; flex-shrink:0;
  box-shadow: 0 8px 20px rgba(2,6,23,0.06);
}

/* animated metric cards */
.metric-grid { display:flex; gap:12px; flex-wrap:wrap; margin-bottom:12px; }
.metric-card {
  background:var(--card); padding:12px; border-radius:12px; min-width:130px;
  box-shadow: 0 8px 18px rgba(2,6,23,0.06);
  opacity:0; transform: translateY(12px) scale(0.985);
}

/* Chart & matrix wrapper animation */
.anim-block {
  opacity:0; transform: scale(0.96) translateY(12px);
}

/* fade+scale animation */
@keyframes fadeScaleIn {
  0% { opacity:0; transform: scale(0.96) translateY(18px); }
  60% { opacity:1; transform: scale(1.02) translateY(-6px); }
  100% { opacity:1; transform: scale(1.00) translateY(0); }
}

/* utility classes for applying animation and delays */
.animate { animation-name: fadeScaleIn; animation-duration: 560ms; animation-fill-mode: both; animation-timing-function: cubic-bezier(.2,.9,.2,1); }
[data-delay="0"] { animation-delay: 0ms; }
[data-delay="1"] { animation-delay: 120ms; }
[data-delay="2"] { animation-delay: 240ms; }
[data-delay="3"] { animation-delay: 360ms; }
[data-delay="4"] { animation-delay: 480ms; }

/* small helpers */
.small-muted { color:var(--muted); font-size:13px; }
.result-card { padding:12px; border-radius:10px; margin-bottom:10px; }

/* responsive */
@media (max-width:880px){
  .header-row { flex-direction:column; align-items:flex-start; gap:10px; }
  .metric-grid { justify-content:flex-start; }
}
</style>
"""

# ---------------------------
# Utils: dataset generation
# ---------------------------
KEYWORDS = ["python", "django", "flask", "numpy", "pandas", "tensorflow", "keras", "pip", "virtualenv", "py"]

def generate_sample(contains=True):
    noise_words = ["project", "code", "script", "function", "class", "data", "database", "app", "server", "model", "train"]
    if contains:
        k = np.random.choice(KEYWORDS, size=np.random.randint(1,3), replace=False)
        words = list(k) + list(np.random.choice(noise_words, size=3))
        np.random.shuffle(words)
        return " ".join(words)
    else:
        words = list(np.random.choice(noise_words, size=5))
        return " ".join(words)

def generate_dataset(n_train=300, n_test=60, pos_ratio=0.5, seed=42):
    np.random.seed(seed)
    n_pos_train = int(n_train * pos_ratio)
    n_neg_train = n_train - n_pos_train
    train_texts = [generate_sample(True) for _ in range(n_pos_train)] + [generate_sample(False) for _ in range(n_neg_train)]
    train_labels = [1]*n_pos_train + [0]*n_neg_train

    n_pos_test = int(n_test * pos_ratio)
    n_neg_test = n_test - n_pos_test
    test_texts = [generate_sample(True) for _ in range(n_pos_test)] + [generate_sample(False) for _ in range(n_neg_test)]
    test_labels = [1]*n_pos_test + [0]*n_neg_test

    train_df = pd.DataFrame({"text": train_texts, "label": train_labels})
    test_df = pd.DataFrame({"text": test_texts, "label": test_labels})
    train_df = train_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    test_df = test_df.sample(frac=1, random_state=seed+1).reset_index(drop=True)
    return train_df, test_df

# ---------------------------
# Model building & callback
# ---------------------------
def build_model(input_dim):
    model = Sequential([
        Dense(128, activation="relu", input_shape=(input_dim,)),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

class StreamlitCallback(Callback):
    def __init__(self):
        super().__init__()
        self.history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        for k in self.history.keys():
            self.history[k].append(logs.get(k))

# ---------------------------
# Helpers for images (plots -> base64)
# ---------------------------
def fig_to_base64_img(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches='tight')
    buf.seek(0)
    img_bytes = buf.getvalue()
    b64 = base64.b64encode(img_bytes).decode()
    plt.close(fig)
    return f"data:image/png;base64,{b64}"

# ---------------------------
# Streamlit UI & session
# ---------------------------
st.set_page_config(page_title="Keyword Spotting — Animated Results", layout="wide")
st.markdown(ANIM_CSS, unsafe_allow_html=True)

# header
header_html = """
<div class="header">
  <div class="header-row">
    <div class="logo">
      <!-- gradient SVG logo -->
      <svg width="64" height="64" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <linearGradient id="lg" x1="0" x2="1" y1="0" y2="1">
            <stop offset="0%" stop-color="#7f5af0"/>
            <stop offset="50%" stop-color="#8bd3dd"/>
            <stop offset="100%" stop-color="#ff7ab6"/>
          </linearGradient>
        </defs>
        <rect rx="12" width="64" height="64" fill="url(#lg)"/>
        <g transform="translate(9,9)" fill="white" opacity="0.95">
          <path d="M13 2c-3.2 0-5.8 2.8-5.8 6.2S9.8 14.5 13 14.5h1v-2c0-3 2.5-5.5 5.5-5.5S25 9.4 25 12.5V14h1.2C28.7 14 31 16.2 31 18.8s-2.3 4.8-4.8 4.8H25v2c0 3.2-2.6 5.8-5.8 5.8S13 29 13 25.8v-1h-1.2C9.8 24.8 7.5 22.6 7.5 20S9.8 15 12.8 15H13V12C13 8.8 15.6 6 18.8 6S24.5 8.8 24.5 12.2 22 18.5 18.8 18.5H18" stroke="white" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
        </g>
      </svg>
    </div>
    <div style="flex:1">
      <div class="title">Deep Keyword Spotter</div>
      <div class="subtitle">Detects whether text <strong>contains Python</strong> or <strong>doesn’t</strong> — click Start Training to see animated results.</div>
    </div>
    <div style="min-width:160px; text-align:right;">
      <div style="background:rgba(255,255,255,0.12); display:inline-block; padding:8px 12px; border-radius:999px; color:white; font-weight:600">Light Mode</div>
    </div>
  </div>
</div>
"""
st.markdown(header_html, unsafe_allow_html=True)

# initialize session state
if "train_df" not in st.session_state:
    st.session_state["train_df"], st.session_state["test_df"] = generate_dataset()
    st.session_state["vectorizer"] = None
    st.session_state["model"] = None
    st.session_state["history"] = None
    st.session_state["metrics"] = None
    st.session_state["conf_matrix"] = None
    st.session_state["trained"] = False
    st.session_state["acc_cm"] = np.array([[0,0],[0,0]])

# sidebar controls
st.sidebar.title("Controls")
page = st.sidebar.radio("Navigation", ["Home", "Dataset", "Training Results", "Live Prediction"])
n_train = st.sidebar.number_input("Training samples", min_value=50, max_value=2000, value=300, step=50)
n_test = st.sidebar.number_input("Test samples", min_value=10, max_value=1000, value=60, step=10)
epochs = st.sidebar.slider("Epochs", min_value=5, max_value=60, value=20)
seed = st.sidebar.number_input("Random seed", value=42)

if st.sidebar.button("(Re)Generate Dataset"):
    st.session_state["train_df"], st.session_state["test_df"] = generate_dataset(n_train, n_test, seed=seed)
    st.session_state["vectorizer"] = None
    st.session_state["model"] = None
    st.session_state["history"] = None
    st.session_state["metrics"] = None
    st.session_state["conf_matrix"] = None
    st.session_state["trained"] = False
    st.success("Dataset regenerated.")

# ---------- Pages ----------
if page == "Home":
    c1, c2 = st.columns([3,1])
    with c1:
        st.markdown("### Project Overview")
        st.markdown(
            "- Synthetic dataset (contains vs doesn't contain Python keywords)\n"
            "- TF-IDF vectorization + small Keras MLP\n"
            "- Click **Start Training** on the Training Results page to train and reveal animated metrics & graphs\n"
            "- Live Prediction shows per-sentence TP/TN/FP/FN when you provide the true label."
        )
        st.markdown("**Keywords used:** " + ", ".join(KEYWORDS))
    with c2:
        # quick stat cards (animated when trained)
        st.markdown('<div class="metric-grid">', unsafe_allow_html=True)
        st.markdown(f'<div class="metric-card" style="opacity:1"><div class="small-muted">Training samples</div><div style="font-weight:700;font-size:20px">{n_train}</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="metric-card" style="opacity:1"><div class="small-muted">Test samples</div><div style="font-weight:700;font-size:20px">{n_test}</div></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

elif page == "Dataset":
    st.header("Dataset")
    st.markdown("View synthetic training and test examples. Copy any sentence to test in Live Prediction.")
    st.subheader("Training examples (first 200 rows)")
    st.dataframe(st.session_state["train_df"].head(200))
    st.subheader("Test examples (first 200 rows)")
    st.dataframe(st.session_state["test_df"].head(200))

elif page == "Training Results":
    st.header("Training Results — click Start Training")
    left, right = st.columns([2,1])
    with left:
        if st.button("Start Training"):
            train_df = st.session_state["train_df"]
            test_df = st.session_state["test_df"]

            # Vectorize text
            vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=3000)
            X_train = vectorizer.fit_transform(train_df["text"]).toarray()
            X_test = vectorizer.transform(test_df["text"]).toarray()
            y_train = np.array(train_df["label"])
            y_test = np.array(test_df["label"])
            st.session_state["vectorizer"] = vectorizer

            # Build & train model
            model = build_model(X_train.shape[1])
            cb = StreamlitCallback()
            st.info("Training model in your environment — please wait...")
            history = model.fit(X_train, y_train, epochs=epochs, batch_size=32, validation_data=(X_test, y_test), callbacks=[cb], verbose=0)
            st.success("Training finished.")
            st.session_state["model"] = model
            st.session_state["history"] = cb.history
            st.session_state["trained"] = True

            # Evaluate
            y_pred_proba = model.predict(X_test).ravel()
            y_pred = (y_pred_proba >= 0.5).astype(int)
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            cm = confusion_matrix(y_test, y_pred)

            st.session_state["metrics"] = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
            st.session_state["conf_matrix"] = cm

            # Prepare animated content as base64 images so we can show them wrapped in animated divs
            # 1) Training curves (loss & accuracy)
            hist = st.session_state["history"]
            epochs_range = range(1, len(hist["loss"]) + 1)
            fig, axes = plt.subplots(1,2, figsize=(10,4))
            axes[0].plot(epochs_range, hist["loss"], label="Training Loss"); axes[0].plot(epochs_range, hist["val_loss"], label="Validation Loss"); axes[0].set_title("Loss"); axes[0].legend()
            axes[1].plot(epochs_range, hist["accuracy"], label="Training Acc"); axes[1].plot(epochs_range, hist["val_accuracy"], label="Validation Acc"); axes[1].set_title("Accuracy"); axes[1].legend()
            training_curves_b64 = fig_to_base64_img(fig)

            # 2) Confusion matrix image
            fig2, ax2 = plt.subplots(figsize=(4,3))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax2)
            ax2.set_xlabel("Predicted"); ax2.set_ylabel("Actual"); ax2.set_xticklabels(["No","Yes"]); ax2.set_yticklabels(["No","Yes"])
            conf_matrix_b64 = fig_to_base64_img(fig2)

            # 3) Metrics HTML cards (animated)
            metrics_html = f"""
            <div class="metric-grid" style="margin-top:8px;">
              <div class="metric-card animate" data-delay="0">
                <div class="small-muted">Accuracy</div>
                <div style="font-weight:800;font-size:18px">{st.session_state['metrics']['accuracy']*100:.2f}%</div>
              </div>
              <div class="metric-card animate" data-delay="1">
                <div class="small-muted">Precision</div>
                <div style="font-weight:800;font-size:18px">{st.session_state['metrics']['precision']*100:.2f}%</div>
              </div>
              <div class="metric-card animate" data-delay="2">
                <div class="small-muted">Recall</div>
                <div style="font-weight:800;font-size:18px">{st.session_state['metrics']['recall']*100:.2f}%</div>
              </div>
              <div class="metric-card animate" data-delay="3">
                <div class="small-muted">F1 Score</div>
                <div style="font-weight:800;font-size:18px">{st.session_state['metrics']['f1']*100:.2f}%</div>
              </div>
            </div>
            """
            # Store the b64 strings in session for display below
            st.session_state["training_curves_b64"] = training_curves_b64
            st.session_state["conf_matrix_b64"] = conf_matrix_b64
            st.session_state["metrics_html"] = metrics_html

    # After training (or if already trained) show animated elements
    if st.session_state.get("trained"):
        st.markdown("<hr/>", unsafe_allow_html=True)
        st.markdown("### Metrics", unsafe_allow_html=True)
        # metrics HTML (animated)
        st.markdown(st.session_state["metrics_html"], unsafe_allow_html=True)

        # Animated training curves and confusion matrix in two columns
        col_a, col_b = st.columns([2,1])
        with col_a:
            # Training curves wrapped in animated div
            training_img = st.session_state.get("training_curves_b64")
            if training_img:
                html = f'<div class="anim-block animate" data-delay="1" style="padding:10px;background:var(--card);border-radius:12px;box-shadow:0 8px 18px rgba(2,6,23,0.06)"><h4 style="margin:0 0 8px 0">Training & Validation Curves</h4><img src="{training_img}" style="width:100%;border-radius:8px"/></div>'
                st.markdown(html, unsafe_allow_html=True)
        with col_b:
            # Confusion matrix wrapped in animated div
            cm_img = st.session_state.get("conf_matrix_b64")
            if cm_img:
                html2 = f'<div class="anim-block animate" data-delay="2" style="padding:10px;background:var(--card);border-radius:12px;box-shadow:0 8px 18px rgba(2,6,23,0.06)"><h4 style="margin:0 0 8px 0">Confusion Matrix (Test set)</h4><img src="{cm_img}" style="width:100%;border-radius:6px"/></div>'
                st.markdown(html2, unsafe_allow_html=True)

        st.markdown("<br/>", unsafe_allow_html=True)
        # Download buttons for vectorizer & model
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Download TF-IDF Vectorizer (pickle)"):
                vect = st.session_state["vectorizer"]
                bytes_vect = pickle.dumps(vect)
                st.download_button("Click to download vectorizer", data=bytes_vect, file_name="tfidf_vectorizer.pkl", mime="application/octet-stream")
        with col2:
            if st.button("Download Keras Model (.h5)"):
                # save to temp file
                tmp = tempfile.NamedTemporaryFile(suffix=".h5", delete=False)
                tmp.close()
                st.session_state["model"].save(tmp.name, include_optimizer=False, save_format="h5")
                with open(tmp.name, "rb") as f:
                    model_bytes = f.read()
                os.remove(tmp.name)
                st.download_button("Click to download model", data=model_bytes, file_name="keyword_model.h5", mime="application/octet-stream")

    else:
        st.info("Model not trained yet. Click Start Training to run training and reveal animated metrics & charts.")

elif page == "Live Prediction":
    st.header("Live Prediction")
    st.markdown("Type a sentence and press Predict. Optionally choose the true label to see if this sample is TP/TN/FP/FN. You can also add labeled samples to an accumulated confusion matrix.")

    text_input = st.text_area("Enter text to classify", value="Python and Django", height=140)
    true_label_choice = st.radio("True label (for per-sentence confusion):", ["Unknown", "Doesn't contain Python (0)", "Contains Python (1)"])

    if st.button("Predict"):
        if st.session_state.get("vectorizer") is None or st.session_state.get("model") is None:
            st.warning("Model not trained yet. Go to Training Results and click Start Training.")
        else:
            vec = st.session_state["vectorizer"].transform([text_input]).toarray()
            proba = st.session_state["model"].predict(vec).ravel()[0]
            pred = int(proba >= 0.5)
            label_text = "Contains Python" if pred == 1 else "Doesn't contain Python"
            conf_pct = (proba*100) if pred==1 else ((1-proba)*100)

            box_col = "#e6ffed" if pred==1 else "#fff1f0"
            st.markdown(f'<div class="result-card" style="background:{box_col}"><h4 style="margin:0">{label_text}</h4><div style="opacity:0.9">Confidence: {conf_pct:.2f}%</div></div>', unsafe_allow_html=True)

            if true_label_choice != "Unknown":
                true_val = 1 if true_label_choice.endswith("(1)") else 0
                if true_val == 1 and pred == 1:
                    cell = "True Positive (TP)"
                elif true_val == 0 and pred == 0:
                    cell = "True Negative (TN)"
                elif true_val == 0 and pred == 1:
                    cell = "False Positive (FP)"
                else:
                    cell = "False Negative (FN)"
                st.info(f"This sentence is classified as **{cell}** given the true label you selected.")

                # small single-sample confusion matrix display
                cm_small = np.zeros((2,2), dtype=int)
                cm_small[true_val, pred] = 1
                fig3, ax3 = plt.subplots(figsize=(3,2.4))
                sns.heatmap(cm_small, annot=True, fmt="d", cmap="Greens", cbar=False, ax=ax3)
                ax3.set_xlabel("Predicted"); ax3.set_ylabel("Actual")
                ax3.set_xticklabels(["No","Yes"]); ax3.set_yticklabels(["No","Yes"])
                st.pyplot(fig3)

                # Add to accumulated confusion matrix
                if st.button("Add this labeled sample to accumulated confusion matrix"):
                    st.session_state["acc_cm"][true_val, pred] += 1
                    st.success("Added to accumulated confusion matrix!")

    # Show accumulated confusion matrix if exists
    if st.session_state["acc_cm"].sum() > 0:
        st.markdown("### Accumulated confusion matrix (from labeled samples you added)")
        fig4, ax4 = plt.subplots(figsize=(4,3))
        sns.heatmap(st.session_state["acc_cm"], annot=True, fmt="d", cmap="Purples", cbar=False, ax=ax4)
        ax4.set_xlabel("Predicted"); ax4.set_ylabel("Actual")
        ax4.set_xticklabels(["No","Yes"]); ax4.set_yticklabels(["No","Yes"])
        st.pyplot(fig4)

# footer note
st.markdown("<div style='opacity:0.9;padding-top:6px'>Built with TF-IDF + Keras MLP — CSS animations trigger after training. To improve semantics, swap TF-IDF for embeddings (e.g., SentenceTransformers).</div>", unsafe_allow_html=True)
