import os
import time
import textwrap
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.datasets import make_blobs, make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import torch
import torch.nn as nn
import tensorflow as tf
import cv2
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage


# =============================================================================
# 1. NUMPY & PANDAS: Data Preparation, Cleaning & Normalization
# =============================================================================
def run_data_prep():
    np.random.seed(42)
    n = 150
    df = pd.DataFrame({
        "Feature_A": np.random.normal(50, 12, n),
        "Feature_B": np.random.normal(30, 8, n),
        "Feature_C": np.random.normal(100, 25, n),
    })
    df.loc[np.random.choice(n, 10, replace=False), "Feature_A"] = np.nan
    df.loc[0:2, "Feature_C"] = [450, 480, 500]

    missing_before = int(df.isna().sum().sum())
    df["Feature_A"] = df["Feature_A"].fillna(df["Feature_A"].median())
    q1, q3 = df["Feature_C"].quantile([0.25, 0.75])
    iqr = q3 - q1
    df["Feature_C"] = df["Feature_C"].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    norm_vals = (df.values - df.values.mean(axis=0)) / df.values.std(axis=0)
    df_clean = pd.DataFrame(norm_vals, columns=df.columns)

    assert df_clean.isna().sum().sum() == 0
    return {
        "df_clean": df_clean,
        "missing_fixed": missing_before,
        "corr": df_clean.corr().values,
        "cols": list(df_clean.columns),
    }


# =============================================================================
# 2. SCIKIT-LEARN: Traditional ML (K-Means Clustering)
# =============================================================================
def run_sklearn_clustering():
    X, _ = make_blobs(n_samples=320, centers=4, cluster_std=1.05, random_state=42)
    X_scaled = StandardScaler().fit_transform(X)

    kmeans = KMeans(n_clusters=4, n_init="auto", random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    sil_score = silhouette_score(X_scaled, labels)

    assert sil_score > 0.5
    return {
        "X": X_scaled,
        "labels": labels,
        "centers": kmeans.cluster_centers_,
        "silhouette": sil_score,
    }


# =============================================================================
# 3. PYTORCH: Deep Learning (Non-Linear Classifier with Apple Silicon MPS)
# =============================================================================
def run_pytorch_nn():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(42)

    X_np, y_np = make_moons(n_samples=300, noise=0.18, random_state=42)
    X_t = torch.tensor(X_np, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_np, dtype=torch.float32, device=device).unsqueeze(1)

    model = nn.Sequential(
        nn.Linear(2, 32),
        nn.ReLU(),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
        nn.Sigmoid(),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    loss_fn = nn.BCELoss()

    for _ in range(250):
        optimizer.zero_grad()
        loss = loss_fn(model(X_t), y_t)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        acc = ((model(X_t) > 0.5).float() == y_t).float().mean().item()
        xx, yy = np.meshgrid(
            np.linspace(X_np[:, 0].min() - 0.5, X_np[:, 0].max() + 0.5, 120),
            np.linspace(X_np[:, 1].min() - 0.5, X_np[:, 1].max() + 0.5, 120),
        )
        grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32, device=device)
        zz = model(grid).cpu().numpy().reshape(xx.shape)

    assert acc > 0.90
    return {
        "X": X_np,
        "y": y_np,
        "xx": xx,
        "yy": yy,
        "zz": zz,
        "acc": acc,
        "device": str(device).upper(),
    }


# =============================================================================
# 4. TENSORFLOW / KERAS: Deep Learning (Non-Linear Regression)
# =============================================================================
def run_tensorflow_nn():
    tf.random.set_seed(42)
    np.random.seed(42)

    X = np.linspace(-3.5, 3.5, 220).astype(np.float32)
    y_true = np.sin(X) + 0.35 * np.cos(2 * X)
    y_noisy = y_true + np.random.normal(0, 0.14, size=X.shape).astype(np.float32)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1,)),
        tf.keras.layers.Dense(48, activation="tanh"),
        tf.keras.layers.Dense(48, activation="tanh"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.02), loss="mse")
    history = model.fit(X, y_noisy, epochs=120, batch_size=32, verbose=0)
    y_pred = model.predict(X, verbose=0).flatten()

    final_loss = float(history.history["loss"][-1])
    assert final_loss < 0.05
    return {
        "X": X,
        "y_true": y_true,
        "y_noisy": y_noisy,
        "y_pred": y_pred,
        "loss": final_loss,
        "gpu_count": len(tf.config.list_physical_devices("GPU")),
    }


# =============================================================================
# 5. OPENCV: Computer Vision (Synthetic Scene + Contour & Shape Detection)
# =============================================================================
def run_opencv_vision():
    img = np.full((320, 480, 3), (28, 32, 42), dtype=np.uint8)
    cv2.circle(img, (110, 160), 55, (255, 190, 60), -1)
    cv2.rectangle(img, (215, 95), (325, 225), (110, 230, 130), -1)
    tri_pts = np.array([[405, 90], [350, 230], [455, 230]], np.int32)
    cv2.fillPoly(img, [tri_pts], (120, 130, 255))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    annotated = img.copy()
    detected_shapes = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 400:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        x, y, w, h = cv2.boundingRect(approx)

        vertices = len(approx)
        label = "Triangle" if vertices == 3 else "Rectangle" if vertices == 4 else "Circle"
        detected_shapes.append(label)

        cv2.rectangle(annotated, (x - 4, y - 4), (x + w + 4, y + h + 4), (255, 255, 255), 2)
        cv2.putText(
            annotated, label, (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA
        )

    assert len(detected_shapes) == 3
    return {
        "rgb_img": cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
        "shapes": detected_shapes,
    }


# =============================================================================
# 6. LANGCHAIN + GEMINI TOOL-CALLING AGENT: Local CSV & Text Analyzer
# =============================================================================
@tool
def analyze_csv_file(file_path: str) -> str:
    """Inspect a local CSV file on macOS and return its shape, columns, summary statistics, and sample rows."""
    expanded = os.path.expanduser(file_path)
    if not os.path.exists(expanded):
        return f"Error: CSV file not found at {expanded}"
    df = pd.read_csv(expanded)
    return (
        f"File: {expanded}\n"
        f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n"
        f"Columns: {list(df.columns)}\n"
        f"Numeric Summary:\n{df.describe().round(2).to_string()}\n"
        f"First 5 Rows:\n{df.head(5).to_string(index=False)}"
    )


@tool
def read_text_file(file_path: str, max_chars: int = 4000) -> str:
    """Read a local plain-text, Markdown, log, or code file on macOS and return its contents."""
    expanded = os.path.expanduser(file_path)
    if not os.path.exists(expanded):
        return f"Error: Text file not found at {expanded}"
    with open(expanded, "r", encoding="utf-8", errors="replace") as f:
        content = f.read(max_chars)
    return f"File: {expanded} (read {len(content)} chars)\n---\n{content}"


def prepare_sample_files():
    base_dir = os.path.expanduser("~/ai-projects")
    os.makedirs(base_dir, exist_ok=True)

    csv_path = os.path.join(base_dir, "sample_sales.csv")
    if not os.path.exists(csv_path):
        pd.DataFrame({
            "Region": ["East", "West", "Midwest", "South", "East", "West"],
            "Product": ["Model_A", "Model_B", "Model_A", "Model_C", "Model_C", "Model_A"],
            "Units_Sold": [140, 95, 110, 210, 175, 130],
            "Revenue_USD": [28000, 23750, 22000, 63000, 52500, 26000],
        }).to_csv(csv_path, index=False)

    txt_path = os.path.join(base_dir, "project_notes.txt")
    if not os.path.exists(txt_path):
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(
                "Q4 Architecture Memo:\n"
                "- Primary inference runs locally on Apple Silicon MPS.\n"
                "- Priority bottleneck: East region Model_A inventory restock lead time is 14 days.\n"
                "- Action item: Shift 15% buffer stock to South and East hubs before January.\n"
            )
    return csv_path, txt_path


def run_langchain_agent(custom_prompt: str | None = None):
    csv_path, txt_path = prepare_sample_files()
    tools = [analyze_csv_file, read_text_file]
    tool_map = {t.name: t for t in tools}

    query = custom_prompt or (
        f"Analyze '{csv_path}' and read '{txt_path}'. "
        "Which region generated the highest revenue, and how does that align with the Q4 memo's action item?"
    )

    if os.environ.get("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2)
        llm_with_tools = llm.bind_tools(tools)

        messages = [
            SystemMessage(content="You are a concise data & document analyst on macOS. Use your file tools to inspect local files before answering in 2-3 clear sentences."),
            HumanMessage(content=query),
        ]

        called_tools = []
        # Agent tool-execution loop (handles single or multi-file tool calls)
        for _ in range(4):
            ai_msg = llm_with_tools.invoke(messages)
            messages.append(ai_msg)
            if not ai_msg.tool_calls:
                break
            for tc in ai_msg.tool_calls:
                tool_name = tc["name"]
                called_tools.append(tool_name)
                tool_output = tool_map[tool_name].invoke(tc["args"])
                messages.append(ToolMessage(content=str(tool_output), tool_call_id=tc["id"]))

        # Extract clean text across string or structured content blocks
        if isinstance(ai_msg.content, list):
            response = " ".join(
                blk.get("text", "") for blk in ai_msg.content if isinstance(blk, dict)
            ).strip()
        else:
            response = str(ai_msg.content).strip()

        step_4_label = f"4. Gemini 3.5 Flash-Lite ({', '.join(dict.fromkeys(called_tools)) or 'no-tool'})"
    else:
        # Offline fallback if GOOGLE_API_KEY is not exported
        csv_summary = analyze_csv_file.invoke({"file_path": csv_path})
        top_line = [l for l in csv_summary.splitlines() if "South" in l][0]
        response = f"[Offline Mode] Parsed CSV locally -> {top_line.strip()} (Export GOOGLE_API_KEY for live Gemini synthesis)."
        step_4_label = "4. Offline Tool Fallback"

    assert len(response) > 10
    return {
        "query": query,
        "response": response,
        "steps": [
            "1. User File Query",
            "2. bind_tools(CSV, TXT)",
            "3. Tool Execution on Mac",
            step_4_label,
            "5. Final Grounded Answer",
        ],
    }


# =============================================================================
# VISUALIZATION: 6-Panel Dark-Mode Dashboard
# =============================================================================
def render_dashboard(prep, sk, pt, tf_res, cv_res, lc):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5), facecolor="#0f1117")
    fig.suptitle(
        "Python AI & Machine Learning Stack Showcase (macOS Apple Silicon)",
        fontsize=18, fontweight="bold", color="#f0f4f8", y=0.97
    )

    for ax in axes.flat:
        ax.set_facecolor("#161b22")
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    ax = axes[0, 0]
    ax.imshow(prep["corr"], cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(prep["cols"])))
    ax.set_yticks(range(len(prep["cols"])))
    ax.set_xticklabels(prep["cols"], fontsize=9)
    ax.set_yticklabels(prep["cols"], fontsize=9)
    for i in range(len(prep["cols"])):
        for j in range(len(prep["cols"])):
            ax.text(j, i, f"{prep['corr'][i, j]:.2f}", ha="center", va="center", color="white", fontweight="bold")
    ax.set_title(f"1. NumPy & pandas: Cleaned Data\n({prep['missing_fixed']} NaNs fixed + Outliers clipped)", fontsize=11, pad=10, color="#58a6ff")

    ax = axes[0, 1]
    ax.scatter(sk["X"][:, 0], sk["X"][:, 1], c=sk["labels"], cmap="viridis", s=28, alpha=0.85, edgecolors="none")
    ax.scatter(sk["centers"][:, 0], sk["centers"][:, 1], c="#ff5555", marker="X", s=160, edgecolors="white", linewidth=1.2, label="Centroids")
    ax.legend(loc="upper right", frameon=True, facecolor="#21262d", edgecolor="#30363d", fontsize=8)
    ax.set_title(f"2. scikit-learn: K-Means Clustering\n(Silhouette Score: {sk['silhouette']:.3f})", fontsize=11, pad=10, color="#3fb950")
    ax.grid(alpha=0.15)

    ax = axes[0, 2]
    ax.contourf(pt["xx"], pt["yy"], pt["zz"], levels=25, cmap="RdBu", alpha=0.55)
    ax.scatter(pt["X"][:, 0], pt["X"][:, 1], c=pt["y"], cmap="RdBu", s=22, edgecolors="white", linewidth=0.4)
    ax.set_title(f"3. PyTorch MLP ({pt['device']} Backend)\n(Non-Linear Accuracy: {pt['acc']*100:.1f}%)", fontsize=11, pad=10, color="#f78166")
    ax.grid(alpha=0.15)

    ax = axes[1, 0]
    ax.scatter(tf_res["X"], tf_res["y_noisy"], color="#8b949e", s=14, alpha=0.55, label="Noisy Data")
    ax.plot(tf_res["X"], tf_res["y_true"], color="#58a6ff", linestyle="--", linewidth=1.6, label="True Function")
    ax.plot(tf_res["X"], tf_res["y_pred"], color="#d2a8ff", linewidth=2.5, label="Keras NN Fit")
    ax.legend(loc="upper right", frameon=True, facecolor="#21262d", edgecolor="#30363d", fontsize=8)
    ax.set_title(f"4. TensorFlow / Keras Regression\n(Final MSE Loss: {tf_res['loss']:.4f} | GPUs: {tf_res['gpu_count']})", fontsize=11, pad=10, color="#d2a8ff")
    ax.grid(alpha=0.15)

    ax = axes[1, 1]
    ax.imshow(cv_res["rgb_img"])
    ax.axis("off")
    ax.set_title(f"5. OpenCV: Contour & Shape Detection\n(Detected: {', '.join(cv_res['shapes'])})", fontsize=11, pad=10, color="#e3b341")

    ax = axes[1, 2]
    ax.axis("off")
    ax.set_title("6. LangChain + Gemini File Agent\n(Reads & Analyzes Local CSV / TXT)", fontsize=11, pad=10, color="#79c0ff")

    y_pos = 0.86
    for idx, step in enumerate(lc["steps"]):
        box = patches.FancyBboxPatch(
            (0.08, y_pos - 0.055), 0.84, 0.09,
            boxstyle="round,pad=0.02", facecolor="#21262d", edgecolor="#58a6ff", linewidth=1.2
        )
        ax.add_patch(box)
        ax.text(0.50, y_pos - 0.01, step, ha="center", va="center", fontsize=9, color="#f0f4f8", fontweight="bold")
        if idx < len(lc["steps"]) - 1:
            ax.annotate("", xy=(0.50, y_pos - 0.07), xytext=(0.50, y_pos - 0.115),
                        arrowprops=dict(arrowstyle="<-", color="#8b949e", lw=1.5))
        y_pos -= 0.135

    wrapped_resp = textwrap.fill(lc["response"][:185], width=54)
    ax.text(0.50, 0.08, f"Agent Output:\n{wrapped_resp}", ha="center", va="center",
            fontsize=8.0, color="#3fb950", family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#0d1117", edgecolor="#3fb950", lw=1))

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    out_file = os.path.expanduser("~/ai-projects/ai_ml_dashboard.png")
    plt.savefig(out_file, dpi=180, facecolor=fig.get_facecolor())
    print(f"\n[SUCCESS] Saved high-resolution dashboard to: {out_file}")
    plt.show()


if __name__ == "__main__":
    print("=" * 64)
    print("  RUNNING FULL PYTHON AI/ML STACK VERIFICATION")
    print("=" * 64)
    t0 = time.time()

    prep = run_data_prep()
    print(f"[PASS] NumPy & pandas   | Fixed {prep['missing_fixed']} NaNs, normalized 3 features.")

    sk = run_sklearn_clustering()
    print(f"[PASS] scikit-learn     | K-Means 4 clusters | Silhouette = {sk['silhouette']:.3f}")

    pt = run_pytorch_nn()
    print(f"[PASS] PyTorch          | Device: {pt['device']:<3} | Moons Accuracy = {pt['acc']*100:.1f}%")

    tf_res = run_tensorflow_nn()
    print(f"[PASS] TensorFlow/Keras | GPUs: {tf_res['gpu_count']}   | Final MSE Loss = {tf_res['loss']:.4f}")

    cv_res = run_opencv_vision()
    print(f"[PASS] OpenCV           | Detected {len(cv_res['shapes'])} shapes: {cv_res['shapes']}")

    lc = run_langchain_agent()
    print(f"[PASS] LangChain Agent  | Tools executed cleanly.")
    print(f"       -> {lc['response']}")

    print("-" * 64)
    print(f"All 7 libraries verified in {time.time() - t0:.2f}s. Rendering dashboard...")
    render_dashboard(prep, sk, pt, tf_res, cv_res, lc)
