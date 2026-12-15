import io
import os
import re
import csv
import json
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform
from scipy.spatial import ConvexHull
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list, dendrogram
from advanced_suite import SAMPLE_SCENARIOS, render_advanced_suite

st.set_page_config(
    page_title="General-Purpose Neural Matrix & 3D Clustering Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Scientific Dark Glassmorphism Styling & Full-Width Container Expansion
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"], .main {
        background: radial-gradient(circle at 82% 12%, #172554 0%, #0b1120 48%, #050811 100%) !important;
        color: #f1f5f9 !important;
    }
    .block-container {
        max-width: 98% !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        padding-top: 1.2rem !important;
    }
    [data-testid="stHeader"] {
        background: rgba(5, 8, 17, 0.45) !important;
        backdrop-filter: blur(10px);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.96) 0%, rgba(9, 13, 24, 0.98) 100%) !important;
        border-right: 1px solid rgba(56, 189, 248, 0.25) !important;
    }
    .hero-banner {
        background: linear-gradient(120deg, rgba(15, 23, 42, 0.90) 0%, rgba(30, 58, 138, 0.48) 55%, rgba(15, 23, 42, 0.94) 100%);
        border: 1px solid rgba(56, 189, 248, 0.42);
        border-radius: 16px;
        padding: 1.15rem 1.55rem;
        margin-bottom: 1.0rem;
        box-shadow: 0 12px 35px rgba(2, 132, 199, 0.18), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }
    .hero-title {
        font-size: 1.7rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #ffffff 0%, #38bdf8 50%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-sub {
        color: #cbd5e1;
        font-size: 0.92rem;
        margin-top: 0.25rem;
        margin-bottom: 0;
    }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.9) 0%, rgba(30, 41, 59, 0.65) 100%) !important;
        border: 1px solid rgba(56, 189, 248, 0.28) !important;
        border-radius: 14px !important;
        padding: 0.8rem 1rem !important;
    }
    [data-testid="stMetricValue"] {
        color: #38bdf8 !important;
        font-weight: 800 !important;
    }
    .story-card {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(30, 41, 59, 0.78) 100%);
        border-left: 4px solid #38bdf8;
        border-top: 1px solid rgba(56, 189, 248, 0.28);
        border-right: 1px solid rgba(56, 189, 248, 0.28);
        border-bottom: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        line-height: 1.65;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Paths, Slugification & Automatic Session History Logging
# -----------------------------------------------------------------------------
PROJECTS_DIR = os.path.expanduser("~/ai-projects")
LOGS_DIR = os.path.join(PROJECTS_DIR, "logs")
os.makedirs(LOGS_DIR, exist_ok=True)

NORM_OPTIONS = [
    "[-1, 1] Symmetric Max-Abs (Preserves Inhibition)",
    "[0, 1] Min-Max Scaling",
]
ACTIVATION_OPTIONS = [
    "Bipolar Tanh [-1, 1]",
    "Unipolar Sigmoid [0, 1]",
    "Linear Weighted Sum",
    "Smooth ReLU (Softplus)",
]
INPUT_DOMAIN_OPTIONS = [
    "[-1.0, +1.0] Bipolar Stimulus",
    "[0.0, 1.0] Unipolar Level",
]
VOICE_PERSONA_OPTIONS = [
    "Auto-Best (Warm Executive Advisor)",
    "Ava / Allison (Warm US Female)",
    "Samantha / Victoria (Clear US Female)",
    "Daniel / Arthur (Refined UK Male)",
    "Serena / Kate (Crisp UK Female)",
    "Karen / Moira (Warm Commonwealth)",
    "Alex / Tom (Calm US Male)",
]


def slugify(text: str, fallback: str = "matrix_model") -> str:
    base = re.sub(r"\.[^.]+$", "", str(text or "").strip())
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", base).strip("_").lower()
    return slug or fallback


def get_log_paths(model_slug: str) -> tuple[str, str]:
    os.makedirs(LOGS_DIR, exist_ok=True)
    jsonl_path = os.path.join(LOGS_DIR, f"{model_slug}_session_log.jsonl")
    md_path = os.path.join(LOGS_DIR, f"{model_slug}_executive_report.md")
    return jsonl_path, md_path


def append_experiment_log(
    model_slug: str,
    event_type: str,
    summary: str,
    inputs_dict: dict[str, float] | None = None,
    outputs_dict: dict[str, float] | None = None,
    narrative_text: str | None = None,
    extra: dict | None = None,
):
    jsonl_path, md_path = get_log_paths(model_slug)
    ts = datetime.now().isoformat(timespec="seconds")
    entry = {
        "timestamp": ts,
        "model_slug": model_slug,
        "event_type": event_type,
        "summary": summary,
        "inputs": inputs_dict or {},
        "outputs": outputs_dict or {},
        "narrative_text": narrative_text or "",
        "extra": extra or {},
    }
    with open(jsonl_path, "a", encoding="utf-8") as jf:
        jf.write(json.dumps(entry, ensure_ascii=False) + "\n")

    is_new_md = not os.path.exists(md_path)
    with open(md_path, "a", encoding="utf-8") as mf:
        if is_new_md:
            mf.write(f"# Executive Decision & Experiment Log — `{model_slug}`\n\n")
        mf.write(f"## [{ts}] {event_type}: {summary}\n\n")
        if inputs_dict:
            in_str = ", ".join(f"`{k}`={v:+.3f}" for k, v in inputs_dict.items())
            mf.write(f"- **Inputs:** {in_str}\n")
        if outputs_dict:
            out_str = ", ".join(f"`{k}`={v:+.3f}" for k, v in outputs_dict.items())
            mf.write(f"- **Outputs:** {out_str}\n")
        if narrative_text:
            mf.write(f"\n{narrative_text.strip()}\n")
        mf.write("\n---\n\n")


def load_experiment_logs(model_slug: str) -> list[dict]:
    jsonl_path, _ = get_log_paths(model_slug)
    if not os.path.exists(jsonl_path):
        return []
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


# -----------------------------------------------------------------------------
# Structured CSV Parser & Serializer (Ragged / Delimiter-Safe)
# -----------------------------------------------------------------------------
def parse_structured_matrix_csv(raw_bytes: bytes):
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1")

    sample = "\n".join(text.splitlines()[:10])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        delim = dialect.delimiter
    except csv.Error:
        delim = ","

    rows_list = list(csv.reader(io.StringIO(text), delimiter=delim))

    while rows_list and all(not cell.strip() for cell in rows_list[0]):
        rows_list.pop(0)
    while rows_list and all(not cell.strip() for cell in rows_list[-1]):
        rows_list.pop()
    while rows_list and all((len(r) == 0 or not r[0].strip()) for r in rows_list):
        rows_list = [r[1:] if len(r) > 1 else [] for r in rows_list]

    if len(rows_list) < 4:
        raise ValueError("CSV must have at least 4 non-empty rows matching the structured matrix format.")

    max_width = max(len(r) for r in rows_list)
    padded = [r + [""] * (max_width - len(r)) for r in rows_list]
    df_raw = pd.DataFrame(padded, dtype=str)

    dim_row_idx = None
    for candidate_r in range(min(5, len(rows_list) - 2)):
        c0 = df_raw.iat[candidate_r, 0].strip()
        c1 = df_raw.iat[candidate_r, 1].strip() if max_width > 1 else ""
        try:
            r_val = int(float(c0))
            c_val = int(float(c1))
            if r_val > 0 and c_val > 0:
                dim_row_idx = candidate_r
                n_rows, n_cols = r_val, c_val
                break
        except ValueError:
            continue

    if dim_row_idx is None:
        preview = [r[:4] for r in rows_list[:4]]
        raise ValueError(f"Could not find (n_rows, n_cols) integers in top rows. Found: {preview}")

    header_tag = df_raw.iat[0, 0].strip() if dim_row_idx > 0 and df_raw.iat[0, 0].strip() else "MATRIX"
    meta_c3 = df_raw.iat[dim_row_idx, 2].strip() if max_width > 2 and df_raw.iat[dim_row_idx, 2].strip() else "1"
    meta_c4 = df_raw.iat[dim_row_idx, 3].strip() if max_width > 3 and df_raw.iat[dim_row_idx, 3].strip() else "1"

    col_header_idx = dim_row_idx + 1
    data_start_idx = dim_row_idx + 2

    if df_raw.shape[0] < data_start_idx + n_rows:
        raise ValueError(f"CSV has {df_raw.shape[0]} rows, but cell (2,1) specifies {n_rows} data rows starting at row {data_start_idx + 1}.")
    if df_raw.shape[1] < 1 + n_cols:
        raise ValueError(f"CSV has {df_raw.shape[1]} columns, but cell (2,2) specifies {n_cols} data columns starting at col 2.")

    col_labels = [
        df_raw.iat[col_header_idx, 1 + c].strip() or f"Outcome_{c+1}"
        for c in range(n_cols)
    ]
    row_labels = [
        df_raw.iat[data_start_idx + r, 0].strip() or f"Factor_{r+1}"
        for r in range(n_rows)
    ]

    weight_block = (
        df_raw.iloc[data_start_idx : data_start_idx + n_rows, 1 : 1 + n_cols]
        .apply(lambda s: pd.to_numeric(s.str.strip(), errors="coerce"))
        .fillna(0.0)
    )
    W = weight_block.to_numpy(dtype=float)

    return header_tag, n_rows, n_cols, row_labels, col_labels, W, (meta_c3, meta_c4)


def serialize_structured_matrix_csv(
    header_tag: str,
    row_labels: list[str],
    col_labels: list[str],
    W: np.ndarray,
    meta_tail: tuple[str, str] = ("1", "1"),
) -> str:
    n_rows, n_cols = W.shape
    total_cols = max(1 + n_cols, 4)

    grid = [["" for _ in range(total_cols)] for _ in range(3 + n_rows)]
    grid[0][0] = header_tag
    grid[1][0] = str(n_rows)
    grid[1][1] = str(n_cols)
    grid[1][2] = meta_tail[0]
    grid[1][3] = meta_tail[1]

    for c_idx, c_lbl in enumerate(col_labels):
        grid[2][1 + c_idx] = c_lbl

    for r_idx, r_lbl in enumerate(row_labels):
        grid[3 + r_idx][0] = r_lbl
        for c_idx in range(n_cols):
            val = float(W[r_idx, c_idx])
            grid[3 + r_idx][1 + c_idx] = str(int(round(val))) if abs(val - round(val)) < 1e-9 else f"{val:.6g}"

    buf = io.StringIO()
    pd.DataFrame(grid).to_csv(buf, header=False, index=False)
    return buf.getvalue()


def build_generic_template_csv(n_rows: int = 6, n_cols: int = 4, tag: str = "CAUSAL_MODEL") -> str:
    col_names = [f"Outcome_{c+1}" for c in range(n_cols)]
    row_names = [f"Factor_{r+1}" for r in range(n_rows)]
    rng = np.random.default_rng(7)
    W_demo = rng.integers(-5, 6, size=(n_rows, n_cols)).astype(float)
    return serialize_structured_matrix_csv(tag, row_names, col_names, W_demo, ("1", "1"))


def discover_local_csvs() -> list[str]:
    if not os.path.isdir(PROJECTS_DIR):
        return []
    found = []
    for fname in sorted(os.listdir(PROJECTS_DIR)):
        if fname.lower().endswith(".csv") and not fname.startswith("."):
            fpath = os.path.join(PROJECTS_DIR, fname)
            try:
                with open(fpath, "rb") as f:
                    parse_structured_matrix_csv(f.read())
                found.append(fname)
            except Exception:
                continue
    return found


def normalize_weights(W: np.ndarray, mode: str) -> np.ndarray:
    if mode.startswith("[-1, 1]"):
        max_abs = float(np.max(np.abs(W)))
        return W / max_abs if max_abs > 1e-12 else np.zeros_like(W)
    else:
        w_min = float(np.min(W))
        w_max = float(np.max(W))
        span = w_max - w_min
        return (W - w_min) / span if span > 1e-12 else np.zeros_like(W)


def forward_neural_pass(
    x_vec: np.ndarray,
    W_norm: np.ndarray,
    activation: str,
    gain: float = 1.5,
) -> np.ndarray:
    scale = max(1.0, np.sqrt(len(x_vec)))
    z = gain * (x_vec @ W_norm) / scale

    if activation == "Bipolar Tanh [-1, 1]":
        return np.tanh(z)
    elif activation == "Unipolar Sigmoid [0, 1]":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    elif activation == "Smooth ReLU (Softplus)":
        return np.log1p(np.exp(np.clip(z, -30.0, 30.0)))
    else:
        return z


# -----------------------------------------------------------------------------
# Clustering, 3D Latent Projection & Dendrogram Engine
# -----------------------------------------------------------------------------
def compute_matrix_clustering(
    vectors: np.ndarray,
    labels: list[str],
    metric_name: str,
    radius_threshold: float,
    outlier_z: float = 1.5,
):
    n = len(labels)
    X = np.array(vectors, dtype=float)
    norms = np.linalg.norm(X, axis=1)

    if n == 1:
        return {
            "cluster_ids": np.array([1]),
            "leaf_order": [0],
            "linkage_matrix": None,
            "coords_3d": np.zeros((1, 3)),
            "sim_matrix": np.ones((1, 1)),
            "dist_matrix": np.zeros((1, 1)),
            "is_outlier": np.array([False]),
            "outlier_reason": ["Single item"],
            "magnitudes": norms,
        }

    if metric_name.startswith("Cosine"):
        safe_norms = np.where(norms > 1e-9, norms, 1.0)
        X_unit = X / safe_norms[:, None]
        sim_mat = X_unit @ X_unit.T
        np.fill_diagonal(sim_mat, 1.0)
        sim_mat = np.clip(sim_mat, -1.0, 1.0)
        dist_mat = (1.0 - sim_mat) / 2.0
    elif metric_name.startswith("Pearson"):
        centered = X - np.mean(X, axis=1, keepdims=True)
        c_norms = np.linalg.norm(centered, axis=1)
        safe_cn = np.where(c_norms > 1e-9, c_norms, 1.0)
        C_unit = centered / safe_cn[:, None]
        sim_mat = C_unit @ C_unit.T
        np.fill_diagonal(sim_mat, 1.0)
        sim_mat = np.clip(sim_mat, -1.0, 1.0)
        dist_mat = (1.0 - sim_mat) / 2.0
    else:
        raw_d = squareform(pdist(X, metric="euclidean"))
        max_d = float(np.max(raw_d)) if np.max(raw_d) > 1e-9 else 1.0
        dist_mat = raw_d / max_d
        sim_mat = 1.0 - dist_mat

    np.fill_diagonal(dist_mat, 0.0)
    condensed_d = squareform(dist_mat, checks=False)

    Z_link = linkage(condensed_d, method="average")
    cluster_ids = fcluster(Z_link, t=float(radius_threshold), criterion="distance")
    leaf_order = list(leaves_list(Z_link))

    # 3D SVD / PCA coordinates normalized to [-1, 1]
    X_centered = X - np.mean(X, axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(X_centered, full_matrices=False)
    coords_3d = np.zeros((n, 3), dtype=float)
    for k in range(min(3, U.shape[1])):
        coords_3d[:, k] = U[:, k] * S[k]
    max_span = float(np.max(np.abs(coords_3d))) if np.max(np.abs(coords_3d)) > 1e-9 else 1.0
    coords_3d = coords_3d / max_span

    k_nn = min(3, n - 1)
    nn_dists = np.zeros(n, dtype=float)
    for i in range(n):
        others = np.sort(np.delete(dist_mat[i], i))
        nn_dists[i] = float(np.mean(others[:k_nn]))

    mean_nn = float(np.mean(nn_dists))
    std_nn = float(np.std(nn_dists)) if np.std(nn_dists) > 1e-9 else 1.0
    z_scores = (nn_dists - mean_nn) / std_nn

    is_outlier = np.zeros(n, dtype=bool)
    reasons = []
    for i in range(n):
        if norms[i] <= 1e-9:
            is_outlier[i] = True
            reasons.append("Zero-Impact / Inactive Vector")
        elif z_scores[i] >= outlier_z or (np.sum(cluster_ids == cluster_ids[i]) == 1 and n >= 5):
            is_outlier[i] = True
            reasons.append(f"Isolated Singleton / High Distance (z={z_scores[i]:+.2f})")
        else:
            reasons.append("Clustered Member")

    return {
        "cluster_ids": cluster_ids,
        "leaf_order": leaf_order,
        "linkage_matrix": Z_link,
        "coords_3d": coords_3d,
        "sim_matrix": sim_mat,
        "dist_matrix": dist_mat,
        "nn_dists": nn_dists,
        "z_scores": z_scores,
        "is_outlier": is_outlier,
        "outlier_reason": reasons,
        "magnitudes": norms,
    }


def build_plotly_dendrogram(
    Z_link,
    labels: list[str],
    cluster_ids: np.ndarray,
    radius_threshold: float,
    title_str: str,
    chart_height: int = 440,
) -> go.Figure:
    """Build an interactive dark-theme Plotly hierarchical dendrogram with a cut-radius threshold line."""
    fig = go.Figure()
    if Z_link is None or len(labels) < 2:
        fig.update_layout(title=title_str, template="plotly_dark", height=chart_height)
        return fig

    ddata = dendrogram(Z_link, labels=labels, no_plot=True)
    icoord = ddata["icoord"]
    dcoord = ddata["dcoord"]
    ivl = ddata["ivl"]
    leaves = ddata["leaves"]

    for xs, ys in zip(icoord, dcoord):
        above_cut = max(ys) > radius_threshold
        line_col = "rgba(244, 63, 94, 0.72)" if above_cut else "#38bdf8"
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(color=line_col, width=2.4),
                hoverinfo="y",
                showlegend=False,
            )
        )

    # Leaf markers colored by assigned cluster
    CLUSTER_PALETTE = [
        "#38bdf8", "#a855f7", "#34d399", "#f59e0b",
        "#f43f5e", "#22d3ee", "#fb923c", "#818cf8",
        "#e879f9", "#2dd4bf", "#facc15", "#60a5fa",
    ]
    leaf_x = [5.0 + 10.0 * i for i in range(len(ivl))]
    leaf_cids = [int(cluster_ids[idx]) for idx in leaves]

    fig.add_trace(
        go.Scatter(
            x=leaf_x,
            y=[0.0] * len(ivl),
            mode="markers",
            marker=dict(
                size=11,
                color=[CLUSTER_PALETTE[(cid - 1) % len(CLUSTER_PALETTE)] for cid in leaf_cids],
                line=dict(color="white", width=1.2),
            ),
            text=[f"{lbl} (Cluster #{cid})" for lbl, cid in zip(ivl, leaf_cids)],
            hoverinfo="text",
            name="Cluster Assignment",
        )
    )

    fig.add_hline(
        y=radius_threshold,
        line_dash="dash",
        line_color="#facc15",
        line_width=2,
        annotation_text=f"Clustering Radius Cut (R = {radius_threshold:.2f})",
        annotation_position="top right",
    )

    fig.update_layout(
        title=title_str,
        xaxis=dict(
            tickmode="array",
            tickvals=leaf_x,
            ticktext=[f"[C{cid}] {lbl}" for lbl, cid in zip(ivl, leaf_cids)],
            tickangle=-35,
            showgrid=False,
        ),
        yaxis=dict(title="Normalized Dissimilarity Distance", rangemode="tozero"),
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.65)",
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
        height=chart_height,
        margin=dict(t=50, b=95, l=45, r=25),
    )
    return fig


def build_3d_cluster_constellation_fig(
    cl_res: dict,
    labels: list[str],
    radius_threshold: float,
    show_halos: bool,
    title_str: str,
    chart_height: int = 580,
    spotlight_cid: int | None = None,
) -> go.Figure:
    """Build a 3D rotatable SVD cluster & outlier constellation with radius spheres & connection edges."""
    coords = cl_res["coords_3d"]
    c_ids = cl_res["cluster_ids"]
    outliers = cl_res["is_outlier"]
    mags = cl_res["magnitudes"]
    reasons = cl_res["outlier_reason"]
    dist_mat = cl_res["dist_matrix"]

    CLUSTER_PALETTE = [
        "#38bdf8", "#a855f7", "#34d399", "#f59e0b",
        "#f43f5e", "#22d3ee", "#fb923c", "#818cf8",
        "#e879f9", "#2dd4bf", "#facc15", "#60a5fa",
    ]

    max_m = float(np.max(mags)) if np.max(mags) > 1e-9 else 1.0
    core_sizes = 10.0 + 18.0 * (mags / max_m)
    halo_sizes = core_sizes + (radius_threshold * 52.0)

    fig = go.Figure()

    # 3D edges connecting pairs within Clustering Radius R
    ex, ey, ez = [], [], []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if dist_mat[i, j] <= radius_threshold:
                ex.extend([coords[i, 0], coords[j, 0], None])
                ey.extend([coords[i, 1], coords[j, 1], None])
                ez.extend([coords[i, 2], coords[j, 2], None])

    if ex:
        fig.add_trace(
            go.Scatter3d(
                x=ex,
                y=ey,
                z=ez,
                mode="lines",
                line=dict(color="rgba(148, 163, 184, 0.42)", width=3),
                hoverinfo="skip",
                name=f"Similarity Link (Dist ≤ {radius_threshold:.2f})",
            )
        )

    # Translucent 3D radius spheres around nodes
    if show_halos:
        fig.add_trace(
            go.Scatter3d(
                x=coords[:, 0],
                y=coords[:, 1],
                z=coords[:, 2],
                mode="markers",
                marker=dict(
                    size=halo_sizes,
                    color=[CLUSTER_PALETTE[(cid - 1) % len(CLUSTER_PALETTE)] for cid in c_ids],
                    opacity=0.16,
                ),
                hoverinfo="skip",
                name=f"Radius Sphere (R={radius_threshold:.2f})",
            )
        )

    # Core 3D nodes (Scatter3d requires scalar marker.opacity; use per-node RGBA colors for spotlight dimming)
    def hex_to_rgba_3d(hex_col: str, alpha: float) -> str:
        h = hex_col.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r}, {g}, {b}, {alpha:.3f})"

    node_colors_rgba = [
        hex_to_rgba_3d(
            CLUSTER_PALETTE[(int(c_ids[i]) - 1) % len(CLUSTER_PALETTE)],
            1.0 if (spotlight_cid is None or int(c_ids[i]) == spotlight_cid) else 0.18,
        )
        for i in range(len(labels))
    ]
    node_line_colors = [
        hex_to_rgba_3d(
            "#facc15" if outliers[i] else "#ffffff",
            1.0 if (spotlight_cid is None or int(c_ids[i]) == spotlight_cid) else 0.18,
        )
        for i in range(len(labels))
    ]
    node_texts = [
        (f"{lbl} ★" if outliers[i] else lbl)
        if (spotlight_cid is None or int(c_ids[i]) == spotlight_cid)
        else ""
        for i, lbl in enumerate(labels)
    ]

    fig.add_trace(
        go.Scatter3d(
            x=coords[:, 0],
            y=coords[:, 1],
            z=coords[:, 2],
            mode="markers+text",
            text=node_texts,
            textposition="top center",
            textfont=dict(size=11, color="#f8fafc"),
            marker=dict(
                size=core_sizes,
                opacity=0.96,
                color=node_colors_rgba,
                symbol=["diamond" if outliers[i] else "circle" for i in range(len(labels))],
                line=dict(
                    color=node_line_colors,
                    width=2,
                ),
            ),
            customdata=np.column_stack([c_ids, np.round(mags, 3), reasons]),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Cluster: #%{customdata[0]}<br>"
                "Impact Magnitude: %{customdata[1]}<br>"
                "Status: %{customdata[2]}<extra></extra>"
            ),
            name="Nodes (Drag to Rotate 360°)",
        )
    )

    fig.update_layout(
        title=title_str,
        scene=dict(
            xaxis=dict(title="Latent Mode 1", range=[-1.3, 1.3], backgroundcolor="rgba(15,23,42,0.45)", gridcolor="rgba(148,163,184,0.2)"),
            yaxis=dict(title="Latent Mode 2", range=[-1.3, 1.3], backgroundcolor="rgba(15,23,42,0.45)", gridcolor="rgba(148,163,184,0.2)"),
            zaxis=dict(title="Latent Mode 3", range=[-1.3, 1.3], backgroundcolor="rgba(15,23,42,0.45)", gridcolor="rgba(148,163,184,0.2)"),
            camera=dict(eye=dict(x=1.45, y=-1.55, z=1.15)),
        ),
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.65)",
        height=chart_height,
        legend=dict(orientation="h", y=-0.06),
        margin=dict(t=50, b=15, l=10, r=10),
    )
    return fig


def build_2d_cluster_plane_fig(
    cl_res: dict,
    labels: list[str],
    radius_threshold: float,
    title_str: str,
    chart_height: int = 500,
    spotlight_cid: int | None = None,
) -> go.Figure:
    """
    Build a 2D cluster plane (Latent Mode 1 vs. Latent Mode 2) synchronized with
    dendrogram cluster assignments, drawing shaded convex-hull shapes, enclosing
    cluster boundary circles, centroid crosshairs, similarity chords, and outlier markers.
    """
    coords_2d = cl_res["coords_3d"][:, :2]
    c_ids = cl_res["cluster_ids"]
    outliers = cl_res["is_outlier"]
    mags = cl_res["magnitudes"]
    reasons = cl_res["outlier_reason"]
    dist_mat = cl_res["dist_matrix"]
    sim_mat = cl_res["sim_matrix"]

    CLUSTER_PALETTE = [
        "#38bdf8", "#a855f7", "#34d399", "#f59e0b",
        "#f43f5e", "#22d3ee", "#fb923c", "#818cf8",
        "#e879f9", "#2dd4bf", "#facc15", "#60a5fa",
    ]

    def hex_to_rgba(hex_col: str, alpha: float) -> str:
        h = hex_col.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r}, {g}, {b}, {alpha:.3f})"

    fig = go.Figure()

    # 1. Draw shaded cluster boundary shapes (convex hulls + enclosing boundary circles)
    unique_cids = sorted(set(int(c) for c in c_ids))
    theta_ring = np.linspace(0, 2 * np.pi, 72)

    for cid in unique_cids:
        is_focused = (spotlight_cid is None or cid == spotlight_cid)
        alpha_scale = 1.0 if is_focused else 0.16
        member_idx = [i for i, c in enumerate(c_ids) if int(c) == cid]
        pts = coords_2d[member_idx]
        col_hex = CLUSTER_PALETTE[(cid - 1) % len(CLUSTER_PALETTE)]
        centroid = np.mean(pts, axis=0)

        dists_from_c = np.linalg.norm(pts - centroid, axis=1)
        enclosing_r = float(np.max(dists_from_c)) + 0.13 if len(member_idx) > 1 else max(0.14, radius_threshold * 0.38)

        ring_x = centroid[0] + enclosing_r * np.cos(theta_ring)
        ring_y = centroid[1] + enclosing_r * np.sin(theta_ring)
        fig.add_trace(
            go.Scatter(
                x=ring_x,
                y=ring_y,
                mode="lines",
                fill="toself" if len(member_idx) < 3 else None,
                fillcolor=hex_to_rgba(col_hex, 0.14 * alpha_scale) if len(member_idx) < 3 else None,
                line=dict(color=hex_to_rgba(col_hex, 0.78 * alpha_scale), width=2.4 if (spotlight_cid == cid) else 1.8, dash="dot"),
                hoverinfo="skip",
                showlegend=False,
            )
        )

        # If 3 or more members are non-collinear, draw a shaded Convex Hull polygon
        if len(member_idx) >= 3:
            try:
                hull = ConvexHull(pts)
                hull_pts = pts[hull.vertices]
                # Expand hull slightly outward from centroid for visual breathing room
                expanded = centroid + 1.14 * (hull_pts - centroid)
                poly_x = np.append(expanded[:, 0], expanded[0, 0])
                poly_y = np.append(expanded[:, 1], expanded[0, 1])
                fig.add_trace(
                    go.Scatter(
                        x=poly_x,
                        y=poly_y,
                        mode="lines",
                        fill="toself",
                        fillcolor=hex_to_rgba(col_hex, 0.16),
                        line=dict(color=col_hex, width=2.2),
                        hoverinfo="skip",
                        name=f"Cluster #{cid} ({len(member_idx)} items)",
                    )
                )
            except Exception:
                pass

        # Cluster centroid crosshair marker
        fig.add_trace(
            go.Scatter(
                x=[float(centroid[0])],
                y=[float(centroid[1])],
                mode="markers+text",
                text=[f"C{cid}"],
                textposition="bottom right",
                textfont=dict(size=10, color=col_hex),
                marker=dict(symbol="cross-thin", size=11, line=dict(color=col_hex, width=2)),
                hovertemplate=f"<b>Cluster #{cid} Centroid</b><br>Members: {len(member_idx)}<extra></extra>",
                showlegend=False,
            )
        )

    # 2. Draw pairwise similarity chords within Clustering Radius R
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if dist_mat[i, j] <= radius_threshold:
                same_cluster = (c_ids[i] == c_ids[j])
                edge_col = (
                    hex_to_rgba(CLUSTER_PALETTE[(int(c_ids[i]) - 1) % len(CLUSTER_PALETTE)], 0.55)
                    if same_cluster
                    else "rgba(148, 163, 184, 0.25)"
                )
                fig.add_trace(
                    go.Scatter(
                        x=[float(coords_2d[i, 0]), float(coords_2d[j, 0])],
                        y=[float(coords_2d[i, 1]), float(coords_2d[j, 1])],
                        mode="lines",
                        line=dict(color=edge_col, width=2.0 if same_cluster else 1.1),
                        hovertemplate=(
                            f"<b>{labels[i]} ↔ {labels[j]}</b><br>"
                            f"Similarity: {sim_mat[i, j]:+.3f}<br>"
                            f"Distance: {dist_mat[i, j]:.3f}<extra></extra>"
                        ),
                        showlegend=False,
                    )
                )

    # 3. Plot core nodes (sized by causal leverage, shaped as diamond if outlier)
    max_m = float(np.max(mags)) if np.max(mags) > 1e-9 else 1.0
    node_sizes = 13.0 + 20.0 * (mags / max_m)

    node_2d_opacities = [
        1.0 if (spotlight_cid is None or int(c_ids[i]) == spotlight_cid) else 0.18
        for i in range(len(labels))
    ]
    node_2d_texts = [
        (f"[C{c_ids[i]}] {labels[i]} ★" if outliers[i] else f"[C{c_ids[i]}] {labels[i]}")
        if (spotlight_cid is None or int(c_ids[i]) == spotlight_cid)
        else ""
        for i in range(len(labels))
    ]

    fig.add_trace(
        go.Scatter(
            x=coords_2d[:, 0],
            y=coords_2d[:, 1],
            mode="markers+text",
            text=node_2d_texts,
            textposition="top center",
            textfont=dict(size=11, color="#f8fafc"),
            marker=dict(
                size=node_sizes,
                opacity=node_2d_opacities,
                color=[CLUSTER_PALETTE[(int(cid) - 1) % len(CLUSTER_PALETTE)] for cid in c_ids],
                symbol=["diamond" if outliers[i] else "circle" for i in range(len(labels))],
                line=dict(
                    color=["#facc15" if outliers[i] else "#ffffff" for i in range(len(labels))],
                    width=[2.5 if outliers[i] else 1.3 for i in range(len(labels))],
                ),
            ),
            customdata=np.column_stack([c_ids, np.round(mags, 3), reasons]),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Dendrogram Cluster: #%{customdata[0]}<br>"
                "Total Leverage: %{customdata[1]}<br>"
                "Status: %{customdata[2]}<extra></extra>"
            ),
            name="Nodes (Circle=Clustered, ◆=Outlier)",
        )
    )

    fig.update_layout(
        title=title_str,
        xaxis=dict(
            title="2D Latent Axis 1 (Primary Variance)",
            range=[-1.38, 1.38],
            zeroline=True,
            zerolinecolor="rgba(148,163,184,0.28)",
            gridcolor="rgba(148,163,184,0.12)",
        ),
        yaxis=dict(
            title="2D Latent Axis 2 (Orthogonal Contrast)",
            range=[-1.38, 1.38],
            zeroline=True,
            zerolinecolor="rgba(148,163,184,0.28)",
            gridcolor="rgba(148,163,184,0.12)",
            scaleanchor="x",
            scaleratio=1,
        ),
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.65)",
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
        height=chart_height,
        legend=dict(orientation="h", y=-0.16),
        margin=dict(t=50, b=55, l=45, r=25),
    )
    return fig


def run_scipy_inverse_solve(
    input_values: np.ndarray,
    W_norm: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    active_goals: list[tuple[int, str, float, float]],
    locked_rows: list[str],
    fixed_overrides: dict[str, float],
    in_min: float,
    in_max: float,
    activation_fn: str,
    gain: float,
    reg_strength: float = 0.015,
):
    base_x = input_values.copy()
    locked_set = set(locked_rows)
    for r_lbl, f_val in fixed_overrides.items():
        if r_lbl in row_labels:
            idx = row_labels.index(r_lbl)
            base_x[idx] = float(np.clip(f_val, in_min, in_max))
            locked_set.add(r_lbl)

    free_indices = [i for i, lbl in enumerate(row_labels) if lbl not in locked_set]
    if not free_indices:
        pred_y = forward_neural_pass(base_x, W_norm, activation_fn, gain=gain)
        return base_x, pred_y, 0.0, locked_set

    bounds = [(float(in_min), float(in_max)) for _ in free_indices]
    x0_free = np.array([base_x[i] for i in free_indices], dtype=float)
    center_val = 0.0 if in_min < 0 else 0.5

    def unpack_x(x_free: np.ndarray) -> np.ndarray:
        full_x = base_x.copy()
        for pos, r_i in enumerate(free_indices):
            full_x[r_i] = x_free[pos]
        return full_x

    def inverse_loss(x_free: np.ndarray) -> float:
        full_x = unpack_x(x_free)
        pred_y = forward_neural_pass(full_x, W_norm, activation_fn, gain=gain)
        loss = 0.0
        for c_i, gmode, gtarg, gwt in active_goals:
            val = float(pred_y[c_i])
            if gmode == "Target Value":
                loss += gwt * ((val - gtarg) ** 2)
            elif gmode == "Minimize":
                loss += gwt * val
            elif gmode == "Maximize":
                loss -= gwt * val
        reg_pen = float(reg_strength) * float(np.mean((x_free - center_val) ** 2))
        return loss + reg_pen

    rng_inv = np.random.default_rng(42)
    starts = [x0_free] + [
        np.array([rng_inv.uniform(in_min, in_max) for _ in free_indices])
        for _ in range(5)
    ]
    best_res = None
    for st_pt in starts:
        res = minimize(
            inverse_loss,
            x0=st_pt,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 400, "ftol": 1e-10},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    opt_full_x = unpack_x(best_res.x)
    opt_pred_y = forward_neural_pass(opt_full_x, W_norm, activation_fn, gain=gain)
    return opt_full_x, opt_pred_y, float(best_res.fun), locked_set


# -----------------------------------------------------------------------------
# Domain-Agnostic Matrix Topology Analyzer & Executive Narrative Generator
# -----------------------------------------------------------------------------
def analyze_matrix_topology(
    header_tag: str,
    row_labels: list[str],
    col_labels: list[str],
    W_raw: np.ndarray,
    W_norm: np.ndarray,
) -> dict:
    n_rows, n_cols = W_raw.shape
    row_l1 = np.sum(np.abs(W_norm), axis=1)
    top_row_order = np.argsort(-row_l1)
    hub_rows = [
        {
            "row": row_labels[i],
            "total_influence_score": round(float(row_l1[i]), 3),
            "strongest_positive_effect": (
                f"{col_labels[int(np.argmax(W_raw[i]))]} ({W_raw[i, int(np.argmax(W_raw[i]))]:+g})"
                if np.max(W_raw[i]) > 0 else "None"
            ),
            "strongest_negative_effect": (
                f"{col_labels[int(np.argmin(W_raw[i]))]} ({W_raw[i, int(np.argmin(W_raw[i]))]:+g})"
                if np.min(W_raw[i]) < 0 else "None"
            ),
        }
        for i in top_row_order[: min(6, n_rows)]
    ]

    inactive_rows = [row_labels[i] for i in range(n_rows) if row_l1[i] <= 1e-9]

    col_profiles = []
    for c in range(n_cols):
        col_vec = W_raw[:, c]
        pos_idx = np.argsort(-col_vec)
        neg_idx = np.argsort(col_vec)
        top_pos = [f"{row_labels[r]} ({col_vec[r]:+g})" for r in pos_idx[:3] if col_vec[r] > 0]
        top_neg = [f"{row_labels[r]} ({col_vec[r]:+g})" for r in neg_idx[:3] if col_vec[r] < 0]
        col_profiles.append({
            "output_column": col_labels[c],
            "top_positive_drivers": top_pos or ["None"],
            "top_negative_dampeners": top_neg or ["None"],
        })

    tradeoffs = []
    synergies = []
    norms = np.linalg.norm(W_norm, axis=0)
    for c1 in range(n_cols):
        for c2 in range(c1 + 1, n_cols):
            if norms[c1] > 1e-8 and norms[c2] > 1e-8:
                cos_sim = float(np.dot(W_norm[:, c1], W_norm[:, c2]) / (norms[c1] * norms[c2]))
                if cos_sim <= -0.35:
                    tradeoffs.append((cos_sim, f"{col_labels[c1]} vs. {col_labels[c2]} (tension r = {cos_sim:+.2f})"))
                elif cos_sim >= 0.45:
                    synergies.append((cos_sim, f"{col_labels[c1]} & {col_labels[c2]} (aligned r = {cos_sim:+.2f})"))

    tradeoffs.sort(key=lambda x: x[0])
    synergies.sort(key=lambda x: -x[0])

    return {
        "matrix_name": header_tag,
        "dimensions": f"{n_rows} input rows x {n_cols} output columns",
        "row_labels": row_labels,
        "col_labels": col_labels,
        "high_leverage_inputs": hub_rows,
        "inactive_zero_rows": inactive_rows,
        "output_column_drivers": col_profiles,
        "inherent_output_tradeoffs": [t[1] for t in tradeoffs[:5]],
        "aligned_output_synergies": [s[1] for s in synergies[:5]],
    }


def generate_english_relationship_story(topo: dict, use_gemini: bool) -> str:
    hubs = topo["high_leverage_inputs"]
    hub_str = ", ".join(f"**{h['row']}** (impact `{h['total_influence_score']}`)" for h in hubs[:3]) or "None"
    trade_str = "; ".join(topo["inherent_output_tradeoffs"][:3]) or "No strong opposing column tensions detected."
    syn_str = "; ".join(topo["aligned_output_synergies"][:3]) or "Outputs move largely independently."

    col_bullets = []
    for cp in topo["output_column_drivers"]:
        col_bullets.append(
            f"- **{cp['output_column']}**: Driven upward by {', '.join(cp['top_positive_drivers'])}; "
            f"reduced/inhibited by {', '.join(cp['top_negative_dampeners'])}."
        )

    fallback_story = (
        f"### Executive Relationship Story: `{topo['matrix_name']}` ({topo['dimensions']})\n\n"
        f"**1. Master Control Levers:** Across all {topo['dimensions']}, the highest-leverage input parameters are {hub_str}. "
        f"Adjusting these levers creates broad ripple effects across multiple outputs simultaneously.\n\n"
        f"**2. Structural Trade-Offs & Synergies:**\n"
        f"- **Competing Trade-Offs (Opposing Pulls):** {trade_str}\n"
        f"- **Aligned Synergies (Move Together):** {syn_str}\n\n"
        f"**3. Output-by-Output Causal Map:**\n" + "\n".join(col_bullets)
    )

    if not use_gemini or not os.environ.get("GOOGLE_API_KEY"):
        return fallback_story

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.25)
        prompt = (
            "You are an executive decision strategist translating a quantitative cause-and-effect weight matrix into a crisp, "
            "plain-English briefing for a non-technical CEO or VP. Infer domain context strictly from the provided row and column names—do not assume any other industry. "
            "Do NOT use LaTeX $ delimiters. Structure the briefing into:\n"
            "1) **The Big Picture (Core System Story)** in 2–3 sentences\n"
            "2) **Top High-Leverage Levers** (which inputs move the needle most and why)\n"
            "3) **Key Executive Trade-Offs & Tensions** (what improves together vs. what conflicts)\n"
            "4) **Recommended Strategic Playbook** (2 actionable rules of thumb)\n\n"
            f"Matrix Structural Analysis JSON:\n{json.dumps(topo, indent=2)}"
        )
        res = llm.invoke(prompt)
        txt = " ".join(b.get("text", "") for b in res.content if isinstance(b, dict)).strip() if isinstance(res.content, list) else str(res.content).strip()
        return txt.replace("$", "\\$") if txt else fallback_story
    except Exception:
        return fallback_story


def interpret_executive_query(
    user_query: str,
    row_labels: list[str],
    col_labels: list[str],
    input_values: np.ndarray,
    y_out: np.ndarray,
    W_raw: np.ndarray,
    W_norm: np.ndarray,
    in_min: float,
    in_max: float,
    activation_fn: str,
    gain: float,
    use_gemini: bool,
):
    out_lo, out_hi = (-0.85, 0.85) if activation_fn == "Bipolar Tanh [-1, 1]" else (0.15, 0.85)
    in_span = max(1e-6, float(in_max - in_min))
    out_span = 2.0 if activation_fn == "Bipolar Tanh [-1, 1]" else 1.0

    def heuristic_plan(q: str) -> dict:
        ql = q.lower()
        goals = []
        locked = []
        for c_lbl in col_labels:
            cl = c_lbl.lower()
            if cl in ql:
                if any(w in ql for w in ["reduce", "lower", "minimize", "decrease", "cut", "less"]):
                    goals.append({"col": c_lbl, "goal": "Minimize", "target": out_lo, "weight": 2.0})
                elif any(w in ql for w in ["increase", "maximize", "boost", "raise", "improve", "more", "high"]):
                    goals.append({"col": c_lbl, "goal": "Maximize", "target": out_hi, "weight": 2.0})
        for r_lbl in row_labels:
            rl = r_lbl.lower()
            if rl in ql and any(w in ql for w in ["fix", "fixed", "lock", "hold", "keep", "unchanged", "constant"]):
                locked.append(r_lbl)
        for m in re.finditer(r"(?:input|row|factor)\s*(\d+)", ql):
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(row_labels) and row_labels[idx] not in locked:
                locked.append(row_labels[idx])
        return {
            "intent": "optimize" if goals else "explain",
            "goals": goals,
            "locked_rows": locked,
            "fixed_values": {},
            "apply_sliders": any(w in ql for w in ["apply", "set", "update", "do it", "run"]),
        }

    plan = None
    if use_gemini and os.environ.get("GOOGLE_API_KEY"):
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.0)
            sys_prompt = (
                "You translate an executive's plain-English question or command about a decision matrix into a strict JSON object.\n"
                f"Available Input Row Labels (1-indexed 1..{len(row_labels)}): {json.dumps(row_labels)}\n"
                f"Available Output Column Labels: {json.dumps(col_labels)}\n"
                f"Input slider bounds: [{in_min}, {in_max}]. Output bounds: [{out_lo}, {out_hi}].\n"
                "Return ONLY valid JSON (no markdown fences) with keys:\n"
                '- "intent": "optimize" (if user wants to reduce/increase/target outputs or run a what-if) or "explain" (pure question)\n'
                '- "goals": list of {"col": <exact col label>, "goal": "Minimize"|"Maximize"|"Target Value", "target": <float>, "weight": <float 1..5>}\n'
                '- "locked_rows": list of exact row labels to keep fixed at current slider values\n'
                '- "fixed_values": dict mapping exact row label -> specific numeric float value if user explicitly sets a row\n'
                '- "apply_sliders": boolean (true if user asks to apply/set/execute the change on sliders)\n\n'
                f"Executive Request: {user_query}"
            )
            raw_resp = llm.invoke(sys_prompt)
            txt = " ".join(b.get("text", "") for b in raw_resp.content if isinstance(b, dict)).strip() if isinstance(raw_resp.content, list) else str(raw_resp.content).strip()
            txt = txt.strip("`").removeprefix("json").strip()
            plan = json.loads(txt)
        except Exception:
            plan = None

    if not isinstance(plan, dict):
        plan = heuristic_plan(user_query)

    active_goals = []
    for g in plan.get("goals", []):
        c_name = g.get("col")
        if c_name in col_labels:
            active_goals.append((
                col_labels.index(c_name),
                g.get("goal", "Minimize"),
                float(g.get("target", 0.0)),
                float(g.get("weight", 2.0)),
            ))

    locked_rows = [r for r in plan.get("locked_rows", []) if r in row_labels]
    fixed_overrides = {
        k: float(v) for k, v in plan.get("fixed_values", {}).items()
        if k in row_labels and isinstance(v, (int, float))
    }

    if active_goals or fixed_overrides:
        opt_x, opt_y, loss_val, locked_set = run_scipy_inverse_solve(
            input_values=input_values,
            W_norm=W_norm,
            row_labels=row_labels,
            col_labels=col_labels,
            active_goals=active_goals,
            locked_rows=locked_rows,
            fixed_overrides=fixed_overrides,
            in_min=in_min,
            in_max=in_max,
            activation_fn=activation_fn,
            gain=gain,
            reg_strength=0.015,
        )

        mover_rows = []
        for i, r_lbl in enumerate(row_labels):
            delta = float(opt_x[i] - input_values[i])
            pct_span = (delta / in_span) * 100.0
            if abs(delta) >= 0.03:
                direction_word = "Increase" if delta > 0 else "Decrease"
                mover_rows.append((
                    abs(delta),
                    f"{direction_word} {r_lbl} by {abs(delta):.2f} ({pct_span:+.1f}% of range): {input_values[i]:+.2f} -> {opt_x[i]:+.2f}",
                ))
        mover_rows.sort(key=lambda x: -x[0])

        out_changes = []
        for c in range(len(col_labels)):
            d_out = float(opt_y[c] - y_out[c])
            pct_out = (d_out / out_span) * 100.0
            out_changes.append(
                f"{col_labels[c]}: {y_out[c]:+.3f} -> {opt_y[c]:+.3f} ({d_out:+.3f} | {pct_out:+.1f}% of scale)"
            )

        sim_facts = {
            "goals_evaluated": plan.get("goals", []),
            "locked_inputs": sorted(list(locked_set)),
            "top_recommended_lever_changes_with_percentages": [m[1] for m in mover_rows[:6]],
            "predicted_output_shifts_with_percentages": out_changes,
        }

        if use_gemini and os.environ.get("GOOGLE_API_KEY"):
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2)
                ans_prompt = (
                    "You are an executive advisor explaining the exact result of a mathematical optimization run on a decision matrix. "
                    "Answer the executive's question directly in plain, non-technical English (no LaTeX $ delimiters). "
                    "ALWAYS include BOTH the numeric change AND the percentage shift (e.g. 'decrease Sprue ht. by 0.50, or -25.0% of its operating range') for every lever and output you mention. "
                    "State: (1) Whether the goal was achieved and the exact output shifts, (2) Which top 3–4 input levers to adjust and in what direction, "
                    "and (3) Any side-effect trade-offs on other outputs.\n\n"
                    f"Executive Question: {user_query}\n"
                    f"Optimization Results: {json.dumps(sim_facts, indent=2)}"
                )
                ans_res = llm.invoke(ans_prompt)
                answer_text = " ".join(b.get("text", "") for b in ans_res.content if isinstance(b, dict)).strip() if isinstance(ans_res.content, list) else str(ans_res.content).strip()
                answer_text = answer_text.replace("$", "\\$")
            except Exception:
                answer_text = None
        else:
            answer_text = None

        if not answer_text:
            levers_txt = "\n".join(f"- **{m[1]}**" for m in mover_rows[:5]) or "- No free slider changes required."
            outs_txt = "\n".join(f"- **{oc}**" for oc in out_changes)
            answer_text = (
                f"**Optimization Result** (Locked inputs: `{', '.join(sorted(locked_set)) or 'None'}`):\n\n"
                f"**Top Recommended Lever Adjustments (with % of Range):**\n{levers_txt}\n\n"
                f"**Predicted Output Shifts (with % of Scale):**\n{outs_txt}"
            )

        return {
            "answer": answer_text,
            "has_solution": True,
            "opt_x": opt_x,
            "opt_y": opt_y,
            "loss": loss_val,
            "locked": locked_set,
            "auto_apply": bool(plan.get("apply_sliders", False)),
        }

    topo = analyze_matrix_topology("Active Matrix", row_labels, col_labels, W_raw, W_norm)
    if use_gemini and os.environ.get("GOOGLE_API_KEY"):
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2)
            qa_prompt = (
                "You are an executive advisor answering a non-technical leader's question about their decision matrix. "
                "Answer concisely and clearly in plain English (no LaTeX $ delimiters) using the exact matrix facts below.\n\n"
                f"Question: {user_query}\n"
                f"Current Input Sliders: {json.dumps({row_labels[i]: round(float(input_values[i]), 3) for i in range(len(row_labels))})}\n"
                f"Current Outputs: {json.dumps({col_labels[i]: round(float(y_out[i]), 3) for i in range(len(col_labels))})}\n"
                f"Matrix Topology: {json.dumps(topo)}"
            )
            qa_res = llm.invoke(qa_prompt)
            qa_txt = " ".join(b.get("text", "") for b in qa_res.content if isinstance(b, dict)).strip() if isinstance(qa_res.content, list) else str(qa_res.content).strip()
            return {"answer": qa_txt.replace("$", "\\$"), "has_solution": False}
        except Exception:
            pass

    return {
        "answer": generate_english_relationship_story(topo, use_gemini=False),
        "has_solution": False,
    }


# -----------------------------------------------------------------------------
# Web Speech API Voice Console HTML
# -----------------------------------------------------------------------------
def clean_text_for_speech(md_text: str) -> str:
    txt = re.sub(r"```[\s\S]*?```", " ", md_text)
    txt = re.sub(r"[`*_#>|]", " ", txt)
    txt = txt.replace("->", " to ").replace("→", " to ").replace("&", " and ")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def build_voice_console_html(
    text_to_speak: str,
    speak_trigger_id: int,
    auto_speak: bool,
    voice_persona: str,
    speech_rate: float,
    speech_pitch: float,
) -> str:
    payload = {
        "text": clean_text_for_speech(text_to_speak),
        "triggerId": int(speak_trigger_id),
        "autoSpeak": bool(auto_speak),
        "persona": voice_persona,
        "rate": float(speech_rate),
        "pitch": float(speech_pitch),
    }
    cfg_json = json.dumps(payload)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {{
    margin: 0; padding: 0;
    background: transparent;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #f1f5f9;
  }}
  .voice-bar {{
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.94), rgba(30, 41, 59, 0.85));
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 12px;
    padding: 10px 14px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
  }}
  .row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .group {{
    display: flex;
    align-items: center;
    gap: 7px;
    flex-wrap: wrap;
  }}
  .vbtn {{
    border: none;
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 12.5px;
    font-weight: 700;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}
  .vbtn:hover {{ filter: brightness(1.12); }}
  .btn-mic {{
    background: linear-gradient(135deg, #0284c7, #2563eb);
    color: #ffffff;
  }}
  .btn-mic.listening {{
    background: linear-gradient(135deg, #dc2626, #ea580c);
    animation: pulse 1.2s infinite;
  }}
  @keyframes pulse {{
    0% {{ box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.65); }}
    70% {{ box-shadow: 0 0 0 9px rgba(239, 68, 68, 0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }}
  }}
  .btn-speak {{
    background: linear-gradient(135deg, #7c3aed, #6366f1);
    color: #ffffff;
  }}
  .btn-sec {{
    background: rgba(30, 41, 59, 0.95);
    border: 1px solid rgba(148, 163, 184, 0.35);
    color: #e2e8f0;
  }}
  select.vsel {{
    background: rgba(15, 23, 42, 0.95);
    color: #e2e8f0;
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 8px;
    padding: 6px 8px;
    font-size: 12px;
    max-width: 240px;
  }}
  .transcript-box {{
    background: rgba(9, 13, 24, 0.85);
    border: 1px dashed rgba(56, 189, 248, 0.32);
    border-radius: 8px;
    padding: 7px 11px;
    font-size: 12.5px;
    color: #cbd5e1;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }}
  .status-pill {{
    font-size: 11.5px;
    color: #94a3b8;
  }}
</style>
</head>
<body>
<div class="voice-bar">
  <div class="row">
    <div class="group">
      <button class="vbtn btn-mic" id="micBtn">🎙️ Dictate Question</button>
      <button class="vbtn btn-sec" id="copyTranscriptBtn" style="display:none;">📋 Copy to Chat Input</button>
    </div>
    <div class="group">
      <select class="vsel" id="voiceSelect" title="Select browser voice"></select>
      <button class="vbtn btn-speak" id="speakBtn">🔊 Speak Active Text</button>
      <button class="vbtn btn-sec" id="testVoiceBtn">🎵 Test Voice</button>
      <button class="vbtn btn-sec" id="stopSpeakBtn">⏹️ Stop</button>
    </div>
  </div>
  <div class="transcript-box">
    <span id="transcriptText">Ready — click <strong>🎙️ Dictate Question</strong> to speak, or click <strong>🔊 Speak Active Text</strong> to listen.</span>
    <span class="status-pill" id="voiceStatus">Voice Engine Ready</span>
  </div>
</div>

<script>
const CFG = {cfg_json};
const synth = window.speechSynthesis;
const voiceSelect = document.getElementById("voiceSelect");
const statusEl = document.getElementById("voiceStatus");
const transcriptEl = document.getElementById("transcriptText");
const micBtn = document.getElementById("micBtn");
const copyBtn = document.getElementById("copyTranscriptBtn");

let voices = [];
let lastSpokenTranscript = "";

function scorePleasantVoice(v, personaPref) {{
  const name = (v.name || "").toLowerCase();
  const lang = (v.lang || "").toLowerCase();
  if (!lang.startsWith("en")) return -100;

  let score = 0;
  if (name.includes("premium") || name.includes("enhanced") || name.includes("natural") || name.includes("neural")) score += 35;
  if (name.includes("google")) score += 20;
  if (name.includes("ava") || name.includes("allison") || name.includes("samantha") || name.includes("serena") || name.includes("daniel") || name.includes("karen")) score += 25;
  if (name.includes("compact") || name.includes("fred") || name.includes("albert") || name.includes("zarvox") || name.includes("trinoids")) score -= 60;

  const pref = personaPref.toLowerCase();
  if (pref.includes("ava") && (name.includes("ava") || name.includes("allison"))) score += 80;
  if (pref.includes("samantha") && (name.includes("samantha") || name.includes("victoria"))) score += 80;
  if (pref.includes("daniel") && (name.includes("daniel") || name.includes("arthur") || lang.includes("gb"))) score += 75;
  if (pref.includes("serena") && (name.includes("serena") || name.includes("kate") || lang.includes("gb"))) score += 75;
  if (pref.includes("karen") && (name.includes("karen") || name.includes("moira") || lang.includes("au") || lang.includes("ie"))) score += 75;
  if (pref.includes("alex") && (name.includes("alex") || name.includes("tom"))) score += 75;
  return score;
}}

function populateVoices() {{
  if (!synth) return;
  const all = synth.getVoices();
  if (!all.length) return;
  voices = all
    .filter(v => (v.lang || "").toLowerCase().startsWith("en"))
    .sort((a, b) => scorePleasantVoice(b, CFG.persona) - scorePleasantVoice(a, CFG.persona));

  voiceSelect.innerHTML = "";
  voices.forEach((v, idx) => {{
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `${{v.name}} (${{v.lang}})`;
    voiceSelect.appendChild(opt);
  }});
  if (voices.length > 0) {{
    voiceSelect.selectedIndex = 0;
  }}
}}

populateVoices();
if (synth && typeof synth.onvoiceschanged !== "undefined") {{
  synth.onvoiceschanged = populateVoices;
}}

function speakText(rawText) {{
  if (!synth) {{
    statusEl.textContent = "Speech synthesis unavailable in this browser.";
    return;
  }}
  synth.cancel();
  if (!rawText) return;

  const utter = new SpeechSynthesisUtterance(rawText);
  const chosenIdx = parseInt(voiceSelect.value || "0", 10);
  if (voices[chosenIdx]) {{
    utter.voice = voices[chosenIdx];
  }}
  utter.rate = CFG.rate;
  utter.pitch = CFG.pitch;

  utter.onstart = () => {{ statusEl.textContent = "🔊 Speaking..."; }};
  utter.onend = () => {{ statusEl.textContent = "Finished speaking"; }};
  utter.onerror = () => {{ statusEl.textContent = "Playback stopped"; }};
  synth.speak(utter);
}}

document.getElementById("speakBtn").addEventListener("click", () => speakText(CFG.text));
document.getElementById("testVoiceBtn").addEventListener("click", () => {{
  speakText("Hello. I am your executive decision advisor. Ask me to analyze any relationship in your matrix, or tell me which targets you would like to optimize.");
}});
document.getElementById("stopSpeakBtn").addEventListener("click", () => {{
  if (synth) synth.cancel();
  statusEl.textContent = "Stopped";
}});

const storageKey = "neural_matrix_last_spoken_id";
const prevId = parseInt(sessionStorage.getItem(storageKey) || "0", 10);
if (CFG.autoSpeak && CFG.triggerId > prevId && CFG.text) {{
  sessionStorage.setItem(storageKey, String(CFG.triggerId));
  setTimeout(() => speakText(CFG.text), 250);
}}

const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition = null;
let isListening = false;

if (SpeechRec) {{
  recognition = new SpeechRec();
  recognition.lang = "en-US";
  recognition.interimResults = true;
  recognition.continuous = false;

  recognition.onstart = () => {{
    isListening = true;
    micBtn.classList.add("listening");
    micBtn.textContent = "⏹️ Stop Listening";
    statusEl.textContent = "🎙️ Listening...";
  }};

  recognition.onresult = (event) => {{
    let interim = "";
    let finalTxt = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {{
      const t = event.results[i][0].transcript;
      if (event.results[i].isFinal) finalTxt += t;
      else interim += t;
    }}
    const display = (finalTxt || interim).trim();
    if (display) {{
      lastSpokenTranscript = display;
      transcriptEl.innerHTML = `<strong style="color:#38bdf8;">Dictated:</strong> "${{display}}"`;
      copyBtn.style.display = "inline-flex";
    }}
    if (finalTxt.trim()) {{
      navigator.clipboard?.writeText(finalTxt.trim()).catch(() => {{}});
      try {{
        const parentTextarea = window.parent.document.querySelector('textarea[data-testid="stChatInputTextArea"]');
        if (parentTextarea) {{
          const nativeSetter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
          nativeSetter.call(parentTextarea, finalTxt.trim());
          parentTextarea.dispatchEvent(new Event("input", {{ bubbles: true }}));
          parentTextarea.focus();
          statusEl.textContent = "✅ Inserted into chat box — press Enter to run";
        }} else {{
          statusEl.textContent = "✅ Copied to clipboard — paste into chat box";
        }}
      }} catch (e) {{
        statusEl.textContent = "✅ Copied to clipboard — paste into chat box";
      }}
    }}
  }};

  recognition.onerror = (ev) => {{
    statusEl.textContent = `Mic notice: ${{ev.error}}`;
  }};

  recognition.onend = () => {{
    isListening = false;
    micBtn.classList.remove("listening");
    micBtn.textContent = "🎙️ Dictate Question";
  }};

  micBtn.addEventListener("click", () => {{
    if (synth) synth.cancel();
    if (isListening) recognition.stop();
    else recognition.start();
  }});

  copyBtn.addEventListener("click", () => {{
    if (lastSpokenTranscript) {{
      navigator.clipboard?.writeText(lastSpokenTranscript).catch(() => {{}});
      statusEl.textContent = "Copied dictated text!";
    }}
  }});
}} else {{
  micBtn.disabled = true;
  micBtn.textContent = "🎙️ Mic Not Supported in Browser";
}}
</script>
</body>
</html>"""


# -----------------------------------------------------------------------------
# Three.js WebGL 3D Sculptable Heatmap HTML (Dynamic Viewport Height)
# -----------------------------------------------------------------------------
def build_interactive_3d_sculptor_html(
    W_raw: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    model_slug: str,
    z_min: float = -10.0,
    z_max: float = 10.0,
    brush_radius: int = 0,
    snap_int: bool = False,
    view_mode: str = "Smooth Terrain Surface",
    tier_step: float = 2.0,
    highlight_col_idx: int = -1,
    highlight_row_idx: int = -1,
    canvas_height_px: int = 720,
) -> str:
    payload = {
        "W": np.round(W_raw, 4).tolist(),
        "rows": row_labels,
        "cols": col_labels,
        "slug": model_slug,
        "zMin": float(z_min),
        "zMax": float(z_max),
        "brushRadius": int(brush_radius),
        "snapInt": bool(snap_int),
        "viewMode": view_mode,
        "tierStep": float(max(0.5, tier_step)),
        "hlCol": int(highlight_col_idx),
        "hlRow": int(highlight_row_idx),
    }
    data_json = json.dumps(payload)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {{
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    background: radial-gradient(circle at 75% 15%, #172554 0%, #0b1120 55%, #050811 100%);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #f1f5f9;
    user-select: none;
  }}
  #canvas-wrap {{ position: relative; width: 100%; height: {canvas_height_px}px; }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: grab; }}
  canvas.pulling {{ cursor: ns-resize; }}
  canvas.orbiting {{ cursor: grabbing; }}
  .hud-top {{
    position: absolute; top: 10px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; align-items: center;
    pointer-events: none; gap: 8px; flex-wrap: wrap;
  }}
  .pill {{
    background: rgba(15, 23, 42, 0.90);
    border: 1px solid rgba(56, 189, 248, 0.38);
    border-radius: 10px; padding: 7px 11px; font-size: 12px;
    backdrop-filter: blur(8px);
    box-shadow: 0 6px 20px rgba(0,0,0,0.38);
    pointer-events: auto;
    display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
  }}
  .pill strong {{ color: #38bdf8; }}
  .btn {{
    background: linear-gradient(135deg, #0284c7, #6366f1);
    color: white; border: none; border-radius: 7px;
    padding: 5px 10px; font-size: 11.5px; font-weight: 700;
    cursor: pointer;
  }}
  .btn:hover {{ filter: brightness(1.14); }}
  .btn-sec {{
    background: rgba(30, 41, 59, 0.92);
    border: 1px solid rgba(148, 163, 184, 0.35);
    color: #e2e8f0;
  }}
  .btn-active {{
    background: linear-gradient(135deg, #0ea5e9, #3b82f6);
    border: 1px solid #7dd3fc;
    color: #ffffff;
  }}
  .legend {{
    position: absolute; bottom: 12px; left: 12px;
    background: rgba(15, 23, 42, 0.90);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 10px; padding: 7px 11px; font-size: 11px;
  }}
  .grad-bar {{
    width: 175px; height: 9px; border-radius: 5px; margin: 4px 0;
    background: linear-gradient(90deg, #ef4444 0%, #f59e0b 28%, #334155 50%, #38bdf8 72%, #10b981 100%);
  }}
  .axis-tag {{
    position: absolute; bottom: 12px; right: 12px;
    background: rgba(15, 23, 42, 0.90);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 10px; padding: 7px 11px; font-size: 11px; color: #cbd5e1;
  }}
</style>
</head>
<body>
<div id="canvas-wrap">
  <div class="hud-top">
    <div class="pill" id="readout">
      <strong>Hover or Pull Any Node:</strong> Left-drag up/down to sculpt &bull; Right-drag (or Shift+drag) to rotate &bull; Scroll to zoom
    </div>
    <div class="pill">
      <span style="color:#94a3b8; font-weight:600;">View:</span>
      <button class="btn btn-sec" id="modeTerrainBtn">Terrain</button>
      <button class="btn btn-sec" id="modeBarsBtn">3D Bars</button>
      <button class="btn btn-sec" id="modeTierBtn">Tiered</button>
      <span style="color:#475569;">|</span>
      <button class="btn btn-sec" id="camIsoBtn">Iso</button>
      <button class="btn btn-sec" id="camTopBtn">Top Map</button>
      <button class="btn btn-sec" id="camFrontBtn">Front</button>
      <span style="color:#475569;">|</span>
      <button class="btn btn-sec" id="copyJsonBtn">Copy JSON</button>
      <button class="btn" id="dlCsvBtn">Download CSV</button>
    </div>
  </div>
  <div class="legend">
    <div><strong>Weight Polarity &amp; Magnitude</strong> (<span id="scaleLbl"></span>)</div>
    <div class="grad-bar"></div>
    <div style="display:flex; justify-content:space-between; color:#94a3b8;">
      <span>Inhibitory ({z_min:.0f})</span><span>0 Plane</span><span>Excitatory (+{z_max:.0f})</span>
    </div>
  </div>
  <div class="axis-tag">
    <span style="color:#38bdf8; font-weight:700;">Front/Back Labels:</span> Output Columns &nbsp;|&nbsp;
    <span style="color:#f59e0b; font-weight:700;">Left/Right Labels:</span> Input Rows
  </div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
const CFG = {data_json};
const nRows = CFG.rows.length;
const nCols = CFG.cols.length;
const W = CFG.W.map(r => r.slice());
let activeViewMode = CFG.viewMode;

document.getElementById("scaleLbl").textContent = `${{CFG.zMin}} to +${{CFG.zMax}}`;

const wrap = document.getElementById("canvas-wrap");
const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(42, wrap.clientWidth / wrap.clientHeight, 0.1, 250);
const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
renderer.setSize(wrap.clientWidth, wrap.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
wrap.appendChild(renderer.domElement);

scene.add(new THREE.AmbientLight(0xffffff, 0.72));
const dirLight1 = new THREE.DirectionalLight(0x38bdf8, 0.85);
dirLight1.position.set(16, 26, 18);
scene.add(dirLight1);
const dirLight2 = new THREE.DirectionalLight(0xa855f7, 0.55);
dirLight2.position.set(-16, 18, -16);
scene.add(dirLight2);

const COL_PALETTE = [
  "#38bdf8", "#f43f5e", "#f59e0b", "#a855f7",
  "#10b981", "#22d3ee", "#fb923c", "#818cf8",
  "#e879f9", "#2dd4bf"
];

const colStep = 1.65;
const rowStep = 1.05;
const spanX = Math.max(8, (nCols - 1) * colStep);
const spanZ = Math.max(8, (nRows - 1) * rowStep);

function colToX(c) {{ return ((c / Math.max(1, nCols - 1)) - 0.5) * spanX; }}
function rowToZ(r) {{ return ((r / Math.max(1, nRows - 1)) - 0.5) * spanZ; }}

const zeroPlaneGeom = new THREE.PlaneGeometry(spanX + 1.6, spanZ + 1.6);
const zeroPlaneMat = new THREE.MeshBasicMaterial({{
  color: 0x1e293b,
  transparent: true,
  opacity: 0.36,
  side: THREE.DoubleSide,
  depthWrite: false,
}});
const zeroPlane = new THREE.Mesh(zeroPlaneGeom, zeroPlaneMat);
zeroPlane.rotation.x = -Math.PI / 2;
zeroPlane.position.y = 0;
scene.add(zeroPlane);

const gridMat = new THREE.LineBasicMaterial({{ color: 0x38bdf8, transparent: true, opacity: 0.24 }});
const gridPts = [];
for (let c = 0; c < nCols; c++) {{
  const x = colToX(c);
  gridPts.push(new THREE.Vector3(x, 0.005, -spanZ / 2 - 0.6), new THREE.Vector3(x, 0.005, spanZ / 2 + 0.6));
}}
for (let r = 0; r < nRows; r++) {{
  const z = rowToZ(r);
  gridPts.push(new THREE.Vector3(-spanX / 2 - 0.6, 0.005, z), new THREE.Vector3(spanX / 2 + 0.6, 0.005, z));
}}
const baseLines = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(gridPts), gridMat);
scene.add(baseLines);

const heightScale = 5.6 / Math.max(1.0, Math.max(Math.abs(CFG.zMin), Math.abs(CFG.zMax)));
function displayVal(rawV) {{
  if (activeViewMode === "Tiered Terrace Contour") {{
    const s = CFG.tierStep;
    return Math.round(rawV / s) * s;
  }}
  return rawV;
}}
function valToY(v) {{ return displayVal(v) * heightScale; }}
function yToVal(y) {{
  let v = y / heightScale;
  v = Math.max(CFG.zMin, Math.min(CFG.zMax, v));
  return CFG.snapInt ? Math.round(v) : Math.round(v * 100) / 100;
}}

function weightToColor(v) {{
  const c = new THREE.Color();
  if (v > 0.01) {{
    const t = Math.min(1, v / Math.max(0.001, CFG.zMax));
    c.setRGB(0.08 + 0.04 * t, 0.35 + 0.55 * t, 0.55 + 0.35 * t);
  }} else if (v < -0.01) {{
    const t = Math.min(1, Math.abs(v) / Math.max(0.001, Math.abs(CFG.zMin)));
    c.setRGB(0.35 + 0.60 * t, 0.16 + 0.12 * (1 - t), 0.22 - 0.10 * t);
  }} else {{
    c.setRGB(0.20, 0.26, 0.36);
  }}
  return c;
}}

function makeLabelSprite(text, accentHex, isActive) {{
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  canvas.width = 340;
  canvas.height = 72;

  ctx.fillStyle = isActive ? "rgba(14, 165, 233, 0.95)" : "rgba(15, 23, 42, 0.88)";
  ctx.strokeStyle = isActive ? "#ffffff" : accentHex;
  ctx.lineWidth = isActive ? 5 : 3;
  const r = 16, w = 328, h = 58, x = 6, y = 7;
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = isActive ? "#ffffff" : accentHex;
  ctx.fillRect(16, 19, 10, 34);

  ctx.fillStyle = isActive ? "#ffffff" : "#f8fafc";
  ctx.font = "bold 23px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
  ctx.textBaseline = "middle";
  const clipped = text.length > 20 ? text.slice(0, 19) + "…" : text;
  ctx.fillText(clipped, 34, 37);

  const tex = new THREE.CanvasTexture(canvas);
  tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({{ map: tex, transparent: true, depthTest: false }});
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(2.45, 0.52, 1);
  return sprite;
}}

const labelGroup = new THREE.Group();
scene.add(labelGroup);

function rebuildLabels(activeR, activeC) {{
  while (labelGroup.children.length > 0) {{
    const obj = labelGroup.children.pop();
    if (obj.material && obj.material.map) obj.material.map.dispose();
    if (obj.material) obj.material.dispose();
  }}

  for (let c = 0; c < nCols; c++) {{
    const x = colToX(c);
    const accent = COL_PALETTE[c % COL_PALETTE.length];
    const isAct = (c === activeC) || (c === CFG.hlCol);

    const spFront = makeLabelSprite(`${{c + 1}}. ${{CFG.cols[c]}}`, accent, isAct);
    spFront.position.set(x, 0.35, spanZ / 2 + 1.35);
    labelGroup.add(spFront);

    const spBack = makeLabelSprite(`${{c + 1}}. ${{CFG.cols[c]}}`, accent, isAct);
    spBack.position.set(x, 0.35, -spanZ / 2 - 1.35);
    labelGroup.add(spBack);
  }}

  for (let r = 0; r < nRows; r++) {{
    const z = rowToZ(r);
    const isAct = (r === activeR) || (r === CFG.hlRow);

    const spLeft = makeLabelSprite(`${{r + 1}}. ${{CFG.rows[r]}}`, "#f59e0b", isAct);
    spLeft.position.set(-spanX / 2 - 1.75, 0.25, z);
    labelGroup.add(spLeft);

    const spRight = makeLabelSprite(`${{r + 1}}. ${{CFG.rows[r]}}`, "#f59e0b", isAct);
    spRight.position.set(spanX / 2 + 1.75, 0.25, z);
    labelGroup.add(spRight);
  }}
}}

const geom = new THREE.BufferGeometry();
const positions = new Float32Array(nRows * nCols * 3);
const colors = new Float32Array(nRows * nCols * 3);
const indices = [];

for (let r = 0; r < nRows - 1; r++) {{
  for (let c = 0; c < nCols - 1; c++) {{
    const a = r * nCols + c;
    const b = a + 1;
    const d = (r + 1) * nCols + c;
    const e = d + 1;
    indices.push(a, d, b);
    indices.push(b, d, e);
  }}
}}

geom.setIndex(indices);
geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));

const surfMat = new THREE.MeshStandardMaterial({{
  vertexColors: true,
  roughness: 0.35,
  metalness: 0.12,
  side: THREE.DoubleSide,
  transparent: true,
  opacity: 0.90,
}});
const surfaceMesh = new THREE.Mesh(geom, surfMat);
scene.add(surfaceMesh);

const wireMat = new THREE.MeshBasicMaterial({{
  color: 0xf8fafc,
  wireframe: true,
  transparent: true,
  opacity: 0.22,
}});
const wireMesh = new THREE.Mesh(geom, wireMat);
scene.add(wireMesh);

const barGroup = new THREE.Group();
const barGeom = new THREE.BoxGeometry(colStep * 0.56, 1.0, rowStep * 0.56);
const barMeshes = [];

for (let r = 0; r < nRows; r++) {{
  for (let c = 0; c < nCols; c++) {{
    const mat = new THREE.MeshStandardMaterial({{
      color: 0x38bdf8,
      roughness: 0.32,
      metalness: 0.18,
    }});
    const bm = new THREE.Mesh(barGeom, mat);
    barGroup.add(bm);
    barMeshes.push(bm);
  }}
}}
scene.add(barGroup);

const nodeGroup = new THREE.Group();
const sphereGeom = new THREE.SphereGeometry(0.19, 16, 16);
const nodeMeshes = [];
const stemLines = [];

for (let r = 0; r < nRows; r++) {{
  for (let c = 0; c < nCols; c++) {{
    const colHex = COL_PALETTE[c % COL_PALETTE.length];
    const mat = new THREE.MeshStandardMaterial({{
      color: 0xffffff,
      emissive: new THREE.Color(colHex),
      emissiveIntensity: 0.45,
      roughness: 0.25,
    }});
    const m = new THREE.Mesh(sphereGeom, mat);
    m.userData = {{ r, c }};
    nodeGroup.add(m);
    nodeMeshes.push(m);

    const sGeom = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
    const sMat = new THREE.LineBasicMaterial({{ color: colHex, transparent: true, opacity: 0.42 }});
    const sLine = new THREE.Line(sGeom, sMat);
    nodeGroup.add(sLine);
    stemLines.push(sLine);
  }}
}}
scene.add(nodeGroup);

const crossGeom = new THREE.BufferGeometry().setFromPoints([
  new THREE.Vector3(), new THREE.Vector3(),
  new THREE.Vector3(), new THREE.Vector3(),
  new THREE.Vector3(), new THREE.Vector3(),
]);
const crossMat = new THREE.LineBasicMaterial({{ color: 0xfacc15, transparent: true, opacity: 0.92 }});
const crosshairLines = new THREE.LineSegments(crossGeom, crossMat);
crosshairLines.visible = false;
scene.add(crosshairLines);

function updateCrosshair(r, c) {{
  if (r < 0 || c < 0) {{
    crosshairLines.visible = false;
    return;
  }}
  const x = colToX(c);
  const z = rowToZ(r);
  const y = valToY(W[r][c]);
  const arr = crosshairLines.geometry.attributes.position.array;
  arr[0] = -spanX / 2 - 1.2; arr[1] = 0.03; arr[2] = z;
  arr[3] = spanX / 2 + 1.2;  arr[4] = 0.03; arr[5] = z;
  arr[6] = x; arr[7] = 0.03; arr[8] = -spanZ / 2 - 1.0;
  arr[9] = x; arr[10] = 0.03; arr[11] = spanZ / 2 + 1.0;
  arr[12] = x; arr[13] = Math.min(0, y) - 0.3; arr[14] = z;
  arr[15] = x; arr[16] = Math.max(0, y) + 0.6; arr[17] = z;
  crosshairLines.geometry.attributes.position.needsUpdate = true;
  crosshairLines.visible = true;
}}

function syncGeometry() {{
  const isBars = (activeViewMode === "3D Manhattan Bars");
  surfaceMesh.visible = !isBars;
  wireMesh.visible = !isBars;
  barGroup.visible = isBars;

  const posAttr = geom.attributes.position;
  const colAttr = geom.attributes.color;

  for (let r = 0; r < nRows; r++) {{
    const zPos = rowToZ(r);
    for (let c = 0; c < nCols; c++) {{
      const xPos = colToX(c);
      const rawV = W[r][c];
      const yPos = valToY(rawV);
      const idx = r * nCols + c;

      posAttr.setXYZ(idx, xPos, yPos, zPos);
      const col = weightToColor(rawV);

      if (c === CFG.hlCol || r === CFG.hlRow) {{
        col.offsetHSL(0, 0.08, 0.10);
      }}
      colAttr.setXYZ(idx, col.r, col.g, col.b);

      const handle = nodeMeshes[idx];
      handle.position.set(xPos, yPos, zPos);

      const sArr = stemLines[idx].geometry.attributes.position.array;
      sArr[0] = xPos; sArr[1] = 0;    sArr[2] = zPos;
      sArr[3] = xPos; sArr[4] = yPos; sArr[5] = zPos;
      stemLines[idx].geometry.attributes.position.needsUpdate = true;

      const bm = barMeshes[idx];
      const h = Math.max(0.06, Math.abs(yPos));
      bm.scale.set(1, h, 1);
      bm.position.set(xPos, yPos >= 0 ? h / 2 : -h / 2, zPos);
      bm.material.color.copy(col);
    }}
  }}
  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
  geom.computeVertexNormals();
}}

syncGeometry();
rebuildLabels(-1, -1);

let camTheta = 0.68;
let camPhi = 0.90;
let camRadius = 23.5;
const camTarget = new THREE.Vector3(0, 0.3, 0);

function updateCamera() {{
  camPhi = Math.max(0.12, Math.min(Math.PI - 0.15, camPhi));
  camRadius = Math.max(8.0, Math.min(60.0, camRadius));
  camera.position.set(
    camTarget.x + camRadius * Math.sin(camPhi) * Math.sin(camTheta),
    camTarget.y + camRadius * Math.cos(camPhi),
    camTarget.z + camRadius * Math.sin(camPhi) * Math.cos(camTheta)
  );
  camera.lookAt(camTarget);
}}
updateCamera();

function refreshModeButtons() {{
  document.getElementById("modeTerrainBtn").className = "btn " + (activeViewMode === "Smooth Terrain Surface" ? "btn-active" : "btn-sec");
  document.getElementById("modeBarsBtn").className    = "btn " + (activeViewMode === "3D Manhattan Bars" ? "btn-active" : "btn-sec");
  document.getElementById("modeTierBtn").className    = "btn " + (activeViewMode === "Tiered Terrace Contour" ? "btn-active" : "btn-sec");
}}
refreshModeButtons();

document.getElementById("modeTerrainBtn").addEventListener("click", () => {{ activeViewMode = "Smooth Terrain Surface"; refreshModeButtons(); syncGeometry(); }});
document.getElementById("modeBarsBtn").addEventListener("click", () => {{ activeViewMode = "3D Manhattan Bars"; refreshModeButtons(); syncGeometry(); }});
document.getElementById("modeTierBtn").addEventListener("click", () => {{ activeViewMode = "Tiered Terrace Contour"; refreshModeButtons(); syncGeometry(); }});

document.getElementById("camIsoBtn").addEventListener("click", () => {{ camTheta = 0.68; camPhi = 0.90; camRadius = 23.5; updateCamera(); }});
document.getElementById("camTopBtn").addEventListener("click", () => {{ camTheta = 0.001; camPhi = 0.14; camRadius = 25.0; updateCamera(); }});
document.getElementById("camFrontBtn").addEventListener("click", () => {{ camTheta = 0.0; camPhi = 1.32; camRadius = 23.5; updateCamera(); }});

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
const dragPlane = new THREE.Plane();
const dragIntersect = new THREE.Vector3();

let hoveredNode = null;
let draggingNode = null;
let isOrbiting = false;
let prevMouse = {{ x: 0, y: 0 }};
let lastBadgeKey = "-1,-1";

const readout = document.getElementById("readout");
const domEl = renderer.domElement;

function updatePointer(e) {{
  const rect = domEl.getBoundingClientRect();
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
}}

function formatReadout(r, c, pulling) {{
  const val = W[r][c];
  const colColor = COL_PALETTE[c % COL_PALETTE.length];
  const tag = pulling ? "PULLING" : "CELL";
  const sign = val > 0 ? "+" : "";
  readout.innerHTML =
    `<strong>${{tag}} (R${{r+1}}, C${{c+1}}):</strong> ` +
    `<span style="color:#f59e0b; font-weight:700;">${{CFG.rows[r]}}</span> &rarr; ` +
    `<span style="color:${{colColor}}; font-weight:700;">${{CFG.cols[c]}}</span> = ` +
    `<strong style="color:#34d399; font-size:13.5px;">${{sign}}${{val.toFixed(2)}}</strong>`;

  const bKey = `${{r}},${{c}}`;
  if (bKey !== lastBadgeKey) {{
    lastBadgeKey = bKey;
    rebuildLabels(r, c);
  }}
  updateCrosshair(r, c);
}}

domEl.addEventListener("contextmenu", e => e.preventDefault());

domEl.addEventListener("pointerdown", e => {{
  updatePointer(e);
  prevMouse = {{ x: e.clientX, y: e.clientY }};

  if (e.button === 2 || e.shiftKey) {{
    isOrbiting = true;
    domEl.classList.add("orbiting");
    return;
  }}

  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(nodeMeshes);
  if (hits.length > 0) {{
    draggingNode = hits[0].object;
    domEl.classList.add("pulling");

    const camDir = new THREE.Vector3();
    camera.getWorldDirection(camDir);
    camDir.y = 0;
    if (camDir.lengthSq() < 1e-5) camDir.set(0, 0, 1);
    camDir.normalize();
    dragPlane.setFromNormalAndCoplanarPoint(camDir, draggingNode.position);

    const {{ r, c }} = draggingNode.userData;
    formatReadout(r, c, true);
  }} else {{
    isOrbiting = true;
    domEl.classList.add("orbiting");
  }}
}});

window.addEventListener("pointermove", e => {{
  if (isOrbiting) {{
    const dx = e.clientX - prevMouse.x;
    const dy = e.clientY - prevMouse.y;
    prevMouse = {{ x: e.clientX, y: e.clientY }};
    camTheta -= dx * 0.0075;
    camPhi -= dy * 0.0075;
    updateCamera();
    return;
  }}

  updatePointer(e);
  raycaster.setFromCamera(pointer, camera);

  if (draggingNode) {{
    if (raycaster.ray.intersectPlane(dragPlane, dragIntersect)) {{
      const {{ r, c }} = draggingNode.userData;
      const newCenterVal = yToVal(dragIntersect.y);
      const delta = newCenterVal - W[r][c];
      const rad = CFG.brushRadius;

      if (rad <= 0) {{
        W[r][c] = newCenterVal;
      }} else {{
        for (let dr = -rad; dr <= rad; dr++) {{
          for (let dc = -rad; dc <= rad; dc++) {{
            const rr = r + dr;
            const cc = c + dc;
            if (rr >= 0 && rr < nRows && cc >= 0 && cc < nCols) {{
              const dist2 = dr * dr + dc * dc;
              if (dist2 <= rad * rad) {{
                const falloff = Math.exp(-dist2 / (0.65 * rad * rad));
                const updated = Math.max(CFG.zMin, Math.min(CFG.zMax, W[rr][cc] + delta * falloff));
                W[rr][cc] = CFG.snapInt ? Math.round(updated) : Math.round(updated * 100) / 100;
              }}
            }}
          }}
        }}
      }}
      syncGeometry();
      formatReadout(r, c, true);
    }}
    return;
  }}

  const hits = raycaster.intersectObjects(nodeMeshes);
  if (hoveredNode && hoveredNode !== (hits[0]?.object)) {{
    hoveredNode.scale.set(1, 1, 1);
    const oldC = hoveredNode.userData.c;
    hoveredNode.material.emissive.set(COL_PALETTE[oldC % COL_PALETTE.length]);
    hoveredNode = null;
  }}
  if (hits.length > 0) {{
    hoveredNode = hits[0].object;
    hoveredNode.scale.set(1.6, 1.6, 1.6);
    hoveredNode.material.emissive.setHex(0xfacc15);
    const {{ r, c }} = hoveredNode.userData;
    formatReadout(r, c, false);
  }} else if (lastBadgeKey !== "-1,-1") {{
    lastBadgeKey = "-1,-1";
    rebuildLabels(-1, -1);
    updateCrosshair(-1, -1);
  }}
}});

window.addEventListener("pointerup", () => {{
  if (draggingNode) {{
    const {{ r, c }} = draggingNode.userData;
    formatReadout(r, c, false);
  }}
  draggingNode = null;
  isOrbiting = false;
  domEl.classList.remove("pulling", "orbiting");
}});

domEl.addEventListener("wheel", e => {{
  e.preventDefault();
  camRadius += e.deltaY * 0.016;
  updateCamera();
}}, {{ passive: false }});

document.getElementById("copyJsonBtn").addEventListener("click", () => {{
  const txt = JSON.stringify(W);
  navigator.clipboard.writeText(txt).then(() => {{
    readout.innerHTML = `<strong style="color:#34d399;">Copied sculpted 2D matrix JSON!</strong> Paste into the Sync box below to apply across all tabs.`;
  }});
}});

document.getElementById("dlCsvBtn").addEventListener("click", () => {{
  const totalCols = Math.max(1 + nCols, 4);
  const lines = [];
  const r0 = new Array(totalCols).fill(""); r0[0] = CFG.slug.toUpperCase() + "_SCULPTED";
  const r1 = new Array(totalCols).fill(""); r1[0] = String(nRows); r1[1] = String(nCols); r1[2] = "1"; r1[3] = "1";
  const r2 = new Array(totalCols).fill("");
  for (let c = 0; c < nCols; c++) r2[1 + c] = CFG.cols[c];
  lines.push(r0.join(","), r1.join(","), r2.join(","));
  for (let r = 0; r < nRows; r++) {{
    const rowArr = new Array(totalCols).fill("");
    rowArr[0] = CFG.rows[r];
    for (let c = 0; c < nCols; c++) rowArr[1 + c] = String(W[r][c]);
    lines.push(rowArr.join(","));
  }}
  const ts = new Date().toISOString().slice(0,19).replace(/[:T]/g, "-");
  const blob = new Blob([lines.join("\\n")], {{ type: "text/csv" }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = `${{CFG.slug}}_3d_sculpted_${{ts}}.csv`; a.click();
  URL.revokeObjectURL(url);
}});

window.addEventListener("resize", () => {{
  camera.aspect = wrap.clientWidth / wrap.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(wrap.clientWidth, wrap.clientHeight);
}});

function animate() {{
  requestAnimationFrame(animate);
  renderer.render(scene, camera);
}}
animate();
</script>
</body>
</html>"""


# -----------------------------------------------------------------------------
# Initialize Sidebar State Keys Safely Before Widgets Render
# -----------------------------------------------------------------------------
if "cfg_norm_mode" not in st.session_state:
    st.session_state["cfg_norm_mode"] = NORM_OPTIONS[0]
if "cfg_activation" not in st.session_state:
    st.session_state["cfg_activation"] = ACTIVATION_OPTIONS[0]
if "cfg_gain" not in st.session_state:
    st.session_state["cfg_gain"] = 1.75
if "cfg_input_domain" not in st.session_state:
    st.session_state["cfg_input_domain"] = INPUT_DOMAIN_OPTIONS[0]
if "cfg_use_gemini" not in st.session_state:
    st.session_state["cfg_use_gemini"] = bool(os.environ.get("GOOGLE_API_KEY"))
if "cfg_voice_persona" not in st.session_state:
    st.session_state["cfg_voice_persona"] = VOICE_PERSONA_OPTIONS[0]
if "cfg_speech_rate" not in st.session_state:
    st.session_state["cfg_speech_rate"] = 1.00
if "cfg_speech_pitch" not in st.session_state:
    st.session_state["cfg_speech_pitch"] = 1.02
if "cfg_auto_speak" not in st.session_state:
    st.session_state["cfg_auto_speak"] = True
if "voice_speak_trigger_id" not in st.session_state:
    st.session_state["voice_speak_trigger_id"] = 0
if "voice_active_text" not in st.session_state:
    st.session_state["voice_active_text"] = ""
if "cfg_layout_mode" not in st.session_state:
    st.session_state["cfg_layout_mode"] = "Expanded Full-Width Workspace"
if "cfg_chart_height" not in st.session_state:
    st.session_state["cfg_chart_height"] = 660

if "pending_recipe_load" in st.session_state:
    rec_data = st.session_state.pop("pending_recipe_load")
    if rec_data.get("norm_mode") in NORM_OPTIONS:
        st.session_state["cfg_norm_mode"] = rec_data["norm_mode"]
    if rec_data.get("activation_fn") in ACTIVATION_OPTIONS:
        st.session_state["cfg_activation"] = rec_data["activation_fn"]
    if "gain" in rec_data:
        st.session_state["cfg_gain"] = float(np.clip(rec_data["gain"], 0.25, 5.0))
    if rec_data.get("input_domain") in INPUT_DOMAIN_OPTIONS:
        st.session_state["cfg_input_domain"] = rec_data["input_domain"]
    st.session_state["pending_recipe_sliders"] = rec_data.get("sliders", {})
    if "output_goals" in rec_data:
        st.session_state["pending_recipe_goals"] = rec_data["output_goals"]
    if "locked_rows" in rec_data:
        st.session_state["pending_locked_rows"] = rec_data["locked_rows"]
    if "reg_strength" in rec_data:
        st.session_state["cfg_reg_strength"] = float(np.clip(rec_data["reg_strength"], 0.0, 0.25))


# -----------------------------------------------------------------------------
# Header Banner
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <p class="hero-title">🧠 General-Purpose Neural Matrix &amp; 3D Clustering Decision Studio</p>
        <p class="hero-sub">Full-Width Interactive Visuals &bull; 3D Cluster Constellations &amp; Dendrograms &bull; Voice Executive Copilot &bull; Persistent Audit Log</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Sidebar: Universal CSV Loader, Viewport Size, Voice Studio & Neural Settings
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Universal Matrix CSV Source")
    local_csvs = discover_local_csvs()
    source_options = ["Upload CSV File..."] + [f"Sample: {k}" for k in SAMPLE_SCENARIOS.keys()] + [f"Local: {fn}" for fn in local_csvs] + ["Create Blank Custom Matrix"]
    selected_source_mode = st.selectbox("Select Matrix Source", source_options, index=0)

    uploaded_csv = None
    custom_blank_bytes = None
    source_label = ""

    if selected_source_mode == "Upload CSV File...":
        uploaded_csv = st.file_uploader(
            "Upload Any Structured Matrix (.csv)",
            type=["csv"],
            help="Format: (2,1)=N_rows, (2,2)=N_cols, Row 3 cols 2..=Col labels, Col 1 rows 4..=Row labels, (4,2)..=Numeric weights.",
        )
        if uploaded_csv is not None:
            source_label = uploaded_csv.name
    elif selected_source_mode.startswith("Sample: "):
        source_label = selected_source_mode.replace("Sample: ", "", 1)
    elif selected_source_mode.startswith("Sample: "):
    raw_bytes = SAMPLE_SCENARIOS[source_label].encode("utf-8")
elif selected_source_mode.startswith("Local: "):
        fname = selected_source_mode.replace("Local: ", "", 1)
        source_label = fname
    else:
        bc1, bc2 = st.columns(2)
        with bc1:
            blank_r = st.number_input("Rows", min_value=2, max_value=50, value=6, step=1)
        with bc2:
            blank_c = st.number_input("Cols", min_value=2, max_value=30, value=4, step=1)
        blank_tag = st.text_input("Model Name Tag", value="CUSTOM_MODEL")
        custom_blank_bytes = build_generic_template_csv(int(blank_r), int(blank_c), blank_tag).encode("utf-8")
        source_label = f"{slugify(blank_tag)}_{int(blank_r)}x{int(blank_c)}.csv"

    st.download_button(
        label="📥 Download Blank CSV Template (6×4)",
        data=build_generic_template_csv(6, 4, "TEMPLATE_MODEL"),
        file_name="structured_matrix_template_6x4.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.divider()
    st.header("2. 🖥️ Viewport & Chart Size")
    layout_mode = st.radio(
        "Workspace Layout",
        ["Expanded Full-Width Workspace", "Split Side-by-Side Workspace"],
        key="cfg_layout_mode",
        help="Expanded Full-Width puts sliders in a collapsible top drawer so 3D graphs span the full screen.",
    )
    chart_height = st.slider(
        "3D & Visual Chart Height (px)",
        min_value=480,
        max_value=960,
        step=40,
        key="cfg_chart_height",
    )

    st.divider()
    st.header("3. 🎙️ Voice Input & Output Settings")
    voice_persona = st.selectbox(
        "Preferred Executive Voice",
        VOICE_PERSONA_OPTIONS,
        key="cfg_voice_persona",
    )
    vc1, vc2 = st.columns(2)
    with vc1:
        speech_rate = st.slider("Pace (Rate)", 0.80, 1.35, step=0.05, key="cfg_speech_rate")
    with vc2:
        speech_pitch = st.slider("Warmth (Pitch)", 0.85, 1.20, step=0.02, key="cfg_speech_pitch")
    auto_speak_replies = st.checkbox(
        "Auto-Speak AI Replies & Stories",
        key="cfg_auto_speak",
    )

    st.divider()
    st.header("4. Recipe JSON Import")
    uploaded_recipe = st.file_uploader("Import Saved Recipe (.json)", type=["json"], key="recipe_json_up")
    if uploaded_recipe is not None:
        try:
            parsed_recipe = json.load(uploaded_recipe)
            if st.button("Apply Recipe & Sync Sliders", use_container_width=True):
                st.session_state["pending_recipe_load"] = parsed_recipe
                st.session_state.pop("last_inverse_solution", None)
                st.rerun()
        except Exception as rec_err:
            st.error(f"Invalid recipe JSON: {rec_err}")

    st.divider()
    st.header("5. Neural & AI Copilot Settings")
    norm_mode = st.radio(
        "Weight Normalization",
        NORM_OPTIONS,
        key="cfg_norm_mode",
    )
    activation_fn = st.selectbox(
        "Neuron Activation Function",
        ACTIVATION_OPTIONS,
        key="cfg_activation",
    )
    gain = st.slider(
        "Synaptic Sensitivity Gain (β)",
        0.25, 5.00,
        step=0.25,
        key="cfg_gain",
    )
    input_domain = st.radio(
        "Input Slider Range",
        INPUT_DOMAIN_OPTIONS,
        key="cfg_input_domain",
    )
    use_gemini_ai = st.checkbox(
        "Enable Gemini 3.5 Flash-Lite Narrative & Q&A",
        key="cfg_use_gemini",
    )

# -----------------------------------------------------------------------------
# Load & Validate Active CSV
# -----------------------------------------------------------------------------
raw_bytes = None
if selected_source_mode == "Upload CSV File...":
    if uploaded_csv is not None:
        raw_bytes = uploaded_csv.getvalue()
    else:
        st.info(
            "👆 **Upload any structured matrix CSV** in the left sidebar (or choose a local CSV from `~/ai-projects` or **Create Blank Custom Matrix**).\n\n"
            "**Expected CSV Layout (1-indexed):**\n"
            "- **Cell `(1,1)`**: Model header tag\n"
            "- **Cell `(2,1)`**: Number of input rows (`N_rows`) &nbsp;|&nbsp; **Cell `(2,2)`**: Number of output columns (`N_cols`)\n"
            "- **Row 3 (`(3,2)` to `(3, 1+N_cols)`)**: Output column names\n"
            "- **Column 1 (`(4,1)` to `(3+N_rows, 1)`)**: Input row names\n"
            "- **Cells `(4,2)` to `(3+N_rows, 1+N_cols)`**: Numeric weight values"
        )
        st.stop()
elif selected_source_mode.startswith("Local: "):
    fpath = os.path.join(PROJECTS_DIR, source_label)
    with open(fpath, "rb") as f:
        raw_bytes = f.read()
else:
    raw_bytes = custom_blank_bytes

try:
    header_tag, n_rows, n_cols, parsed_row_labels, parsed_col_labels, W_csv_orig, meta_tail = parse_structured_matrix_csv(raw_bytes)
except Exception as parse_err:
    st.error(f"Could not parse `{source_label}`: {parse_err}")
    st.stop()

file_slug = slugify(source_label, fallback="matrix")
tag_slug = slugify(header_tag, fallback="model")
model_slug = file_slug if file_slug != "matrix" else tag_slug

model_state_key = f"model_struct_{source_label}_{n_rows}x{n_cols}"
if model_state_key not in st.session_state:
    st.session_state[model_state_key] = {
        "row_labels": list(parsed_row_labels),
        "col_labels": list(parsed_col_labels),
        "W": W_csv_orig.copy(),
    }
    append_experiment_log(
        model_slug=model_slug,
        event_type="CSV_LOADED",
        summary=f"Loaded '{source_label}' ({n_rows} rows x {n_cols} cols, tag='{header_tag}').",
    )

active_struct = st.session_state[model_state_key]
row_labels = active_struct["row_labels"]
col_labels = active_struct["col_labels"]
W_raw = active_struct["W"]
n_rows, n_cols = W_raw.shape

is_matrix_modified = (
    W_raw.shape != W_csv_orig.shape
    or not np.allclose(W_raw, W_csv_orig, atol=1e-9)
    or row_labels != parsed_row_labels
    or col_labels != parsed_col_labels
)
W_norm = normalize_weights(W_raw, norm_mode)

# Top KPI Strip
k1, k2, k3, k4 = st.columns(4)
k1.metric("Active Model", header_tag, delta="Modified in Session" if is_matrix_modified else None)
k2.metric("Input Factors (Rows)", f"{n_rows}")
k3.metric("Output Targets (Cols)", f"{n_cols}")
k4.metric("Raw Weight Span", f"[{np.min(W_raw):.1f}, {np.max(W_raw):.1f}]")

jsonl_log_path, md_log_path = get_log_paths(model_slug)
st.caption(f"Source: **`{source_label}`** &bull; Session Audit Log: **`{jsonl_log_path}`**")

# -----------------------------------------------------------------------------
# Slider Initialization & Layout Mode (Expanded Full-Width vs. Split)
# -----------------------------------------------------------------------------
in_min, in_max = (-1.0, 1.0) if input_domain.startswith("[-1.0") else (0.0, 1.0)
in_span = max(1e-6, float(in_max - in_min))
in_default = 0.0 if in_min < 0 else 0.5

if "pending_slider_updates" in st.session_state:
    updates = st.session_state.pop("pending_slider_updates")
    for idx, new_val in updates.items():
        st.session_state[f"row_slider_{model_slug}_{idx}"] = float(np.clip(new_val, in_min, in_max))

if "pending_recipe_sliders" in st.session_state:
    slider_map = st.session_state.pop("pending_recipe_sliders")
    matched = 0
    for idx, lbl in enumerate(row_labels):
        if lbl in slider_map:
            st.session_state[f"row_slider_{model_slug}_{idx}"] = float(np.clip(slider_map[lbl], in_min, in_max))
            matched += 1
    if matched == 0 and slider_map:
        st.warning("Imported recipe row labels did not match the current CSV row labels.")

for r_idx in range(n_rows):
    skey = f"row_slider_{model_slug}_{r_idx}"
    if skey not in st.session_state:
        st.session_state[skey] = in_default

input_values = np.zeros(n_rows, dtype=float)
log_snap_clicked = False

if layout_mode == "Expanded Full-Width Workspace":
    with st.expander("🎛️ Row Input Sliders & Quick Controls (Click to Expand / Collapse)", expanded=False):
        rc1, rc2, rc3, _ = st.columns([1, 1, 1, 3])
        with rc1:
            if st.button("Reset Sliders", use_container_width=True, key="exp_reset"):
                for idx in range(n_rows):
                    st.session_state[f"row_slider_{model_slug}_{idx}"] = in_default
                st.rerun()
        with rc2:
            if st.button("Randomize", use_container_width=True, key="exp_rand"):
                rng = np.random.default_rng()
                for idx in range(n_rows):
                    st.session_state[f"row_slider_{model_slug}_{idx}"] = round(float(rng.uniform(in_min, in_max)), 2)
                st.rerun()
        with rc3:
            log_snap_clicked = st.button("📌 Log Slider State", use_container_width=True, key="exp_log")

        grid_cols = st.columns(4)
        for r_idx, r_label in enumerate(row_labels):
            key = f"row_slider_{model_slug}_{r_idx}"
            with grid_cols[r_idx % 4]:
                val = st.slider(
                    f"{r_idx + 1}. {r_label}",
                    min_value=float(in_min),
                    max_value=float(in_max),
                    value=float(np.clip(st.session_state[key], in_min, in_max)),
                    step=0.05,
                    key=key,
                )
                input_values[r_idx] = val
    analysis_container = st.container()
else:
    col_sliders, col_analysis = st.columns([0.95, 1.85], gap="large")
    with col_sliders:
        st.subheader("🎛️ Row Input Sliders")
        rc1, rc2, rc3 = st.columns([1, 1, 1])
        with rc1:
            if st.button("Reset", use_container_width=True, key="spl_reset"):
                for idx in range(n_rows):
                    st.session_state[f"row_slider_{model_slug}_{idx}"] = in_default
                st.rerun()
        with rc2:
            if st.button("Randomize", use_container_width=True, key="spl_rand"):
                rng = np.random.default_rng()
                for idx in range(n_rows):
                    st.session_state[f"row_slider_{model_slug}_{idx}"] = round(float(rng.uniform(in_min, in_max)), 2)
                st.rerun()
        with rc3:
            log_snap_clicked = st.button("📌 Log State", use_container_width=True, key="spl_log")

        with st.container(height=int(chart_height)):
            for r_idx, r_label in enumerate(row_labels):
                key = f"row_slider_{model_slug}_{r_idx}"
                val = st.slider(
                    f"{r_idx + 1}. {r_label}",
                    min_value=float(in_min),
                    max_value=float(in_max),
                    value=float(np.clip(st.session_state[key], in_min, in_max)),
                    step=0.05,
                    key=key,
                )
                input_values[r_idx] = val
    analysis_container = col_analysis

y_out = forward_neural_pass(input_values, W_norm, activation_fn, gain=float(gain))

if log_snap_clicked:
    append_experiment_log(
        model_slug=model_slug,
        event_type="MANUAL_SNAPSHOT",
        summary="Recorded manual slider configuration snapshot.",
        inputs_dict={row_labels[i]: round(float(input_values[i]), 4) for i in range(n_rows)},
        outputs_dict={col_labels[i]: round(float(y_out[i]), 4) for i in range(n_cols)},
    )
    st.toast("Saved current slider snapshot to session log!", icon="📌")

with analysis_container:
    tab_copilot, tab_cluster, tab_sculpt, tab_3d, tab_inv, tab_live, tab_weights, tab_adv, tab_logs = st.tabs([
        "🎙️ Voice & AI Copilot",
        "🧬 3D Clustering & Dendrograms",
        "🏔️ 3D Sculptable Heatmap",
        "🌐 20×20 What-If",
        "🎯 Inverse Optimizer",
        "📊 Live & Tornado",
        "✏️ Matrix & CSV",
        "🚀 Strategy & Stress-Test Suite",
        "📜 History Log",
    ])

    # -------------------------------------------------------------------------
    # TAB 1: VOICE-OPERATED EXECUTIVE AI STORYTELLER & Q&A COPILOT
    # -------------------------------------------------------------------------
    with tab_copilot:
        story_key = f"matrix_story_{model_slug}_{n_rows}x{n_cols}_{is_matrix_modified}"
        if story_key not in st.session_state:
            topo = analyze_matrix_topology(header_tag, row_labels, col_labels, W_raw, W_norm)
            initial_story = generate_english_relationship_story(topo, use_gemini=False)
            st.session_state[story_key] = initial_story
            append_experiment_log(
                model_slug=model_slug,
                event_type="STRUCTURAL_STORY",
                summary="Generated initial structural matrix relationship report.",
                narrative_text=initial_story,
            )

        if not st.session_state["voice_active_text"]:
            st.session_state["voice_active_text"] = st.session_state[story_key]

        voice_html = build_voice_console_html(
            text_to_speak=st.session_state["voice_active_text"],
            speak_trigger_id=st.session_state["voice_speak_trigger_id"],
            auto_speak=bool(auto_speak_replies),
            voice_persona=voice_persona,
            speech_rate=float(speech_rate),
            speech_pitch=float(speech_pitch),
        )
        components.html(voice_html, height=112, scrolling=False)

        st.subheader(f"1. Executive Relationship Story — `{header_tag}`")
        sb1, sb2, sb3 = st.columns([1.3, 1.0, 0.9])
        with sb1:
            if st.button("📖 Generate / Refresh Executive Story", type="primary", use_container_width=True):
                with st.spinner("Analyzing matrix relationships and generating executive report..."):
                    topo = analyze_matrix_topology(header_tag, row_labels, col_labels, W_raw, W_norm)
                    story_txt = generate_english_relationship_story(topo, use_gemini=bool(use_gemini_ai))
                    st.session_state[story_key] = story_txt
                    st.session_state["voice_active_text"] = story_txt
                    st.session_state["voice_speak_trigger_id"] += 1
                    append_experiment_log(
                        model_slug=model_slug,
                        event_type="AI_EXECUTIVE_STORY",
                        summary="Generated AI executive relationship story.",
                        narrative_text=story_txt,
                    )
                    st.rerun()
        with sb2:
            if st.button("🔊 Read Story Aloud Now", use_container_width=True):
                st.session_state["voice_active_text"] = st.session_state[story_key]
                st.session_state["voice_speak_trigger_id"] += 1
                st.rerun()
        with sb3:
            if st.button("📌 Log Story Snapshot", use_container_width=True):
                append_experiment_log(
                    model_slug=model_slug,
                    event_type="STORY_BOOKMARK",
                    summary="Manually logged executive relationship story.",
                    narrative_text=st.session_state[story_key],
                )
                st.toast("Logged executive story!", icon="📌")

        st.markdown(f'<div class="story-card">{st.session_state[story_key]}</div>', unsafe_allow_html=True)

        st.divider()
        st.subheader("2. Ask the Matrix by Voice or Text")
        st.caption(
            f"Click **🎙️ Dictate Question** above or type below using your matrix labels "
            f"(e.g., *\"Reduce {col_labels[0]} while keeping {row_labels[0]} fixed\"*)."
        )

        ex1, ex2, ex3 = st.columns(3)
        sample_q1 = f"Reduce {col_labels[0]} while keeping {row_labels[0]} fixed"
        sample_q2 = f"Maximize {col_labels[-1]} and reduce {col_labels[0]}"
        sample_q3 = f"Which levers control {col_labels[0]} the most?"

        clicked_sample = None
        if ex1.button(f"💡 {sample_q1}", use_container_width=True):
            clicked_sample = sample_q1
        if ex2.button(f"💡 {sample_q2}", use_container_width=True):
            clicked_sample = sample_q2
        if ex3.button(f"💡 {sample_q3}", use_container_width=True):
            clicked_sample = sample_q3

        chat_key = f"exec_chat_{model_slug}"
        if chat_key not in st.session_state:
            st.session_state[chat_key] = []

        user_prompt = st.chat_input("Ask a question or give an optimization instruction...")
        active_query = clicked_sample or user_prompt

        if active_query:
            st.session_state[chat_key].append({"role": "user", "content": active_query})
            with st.spinner("Translating request and running optimization..."):
                result_bundle = interpret_executive_query(
                    user_query=active_query,
                    row_labels=row_labels,
                    col_labels=col_labels,
                    input_values=input_values,
                    y_out=y_out,
                    W_raw=W_raw,
                    W_norm=W_norm,
                    in_min=in_min,
                    in_max=in_max,
                    activation_fn=activation_fn,
                    gain=float(gain),
                    use_gemini=bool(use_gemini_ai),
                )
            st.session_state[chat_key].append({
                "role": "assistant",
                "content": result_bundle["answer"],
                "has_solution": result_bundle.get("has_solution", False),
                "opt_x": result_bundle.get("opt_x"),
            })
            st.session_state["voice_active_text"] = result_bundle["answer"]
            st.session_state["voice_speak_trigger_id"] += 1

            logged_in = (
                {row_labels[i]: round(float(result_bundle["opt_x"][i]), 4) for i in range(n_rows)}
                if result_bundle.get("has_solution") and result_bundle.get("opt_x") is not None
                else {row_labels[i]: round(float(input_values[i]), 4) for i in range(n_rows)}
            )
            logged_out = (
                {col_labels[i]: round(float(result_bundle["opt_y"][i]), 4) for i in range(n_cols)}
                if result_bundle.get("has_solution") and result_bundle.get("opt_y") is not None
                else {col_labels[i]: round(float(y_out[i]), 4) for i in range(n_cols)}
            )
            append_experiment_log(
                model_slug=model_slug,
                event_type="COPILOT_QUERY",
                summary=f"Q: {active_query}",
                inputs_dict=logged_in,
                outputs_dict=logged_out,
                narrative_text=result_bundle["answer"],
            )

            if result_bundle.get("has_solution") and result_bundle.get("auto_apply"):
                opt_arr = result_bundle["opt_x"]
                st.session_state["pending_slider_updates"] = {i: float(opt_arr[i]) for i in range(n_rows)}
            st.rerun()

        for msg_idx, msg in enumerate(st.session_state[chat_key]):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    mc1, mc2 = st.columns([0.8, 1.4])
                    with mc1:
                        if st.button("🔊 Listen", key=f"speak_msg_{msg_idx}"):
                            st.session_state["voice_active_text"] = msg["content"]
                            st.session_state["voice_speak_trigger_id"] += 1
                            st.rerun()
                    if msg.get("has_solution") and msg.get("opt_x") is not None:
                        with mc2:
                            if st.button("✨ Apply Recommended Sliders", key=f"apply_chat_sol_{msg_idx}"):
                                opt_arr = msg["opt_x"]
                                st.session_state["pending_slider_updates"] = {i: float(opt_arr[i]) for i in range(n_rows)}
                                st.rerun()

    # -------------------------------------------------------------------------
    # TAB 2: 3D ROTATABLE CLUSTERING, DENDROGRAMS & OUTLIER TOPOLOGY
    # -------------------------------------------------------------------------
    with tab_cluster:
        cam_reset_key = f"cl_cam_ver_{model_slug}"
        if cam_reset_key not in st.session_state:
            st.session_state[cam_reset_key] = 0

        cl_hdr1, cl_hdr2, cl_hdr3 = st.columns([2.1, 0.85, 0.85])
        with cl_hdr1:
            st.subheader("🧬 3D Rotatable Cluster Constellations, Dendrograms & Outlier Explorer")
        with cl_hdr2:
            if st.button("🎯 Reset 3D Views", use_container_width=True, key=f"rst_cl_{model_slug}", help="Snap all 3D constellations, dendrograms, and biplots back to default isometric framing and clear cluster filters."):
                st.session_state[cam_reset_key] += 1
                st.session_state.pop(f"spot_row_cl_{model_slug}", None)
                st.session_state.pop(f"spot_col_cl_{model_slug}", None)
                st.rerun()
        with cl_hdr3:
            log_cluster_clicked = st.button("📌 Log Clustering", use_container_width=True, key=f"log_cl_{model_slug}")
        cam_ver = st.session_state[cam_reset_key]

        cc1, cc2, cc3, cc4 = st.columns([1.25, 1.15, 0.95, 0.95])
        with cc1:
            sim_metric = st.selectbox(
                "Similarity / Distance Metric",
                [
                    "Cosine Similarity (Directional Effect)",
                    "Pearson Correlation (Pattern Shape)",
                    "Euclidean Distance (Magnitude & Sign)",
                ],
                key=f"cl_metric_{model_slug}",
            )
        with cc2:
            cluster_radius = st.slider(
                "Clustering Radius Threshold (R)",
                min_value=0.05,
                max_value=0.95,
                value=0.35,
                step=0.05,
                key=f"cl_radius_{model_slug}",
            )
        with cc3:
            outlier_z_thresh = st.slider(
                "Outlier Sensitivity (Z)",
                min_value=0.8,
                max_value=3.0,
                value=1.5,
                step=0.1,
                key=f"cl_z_{model_slug}",
            )
        with cc4:
            show_radius_halos = st.checkbox(
                "Show 3D Radius Spheres",
                value=True,
                key=f"cl_halos_{model_slug}",
            )

        row_cl = compute_matrix_clustering(W_norm, row_labels, sim_metric, cluster_radius, outlier_z=outlier_z_thresh)
        col_cl = compute_matrix_clustering(W_norm.T, col_labels, sim_metric, cluster_radius, outlier_z=outlier_z_thresh)

        n_row_clusters = int(len(set(row_cl["cluster_ids"])))
        n_col_clusters = int(len(set(col_cl["cluster_ids"])))
        n_row_outliers = int(np.sum(row_cl["is_outlier"]))
        n_col_outliers = int(np.sum(col_cl["is_outlier"]))

        if log_cluster_clicked:
            row_groups_summary = {
                f"Cluster #{cid}": [row_labels[i] for i in range(n_rows) if row_cl["cluster_ids"][i] == cid]
                for cid in sorted(set(row_cl["cluster_ids"]))
            }
            col_groups_summary = {
                f"Group #{cid}": [col_labels[i] for i in range(n_cols) if col_cl["cluster_ids"][i] == cid]
                for cid in sorted(set(col_cl["cluster_ids"]))
            }
            row_out_list = [row_labels[i] for i in range(n_rows) if row_cl["is_outlier"][i]]
            col_out_list = [col_labels[i] for i in range(n_cols) if col_cl["is_outlier"][i]]
            cl_narrative = (
                f"**Metric:** `{sim_metric}` | **Clustering Radius:** `R = {cluster_radius:.2f}`\n\n"
                f"- **Input Row Clusters ({n_row_clusters}):** `{json.dumps(row_groups_summary)}`\n"
                f"- **Input Row Outliers ({n_row_outliers}):** `{row_out_list or 'None'}`\n"
                f"- **Output Column Clusters ({n_col_clusters}):** `{json.dumps(col_groups_summary)}`\n"
                f"- **Output Column Outliers ({n_col_outliers}):** `{col_out_list or 'None'}`"
            )
            append_experiment_log(
                model_slug=model_slug,
                event_type="CLUSTERING_ANALYSIS",
                summary=f"Clustered {n_rows} rows into {n_row_clusters} groups & {n_cols} cols into {n_col_clusters} groups (R={cluster_radius:.2f}).",
                narrative_text=cl_narrative,
            )
            st.toast("Saved clustering & outlier report to session log!", icon="📌")

        ck1, ck2, ck3, ck4 = st.columns(4)
        ck1.metric("Input Row Clusters", f"{n_row_clusters}", delta=f"Radius R = {cluster_radius:.2f}")
        ck2.metric("Input Row Outliers", f"{n_row_outliers}")
        ck3.metric("Output Column Clusters", f"{n_col_clusters}")
        ck4.metric("Output Column Outliers", f"{n_col_outliers}")

        # Interactive Cluster Spotlight Filter Bar
        row_cids_sorted = sorted(set(int(c) for c in row_cl["cluster_ids"]))
        col_cids_sorted = sorted(set(int(c) for c in col_cl["cluster_ids"]))
        row_filter_opts = ["All Input Clusters (No Filter)"] + [
            f"Cluster #{cid} ({int(np.sum(row_cl['cluster_ids'] == cid))} inputs)" for cid in row_cids_sorted
        ]
        col_filter_opts = ["All Output Groups (No Filter)"] + [
            f"Group #{cid} ({int(np.sum(col_cl['cluster_ids'] == cid))} outputs)" for cid in col_cids_sorted
        ]

        flt1, flt2 = st.columns(2, gap="large")
        with flt1:
            sel_row_filter = st.selectbox(
                "🔍 Spotlight Input Row Cluster",
                row_filter_opts,
                key=f"spot_row_cl_{model_slug}",
            )
        with flt2:
            sel_col_filter = st.selectbox(
                "🔍 Spotlight Output Column Group",
                col_filter_opts,
                key=f"spot_col_cl_{model_slug}",
            )

        spot_r_cid = (
            int(sel_row_filter.split("#")[1].split(" ")[0])
            if sel_row_filter.startswith("Cluster #")
            else None
        )
        spot_c_cid = (
            int(sel_col_filter.split("#")[1].split(" ")[0])
            if sel_col_filter.startswith("Group #")
            else None
        )

        if spot_r_cid is not None or spot_c_cid is not None:
            sub_r_idx = [i for i in range(n_rows) if spot_r_cid is None or int(row_cl["cluster_ids"][i]) == spot_r_cid]
            sub_c_idx = [j for j in range(n_cols) if spot_c_cid is None or int(col_cl["cluster_ids"][j]) == spot_c_cid]
            sub_W = W_raw[np.ix_(sub_r_idx, sub_c_idx)]
            sub_r_lbls = [row_labels[i] for i in sub_r_idx]
            sub_c_lbls = [col_labels[j] for j in sub_c_idx]

            st.markdown(
                f"### 🔎 Spotlight Slice: `{len(sub_r_idx)} Input Rows × {len(sub_c_idx)} Output Columns`"
            )
            sp1, sp2 = st.columns([1.25, 1.0], gap="large")
            with sp1:
                fig_sub_hm = go.Figure(
                    data=go.Heatmap(
                        z=sub_W,
                        x=sub_c_lbls,
                        y=sub_r_lbls,
                        colorscale="RdBu_r",
                        zmid=0.0,
                        text=np.round(sub_W, 2),
                        texttemplate="%{text}",
                        colorbar=dict(title="Raw Weight"),
                    )
                )
                fig_sub_hm.update_layout(
                    title="Filtered Cluster Submatrix Weights",
                    template="plotly_dark",
                    paper_bgcolor="rgba(15, 23, 42, 0.65)",
                    height=max(320, 120 + 34 * len(sub_r_idx)),
                    yaxis=dict(autorange="reversed"),
                    margin=dict(t=45, b=25, l=25, r=20),
                )
                st.plotly_chart(fig_sub_hm, use_container_width=True, key=f"sub_hm_{model_slug}_{spot_r_cid}_{spot_c_cid}_{cam_ver}")

            with sp2:
                mean_profile = np.mean(sub_W, axis=0)
                fig_prof = go.Figure(
                    go.Bar(
                        x=sub_c_lbls,
                        y=mean_profile,
                        marker_color=["#38bdf8" if v >= 0 else "#f43f5e" for v in mean_profile],
                        text=[f"{v:+.2f}" for v in mean_profile],
                        textposition="outside",
                    )
                )
                fig_prof.update_layout(
                    title="Average Cluster Effect Across Target Outputs",
                    yaxis_title="Mean Raw Weight",
                    template="plotly_dark",
                    paper_bgcolor="rgba(15, 23, 42, 0.65)",
                    plot_bgcolor="rgba(15, 23, 42, 0.35)",
                    height=max(320, 120 + 34 * len(sub_r_idx)),
                    margin=dict(t=45, b=25, l=25, r=20),
                )
                st.plotly_chart(fig_prof, use_container_width=True, key=f"sub_prof_{model_slug}_{spot_r_cid}_{spot_c_cid}_{cam_ver}")

        # 1. 3D Rotatable Cluster Constellations (Rows & Columns)
        st.markdown("### 1. 3D Rotatable Cluster & Outlier Constellations (Drag to Rotate 360°)")
        cl_3d_1, cl_3d_2 = st.columns(2, gap="large")
        with cl_3d_1:
            fig_3d_rows = build_3d_cluster_constellation_fig(
                row_cl,
                row_labels,
                cluster_radius,
                show_radius_halos,
                f"3D Input Row Constellation ({n_row_clusters} Clusters, R={cluster_radius:.2f})",
                chart_height=int(chart_height * 0.9),
                spotlight_cid=spot_r_cid,
            )
            fig_3d_rows.update_layout(uirevision=f"rows_{cam_ver}"); st.plotly_chart(fig_3d_rows, use_container_width=True, key=f"p_3d_rows_{model_slug}_{cam_ver}")

        with cl_3d_2:
            fig_3d_cols = build_3d_cluster_constellation_fig(
                col_cl,
                col_labels,
                cluster_radius,
                show_radius_halos,
                f"3D Output Column Constellation ({n_col_clusters} Groups, R={cluster_radius:.2f})",
                chart_height=int(chart_height * 0.9),
                spotlight_cid=spot_c_cid,
            )
            fig_3d_cols.update_layout(uirevision=f"cols_{cam_ver}"); st.plotly_chart(fig_3d_cols, use_container_width=True, key=f"p_3d_cols_{model_slug}_{cam_ver}")

        # 1B. Two Dedicated 2D Cluster Planes (Input Rows & Output Columns with Shapes)
        st.markdown("### 2. 2D Cluster Planes with Enclosing Shapes & Centroids (Dendrogram-Synced)")
        p2d_1, p2d_2 = st.columns(2, gap="large")
        with p2d_1:
            fig_2d_rows = build_2d_cluster_plane_fig(
                row_cl,
                row_labels,
                cluster_radius,
                f"2D Input Rows Cluster Plane ({n_row_clusters} Clusters, R={cluster_radius:.2f})",
                chart_height=int(chart_height * 0.85),
                spotlight_cid=spot_r_cid,
            )
            fig_2d_rows.update_layout(uirevision=f"p2dr_{cam_ver}")
            st.plotly_chart(fig_2d_rows, use_container_width=True, key=f"p_2d_rows_{model_slug}_{cam_ver}")

        with p2d_2:
            fig_2d_cols = build_2d_cluster_plane_fig(
                col_cl,
                col_labels,
                cluster_radius,
                f"2D Output Columns Cluster Plane ({n_col_clusters} Groups, R={cluster_radius:.2f})",
                chart_height=int(chart_height * 0.85),
                spotlight_cid=spot_c_cid,
            )
            fig_2d_cols.update_layout(uirevision=f"p2dc_{cam_ver}")
            st.plotly_chart(fig_2d_cols, use_container_width=True, key=f"p_2d_cols_{model_slug}_{cam_ver}")

        # 2. Interactive Hierarchical Dendrograms (Rows & Columns)
        st.markdown("### 3. Hierarchical Clustering Dendrograms (Merge Tree & Radius Cut)")
        dg1, dg2 = st.columns(2, gap="large")
        with dg1:
            fig_dg_rows = build_plotly_dendrogram(
                row_cl["linkage_matrix"],
                row_labels,
                row_cl["cluster_ids"],
                cluster_radius,
                f"Input Rows Dendrogram (Cut Radius R = {cluster_radius:.2f})",
                chart_height=460,
            )
            fig_dg_rows.update_layout(uirevision=f"dgr_{cam_ver}"); st.plotly_chart(fig_dg_rows, use_container_width=True, key=f"p_dgr_{model_slug}_{cam_ver}")
        with dg2:
            fig_dg_cols = build_plotly_dendrogram(
                col_cl["linkage_matrix"],
                col_labels,
                col_cl["cluster_ids"],
                cluster_radius,
                f"Output Columns Dendrogram (Cut Radius R = {cluster_radius:.2f})",
                chart_height=460,
            )
            fig_dg_cols.update_layout(uirevision=f"dgc_{cam_ver}"); st.plotly_chart(fig_dg_cols, use_container_width=True, key=f"p_dgc_{model_slug}_{cam_ver}")

        # 3. Biclustered Heatmap + 3D Rotatable Joint Biplot
        st.markdown("### 4. Biclustered Matrix Heatmap & 3D Rotatable Input–Output Biplot")
        cl_v1, cl_v2 = st.columns([1.15, 1.0], gap="large")
        with cl_v1:
            r_ord = row_cl["leaf_order"]
            c_ord = col_cl["leaf_order"]
            W_reordered = W_norm[np.ix_(r_ord, c_ord)]
            reordered_r_labels = [f"[C{row_cl['cluster_ids'][i]}] {row_labels[i]}" for i in r_ord]
            reordered_c_labels = [f"[G{col_cl['cluster_ids'][j]}] {col_labels[j]}" for j in c_ord]

            fig_biclust = go.Figure(
                data=go.Heatmap(
                    z=W_reordered,
                    x=reordered_c_labels,
                    y=reordered_r_labels,
                    colorscale="RdBu_r",
                    zmid=0.0 if norm_mode.startswith("[-1, 1]") else 0.5,
                    text=np.round(W_reordered, 2),
                    texttemplate="%{text}",
                    colorbar=dict(title="Norm Weight"),
                )
            )
            fig_biclust.update_layout(
                title="Biclustered Matrix Heatmap (Rows & Cols Sorted by Dendrogram)",
                template="plotly_dark",
                paper_bgcolor="rgba(15, 23, 42, 0.65)",
                height=int(chart_height * 0.85),
                yaxis=dict(autorange="reversed"),
                margin=dict(t=50, b=30, l=30, r=20),
            )
            fig_biclust.update_layout(uirevision=f"bic_{cam_ver}"); st.plotly_chart(fig_biclust, use_container_width=True, key=f"p_bic_{model_slug}_{cam_ver}")

        with cl_v2:
            CLUSTER_PALETTE = [
                "#38bdf8", "#a855f7", "#34d399", "#f59e0b",
                "#f43f5e", "#22d3ee", "#fb923c", "#818cf8",
                "#e879f9", "#2dd4bf", "#facc15", "#60a5fa",
            ]
            U_j, S_j, Vt_j = np.linalg.svd(W_norm, full_matrices=False)
            r_xyz = np.zeros((n_rows, 3))
            c_xyz = np.zeros((n_cols, 3))
            for k in range(min(3, U_j.shape[1])):
                r_xyz[:, k] = U_j[:, k] * np.sqrt(S_j[k])
                c_xyz[:, k] = Vt_j[k, :] * np.sqrt(S_j[k])

            fig_biplot = go.Figure()
            for c_i, c_lbl in enumerate(col_labels):
                fig_biplot.add_trace(
                    go.Scatter3d(
                        x=[0.0, float(c_xyz[c_i, 0])],
                        y=[0.0, float(c_xyz[c_i, 1])],
                        z=[0.0, float(c_xyz[c_i, 2])],
                        mode="lines+markers+text",
                        text=["", c_lbl],
                        textposition="top center",
                        textfont=dict(color="#38bdf8", size=11),
                        line=dict(color="#38bdf8", width=4),
                        marker=dict(size=[3, 8], symbol=["circle", "diamond"], color="#38bdf8"),
                        showlegend=(c_i == 0),
                        name="Output Targets (3D Rays)",
                    )
                )

            fig_biplot.add_trace(
                go.Scatter3d(
                    x=r_xyz[:, 0],
                    y=r_xyz[:, 1],
                    z=r_xyz[:, 2],
                    mode="markers+text",
                    text=row_labels,
                    textposition="bottom center",
                    textfont=dict(color="#fde68a", size=10.5),
                    marker=dict(
                        size=10,
                        color=[CLUSTER_PALETTE[(cid - 1) % len(CLUSTER_PALETTE)] for cid in row_cl["cluster_ids"]],
                        line=dict(color="white", width=1),
                    ),
                    name="Input Factors (Colored by Cluster)",
                )
            )
            fig_biplot.update_layout(
                title="3D Rotatable Joint Input–Output Biplot",
                scene=dict(
                    xaxis=dict(title="SVD 1", backgroundcolor="rgba(15,23,42,0.45)"),
                    yaxis=dict(title="SVD 2", backgroundcolor="rgba(15,23,42,0.45)"),
                    zaxis=dict(title="SVD 3", backgroundcolor="rgba(15,23,42,0.45)"),
                ),
                template="plotly_dark",
                paper_bgcolor="rgba(15, 23, 42, 0.65)",
                height=int(chart_height * 0.85),
                legend=dict(orientation="h", y=-0.06),
                margin=dict(t=50, b=15, l=10, r=10),
            )
            fig_biplot.update_layout(uirevision=f"bip_{cam_ver}"); st.plotly_chart(fig_biplot, use_container_width=True, key=f"p_bip_{model_slug}_{cam_ver}")

        # 4. Existing Cluster & Outlier Audit Tables (Preserved)
        tbl1, tbl2 = st.columns(2, gap="large")
        with tbl1:
            st.markdown("**Input Row Cluster & Outlier Table**")
            row_audit = pd.DataFrame({
                "Input Row": row_labels,
                "Cluster": [f"Cluster #{cid}" for cid in row_cl["cluster_ids"]],
                "Impact Mag": np.round(row_cl["magnitudes"], 3),
                "Outlier?": ["⚠️ OUTLIER" if flag else "Normal" for flag in row_cl["is_outlier"]],
                "Diagnostic": row_cl["outlier_reason"],
            })
            if spot_r_cid is not None:
                row_audit = row_audit[row_audit["Cluster"] == f"Cluster #{spot_r_cid}"]
            row_audit = row_audit.sort_values(["Cluster", "Impact Mag"], ascending=[True, False])
            st.dataframe(row_audit, use_container_width=True, hide_index=True)

        with tbl2:
            st.markdown("**Output Column Cluster & Outlier Table**")
            col_audit = pd.DataFrame({
                "Output Col": col_labels,
                "Group": [f"Group #{cid}" for cid in col_cl["cluster_ids"]],
                "Sensitivity Mag": np.round(col_cl["magnitudes"], 3),
                "Outlier?": ["⚠️ OUTLIER" if flag else "Normal" for flag in col_cl["is_outlier"]],
                "Diagnostic": col_cl["outlier_reason"],
            })
            if spot_c_cid is not None:
                col_audit = col_audit[col_audit["Group"] == f"Group #{spot_c_cid}"]
            col_audit = col_audit.sort_values(["Group", "Sensitivity Mag"], ascending=[True, False])
            st.dataframe(col_audit, use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------------
    # TAB 3: INTERACTIVE 3D PULL-TO-EDIT HEATMAP SURFACE (THREE.JS WEBGL)
    # -------------------------------------------------------------------------
    with tab_sculpt:
        sc1, sc2, sc3, sc4 = st.columns([1.15, 1.10, 1.05, 0.85])
        with sc1:
            view_rep = st.selectbox(
                "3D Matrix Representation",
                [
                    "Smooth Terrain Surface",
                    "3D Manhattan Bars",
                    "Tiered Terrace Contour",
                ],
            )
        with sc2:
            hl_col_choice = st.selectbox("Spotlight Output Column", ["(None)"] + col_labels, index=0)
        with sc3:
            hl_row_choice = st.selectbox("Spotlight Input Row", ["(None)"] + row_labels, index=0)
        with sc4:
            st.write("")
            if st.button("📌 Log 3D View", use_container_width=True, key=f"log_3d_sculpt_{model_slug}"):
                append_experiment_log(
                    model_slug=model_slug,
                    event_type="3D_HEATMAP_VIEW",
                    summary=f"Inspected 3D Sculptable Heatmap ({view_rep}, spotlight_col={hl_col_choice}, spotlight_row={hl_row_choice}).",
                )
                st.toast("Logged 3D heatmap inspection!", icon="📌")

        sc5, sc6, sc7, sc8 = st.columns([1.0, 1.0, 0.9, 0.9])
        with sc5:
            brush_radius = st.slider("Pull Brush Radius", 0, 3, 0)
        with sc6:
            max_abs_bound = float(max(10.0, np.ceil(np.max(np.abs(W_raw)) * 1.25)))
            z_range = st.slider("Vertical Scale (±Max)", 5.0, 50.0, max_abs_bound, step=1.0)
        with sc7:
            tier_step = st.number_input("Tier Step Size", min_value=0.5, max_value=10.0, value=2.0, step=0.5)
        with sc8:
            st.write("")
            snap_integers = st.checkbox("Snap Integers", value=False)

        hl_c_idx = col_labels.index(hl_col_choice) if hl_col_choice in col_labels else -1
        hl_r_idx = row_labels.index(hl_row_choice) if hl_row_choice in row_labels else -1

        sculpt_html = build_interactive_3d_sculptor_html(
            W_raw=W_raw,
            row_labels=row_labels,
            col_labels=col_labels,
            model_slug=model_slug,
            z_min=-z_range,
            z_max=z_range,
            brush_radius=brush_radius,
            snap_int=snap_integers,
            view_mode=view_rep,
            tier_step=tier_step,
            highlight_col_idx=hl_c_idx,
            highlight_row_idx=hl_r_idx,
            canvas_height_px=int(chart_height),
        )
        components.html(sculpt_html, height=int(chart_height) + 12, scrolling=False)

        with st.expander("🔄 Sync Sculpted 3D Matrix Back to Neural Studio Tabs"):
            pasted_w_json = st.text_input("Paste Sculpted 2D Matrix JSON:", placeholder="[[0, 8, ...], ...]")
            if st.button("Apply Sculpted Weights to Studio", use_container_width=True):
                try:
                    arr = np.array(json.loads(pasted_w_json), dtype=float)
                    if arr.shape != (n_rows, n_cols):
                        st.error(f"Shape mismatch: expected {(n_rows, n_cols)}, got {arr.shape}.")
                    else:
                        st.session_state[model_state_key]["W"] = arr
                        st.session_state.pop("last_inverse_solution", None)
                        append_experiment_log(
                            model_slug=model_slug,
                            event_type="3D_SCULPT_SYNC",
                            summary="Synced sculpted 3D weight matrix back into studio.",
                        )
                        st.rerun()
                except Exception as sync_err:
                    st.error(f"Could not parse matrix JSON: {sync_err}")

    # -------------------------------------------------------------------------
    # TAB 4: 20x20 Incremental What-If 3D Scientific Surface
    # -------------------------------------------------------------------------
    with tab_3d:
        s1, s2, s3, s4 = st.columns([1.1, 1.1, 1.2, 0.8])
        with s1:
            selected_row_label = st.selectbox("X-Axis: Input Row Variable", row_labels, index=0)
        with s2:
            selected_col_label = st.selectbox("Z-Axis: Output Column Target", col_labels, index=1 if len(col_labels) > 1 else 0)
        with s3:
            y_sweep_options = ["Weight W[row, col] Scaling"] + [
                f"2nd Row Input: {lbl}" for lbl in row_labels if lbl != selected_row_label
            ]
            y_axis_mode = st.selectbox("Y-Axis: 2nd What-If Dimension", y_sweep_options, index=0)
        with s4:
            st.write("")
            log_whatif_clicked = st.button("📌 Log Surface", use_container_width=True, key=f"log_wi_{model_slug}")

        r_sel_idx = row_labels.index(selected_row_label)
        c_sel_idx = col_labels.index(selected_col_label)

        n_steps = 20
        x_grid = np.linspace(in_min, in_max, n_steps)
        Z_surface = np.zeros((n_steps, n_steps), dtype=float)

        if y_axis_mode == "Weight W[row, col] Scaling":
            w_lo, w_hi = (-1.0, 1.0) if norm_mode.startswith("[-1, 1]") else (0.0, 1.0)
            y_grid = np.linspace(w_lo, w_hi, n_steps)
            y_axis_title = f"Synaptic Weight W[{selected_row_label}, {selected_col_label}]"

            for yi, w_val in enumerate(y_grid):
                W_temp = W_norm.copy()
                W_temp[r_sel_idx, c_sel_idx] = w_val
                for xi, x_val in enumerate(x_grid):
                    x_temp = input_values.copy()
                    x_temp[r_sel_idx] = x_val
                    out_vec = forward_neural_pass(x_temp, W_temp, activation_fn, gain=float(gain))
                    Z_surface[yi, xi] = out_vec[c_sel_idx]

            cur_x = float(input_values[r_sel_idx])
            cur_y = float(W_norm[r_sel_idx, c_sel_idx])
            cur_z = float(y_out[c_sel_idx])
        else:
            second_row_label = y_axis_mode.replace("2nd Row Input: ", "", 1)
            r2_idx = row_labels.index(second_row_label)
            y_grid = np.linspace(in_min, in_max, n_steps)
            y_axis_title = f"Input: {second_row_label}"

            for yi, y_val in enumerate(y_grid):
                for xi, x_val in enumerate(x_grid):
                    x_temp = input_values.copy()
                    x_temp[r_sel_idx] = x_val
                    x_temp[r2_idx] = y_val
                    out_vec = forward_neural_pass(x_temp, W_norm, activation_fn, gain=float(gain))
                    Z_surface[yi, xi] = out_vec[c_sel_idx]

            cur_x = float(input_values[r_sel_idx])
            cur_y = float(input_values[r2_idx])
            cur_z = float(y_out[c_sel_idx])

        if log_whatif_clicked:
            append_experiment_log(
                model_slug=model_slug,
                event_type="WHAT_IF_20X20_SURFACE",
                summary=f"20x20 What-If Surface: '{selected_col_label}' vs '{selected_row_label}' & '{y_axis_mode}' (Range [{np.min(Z_surface):.3f}, {np.max(Z_surface):.3f}]).",
                inputs_dict={row_labels[i]: round(float(input_values[i]), 4) for i in range(n_rows)},
                outputs_dict={col_labels[i]: round(float(y_out[i]), 4) for i in range(n_cols)},
            )
            st.toast("Logged 20×20 What-If surface sweep!", icon="📌")

        fig_3d = go.Figure(
            data=[
                go.Surface(
                    x=x_grid,
                    y=y_grid,
                    z=Z_surface,
                    colorscale="Turbo",
                    opacity=0.92,
                    lighting=dict(ambient=0.55, diffuse=0.85, specular=0.45, roughness=0.35),
                    contours=dict(
                        x=dict(show=True, color="rgba(255,255,255,0.22)", width=1),
                        y=dict(show=True, color="rgba(255,255,255,0.22)", width=1),
                        z=dict(show=True, usecolormap=True, highlightcolor="#38bdf8", project_z=True),
                    ),
                    colorbar=dict(title=selected_col_label, thickness=16),
                ),
                go.Scatter3d(
                    x=[cur_x],
                    y=[cur_y],
                    z=[cur_z],
                    mode="markers+text",
                    text=[f"Current ({cur_z:.3f})"],
                    textposition="top center",
                    marker=dict(
                        size=9,
                        color="#ffffff",
                        symbol="diamond",
                        line=dict(color="#ef4444", width=3),
                    ),
                    name="Current Operating State",
                ),
            ]
        )
        fig_3d.update_layout(
            title=f"3D Neural Response Manifold: {selected_col_label} vs. {selected_row_label} (20×20 Grid)",
            scene=dict(
                xaxis=dict(title=f"Input: {selected_row_label}", backgroundcolor="rgba(15,23,42,0.4)", gridcolor="rgba(148,163,184,0.2)"),
                yaxis=dict(title=y_axis_title, backgroundcolor="rgba(15,23,42,0.4)", gridcolor="rgba(148,163,184,0.2)"),
                zaxis=dict(title=f"Output: {selected_col_label}", backgroundcolor="rgba(15,23,42,0.4)", gridcolor="rgba(148,163,184,0.2)"),
                camera=dict(eye=dict(x=1.55, y=-1.65, z=1.15)),
            ),
            template="plotly_dark",
            paper_bgcolor="rgba(15, 23, 42, 0.65)",
            height=int(chart_height),
            margin=dict(t=55, b=15, l=15, r=15),
        )
        st.plotly_chart(fig_3d, use_container_width=True)

    # -------------------------------------------------------------------------
    # TAB 5: DOMAIN-AGNOSTIC SCIPY INVERSE TARGET OPTIMIZER + PERCENTAGE DELTAS
    # -------------------------------------------------------------------------
    with tab_inv:
        st.markdown(
            "Set **Goal Mode** (`Target Value`, `Minimize`, or `Maximize`) for any output column(s) below. "
            "SciPy (`L-BFGS-B`) solves for the optimal row slider values (showing both absolute change and **% of slider range**) and logs the run automatically."
        )

        default_t = 0.0 if activation_fn == "Bipolar Tanh [-1, 1]" else 0.5
        sig_key = f"inv_targets_{model_slug}_{n_cols}"

        if "pending_recipe_goals" in st.session_state:
            imported_goals = st.session_state.pop("pending_recipe_goals")
            st.session_state[sig_key] = pd.DataFrame(imported_goals)
        elif sig_key not in st.session_state or len(st.session_state[sig_key]) != n_cols:
            default_rows = [
                {
                    "Output Target": c_lbl,
                    "Current Output": round(float(y_out[c_idx]), 4),
                    "Goal": "Ignore",
                    "Target Value": round(float(default_t), 3),
                    "Priority Weight": 1.0,
                }
                for c_idx, c_lbl in enumerate(col_labels)
            ]
            st.session_state[sig_key] = pd.DataFrame(default_rows)

        st.session_state[sig_key]["Output Target"] = col_labels
        st.session_state[sig_key]["Current Output"] = [round(float(v), 4) for v in y_out]

        if "pending_locked_rows" in st.session_state:
            raw_locked = st.session_state.pop("pending_locked_rows")
            st.session_state["cfg_locked_rows"] = [r for r in raw_locked if r in row_labels]
        if "cfg_locked_rows" not in st.session_state:
            st.session_state["cfg_locked_rows"] = []
        if "cfg_reg_strength" not in st.session_state:
            st.session_state["cfg_reg_strength"] = 0.015

        inv_c1, inv_c2 = st.columns([1.65, 1.0], gap="large")
        with inv_c1:
            st.markdown("**1. Desired Output Objectives & Targets**")
            edited_targets_df = st.data_editor(
                st.session_state[sig_key],
                use_container_width=True,
                hide_index=True,
                disabled=["Output Target", "Current Output"],
                column_config={
                    "Output Target": st.column_config.TextColumn("Output Column"),
                    "Current Output": st.column_config.NumberColumn("Current", format="%.4f"),
                    "Goal": st.column_config.SelectboxColumn(
                        "Goal Mode",
                        options=["Ignore", "Target Value", "Minimize", "Maximize"],
                        required=True,
                    ),
                    "Target Value": st.column_config.NumberColumn("Desired Target", format="%.3f"),
                    "Priority Weight": st.column_config.NumberColumn("Weight", min_value=0.0, max_value=50.0, format="%.2f"),
                },
                key=f"inv_target_editor_{model_slug}_{n_cols}",
            )

        with inv_c2:
            st.markdown("**2. Solver Controls & Locked Inputs**")
            locked_rows = st.multiselect(
                "Lock Specific Row Inputs at Current Slider Values",
                options=row_labels,
                key="cfg_locked_rows",
            )
            reg_strength = st.slider(
                "Input Effort Regularization (Smoothness)",
                0.000, 0.250,
                step=0.005,
                key="cfg_reg_strength",
            )

        if st.button("🚀 Solve for Optimal Row Slider Settings", type="primary", use_container_width=True):
            active_goals = []
            goal_descriptions = []
            for idx_g, grow in edited_targets_df.iterrows():
                gmode = str(grow["Goal"])
                gwt = float(grow["Priority Weight"]) if pd.notna(grow["Priority Weight"]) else 1.0
                gtarg = float(grow["Target Value"]) if pd.notna(grow["Target Value"]) else 0.0
                if gmode != "Ignore" and gwt > 0.0:
                    active_goals.append((idx_g, gmode, gtarg, gwt))
                    goal_descriptions.append(f"{col_labels[idx_g]} ({gmode} {gtarg if gmode=='Target Value' else ''})".strip())

            if not active_goals:
                st.warning("Set at least one Output Target's **Goal Mode** to `Target Value`, `Minimize`, or `Maximize` before solving.")
            else:
                opt_full_x, opt_pred_y, loss_val, locked_set = run_scipy_inverse_solve(
                    input_values=input_values,
                    W_norm=W_norm,
                    row_labels=row_labels,
                    col_labels=col_labels,
                    active_goals=active_goals,
                    locked_rows=locked_rows,
                    fixed_overrides={},
                    in_min=in_min,
                    in_max=in_max,
                    activation_fn=activation_fn,
                    gain=float(gain),
                    reg_strength=float(reg_strength),
                )
                st.session_state["last_inverse_solution"] = {
                    "opt_x": opt_full_x,
                    "opt_y": opt_pred_y,
                    "loss": loss_val,
                    "locked": locked_set,
                }
                append_experiment_log(
                    model_slug=model_slug,
                    event_type="INVERSE_OPTIMIZATION",
                    summary=f"Solved inverse goals: {', '.join(goal_descriptions)} (Loss={loss_val:.5f})",
                    inputs_dict={row_labels[i]: round(float(opt_full_x[i]), 4) for i in range(n_rows)},
                    outputs_dict={col_labels[i]: round(float(opt_pred_y[i]), 4) for i in range(n_cols)},
                )

        if "last_inverse_solution" in st.session_state:
            sol = st.session_state["last_inverse_solution"]
            opt_x = sol["opt_x"]
            opt_y = sol["opt_y"]
            ts_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            st.success(f"Inverse optimization converged (Objective Loss = **{sol['loss']:.5f}**).")

            deltas = opt_x - input_values
            pct_shifts = (deltas / in_span) * 100.0

            summary_df = pd.DataFrame({
                "Row Input": row_labels,
                "Status": ["Locked" if lbl in sol["locked"] else "Optimized" for lbl in row_labels],
                "Current Slider": np.round(input_values, 4),
                "Recommended Slider": np.round(opt_x, 4),
                "Delta": np.round(deltas, 4),
                "% of Range": [f"{p:+.1f}%" for p in pct_shifts],
            })

            opt_recipe_payload = {
                "recipe_type": "neural_matrix_inverse_recipe",
                "exported_at": datetime.now().isoformat(timespec="seconds"),
                "matrix_source": source_label,
                "model_slug": model_slug,
                "matrix_tag": header_tag,
                "norm_mode": norm_mode,
                "activation_fn": activation_fn,
                "gain": float(gain),
                "input_domain": input_domain,
                "reg_strength": float(reg_strength),
                "locked_rows": sorted(list(sol["locked"])),
                "sliders": {lbl: round(float(opt_x[i]), 5) for i, lbl in enumerate(row_labels)},
                "predicted_outputs": {lbl: round(float(opt_y[i]), 5) for i, lbl in enumerate(col_labels)},
                "output_goals": edited_targets_df.drop(columns=["Current Output"]).to_dict(orient="records"),
            }

            act1, act2, act3 = st.columns([1.4, 1.0, 1.0])
            with act1:
                if st.button("✨ Apply Optimal Values to Live Sidebar Sliders", use_container_width=True):
                    st.session_state["pending_slider_updates"] = {i: float(opt_x[i]) for i in range(n_rows)}
                    st.rerun()
            with act2:
                st.download_button(
                    label="📥 Export Slider Recipe (.csv)",
                    data=summary_df.to_csv(index=False),
                    file_name=f"{model_slug}_inverse_sliders_{ts_stamp}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with act3:
                st.download_button(
                    label="💾 Save Optimized Recipe (.json)",
                    data=json.dumps(opt_recipe_payload, indent=2),
                    file_name=f"{model_slug}_inverse_recipe_{ts_stamp}.json",
                    mime="application/json",
                    use_container_width=True,
                )

            st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------------
    # TAB 6: Live Output Bar Chart, Row Attribution & Marginal Tornado Sensitivity
    # -------------------------------------------------------------------------
    with tab_live:
        lv1, lv2 = st.columns([2.2, 0.8])
        with lv1:
            st.subheader("📊 Live Neural Activations & Marginal Tornado Sensitivity")
        with lv2:
            log_live_clicked = st.button("📌 Log Sensitivity Snapshot", use_container_width=True, key=f"log_live_{model_slug}")

        fig_out = go.Figure(
            go.Bar(
                x=col_labels,
                y=y_out,
                marker=dict(
                    color=y_out,
                    colorscale="RdBu_r" if norm_mode.startswith("[-1, 1]") else "Viridis",
                    line=dict(color="rgba(255,255,255,0.3)", width=1),
                ),
                text=[f"{v:+.3f}" for v in y_out],
                textposition="outside",
            )
        )
        fig_out.update_layout(
            title=f"Interpolated Output Layer Activations ({activation_fn})",
            yaxis_title="Activated Output",
            template="plotly_dark",
            paper_bgcolor="rgba(15, 23, 42, 0.65)",
            plot_bgcolor="rgba(15, 23, 42, 0.35)",
            height=400,
        )
        st.plotly_chart(fig_out, use_container_width=True)

        inspect_col = st.selectbox("Inspect Output Target Drivers & Local Sensitivity:", col_labels, key="attr_col")
        c_attr_idx = col_labels.index(inspect_col)

        eps = 0.10
        sens_vals = []
        for r_i in range(n_rows):
            x_up = input_values.copy()
            x_dn = input_values.copy()
            x_up[r_i] = min(in_max, input_values[r_i] + eps)
            x_dn[r_i] = max(in_min, input_values[r_i] - eps)
            denom = x_up[r_i] - x_dn[r_i]
            if denom > 1e-6:
                y_up = forward_neural_pass(x_up, W_norm, activation_fn, gain=float(gain))[c_attr_idx]
                y_dn = forward_neural_pass(x_dn, W_norm, activation_fn, gain=float(gain))[c_attr_idx]
                sens_vals.append(float((y_up - y_dn) / denom) * 0.10)
            else:
                sens_vals.append(0.0)

        if log_live_clicked:
            top_s_idx = np.argsort(-np.abs(sens_vals))[:5]
            sens_summary = ", ".join(f"{row_labels[i]} ({sens_vals[i]:+.3f})" for i in top_s_idx)
            append_experiment_log(
                model_slug=model_slug,
                event_type="SENSITIVITY_TORNADO",
                summary=f"Tornado Sensitivity for '{inspect_col}': Top drivers = {sens_summary}.",
                inputs_dict={row_labels[i]: round(float(input_values[i]), 4) for i in range(n_rows)},
                outputs_dict={col_labels[i]: round(float(y_out[i]), 4) for i in range(n_cols)},
            )
            st.toast("Logged sensitivity & activation snapshot!", icon="📌")

        lc1, lc2 = st.columns(2, gap="large")
        with lc1:
            contribs = input_values * W_norm[:, c_attr_idx]
            fig_attr = go.Figure(
                go.Bar(
                    x=contribs,
                    y=row_labels,
                    orientation="h",
                    marker_color=["#38bdf8" if c >= 0 else "#f43f5e" for c in contribs],
                    text=[f"{c:+.3f}" for c in contribs],
                    textposition="outside",
                )
            )
            fig_attr.update_layout(
                title=f"Current Synaptic Signal (xᵢ × Wᵢⱼ) → '{inspect_col}'",
                xaxis_title="Weighted Contribution",
                template="plotly_dark",
                paper_bgcolor="rgba(15, 23, 42, 0.65)",
                plot_bgcolor="rgba(15, 23, 42, 0.35)",
                height=int(chart_height * 0.8),
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_attr, use_container_width=True)

        with lc2:
            order = np.argsort(np.abs(sens_vals))
            pct_step = (0.10 / in_span) * 100.0
            fig_tor = go.Figure(
                go.Bar(
                    x=[sens_vals[i] for i in order],
                    y=[row_labels[i] for i in order],
                    orientation="h",
                    marker_color=["#34d399" if sens_vals[i] >= 0 else "#fb7185" for i in order],
                    text=[f"{sens_vals[i]:+.3f}" for i in order],
                    textposition="outside",
                )
            )
            fig_tor.update_layout(
                title=f"Tornado Sensitivity: Δ '{inspect_col}' from +0.10 (+{pct_step:.1f}%) Step",
                xaxis_title="Marginal Output Shift",
                template="plotly_dark",
                paper_bgcolor="rgba(15, 23, 42, 0.65)",
                plot_bgcolor="rgba(15, 23, 42, 0.35)",
                height=int(chart_height * 0.8),
            )
            st.plotly_chart(fig_tor, use_container_width=True)

    # -------------------------------------------------------------------------
    # TAB 7: Editable Weight Matrix Table, Add/Remove Rows & Cols, & CSV Export
    # -------------------------------------------------------------------------
    with tab_weights:
        ts_csv = datetime.now().strftime("%Y%m%d_%H%M%S")
        eb1, eb2, eb3 = st.columns([1.2, 1.0, 1.2])
        with eb1:
            edited_tag = st.text_input("Matrix Header Tag (Cell 1,1)", value=header_tag, key=f"edit_tag_{model_slug}")
        with eb2:
            st.write("")
            st.write("")
            if st.button("↩️ Reset Matrix to Original CSV", use_container_width=True, disabled=not is_matrix_modified):
                st.session_state[model_state_key] = {
                    "row_labels": list(parsed_row_labels),
                    "col_labels": list(parsed_col_labels),
                    "W": W_csv_orig.copy(),
                }
                st.session_state.pop("last_inverse_solution", None)
                st.rerun()
        with eb3:
            st.write("")
            st.write("")
            exported_structured_csv = serialize_structured_matrix_csv(
                header_tag=edited_tag.strip() or header_tag,
                row_labels=row_labels,
                col_labels=col_labels,
                W=W_raw,
                meta_tail=meta_tail,
            )
            st.download_button(
                label="📥 Export Updated Matrix (.csv)",
                data=exported_structured_csv,
                file_name=f"{model_slug}_updated_{n_rows}x{n_cols}_{ts_csv}.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )

        with st.expander("➕➖ Add or Remove Matrix Rows & Columns"):
            rc_a, rc_b = st.columns(2)
            with rc_a:
                new_r_name = st.text_input("New Input Row Name", value=f"Factor_{n_rows + 1}", key=f"new_r_{model_slug}")
                if st.button("➕ Add Input Row", use_container_width=True):
                    clean_r = new_r_name.strip() or f"Factor_{n_rows + 1}"
                    if clean_r in row_labels:
                        clean_r = f"{clean_r}_{n_rows + 1}"
                    st.session_state[model_state_key]["row_labels"].append(clean_r)
                    st.session_state[model_state_key]["W"] = np.vstack([W_raw, np.zeros((1, n_cols))])
                    st.rerun()
                if n_rows > 1:
                    del_r = st.selectbox("Remove Input Row", row_labels, key=f"del_r_{model_slug}")
                    if st.button("🗑️ Delete Selected Row", use_container_width=True):
                        r_i = row_labels.index(del_r)
                        st.session_state[model_state_key]["row_labels"].pop(r_i)
                        st.session_state[model_state_key]["W"] = np.delete(W_raw, r_i, axis=0)
                        st.rerun()
            with rc_b:
                new_c_name = st.text_input("New Output Column Name", value=f"Outcome_{n_cols + 1}", key=f"new_c_{model_slug}")
                if st.button("➕ Add Output Column", use_container_width=True):
                    clean_c = new_c_name.strip() or f"Outcome_{n_cols + 1}"
                    if clean_c in col_labels:
                        clean_c = f"{clean_c}_{n_cols + 1}"
                    st.session_state[model_state_key]["col_labels"].append(clean_c)
                    st.session_state[model_state_key]["W"] = np.hstack([W_raw, np.zeros((n_rows, 1))])
                    st.rerun()
                if n_cols > 1:
                    del_c = st.selectbox("Remove Output Column", col_labels, key=f"del_c_{model_slug}")
                    if st.button("🗑️ Delete Selected Column", use_container_width=True):
                        c_i = col_labels.index(del_c)
                        st.session_state[model_state_key]["col_labels"].pop(c_i)
                        st.session_state[model_state_key]["W"] = np.delete(W_raw, c_i, axis=1)
                        st.rerun()

        raw_df_display = pd.DataFrame(W_raw, index=row_labels, columns=col_labels)
        edited_raw_df = st.data_editor(
            raw_df_display,
            use_container_width=True,
            height=min(750, 80 + 36 * n_rows),
            column_config={
                c_lbl: st.column_config.NumberColumn(c_lbl, format="%.2f", step=0.5)
                for c_lbl in col_labels
            },
            key=f"matrix_cell_editor_{model_slug}_{n_rows}x{n_cols}",
        )

        W_edited_np = edited_raw_df.apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if W_edited_np.shape == W_raw.shape and not np.allclose(W_edited_np, W_raw, atol=1e-9):
            st.session_state[model_state_key]["W"] = W_edited_np
            st.session_state.pop("last_inverse_solution", None)
            append_experiment_log(
                model_slug=model_slug,
                event_type="MATRIX_TABLE_EDIT",
                summary="Edited raw matrix cell values in table editor.",
            )
            st.rerun()

    # -------------------------------------------------------------------------
    # TAB 8A: EXECUTIVE STRATEGY, PARETO, MONTE CARLO & SCENARIO SUITE
    # -------------------------------------------------------------------------
    with tab_adv:
        render_advanced_suite(
            model_slug=model_slug,
            header_tag=header_tag,
            row_labels=row_labels,
            col_labels=col_labels,
            W_raw=W_raw,
            W_norm=W_norm,
            W_csv_orig=W_csv_orig,
            input_values=input_values,
            y_out=y_out,
            in_min=in_min,
            in_max=in_max,
            activation_fn=activation_fn,
            gain=float(gain),
            norm_mode=norm_mode,
            use_gemini_ai=bool(use_gemini_ai),
            model_state_key=model_state_key,
            forward_neural_pass=forward_neural_pass,
            normalize_weights=normalize_weights,
            parse_structured_matrix_csv=parse_structured_matrix_csv,
            compute_matrix_clustering=compute_matrix_clustering,
            append_experiment_log=append_experiment_log,
        )

    # -------------------------------------------------------------------------
    # TAB 8: PERSISTENT SESSION HISTORY, REPLAY & AUDIT LOG EXPORT
    # -------------------------------------------------------------------------
    with tab_logs:
        st.subheader(f"📜 Experiment History & Textual Audit Log (`{model_slug}`)")
        st.caption(
            f"Automatically persisted to **`{jsonl_log_path}`** (structured JSONL) and **`{md_log_path}`** (formatted Markdown report)."
        )

        log_records = load_experiment_logs(model_slug)
        dl1, dl2, dl3 = st.columns([1.2, 1.2, 0.9])
        with dl1:
            md_content = open(md_log_path, "r", encoding="utf-8").read() if os.path.exists(md_log_path) else "# Empty Log\n"
            st.download_button(
                label="📄 Download Executive Report Log (.md)",
                data=md_content,
                file_name=f"{model_slug}_executive_report_log.md",
                mime="text/markdown",
                type="primary",
                use_container_width=True,
            )
        with dl2:
            jsonl_content = open(jsonl_log_path, "r", encoding="utf-8").read() if os.path.exists(jsonl_log_path) else ""
            st.download_button(
                label="📥 Download Structured Audit Log (.jsonl)",
                data=jsonl_content,
                file_name=f"{model_slug}_session_log.jsonl",
                mime="application/json",
                use_container_width=True,
            )
        with dl3:
            if st.button("🗑️ Clear Model Log", use_container_width=True):
                for p in (jsonl_log_path, md_log_path):
                    if os.path.exists(p):
                        os.remove(p)
                st.rerun()

        if not log_records:
            st.info("No logged trials yet for this model.")
        else:
            overview_rows = [
                {
                    "Trial #": idx + 1,
                    "Timestamp": rec.get("timestamp", ""),
                    "Event": rec.get("event_type", ""),
                    "Summary": rec.get("summary", ""),
                    "Has Sliders": "Yes" if rec.get("inputs") else "No",
                }
                for idx, rec in enumerate(log_records)
            ]
            st.dataframe(pd.DataFrame(overview_rows), use_container_width=True, hide_index=True)

            trial_choices = [
                f"Trial #{idx + 1} [{rec.get('timestamp', '')}] — {rec.get('event_type', '')}: {rec.get('summary', '')[:60]}"
                for idx, rec in enumerate(log_records)
            ]
            selected_trial_str = st.selectbox("Inspect or Replay Past Trial:", list(reversed(trial_choices)), key=f"replay_sel_{model_slug}")
            sel_trial_idx = trial_choices.index(selected_trial_str)
            sel_rec = log_records[sel_trial_idx]

            if sel_rec.get("inputs"):
                if st.button("⏪ Restore This Trial's Slider Settings", use_container_width=True):
                    in_map = sel_rec["inputs"]
                    st.session_state["pending_slider_updates"] = {
                        i: float(in_map[lbl]) for i, lbl in enumerate(row_labels) if lbl in in_map
                    }
                    st.rerun()

            if sel_rec.get("narrative_text"):
                st.markdown("**Recorded Textual Output:**")
                st.markdown(f'<div class="story-card">{sel_rec["narrative_text"]}</div>', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Sidebar Footer: Save Current Manual State as Descriptive JSON Recipe
# -----------------------------------------------------------------------------
with st.sidebar:
    st.divider()
    ts_footer = datetime.now().strftime("%Y%m%d_%H%M%S")
    current_state_recipe = {
        "recipe_type": "neural_matrix_manual_recipe",
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "matrix_source": source_label,
        "model_slug": model_slug,
        "matrix_tag": header_tag,
        "norm_mode": norm_mode,
        "activation_fn": activation_fn,
        "gain": float(gain),
        "input_domain": input_domain,
        "reg_strength": float(st.session_state.get("cfg_reg_strength", 0.015)),
        "locked_rows": list(st.session_state.get("cfg_locked_rows", [])),
        "sliders": {lbl: round(float(input_values[i]), 5) for i, lbl in enumerate(row_labels)},
        "predicted_outputs": {lbl: round(float(y_out[i]), 5) for i, lbl in enumerate(col_labels)},
        "output_goals": st.session_state[sig_key].drop(columns=["Current Output"]).to_dict(orient="records"),
    }
    st.download_button(
        label="💾 Save Current State Recipe (.json)",
        data=json.dumps(current_state_recipe, indent=2),
        file_name=f"{model_slug}_manual_recipe_{ts_footer}.json",
        mime="application/json",
        use_container_width=True,
    )
