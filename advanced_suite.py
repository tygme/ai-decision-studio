import io
import os
import re
import json
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.optimize import minimize

# -----------------------------------------------------------------------------
# 1. Built-In Sample Scenario Gallery (Structured CSV Format)
# -----------------------------------------------------------------------------
SAMPLE_SCENARIOS = {
    "Manufacturing Yield & Defect Control (8x5)": (
        "MFG_YIELD_CONTROL,,,,,\n"
        "8,5,1,1,,\n"
        ",First-Pass Yield,Porosity Defects,Cycle Time,Scrap Cost,Tool Wear\n"
        "Melt Temperature,4,-7,-2,3,6\n"
        "Injection Pressure,6,-8,-3,2,7\n"
        "Sprue Height,-2,5,4,5,1\n"
        "Cooling Rate,5,-4,-6,-4,2\n"
        "Mold Pre-Heat,3,-6,3,1,-2\n"
        "Alloy Purity,8,-7,0,6,-4\n"
        "Venting Clearance,5,-8,-1,-3,0\n"
        "Clamping Force,4,-3,2,2,5\n"
    ),
    "Capital Allocation & Strategic Risk (7x5)": (
        "CAPITAL_ALLOCATION,,,,,\n"
        "7,5,1,1,,\n"
        ",Revenue Growth,EBITDA Margin,Cash Runway,Execution Risk,Customer Retention\n"
        "R&D Investment,7,-4,-6,4,6\n"
        "Enterprise Sales Spend,8,-3,-5,3,2\n"
        "Pricing Increase,3,8,5,4,-6\n"
        "Cloud Automation,2,7,3,-3,4\n"
        "Headcount Expansion,6,-6,-7,5,3\n"
        "Debt Financing,4,-2,8,6,0\n"
        "Support & Onboarding,3,-2,-2,-4,9\n"
    ),
    "Clinical & Operational Triage (7x4)": (
        "CLINICAL_TRIAGE,,,,\n"
        "7,4,1,1,\n"
        ",Patient Throughput,Readmission Risk,Staff Burnout,Operating Cost\n"
        "Triage Nurse Staffing,7,-6,-7,6\n"
        "AI Intake Screening,8,-4,-5,2\n"
        "Bed Turnover Automation,6,-2,-4,3\n"
        "Overtime Scheduling,4,3,9,7\n"
        "Discharge Follow-Up,-1,-8,2,3\n"
        "Diagnostic Lab Priority,7,-5,-2,4\n"
        "Telehealth Deflection,6,-3,-5,-4\n"
    ),
}


def _export_briefing_html(model_tag: str, scenarios: dict, col_labels: list[str], row_labels: list[str]) -> str:
    rows_html = []
    for name, sc in scenarios.items():
        outs = sc.get("outputs", {})
        out_cells = "".join(f"<td>{outs.get(c, 0.0):+.3f}</td>" for c in col_labels)
        rows_html.append(f"<tr><td><strong>{name}</strong></td>{out_cells}</tr>")
    headers = "".join(f"<th>{c}</th>" for c in col_labels)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Executive Decision Briefing: {model_tag}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0b1120; color:#f1f5f9; padding:32px; }}
h1 {{ color:#38bdf8; margin-bottom:4px; }}
.meta {{ color:#94a3b8; margin-bottom:24px; font-size:14px; }}
table {{ width:100%; border-collapse:collapse; background:#0f172a; border-radius:10px; overflow:hidden; }}
th, td {{ padding:12px 14px; border-bottom:1px solid #1e293b; text-align:left; }}
th {{ background:#1e293b; color:#38bdf8; }}
</style></head><body>
<h1>Executive Decision Briefing: {model_tag}</h1>
<div class="meta">Generated {ts} | {len(row_labels)} Input Factors x {len(col_labels)} Output Targets | {len(scenarios)} Pinned Scenarios</div>
<table><thead><tr><th>Scenario</th>{headers}</tr></thead><tbody>{''.join(rows_html)}</tbody></table>
</body></html>"""


def render_advanced_suite(
    model_slug: str,
    header_tag: str,
    row_labels: list[str],
    col_labels: list[str],
    W_raw: np.ndarray,
    W_norm: np.ndarray,
    W_csv_orig: np.ndarray,
    input_values: np.ndarray,
    y_out: np.ndarray,
    in_min: float,
    in_max: float,
    activation_fn: str,
    gain: float,
    norm_mode: str,
    use_gemini_ai: bool,
    model_state_key: str,
    forward_neural_pass,
    normalize_weights,
    parse_structured_matrix_csv,
    compute_matrix_clustering,
    append_experiment_log,
):
    n_rows, n_cols = W_raw.shape
    in_span = max(1e-6, float(in_max - in_min))

    pin_key = f"pinned_scenarios_{model_slug}"
    if pin_key not in st.session_state:
        st.session_state[pin_key] = {}

    st.subheader("🚀 Executive Strategy, Stress-Testing & Product Suite")
    st.caption("Pareto Trade-Offs, Cost-Weighted Optimization, Monte Carlo Robustness, Scenario Comparison, Matrix Drift, NL Builder & Side-Effect Tracing.")

    sub_pareto, sub_mc, sub_comp, sub_diff, sub_nl, sub_trace = st.tabs([
        "⚖️ Pareto & Cost Optimizer",
        "🎲 Monte Carlo Stress-Test",
        "📋 Scenario Comparison",
        "🔀 Matrix Diff & Drift",
        "📝 NL Matrix Builder",
        "🕸️ Side-Effect Tracer",
    ])

    # =========================================================================
    # SUB-TAB 1: PARETO FRONTIER & COST-WEIGHTED FEASIBILITY OPTIMIZER
    # =========================================================================
    with sub_pareto:
        st.markdown("**Assign Real-World Action Cost & Feasibility Bounds**, then sweep a 15-point Pareto Frontier trading off **Target Achievement** against **Total Lever Disruption Cost**.")

        pc1, pc2, pc3 = st.columns([1.2, 1.0, 1.0])
        with pc1:
            p_target_col = st.selectbox("Primary Output Objective", col_labels, key=f"par_col_{model_slug}")
        with pc2:
            p_goal_dir = st.selectbox("Objective Direction", ["Maximize", "Minimize"], key=f"par_dir_{model_slug}")
        with pc3:
            p_steps = st.slider("Pareto Curve Points", 7, 21, 13, step=2, key=f"par_pts_{model_slug}")

        c_idx = col_labels.index(p_target_col)

        cost_df_default = pd.DataFrame({
            "Input Lever": row_labels,
            "Current": np.round(input_values, 3),
            "Cost Weight": [1.0] * n_rows,
            "Min Bound": [float(in_min)] * n_rows,
            "Max Bound": [float(in_max)] * n_rows,
        })
        edited_costs = st.data_editor(
            cost_df_default,
            use_container_width=True,
            hide_index=True,
            disabled=["Input Lever", "Current"],
            column_config={
                "Cost Weight": st.column_config.NumberColumn("Difficulty / Cost (0.1=Easy, 10=Hard)", min_value=0.1, max_value=20.0, step=0.5),
                "Min Bound": st.column_config.NumberColumn("Min", min_value=float(in_min), max_value=float(in_max), step=0.05),
                "Max Bound": st.column_config.NumberColumn("Max", min_value=float(in_min), max_value=float(in_max), step=0.05),
            },
            key=f"cost_editor_{model_slug}_{n_rows}",
        )

        if st.button("⚡ Compute Cost-Weighted Pareto Frontier", type="primary", use_container_width=True, key=f"run_par_{model_slug}"):
            costs = edited_costs["Cost Weight"].to_numpy(dtype=float)
            bounds = [
                (
                    float(min(r["Min Bound"], r["Max Bound"])),
                    float(max(r["Min Bound"], r["Max Bound"])),
                )
                for _, r in edited_costs.iterrows()
            ]
            lambdas = np.geomspace(0.005, 4.0, int(p_steps))
            pareto_pts = []

            for lam in lambdas:
                def obj_fn(x_vec):
                    y_pred = forward_neural_pass(x_vec, W_norm, activation_fn, gain=float(gain))
                    val = float(y_pred[c_idx])
                    perf_term = -val if p_goal_dir == "Maximize" else val
                    effort_term = float(np.sum(costs * ((x_vec - input_values) ** 2))) / n_rows
                    return perf_term + float(lam) * effort_term

                res = minimize(obj_fn, x0=input_values.copy(), method="L-BFGS-B", bounds=bounds, options={"maxiter": 250})
                x_sol = res.x
                y_sol = forward_neural_pass(x_sol, W_norm, activation_fn, gain=float(gain))
                total_cost = float(np.sum(costs * np.abs(x_sol - input_values)))
                pareto_pts.append({
                    "lambda": float(lam),
                    "output_val": float(y_sol[c_idx]),
                    "effort_cost": total_cost,
                    "x": x_sol,
                    "y": y_sol,
                })

            st.session_state[f"pareto_res_{model_slug}"] = {
                "target_col": p_target_col,
                "goal_dir": p_goal_dir,
                "pts": pareto_pts,
            }
            append_experiment_log(
                model_slug=model_slug,
                event_type="PARETO_FRONTIER",
                summary=f"Computed {len(pareto_pts)}-point cost-weighted Pareto frontier for {p_goal_dir} '{p_target_col}'.",
            )

        if f"pareto_res_{model_slug}" in st.session_state:
            pres = st.session_state[f"pareto_res_{model_slug}"]
            pts = pres["pts"]
            xs_cost = [p["effort_cost"] for p in pts]
            ys_perf = [p["output_val"] for p in pts]

            fig_par = go.Figure()
            fig_par.add_trace(
                go.Scatter(
                    x=xs_cost,
                    y=ys_perf,
                    mode="lines+markers+text",
                    text=[f"P{i+1}" for i in range(len(pts))],
                    textposition="top center",
                    line=dict(color="#38bdf8", width=3),
                    marker=dict(size=10, color="#a855f7", line=dict(color="white", width=1.5)),
                    name="Pareto Frontier",
                )
            )
            fig_par.update_layout(
                title=f"Pareto Trade-Off Curve: {pres['goal_dir']} '{pres['target_col']}' vs. Weighted Action Cost",
                xaxis_title="Weighted Lever Disruption Cost (Lower = Easier to Execute)",
                yaxis_title=f"Predicted '{pres['target_col']}'",
                template="plotly_dark",
                paper_bgcolor="rgba(15, 23, 42, 0.65)",
                plot_bgcolor="rgba(15, 23, 42, 0.35)",
                height=440,
            )
            st.plotly_chart(fig_par, use_container_width=True)

            pt_labels = [f"P{i+1}: {pres['target_col']}={p['output_val']:+.3f} | Cost={p['effort_cost']:.2f}" for i, p in enumerate(pts)]
            chosen_pt_lbl = st.selectbox("Select a Pareto Operating Point to Inspect / Apply:", pt_labels, key=f"sel_par_{model_slug}")
            chosen_pt = pts[pt_labels.index(chosen_pt_lbl)]

            pa1, pa2 = st.columns(2)
            with pa1:
                if st.button("✨ Apply Selected Pareto Point to Sliders", use_container_width=True, key=f"app_par_{model_slug}"):
                    st.session_state["pending_slider_updates"] = {i: float(chosen_pt["x"][i]) for i in range(n_rows)}
                    st.rerun()
            with pa2:
                if st.button("📌 Pin Pareto Point to Scenario Comparison", use_container_width=True, key=f"pin_par_{model_slug}"):
                    sc_name = f"Pareto {chosen_pt_lbl.split(':')[0]} ({pres['target_col']})"
                    st.session_state[pin_key][sc_name] = {
                        "inputs": {row_labels[i]: float(chosen_pt["x"][i]) for i in range(n_rows)},
                        "outputs": {col_labels[j]: float(chosen_pt["y"][j]) for j in range(n_cols)},
                    }
                    st.toast(f"Pinned '{sc_name}' to Scenario Comparison!", icon="📌")

    # =========================================================================
    # SUB-TAB 2: MONTE CARLO UNCERTAINTY & ROBUSTNESS STRESS-TESTER
    # =========================================================================
    with sub_mc:
        st.markdown("**Stress-Test Current Slider Settings** under real-world weight estimation noise and execution jitter.")
        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            n_sims = st.select_slider("Simulations", options=[500, 1000, 1500, 2000], value=1000, key=f"mc_n_{model_slug}")
        with mc2:
            w_noise_pct = st.slider("Weight Noise (±%)", 0, 30, 10, step=2, key=f"mc_wn_{model_slug}")
        with mc3:
            x_noise_pct = st.slider("Slider Jitter (±%)", 0, 25, 5, step=1, key=f"mc_xn_{model_slug}")
        with mc4:
            target_thresh = st.number_input("Success Threshold (≥)", value=0.0, step=0.1, key=f"mc_th_{model_slug}")

        if st.button("🎲 Run Monte Carlo Robustness Simulation", type="primary", use_container_width=True, key=f"run_mc_{model_slug}"):
            rng = np.random.default_rng(123)
            w_std = (w_noise_pct / 100.0) * max(1e-6, float(np.std(W_norm)))
            x_std = (x_noise_pct / 100.0) * in_span

            W_samples = W_norm[None, :, :] + rng.normal(0.0, w_std, size=(int(n_sims), n_rows, n_cols))
            X_samples = np.clip(
                input_values[None, :] + rng.normal(0.0, x_std, size=(int(n_sims), n_rows)),
                in_min,
                in_max,
            )

            scale = max(1.0, np.sqrt(n_rows))
            Z_sim = float(gain) * np.einsum("sr,src->sc", X_samples, W_samples) / scale
            if activation_fn == "Bipolar Tanh [-1, 1]":
                Y_sim = np.tanh(Z_sim)
            elif activation_fn == "Unipolar Sigmoid [0, 1]":
                Y_sim = 1.0 / (1.0 + np.exp(-np.clip(Z_sim, -30.0, 30.0)))
            elif activation_fn == "Smooth ReLU (Softplus)":
                Y_sim = np.log1p(np.exp(np.clip(Z_sim, -30.0, 30.0)))
            else:
                Y_sim = Z_sim

            fig_mc = go.Figure()
            summary_rows = []
            for j, c_lbl in enumerate(col_labels):
                vals = Y_sim[:, j]
                fig_mc.add_trace(go.Box(y=vals, name=c_lbl, boxmean="sd", marker_color="#38bdf8"))
                p_hit = float(np.mean(vals >= target_thresh) * 100.0)
                summary_rows.append({
                    "Output Target": c_lbl,
                    "Nominal": round(float(y_out[j]), 4),
                    "MC Mean": round(float(np.mean(vals)), 4),
                    "P5 (Downside)": round(float(np.percentile(vals, 5)), 4),
                    "P95 (Upside)": round(float(np.percentile(vals, 95)), 4),
                    f"Prob(≥ {target_thresh:.2f})": f"{p_hit:.1f}%",
                })

            fig_mc.add_hline(y=target_thresh, line_dash="dash", line_color="#facc15")
            fig_mc.update_layout(
                title=f"Monte Carlo Output Distributions ({n_sims} Runs, Weight ±{w_noise_pct}%, Slider ±{x_noise_pct}%)",
                yaxis_title="Simulated Output",
                template="plotly_dark",
                paper_bgcolor="rgba(15, 23, 42, 0.65)",
                plot_bgcolor="rgba(15, 23, 42, 0.35)",
                height=440,
            )
            st.plotly_chart(fig_mc, use_container_width=True)
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    # =========================================================================
    # SUB-TAB 3: MULTI-SCENARIO SIDE-BY-SIDE COMPARISON & BRIEFING PACK
    # =========================================================================
    with sub_comp:
        st.markdown("**Pin 2 to 4 Scenarios** (from current sliders or the Pareto tab) to compare side-by-side and export an HTML Executive Briefing Pack.")
        sc_c1, sc_c2, sc_c3 = st.columns([1.4, 0.9, 0.9])
        with sc_c1:
            new_sc_name = st.text_input("Scenario Label", value=f"Scenario {len(st.session_state[pin_key]) + 1}", key=f"sc_lbl_{model_slug}")
        with sc_c2:
            st.write("")
            st.write("")
            if st.button("📌 Pin Current Sliders", type="primary", use_container_width=True, key=f"pin_cur_{model_slug}"):
                st.session_state[pin_key][new_sc_name.strip() or "Baseline"] = {
                    "inputs": {row_labels[i]: float(input_values[i]) for i in range(n_rows)},
                    "outputs": {col_labels[j]: float(y_out[j]) for j in range(n_cols)},
                }
                st.rerun()
        with sc_c3:
            st.write("")
            st.write("")
            if st.button("🗑️ Clear Pinned", use_container_width=True, key=f"clr_pin_{model_slug}"):
                st.session_state[pin_key] = {}
                st.rerun()

        pinned = st.session_state[pin_key]
        if not pinned:
            st.info("No scenarios pinned yet. Click **📌 Pin Current Sliders** above, adjust your sliders (or pick a Pareto point), and pin a second scenario to compare.")
        else:
            cp1, cp2 = st.columns(2, gap="large")
            with cp1:
                fig_bar = go.Figure()
                for s_name, s_data in pinned.items():
                    fig_bar.add_trace(
                        go.Bar(name=s_name, x=col_labels, y=[s_data["outputs"].get(c, 0.0) for c in col_labels])
                    )
                fig_bar.update_layout(
                    barmode="group",
                    title="Side-by-Side Output Comparison",
                    template="plotly_dark",
                    paper_bgcolor="rgba(15, 23, 42, 0.65)",
                    height=420,
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            with cp2:
                fig_rad = go.Figure()
                for s_name, s_data in pinned.items():
                    vals = [s_data["outputs"].get(c, 0.0) for c in col_labels]
                    fig_rad.add_trace(
                        go.Scatterpolar(r=vals + [vals[0]], theta=col_labels + [col_labels[0]], fill="toself", name=s_name)
                    )
                fig_rad.update_layout(
                    title="Multi-Scenario Radar Profile",
                    template="plotly_dark",
                    paper_bgcolor="rgba(15, 23, 42, 0.65)",
                    height=420,
                )
                st.plotly_chart(fig_rad, use_container_width=True)

            comp_df = pd.DataFrame({s_name: s_data["outputs"] for s_name, s_data in pinned.items()})
            st.dataframe(comp_df.round(4), use_container_width=True)

            brief_html = _export_briefing_html(header_tag, pinned, col_labels, row_labels)
            st.download_button(
                label="📄 Export Boardroom HTML Briefing Pack",
                data=brief_html,
                file_name=f"{model_slug}_executive_briefing.html",
                mime="text/html",
                use_container_width=True,
            )

    # =========================================================================
    # SUB-TAB 4: MATRIX DIFF & STRUCTURAL DRIFT COMPARATOR
    # =========================================================================
    with sub_diff:
        st.markdown("**Compare Active Matrix Against a Baseline** (either the originally loaded CSV or a second uploaded CSV of the same dimensions).")
        diff_upload = st.file_uploader("Optional: Upload Comparison Matrix (.csv)", type=["csv"], key=f"diff_up_{model_slug}")
        W_base = W_csv_orig
        base_name = "Original Loaded CSV"

        if diff_upload is not None:
            try:
                _, dr, dc, _, _, W_up, _ = parse_structured_matrix_csv(diff_upload.getvalue())
                if (dr, dc) == (n_rows, n_cols):
                    W_base = W_up
                    base_name = diff_upload.name
                else:
                    st.warning(f"Dimension mismatch: uploaded CSV is {dr}x{dc}, active matrix is {n_rows}x{n_cols}.")
            except Exception as e:
                st.error(f"Could not parse comparison CSV: {e}")

        W_delta = W_raw - W_base
        fig_diff = go.Figure(
            data=go.Heatmap(
                z=W_delta,
                x=col_labels,
                y=row_labels,
                colorscale="RdBu_r",
                zmid=0.0,
                text=np.round(W_delta, 2),
                texttemplate="%{text}",
                colorbar=dict(title="Delta Weight"),
            )
        )
        fig_diff.update_layout(
            title=f"Structural Weight Drift: Active Matrix minus '{base_name}'",
            template="plotly_dark",
            paper_bgcolor="rgba(15, 23, 42, 0.65)",
            height=440,
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_diff, use_container_width=True)

        cl_old = compute_matrix_clustering(normalize_weights(W_base, norm_mode), row_labels, "Cosine Similarity (Directional Effect)", 0.35)
        cl_new = compute_matrix_clustering(W_norm, row_labels, "Cosine Similarity (Directional Effect)", 0.35)
        mig_df = pd.DataFrame({
            "Input Row": row_labels,
            "Baseline Cluster": [f"C{c}" for c in cl_old["cluster_ids"]],
            "Active Cluster": [f"C{c}" for c in cl_new["cluster_ids"]],
            "Max Cell Shift": np.round(np.max(np.abs(W_delta), axis=1), 3),
            "Migrated?": ["Yes" if cl_old["cluster_ids"][i] != cl_new["cluster_ids"][i] else "No" for i in range(n_rows)],
        })
        st.dataframe(mig_df, use_container_width=True, hide_index=True)

    # =========================================================================
    # SUB-TAB 5: NATURAL-LANGUAGE MATRIX BUILDER (TEXT -> STRUCTURED MATRIX)
    # =========================================================================
    with sub_nl:
        st.markdown("**Paste a strategy memo, process description, or interview notes** to automatically synthesize a structured causal matrix (`-10` to `+10`).")
        nl_text = st.text_area(
            "Domain Description or Notes",
            height=140,
            placeholder="Example: Increasing cloud automation improves margin and reduces outages, while aggressive pricing boosts short-term margin but hurts customer retention...",
            key=f"nl_txt_{model_slug}",
        )
        if st.button("✨ Generate Causal Matrix from Text", type="primary", use_container_width=True, key=f"run_nl_{model_slug}"):
            if not nl_text.strip():
                st.warning("Paste a short description first.")
            else:
                gen_result = None
                if use_gemini_ai and os.environ.get("GOOGLE_API_KEY"):
                    try:
                        from langchain_google_genai import ChatGoogleGenerativeAI
                        llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2)
                        prompt = (
                            "Extract a quantitative cause-and-effect matrix from the text below. "
                            "Return ONLY valid JSON with keys: 'rows' (list of 4-8 input lever names), "
                            "'cols' (list of 3-5 output KPI names), and 'weights' (2D list of integers from -10 to 10, shape len(rows) x len(cols)).\n\n"
                            f"Text:\n{nl_text}"
                        )
                        resp = llm.invoke(prompt)
                        txt = " ".join(b.get("text", "") for b in resp.content if isinstance(b, dict)).strip() if isinstance(resp.content, list) else str(resp.content).strip()
                        txt = txt.strip("`").removeprefix("json").strip()
                        gen_result = json.loads(txt)
                    except Exception:
                        gen_result = None

                if not isinstance(gen_result, dict) or "weights" not in gen_result:
                    words = [w.strip(".,;:!?") for w in nl_text.split() if len(w.strip(".,;:!?")) > 4]
                    uniq = list(dict.fromkeys(words))[:8]
                    r_gen = uniq[:5] if len(uniq) >= 5 else ["Lever_1", "Lever_2", "Lever_3", "Lever_4"]
                    c_gen = ["Outcome_1", "Outcome_2", "Outcome_3"]
                    rng = np.random.default_rng(len(nl_text))
                    gen_result = {
                        "rows": r_gen,
                        "cols": c_gen,
                        "weights": rng.integers(-8, 9, size=(len(r_gen), len(c_gen))).tolist(),
                    }
                st.session_state[f"nl_gen_{model_slug}"] = gen_result

        if f"nl_gen_{model_slug}" in st.session_state:
            gres = st.session_state[f"nl_gen_{model_slug}"]
            gdf = pd.DataFrame(gres["weights"], index=gres["rows"], columns=gres["cols"])
            st.dataframe(gdf, use_container_width=True)
            if st.button("🚀 Load Generated Matrix into Active Studio", use_container_width=True, key=f"load_nl_{model_slug}"):
                st.session_state[model_state_key] = {
                    "row_labels": list(gres["rows"]),
                    "col_labels": list(gres["cols"]),
                    "W": np.array(gres["weights"], dtype=float),
                }
                st.session_state.pop("last_inverse_solution", None)
                st.rerun()

    # =========================================================================
    # SUB-TAB 6: CAUSAL SIDE-EFFECT & BOTTLENECK TRACER
    # =========================================================================
    with sub_trace:
        st.markdown("**Trace Direct Impact & Unintended Secondary Ripples** whenever you move a single lever.")
        tr1, tr2, tr3 = st.columns(3)
        with tr1:
            tr_row = st.selectbox("Select Lever to Move", row_labels, key=f"tr_r_{model_slug}")
        with tr2:
            tr_col = st.selectbox("Intended Target Output", col_labels, key=f"tr_c_{model_slug}")
        with tr3:
            tr_step = st.slider("Hypothetical Lever Shift", -float(in_span) / 2.0, float(in_span) / 2.0, float(in_span) * 0.25, step=0.05, key=f"tr_s_{model_slug}")

        r_i = row_labels.index(tr_row)
        x_shifted = input_values.copy()
        x_shifted[r_i] = float(np.clip(input_values[r_i] + tr_step, in_min, in_max))
        actual_step = float(x_shifted[r_i] - input_values[r_i])
        pct_step = (actual_step / in_span) * 100.0
        y_shifted = forward_neural_pass(x_shifted, W_norm, activation_fn, gain=float(gain))
        y_deltas = y_shifted - y_out

        fig_tr = go.Figure(
            go.Bar(
                x=col_labels,
                y=y_deltas,
                marker_color=[
                    "#facc15" if c == tr_col else ("#34d399" if d >= 0 else "#f43f5e")
                    for c, d in zip(col_labels, y_deltas)
                ],
                text=[f"{d:+.3f}" for d in y_deltas],
                textposition="outside",
            )
        )
        fig_tr.update_layout(
            title=f"Causal Ripple of Moving '{tr_row}' by {actual_step:+.2f} ({pct_step:+.1f}% of range) — Target Highlighted in Gold",
            yaxis_title="Predicted Output Delta",
            template="plotly_dark",
            paper_bgcolor="rgba(15, 23, 42, 0.65)",
            height=420,
        )
        st.plotly_chart(fig_tr, use_container_width=True)

        ripple_df = pd.DataFrame({
            "Output Column": col_labels,
            "Role": ["🎯 Intended Target" if c == tr_col else "🌊 Secondary Side-Effect" for c in col_labels],
            "Raw Link Weight": np.round(W_raw[r_i, :], 2),
            "Baseline": np.round(y_out, 4),
            "After Shift": np.round(y_shifted, 4),
            "Delta": np.round(y_deltas, 4),
        })
        st.dataframe(ripple_df, use_container_width=True, hide_index=True)
