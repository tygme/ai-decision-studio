import os
import html
import json
import math
import time
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.io as pio
from scipy.optimize import differential_evolution, minimize, NonlinearConstraint

st.set_page_config(
    page_title="Executive & Scientific Optimization Studio",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# High-Specificity Dark Glassmorphism & Executive Neon-Slate Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"], .main {
        background: radial-gradient(circle at 85% 10%, #172554 0%, #0b1120 45%, #050811 100%) !important;
        color: #f1f5f9 !important;
    }
    [data-testid="stHeader"] {
        background: rgba(5, 8, 17, 0.4) !important;
        backdrop-filter: blur(10px);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.96) 0%, rgba(9, 13, 24, 0.98) 100%) !important;
        border-right: 1px solid rgba(56, 189, 248, 0.25) !important;
    }
    .hero-banner {
        background: linear-gradient(120deg, rgba(15, 23, 42, 0.88) 0%, rgba(30, 58, 138, 0.45) 55%, rgba(15, 23, 42, 0.92) 100%);
        border: 1px solid rgba(56, 189, 248, 0.4);
        border-radius: 16px;
        padding: 1.35rem 1.75rem;
        margin-bottom: 1.3rem;
        box-shadow: 0 12px 35px rgba(2, 132, 199, 0.18), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #ffffff 0%, #38bdf8 48%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-sub {
        color: #cbd5e1;
        font-size: 0.96rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.9) 0%, rgba(30, 41, 59, 0.65) 100%) !important;
        border: 1px solid rgba(56, 189, 248, 0.28) !important;
        border-radius: 14px !important;
        padding: 0.9rem 1.1rem !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35) !important;
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        color: #38bdf8 !important;
        font-weight: 800 !important;
    }
    .exec-brief {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(30, 41, 59, 0.75) 100%);
        border-left: 4px solid #38bdf8;
        border-top: 1px solid rgba(56, 189, 248, 0.25);
        border-right: 1px solid rgba(56, 189, 248, 0.25);
        border-bottom: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        line-height: 1.65;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
    }
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SAFE_MATH = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "min": np.minimum,
    "max": np.maximum,
    "pi": math.pi,
    "e": math.e,
}


def compile_expression(expr_str: str, var_names: list[str]):
    compiled = compile(expr_str.strip(), "<expr>", "eval")

    def evaluator(var_dict: dict[str, float]) -> float:
        env = {**SAFE_MATH, **var_dict}
        return float(eval(compiled, {"__builtins__": {}}, env))

    _ = evaluator({name: 1.0 for name in var_names})
    return evaluator


def solve_single_problem(
    direction: str,
    objective_expr: str,
    clean_vars: pd.DataFrame,
    clean_cons: pd.DataFrame,
    solver_mode: str,
    max_iter: int,
    seed: int,
    diversity_tol: float = 0.35,
    collect_diverse: bool = True,
    override_values: dict[str, float] | None = None,
    secondary_spec: tuple[str, str, float] | None = None,
):
    override_values = override_values or {}
    var_names = [str(v).strip() for v in clean_vars["name"]]
    obj_fn = compile_expression(objective_expr, var_names)

    sec_fn = None
    sec_sign = 1.0
    lam = 0.0
    if secondary_spec is not None:
        sec_dir, sec_expr, lam = secondary_spec
        sec_fn = compile_expression(sec_expr, var_names)
        sec_sign = -1.0 if sec_dir == "Maximize" else 1.0

    active_names, bounds, x0_active = [], [], []
    fixed_map, out_of_play_map = {}, {}

    for _, row in clean_vars.iterrows():
        vname = str(row["name"]).strip()
        mode = row["mode"]
        vmin = float(row["min"]) if pd.notna(row["min"]) else -100.0
        vmax = float(row["max"]) if pd.notna(row["max"]) else 100.0
        vval = float(override_values[vname]) if vname in override_values else (float(row["value"]) if pd.notna(row["value"]) else 0.0)

        if mode == "Free (Optimize)":
            if vmin >= vmax:
                raise ValueError(f"Variable `{vname}`: Min ({vmin}) must be strictly less than Max ({vmax}).")
            active_names.append(vname)
            bounds.append((vmin, vmax))
            x0_active.append(np.clip(vval, vmin, vmax))
        elif mode == "Fixed at Value":
            fixed_map[vname] = vval
        else:
            out_of_play_map[vname] = float(override_values[vname]) if vname in override_values else 0.0

    def unpack_full_vars(x_active: np.ndarray) -> dict[str, float]:
        full = {**out_of_play_map, **fixed_map}
        for name, val in zip(active_names, x_active):
            full[name] = float(val)
        return full

    hard_scipy_constraints = []
    soft_terms = []
    all_compiled_cons = []

    for _, row in clean_cons.iterrows():
        cname = str(row.get("name", "Constraint"))
        cexpr = str(row["expr"])
        cop = str(row["op"])
        target_key = f"target:{cname}"
        ctarget = float(override_values[target_key]) if target_key in override_values else float(row["target"])
        ctype = str(row["type"])
        cweight = float(row["weight"]) if pd.notna(row["weight"]) else 10.0

        g_fn = compile_expression(cexpr, var_names)
        all_compiled_cons.append((cname, cexpr, cop, ctarget, ctype, cweight, g_fn))

        if ctype == "Hard":
            lb = -np.inf if cop == "<=" else ctarget
            ub = np.inf if cop == ">=" else ctarget

            def make_nlc(fn, lower, upper):
                return NonlinearConstraint(
                    lambda x_act: fn(unpack_full_vars(x_act)),
                    lb=lower,
                    ub=upper,
                )

            hard_scipy_constraints.append(make_nlc(g_fn, lb, ub))
        else:
            soft_terms.append((g_fn, cop, ctarget, cweight))

    def compute_soft_penalty(full_vars: dict[str, float]) -> float:
        total_pen = 0.0
        for g_fn, cop, ctarget, cweight in soft_terms:
            val = g_fn(full_vars)
            viol = max(0.0, val - ctarget) if cop == "<=" else max(0.0, ctarget - val) if cop == ">=" else abs(val - ctarget)
            total_pen += cweight * (viol ** 2)
        return total_pen

    def hard_violation_sum(full_vars: dict[str, float]) -> float:
        hv = 0.0
        for _, _, cop, ctarget, ctype, _, g_fn in all_compiled_cons:
            if ctype == "Hard":
                val = g_fn(full_vars)
                viol = max(0.0, val - ctarget) if cop == "<=" else max(0.0, ctarget - val) if cop == ">=" else abs(val - ctarget)
                hv += viol
        return hv

    sign = -1.0 if direction == "Maximize" else 1.0

    def penalized_objective(x_active: np.ndarray) -> float:
        full = unpack_full_vars(x_active)
        primary_term = sign * obj_fn(full)
        if sec_fn is not None:
            secondary_term = sec_sign * sec_fn(full)
            blended = (1.0 - lam) * primary_term + lam * secondary_term
        else:
            blended = primary_term
        return blended + compute_soft_penalty(full)

    candidate_vectors = []

    if len(active_names) == 0:
        best_active = np.array([])
        candidate_vectors.append(best_active)
    else:
        def record_step(xk, convergence=0.0):
            if collect_diverse:
                candidate_vectors.append(np.array(xk, dtype=float))

        if solver_mode.startswith("Hybrid"):
            res = differential_evolution(
                penalized_objective,
                bounds=bounds,
                constraints=hard_scipy_constraints,
                maxiter=int(max_iter),
                seed=int(seed),
                polish=True,
                tol=1e-7,
                callback=record_step if collect_diverse else None,
            )
            best_active = res.x
            candidate_vectors.append(np.array(best_active, dtype=float))
        else:
            res = minimize(
                penalized_objective,
                x0=np.array(x0_active),
                method="trust-constr" if hard_scipy_constraints else "L-BFGS-B",
                bounds=bounds,
                constraints=hard_scipy_constraints,
                options={"maxiter": int(max_iter) * 4},
            )
            best_active = res.x
            candidate_vectors.append(np.array(best_active, dtype=float))

        if collect_diverse:
            rng = np.random.default_rng(int(seed))
            for _ in range(8):
                x_probe = np.array([rng.uniform(lo, hi) for lo, hi in bounds])
                p_res = minimize(
                    penalized_objective,
                    x0=x_probe,
                    method="trust-constr" if hard_scipy_constraints else "L-BFGS-B",
                    bounds=bounds,
                    constraints=hard_scipy_constraints,
                    options={"maxiter": 150},
                )
                candidate_vectors.append(np.array(p_res.x, dtype=float))

    scored_candidates = []
    for vec in candidate_vectors:
        f_vars = unpack_full_vars(vec)
        hv = hard_violation_sum(f_vars)
        raw_o = obj_fn(f_vars)
        sec_o = sec_fn(f_vars) if sec_fn is not None else 0.0
        s_pen = compute_soft_penalty(f_vars)
        net_u = (raw_o - s_pen) if direction == "Maximize" else (raw_o + s_pen)
        sort_key = (0 if hv <= 1e-3 else 1, -net_u if direction == "Maximize" else net_u)
        scored_candidates.append((sort_key, vec, f_vars, raw_o, s_pen, net_u, hv, sec_o))

    scored_candidates.sort(key=lambda item: item[0])

    top_diverse = []
    for item in scored_candidates:
        vec = item[1]
        if len(vec) == 0:
            top_diverse.append(item)
            break
        if all(np.linalg.norm(vec - kept[1]) >= diversity_tol for kept in top_diverse):
            top_diverse.append(item)
        if len(top_diverse) == 5:
            break

    return {
        "top_diverse": top_diverse,
        "best_item": top_diverse[0],
        "obj_fn": obj_fn,
        "sec_fn": sec_fn,
        "active_names": active_names,
        "bounds": bounds,
        "fixed_map": fixed_map,
        "out_of_play_map": out_of_play_map,
        "all_compiled_cons": all_compiled_cons,
    }


def run_monte_carlo_stress_test(
    best_full: dict[str, float],
    clean_vars: pd.DataFrame,
    obj_fn,
    nominal_compiled_cons: list,
    direction: str,
    n_samples: int,
    noise_pct: float,
    perturb_fixed: bool,
    seed: int,
):
    rng = np.random.default_rng(int(seed) + 999)
    n_samples = int(n_samples)
    frac = float(noise_pct) / 100.0

    sample_columns: dict[str, np.ndarray] = {}
    for _, row in clean_vars.iterrows():
        vname = str(row["name"]).strip()
        mode = row["mode"]
        base_val = best_full[vname]
        vmin = float(row["min"]) if pd.notna(row["min"]) else -100.0
        vmax = float(row["max"]) if pd.notna(row["max"]) else 100.0
        span = max(1e-6, vmax - vmin)

        if mode == "Free (Optimize)":
            sigma = frac * span
            draws = rng.normal(loc=base_val, scale=sigma, size=n_samples)
            sample_columns[vname] = np.clip(draws, vmin, vmax)
        elif mode == "Fixed at Value" and perturb_fixed:
            sigma = frac * max(1.0, abs(base_val))
            sample_columns[vname] = rng.normal(loc=base_val, scale=sigma, size=n_samples)
        else:
            sample_columns[vname] = np.full(n_samples, base_val, dtype=float)

    raw_objs = np.empty(n_samples, dtype=float)
    soft_pens = np.empty(n_samples, dtype=float)
    hard_viols = np.zeros(n_samples, dtype=float)
    per_rule_breach = {c[0]: 0 for c in nominal_compiled_cons}
    per_rule_viol_samples = {c[0]: np.zeros(n_samples, dtype=float) for c in nominal_compiled_cons}

    for i in range(n_samples):
        pt = {vn: float(sample_columns[vn][i]) for vn in sample_columns}
        raw_objs[i] = obj_fn(pt)
        sp = 0.0
        hv = 0.0
        for cname, _, cop, ctarget, ctype, cweight, g_fn in nominal_compiled_cons:
            lhs = g_fn(pt)
            viol = max(0.0, lhs - ctarget) if cop == "<=" else max(0.0, ctarget - lhs) if cop == ">=" else abs(lhs - ctarget)
            per_rule_viol_samples[cname][i] = viol
            if viol > 1e-4:
                per_rule_breach[cname] += 1
            if ctype == "Hard":
                hv += viol
            else:
                sp += cweight * (viol ** 2)
        soft_pens[i] = sp
        hard_viols[i] = hv

    net_utils = (raw_objs - soft_pens) if direction == "Maximize" else (raw_objs + soft_pens)
    feasible_mask = hard_viols <= 1e-4
    survival_rate = float(np.mean(feasible_mask) * 100.0)

    return {
        "raw_objs": raw_objs,
        "soft_pens": soft_pens,
        "net_utils": net_utils,
        "hard_viols": hard_viols,
        "survival_rate": survival_rate,
        "per_rule_breach_pct": {k: round(100.0 * v / n_samples, 2) for k, v in per_rule_breach.items()},
        "per_rule_viol_samples": per_rule_viol_samples,
        "mean_obj": float(np.mean(raw_objs)),
        "std_obj": float(np.std(raw_objs)),
        "p05_obj": float(np.percentile(raw_objs, 5)),
        "p95_obj": float(np.percentile(raw_objs, 95)),
        "max_hard_viol": float(np.max(hard_viols)),
    }


def solve_with_robust_backoff(
    direction: str,
    objective_expr: str,
    clean_vars: pd.DataFrame,
    clean_cons: pd.DataFrame,
    solver_mode: str,
    max_iter: int,
    seed: int,
    diversity_tol: float,
    mc_samples: int,
    mc_noise_pct: float,
    mc_perturb_fixed: bool,
    enable_backoff: bool,
    target_survival_pct: float,
    max_backoff_steps: int,
):
    nominal_solved = solve_single_problem(
        direction=direction,
        objective_expr=objective_expr,
        clean_vars=clean_vars,
        clean_cons=clean_cons,
        solver_mode=solver_mode,
        max_iter=max_iter,
        seed=seed,
        diversity_tol=diversity_tol,
        collect_diverse=True,
    )
    nominal_cons = nominal_solved["all_compiled_cons"]
    nominal_best_full = nominal_solved["best_item"][2]
    nominal_raw_obj = nominal_solved["best_item"][3]

    nominal_mc = run_monte_carlo_stress_test(
        best_full=nominal_best_full,
        clean_vars=clean_vars,
        obj_fn=nominal_solved["obj_fn"],
        nominal_compiled_cons=nominal_cons,
        direction=direction,
        n_samples=mc_samples,
        noise_pct=mc_noise_pct,
        perturb_fixed=mc_perturb_fixed,
        seed=seed,
    )

    backoff_history = [
        {
            "Iteration": "0 (Nominal)",
            "Survival Rate (%)": round(nominal_mc["survival_rate"], 2),
            "Raw f₁(x)": round(nominal_raw_obj, 5),
            "Net Utility": round(nominal_solved["best_item"][5], 5),
            "Active Tightening Margins": "None (Nominal Limits)",
        }
    ]

    if not enable_backoff or nominal_mc["survival_rate"] >= target_survival_pct:
        return {
            "final_solved": nominal_solved,
            "final_mc": nominal_mc,
            "nominal_solved": nominal_solved,
            "nominal_mc": nominal_mc,
            "tightened_targets": {},
            "backoff_history": backoff_history,
            "backoff_applied": False,
        }

    current_overrides: dict[str, float] = {}
    current_solved = nominal_solved
    current_mc = nominal_mc

    hard_rows = clean_cons[clean_cons["type"] == "Hard"]
    n_hard = max(1, len(hard_rows))
    per_rule_alpha = (1.0 - (target_survival_pct / 100.0)) / n_hard
    quantile_level = float(np.clip(100.0 * (1.0 - per_rule_alpha), 80.0, 99.8))

    for step in range(1, int(max_backoff_steps) + 1):
        any_updated = False
        margin_notes = []

        for _, row in hard_rows.iterrows():
            cname = str(row["name"]).strip()
            cop = str(row["op"]).strip()
            orig_target = float(row["target"])
            key = f"target:{cname}"
            prev_target = current_overrides.get(key, orig_target)

            viol_arr = current_mc["per_rule_viol_samples"].get(cname)
            if viol_arr is None:
                continue

            breach_frac = float(np.mean(viol_arr > 1e-4))
            if breach_frac > per_rule_alpha:
                q_excess = float(np.percentile(viol_arr, quantile_level))
                step_margin = max(q_excess, 0.015 * max(1.0, abs(orig_target))) * (1.0 + 0.15 * (step - 1))

                if cop == "<=":
                    new_target = prev_target - step_margin
                elif cop == ">=":
                    new_target = prev_target + step_margin
                else:
                    continue

                current_overrides[key] = new_target
                any_updated = True
                margin_notes.append(f"{cname}: {orig_target:.3f} → {new_target:.3f}")

        if not any_updated:
            break

        candidate_solved = solve_single_problem(
            direction=direction,
            objective_expr=objective_expr,
            clean_vars=clean_vars,
            clean_cons=clean_cons,
            solver_mode=solver_mode,
            max_iter=max_iter,
            seed=seed + step * 17,
            diversity_tol=diversity_tol,
            collect_diverse=True,
            override_values=current_overrides,
        )

        if candidate_solved["best_item"][6] > 1e-2:
            backoff_history.append({
                "Iteration": f"{step} (Stopped)",
                "Survival Rate (%)": round(current_mc["survival_rate"], 2),
                "Raw f₁(x)": round(candidate_solved["best_item"][3], 5),
                "Net Utility": round(candidate_solved["best_item"][5], 5),
                "Active Tightening Margins": "Hit feasibility boundary — kept prior feasible design",
            })
            break

        current_solved = candidate_solved
        current_mc = run_monte_carlo_stress_test(
            best_full=current_solved["best_item"][2],
            clean_vars=clean_vars,
            obj_fn=current_solved["obj_fn"],
            nominal_compiled_cons=nominal_cons,
            direction=direction,
            n_samples=mc_samples,
            noise_pct=mc_noise_pct,
            perturb_fixed=mc_perturb_fixed,
            seed=seed,
        )

        backoff_history.append({
            "Iteration": f"{step}",
            "Survival Rate (%)": round(current_mc["survival_rate"], 2),
            "Raw f₁(x)": round(current_solved["best_item"][3], 5),
            "Net Utility": round(current_solved["best_item"][5], 5),
            "Active Tightening Margins": "; ".join(margin_notes),
        })

        if current_mc["survival_rate"] >= target_survival_pct:
            break

    return {
        "final_solved": current_solved,
        "final_mc": current_mc,
        "nominal_solved": nominal_solved,
        "nominal_mc": nominal_mc,
        "tightened_targets": current_overrides,
        "backoff_history": backoff_history,
        "backoff_applied": len(current_overrides) > 0,
    }


def build_standalone_html_report(
    model_name: str,
    direction: str,
    objective_expr: str,
    kpis: dict[str, str],
    brief_lines: list[str],
    ai_commentary: str | None,
    figures: list[go.Figure],
    rank_df: pd.DataFrame,
    var_audit_df: pd.DataFrame,
    con_audit_df: pd.DataFrame,
) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-label">{html.escape(k)}</div><div class="kpi-val">{html.escape(v)}</div></div>'
        for k, v in kpis.items()
    )
    brief_html = "".join(f"<li>{html.escape(line)}</li>" for line in brief_lines)

    ai_section = ""
    if ai_commentary:
        safe_ai = html.escape(ai_commentary).replace("\n", "<br>")
        ai_section = f"""
        <div class="card ai-card">
            <h3>✨ Strategic &amp; Scientific AI Interpretation</h3>
            <div>{safe_ai}</div>
        </div>
        """

    charts_html = ""
    first_chart = True
    for fig in figures:
        if fig is not None:
            snippet = pio.to_html(
                fig,
                full_html=False,
                include_plotlyjs="cdn" if first_chart else False,
                config={"responsive": True},
            )
            first_chart = False
            charts_html += f'<div class="chart-box">{snippet}</div>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(model_name)} — Optimization Executive Report</title>
<style>
  body {{
    margin: 0; padding: 2rem; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at 85% 10%, #172554 0%, #0b1120 50%, #050811 100%);
    color: #f1f5f9; line-height: 1.55;
  }}
  .wrap {{ max-width: 1280px; margin: 0 auto; }}
  .banner {{
    background: linear-gradient(120deg, rgba(15,23,42,0.92), rgba(30,58,138,0.5));
    border: 1px solid rgba(56,189,248,0.4); border-radius: 16px; padding: 1.5rem 2rem; margin-bottom: 1.5rem;
  }}
  h1 {{ margin: 0 0 0.35rem 0; font-size: 1.75rem; color: #38bdf8; }}
  .meta {{ color: #94a3b8; font-size: 0.9rem; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin-bottom: 1.5rem; }}
  .kpi {{
    background: rgba(15,23,42,0.9); border: 1px solid rgba(56,189,248,0.28);
    border-radius: 12px; padding: 1rem 1.2rem;
  }}
  .kpi-label {{ color: #94a3b8; font-size: 0.82rem; font-weight: 600; text-transform: uppercase; }}
  .kpi-val {{ color: #38bdf8; font-size: 1.45rem; font-weight: 800; margin-top: 0.25rem; }}
  .card {{
    background: rgba(15,23,42,0.88); border: 1px solid rgba(148,163,184,0.22);
    border-radius: 14px; padding: 1.25rem 1.5rem; margin-bottom: 1.5rem;
  }}
  .ai-card {{ border-left: 4px solid #a855f7; }}
  h2, h3 {{ color: #e2e8f0; margin-top: 0; }}
  .charts-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(540px, 1fr)); gap: 1.25rem; margin-bottom: 1.5rem; }}
  .chart-box {{
    background: rgba(15,23,42,0.88); border: 1px solid rgba(56,189,248,0.22);
    border-radius: 14px; padding: 0.75rem; overflow: hidden;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th, td {{ padding: 0.6rem 0.75rem; border-bottom: 1px solid rgba(148,163,184,0.18); text-align: left; }}
  th {{ background: rgba(30,41,59,0.8); color: #38bdf8; font-weight: 700; }}
  tr:hover {{ background: rgba(56,189,248,0.06); }}
  code {{ background: rgba(30,41,59,0.9); padding: 0.15rem 0.4rem; border-radius: 5px; color: #7dd3fc; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="banner">
    <h1>💠 {html.escape(model_name)}</h1>
    <div class="meta">Generated {timestamp} &bull; Goal: <strong>{html.escape(direction)}</strong> &bull; Objective: <code>{html.escape(objective_expr)}</code></div>
  </div>
  <div class="kpi-grid">{kpi_html}</div>
  <div class="card">
    <h2>📋 Executive &amp; Scientific Decision Summary</h2>
    <ul>{brief_html}</ul>
  </div>
  {ai_section}
  <div class="charts-grid">{charts_html}</div>
  <div class="card">
    <h2>🏆 Top-5 Ranked Candidate Solutions</h2>
    {rank_df.to_html(index=False, border=0)}
  </div>
  <div class="card">
    <h2>🔍 Variable Role &amp; Solution Audit</h2>
    {var_audit_df.to_html(index=False, border=0)}
  </div>
  <div class="card">
    <h2>🛡️ Hard &amp; Soft Constraint Audit</h2>
    {con_audit_df.to_html(index=False, border=0)}
  </div>
</div>
</body>
</html>"""


PRESETS = {
    "Capital Allocation & Margin Portfolio (Executive Demo)": {
        "model_name": "Q1 Strategic Capital & Margin Optimizer",
        "direction": "Maximize",
        "objective": "24*x_cloud + 31*x_ai - 1.4*(x_cloud**2) - 1.9*(x_ai**2) + 9*sin(x_ops) + 6*x_legacy",
        "sec_direction": "Minimize",
        "sec_objective": "0.9*(x_cloud**2) + 1.6*(x_ai**2) + 2.5*x_ai",
        "variables": [
            {"name": "x_cloud",  "mode": "Free (Optimize)", "min": 0.0, "max": 12.0, "value": 4.0},
            {"name": "x_ai",     "mode": "Free (Optimize)", "min": 0.0, "max": 12.0, "value": 5.0},
            {"name": "x_ops",    "mode": "Fixed at Value",  "min": 0.0, "max": 6.28, "value": 1.57},
            {"name": "x_legacy", "mode": "Out of Play",     "min": 0.0, "max": 10.0, "value": 0.0},
        ],
        "constraints": [
            {"name": "Total CapEx Ceiling ($M)", "expr": "1.8*x_cloud + 2.4*x_ai + x_legacy", "op": "<=", "target": 18.0, "type": "Hard", "weight": 100.0},
            {"name": "Minimum Growth Floor",     "expr": "x_cloud + x_ai",                    "op": ">=", "target": 5.5,  "type": "Hard", "weight": 100.0},
            {"name": "Portfolio Balance Target", "expr": "x_ai - x_cloud",                    "op": "==", "target": 1.0,  "type": "Soft", "weight": 18.0},
        ],
    },
    "Non-Convex Reactor Yield & Purity (Scientific Demo)": {
        "model_name": "Catalytic Reactor Multi-Constraint Yield Model",
        "direction": "Maximize",
        "objective": "85 - 0.8*(temp - 6.5)**2 - 1.5*(pressure - 4.2)**2 + 6*cos(temp - pressure) - 0.4*(catalyst - 3.0)**2",
        "sec_direction": "Minimize",
        "sec_objective": "1.8*temp + 2.4*pressure + 3.5*catalyst",
        "variables": [
            {"name": "temp",     "mode": "Free (Optimize)", "min": 1.0, "max": 12.0, "value": 6.0},
            {"name": "pressure", "mode": "Free (Optimize)", "min": 1.0, "max": 10.0, "value": 4.0},
            {"name": "catalyst", "mode": "Free (Optimize)", "min": 0.5, "max": 8.0,  "value": 3.0},
            {"name": "purge",    "mode": "Out of Play",     "min": 0.0, "max": 5.0,  "value": 0.0},
        ],
        "constraints": [
            {"name": "Thermal Safety Limit",    "expr": "temp + 1.4*pressure", "op": "<=", "target": 13.5, "type": "Hard", "weight": 100.0},
            {"name": "Minimum Purity Index",    "expr": "2*pressure + catalyst", "op": ">=", "target": 9.5,  "type": "Hard", "weight": 100.0},
            {"name": "Soft Catalyst Cost Goal", "expr": "catalyst",              "op": "<=", "target": 2.6,  "type": "Soft", "weight": 22.0},
        ],
    },
}


def load_state_from_dict(data: dict):
    st.session_state["model_name"] = data.get("model_name", "Untitled Optimization Model")
    st.session_state["direction"] = data.get("direction", "Maximize")
    st.session_state["objective"] = data.get("objective", "")
    st.session_state["sec_direction"] = data.get("sec_direction", "Minimize")
    st.session_state["sec_objective"] = data.get("sec_objective", "x_cloud + x_ai")
    st.session_state["vars_df"] = pd.DataFrame(data.get("variables", []))
    st.session_state["cons_df"] = pd.DataFrame(data.get("constraints", []))


if "model_name" not in st.session_state:
    load_state_from_dict(PRESETS[list(PRESETS.keys())[0]])


st.markdown(
    """
    <div class="hero-banner">
        <p class="hero-title">💠 Decision & Constrained Optimization Studio</p>
        <p class="hero-sub">Global Differential Evolution + Trust-Region Polishing &bull; Chance-Constrained Robust Back-Off &bull; Pareto &amp; Monte Carlo Stress-Testing</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("📁 Model Library & JSON I/O")
    preset_choice = st.selectbox("Demo Scenarios", list(PRESETS.keys()))
    if st.button("Load Demo Scenario", use_container_width=True):
        load_state_from_dict(PRESETS[preset_choice])
        st.rerun()

    st.divider()
    uploaded_json = st.file_uploader("Import Saved Model (.json)", type=["json"])
    if uploaded_json is not None:
        try:
            imported = json.load(uploaded_json)
            if st.button("Apply Imported JSON", use_container_width=True):
                load_state_from_dict(imported)
                st.rerun()
        except Exception as e:
            st.error(f"Invalid JSON file: {e}")

    st.divider()
    st.header("⚙️ Solver & Visual Controls")
    solver_mode = st.radio(
        "Search Strategy",
        ["Hybrid Global + Local Polish", "Local Trust-Region Only"],
    )
    surface_style = st.radio(
        "Landscape Projection Mode",
        ["3D Surface + Contour Base", "2D High-Res Contour Heatmap"],
    )
    max_iter = st.slider("Global Search Generations", 50, 800, 200, step=50)
    diversity_tol = st.slider("Top-5 Candidate Diversity Radius", 0.05, 2.00, 0.35, step=0.05)
    seed = st.number_input("Deterministic Seed", value=42, step=1)

    st.divider()
    st.header("🎲 Monte Carlo & Robust Back-Off")
    mc_samples = st.slider("Monte Carlo Trials (N)", 100, 2000, 600, step=100)
    mc_noise_pct = st.slider("Gaussian Noise σ (% of Variable Span)", 0.5, 20.0, 4.0, step=0.5)
    mc_perturb_fixed = st.checkbox("Also Perturb 'Fixed' Parameters", value=False)

    enable_backoff = st.checkbox(
        "🛡️ Enable Chance-Constrained Robust Back-Off",
        value=True,
        help="Automatically tightens breached hard constraints until noisy Monte Carlo survival clears your target threshold.",
    )
    target_survival_pct = st.select_slider(
        "Target MC Survival Threshold (%)",
        options=[90.0, 95.0, 99.0],
        value=95.0,
        disabled=not enable_backoff,
    )
    max_backoff_steps = st.slider(
        "Max Back-Off Tightening Steps",
        1, 10, 5,
        disabled=not enable_backoff,
    )

    st.divider()
    enable_ai_brief = st.checkbox(
        "Enhance Executive Memo with Gemini",
        value=bool(os.environ.get("GOOGLE_API_KEY")),
    )


h1, h2, h3 = st.columns([2.2, 1.0, 2.8])
with h1:
    model_name = st.text_input("Model Name", value=st.session_state["model_name"])
with h2:
    direction = st.selectbox(
        "Primary Goal",
        ["Maximize", "Minimize"],
        index=0 if st.session_state["direction"] == "Maximize" else 1,
    )
with h3:
    objective_expr = st.text_input(
        "Primary Objective Function f₁(x)",
        value=st.session_state["objective"],
        help="Supports +, -, *, /, ** and sin, cos, tan, exp, log, log10, sqrt, abs, min, max, pi, e",
    )

col_left, col_right = st.columns([1.05, 1.15], gap="large")

with col_left:
    st.subheader("1. Decision Variables")
    st.caption("**Free:** Optimized in `[min, max]` • **Fixed:** Clamped to `value` • **Out of Play:** Excluded (held at `0.0`).")
    vars_df = st.data_editor(
        st.session_state["vars_df"],
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "name": st.column_config.TextColumn("Variable", required=True),
            "mode": st.column_config.SelectboxColumn(
                "Role",
                options=["Free (Optimize)", "Fixed at Value", "Out of Play"],
                required=True,
            ),
            "min": st.column_config.NumberColumn("Min", format="%.3f"),
            "max": st.column_config.NumberColumn("Max", format="%.3f"),
            "value": st.column_config.NumberColumn("Fixed / Init", format="%.3f"),
        },
        key="vars_editor",
    )

with col_right:
    st.subheader("2. Hard & Soft Weighted Constraints")
    st.caption("**Hard:** Strictly enforced (`<=`, `>=`, `==`) • **Soft:** Adds `weight × (violation)²` penalty.")
    cons_df = st.data_editor(
        st.session_state["cons_df"],
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "name": st.column_config.TextColumn("Rule Name", required=True),
            "expr": st.column_config.TextColumn("Expression g(x)", required=True),
            "op": st.column_config.SelectboxColumn("Op", options=["<=", ">=", "=="], required=True),
            "target": st.column_config.NumberColumn("Target", format="%.3f", required=True),
            "type": st.column_config.SelectboxColumn("Type", options=["Hard", "Soft"], required=True),
            "weight": st.column_config.NumberColumn("Weight", min_value=0.0, format="%.1f"),
        },
        key="cons_editor",
    )

export_payload = {
    "model_name": model_name,
    "exported_at": datetime.now().isoformat(timespec="seconds"),
    "direction": direction,
    "objective": objective_expr,
    "sec_direction": st.session_state.get("sec_direction", "Minimize"),
    "sec_objective": st.session_state.get("sec_objective", ""),
    "variables": vars_df.dropna(subset=["name"]).to_dict(orient="records"),
    "constraints": cons_df.dropna(subset=["expr"]).to_dict(orient="records"),
}

st.divider()
workspace_mode = st.radio(
    "Execution Mode",
    [
        "🎯 Single-Scenario Interactive Studio",
        "⚖️ Pareto Frontier Explorer (2-Objective Trade-Off)",
        "📊 Batch Scenario Runner (CSV Sweep)",
    ],
    horizontal=True,
)

# =============================================================================
# MODE A: SINGLE-SCENARIO INTERACTIVE STUDIO
# =============================================================================
if workspace_mode.startswith("🎯"):
    b1, b2 = st.columns([3, 1])
    with b1:
        run_clicked = st.button("🚀 Solve & Render Visual Decision Suite", type="primary", use_container_width=True)
    with b2:
        st.download_button(
            label="💾 Export Model (.json)",
            data=json.dumps(export_payload, indent=2),
            file_name=f"{model_name.lower().replace(' ', '_')}.json",
            mime="application/json",
            use_container_width=True,
        )

    if run_clicked:
        try:
            t_start = time.time()
            clean_vars = vars_df.dropna(subset=["name"]).copy()
            clean_cons = cons_df.dropna(subset=["expr"]).copy()
            var_names = [str(v).strip() for v in clean_vars["name"]]
            if len(set(var_names)) != len(var_names):
                st.error("Duplicate variable names detected. Each variable must have a unique name.")
                st.stop()

            with st.spinner("Solving optimization & running Monte Carlo chance-constrained back-off..."):
                robust_bundle = solve_with_robust_backoff(
                    direction=direction,
                    objective_expr=objective_expr,
                    clean_vars=clean_vars,
                    clean_cons=clean_cons,
                    solver_mode=solver_mode,
                    max_iter=int(max_iter),
                    seed=int(seed),
                    diversity_tol=float(diversity_tol),
                    mc_samples=int(mc_samples),
                    mc_noise_pct=float(mc_noise_pct),
                    mc_perturb_fixed=bool(mc_perturb_fixed),
                    enable_backoff=bool(enable_backoff),
                    target_survival_pct=float(target_survival_pct),
                    max_backoff_steps=int(max_backoff_steps),
                )

            solved = robust_bundle["final_solved"]
            mc_res = robust_bundle["final_mc"]
            nominal_solved = robust_bundle["nominal_solved"]
            nominal_mc = robust_bundle["nominal_mc"]
            tightened_targets = robust_bundle["tightened_targets"]
            backoff_history = robust_bundle["backoff_history"]
            backoff_applied = robust_bundle["backoff_applied"]

            top_diverse = solved["top_diverse"]
            best_item = solved["best_item"]
            best_full = best_item[2]
            raw_best_obj = best_item[3]
            total_soft_pen = best_item[4]
            effective_score = best_item[5]
            hard_feasible = best_item[6] <= 1e-3
            obj_fn = solved["obj_fn"]
            active_names = solved["active_names"]
            bounds = solved["bounds"]
            fixed_map = solved["fixed_map"]
            out_of_play_map = solved["out_of_play_map"]
            nominal_compiled_cons = nominal_solved["all_compiled_cons"]
            solve_ms = (time.time() - t_start) * 1000.0

            st.subheader(f"3. Optimal Solution & Robustness — {model_name}")
            k1, k2, k3, k4, k5 = st.columns(5)
            obj_delta = raw_best_obj - nominal_solved["best_item"][3]
            k1.metric(
                f"{direction}d Objective f₁(x)",
                f"{raw_best_obj:,.4f}",
                delta=f"{obj_delta:+.4f} vs nominal" if backoff_applied else None,
            )
            k2.metric("Soft Penalty Cost", f"{total_soft_pen:,.4f}")
            k3.metric("Net Utility Score", f"{effective_score:,.4f}")
            surv_delta = mc_res["survival_rate"] - nominal_mc["survival_rate"]
            k4.metric(
                f"MC Survival (σ={mc_noise_pct:.1f}%)",
                f"{mc_res['survival_rate']:.1f}%",
                delta=f"{surv_delta:+.1f}% via back-off" if backoff_applied else None,
            )
            k5.metric("Total Compute Time", f"{solve_ms:.0f} ms")

            if backoff_applied:
                st.success(
                    f"🛡️ **Chance-Constrained Robust Back-Off Active:** Tightened **{len(tightened_targets)}** hard constraint(s) "
                    f"to lift Monte Carlo survival from **{nominal_mc['survival_rate']:.1f}%** → **{mc_res['survival_rate']:.1f}%** "
                    f"(Target: **{target_survival_pct:.0f}%**)."
                )
            elif enable_backoff and mc_res["survival_rate"] >= target_survival_pct:
                st.info(
                    f"🛡️ **Nominal Solution Already Robust:** Achieved **{mc_res['survival_rate']:.1f}%** Monte Carlo survival "
                    f"(clears the **{target_survival_pct:.0f}%** target without needing constraint back-off)."
                )

            if not hard_feasible:
                st.warning("⚠️ Hard constraints could not be strictly satisfied inside the given variable bounds. Widen variable bounds or relax a hard rule.")

            sens_rows = []
            for idx, vname in enumerate(active_names):
                lo, hi = bounds[idx]
                span = hi - lo
                eps = max(1e-4, 0.02 * span)
                pt_plus = dict(best_full)
                pt_minus = dict(best_full)
                pt_plus[vname] = min(hi, best_full[vname] + eps)
                pt_minus[vname] = max(lo, best_full[vname] - eps)
                denom = pt_plus[vname] - pt_minus[vname]
                grad = (obj_fn(pt_plus) - obj_fn(pt_minus)) / denom if denom > 0 else 0.0
                swing = abs(grad) * (0.10 * span)
                sens_rows.append({
                    "Variable": vname,
                    "Marginal Slope (df/dx)": round(grad, 4),
                    "10%-Range Impact": round(swing, 4),
                    "Signed 10% Shift": round(grad * (0.10 * span), 4),
                })
            sens_df = pd.DataFrame(sens_rows).sort_values("10%-Range Impact", ascending=True) if sens_rows else pd.DataFrame()

            fig_land = None
            if len(active_names) >= 2:
                v1, v2 = active_names[0], active_names[1]
                b1, b2 = bounds[0], bounds[1]
                g1 = np.linspace(b1[0], b1[1], 45)
                g2 = np.linspace(b2[0], b2[1], 45)
                Z = np.zeros((len(g2), len(g1)))
                for i, y_val in enumerate(g2):
                    for j, x_val in enumerate(g1):
                        pt = dict(best_full)
                        pt[v1] = float(x_val)
                        pt[v2] = float(y_val)
                        Z[i, j] = obj_fn(pt)

                if surface_style.startswith("3D"):
                    fig_land = go.Figure(
                        data=[
                            go.Surface(
                                x=g1, y=g2, z=Z,
                                colorscale="Plasma",
                                opacity=0.88,
                                contours=dict(
                                    z=dict(show=True, usecolormap=True, highlightcolor="#38bdf8", project_z=True)
                                ),
                                showscale=True,
                            ),
                            go.Scatter3d(
                                x=[item[2][v1] for item in top_diverse],
                                y=[item[2][v2] for item in top_diverse],
                                z=[item[3] for item in top_diverse],
                                mode="markers+text",
                                text=[f"#{i+1}" for i in range(len(top_diverse))],
                                textposition="top center",
                                marker=dict(
                                    size=[11] + [7] * (len(top_diverse) - 1),
                                    color=["#ef4444"] + ["#38bdf8"] * (len(top_diverse) - 1),
                                    symbol="diamond",
                                    line=dict(color="white", width=2),
                                ),
                                name="Top-5 Solutions",
                            ),
                        ]
                    )
                    fig_land.update_layout(
                        title=f"3D Objective Topology & Top-5 Peaks ({v1} vs {v2})",
                        scene=dict(xaxis_title=v1, yaxis_title=v2, zaxis_title="f₁(x)", bgcolor="rgba(0,0,0,0)"),
                        template="plotly_dark",
                        paper_bgcolor="rgba(15, 23, 42, 0.6)",
                        height=460,
                        margin=dict(t=50, b=10, l=10, r=10),
                    )
                else:
                    fig_land = go.Figure(
                        data=[
                            go.Contour(x=g1, y=g2, z=Z, colorscale="Plasma", contours_coloring="heatmap"),
                            go.Scatter(
                                x=[item[2][v1] for item in top_diverse],
                                y=[item[2][v2] for item in top_diverse],
                                mode="markers+text",
                                text=[f"#{i+1}" for i in range(len(top_diverse))],
                                textposition="top center",
                                marker=dict(
                                    color=["#ef4444"] + ["#38bdf8"] * (len(top_diverse) - 1),
                                    size=[16] + [11] * (len(top_diverse) - 1),
                                    symbol="star",
                                    line=dict(color="white", width=1.5),
                                ),
                            ),
                        ]
                    )
                    fig_land.update_layout(
                        title=f"Objective Contour Heatmap & Top-5 Candidates ({v1} vs {v2})",
                        xaxis_title=v1,
                        yaxis_title=v2,
                        template="plotly_dark",
                        paper_bgcolor="rgba(15, 23, 42, 0.6)",
                        height=460,
                        margin=dict(t=50, b=30, l=30, r=30),
                    )
            elif len(active_names) == 1:
                v1 = active_names[0]
                b1 = bounds[0]
                g1 = np.linspace(b1[0], b1[1], 140)
                y_vals = [obj_fn({**best_full, v1: float(x)}) for x in g1]
                fig_land = go.Figure([
                    go.Scatter(x=g1, y=y_vals, mode="lines", name="f₁(x)", line=dict(color="#38bdf8", width=3.5), fill="tozeroy", fillcolor="rgba(56, 189, 248, 0.12)"),
                    go.Scatter(x=[best_full[v1]], y=[raw_best_obj], mode="markers", name="#1 Optimum", marker=dict(color="#ef4444", size=14, symbol="star")),
                ])
                fig_land.update_layout(title=f"1D Objective Curve ({v1})", xaxis_title=v1, yaxis_title="f₁(x)", template="plotly_dark", paper_bgcolor="rgba(15, 23, 42, 0.6)", height=460)

            bar_names = [str(r["name"]).strip() for _, r in clean_vars.iterrows()]
            bar_modes = [r["mode"] for _, r in clean_vars.iterrows()]
            bar_vals = [best_full[n] for n in bar_names]
            bar_colors = [
                "#38bdf8" if m == "Free (Optimize)" else "#f59e0b" if m == "Fixed at Value" else "#64748b"
                for m in bar_modes
            ]
            fig_vars = go.Figure(
                go.Bar(
                    x=bar_names,
                    y=bar_vals,
                    marker=dict(color=bar_colors, line=dict(color="rgba(255,255,255,0.3)", width=1.2)),
                    text=[f"{v:.3f}<br><sub>({m.split()[0]})</sub>" for v, m in zip(bar_vals, bar_modes)],
                    textposition="outside",
                )
            )
            fig_vars.update_layout(
                title="Optimal Decision Allocation (Cyan=Free, Amber=Fixed, Slate=Out)",
                yaxis_title="Optimal Value",
                template="plotly_dark",
                paper_bgcolor="rgba(15, 23, 42, 0.6)",
                plot_bgcolor="rgba(15, 23, 42, 0.3)",
                height=460,
                margin=dict(t=50, b=30, l=30, r=30),
            )

            fig_tor = None
            if not sens_df.empty:
                fig_tor = go.Figure(
                    go.Bar(
                        x=sens_df["Signed 10% Shift"],
                        y=sens_df["Variable"],
                        orientation="h",
                        marker_color=["#38bdf8" if v >= 0 else "#f43f5e" for v in sens_df["Signed 10% Shift"]],
                        text=[f"{v:+.3f}" for v in sens_df["Signed 10% Shift"]],
                        textposition="outside",
                    )
                )
                fig_tor.update_layout(
                    title="Tornado Sensitivity: Δ f₁(x) from +10% Variable Step",
                    xaxis_title="Objective Shift Δ f₁(x)",
                    template="plotly_dark",
                    paper_bgcolor="rgba(15, 23, 42, 0.6)",
                    plot_bgcolor="rgba(15, 23, 42, 0.3)",
                    height=380,
                    margin=dict(t=50, b=30, l=30, r=45),
                )

            fig_con = None
            if nominal_compiled_cons:
                c_labels = [c[0] for c in nominal_compiled_cons]
                c_evals = [c[6](best_full) for c in nominal_compiled_cons]
                c_nom_targets = [c[3] for c in nominal_compiled_cons]
                c_eff_targets = [tightened_targets.get(f"target:{c[0]}", c[3]) for c in nominal_compiled_cons]
                con_bars = [
                    go.Bar(name="Evaluated LHS", x=c_labels, y=c_evals, marker_color="#a855f7", text=[f"{v:.2f}" for v in c_evals], textposition="outside"),
                    go.Bar(name="Nominal Limit", x=c_labels, y=c_nom_targets, marker_color="rgba(148, 163, 184, 0.45)", text=[f"{v:.2f}" for v in c_nom_targets], textposition="outside"),
                ]
                if backoff_applied:
                    con_bars.append(
                        go.Bar(name="Robust Back-Off Limit", x=c_labels, y=c_eff_targets, marker_color="#34d399", text=[f"{v:.2f}" for v in c_eff_targets], textposition="outside")
                    )
                fig_con = go.Figure(data=con_bars)
                fig_con.update_layout(
                    barmode="group",
                    title="Constraint Binding Check: Evaluated LHS vs. Nominal & Robust Limits",
                    yaxis_title="Value",
                    template="plotly_dark",
                    paper_bgcolor="rgba(15, 23, 42, 0.6)",
                    plot_bgcolor="rgba(15, 23, 42, 0.3)",
                    height=380,
                    margin=dict(t=50, b=30, l=30, r=30),
                )

            fig_mc_obj = go.Figure()
            fig_mc_obj.add_trace(
                go.Histogram(
                    x=mc_res["raw_objs"],
                    nbinsx=35,
                    name="Robust Design f₁(x)",
                    marker_color="rgba(56, 189, 248, 0.75)",
                )
            )
            if backoff_applied:
                fig_mc_obj.add_trace(
                    go.Histogram(
                        x=nominal_mc["raw_objs"],
                        nbinsx=35,
                        name="Nominal Design f₁(x) (Pre-Back-Off)",
                        marker_color="rgba(148, 163, 184, 0.38)",
                    )
                )
            fig_mc_obj.add_vline(
                x=raw_best_obj,
                line_width=2.5,
                line_dash="dash",
                line_color="#34d399",
                annotation_text=f"Selected Design ({raw_best_obj:.2f})",
                annotation_position="top right",
            )
            fig_mc_obj.update_layout(
                barmode="overlay",
                title=f"Monte Carlo Objective Distribution (N={mc_samples}, σ={mc_noise_pct:.1f}%)",
                xaxis_title="Objective Value f₁(x)",
                yaxis_title="Trial Count",
                template="plotly_dark",
                paper_bgcolor="rgba(15, 23, 42, 0.6)",
                plot_bgcolor="rgba(15, 23, 42, 0.3)",
                height=410,
            )

            fig_mc_viol = go.Figure()
            if np.any(mc_res["hard_viols"] > 0) or (backoff_applied and np.any(nominal_mc["hard_viols"] > 0)):
                if backoff_applied and np.any(nominal_mc["hard_viols"] > 0):
                    fig_mc_viol.add_trace(
                        go.Histogram(
                            x=nominal_mc["hard_viols"],
                            nbinsx=30,
                            name=f"Nominal Breaches ({nominal_mc['survival_rate']:.1f}% surv.)",
                            marker_color="rgba(244, 63, 94, 0.45)",
                        )
                    )
                fig_mc_viol.add_trace(
                    go.Histogram(
                        x=mc_res["hard_viols"],
                        nbinsx=30,
                        name=f"Final Design ({mc_res['survival_rate']:.1f}% surv.)",
                        marker_color="#38bdf8",
                    )
                )
                fig_mc_viol.update_layout(
                    barmode="overlay",
                    title=f"Hard Constraint Violation Magnitude (Survival: {mc_res['survival_rate']:.1f}%)",
                    xaxis_title="Total Hard Violation (0 = Feasible)",
                    yaxis_title="Trial Count",
                    template="plotly_dark",
                    paper_bgcolor="rgba(15, 23, 42, 0.6)",
                    plot_bgcolor="rgba(15, 23, 42, 0.3)",
                    height=410,
                )
            else:
                fig_mc_viol.add_trace(
                    go.Histogram(
                        x=mc_res["soft_pens"],
                        nbinsx=30,
                        name="Soft Penalty Cost",
                        marker_color="#f59e0b",
                    )
                )
                fig_mc_viol.update_layout(
                    title="Soft Penalty Cost Distribution (0 Hard Breaches Across All Trials)",
                    xaxis_title="Soft Penalty Cost",
                    yaxis_title="Trial Count",
                    template="plotly_dark",
                    paper_bgcolor="rgba(15, 23, 42, 0.6)",
                    plot_bgcolor="rgba(15, 23, 42, 0.3)",
                    height=410,
                )

            rank_records = []
            for rank_idx, (_, _, f_vars, raw_o, s_pen, net_u, hv, _) in enumerate(top_diverse, start=1):
                rec = {
                    "Rank": f"#{rank_idx}",
                    "Feasible": "Yes" if hv <= 1e-3 else "No",
                    "Net Utility": round(net_u, 5),
                    "Raw f₁(x)": round(raw_o, 5),
                    "Soft Penalty": round(s_pen, 5),
                }
                for vn in var_names:
                    rec[vn] = round(f_vars[vn], 4)
                rank_records.append(rec)
            rank_df = pd.DataFrame(rank_records)

            v_audit = []
            for _, row in clean_vars.iterrows():
                vn = str(row["name"]).strip()
                v_audit.append({
                    "Variable": vn,
                    "Role": row["mode"],
                    "Final Value": round(best_full[vn], 6),
                    "Domain": f"[{row['min']}, {row['max']}]" if row["mode"] == "Free (Optimize)" else "Locked / Excluded",
                })
            var_audit_df = pd.DataFrame(v_audit)

            c_audit = []
            for cname, cexpr, cop, nom_target, ctype, cweight, g_fn in nominal_compiled_cons:
                lhs = g_fn(best_full)
                eff_target = tightened_targets.get(f"target:{cname}", nom_target)
                safety_pad = abs(nom_target - eff_target)
                viol = max(0.0, lhs - nom_target) if cop == "<=" else max(0.0, nom_target - lhs) if cop == ">=" else abs(lhs - nom_target)
                pen = (cweight * (viol ** 2)) if ctype == "Soft" else 0.0
                c_audit.append({
                    "Rule": cname,
                    "Type": ctype,
                    "Formula": f"{cexpr} {cop} {nom_target}",
                    "Robust Limit": round(eff_target, 5),
                    "Safety Pad": round(safety_pad, 5),
                    "Evaluated": round(lhs, 5),
                    "MC Breach (%)": mc_res["per_rule_breach_pct"].get(cname, 0.0),
                    "Penalty": round(pen, 5),
                    "Status": "Satisfied" if viol <= 1e-4 else ("Hard Breach" if ctype == "Hard" else "Soft Trade-Off"),
                })
            con_audit_df = pd.DataFrame(c_audit)

            top_lever = sens_df.iloc[-1]["Variable"] if not sens_df.empty else "None (no free variables)"
            top_slope = sens_df.iloc[-1]["Marginal Slope (df/dx)"] if not sens_df.empty else 0.0

            backoff_summary_plain = (
                f"Chance-Constrained Back-Off: Tightened {len(tightened_targets)} rule(s) to raise MC survival from {nominal_mc['survival_rate']:.1f}% to {mc_res['survival_rate']:.1f}% (Objective shift: {obj_delta:+.4f})."
                if backoff_applied
                else f"Chance-Constrained Back-Off: Not needed (nominal survival {mc_res['survival_rate']:.1f}% already meets target {target_survival_pct:.0f}%)."
            )

            brief_plain_lines = [
                f"Optimal Outcome: Raw objective = {raw_best_obj:,.4f}, Soft penalty = {total_soft_pen:,.4f}, Net Utility = {effective_score:,.4f}.",
                f"Active Decision Levers: {', '.join(f'{k} = {v:.4f}' for k, v in best_full.items() if k in active_names) or 'None'}.",
                f"Fixed & Excluded Parameters: Fixed = {{{', '.join(f'{k}: {v}' for k, v in fixed_map.items()) or 'None'}}}; Out of Play = {{{', '.join(out_of_play_map.keys()) or 'None'}}}.",
                f"Primary Sensitivity Driver: {top_lever} (marginal slope {top_slope:+.4f} per unit).",
                f"Monte Carlo Robustness (N={mc_samples}, σ={mc_noise_pct:.1f}%): Hard-constraint survival = {mc_res['survival_rate']:.1f}%, Mean f₁(x) = {mc_res['mean_obj']:,.4f} (P05–P95: [{mc_res['p05_obj']:,.4f}, {mc_res['p95_obj']:,.4f}]).",
                backoff_summary_plain,
            ]

            deterministic_brief = (
                f"**Model:** {model_name} ({direction} objective)  \n"
                f"**Optimal Outcome:** Achieved raw objective **{raw_best_obj:,.4f}** with soft-constraint penalty **{total_soft_pen:,.4f}** "
                f"(Net Utility: **{effective_score:,.4f}**).  \n"
                f"**Active Decision Levers:** {', '.join(f'`{k}` = {v:.4f}' for k, v in best_full.items() if k in active_names) or 'None'}  \n"
                f"**Locked / Excluded Parameters:** "
                f"Fixed = {{{', '.join(f'{k}: {v}' for k, v in fixed_map.items()) or 'None'}}}; "
                f"Out of Play = {{{', '.join(out_of_play_map.keys()) or 'None'}}}  \n"
                f"**Primary Sensitivity Driver:** `{top_lever}` (marginal slope `{top_slope:+.4f}` per unit).  \n"
                f"**Monte Carlo Robustness (N={mc_samples}, σ={mc_noise_pct:.1f}%):** Hard-constraint survival **{mc_res['survival_rate']:.1f}%**, "
                f"Mean objective **{mc_res['mean_obj']:,.4f}** (P05–P95 band: `[{mc_res['p05_obj']:,.4f}, {mc_res['p95_obj']:,.4f}]`).  \n"
                f"**Robust Back-Off Status:** {backoff_summary_plain}"
            )

            ai_raw_text = None
            if enable_ai_brief and os.environ.get("GOOGLE_API_KEY"):
                with st.spinner("Generating Gemini 3.5 Flash-Lite executive commentary..."):
                    try:
                        from langchain_google_genai import ChatGoogleGenerativeAI
                        llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2)
                        ai_prompt = (
                            "You are a senior quantitative strategist briefing an executive and lead scientist. "
                            "In 3 crisp, plain-text Markdown bullet points (do not use LaTeX $ delimiters), interpret this optimization, "
                            "Monte Carlo survival rate, and chance-constrained back-off trade-off, and recommend one concrete next action:\n\n"
                            + deterministic_brief
                        )
                        ai_out = llm.invoke(ai_prompt)
                        if isinstance(ai_out.content, list):
                            ai_raw_text = " ".join(b.get("text", "") for b in ai_out.content if isinstance(b, dict)).strip()
                        else:
                            ai_raw_text = str(ai_out.content).strip()
                    except Exception as ai_err:
                        st.caption(f"Gemini commentary skipped: {ai_err}")

            html_report_str = build_standalone_html_report(
                model_name=model_name,
                direction=direction,
                objective_expr=objective_expr,
                kpis={
                    f"{direction}d Objective f₁(x)": f"{raw_best_obj:,.4f}",
                    "Soft Penalty Cost": f"{total_soft_pen:,.4f}",
                    "Net Utility Score": f"{effective_score:,.4f}",
                    f"MC Survival (σ={mc_noise_pct:.1f}%)": f"{mc_res['survival_rate']:.1f}%",
                    "Total Compute Time": f"{solve_ms:.0f} ms",
                },
                brief_lines=brief_plain_lines,
                ai_commentary=ai_raw_text,
                figures=[fig_land, fig_vars, fig_tor, fig_con, fig_mc_obj, fig_mc_viol],
                rank_df=rank_df,
                var_audit_df=var_audit_df,
                con_audit_df=con_audit_df,
            )

            st.download_button(
                label="📄 Download Portable Interactive Executive Report (.html)",
                data=html_report_str,
                file_name=f"{model_name.lower().replace(' ', '_')}_executive_report.html",
                mime="text/html",
                use_container_width=True,
            )

            tab_viz, tab_mc, tab_exec, tab_top5, tab_audit = st.tabs([
                "🎨 Visual Decision Suite (3D/2D & Charts)",
                "🎲 Monte Carlo & Robust Back-Off",
                "📋 Executive & Scientific Brief",
                "🏆 Top-5 Ranked Candidates",
                "🔍 Full Variable & Constraint Audit",
            ])

            with tab_viz:
                row1_c1, row1_c2 = st.columns([1.25, 1.0], gap="large")
                with row1_c1:
                    if fig_land is not None:
                        st.plotly_chart(fig_land, use_container_width=True)
                    else:
                        st.info("Enable at least one Free variable to plot the objective response surface.")
                with row1_c2:
                    st.plotly_chart(fig_vars, use_container_width=True)

                row2_c1, row2_c2 = st.columns([1.0, 1.0], gap="large")
                with row2_c1:
                    if fig_tor is not None:
                        st.plotly_chart(fig_tor, use_container_width=True)
                    else:
                        st.info("No Free variables selected for sensitivity analysis.")
                with row2_c2:
                    if fig_con is not None:
                        st.plotly_chart(fig_con, use_container_width=True)
                    else:
                        st.info("Add constraints to view utilization diagnostics.")

            with tab_mc:
                st.markdown(
                    f"Perturbed the solution across **{mc_samples} Gaussian realizations** "
                    f"(noise standard deviation **σ = {mc_noise_pct:.1f}%** of variable span; "
                    f"Target survival threshold: **{target_survival_pct:.0f}%**)."
                )
                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Hard Feasibility Survival", f"{mc_res['survival_rate']:.1f}%", delta=f"{surv_delta:+.1f}% vs nominal" if backoff_applied else None)
                mc2.metric("Mean Noisy f₁(x)", f"{mc_res['mean_obj']:,.4f}", delta=f"{mc_res['mean_obj'] - raw_best_obj:+.4f} vs nominal")
                mc3.metric("P05 / P95 Objective Band", f"{mc_res['p05_obj']:,.2f} to {mc_res['p95_obj']:,.2f}")
                mc4.metric("Price of Robustness (Δf₁)", f"{obj_delta:+.4f}" if backoff_applied else "0.0000")

                if len(backoff_history) > 1:
                    st.markdown("**Chance-Constrained Robust Back-Off Iteration Trajectory**")
                    st.dataframe(pd.DataFrame(backoff_history), use_container_width=True, hide_index=True)

                mcc1, mcc2 = st.columns(2, gap="large")
                with mcc1:
                    st.plotly_chart(fig_mc_obj, use_container_width=True)
                with mcc2:
                    st.plotly_chart(fig_mc_viol, use_container_width=True)

                if mc_res["per_rule_breach_pct"]:
                    breach_df = pd.DataFrame([
                        {
                            "Constraint Rule": k,
                            "Nominal Breach Rate (%)": nominal_mc["per_rule_breach_pct"].get(k, 0.0),
                            "Final Design Breach Rate (%)": v,
                        }
                        for k, v in mc_res["per_rule_breach_pct"].items()
                    ])
                    st.markdown("**Per-Constraint Stochastic Breach Probability (Before vs. After Back-Off)**")
                    st.dataframe(breach_df, use_container_width=True, hide_index=True)

            with tab_exec:
                st.markdown(f'<div class="exec-brief">{deterministic_brief}</div>', unsafe_allow_html=True)
                if ai_raw_text:
                    st.markdown("#### ✨ Gemini Strategic Interpretation")
                    st.info(ai_raw_text.replace("$", "\\$"))

            with tab_top5:
                st.markdown(f"**Top {len(top_diverse)} Distinct Candidate Solutions** (minimum Euclidean separation = `{diversity_tol}`)")
                st.dataframe(rank_df, use_container_width=True, hide_index=True)

            with tab_audit:
                a1, a2 = st.columns(2)
                with a1:
                    st.markdown("**Variable Role & Solution Audit**")
                    st.dataframe(var_audit_df, use_container_width=True, hide_index=True)
                with a2:
                    st.markdown("**Hard & Soft Constraint Audit**")
                    st.dataframe(con_audit_df, use_container_width=True, hide_index=True)

        except Exception as exc:
            st.error(f"Optimization error: {exc}")

# =============================================================================
# MODE B: PARETO FRONTIER EXPLORER (2-OBJECTIVE TRADE-OFF)
# =============================================================================
elif workspace_mode.startswith("⚖️"):
    st.subheader("⚖️ Pareto Frontier Explorer (Dual-Objective Trade-Off)")
    st.markdown(
        "Sweep trade-off weight **λ ∈ [0, 1]** between your **Primary Objective f₁(x)** and a competing **Secondary Objective f₂(x)** "
        "(such as Risk, Cost, Variance, or Energy Consumption) while respecting every Hard and Soft constraint."
    )

    p1, p2, p3 = st.columns([1.0, 2.6, 1.0])
    with p1:
        sec_direction = st.selectbox(
            "Secondary Goal",
            ["Minimize", "Maximize"],
            index=0 if st.session_state.get("sec_direction", "Minimize") == "Minimize" else 1,
        )
    with p2:
        sec_objective_expr = st.text_input(
            "Competing Secondary Objective f₂(x)",
            value=st.session_state.get("sec_objective", "0.9*(x_cloud**2) + 1.6*(x_ai**2) + 2.5*x_ai"),
            help="Enter a competing metric using the same decision variables.",
        )
    with p3:
        n_pareto_pts = st.slider("Frontier Grid Points", 7, 35, 15, step=2)

    if st.button("⚖️ Compute Non-Dominated Pareto Frontier", type="primary", use_container_width=True):
        try:
            clean_vars = vars_df.dropna(subset=["name"]).copy()
            clean_cons = cons_df.dropna(subset=["expr"]).copy()
            var_names = [str(v).strip() for v in clean_vars["name"]]

            lambdas = np.linspace(0.0, 1.0, int(n_pareto_pts))
            raw_frontier = []
            prog = st.progress(0.0, text="Tracing Pareto frontier...")
            t_p0 = time.time()

            for idx, lam in enumerate(lambdas):
                solved = solve_single_problem(
                    direction=direction,
                    objective_expr=objective_expr,
                    clean_vars=clean_vars,
                    clean_cons=clean_cons,
                    solver_mode=solver_mode,
                    max_iter=min(int(max_iter), 160),
                    seed=int(seed) + idx,
                    collect_diverse=False,
                    secondary_spec=(sec_direction, sec_objective_expr, float(lam)),
                )
                b_item = solved["best_item"]
                f_vars = b_item[2]
                f1_val = b_item[3]
                s_pen = b_item[4]
                hv = b_item[6]
                f2_val = b_item[7]

                if hv <= 1e-3:
                    raw_frontier.append({
                        "lambda_f2": round(float(lam), 4),
                        "f1_value": f1_val,
                        "f2_value": f2_val,
                        "soft_penalty": s_pen,
                        "vars": f_vars,
                    })
                prog.progress((idx + 1) / len(lambdas), text=f"Evaluated weight λ = {lam:.2f} ({idx + 1}/{len(lambdas)})")

            prog.empty()

            if not raw_frontier:
                st.warning("⚠️ No strictly feasible points found along the Pareto sweep. Try widening variable bounds or relaxing hard constraints.")
                st.stop()

            s1 = 1.0 if direction == "Maximize" else -1.0
            s2 = 1.0 if sec_direction == "Maximize" else -1.0

            non_dominated = []
            for i, cand in enumerate(raw_frontier):
                dominated = False
                for j, other in enumerate(raw_frontier):
                    if i == j:
                        continue
                    better_or_eq_1 = (s1 * other["f1_value"]) >= (s1 * cand["f1_value"]) - 1e-5
                    better_or_eq_2 = (s2 * other["f2_value"]) >= (s2 * cand["f2_value"]) - 1e-5
                    strictly_better = ((s1 * other["f1_value"]) > (s1 * cand["f1_value"]) + 1e-4) or (
                        (s2 * other["f2_value"]) > (s2 * cand["f2_value"]) + 1e-4
                    )
                    if better_or_eq_1 and better_or_eq_2 and strictly_better:
                        dominated = True
                        break
                if not dominated:
                    if not any(
                        abs(cand["f1_value"] - kept["f1_value"]) < 1e-4 and abs(cand["f2_value"] - kept["f2_value"]) < 1e-4
                        for kept in non_dominated
                    ):
                        non_dominated.append(cand)

            non_dominated.sort(key=lambda r: r["f1_value"])

            f1_arr = np.array([r["f1_value"] for r in non_dominated])
            f2_arr = np.array([r["f2_value"] for r in non_dominated])
            f1_norm = (s1 * f1_arr - np.min(s1 * f1_arr)) / (np.ptp(s1 * f1_arr) + 1e-9)
            f2_norm = (s2 * f2_arr - np.min(s2 * f2_arr)) / (np.ptp(s2 * f2_arr) + 1e-9)
            utopia_dist = np.sqrt((1.0 - f1_norm) ** 2 + (1.0 - f2_norm) ** 2)
            knee_idx = int(np.argmin(utopia_dist))
            knee_pt = non_dominated[knee_idx]

            st.success(f"Identified **{len(non_dominated)} non-dominated Pareto-optimal points** in **{time.time() - t_p0:.2f}s**.")

            pk1, pk2, pk3, pk4 = st.columns(4)
            pk1.metric(f"Knee {direction} f₁(x)", f"{knee_pt['f1_value']:,.4f}")
            pk2.metric(f"Knee {sec_direction} f₂(x)", f"{knee_pt['f2_value']:,.4f}")
            pk3.metric("Knee Trade-Off Weight λ", f"{knee_pt['lambda_f2']:.2f}")
            pk4.metric("Pareto Set Size", f"{len(non_dominated)} Points")

            pcol1, pcol2 = st.columns([1.2, 1.0], gap="large")

            with pcol1:
                fig_pf = go.Figure()
                fig_pf.add_trace(
                    go.Scatter(
                        x=[r["f2_value"] for r in non_dominated],
                        y=[r["f1_value"] for r in non_dominated],
                        mode="lines+markers",
                        name="Pareto Frontier",
                        line=dict(color="rgba(56, 189, 248, 0.55)", width=2.5),
                        marker=dict(
                            size=11,
                            color=[r["lambda_f2"] for r in non_dominated],
                            colorscale="Plasma",
                            colorbar=dict(title="Weight λ (f₂)"),
                            line=dict(color="white", width=1),
                        ),
                        text=[f"λ={r['lambda_f2']:.2f}" for r in non_dominated],
                    )
                )
                fig_pf.add_trace(
                    go.Scatter(
                        x=[knee_pt["f2_value"]],
                        y=[knee_pt["f1_value"]],
                        mode="markers+text",
                        name="Balanced Knee Point",
                        text=["Balanced Knee"],
                        textposition="top center",
                        marker=dict(color="#ef4444", size=16, symbol="star", line=dict(color="white", width=1.5)),
                    )
                )
                fig_pf.update_layout(
                    title=f"Pareto Trade-Off Frontier: {direction} f₁(x) vs. {sec_direction} f₂(x)",
                    xaxis_title=f"f₂(x) [{sec_direction}]",
                    yaxis_title=f"f₁(x) [{direction}]",
                    template="plotly_dark",
                    paper_bgcolor="rgba(15, 23, 42, 0.6)",
                    plot_bgcolor="rgba(15, 23, 42, 0.3)",
                    height=440,
                )
                st.plotly_chart(fig_pf, use_container_width=True)

            with pcol2:
                free_vars = [str(r["name"]).strip() for _, r in clean_vars.iterrows() if r["mode"] == "Free (Optimize)"]
                fig_levers = go.Figure()
                palette = ["#38bdf8", "#a855f7", "#34d399", "#f59e0b", "#f43f5e"]
                for v_i, vn in enumerate(free_vars):
                    fig_levers.add_trace(
                        go.Scatter(
                            x=[r["lambda_f2"] for r in non_dominated],
                            y=[r["vars"][vn] for r in non_dominated],
                            mode="lines+markers",
                            name=vn,
                            line=dict(color=palette[v_i % len(palette)], width=2.5),
                        )
                    )
                fig_levers.update_layout(
                    title="Optimal Decision Lever Shifts Across Trade-Off Weight λ",
                    xaxis_title="Weight λ (0 = Pure f₁, 1 = Pure f₂)",
                    yaxis_title="Optimal Variable Value",
                    template="plotly_dark",
                    paper_bgcolor="rgba(15, 23, 42, 0.6)",
                    plot_bgcolor="rgba(15, 23, 42, 0.3)",
                    height=440,
                )
                st.plotly_chart(fig_levers, use_container_width=True)

            pf_table = []
            for idx_p, r in enumerate(non_dominated):
                row_out = {
                    "Point": "Knee ★" if idx_p == knee_idx else f"P{idx_p+1}",
                    "Weight λ": r["lambda_f2"],
                    f"f₁(x) [{direction}]": round(r["f1_value"], 5),
                    f"f₂(x) [{sec_direction}]": round(r["f2_value"], 5),
                    "Soft Penalty": round(r["soft_penalty"], 5),
                }
                for vn in var_names:
                    row_out[vn] = round(r["vars"][vn], 4)
                pf_table.append(row_out)

            pf_df = pd.DataFrame(pf_table)
            st.dataframe(pf_df, use_container_width=True, hide_index=True)

            st.download_button(
                label="📥 Export Pareto Frontier Operating Points (.csv)",
                data=pf_df.to_csv(index=False),
                file_name=f"{model_name.lower().replace(' ', '_')}_pareto_frontier.csv",
                mime="text/csv",
                use_container_width=True,
            )

        except Exception as p_exc:
            st.error(f"Pareto frontier error: {p_exc}")

# =============================================================================
# MODE C: BATCH SCENARIO RUNNER (CSV SWEEP)
# =============================================================================
else:
    st.subheader("📊 Batch Scenario Runner (Multi-Row CSV Sweep)")
    st.markdown(
        "Upload a CSV where each row defines parameter values for a distinct scenario. "
        "Any column matching a **Fixed** or **Out-of-Play** variable name overrides that variable for that row. "
        "You can also include columns named `target:<Rule Name>` to sweep constraint limits across scenarios."
    )

    clean_vars = vars_df.dropna(subset=["name"]).copy()
    clean_cons = cons_df.dropna(subset=["expr"]).copy()

    fixed_rows = clean_vars[clean_vars["mode"] != "Free (Optimize)"]
    template_dict = {"scenario_id": [f"SCN-{i+1:02d}" for i in range(5)]}

    if not fixed_rows.empty:
        for _, r in fixed_rows.iterrows():
            vname = str(r["name"]).strip()
            base_v = float(r["value"]) if pd.notna(r["value"]) else 0.0
            template_dict[vname] = [round(base_v + (i - 2) * 0.25, 4) for i in range(5)]

    if not clean_cons.empty:
        first_con = clean_cons.iloc[0]
        cname = str(first_con["name"]).strip()
        ctarg = float(first_con["target"])
        template_dict[f"target:{cname}"] = [round(ctarg * (0.85 + 0.075 * i), 4) for i in range(5)]

    template_df = pd.DataFrame(template_dict)

    tc1, tc2 = st.columns([1.2, 1.8])
    with tc1:
        st.download_button(
            label="📥 Download Scenario CSV Template",
            data=template_df.to_csv(index=False),
            file_name="batch_scenarios_template.csv",
            mime="text/csv",
            use_container_width=True,
        )
        use_sample_batch = st.checkbox("Use built-in 5-row sample sweep if no CSV uploaded", value=True)

    with tc2:
        uploaded_batch = st.file_uploader("Upload Batch Scenarios (.csv)", type=["csv"], key="batch_csv_up")

    batch_input_df = None
    if uploaded_batch is not None:
        batch_input_df = pd.read_csv(uploaded_batch)
    elif use_sample_batch:
        batch_input_df = template_df

    if batch_input_df is not None:
        st.markdown("**Preview of Scenario Input Table:**")
        st.dataframe(batch_input_df.head(10), use_container_width=True, hide_index=True)

        if st.button("⚡ Run Batch Optimization Across All Rows", type="primary", use_container_width=True):
            try:
                var_names = [str(v).strip() for v in clean_vars["name"]]
                results_rows = []
                prog = st.progress(0.0, text="Initializing batch solver...")
                t_batch_start = time.time()
                total_rows = len(batch_input_df)

                for idx, srow in batch_input_df.iterrows():
                    scn_id = str(srow["scenario_id"]) if "scenario_id" in batch_input_df.columns else f"Row-{idx+1}"
                    overrides = {}
                    for col in batch_input_df.columns:
                        if col != "scenario_id" and pd.notna(srow[col]):
                            overrides[col] = float(srow[col])

                    solved = solve_single_problem(
                        direction=direction,
                        objective_expr=objective_expr,
                        clean_vars=clean_vars,
                        clean_cons=clean_cons,
                        solver_mode=solver_mode,
                        max_iter=min(int(max_iter), 150),
                        seed=int(seed) + int(idx),
                        collect_diverse=False,
                        override_values=overrides,
                    )

                    best_item = solved["best_item"]
                    f_vars = best_item[2]
                    raw_o = best_item[3]
                    s_pen = best_item[4]
                    net_u = best_item[5]
                    hv = best_item[6]

                    out_row = {
                        "scenario_id": scn_id,
                        "feasible": "Yes" if hv <= 1e-3 else "No",
                        "net_utility": round(net_u, 5),
                        "raw_objective": round(raw_o, 5),
                        "soft_penalty": round(s_pen, 5),
                    }
                    for ov_k, ov_v in overrides.items():
                        out_row[f"in_{ov_k}"] = ov_v
                    for vn in var_names:
                        out_row[f"opt_{vn}"] = round(f_vars[vn], 5)

                    results_rows.append(out_row)
                    prog.progress((idx + 1) / total_rows, text=f"Solved {idx + 1} / {total_rows} scenarios...")

                prog.empty()
                batch_out_df = pd.DataFrame(results_rows)
                elapsed_s = time.time() - t_batch_start

                st.success(f"Completed **{total_rows}** scenario optimizations in **{elapsed_s:.2f}s**.")
                st.dataframe(batch_out_df, use_container_width=True, hide_index=True)

                fig_batch = go.Figure()
                fig_batch.add_trace(
                    go.Scatter(
                        x=batch_out_df["scenario_id"],
                        y=batch_out_df["raw_objective"],
                        mode="lines+markers",
                        name="Raw Objective f₁(x)",
                        line=dict(color="#38bdf8", width=3),
                        marker=dict(size=9),
                    )
                )
                fig_batch.add_trace(
                    go.Scatter(
                        x=batch_out_df["scenario_id"],
                        y=batch_out_df["net_utility"],
                        mode="lines+markers",
                        name="Net Utility (After Soft Penalties)",
                        line=dict(color="#a855f7", width=3, dash="dash"),
                        marker=dict(size=9),
                    )
                )
                fig_batch.update_layout(
                    title="Batch Scenario Sweep: Raw Objective vs. Net Utility Trajectory",
                    xaxis_title="Scenario ID",
                    yaxis_title="Score",
                    template="plotly_dark",
                    paper_bgcolor="rgba(15, 23, 42, 0.6)",
                    plot_bgcolor="rgba(15, 23, 42, 0.3)",
                    height=420,
                )
                st.plotly_chart(fig_batch, use_container_width=True)

                st.download_button(
                    label="📥 Export All Optimal Batch Solutions (.csv)",
                    data=batch_out_df.to_csv(index=False),
                    file_name=f"{model_name.lower().replace(' ', '_')}_batch_results.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True,
                )

            except Exception as b_exc:
                st.error(f"Batch optimization error: {b_exc}")
