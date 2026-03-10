from __future__ import annotations
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import List, Tuple, Any

import numpy as np

from config.phase2_config import CFG
from src.artifacts import ensure_dir, write_json, write_text, plot_curve
from src.build_states import (
    make_encoding,
    build_components_matrix,
    encode_states,
    build_transitions,
)
from src.discretize import fit_and_discretize, apply_specs
from src.controls_phase2 import (
    shuffle_rows_global_df,
    shuffle_columns_independently_df,
    shuffle_week_blocks_df,
    shuffle_within_hour_weektype_df,
)
from src.kernels.empirical_kernel import EmpiricalKernel
from src.kernels.reweighted_kernel import ReweightedKernel
from src.opsp_loader import resolve_columns, load_timeseries, quick_report
from src.validators_phase2 import (
    GateResult,
    gate_F1_injection_recovery,
    gate_F2_controls_collapse,
    gate_F3_holdout_generalization,
    gate_F5_sensitivity,
    summarize,
)


def _make_serializable(obj: Any) -> Any:
    """Converte recursivamente dataclasses e numpy arrays para JSON-safe."""
    if is_dataclass(obj):
        return _make_serializable(asdict(obj))
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_make_serializable(item) for item in obj]
    elif isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    else:
        return obj


def _estimate_epsilon_grid(
    curr: np.ndarray,
    nxt: np.ndarray,
    base: EmpiricalKernel,
    eps_grid: np.ndarray,
    min_prob: float,
    *,
    label: str = "",
    progress_every: int = 10,
) -> Tuple[float, np.ndarray]:
    ll = np.zeros_like(eps_grid, dtype=float)
    n_grid = int(len(eps_grid))
    if label:
        print(f"[Phase2] Estimating epsilon on {label} (grid={n_grid})...")
    for i, eps in enumerate(eps_grid):
        k = ReweightedKernel(base=base, epsilon=float(eps), min_prob=min_prob)
        ll[i] = k.loglik(curr, nxt)
        if (i == 0) or ((i + 1) % progress_every == 0) or (i + 1 == n_grid):
            pct = int(round(100 * (i + 1) / n_grid))
            if label:
                print(f"  - {label}: {pct}% ({i + 1}/{n_grid})")
            else:
                print(f"  - {pct}% ({i + 1}/{n_grid})")
    j = int(np.argmax(ll))
    eps_hat = float(eps_grid[j])
    if label:
        print(f"[Phase2] Done epsilon({label}): eps_hat={eps_hat:.4f}")
    return eps_hat, ll

def _simulate_trajectory(
    base: EmpiricalKernel,
    eps: float,
    n_steps: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = ReweightedKernel(base=base, epsilon=float(eps), min_prob=1e-12)
    s = int(rng.integers(0, base.n_states))
    traj = [s]
    for _ in range(n_steps):
        s = k.sample_next(s, rng)
        traj.append(s)
    return np.array(traj, dtype=int)


def run_phase2() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / CFG.results_dir
    ensure_dir(out_dir)

    print("[Phase2] Starting CDR Phase II runner")
    print(f"[Phase2] Results dir: {out_dir}")
    print(f"[Phase2] Data CSV: {root / CFG.data.csv_path}")
    print(f"[Phase2] Country: {CFG.data.country} | Window: {CFG.data.start}..{CFG.data.end}")
    print(
        f"[Phase2] Discretize: n_bins={CFG.disc.n_bins} | quantiles={CFG.disc.quantiles} | "
        f"missing={CFG.disc.missing_policy}"
    )
    print(f"[Phase2] Kernel: alpha={CFG.kernel.dirichlet_alpha} | grid={len(CFG.kernel.eps_grid)}")

    # 1) load data
    print("[Phase2] Resolving columns...")
    csv_path = root / CFG.data.csv_path
    sel = resolve_columns(
        csv_path=csv_path,
        country=CFG.data.country,
        patterns=CFG.data.patterns,
        explicit=CFG.data.explicit_columns,
    )
    print(f"[Phase2] Resolved columns: {sel.columns}")

    print("[Phase2] Loading time series...")
    df = load_timeseries(csv_path, sel, start=CFG.data.start, end=CFG.data.end)
    rep = quick_report(df)
    miss_parts = [f"{k}={v:.3f}" for k, v in rep.items() if k.startswith("missing_frac_")]
    print(f"[Phase2] Loaded rows (pre-missing): {len(df)} | missing: {', '.join(miss_parts)}")

    # missing policy
    if CFG.disc.missing_policy == "drop":
        before = len(df)
        df = df.dropna()
        after = len(df)
        print(f"[Phase2] dropna applied: {before} -> {after} rows")
    else:
        raise ValueError("Only missing_policy='drop' implemented for Phase II.0")

    # save early artifacts (avoid losing work if something fails later)
    print("[Phase2] Saving early artifacts (data_report, selection, config)...")
    write_json(out_dir / "data_report.json", _make_serializable(rep))
    write_json(out_dir / "selection.json", _make_serializable({"country": sel.country, "columns": sel.columns}))
    write_json(out_dir / "phase2_config.json", _make_serializable({"CFG": CFG}))

    # 2) split train/test by time (75/25)
    n = len(df)
    if n < 100:
        raise ValueError(f"Too few rows after dropna: {n}. Choose another country/window/columns.")
    split = int(0.75 * n)
    idx_train = np.arange(0, split, dtype=int)
    idx_test = np.arange(split, n, dtype=int)
    print(f"[Phase2] Train/Test split: train={split} | test={n - split}")

    # 3) discretize (bins=3)
    print("[Phase2] Discretizing (fit on train)...")
    df_bins, specs = fit_and_discretize(
        df,
        n_bins=CFG.disc.n_bins,
        quantiles=CFG.disc.quantiles,
        fit_on_index=idx_train,
    )

    comp_order = ["load", "wind", "solar"] + (["price"] if "price" in df_bins.columns else [])
    if "price" not in df_bins.columns:
        print(
            "[Phase2] WARNING: 'price' not present; using 3 components only. "
            "If you want 4 components, choose a prefix with price (e.g., DE_LU) "
            "or set explicit_columns."
        )

    components = build_components_matrix(df_bins, comp_order)
    enc = make_encoding(n_components=components.shape[1], n_bins=CFG.disc.n_bins)
    n_states = CFG.disc.n_bins ** enc.n_components
    print(
        f"[Phase2] Built components: n_components={enc.n_components} | "
        f"n_bins={enc.n_bins} | n_states={n_states}"
    )

    state_ids = encode_states(components, enc)
    curr_all, nxt_all = build_transitions(state_ids)
    curr_train = curr_all[: split - 1]
    nxt_train = nxt_all[: split - 1]
    curr_test = curr_all[split - 1 :]
    nxt_test = nxt_all[split - 1 :]
    print(f"[Phase2] Transitions: train={len(curr_train)} | test={len(curr_test)}")

    # 4) build empirical P0 from train
    print("[Phase2] Building empirical baseline kernel P0...")
    P0 = EmpiricalKernel.from_transitions(
        curr_train,
        nxt_train,
        n_states=n_states,
        enc=enc,
        alpha=CFG.kernel.dirichlet_alpha,
    )
    print("[Phase2] P0 built.")

    eps_grid = np.array(list(CFG.kernel.eps_grid), dtype=float)

    # 5) estimate eps on train/test
    eps_hat_train, ll_train = _estimate_epsilon_grid(
        curr_train,
        nxt_train,
        P0,
        eps_grid,
        CFG.kernel.min_prob,
        label="train",
        progress_every=10,
    )
    eps_hat_test, ll_test = _estimate_epsilon_grid(
        curr_test,
        nxt_test,
        P0,
        eps_grid,
        CFG.kernel.min_prob,
        label="test",
        progress_every=10,
    )
    write_json(
        out_dir / "checkpoint_eps.json",
        _make_serializable({"eps_hat_train": eps_hat_train, "eps_hat_test": eps_hat_test}),
    )

    # 6) F1 injection/recovery (simulate from reweighted kernel)
    print("[Phase2] F1 injection: simulating trajectory...")
    sim_traj = _simulate_trajectory(P0, eps=CFG.gates.inj_eps_true, n_steps=len(curr_train), seed=12345)
    sim_curr, sim_nxt = build_transitions(sim_traj)
    eps_hat_inj, ll_inj = _estimate_epsilon_grid(
        sim_curr,
        sim_nxt,
        P0,
        eps_grid,
        CFG.kernel.min_prob,
        label="injection",
        progress_every=10,
    )

    # 7) F2 controls collapse on observed data (Phase II robust controls)

    print("[Phase2] F2 controls: generating surrogate datasets...")

    controls = []

    # 1 — shuffle rows (destroys temporal transitions)
    df_ctrl_rows = shuffle_rows_global_df(df, seed=999)
    controls.append(("rows_shuffle", df_ctrl_rows))

    # 2 — shuffle columns independently (destroys cross-variable coupling)
    df_ctrl_cols = shuffle_columns_independently_df(df, seed=1001)
    controls.append(("columns_shuffle", df_ctrl_cols))

    # 3 — weekly block shuffle
    df_ctrl_blocks = shuffle_week_blocks_df(df, block_size=168, seed=1002)
    controls.append(("weekly_blocks", df_ctrl_blocks))

    # 4 — seasonal stratified shuffle
    df_ctrl_season = shuffle_within_hour_weektype_df(df, seed=1003)
    controls.append(("seasonal_strata", df_ctrl_season))

    eps_controls = []

    for name, df_ctrl in controls:
        print(f"[Phase2] F2 control: {name}")

        # discretize using SAME bin specs from real data
        df_ctrl_bins = apply_specs(df_ctrl, specs)

        comps_ctrl = build_components_matrix(df_ctrl_bins, comp_order)

        ids_ctrl = encode_states(comps_ctrl, enc)

        c_ctrl, n_ctrl = build_transitions(ids_ctrl)

        eps_hat_ctrl, _ = _estimate_epsilon_grid(
            c_ctrl[: split - 1],
            n_ctrl[: split - 1],
            P0,
            eps_grid,
            CFG.kernel.min_prob,
            label=f"control_{name}",
            progress_every=10,
        )

        eps_controls.append(eps_hat_ctrl)

    write_json(
        out_dir / "checkpoint_controls.json",
        _make_serializable({"eps_controls": eps_controls}),
    )

    # 8) F5 sensitivity (bins=4)
    print("[Phase2] F5 sensitivity: discretizing with bins=4...")
    bins4 = CFG.gates.sensitivity_bins4
    df_bins4, _ = fit_and_discretize(
        df,
        n_bins=bins4,
        quantiles=CFG.disc.quantiles,
        fit_on_index=idx_train,
    )
    comps4 = build_components_matrix(df_bins4, comp_order)
    enc4 = make_encoding(n_components=comps4.shape[1], n_bins=bins4)
    n_states4 = bins4 ** enc4.n_components
    ids4 = encode_states(comps4, enc4)
    c4, n4 = build_transitions(ids4)
    c4_train = c4[: split - 1]
    n4_train = n4[: split - 1]
    print(f"[Phase2] bins=4: n_states={n_states4} | transitions={len(c4_train)}")

    P0_4 = EmpiricalKernel.from_transitions(
        c4_train,
        n4_train,
        n_states=n_states4,
        enc=enc4,
        alpha=CFG.kernel.dirichlet_alpha,
    )
    eps_hat_bins4, _ = _estimate_epsilon_grid(
        c4_train,
        n4_train,
        P0_4,
        eps_grid,
        CFG.kernel.min_prob,
        label="bins4_train",
        progress_every=10,
    )

    # 9) gates
    print("[Phase2] Evaluating gates...")
    gates: List[GateResult] = []
    gates.append(gate_F1_injection_recovery(eps_hat_inj, CFG.gates.inj_eps_true, CFG.gates.inj_tol_abs))
    gates.append(gate_F2_controls_collapse(eps_controls, CFG.gates.controls_tol, CFG.gates.controls_required_fraction))
    gates.append(gate_F3_holdout_generalization(eps_hat_train, eps_hat_test, CFG.gates.holdout_max_delta))
    gates.append(gate_F5_sensitivity(eps_hat_train, eps_hat_bins4, CFG.gates.sensitivity_max_delta))
    summary = summarize(gates)

    # 10) save artifacts
    print("[Phase2] Saving final artifacts...")
    write_json(
        out_dir / "bins_specs.json",
        _make_serializable({k: {"edges": v.edges.tolist(), "n_bins": v.n_bins} for k, v in specs.items()}),
    )
    write_json(
        out_dir / "phase2_results.json",
        _make_serializable({
            "eps_hat_train": eps_hat_train,
            "eps_hat_test": eps_hat_test,
            "eps_hat_injection": eps_hat_inj,
            "eps_controls": eps_controls,
            "eps_hat_bins4": eps_hat_bins4,
            "gates": summary,
        }),
    )

    print("[Phase2] Plotting likelihood curves...")
    plot_curve(out_dir, eps_grid, ll_train, "Train log-likelihood vs epsilon", "ll_train.png", xlabel="epsilon", ylabel="loglik")
    plot_curve(out_dir, eps_grid, ll_test, "Test log-likelihood vs epsilon", "ll_test.png", xlabel="epsilon", ylabel="loglik")
    plot_curve(out_dir, eps_grid, ll_inj, "Injection log-likelihood vs epsilon", "ll_injection.png", xlabel="epsilon", ylabel="loglik")

    # 11) console report
    lines = []
    lines.append("CDR Phase II (OPSD) — Gates")
    lines.append("────────────────────────────────────────────")
    for g in gates:
        lines.append(f"{g.name}: {'PASS' if g.passed else 'FAIL'} | metrics={g.metrics} | thr={g.thresholds}")
    lines.append("────────────────────────────────────────────")
    lines.append(f"FINAL: {'PASS ✅' if summary['passed_all'] else 'FAIL ❌'}")
    report = "\n".join(lines)
    print(report)
    write_text(out_dir / "report.txt", report)

    print("[Phase2] Done.")


if __name__ == "__main__":
    run_phase2()