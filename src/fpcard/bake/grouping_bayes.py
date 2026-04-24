"""Anchored Bayesian confirmatory factor analysis for the player-card factors.

Replaces `bake/grouping.py`'s classical varimax EFA. Five latent factors,
each anchored by one domain-chosen metric:

    finishing    ← xg
    creation     ← progressive_passes
    progression  ← progressive_carries  (risk-bearing on-ball drives:
                   prog_carries + dribbles + dispossessed + miscontrols)
    possession   ← pass_pct              (high-touch tempo control:
                   pass_pct + carries)
    defending    ← tackles_won

Anchor rows of Λ have one positive-constrained free entry on the anchor
factor and structural zeros on the other four columns. Non-anchor rows
have a plain Normal(0, 1) prior on every loading. Factor correlation Ω
follows LKJ(η = 2). Per-metric residual variance Ψ is HalfNormal(1).
Latent factor scores are marginalised out: y_i ~ MvNormal(0, Λ Ω Λᵀ + Ψ).
"""

from __future__ import annotations

import os

# Limit BLAS/OpenMP threads per process so multi-chain MCMC actually runs
# chains in parallel (otherwise each chain would grab all 16 cores via BLAS,
# serialising the chains). Must be set before pytensor/numpy import the
# threading libraries.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import arviz as az  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import pymc as pm  # noqa: E402
import pytensor.tensor as pt  # noqa: E402

from fpcard.bake.grouping import (  # noqa: E402
    _OUTFIELD_COUNT_METRICS,
    _OUTFIELD_POSITIONS,
    _standardize_within_position,
    shrink_all_metrics,
)

ANCHORS: dict[str, str] = {
    "finishing": "xg",
    "creation": "progressive passes",
    "progression": "progressive carries",
    "possession": "pass pct",
    "defending": "tackles won",
}


def _bare_name(col: str) -> str:
    return col.replace("_sr90", "").replace("_sb", "").replace("_", " ").strip()


def build_design_matrix(df: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Apply the same shrinkage + within-position z-scoring used by the
    classical pipeline. Returns (X, bare_metric_names) with X of shape (n, p)."""
    outfield = df.filter(pl.col("position").is_in(_OUTFIELD_POSITIONS) & (pl.col("minutes") >= 900))
    outfield = shrink_all_metrics(outfield)
    metric_cols = [f"{c}_sr90" for c in _OUTFIELD_COUNT_METRICS] + ["pass_pct_sb"]
    outfield = _standardize_within_position(outfield, metric_cols)
    z_cols = [f"{c}_z" for c in metric_cols]
    X = outfield.select(z_cols).drop_nulls().to_numpy()  # noqa: N806
    bare_names = [_bare_name(c) for c in metric_cols]
    return X, bare_names


def fit_bayes(
    X: np.ndarray,  # noqa: N803
    metric_names: list[str],
    anchors: dict[str, str] = ANCHORS,
    *,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    target_accept: float = 0.95,
    seed: int = 42,
) -> az.InferenceData:
    """Fit anchored Bayesian CFA with marginalised factor scores."""
    _n, p = X.shape
    factor_names = list(anchors.keys())
    k = len(factor_names)

    metric_to_idx = {m: i for i, m in enumerate(metric_names)}
    anchor_metric_idx = np.array(
        [metric_to_idx[anchors[fn]] for fn in factor_names], dtype=np.int64
    )
    anchor_set = set(anchor_metric_idx.tolist())
    nonanchor_metric_idx = np.array([i for i in range(p) if i not in anchor_set], dtype=np.int64)
    nonanchor_metric_names = [metric_names[i] for i in nonanchor_metric_idx]

    coords = {
        "metric": metric_names,
        "factor": factor_names,
        "nonanchor_metric": nonanchor_metric_names,
    }

    with pm.Model(coords=coords):
        # Anchor diagonal: tight LogNormal(0, 0.15) — median 1, 95% mass in
        # (0.74, 1.34). The tight prior pins each anchor near unity and forces
        # the factor to absorb a non-trivial slice of its anchor metric's
        # variance. Looser anchor priors (HalfNormal, LogNormal σ ∈ {0.3,
        # 0.5}) allow a "dead factor" alternative mode where the residual
        # variance Ψ swallows pass_pct's variation; chains split between modes
        # (rhat ~ 1.5–1.7). This tight prior is an explicit modelling
        # commitment: we believe each anchored factor is real because we named
        # it; the model is told to find that solution.
        anchor_diag = pm.LogNormal("anchor_diag", mu=0.0, sigma=0.15, dims="factor")

        # Non-anchor rows: free Normal(0, 1) on every (metric, factor) cell
        nonanchor = pm.Normal(
            "nonanchor_loadings",
            mu=0.0,
            sigma=1.0,
            dims=("nonanchor_metric", "factor"),
        )

        # Build full Λ (p × k): anchor rows have one positive entry + structural
        # zeros; non-anchor rows are filled from `nonanchor`.
        Lambda_zero = pt.zeros((p, k))  # noqa: N806
        Lambda_with_nonanchor = pt.set_subtensor(  # noqa: N806
            Lambda_zero[nonanchor_metric_idx, :], nonanchor
        )
        Lambda_full = pt.set_subtensor(  # noqa: N806
            Lambda_with_nonanchor[anchor_metric_idx, np.arange(k)], anchor_diag
        )
        Lambda = pm.Deterministic(  # noqa: N806
            "Lambda", Lambda_full, dims=("metric", "factor")
        )

        # Per-metric residual standard deviation
        Psi = pm.HalfNormal("Psi", sigma=1.0, dims="metric")  # noqa: N806

        # Orthogonal factors: Ω = I, so Σ = Λ Λᵀ + diag(Ψ²). LKJ-correlated
        # factors are tempting but a previous run with LKJ produced multimodal
        # posteriors (chains landed in different modes for the ball_security
        # off-diagonal correlations) — see plan. Orthogonal factors are
        # identified by the anchors alone and sample cleanly.
        Sigma = pt.dot(Lambda, Lambda.T) + pt.diag(Psi**2)  # noqa: N806

        pm.MvNormal("y", mu=pt.zeros(p), cov=Sigma, observed=X)

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=chains,
            target_accept=target_accept,
            random_seed=seed,
            progressbar=False,
        )

    return idata


def _assign_groups(
    Lambda_post: np.ndarray,  # noqa: N803
    metric_names: list[str],
    anchors: dict[str, str],
) -> dict[str, list[str]]:
    """Hard-assign anchors to their factors; assign each non-anchor metric to
    the factor with the largest *positive* posterior-mean loading."""
    factor_names = list(anchors.keys())
    anchor_to_factor = {anchors[fn]: fn for fn in factor_names}
    groups: dict[str, list[str]] = {fn: [anchors[fn]] for fn in factor_names}

    for j, m_name in enumerate(metric_names):
        if m_name in anchor_to_factor:
            continue
        loadings = Lambda_post[j, :]
        if (loadings > 0).any():
            f_idx = int(np.argmax(np.where(loadings > 0, loadings, -np.inf)))
        else:
            # No positive loading anywhere; fall back to least-negative
            f_idx = int(np.argmax(loadings))
        groups[factor_names[f_idx]].append(m_name)
    return groups


def summarise(
    idata: az.InferenceData,
    metric_names: list[str],
    anchors: dict[str, str] = ANCHORS,
) -> dict:
    """Build the grouping.json content from the posterior."""
    factor_names = list(anchors.keys())
    Lambda_post = idata.posterior["Lambda"].mean(("chain", "draw")).to_numpy()  # noqa: N806
    groups = _assign_groups(Lambda_post, metric_names, anchors)

    n_chains = idata.posterior.sizes["chain"]
    n_draws = idata.posterior.sizes["draw"]
    return {
        "schema_version": 2,
        "method": "bayesian_cfa",
        "n_factors": len(factor_names),
        "n_draws_total": int(n_chains * n_draws),
        "groups": groups,
    }


def write_artifacts(
    idata: az.InferenceData,
    metric_names: list[str],
    out_dir: Path = Path("data/artifacts"),
    *,
    runtime_s: float | None = None,
    anchors: dict[str, str] = ANCHORS,
) -> dict:
    """Write all four output files: grouping.json, loadings.parquet,
    loadings_posterior.nc, bayes_fit_diagnostics.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    factor_names = list(anchors.keys())

    grouping = summarise(idata, metric_names, anchors)
    (out_dir / "grouping.json").write_text(json.dumps(grouping, indent=2))

    Lambda_post = idata.posterior["Lambda"].mean(("chain", "draw")).to_numpy()  # noqa: N806
    loadings_df = pl.DataFrame(
        {
            "metric": metric_names,
            **{f"factor_{fn}": Lambda_post[:, i] for i, fn in enumerate(factor_names)},
        }
    )
    loadings_df.write_parquet(out_dir / "loadings.parquet")

    az.to_netcdf(idata, out_dir / "loadings_posterior.nc")

    # Compute diagnostics directly via az.rhat / az.ess; skip az.summary because
    # its internal "metric" stats dim collides with our user-facing "metric" coord.
    diag_var_names = ["Lambda", "Psi", "anchor_diag"]
    rhat = az.rhat(idata, var_names=diag_var_names)
    ess_bulk = az.ess(idata, var_names=diag_var_names, method="bulk")
    ess_tail = az.ess(idata, var_names=diag_var_names, method="tail")
    diagnostics = {
        "rhat_max": float(max(np.nanmax(rhat[v].values) for v in rhat.data_vars)),
        "ess_bulk_min": float(min(np.nanmin(ess_bulk[v].values) for v in ess_bulk.data_vars)),
        "ess_tail_min": float(min(np.nanmin(ess_tail[v].values) for v in ess_tail.data_vars)),
        "n_divergent": int(idata.sample_stats["diverging"].sum().item()),
        "n_draws_total": int(idata.posterior.sizes["chain"] * idata.posterior.sizes["draw"]),
        "runtime_s": runtime_s,
    }
    (out_dir / "bayes_fit_diagnostics.json").write_text(json.dumps(diagnostics, indent=2))

    print("=== Bayesian CFA fit complete ===")
    for k, v in diagnostics.items():
        print(f"  {k}: {v}")
    print()
    print("=== Groups ===")
    for fn, metrics in grouping["groups"].items():
        print(f"  {fn}: {metrics}")

    return diagnostics


def main() -> None:
    df = pl.read_parquet("data/artifacts/player_season.parquet")
    X, metric_names = build_design_matrix(df)  # noqa: N806
    print(f"Fitting Bayesian CFA on X.shape = {X.shape}")

    t0 = time.time()
    idata = fit_bayes(X, metric_names)
    runtime = time.time() - t0
    print(f"Sampling done in {runtime:.1f} s")

    write_artifacts(idata, metric_names, runtime_s=runtime)


if __name__ == "__main__":
    main()
