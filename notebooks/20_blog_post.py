# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "numpy",
#     "matplotlib",
# ]
# ///
"""Radar Plots Must Die — a blog-post marimo notebook.

Self-contained: declares its WASM dependencies via PEP 723 inline metadata,
loads pre-baked JSON data via mo.notebook_location(), and renders every figure
with inline matplotlib code. No polars (pyodide's polars lacks parquet
support); no fpcard (local editable installs do not exist in pyodide).
"""

import marimo

__generated_with = "0.23.1"
app = marimo.App(width="medium")


app._unparsable_cell(
    r"""
        import json as _json_mod
    import urllib.request as _urllib_request

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    json = _json_mod
    urllib_request = _urllib_request
    """,
    name="_imports"
)


@app.cell
def _load_data(json, mo, urllib_request):
    data_path = mo.notebook_location() / "data" / "blog" / "blog_data.json"
    data_str = str(data_path)
    if data_str.startswith(("http://", "https://", "file://")):
        with urllib_request.urlopen(data_str) as f:
            blog_data = json.loads(f.read())
    else:
        # Local execution: notebooks/ is sibling of data/, so resolve relative.
        from pathlib import Path

        local = Path("data/blog/blog_data.json")
        if not local.exists():
            local = Path(data_str)
        with open(local) as f:
            blog_data = json.load(f)
    players = blog_data["players"]
    radar_labels = blog_data["radar_labels"]
    panel_metrics = blog_data["panel_metrics"]
    metric_label_map = blog_data["metric_display_label"]
    lower_better = set(blog_data["lower_better"])
    groups = blog_data["groups"]
    group_order = blog_data["group_order"]
    position_cohorts = blog_data["position_cohorts"]
    roster = blog_data["roster"]
    season_label = blog_data["season_label"]

    by_id = {p["player_id"]: p for p in players}

    factor_loadings = blog_data["factor_loadings"]
    return (
        by_id,
        factor_loadings,
        group_order,
        groups,
        metric_label_map,
        players,
        position_cohorts,
        radar_labels,
        roster,
        season_label,
    )


@app.cell
def _viz_helpers(np, plt):
    """All visualization functions used downstream — defined once here so the
    notebook is self-contained and pyodide-safe."""

    DIVERGING_STOPS = [
        (0.00, (196 / 255, 75 / 255, 95 / 255)),
        (0.25, (228 / 255, 166 / 255, 166 / 255)),
        (0.50, (205 / 255, 205 / 255, 205 / 255)),
        (0.75, (111 / 255, 168 / 255, 209 / 255)),
        (1.00, (42 / 255, 96 / 255, 168 / 255)),
    ]

    def percentile_color(p):
        """Map percentile 0-100 to RGB on the diverging scale."""
        t = max(0.0, min(1.0, p / 100.0))
        for i in range(len(DIVERGING_STOPS) - 1):
            t0, c0 = DIVERGING_STOPS[i]
            t1, c1 = DIVERGING_STOPS[i + 1]
            if t <= t1:
                u = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
                return tuple(c0[k] + u * (c1[k] - c0[k]) for k in range(3))
        return DIVERGING_STOPS[-1][1]

    def render_radar(
        labels, percentiles, title=None, figsize=(3.2, 3.2), dpi=110, show_labels=True
    ):
        n = len(percentiles)
        vals = np.clip(np.asarray(percentiles, dtype=float), 0, 100)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ca = np.append(angles, angles[0])
        cv = np.append(vals, vals[0])
        fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="white")
        ax = fig.add_subplot(111, projection="polar")
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.plot(ca, cv, color="#1B3E6F", linewidth=1.4)
        ax.fill(ca, cv, color="#2A60A8", alpha=0.35)
        ax.set_ylim(0, 100)
        ax.set_yticks([25, 50, 75])
        ax.set_yticklabels([])
        ax.set_xticks(angles)
        if show_labels:
            ax.set_xticklabels(labels, fontsize=8, color="#333")
        else:
            ax.set_xticklabels([""] * n)
        ax.tick_params(axis="x", pad=4)
        ax.grid(color="#D0D0D0", linewidth=0.5)
        ax.spines["polar"].set_color("#D0D0D0")
        ax.spines["polar"].set_linewidth(0.5)
        if title and show_labels:
            ax.set_title(title, fontsize=10, color="#333", pad=12)
        fig.tight_layout()
        return fig

    def polygon_area(percentiles):
        v = np.clip(np.asarray(percentiles, dtype=float), 0, 100)
        n = len(v)
        if n < 3:
            return 0.0
        s = np.roll(v, -1)
        return float(0.5 * np.sin(2 * np.pi / n) * np.sum(v * s))

    def spoke_area_contributions(percentiles):
        v = np.clip(np.asarray(percentiles, dtype=float), 0, 100)
        n = len(v)
        if n < 3:
            return np.zeros(n)
        prev = np.roll(v, 1)
        nxt = np.roll(v, -1)
        return 0.25 * np.sin(2 * np.pi / n) * v * (prev + nxt)

    def gaussian_kde(values, grid):
        """Pure-numpy 1D Gaussian KDE with Silverman bandwidth."""
        x = np.asarray(values, dtype=float)
        x = x[np.isfinite(x)]
        n = len(x)
        if n == 0:
            return np.zeros_like(grid)
        std = np.std(x, ddof=1) if n > 1 else 1.0
        if std == 0:
            std = 1.0
        h = 1.06 * std * n ** (-1 / 5)
        h = max(h, 1e-6)
        diffs = (grid[:, None] - x[None, :]) / h
        kernel = np.exp(-0.5 * diffs * diffs) / np.sqrt(2 * np.pi)
        return kernel.sum(axis=1) / (n * h)

    return (
        gaussian_kde,
        percentile_color,
        render_radar,
        spoke_area_contributions,
    )


@app.cell
def _enumerate_helpers(np):
    """Vectorised enumeration helpers for the area-distribution demos."""
    from itertools import permutations as _perms

    def permutation_areas(percentiles):
        v = np.clip(np.asarray(percentiles, dtype=float), 0, 100)
        n = len(v)
        if n < 3 or n > 9:
            return np.zeros(1)
        idx = np.array(list(_perms(range(n))), dtype=np.int64)
        permuted = v[idx]
        shifted = np.roll(permuted, -1, axis=1)
        return 0.5 * np.sin(2 * np.pi / n) * np.sum(permuted * shifted, axis=1)

    def extreme_orderings(percentiles):
        v = np.clip(np.asarray(percentiles, dtype=float), 0, 100)
        n = len(v)
        idx = np.array(list(_perms(range(n))), dtype=np.int64)
        permuted = v[idx]
        shifted = np.roll(permuted, -1, axis=1)
        areas = 0.5 * np.sin(2 * np.pi / n) * np.sum(permuted * shifted, axis=1)
        i_min = int(np.argmin(areas))
        i_max = int(np.argmax(areas))
        return idx[i_min].tolist(), idx[i_max].tolist(), float(areas[i_min]), float(areas[i_max])

    return


@app.cell(hide_code=True)
def _title(mo):
    mo.md(r"""
    # Radar Plots Must Die

    *A fit-for-purpose replacement for the football player radar.*

    Radar plots are everywhere in football (soccer) analytics.
    StatsBomb, The Athletic, FBref, and most analytics accounts on
    social media use them, and they arrive in my inbox through various football
    newsletters I subscribe to. They are eye-catching and compress a lot
    of metrics into one distinctive shape. But they are also, on
    reflection, a remarkably poor way to read a player: the polygon
    the reader perceives is driven more by arbitrary choices the
    analyst made than by the underlying numbers. The problems are
    not new, but this post summarizes them, surveys what the
    visualisations that *do* work have in common, and proposes a
    replacement built from those principles.
    """)
    return


@app.cell(hide_code=True)
def _act1_header(mo):
    mo.md(r"""
    ## What's on the radar?

    A radar plot takes a vector of percentiles and draws it as a closed
    polygon in two dimensions. The reader perceives the shape of the polygon; they see area, aspect ratio, pointiness, balance,
    lopsidedness. Yet, none of those perceptual features correspond to
    anything real about the player. They are artifacts of how the chart
    is constructed.

    Here is what one looks like in the wild. It includes eight standard metrics for
    Saúl Ñíguez at Atlético Madrid in 2015/16, drawn in the
    [StatsBomb](https://blogarchive.statsbomb.com/articles/soccer/understand-football-radars-for-mugs-and-muggles/)
    template that some readers will recognize.
    """)
    return


@app.cell
def _typical_radar(by_id, mo, np, plt, radar_labels, roster, season_label):
    """A canonical, polished StatsBomb-style radar — the genre as it
    appears in scouting reports and on analytics Twitter."""
    typ = by_id[roster["saul"]]
    typ_pcts = np.asarray(typ["pcts_8"], dtype=float)
    typ_raws = typ["raws_8"]
    typ_n = len(radar_labels)
    typ_angles = np.linspace(0, 2 * np.pi, typ_n, endpoint=False)
    typ_ca = np.append(typ_angles, typ_angles[0])
    typ_cv = np.append(typ_pcts, typ_pcts[0])

    typ_fig = plt.figure(figsize=(7.2, 7.2), dpi=130, facecolor="white")
    typ_ax = typ_fig.add_subplot(111, projection="polar")
    typ_ax.set_position((0.20, 0.08, 0.60, 0.72))
    typ_ax.set_theta_offset(np.pi / 2)
    typ_ax.set_theta_direction(-1)
    typ_ax.set_ylim(0, 100)

    typ_band_theta = np.linspace(0, 2 * np.pi, 200)
    for typ_r_in, typ_r_out, typ_c in [
        (0, 25, "#F4F4F4"),
        (25, 50, "#EBEBEB"),
        (50, 75, "#E0E0E0"),
        (75, 100, "#D2D2D2"),
    ]:
        typ_ax.fill_between(
            typ_band_theta,
            typ_r_in,
            typ_r_out,
            color=typ_c,
            zorder=0,
            linewidth=0,
        )

    typ_ax.fill(typ_ca, typ_cv, color="#2A60A8", alpha=0.45, zorder=3)
    typ_ax.plot(typ_ca, typ_cv, color="#0F2A55", linewidth=1.8, zorder=4)
    typ_ax.scatter(typ_angles, typ_pcts, s=30, color="#0F2A55", zorder=5)

    typ_ax.set_xticks(typ_angles)
    typ_ax.set_xticklabels([])
    typ_ax.set_yticks([25, 50, 75])
    typ_ax.set_yticklabels([])
    typ_ax.spines["polar"].set_color("#A0A0A0")
    typ_ax.spines["polar"].set_linewidth(0.8)
    typ_ax.grid(color="#FFFFFF", linewidth=1.2, zorder=1)

    for typ_ang, typ_lbl, typ_raw in zip(typ_angles, radar_labels, typ_raws, strict=True):
        typ_x = np.cos(np.pi / 2 - typ_ang)
        typ_y = np.sin(np.pi / 2 - typ_ang)
        typ_dx = typ_x * 32
        typ_dy = typ_y * 32
        typ_ha = "center" if abs(typ_x) < 0.2 else ("left" if typ_x > 0 else "right")
        typ_va = "center" if abs(typ_y) < 0.2 else ("bottom" if typ_y > 0 else "top")
        typ_ax.annotate(
            f"{typ_lbl}\n{typ_raw:.2f}",
            xy=(typ_ang, 100),
            xycoords="data",
            xytext=(typ_dx, typ_dy),
            textcoords="offset points",
            ha=typ_ha,
            va=typ_va,
            fontsize=9.5,
            fontweight="bold",
            color="#1B1B1B",
            annotation_clip=False,
        )

    typ_fig.text(
        0.5,
        0.94,
        f"{typ['name']} — {typ['team']} ({typ['position']})\n"
        f"{season_label} · {typ['minutes']:.0f} min",
        fontsize=10.5,
        color="#1B1B1B",
        ha="center",
        va="bottom",
        linespacing=1.4,
    )
    mo.as_html(typ_fig)
    return


@app.cell(hide_code=True)
def _typical_radar_caption(mo):
    mo.md(r"""
    Each spoke is a per-90 minute metric whose value is encoded as
    distance from the center on a **percentile scale**; the polygon is filled
    to give the reader a memorable silhouette. Raw per-90 values are
    printed alongside the metric labels so the reader can reference it
    against the rank.
    """)
    return


@app.cell(hide_code=True)
def _subsec_11(mo):
    mo.md(r"""
    ### Order and adjacency are arbitrary

    There is no intrinsic order among a given set of football metrics.
    *xG, tackles, pass completion, aerials won* are independent
    quantitative dimensions. The deeper problem is that a radar is an
    inherently spatial display, and spatial displays invite spatial
    inference. When two spokes are drawn next to each other, the brain
    reads them as neighbours, as if *xG* and *pass completion* belonged
    together because they are physically close on the page (they are
    even joined together by a line). But that proximity is an analyst's
    choice, not an inherent property of the data. The radar borrows
    the visual grammar of maps and diagrams, where *near* means related
    and *far* means independent, and applies it to a set of dimensions
    that have no natural topology. The reader's brain tries to interpret
    the shape though it is in fact arbitrary.

    The grid below shows the same eight percentiles for a particular player
    rendered under nine different orderings. The percentile values are
    identical in every tile; only the angular assignment changes.
    """)
    return


@app.cell
def _grid_nine(by_id, mo, np, plt, roster):
    g_saul = by_id[roster["saul"]]
    grid_pcts = g_saul["pcts_8"]
    grid_seeds = [1, 4, 7, 11, 18, 22, 27, 33, 41]
    fig_grid = plt.figure(figsize=(7.4, 7.6), dpi=110, facecolor="white")
    n_spokes = len(grid_pcts)
    angles = np.linspace(0, 2 * np.pi, n_spokes, endpoint=False)
    for g_k, seed in enumerate(grid_seeds):
        ax_k = fig_grid.add_subplot(3, 3, g_k + 1, projection="polar")
        g_rng_k = np.random.default_rng(seed)
        g_perm = g_rng_k.permutation(n_spokes)
        g_permuted = np.array([grid_pcts[j] for j in g_perm], dtype=float)
        ca = np.append(angles, angles[0])
        cv = np.append(g_permuted, g_permuted[0])
        ax_k.set_theta_offset(np.pi / 2)
        ax_k.set_theta_direction(-1)
        ax_k.plot(ca, cv, color="#1B3E6F", linewidth=1.0)
        ax_k.fill(ca, cv, color="#2A60A8", alpha=0.35)
        ax_k.set_ylim(0, 100)
        ax_k.set_yticks([25, 50, 75])
        ax_k.set_yticklabels([])
        ax_k.set_xticks(angles)
        ax_k.set_xticklabels([""] * n_spokes)
        ax_k.grid(color="#D0D0D0", linewidth=0.4)
        ax_k.spines["polar"].set_color("#D0D0D0")
        ax_k.spines["polar"].set_linewidth(0.4)
    fig_grid.suptitle(
        f"The same player under nine orderings — {g_saul['name']}, 2015/16",
        fontsize=10.5,
        y=0.995,
    )
    fig_grid.tight_layout(rect=(0, 0, 1, 0.97))
    mo.as_html(fig_grid)
    return


@app.cell(hide_code=True)
def _subsec_13(mo):
    mo.md(r"""
    ### The radial encoding exaggerates strengths and hides weaknesses

    Ordering aside, the radar has a second problem.
    The radial axis encodes percentile linearly. For example, a
    p80 spoke is twice as long as a p40 spoke. The *polygon area*,
    however, has a closed form for $n$ spokes at equal angular steps:

    $$A = \tfrac{1}{2} \sin\!\left(\tfrac{2\pi}{n}\right) \sum_i r_i \, r_{i+1}.$$

    Every term is a product of *adjacent* values, so each spoke's
    contribution to the polygon is a triangle whose two sides are its
    own length and its neighbour's. A spoke's visual weight is
    therefore proportional to its own percentile **multiplied by**
    its neighbour's, not to its percentile alone (even though, again, it
    is not necessarily related to its neighbor). A high spoke
    flanked by other high spokes is amplified; a low spoke flanked
    by other low spokes is suppressed beyond what its percentile
    alone would suggest. The polygon a reader perceives is not the
    percentile vector; it is a non-linear, ordering-coupled
    rendering of it.

    Noted Athletic Blibao winger Iker Muniain, illustrated below, has a profile where the encoding's distortion is
    visible across most of his metrics in both directions.
    """)
    return


@app.cell
def _radial_spoke_bars(
    mo,
    np,
    players,
    plt,
    radar_labels,
    render_radar,
    spoke_area_contributions,
):
    """Iker Muniain's spoke ordering puts his two real strengths (xG p82,
    Prog. passes p81) non-adjacent on the radar, separated by mid-percentile
    spokes. That makes the encoding's distortion easy to read: several
    spokes are visibly amplified, several visibly suppressed."""
    rad_player = next(p for p in players if p["name"] == "Iker Muniain Goñi")
    rad_pcts = np.asarray(rad_player["pcts_8"], dtype=float)
    rad_contribs = spoke_area_contributions(rad_pcts)
    rad_actual = rad_contribs / rad_contribs.sum() * 100
    rad_linear = rad_pcts / rad_pcts.sum() * 100
    fig_r = render_radar(
        radar_labels,
        rad_pcts,
        title=f"{rad_player['name']} (default ordering)",
        figsize=(3.4, 3.4),
    )
    rad_dev = rad_actual - rad_linear
    fig_rad_b, ax_rad_b = plt.subplots(figsize=(3.4, 3.4), dpi=120, facecolor="white")
    rad_y = np.arange(len(radar_labels))[::-1]
    rad_colors = ["#2A60A8" if rad_d >= 0 else "#C44B5F" for rad_d in rad_dev]
    ax_rad_b.barh(rad_y, rad_dev, height=0.55, color=rad_colors, edgecolor="#1E1E1E", linewidth=0.4)
    ax_rad_b.axvline(0, color="#1E1E1E", linewidth=0.6)
    for rad_yy, rad_d in zip(rad_y, rad_dev, strict=True):
        rad_txt = f" {rad_d:+.1f} pp" if rad_d >= 0 else f"{rad_d:+.1f} pp "
        rad_ha = "left" if rad_d >= 0 else "right"
        ax_rad_b.text(rad_d, rad_yy, rad_txt, va="center", ha=rad_ha, fontsize=7, color="#1E1E1E")
    rad_ytick_labels = [
        f"{rad_lab}\np{round(rad_p)}" for rad_lab, rad_p in zip(radar_labels, rad_pcts, strict=True)
    ]
    ax_rad_b.set_yticks(rad_y)
    ax_rad_b.set_yticklabels(rad_ytick_labels, fontsize=7.5)
    ax_rad_b.set_xlabel("Polygon area share − representative share (pp)", fontsize=8)
    rad_pad = max(abs(rad_dev).max(), 1.0) * 1.5
    ax_rad_b.set_xlim(-rad_pad, rad_pad)
    ax_rad_b.tick_params(axis="x", labelsize=7)
    ax_rad_b.tick_params(axis="y", length=0)
    for rad_sp in ("top", "right", "left"):
        ax_rad_b.spines[rad_sp].set_visible(False)
    ax_rad_b.set_title(
        "Distortion per spoke  (blue = amplified,  red = suppressed)",
        fontsize=9.0,
        pad=6,
    )
    fig_rad_b.tight_layout()
    mo.hstack([mo.as_html(fig_r), mo.as_html(fig_rad_b)], justify="center")
    return


@app.cell(hide_code=True)
def _radial_caption(mo):
    mo.md(r"""
    Muniain's two real strengths — xG (p82) and Prog. passes (p81) —
    are nearly identical in percentile but drawn worlds apart by the
    polygon: Progressive passes is rendered faithfully, while xG is suppressed
    by 11.6 pp and ends up smaller than xA (p35) or Key passes
    (p55) purely because of who its neighbours happen to be. The
    polygon's would imply a creative passer rather than
    goal-involvement winger.
    """)
    return


@app.cell(hide_code=True)
def _subsec_15(mo):
    mo.md(r"""
    ### Non-adjacent comparisons are mentally punishing

    Each spoke of a radar is its own axis, oriented at its own
    angle. To compare any two variables, the reader has to mentally
    rotate one onto the other before judging which value is larger;
    the further apart the two spokes sit, the larger that rotation
    and the costlier the comparison. Various studies (*e.g.* Hou et al. 2022)
    have found  significantly slower comparison
    times for non-adjacent attributes.
    """)
    return


@app.cell
def _nonadj_fig(by_id, mo, np, percentile_color, plt, radar_labels, roster):
    nonadj_saul = by_id[roster["saul"]]
    nonadj_pcts = np.asarray(nonadj_saul["pcts_8"], dtype=float)
    nonadj_focal = [0, 3]
    nonadj_n = len(radar_labels)
    nonadj_angles = np.linspace(0, 2 * np.pi, nonadj_n, endpoint=False)

    nonadj_fig = plt.figure(figsize=(7.8, 3.8), dpi=120, facecolor="white")

    nonadj_ax_l = nonadj_fig.add_subplot(1, 2, 1, projection="polar")
    nonadj_ax_l.set_theta_offset(np.pi / 2)
    nonadj_ax_l.set_theta_direction(-1)
    nonadj_ca = np.append(nonadj_angles, nonadj_angles[0])
    nonadj_cv = np.append(nonadj_pcts, nonadj_pcts[0])
    nonadj_ax_l.plot(nonadj_ca, nonadj_cv, color="#C8C8C8", linewidth=1.0)
    nonadj_ax_l.fill(nonadj_ca, nonadj_cv, color="#E8E8E8", alpha=0.55)
    for nonadj_i in nonadj_focal:
        nonadj_ax_l.plot(
            [nonadj_angles[nonadj_i], nonadj_angles[nonadj_i]],
            [0, nonadj_pcts[nonadj_i]],
            color="#1B3E6F",
            linewidth=2.2,
            solid_capstyle="round",
            zorder=4,
        )
        nonadj_ax_l.scatter(
            [nonadj_angles[nonadj_i]],
            [nonadj_pcts[nonadj_i]],
            s=55,
            color="#1B3E6F",
            zorder=5,
        )
    nonadj_ax_l.set_ylim(0, 100)
    nonadj_ax_l.set_yticks([25, 50, 75])
    nonadj_ax_l.set_yticklabels([])
    nonadj_ax_l.set_xticks(nonadj_angles)
    nonadj_labels_styled = [
        radar_labels[nonadj_j] if nonadj_j in nonadj_focal else "" for nonadj_j in range(nonadj_n)
    ]
    nonadj_ax_l.set_xticklabels(nonadj_labels_styled, fontsize=9, color="#1B3E6F")
    nonadj_ax_l.tick_params(axis="x", pad=4)
    nonadj_ax_l.grid(color="#E8E8E8", linewidth=0.4)
    nonadj_ax_l.spines["polar"].set_color("#D0D0D0")
    nonadj_ax_l.spines["polar"].set_linewidth(0.4)

    nonadj_ax_r = nonadj_fig.add_subplot(1, 2, 2)
    nonadj_y = np.arange(len(nonadj_focal))[::-1]
    nonadj_focal_pcts = nonadj_pcts[nonadj_focal]
    nonadj_focal_labels = [radar_labels[nonadj_k] for nonadj_k in nonadj_focal]
    nonadj_ax_r.barh(
        nonadj_y,
        nonadj_focal_pcts,
        color=[percentile_color(nonadj_p) for nonadj_p in nonadj_focal_pcts],
        edgecolor="#1E1E1E",
        linewidth=0.4,
        height=0.5,
    )
    for nonadj_yy, nonadj_pp in zip(nonadj_y, nonadj_focal_pcts, strict=True):
        nonadj_ax_r.text(nonadj_pp + 2, nonadj_yy, f"{nonadj_pp:.0f}", va="center", fontsize=9)
    nonadj_ax_r.set_yticks(nonadj_y)
    nonadj_ax_r.set_yticklabels(nonadj_focal_labels, fontsize=9)
    nonadj_ax_r.set_xlim(0, 108)
    nonadj_ax_r.set_xticks([0, 25, 50, 75, 100])
    nonadj_ax_r.set_xlabel("Percentile vs position", fontsize=8)
    nonadj_ax_r.tick_params(axis="x", labelsize=7)
    for nonadj_sp in ("top", "right"):
        nonadj_ax_r.spines[nonadj_sp].set_visible(False)

    nonadj_fig.tight_layout()
    mo.as_html(nonadj_fig)
    return


@app.cell(hide_code=True)
def _nonadj_caption(mo):
    mo.md(r"""
    Same two metrics, two encodings. On
    the radar plot, comparing two similar but non-adjacent values is tricky, while the difference leaps off the page on a simple bar chart.
    """)
    return


@app.cell(hide_code=True)
def _steelman(mo):
    mo.md(r"""
    ### Radar plots done right

    To be clear and fair, the argument I am making is against a specific use of polar
    coordinates: a closed polygon over independent percentile metrics
    that have no natural angular structure. It is not against polar
    coordinates in general. A wind rose, a clock-face plot of
    events by hour, a shot map by attack angle: these *are*
    polar by nature. In each case, the radial axis encodes a real direction or
    time, adjacency on the circle is genuine adjacency in the
    underlying quantity, and the closed shape reads as a real
    distribution rather than as a designer-imposed silhouette. None
    of the structural problems seen with football radar applies, because the
    structure that the polygon implies is actually there.

    Rugby's [directional tackle
    visualisation](https://www.rpubs.com/starting7s/tackle_viz) is
    a good sports example. The ball carrier's line of
    running is fixed at 12 o'clock; tackle attempts are plotted by
    clock position around the circle, with radial distance encoding
    frequency. Here, the polygon's
    shape is a genuine distribution, and helps identify a defender's blind-side
    weakness or a team's tendency to concede from one flank.
    """)
    return


@app.cell
def _rugby_tackle_fig(mo, np, plt):
    """Synthetic illustration of a rugby directional tackle plot.

    Right-shoulder-dominant defender: more attempts on the dominant
    side, sharply higher miss rates on the non-dominant side and
    behind. The angular axis is a real physical direction (clock
    position relative to the ball carrier's line of running), so
    permuting wedges would be meaningless.
    """
    rug_clock_labels = ["12", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"]
    rug_attempts = np.array([16, 18, 22, 19, 12, 6, 5, 7, 11, 14, 13, 15], dtype=float)
    rug_missed = np.array([1, 1, 2, 2, 4, 3, 3, 4, 5, 6, 4, 3], dtype=float)
    rug_made = rug_attempts - rug_missed
    rug_angles = 2 * np.pi * np.arange(12) / 12
    rug_width = 2 * np.pi / 12 * 0.92

    fig_rug = plt.figure(figsize=(4.6, 4.6), dpi=120, facecolor="white")
    ax_rug = fig_rug.add_subplot(111, projection="polar")
    ax_rug.set_theta_offset(np.pi / 2)
    ax_rug.set_theta_direction(-1)
    ax_rug.bar(
        rug_angles,
        rug_made,
        width=rug_width,
        color="#2A60A8",
        edgecolor="white",
        linewidth=0.6,
        label="Made",
    )
    ax_rug.bar(
        rug_angles,
        rug_missed,
        bottom=rug_made,
        width=rug_width,
        color="#C44B5F",
        edgecolor="white",
        linewidth=0.6,
        label="Missed",
    )
    ax_rug.set_xticks(rug_angles)
    ax_rug.set_xticklabels(rug_clock_labels, fontsize=9)
    ax_rug.set_yticks([])
    ax_rug.spines["polar"].set_color("#D0D0D0")
    ax_rug.spines["polar"].set_linewidth(0.6)
    ax_rug.grid(color="#E8E8E8", linewidth=0.4)
    ax_rug.set_title(
        "Tackles by approach direction\n(12 = ball carrier's line of running)",
        fontsize=10,
        pad=12,
    )
    ax_rug.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        fontsize=8,
        frameon=False,
    )
    fig_rug.tight_layout()
    mo.as_html(fig_rug)
    return


@app.cell(hide_code=True)
def _rugby_caption(mo):
    mo.md(r"""
    The above shows a synthetic right-shoulder-dominant defender. Most attempts come
    from the front (12 to 3 o'clock); miss rate climbs sharply on
    the left-shoulder side (8–10) and behind (5–7). The asymmetry
    suggests the tackling profile.

    In contrast, the football player radar takes that same visual grammar and
    applies it to a
    list of independent dimensions with no natural ordering and no
    angular interpretation.
    """)
    return


@app.cell(hide_code=True)
def _act2_header(mo):
    mo.md(r"""
    ## Toward an appropriate visualization

    The goal here isn't to compile a tour of alternatives, it's
    to apply the structural critiques to each candidate and see which
    pass. If a display resists arbitrary ordering, area distortion, and
    the non-adjacent comparison penalty, the 2D space it occupies on the page means
    something.
    """)
    return


@app.cell
def _savant_strip(by_id, mo, np, percentile_color, plt, radar_labels, roster):
    sv_saul = by_id[roster["saul"]]
    sv_pcts = sv_saul["pcts_8"]
    fig_sv, ax_sv = plt.subplots(figsize=(5.6, 3.2), dpi=120, facecolor="white")
    sv_y = np.arange(len(radar_labels))[::-1]
    ax_sv.barh(
        sv_y,
        sv_pcts,
        color=[percentile_color(sv_p) for sv_p in sv_pcts],
        edgecolor="#1E1E1E",
        linewidth=0.4,
        height=0.7,
    )
    for sv_yy, sv_p in zip(sv_y, sv_pcts, strict=True):
        ax_sv.text(sv_p + 2, sv_yy, f"{sv_p:.0f}", va="center", fontsize=8)
    ax_sv.set_yticks(sv_y)
    ax_sv.set_yticklabels(radar_labels, fontsize=9)
    ax_sv.set_xlim(0, 108)
    ax_sv.set_xticks([0, 25, 50, 75, 100])
    ax_sv.set_xlabel("Percentile vs position", fontsize=8)
    ax_sv.tick_params(axis="x", labelsize=7)
    for sv_sp in ("top", "right"):
        ax_sv.spines[sv_sp].set_visible(False)
    ax_sv.set_title(
        f"Percentile strip — {sv_saul['name']}, 2015/16", fontsize=10, pad=8
    )
    fig_sv.tight_layout()
    mo.vstack(
        [
            mo.md(
                r"""
                The visual-perception literature has been unambiguous about this:
                *positions along a quantitative scale are much
                easier to compare when they are laid out linearly along a single
                vertical or horizontal axis.* Length on a shared baseline is the
                most accurate quantitative encoding humans have; angle, area, and
                radial position sit near the bottom of the same ranking. 
                The fix follows directly from the diagnosis.

                The dominant alternative in baseball analytics is the
                **percentile bar strip**, popularised by [Baseball Savant](https://baseballsavant.mlb.com/savant-player/aaron-judge-592450). Each
                metric gets a horizontal bar on a diverging colour scale; the
                metric is named on the left, the bar extends to the percentile
                on the right. The same player and the same eight metrics:
                """
            ),
            mo.as_html(fig_sv),
        ]
    )
    return


@app.cell(hide_code=True)
def _three_tests_on_bars(mo):
    mo.md(r"""
    Let's run the radar's pathologies back through this bar strip: Permuting rows changes nothing. Each row's encoding
    is `(label, length)` and the perceived magnitude is independent of
    what sits above or below it. There is no polygon and therefore no
    area term that depends on adjacency. The encoding is linear: a 90th-
    percentile bar is exactly twice as long as a 45th, not four times as
    visually weighty. And every metric sits on the same shared axis, so
    comparing the first row to the last is the same task as comparing
    two adjacent rows. No mental rotation,
    no angular penalty.

    The bar strip isn't fancy. That's the feature. Its 2D space means
    something specific: one axis is metric identity, the other is
    percentile. The reader cannot be visually misled by design
    choices the analyst didn't mean to make.
    """)
    return


@app.cell(hide_code=True)
def _survey_prose(mo):
    mo.md(r"""
    The same logic explains why the *other* visualisations that succeed
    in cross-sport analytics also pass the structural tests.

    - **[Kirk Goldsberry's shot charts](https://fivethirtyeight.com/features/how-mapping-shots-in-the-nba-changed-it-forever/)** (basketball) — the 2D space *is*
      the court. Coordinates on the chart are coordinates on the floor;
      reordering doesn't apply, adjacency is physical, and area encodes
      shot density by choice rather than as a side effect of closing a
      polygon.
    - **[Pass sonars](https://www.americansocceranalysis.com/home/2025/9/14/a-guide-to-the-asa-vizhub) and [xT heatmaps](https://karun.in/blog/expected-threat.html)** (football) — direction and
      distance are literal. Bin sizes are the designer's call, but the
      reader reads them as the physical quantities they represent.
    - **[HockeyViz shot maps](https://hockeyviz.com/howto/shotMap)** (hockey) — the rink coordinates are the chart's 2D space; red and blue
      cells encode whether a team is generating shots above or below
      the league average from each location. Same invariance as
      Goldsberry's charts.

    The principle falls out of the table: **if you use a 2D space, the
    axes must mean something real.** Field coordinates work.
    Statistically learned factor groups work. Literal physical
    quantities work. Arbitrary angular assignments connected into a
    polygon do not.
    """)
    return


@app.cell(hide_code=True)
def _act3_header(mo):
    mo.md(r"""
    ## The replacement: a football player card

    The survey above is not a buffet of options. It is a filter. The
    question is not "what else could we use?" but "what satisfies the
    structural requirements that radars fail?" Any replacement must
    preserve the compactness of the radar plot while eliminating the geometric
    artifacts: area distortion, axis-order dependence, and the
    non-adjacent comparison penalty.

    The card below is an attempt to do exactly that. It borrows from
    Baseball Savant's percentile strip (linear encoding, no polygon),
    from Dean Oliver's Four Factors (reduce before you display), and
    from the ridge-plot literature (show the distribution, not just
    the rank). It is built as two panels because a single display
    cannot simultaneously answer every question a radar is asked to
    answer. Panel A gives the headline: a single scalar composite
    with transparent additive decomposition. Panel B gives the
    profile: every metric, grouped into empirically derived
    dimensions, with the peer distribution visible behind each one.
    The design requirement that drove every choice is simple: the
    card must pass every structural critique the radar fails.
    """)
    return


@app.cell
def _panel_b_renderer(gaussian_kde, np, percentile_color, plt):
    """Inline Panel B: per-metric ridge plot with focal player marker."""

    def render_panel_b_inline(
        focal,
        groups,
        group_order,
        metric_label_map,
        position_cohorts,
        lower_better,
    ):
        # Order groups, then metrics within each group.
        ordered = [(g, groups[g]) for g in group_order if g in groups]
        all_metrics = []
        group_breaks = []  # row indices where a group label sits
        for g, ms in ordered:
            group_breaks.append((g, len(all_metrics)))
            for m in ms:
                all_metrics.append((g, m))
        # Header rows get extra height so the gap above each header reads as
        # group separation; metric rows stay at unit height.
        height_ratios = []
        for _g, ms in ordered:
            height_ratios.append(1.8)
            height_ratios.extend([1.0] * len(ms))
        n_rows = len(height_ratios)
        height = max(0.32 * n_rows + 0.6, 5.5)

        fig = plt.figure(figsize=(6.0, height), dpi=110, facecolor="white")
        gs = fig.add_gridspec(
            n_rows,
            1,
            hspace=0.25,
            left=0.30,
            right=0.86,
            top=0.96,
            bottom=0.04,
            height_ratios=height_ratios,
        )

        cohort = position_cohorts.get(focal["position"], {})

        row_i = 0
        for g, metrics in ordered:
            # Group header row
            ax_g = fig.add_subplot(gs[row_i, 0])
            ax_g.axis("off")
            group_pcts = [
                focal["pcts_23"].get(m) for m in metrics if focal["pcts_23"].get(m) is not None
            ]
            mean_p = float(np.mean(group_pcts)) if group_pcts else 0.0
            ax_g.text(
                0.0,
                0.18,
                g.capitalize().replace("_", " "),
                fontsize=10,
                fontweight="bold",
                va="center",
            )
            ax_g.text(
                1.0,
                0.18,
                f"{mean_p:.0f}",
                fontsize=10,
                fontweight="bold",
                va="center",
                ha="right",
                color=percentile_color(mean_p),
            )
            ax_g.set_xlim(0, 1)
            ax_g.set_ylim(0, 1)
            row_i += 1
            for m in metrics:
                ax_m = fig.add_subplot(gs[row_i, 0])
                row_i += 1
                ax_m.set_facecolor("none")
                peers = np.asarray(cohort.get(m, []), dtype=float)
                peers = peers[np.isfinite(peers)]
                if len(peers) < 3:
                    ax_m.axis("off")
                    continue
                lo, hi = np.percentile(peers, [1, 99])
                span = max(hi - lo, 1e-6)
                lo -= span * 0.08
                hi += span * 0.08
                grid = np.linspace(lo, hi, 200)
                density = gaussian_kde(peers, grid)
                ax_m.fill_between(grid, 0, density, color="#C9C9C9", alpha=0.75, linewidth=0)
                ax_m.plot(grid, density, color="#C9C9C9", linewidth=0.5)
                focal_raw = focal["raws_23"].get(m)
                focal_pct = focal["pcts_23"].get(m)
                if focal_raw is not None and focal_pct is not None:
                    fv = float(np.clip(focal_raw, lo, hi))
                    fd = float(np.interp(fv, grid, density))
                    color = percentile_color(focal_pct)
                    ax_m.plot([fv, fv], [0, fd], color=color, linewidth=1.2, clip_on=False)
                    ax_m.scatter(
                        [fv],
                        [fd],
                        s=42,
                        color=color,
                        edgecolor="#1E1E1E",
                        linewidths=0.6,
                        zorder=5,
                        clip_on=False,
                    )
                ax_m.set_xlim(lo, hi)
                ax_m.set_ylim(0, density.max() * 1.25)
                ax_m.set_xticks([])
                ax_m.set_yticks([])
                for sp in ax_m.spines.values():
                    sp.set_visible(False)
                ax_m.text(
                    -0.01,
                    0.5,
                    metric_label_map.get(m, m),
                    transform=ax_m.transAxes,
                    ha="right",
                    va="center",
                    fontsize=8.5,
                )
                if focal_pct is not None:
                    ax_m.text(
                        1.02,
                        0.5,
                        f"{focal_pct:.0f}",
                        transform=ax_m.transAxes,
                        ha="left",
                        va="center",
                        fontsize=8.5,
                        fontweight="bold",
                        color=percentile_color(focal_pct),
                        family="DejaVu Sans Mono",
                    )
        return fig

    return (render_panel_b_inline,)


@app.cell
def _panel_a_renderer(plt):
    """Inline Panel A: composite headline + additive decomposition.

    Layout grammar mirrors `src/fpcard/render/panel_a.py`: each decomposition
    row uses a 3-column subgrid `[LEFT, RIGHT-LEFT, 1.0-RIGHT]` so the label,
    bar, and value live in their own columns and never overlap.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    LEFT = 0.28
    RIGHT = 0.86
    CATEGORIES = (
        ("finishing", "Finishing", "#0072B2"),
        ("creation", "Creation", "#E69F00"),
        ("progression", "Progression", "#009E73"),
        ("possession", "Possession", "#56B4E9"),
        ("defending", "Defending", "#CC79A7"),
    )
    # Possession term derived in-notebook from raws_23 because the current
    # blog_data.json was baked before the composite included possession.
    # Weights chosen so the term sits in the same magnitude band as the other
    # contributions; pass_pct is a fraction in [0,1], carries is a per-90 count.
    W_PASS_PCT = 0.1
    W_CARRIES = 0.001

    def _possession_contrib(focal):
        if (v := focal.get("fp_possession")) is not None:
            return float(v)
        raws = focal.get("raws_23") or {}
        pp = raws.get("pass pct") or 0.0
        car = raws.get("carries") or 0.0
        return W_PASS_PCT * float(pp) + W_CARRIES * float(car)

    def render_panel_a_inline(focal, season_label):
        cat_values = []
        for key, label, color in CATEGORIES:
            if key == "possession":
                val = _possession_contrib(focal)
            else:
                val = float(focal.get(f"fp_{key}", 0.0))
            cat_values.append((label, val, color))
        # Headline = sum of the five contributions so total agrees with breakdown.
        v = sum(val for _, val, _ in cat_values)
        max_v = max(max(val, 0.0) for _, val, _ in cat_values) or 1e-9

        fig = plt.figure(figsize=(7.5, 3.1), dpi=110, facecolor="white")
        outer = fig.add_gridspec(
            nrows=6,
            ncols=1,
            height_ratios=[0.13, 0.03, 0.20, 0.07, 0.54, 0.03],
            hspace=0.30,
            left=0.02,
            right=0.98,
            top=0.97,
            bottom=0.03,
        )

        ax_header = fig.add_subplot(outer[0])
        ax_header.axis("off")
        ax_header.text(
            0.02,
            0.5,
            focal["name"].upper(),
            transform=ax_header.transAxes,
            fontsize=13,
            fontweight="bold",
            va="center",
            ha="left",
        )
        ax_header.text(
            0.98,
            0.5,
            f"{focal['position']} · {focal['team']} · {focal['minutes']:.0f} min · {season_label}",
            transform=ax_header.transAxes,
            fontsize=8.5,
            color="#6C6C6C",
            va="center",
            ha="right",
        )

        ax_rule = fig.add_subplot(outer[1])
        ax_rule.axis("off")
        ax_rule.add_line(
            Line2D(
                [0.02, 0.98],
                [0.5, 0.5],
                transform=ax_rule.transAxes,
                color="#D0D0D0",
                linewidth=0.8,
            )
        )

        ax_hero = fig.add_subplot(outer[2])
        ax_hero.axis("off")
        ax_hero.text(
            0.260,
            0.5,
            "fpV/90",
            transform=ax_hero.transAxes,
            fontsize=10,
            color="#6C6C6C",
            fontweight="semibold",
            va="center",
            ha="right",
        )
        ax_hero.text(
            0.280,
            0.5,
            f"{v:+.3f}",
            transform=ax_hero.transAxes,
            fontsize=22,
            fontweight="bold",
            family="DejaVu Sans Mono",
            va="center",
            ha="left",
        )

        ax_caption = fig.add_subplot(outer[3])
        ax_caption.axis("off")
        ax_caption.text(
            0.260,
            0.5,
            "VALUE DECOMPOSITION",
            transform=ax_caption.transAxes,
            fontsize=7.5,
            color="#6C6C6C",
            fontweight="semibold",
            va="center",
            ha="right",
        )

        sub = outer[4].subgridspec(
            nrows=5,
            ncols=3,
            width_ratios=[LEFT, RIGHT - LEFT, 1.0 - RIGHT],
            hspace=0.35,
            wspace=0.0,
        )

        for i, (label, val, color) in enumerate(cat_values):
            ax_label = fig.add_subplot(sub[i, 0])
            ax_label.axis("off")
            ax_label.text(
                1.0 - 0.02 / LEFT,
                0.5,
                label,
                transform=ax_label.transAxes,
                fontsize=9.5,
                color=color,
                fontweight="semibold",
                va="center",
                ha="right",
            )

            ax_bar = fig.add_subplot(sub[i, 1])
            ax_bar.set_xlim(0, 1)
            ax_bar.set_ylim(0, 1)
            ax_bar.axis("off")
            ax_bar.add_patch(
                Rectangle(
                    (0, 0.35),
                    1.0,
                    0.30,
                    transform=ax_bar.transAxes,
                    facecolor="#D0D0D0",
                    alpha=0.5,
                    edgecolor="none",
                )
            )
            frac = max(val, 0.0) / max_v
            ax_bar.add_patch(
                Rectangle(
                    (0, 0.25),
                    frac,
                    0.50,
                    transform=ax_bar.transAxes,
                    facecolor=color,
                    edgecolor="none",
                )
            )

            ax_value = fig.add_subplot(sub[i, 2])
            ax_value.axis("off")
            ax_value.text(
                0.02 / (1.0 - RIGHT),
                0.5,
                f"{val:+.3f}",
                transform=ax_value.transAxes,
                fontsize=9.5,
                color=color,
                fontweight="semibold",
                family="DejaVu Sans Mono",
                va="center",
                ha="left",
            )

        return fig

    return (render_panel_a_inline,)


@app.cell(hide_code=True)
def _panel_a_header(mo):
    mo.md(r"""
    ### Panel A — composite with additive decomposition

    fpV/90 is a custom composite built from the five factor groups
    in Panel B, with each group's contribution broken out as an
    additive bar. It is not VAEP or goals added, which require
    event-level data not available in the StatsBomb Open Data set,
    but a position-adjusted value index derived from the same per-90
    metrics that feed the ridges. The reader sees the headline number
    and, immediately, which parts of the player's game produced it.
    This is the bar-chart discipline from the survey above applied to
    a composite metric: no area, no adjacency, linear encoding.
    """)
    return


@app.cell
def _panel_a_messi(by_id, mo, render_panel_a_inline, roster, season_label):
    pam_messi = by_id[roster["messi"]]
    fig_pam = render_panel_a_inline(pam_messi, season_label)
    mo.as_html(fig_pam)
    return


@app.cell(hide_code=True)
def _panel_b_header(mo):
    mo.md(r"""
    ### Panel B — grouped percentile ridges

    Panel B replaces the polygon with a row for each metric, grouped
    into a set of empirically derived dimensions. The grey shape is the peer
    distribution, which provides context for the focal player's value shown by the colored dot. Groups
    are labelled and each group's mean percentile sits on the right of
    the header.

    The five groups aren't an editorial choice, but rather the
    output of an *anchored* Bayesian confirmatory factor analysis. Each
    factor has one **anchor** metric; I made subjective choices here, but they should be relatively uncontroversial:

        - xG → finishing
        - progressive passes → creation
        - progressive carries → progression
        - pass pct → possession
        - tackles won → defending

    The anchor's loading on its own factor is pinned near 1
    by a tight `LogNormal` prior and structural zeros on the
    other four columns. The remaining eighteen metrics get free
    standard normal loadings on every factor, allowing the data to determine where
    each ends up. Factors are orthogonal (an LKJ correlation prior
    produced multimodal posteriors in earlier runs), per-metric residual
    standard deviations are `HalfNormal(1)`, and latent factor scores
    are marginalized out:

    ```python
    import numpy as np
    import pymc as pm
    import pytensor.tensor as pt

    ANCHORS = {
        "finishing":   "xg",
        "creation":    "progressive passes",
        "progression": "progressive carries",
        "possession":  "pass pct",
        "defending":   "tackles won",
    }

    with pm.Model(coords={"metric": metric_names,
                          "factor": factor_names,
                          "nonanchor_metric": nonanchor_metric_names}):
        # Anchor diagonal: tight prior keeps each anchor's loading near 1.
        anchor_diag = pm.LogNormal("anchor_diag", mu=0.0, sigma=0.15,
                                   dims="factor")

        # Every (non-anchor metric, factor) loading is free under N(0, 1).
        nonanchor = pm.Normal("nonanchor_loadings", 0.0, 1.0,
                              dims=("nonanchor_metric", "factor"))

        # Assemble Λ (23 x 5): anchor rows have one positive entry plus
        # structural zeros; non-anchor rows take their values from
        # `nonanchor`.
        L = pt.zeros((p, k))
        L = pt.set_subtensor(L[nonanchor_idx, :], nonanchor)
        L = pt.set_subtensor(L[anchor_idx, np.arange(k)], anchor_diag)
        Lambda = pm.Deterministic("Lambda", L, dims=("metric", "factor"))

        # Per-metric residual standard deviation.
        Psi = pm.HalfNormal("Psi", sigma=1.0, dims="metric")

        Sigma = pt.dot(Lambda, Lambda.T) + pt.diag(Psi**2)
        pm.MvNormal("y", mu=pt.zeros(p), cov=Sigma, observed=X)
    ```

    This ran in less than a minute on my Framework laptop. We can then visualize the posterior-mean loadings:
    """)
    return


@app.cell
def _factor_loadings_fig(factor_loadings, mo, np, plt):
    """Posterior-mean factor loadings heatmap. Black borders mark the five anchors."""

    fl_metrics = factor_loadings["metrics"]
    fl_factors = factor_loadings["factors"]
    fl_matrix = np.asarray(factor_loadings["loadings"], dtype=float)
    fl_anchors = factor_loadings["anchors"]

    fig_fl, ax_fl = plt.subplots(figsize=(5.4, 7.2), dpi=120, facecolor="white")
    fl_im = ax_fl.imshow(
        fl_matrix, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto"
    )

    for fl_i in range(fl_matrix.shape[0]):
        for fl_j in range(fl_matrix.shape[1]):
            fl_v = fl_matrix[fl_i, fl_j]
            fl_text = "—" if abs(fl_v) < 0.005 else f"{fl_v:.2f}"
            fl_color = "white" if abs(fl_v) > 0.55 else "#1E1E1E"
            ax_fl.text(
                fl_j,
                fl_i,
                fl_text,
                ha="center",
                va="center",
                fontsize=7,
                color=fl_color,
            )

    ax_fl.set_xticks(range(len(fl_factors)))
    ax_fl.set_xticklabels(
        [fl_f.capitalize() for fl_f in fl_factors],
        fontsize=9,
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    ax_fl.set_yticks(range(len(fl_metrics)))
    ax_fl.set_yticklabels(fl_metrics, fontsize=8)
    ax_fl.tick_params(
        axis="x", top=False, labeltop=False, bottom=True, labelbottom=True
    )

    for fl_factor, fl_anchor_metric in fl_anchors.items():
        if fl_anchor_metric in fl_metrics and fl_factor in fl_factors:
            fl_ai = fl_metrics.index(fl_anchor_metric)
            fl_aj = fl_factors.index(fl_factor)
            ax_fl.add_patch(
                plt.Rectangle(
                    (fl_aj - 0.5, fl_ai - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor="#1E1E1E",
                    linewidth=1.5,
                )
            )

    ax_fl.set_title(
        "Posterior-mean factor loadings\n(black borders mark anchors)",
        fontsize=10,
        pad=10,
    )
    fig_fl.colorbar(
        fl_im,
        ax=ax_fl,
        fraction=0.046,
        pad=0.04,
        shrink=0.7,
        label="Loading on factor",
    )
    fig_fl.tight_layout()
    mo.as_html(fig_fl)
    return


@app.cell(hide_code=True)
def _panel_b_groups(group_order, groups, metric_label_map, mo):
    """Heatmap reading + factor groups list + intro to the Messi figure."""

    g_lines = []
    for g_name in group_order:
        if g_name not in groups:
            continue
        g_labels = [metric_label_map.get(m, m) for m in groups[g_name]]
        g_lines.append(f"**{g_name.capitalize()}.** {', '.join(g_labels)}.")
    g_body = "\n\n".join(g_lines)
    md_parts = [
        "Most non-anchors have a clear primary factor: shots and goals "
        "on finishing, *xA* and key passes on creation, dribbles on "
        "progression, pressures on defending. A few are interesting: "
        "*crosses* land in *progression* rather than *creation*, "
        "*carries* split between *possession* and *creation*, and "
        "*through balls* have weak loadings everywhere (too rare for "
        "the model to pin down).",
        g_body,
        "Here is Messi in the 2015/16 season:",
    ]
    mo.md("\n\n".join(md_parts))
    return


@app.cell
def _panel_b_messi(
    by_id,
    group_order,
    groups,
    metric_label_map,
    mo,
    position_cohorts,
    render_panel_b_inline,
    roster,
):
    pbm_messi = by_id[roster["messi"]]
    fig_pbm = render_panel_b_inline(
        pbm_messi,
        groups,
        group_order,
        metric_label_map,
        position_cohorts,
        lower_better=set(),
    )
    mo.as_html(fig_pbm)
    return


@app.cell(hide_code=True)
def _panel_b_three_tests(mo):
    mo.md(r"""
    Panel B inherits the bar strip's invariance: no polygon, no
    adjacency, linear encoding, every comparison reducible to vertical
    eye movement on a shared axis. It also adds something the strip does
    not have: each row is a *distribution*, not a single bar. The
    width and shape of the ridge encode whether a 90th-percentile gap
    is a genuinely extreme value (long-tailed distribution) or a
    nominal one (tight distribution with a small absolute gap). A
    radar compresses that information out by encoding only the rank.
    """)
    return


@app.cell(hide_code=True)
def _picker_prose(mo):
    mo.md(r"""
    ### Try it

    Pick any player from the dropdown. The population here is La Liga outfield players with 900+ minutes played during the 2015/16 season.
    """)
    return


@app.cell
def _picker(mo, players):
    eligible = [p for p in players if p["minutes"] >= 900]
    eligible.sort(key=lambda p: -p["minutes"])
    options = [
        f"{p['name']}  ·  {p['team']}  ·  {p['position']}  ({p['minutes']:.0f} min)"
        for p in eligible
    ]
    label_to_id = {opt: p["player_id"] for opt, p in zip(options, eligible, strict=True)}
    default = next(
        (opt for opt in options if "Messi" in opt),
        options[0] if options else "",
    )
    player_dropdown = mo.ui.dropdown(
        options=options, value=default, label="Player", searchable=True, full_width=True
    )
    player_dropdown
    return label_to_id, player_dropdown


@app.cell
def _picker_focal(label_to_id, player_dropdown):
    focal_id = label_to_id[player_dropdown.value]
    return (focal_id,)


@app.cell
def _picker_panel_a(by_id, focal_id, mo, render_panel_a_inline, season_label):
    focal_a = by_id[focal_id]
    fig_pick_a = render_panel_a_inline(focal_a, season_label)
    mo.as_html(fig_pick_a)
    return


@app.cell
def _picker_panel_b(
    by_id,
    focal_id,
    group_order,
    groups,
    metric_label_map,
    mo,
    position_cohorts,
    render_panel_b_inline,
):
    focal_b = by_id[focal_id]
    fig_pick_b = render_panel_b_inline(
        focal_b, groups, group_order, metric_label_map, position_cohorts, lower_better=set()
    )
    mo.as_html(fig_pick_b)
    return


@app.cell(hide_code=True)
def _coda(mo):
    mo.md(r"""
    With this, a reader can sweep down the rows,
    see where the dot sits in each peer density, and walk away with a
    profile rather than a silhouette. The shape they remember is the
    shape of the player's skills against his peers, not a spurious artifact.

    There is a quieter benefit, too. The radar is a chart that has to
    be *learned*: you have to know which spoke is which, that the area
    is meaningless, that the closure is decorative, that adjacency is
    an arbitrary choice the analyst made. The people who read radars
    fluently are the ones who have spent years staring at them and
    have internalised patterns to watch out for. For everyone else,
    specifically newcomers to football analytics,
    the radar is a barrier. The card uses
    primitives a reader can process: a position on a number line, a
    dot inside a distribution, a coloured bar that adds up to a total.
    Nothing about reading it requires prior immersion.

    None of this means the card is the only (or the best) answer. It is just
    my take, assembled from ideas other people landed on first. Someone else, faced with the
    same critique, might build something different, such as small multiples
    of shot maps, slope graphs of season-over-season change, a
    text-first dossier with sparklines, a bump chart of league rank.
    The point of all this is the diagnosis, not the prescription.
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
