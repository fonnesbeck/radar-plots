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


@app.cell
def _imports():
    import json as _json_mod
    import urllib.request as _urllib_request

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    json = _json_mod
    urllib_request = _urllib_request
    return json, mo, np, plt, urllib_request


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
    return (
        by_id,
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
        polygon_area,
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

    return (extreme_orderings,)


@app.cell(hide_code=True)
def _title(mo):
    mo.md(r"""
    # Radar Plots Must Die

    *A fit-for-purpose replacement for the football player radar.*

    Radar plots are everywhere in football (soccer) analytics. StatsBomb,
    The Athletic, FBref, and most analytics accounts on social media use
    them. They look rigorous. They
    compress a lot of numbers into one distinctive shape. But they are also,
    on reflection, a remarkably poor way to read a player: the polygon that
    the reader perceives is driven more by arbitrary choices
    the designer made than by the underlying numbers. The objections to the
    use of radar plots are not new, but I want to summarize them, survey what
    visualisations that *do* work have in common, and present an idea for
    replacing radar plots based on ideas that have been successful elsewhere.
    """)
    return


@app.cell(hide_code=True)
def _act1_header(mo):
    mo.md(r"""
    ## What radars actually show you

    A radar plot takes a vector of percentiles and draws it as a closed
    polygon in two dimensions. The reader perceives the polygon as a
    shape — they see area, aspect ratio, pointiness, balance,
    lopsidedness. None of those perceptual features correspond to
    anything real about the player. They are artifacts of how the chart
    is constructed.

    Here is what one looks like in the wild — eight per-90 metrics for
    Saúl Ñíguez at Atlético Madrid in 2015/16, drawn in the
    [StatsBomb](https://blogarchive.statsbomb.com/articles/soccer/understand-football-radars-for-mugs-and-muggles/)
    template that most readers will recognise.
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
    Each spoke is a per-90 metric; each metric's value is encoded as
    distance from the center on a percentile scale; the polygon is filled
    to give the reader a memorable silhouette; raw per-90 values are
    printed alongside the metric labels so the reader can sanity-check
    against the rank. This is the format the rest of the post is about.

    The root of the problem is that radars use *lines* to connect
    *independent* quantitative dimensions. The line segments between one
    metric's value and the next imply a relationship — a slope, an
    interpolation, a path the eye can travel — but no such relationship
    exists. *xG* and *tackles* are not points on a continuum; the segment
    between them is graphical fiction. Everything that goes wrong with
    radars follows from those fictional segments. They are what makes the
    ordering matter, what closes the polygon, and what gives the polygon
    the area the reader ends up reading. The sections that follow take
    one consequence at a time.
    """)
    return


@app.cell(hide_code=True)
def _subsec_11(mo):
    mo.md(r"""
    ### The angular ordering is arbitrary

    There is no intrinsic order among football's per-90 metrics.
    *xG, tackles, pass completion, aerials won* are independent
    quantitative dimensions — you pick an ordering, publish it, and
    the reader internalises whatever meaning the shape suggests. Any ordering is defensible; many orderings get published
    across different outlets. The grid below shows the same player's
    eight percentiles rendered under nine different orderings. The
    percentile values are identical in every tile — only the angular
    assignment changes.

    StatsBomb's original radar tutorial presents named "player type
    shapes" — the Starfish of Futility, the Bowtie of Sadness, the Pure
    Goalscorer, the Elite Creative Passer. These are presented as
    discoveries about player identity, but they are actually discoveries
    about polygon geometry under a fixed axis ordering. A "Bowtie of
    Sadness" is simply two strong metrics placed on opposite sides of
    the polygon. Reorder the axes and the bowtie collapses into an
    unremarkable blob; the player is the same, but the "type"
    evaporates. Ted Knutson himself concedes: *"Order of variables
    matters."*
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


@app.cell
def _grid_caption(by_id, mo, roster):
    gc_saul_name = by_id[roster["saul"]]["name"]
    mo.md(
        rf"""
        Nine polygons, one player, one season. The percentile values are
        identical in every tile; only the angular ordering changes. Any
        "reading" you might attach to a given shape — workhorse, specialist,
        destroyer — would come from the axis labels you saw alongside it,
        not from the shape itself. Strip the labels and the shape on its own
        tells you nothing about the player. {gc_saul_name} did not play nine
        different seasons. He played one.
        """
    )
    return


@app.cell
def _player_type_demo(
    by_id,
    extreme_orderings,
    mo,
    np,
    plt,
    radar_labels,
    roster,
):
    """Recreate a 'player type' shape and show it collapse under reordering."""
    pt_focal = by_id[roster["messi"]]
    pt_pcts = np.asarray(pt_focal["pcts_8"], dtype=float)
    pt_n = len(radar_labels)
    pt_angles = np.linspace(0, 2 * np.pi, pt_n, endpoint=False)

    pt_i_min, pt_i_max, pt_a_min, pt_a_max = extreme_orderings(pt_pcts)
    pt_ratio = pt_a_max / pt_a_min if pt_a_min > 0 else float("inf")

    pt_fig = plt.figure(figsize=(7.8, 3.8), dpi=120, facecolor="white")

    # Left: smallest-area ordering (collapsed / "starfish")
    pt_labels_min = [radar_labels[i] for i in pt_i_min]
    pt_pcts_min = [pt_pcts[i] for i in pt_i_min]
    pt_ax_l = pt_fig.add_subplot(1, 2, 1, projection="polar")
    pt_ax_l.set_theta_offset(np.pi / 2)
    pt_ax_l.set_theta_direction(-1)
    pt_ca = np.append(pt_angles, pt_angles[0])
    pt_cv = np.append(pt_pcts_min, pt_pcts_min[0])
    pt_ax_l.plot(pt_ca, pt_cv, color="#1B3E6F", linewidth=1.2)
    pt_ax_l.fill(pt_ca, pt_cv, color="#2A60A8", alpha=0.35)
    pt_ax_l.set_ylim(0, 100)
    pt_ax_l.set_yticklabels([])
    pt_ax_l.set_xticks(pt_angles)
    pt_ax_l.set_xticklabels(pt_labels_min, fontsize=8, color="#333")
    pt_ax_l.grid(color="#D0D0D0", linewidth=0.5)
    pt_ax_l.set_title(f"Smallest polygon · area {pt_a_min:,.0f}", fontsize=9, pad=10)

    # Right: largest-area ordering (swollen / "all-around")
    pt_labels_max = [radar_labels[i] for i in pt_i_max]
    pt_pcts_max = [pt_pcts[i] for i in pt_i_max]
    pt_ax_r = pt_fig.add_subplot(1, 2, 2, projection="polar")
    pt_ax_r.set_theta_offset(np.pi / 2)
    pt_ax_r.set_theta_direction(-1)
    pt_ca_r = np.append(pt_angles, pt_angles[0])
    pt_cv_r = np.append(pt_pcts_max, pt_pcts_max[0])
    pt_ax_r.plot(pt_ca_r, pt_cv_r, color="#1B3E6F", linewidth=1.2)
    pt_ax_r.fill(pt_ca_r, pt_cv_r, color="#2A60A8", alpha=0.35)
    pt_ax_r.set_ylim(0, 100)
    pt_ax_r.set_yticklabels([])
    pt_ax_r.set_xticks(pt_angles)
    pt_ax_r.set_xticklabels(pt_labels_max, fontsize=8, color="#333")
    pt_ax_r.grid(color="#D0D0D0", linewidth=0.5)
    pt_ax_r.set_title(f"Largest polygon · area {pt_a_max:,.0f}", fontsize=9, pad=10)

    pt_fig.tight_layout()
    mo.md(
        rf"""
        The same player, the same eight numbers, the two extremes of the
        40,320 possible orderings. Left: the smallest polygon the
        designer could draw of this player — a "Starfish of Futility"
        that reads as narrow and limited. Right: the largest polygon —
        an "All Around Super Forward" that reads as dominant across
        every dimension. The area differs by a factor of
        **{pt_ratio:.1f}×**. The underlying eight numbers are identical.
        StatsBomb's "[Understand Football Radars (For Mugs and
        Muggles)](https://blogarchive.statsbomb.com/articles/soccer/understand-football-radars-for-mugs-and-muggles/)"
        presents these shapes as player archetypes; what the shapes
        actually archetype is polygon geometry.

        {mo.as_html(pt_fig)}
        """
    )
    return


@app.cell(hide_code=True)
def _subsec_12(mo):
    mo.md(r"""
    ### Adjacency is the mechanism

    It is not quite correct to say "the ordering" matters, since
    rotating all axes by the same amount just spins the whole polygon
    without changing its shape or area. The thing that
    matters is *which values are next to which other values* — the
    adjacencies. The polygon area for a sequence of radii at equal
    angular steps has a closed form:

    $$A = \tfrac{1}{2} \sin\!\left(\tfrac{2\pi}{n}\right) \sum_i r_i \, r_{i+1}.$$

    Every term is a product of adjacent values. A designer who places
    two large percentiles next to each other is choosing to produce a
    larger polygon than a designer who spaces them apart. Below, the
    smallest- and largest-area orderings of this player's real numbers.
    """)
    return


@app.cell
def _adjacency_real(
    by_id,
    extreme_orderings,
    mo,
    radar_labels,
    render_radar,
    roster,
):
    adj_saul = by_id[roster["saul"]]
    adj_pcts = adj_saul["pcts_8"]
    adj_i_min, adj_i_max, adj_a_min, adj_a_max = extreme_orderings(adj_pcts)
    labels_min = [radar_labels[i] for i in adj_i_min]
    labels_max = [radar_labels[i] for i in adj_i_max]
    pcts_min = [adj_pcts[i] for i in adj_i_min]
    pcts_max = [adj_pcts[i] for i in adj_i_max]
    fig_min = render_radar(
        labels_min, pcts_min, title=f"Smallest polygon · area {adj_a_min:,.0f}", figsize=(3.6, 3.6)
    )
    fig_max = render_radar(
        labels_max, pcts_max, title=f"Largest polygon · area {adj_a_max:,.0f}", figsize=(3.6, 3.6)
    )
    mo.vstack(
        [
            mo.md(
                rf"""
                **{adj_saul["name"]}, 2015/16 — extreme orderings of his real
                percentiles.** Both polygons are valid radars of this
                player. Both are eight percentiles connected at equal
                angular steps. The one on the left reads as a weak fringe
                player. The one on the right reads as a balanced
                two-way midfielder. They are the same eight numbers.
                """
            ),
            mo.hstack([mo.as_html(fig_min), mo.as_html(fig_max)], justify="center"),
        ]
    )
    return


@app.cell
def _adjacency_toy(mo, polygon_area, render_radar):
    toy_labels = ["A", "B", "C", "D"]
    toy_alt = [90.0, 10.0, 90.0, 10.0]
    toy_grp = [90.0, 90.0, 10.0, 10.0]
    fig_alt = render_radar(
        toy_labels, toy_alt, title=f"Alternating · area {polygon_area(toy_alt):.0f}"
    )
    fig_grp = render_radar(toy_labels, toy_grp, title=f"Grouped · area {polygon_area(toy_grp):.0f}")
    mo.vstack(
        [
            mo.md(
                r"""
                The toy case makes the mechanism unambiguous. Two 90s and
                two 10s, arranged two ways. The alternating pattern places
                a 90 next to a 10 at every adjacency and the polygon
                collapses toward a thin bowtie. The grouped pattern puts
                the 90s next to each other and the polygon swells on one
                side and shrinks on the other.
                """
            ),
            mo.hstack([mo.as_html(fig_alt), mo.as_html(fig_grp)], justify="center"),
        ]
    )
    return


@app.cell(hide_code=True)
def _adjacency_editorial(mo):
    mo.md(r"""
    There is an editorial consequence here that deserves naming. A
    designer choosing an axis ordering is not picking a neutral
    layout; they are picking a polygon area, because the area is a
    permutation-dependent function of the numbers. In practice nobody
    does this deliberately. But nobody is constrained against it
    either. A radar is an *editable* summary of a player in a way
    that bar charts, percentile strips, and shot maps are not.
    """)
    return


@app.cell(hide_code=True)
def _subsec_13(mo):
    mo.md(r"""
    ### The radial encoding exaggerates strengths and hides weaknesses

    Even after fixing the angular ordering, the radar still has a
    second problem: the radial axis encodes percentiles linearly, but
    the reader's eye reads the *area* swept out by each spoke, which
    grows as the square of the radius. A 90th-percentile spoke
    contributes roughly four times the visual weight of a 45th, not
    twice. A player's one strength therefore dominates the polygon;
    their weaknesses collapse into a shrunken interior.
    """)
    return


@app.cell
def _radial_spoke_bars(
    by_id,
    mo,
    np,
    percentile_color,
    plt,
    radar_labels,
    render_radar,
    roster,
    spoke_area_contributions,
):
    rad_saul = by_id[roster["saul"]]
    rad_pcts = rad_saul["pcts_8"]
    rad_contribs = spoke_area_contributions(rad_pcts)
    rad_share = rad_contribs / rad_contribs.sum() * 100
    fig_r = render_radar(
        radar_labels, rad_pcts, title=f"{rad_saul['name']} (default ordering)", figsize=(3.4, 3.4)
    )
    fig_rad_b, ax_rad_b = plt.subplots(figsize=(3.4, 3.4), dpi=120, facecolor="white")
    rad_y = np.arange(len(radar_labels))[::-1]
    ax_rad_b.barh(
        rad_y,
        rad_share,
        color=[percentile_color(rad_p) for rad_p in rad_pcts],
        edgecolor="#1E1E1E",
        linewidth=0.4,
        height=0.7,
    )
    for rad_yy, rad_sh, rad_raw_p in zip(rad_y, rad_share, rad_pcts, strict=True):
        ax_rad_b.text(
            rad_sh + 0.6,
            rad_yy,
            f"{rad_sh:.0f}%  (p{rad_raw_p:.0f})",
            va="center",
            fontsize=7.5,
        )
    ax_rad_b.set_yticks(rad_y)
    ax_rad_b.set_yticklabels(radar_labels, fontsize=8)
    ax_rad_b.set_xlabel("Share of polygon area", fontsize=8)
    ax_rad_b.set_xlim(0, max(rad_share) * 1.5)
    ax_rad_b.tick_params(axis="x", labelsize=7)
    for rad_sp in ("top", "right"):
        ax_rad_b.spines[rad_sp].set_visible(False)
    ax_rad_b.set_title("Share of polygon area, per spoke", fontsize=9.5, pad=6)
    fig_rad_b.tight_layout()
    mo.hstack([mo.as_html(fig_r), mo.as_html(fig_rad_b)], justify="center")
    return


@app.cell(hide_code=True)
def _radial_caption(mo):
    mo.md(r"""
    The bars on the right show each spoke's share of the polygon's
    total area, for this player in this ordering. The split is not
    uniform. The top two or three spokes account for most of the
    polygon the reader perceives. A player with five average metrics
    and two strong ones reads as a player with two strong metrics and
    nothing else. This is not a bug a reader can consciously correct
    for; it is baked into the area encoding.
    """)
    return


@app.cell(hide_code=True)
def _rorschach_prose(mo):
    mo.md(r"""
    One more way to show this. Here is the same radar with every
    label removed. Nothing on the chart tells you what any of the
    spokes means.
    """)
    return


@app.cell
def _rorschach(by_id, mo, radar_labels, render_radar, roster):
    ror_saul = by_id[roster["saul"]]
    fig_ror = render_radar(radar_labels, ror_saul["pcts_8"], figsize=(3.4, 3.4), show_labels=False)
    mo.as_html(fig_ror)
    return


@app.cell(hide_code=True)
def _rorschach_caption(mo):
    mo.md(r"""
    You can still read it. You can see that it is pointy in one
    direction and flat in another, and you will, probably against
    your will, assign meaning to the pointiness. This is what the
    reader is actually looking at when they look at a labelled
    radar: the shape is the foreground, the labels are a caption.
    Shuffle the labels, relabel the spokes, or strip the labels off
    entirely — the shape persists, and the reader's shape-based
    inference persists with it.
    """)
    return


@app.cell(hide_code=True)
def _subsec_14_cyclicity(mo):
    mo.md(r"""
    ### The closed polygon implies a relationship that does not exist

    A filled radar closes the last spoke back to the first. That closing
    segment connects two metrics that have no more relationship to each
    other than any other pair — "tackles" and "shots on target" are not
    neighbours in any real taxonomy — yet the polygon draws them as
    adjacent vertices. The reader sees a continuous boundary and infers
    continuity where there is none. Naomi Robbins makes the same point
    about Likert scales on radars: the closure *"implies that the scale
    is circular — that the Agree and Strongly Disagree categories are
    close to each other"*, which is false. In football the same illusion
    applies to every pair of metrics that happen to bookend the designer's
    chosen ordering.
    """)
    return


@app.cell
def _cyclicity_fig(by_id, mo, np, plt, radar_labels, roster):
    cycl_saul = by_id[roster["saul"]]
    cycl_pcts = np.asarray(cycl_saul["pcts_8"], dtype=float)
    cycl_n = len(radar_labels)
    cycl_angles = np.linspace(0, 2 * np.pi, cycl_n, endpoint=False)

    cycl_fig = plt.figure(figsize=(7.8, 3.8), dpi=120, facecolor="white")

    # Left: radar with closing segment highlighted
    cycl_ax_l = cycl_fig.add_subplot(1, 2, 1, projection="polar")
    cycl_ax_l.set_theta_offset(np.pi / 2)
    cycl_ax_l.set_theta_direction(-1)
    cycl_ca = np.append(cycl_angles, cycl_angles[0])
    cycl_cv = np.append(cycl_pcts, cycl_pcts[0])
    cycl_ax_l.plot(cycl_ca, cycl_cv, color="#C8C8C8", linewidth=1.0)
    cycl_ax_l.fill(cycl_ca, cycl_cv, color="#E8E8E8", alpha=0.55)
    # Highlight the closing segment (last spoke back to first)
    cycl_ax_l.plot(
        [cycl_angles[-1], cycl_angles[0]],
        [cycl_pcts[-1], cycl_pcts[0]],
        color="#C0392B",
        linewidth=2.5,
        solid_capstyle="round",
        zorder=4,
    )
    cycl_ax_l.scatter(
        [cycl_angles[-1], cycl_angles[0]],
        [cycl_pcts[-1], cycl_pcts[0]],
        s=55,
        color="#C0392B",
        zorder=5,
    )
    # Label first and last
    cycl_labels_styled = [""] * cycl_n
    cycl_labels_styled[0] = radar_labels[0]
    cycl_labels_styled[-1] = radar_labels[-1]
    cycl_ax_l.set_xticks(cycl_angles)
    cycl_ax_l.set_xticklabels(cycl_labels_styled, fontsize=9, color="#1B3E6F")
    cycl_ax_l.set_ylim(0, 100)
    cycl_ax_l.set_yticklabels([])
    cycl_ax_l.grid(color="#E8E8E8", linewidth=0.4)
    cycl_ax_l.spines["polar"].set_color("#D0D0D0")
    cycl_ax_l.set_title("The closing segment is not data", fontsize=10, pad=10)

    # Right: bar chart showing same metrics — first and last are just rows
    cycl_ax_r = cycl_fig.add_subplot(1, 2, 2)
    cycl_y = np.arange(len(radar_labels))[::-1]
    cycl_ax_r.barh(
        cycl_y,
        cycl_pcts,
        color=["#C0392B" if i in (0, cycl_n - 1) else "#888888" for i in range(cycl_n)],
        edgecolor="#1E1E1E",
        linewidth=0.4,
        height=0.5,
    )
    for cycl_yy, cycl_pp, _cycl_i in zip(cycl_y, cycl_pcts, range(cycl_n), strict=True):
        cycl_ax_r.text(cycl_pp + 2, cycl_yy, f"{cycl_pp:.0f}", va="center", fontsize=9)
    cycl_ax_r.set_yticks(cycl_y)
    cycl_ax_r.set_yticklabels(radar_labels, fontsize=9)
    cycl_ax_r.set_xlim(0, 108)
    cycl_ax_r.set_xticks([0, 25, 50, 75, 100])
    cycl_ax_r.set_xlabel("Percentile vs position", fontsize=8)
    for cycl_sp in ("top", "right"):
        cycl_ax_r.spines[cycl_sp].set_visible(False)
    cycl_ax_r.set_title("First and last are just two rows", fontsize=10, pad=10)

    cycl_fig.tight_layout()
    mo.as_html(cycl_fig)
    return


@app.cell(hide_code=True)
def _cyclicity_caption(mo):
    mo.md(r"""
    Left: the red segment connecting the last spoke to the first is a
    drawing instruction, not a relationship in the data. Right: on a bar
    chart the first and last metrics have the same spatial relationship
    as any other pair of rows — no false continuity, no closure artifact.
    """)
    return


@app.cell(hide_code=True)
def _subsec_15(mo):
    mo.md(r"""
    ### Non-adjacent comparisons are geometrically punishing

    The radar's third structural defect shows up even on a single
    player's chart: comparing any two metrics that don't sit next to
    each other is harder than it has any right to be. Cleveland and
    McGill's 1984 ranking of perceptual tasks puts *position along a
    common scale* at the top and *position along identical but
    non-aligned scales* one rung below it. Each spoke of a radar is a
    non-aligned scale rotated by a different angle, so every cross-spoke
    comparison costs the reader a mental rotation onto a shared frame —
    "a conscious arc of rotation," in Scott Logic's phrase. Hou et al.
    (2022) measured the cost: significantly slower comparison times for
    non-adjacent attributes in star glyphs.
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
    nonadj_ax_l.set_title("Same two metrics on a radar", fontsize=10, pad=10)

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
    nonadj_ax_r.set_title("Same two metrics on a common axis", fontsize=10, pad=10)

    nonadj_fig.tight_layout()
    mo.as_html(nonadj_fig)
    return


@app.cell(hide_code=True)
def _nonadj_caption(mo):
    mo.md(r"""
    Same player, same two percentiles, two encodings. On the right the
    question "is xG higher or lower than progressive passes?" is read
    straight off the axis — one shared scale, one direction, two bar
    endpoints. On the left the same question requires the reader to
    mentally rotate one spoke onto the other before any comparison can
    happen. The penalty scales with angular separation, so non-adjacent
    comparisons on a radar are hardest exactly where a reader most
    wants the answer: across the chart, between metrics the designer
    chose not to put next to each other.
    """)
    return


@app.cell(hide_code=True)
def _steelman(mo):
    mo.md(r"""
    ### Where radars earn their keep, to be fair

    Even granting all of that — the arbitrary ordering, the area
    distortion, the non-adjacent comparison penalty — radars are not
    useless, and before I replace them I should name what works. Radars
    do make sense when there is some compelling logic for the radial
    arrangement of values — usually *temporal* (hours of the day,
    months of the year), *spatial* (compass directions, shot angles),
    or, occasionally, *intuitive groupings* whose adjacency carries
    real meaning. In those cases the polygon's shape is reading off
    a true structure in the data: the line from 3 o'clock to 4
    o'clock means something because 3 and 4 are actually next to each
    other. None of that is true of *xG, tackles, pass completion,
    aerials won*. The metrics are independent quantitative dimensions
    with no natural ordering; the radial arrangement is a designer's
    choice, not a property of the data.

    The other things radars have going for them are presentational.
    They are *compact* — a whole multi-metric profile in a small
    square, which is why they survive on analytics Twitter where real
    estate is tight. They are *recognisable* — a reader who has
    trained on radars associates the polygon shape with "player
    profile," and a distinctive polygon is memorable even if the
    distinction is partly artifact. And at the extremes radars are
    legible — a player at the 95th percentile on everything draws an
    unmistakably full polygon; a player at the 5th percentile draws a
    dot. The canonical defence is StatsBomb's
    *[Understand Football Radars (For Mugs and
    Muggles)](https://blogarchive.statsbomb.com/articles/soccer/understand-football-radars-for-mugs-and-muggles/)*,
     which argues the format is fine if you read it carefully. The
    problems I just demonstrated live in the middle 80% of cases,
    which is where most players actually are, and most of what a
    reader takes from a radar is the shape regardless of how
    carefully they meant to read.

    Knutson's own later writing contains a striking concession. When
    introducing center-back radars, he wrote: *"These were developed
    later, and to be perfectly honest, they are less valid overall than
    the other positional templates."* The format's creator is
    acknowledging that the radar works better for some positions than
    others — which is another way of saying the polygon shape is a poor
    summary of player identity when the metric set or reference
    population does not produce a visually legible star.
    """)
    return


@app.cell(hide_code=True)
def _act2_header(mo):
    mo.md(r"""
    ## What the visualisations that work have in common

    The useful exercise isn't to compile a tour of alternatives — it's
    to apply the structural critiques to each candidate and see which
    pass. If a display resists arbitrary ordering, area distortion, and
    the non-adjacent comparison penalty, the 2D space it occupies means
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
    ax_sv.set_title(f"Percentile strip — {sv_saul['name']}, 2015/16", fontsize=10, pad=8)
    fig_sv.tight_layout()
    mo.vstack(
        [
            mo.md(
                r"""
                The visual-perception literature has been unambiguous about this
                for forty years: *positions along a quantitative scale are much
                easier to compare when they are laid out linearly along a single
                vertical or horizontal axis.* Length on a shared baseline is the
                most accurate quantitative encoding humans have; angle, area, and
                radial position — the three encodings a radar relies on — sit
                near the bottom of the same ranking. The fix follows directly
                from the diagnosis.

                The dominant alternative in baseball analytics is the
                **percentile bar strip**, popularised by Baseball Savant. Each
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
    Run the radar's pathologies back through the bar strip and watch
    them fizzle. Permuting rows changes nothing perceptually
    consequential — each row's encoding is `(label, length)` and the
    perceived magnitude of one metric is independent of what sits above
    or below it, so the area-spread artifact that plagued the radar
    collapses to exactly zero. There is no polygon and therefore no
    area term that depends on which values are next to which, so
    adjacency stops mattering. The encoding is linear: a 90th-percentile
    bar is exactly twice as long as a 45th-percentile bar, not four
    times as visually weighty, with the colour gradient decorative and
    the quantitative information living in bar length. And every metric
    sits on the same shared percentile axis, so comparing the first row
    to the last is the same task as comparing two adjacent rows — read
    off the value, subtract. No mental rotation, no angular penalty.

    The bar strip isn't fancy. That's the feature. Its 2D space means
    something specific — one axis is metric identity, the other is
    percentile — and the reader cannot be visually misled by design
    choices the designer didn't mean to make.
    """)
    return


@app.cell(hide_code=True)
def _survey_prose(mo):
    mo.md(r"""
    The same logic explains why the *other* visualisations that succeed
    in cross-sport analytics also pass the structural tests.

    - **Dean Oliver's Four Factors** (basketball) collapse ~15 box-score
      stats into four roughly orthogonal dimensions — shooting,
      turnovers, rebounding, free throws — displayed as four bars per
      team. Four honest dimensions beat fifteen correlated spokes. Same
      invariance as the Savant strip.
    - **Kirk Goldsberry's shot charts** (basketball) — the 2D space *is*
      the court. Coordinates on the chart are coordinates on the floor;
      reordering doesn't apply, adjacency is physical, and area encodes
      shot density by choice rather than as a side effect of closing a
      polygon.
    - **Pass sonars and xT heatmaps** (football) — direction and
      distance are literal. Bin sizes are the designer's call, but the
      reader reads them as the physical quantities they represent.
    - **FBref scouting reports** (football) — tables of percentiles with
      a diverging colour background, grouped by category. Unglamorous,
      but reorder-, adjacency-, and encoding-invariant. No polygon, no
      artifact.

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
    preserve what radars genuinely do well — compactness, fast
    strength/weakness reading — while eliminating the geometric
    artifacts: area distortion, axis-order dependence, closure, and
    the non-adjacent comparison penalty.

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
def _groups_display(group_order, groups, metric_label_map, mo):
    g_lines = []
    for g_name in group_order:
        if g_name not in groups:
            continue
        g_labels = [metric_label_map.get(m, m) for m in groups[g_name]]
        g_lines.append(f"**{g_name.capitalize()}.** {', '.join(g_labels)}.")
    g_body = "\n\n".join(g_lines)
    g_md = (
        "### Reduce before you display\n\n"
        "Twenty-three per-90 metrics collapse into five dimensions after a "
        "Bayesian confirmatory factor analysis on a league-season. The "
        "groupings below aren't imposed — they fell out of the model. This "
        "is the first line of defence against the angular-ordering critique: the "
        "angular ordering of a radar is arbitrary because the metrics have "
        "no natural order; if you group them into factor-validated "
        "dimensions, the dimensions *do* have a natural interpretation, and "
        "the order within each dimension stops carrying the load.\n\n" + g_body
    )
    mo.md(g_md)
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
            "fpV / 90",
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
        pbm_messi, groups, group_order, metric_label_map, position_cohorts, lower_better=set()
    )
    mo.md(
        rf"""
        ### Panel B — grouped percentile ridges

        Panel B is the replacement for the polygon. Each row is a metric.
        The grey shape behind each row is the peer distribution — every
        outfield player at that position — with the focal player's value
        planted on the density as a coloured dot. Groups are labelled
        and each group's mean percentile sits on the right of the group
        header. Here is Messi, 2015/16:

        {mo.as_html(fig_pbm)}
        """
    )
    return


@app.cell(hide_code=True)
def _panel_b_three_tests(mo):
    mo.md(r"""
    Panel B inherits the bar strip's invariance — no polygon, no
    adjacency, linear encoding, every comparison reducible to vertical
    eye movement on a shared axis — and adds something the strip does
    not have: each row is a *distribution*, not a single bar. The
    width and shape of the ridge encode whether a 90th-percentile gap
    is a genuinely extreme value (long-tailed distribution) or a
    nominal one (tight distribution with a small absolute gap). A
    radar compresses that information out by encoding only the rank.
    """)
    return


@app.cell
def _panel_a_messi(by_id, mo, render_panel_a_inline, roster, season_label):
    pam_messi = by_id[roster["messi"]]
    fig_pam = render_panel_a_inline(pam_messi, season_label)
    mo.md(
        rf"""
        ### Panel A — composite with additive decomposition

        fpV/90 is a custom composite built from the five factor groups
        in Panel B, with each group's contribution broken out as an
        additive bar. It is not VAEP or goals added — those require
        event-level data not available in the StatsBomb Open Data set —
        but a position-adjusted value index derived from the same
        per-90 metrics that feed the ridges. The reader sees the
        headline number and, immediately, which parts of the player's
        game produced it. This is the bar-chart discipline from the
        survey above applied to a composite metric: no area, no
        adjacency, linear encoding.

        {mo.as_html(fig_pam)}
        """
    )
    return


@app.cell(hide_code=True)
def _picker_prose(mo):
    mo.md(r"""
    ### Try it

    Pick any player from the dropdown. The two panels re-render on
    selection. Default filter is 900+ minutes played — the outfield
    regulars.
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
    The radar's appeal was always that it looked like it answered the
    scout's question — *what kind of player is this?* — at a glance.
    The card answers it for real. A reader can sweep down the rows,
    see where the dot sits in each peer density, and walk away with a
    profile rather than a silhouette. The shape they remember is the
    shape of the player's skills against his peers, not an artifact of
    which axis the designer chose to put next to which.

    There is a quieter benefit, too. The radar is a chart that has to
    be *learned*: you have to know which spoke is which, that the area
    is meaningless, that the closure is decorative, that adjacency is
    an arbitrary choice the designer made. The people who read radars
    fluently are the ones who have spent years staring at them and
    have internalised which distortions to ignore. For everyone else
    — newcomers to football analytics, analysts coming over from
    baseball or basketball, decision-makers without a viz background
    — the radar is a barrier dressed up as a summary. The card uses
    primitives a reader already trusts: a position on a number line, a
    dot inside a distribution, a coloured bar that adds up to a total.
    Nothing about reading it requires prior immersion in the genre.

    None of this means the card is *the* answer. It is *an* answer —
    my take, assembled from ideas other people landed on first.
    Baseball Savant's percentile strip taught me that a row of dots
    against peer ranges is enough; Dean Oliver's Four Factors taught
    me that aggressive dimension reduction beats spoke-counting; the
    StatsBomb radars themselves taught me, by counter-example, exactly
    which structural choices to avoid. Someone else, faced with the
    same critique, would build something different — small multiples
    of shot maps, slope graphs of season-over-season change, a
    text-first dossier with sparklines, a bump chart of league rank.
    The point of this post is the diagnosis, not the prescription. If
    you take away nothing else, take away that the radar fails on
    perceptual fundamentals, and that anything you replace it with
    should respect those fundamentals — whatever shape it ends up
    taking.

    The code is at
    [`github.com/fonnesbeck/radar-plots-must-die`](https://github.com/fonnesbeck/radar-plots-must-die).
    """)
    return


if __name__ == "__main__":
    app.run()
