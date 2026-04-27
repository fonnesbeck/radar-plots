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

    The radar plot is
    the dominant way soccer analytics summarizes a player across a set
    of key skill metrics. StatsBomb, The Athletic, FBref, and most analytics
    accounts on social media use them. They look analytical. They
    compress a lot of numbers into one distinctive shape. But they are also,
    on reflection, a remarkably poor way to read a player: the polygon
    the reader perceives is driven more by arbitrary choices
    the designer made as it is by the underlying numbers. The objections to the
    use of radar plots are not new, but I want to pull together
    these issues in one place, survey what the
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

    The root of the problem is that radars use *lines* to represent
    *categorical* data. The line segments connecting one metric's value
    to the next imply a relationship between those metrics — a slope, an
    interpolation, a path the eye can travel — but no such relationship
    exists. *xG* and *tackles* are not points on a continuum; the segment
    between them is graphical fiction. Everything that goes wrong with
    radars follows from those fictional segments. They are what makes the
    ordering matter, what closes the polygon, and what gives the polygon
    the area the reader ends up reading. The next three sections each
    take one consequence in turn.
    """)
    return


@app.cell(hide_code=True)
def _subsec_11(mo):
    mo.md(r"""
    ### The angular ordering is arbitrary

    Football's per-90 metrics are categorical. There is no intrinsic
    order to *xG, tackles, pass completion, aerials won* — you pick one,
    publish it, and the reader internalises whatever meaning the shape
    suggests. Any ordering is defensible; many orderings get published
    across different outlets. The grid below shows the same player's
    eight percentiles rendered under nine different orderings. The
    percentile values are identical in every tile — only the angular
    assignment changes.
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


@app.cell(hide_code=True)
def _hist_prose(mo):
    mo.md(r"""
    The grid contains nine orderings out of a possible 8! = 40,320. The
    histogram below shows the distribution of polygon areas across
    every one of those orderings — every radar a designer could have
    drawn of this player, every reading a reader could have taken from
    the shape.
    """)
    return


@app.cell
def _hist_stat(mo):
    mo.md(r"""
    The smallest polygon this player can produce has area that is almost 3 times smaller than the largest. A reader looking at the largest polygon would
    conclude they were looking at a different player than a reader
    looking at the smallest. They are not. The thing a reader thinks
    they are seeing — the player's "shape" — is not a property of the
    player. It is a parameter set by the designer.
    """)
    return


@app.cell(hide_code=True)
def _subsec_12(mo):
    mo.md(r"""
    ### Adjacency is the mechanism

    It is not quite correct to say "the ordering" matters, since
    rotating all axes by the same amount is a no-op. The thing that
    matters is *which values are next to which other values* — the
    adjacencies. The polygon area for a sequence of radii at equal
    angular steps has a closed form:

    $$A = \tfrac{1}{2} \sin\!\left(\tfrac{2\pi}{n}\right) \sum_i r_i \, r_{i+1}.$$

    Every term is a product of adjacent values. A designer who places
    two large percentiles next to each other is choosing to produce a
    larger polygon than a designer who spaces them apart. Below, the
    min-area and max-area orderings of this player's real numbers —
    endpoints of the histogram above.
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
            f"{rad_sh:.0f}%  (rad_p{rad_raw_p:.0f})",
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
def _steelman(mo):
    mo.md(r"""
    ### Where radars earn their keep, to be fair

    Before I replace them, I should name what works. Radars do make sense
    when there is some compelling logic for the radial arrangement of
    values — usually *temporal* (hours of the day, months of the year),
    *spatial* (compass directions, shot angles), or, occasionally,
    *intuitive groupings* whose adjacency carries real meaning. In those
    cases the polygon's shape is reading off a true structure in the
    data: the line from 3 o'clock to 4 o'clock means something because
    3 and 4 are actually next to each other. None of that is true of
    *xG, tackles, pass completion, aerials won*. The metrics are
    categorical and unordered; the radial arrangement is a designer's
    choice, not a property of the data.

    The other things radars have going for them are presentational.
    They are *compact* — a whole multi-metric profile in a small square,
    which is why they survive on analytics Twitter where real estate is
    tight. They are *recognisable* — a reader who has trained on radars
    associates the polygon shape with "player profile," and a
    distinctive polygon is memorable even if the distinction is partly
    artifact. And at the extremes radars are legible — a player at the
    95th percentile on everything draws an unmistakably full polygon; a
    player at the 5th percentile draws a dot. The canonical defence is
    StatsBomb's
    *[Understand Football Radars (For Mugs and
    Muggles)](https://blogarchive.statsbomb.com/articles/soccer/understand-football-radars-for-mugs-and-muggles/)*,
    which argues the format is fine if you read it carefully. The
    problems I just demonstrated live in the middle 80% of cases, which
    is where most players actually are, and most of what a reader takes
    from a radar is the shape regardless of how carefully they meant to
    read.
    """)
    return


@app.cell(hide_code=True)
def _act2_header(mo):
    mo.md(r"""
    ## What the visualisations that work have in common

    Football analytics is young. Baseball has been doing this for
    forty years, basketball for twenty. Both converged on patterns
    that football analytics has largely ignored. The useful
    exercise isn't to compile a tour of alternatives — it's to apply
    the three critiques to each candidate and see
    which pass. If a display resists all three critiques, the 2D
    space it occupies means something.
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
    Apply the three critiques.

    - **Reordering.** Permuting rows of this strip does nothing
      perceptually consequential. Each row's encoding is `(label,
      length)`; the perceived magnitude of each metric is
      independent of what sits above or below it. The 3.5× area
      spread that plagued the radar collapses to exactly zero.
    - **Adjacency.** There is no polygon, so there is no area term
      that depends on which values are next to which.
    - **Radial exaggeration.** The encoding is linear. A
      90th-percentile bar is exactly twice as long as a
      45th-percentile bar, not four times as visually weighty. The
      colour gradient is decorative; the quantitative information
      lives in bar length, which is linear in percentile.

    The bar strip isn't fancy. That's the feature. Its 2D space
    means something specific — one axis is metric identity, the
    other is percentile — and the reader cannot be visually misled
    by design choices the designer didn't mean to make.
    """)
    return


@app.cell(hide_code=True)
def _survey_prose(mo):
    mo.md(r"""
    The same logic explains why the *other* visualisations that
    have survived in cross-sport analytics also survive the three
    tests.

    - **Dean Oliver's Four Factors** (basketball) collapse ~15
      box-score stats into four roughly orthogonal dimensions —
      shooting, turnovers, rebounding, free throws — displayed as
      four bars per team. Four honest dimensions beat fifteen
      correlated spokes. Same invariance as the Savant strip.
    - **Kirk Goldsberry's shot charts** (basketball) — the 2D
      space *is* the court. Coordinates on the chart are
      coordinates on the floor; reordering doesn't apply,
      adjacency is physical, and area encodes shot density by
      choice rather than as a side effect of closing a polygon.
    - **Pass sonars and xT heatmaps** (football) — direction and
      distance are literal. Bin sizes are the designer's call,
      but the reader reads them as the physical quantities they
      represent.
    - **FBref scouting reports** (football) — tables of
      percentiles with a diverging colour background, grouped by
      category. Unglamorous, but reorder-, adjacency-, and
      encoding-invariant. No polygon, no artifact.

    The principle falls out of the table: **if you use a 2D
    space, the axes must mean something real.** Field coordinates
    work. Statistically learned factor groups work. Literal
    physical quantities work. Arbitrary angular assignments
    connected into a polygon do not.
    """)
    return


@app.cell(hide_code=True)
def _act3_header(mo):
    mo.md(r"""
    ## The replacement: a football player card

    The card has two panels. Panel B is the core display: grouped
    percentile ridges, with the peer distribution shown behind each
    metric. Panel A is a headline scalar composite (fpV/90) with
    additive decomposition. The card is built so it passes the
    three critiques — that is the design requirement that drove
    every choice.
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
        n_rows = len(all_metrics) + len(ordered)  # one row per metric + one header per group
        height = max(0.32 * n_rows + 0.6, 5.5)

        fig = plt.figure(figsize=(6.0, height), dpi=110, facecolor="white")
        gs = fig.add_gridspec(n_rows, 1, hspace=0.25, left=0.30, right=0.86, top=0.96, bottom=0.04)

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
                0.5,
                g.capitalize().replace("_", " "),
                fontsize=10,
                fontweight="bold",
                va="center",
            )
            ax_g.text(
                1.0,
                0.5,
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
                    ax_m.plot([fv, fv], [0, fd], color=color, linewidth=1.2)
                    ax_m.scatter(
                        [fv], [fd], s=42, color=color, edgecolor="#1E1E1E", linewidths=0.6, zorder=3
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
    """Inline Panel A: composite headline + additive decomposition."""

    def render_panel_a_inline(focal, season_label):
        comps = [
            ("Finishing", focal.get("fp_finishing", 0.0), "#0072B2"),
            ("Creation", focal.get("fp_creation", 0.0), "#E69F00"),
            ("Progression", focal.get("fp_progression", 0.0), "#009E73"),
            ("Defending", focal.get("fp_defending", 0.0), "#CC79A7"),
        ]
        v = focal.get("fp_value_p90", 0.0)
        fig = plt.figure(figsize=(7.5, 2.6), dpi=110, facecolor="white")
        gs = fig.add_gridspec(6, 1, hspace=0.35, left=0.04, right=0.97, top=0.92, bottom=0.06)

        ax_h = fig.add_subplot(gs[0:2, 0])
        ax_h.axis("off")
        ax_h.text(0.0, 0.7, focal["name"].upper(), fontsize=15, fontweight="bold")
        ax_h.text(
            1.0,
            0.7,
            f"{focal['position']}  ·  {focal['team']}  ·  {focal['minutes']:.0f} min  ·  {season_label}",
            fontsize=8.5,
            ha="right",
            color="#6C6C6C",
        )
        ax_h.text(0.0, 0.15, "fpV / 90", fontsize=8.5, color="#6C6C6C")
        ax_h.text(
            0.16, 0.10, f"{v:+.3f}", fontsize=22, fontweight="bold", family="DejaVu Sans Mono"
        )

        # Decomposition rows
        max_abs = max(abs(c[1]) for c in comps) or 1.0
        for j, (name, val, color) in enumerate(comps):
            ax_b = fig.add_subplot(gs[2 + j, 0])
            ax_b.set_xlim(-1.0, 1.0)
            ax_b.set_ylim(-0.5, 0.5)
            ax_b.axhline(0, color="#E0E0E0", linewidth=0.5)
            width = val / max_abs
            ax_b.barh(0, width, height=0.6, color=color, alpha=0.9, edgecolor="none", left=0)
            ax_b.text(-0.95, 0, name, va="center", fontsize=8.5)
            ax_b.text(
                0.95,
                0,
                f"{val:+.3f}",
                va="center",
                ha="right",
                fontsize=8.5,
                family="DejaVu Sans Mono",
            )
            ax_b.set_xticks([])
            ax_b.set_yticks([])
            for sp in ax_b.spines.values():
                sp.set_visible(False)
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
    Apply the three critiques.

    - **Reordering.** The metrics-within-group order is set by the
      grouping file, not redrawn per-player. Moving a metric
      between groups would require retraining the factor model;
      reordering within a group changes nothing perceptually
      consequential because there is no area.
    - **Adjacency.** No polygon. Adjacency has no quantitative
      consequence, and the reader reads rows independently.
    - **Radial exaggeration.** Linear encoding throughout. The
      focal-player dot sits at its raw per-90 value on the peer
      density; horizontal position is linear in the value.

    The panel also answers a question the radar cannot: *where
    does this player sit in the distribution of peers?* The width
    and shape of the ridge encode whether a 90th-percentile gap is
    a genuinely extreme value (long-tailed distribution) or a
    nominal one (tight distribution with a small absolute gap). A
    radar compresses that information out by encoding only the
    rank.
    """)
    return


@app.cell
def _panel_a_messi(by_id, mo, render_panel_a_inline, roster, season_label):
    pam_messi = by_id[roster["messi"]]
    fig_pam = render_panel_a_inline(pam_messi, season_label)
    mo.md(
        rf"""
        ### Panel A — composite with additive decomposition

        A composite should decompose. fpV/90 is a scalar value built
        from the factor groups in Panel B, with each group's
        contribution broken out as an additive bar. The reader sees
        the headline number and, immediately, which parts of the
        player's game produced it. This is the bar-chart discipline
        from the survey above applied to a composite metric: no area, no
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
    ## What this card does not yet do

    Two honest limits. First, no spatial panel — no action heatmap,
    no pass sonar, no shot map. The whitepaper that motivates this
    project names "where on the field does this player operate" as
    a question the card should eventually answer. It does not
    today. Second, the percentiles are computed within position and
    within season. A 90th-percentile centre-back in La Liga 2015/16
    is not comparable to a 90th-percentile centre-back in the
    Premier League 2023/24; the cohort is the cohort.
    Cross-league comparison is a separate problem and out of scope.

    The code is at
    [`github.com/fonnesbeck/radar-plots-must-die`](https://github.com/fonnesbeck/radar-plots-must-die).
    """)
    return


if __name__ == "__main__":
    app.run()
