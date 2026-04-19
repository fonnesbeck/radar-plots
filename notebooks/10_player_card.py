"""Football Player Card — interactive replacement for the radar plot.

Runtime-only imports (no statsbombpy, socceraction, factor_analyzer, or fpcard.bake)
so this notebook can be exported via `marimo export html-wasm`.
"""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _imports():
    import marimo as mo
    import polars as pl

    from fpcard.render.card import load_card_data
    from fpcard.render.panel_a import render_panel_a
    from fpcard.render.panel_b import render_panel_b
    from fpcard.render.theme import configure_matplotlib

    configure_matplotlib()
    return (
        mo,
        pl,
        load_card_data,
        render_panel_a,
        render_panel_b,
    )


@app.cell
def _load(load_card_data):
    data = load_card_data()
    return (data,)


@app.cell
def _player_selector(mo, data, pl):
    # Only show players above a visible minutes threshold.
    eligible = (
        data.season.filter(pl.col("minutes") >= 900)
        .sort("minutes", descending=True)
        .select(["player_id", "player_name", "team", "position", "minutes"])
    )
    labels = [
        f"{r['player_name']}  ·  {r['team']}  ·  {r['position']}  ({r['minutes']:.0f} min)"
        for r in eligible.iter_rows(named=True)
    ]
    id_by_label = dict(zip(labels, eligible["player_id"].to_list(), strict=True))

    default_label = next(
        (label for label in labels if "Messi" in label),
        labels[0] if labels else "",
    )
    player_dropdown = mo.ui.dropdown(
        options=labels, value=default_label, label="Player", searchable=True, full_width=True
    )
    return eligible, id_by_label, player_dropdown


@app.cell
def _header(mo, player_dropdown):
    mo.md(
        f"""
        # Football Player Card

        A fit-for-purpose replacement for the radar plot. Two panels: headline
        composite value with additive decomposition (A); grouped percentile ridges
        with the peer distribution shown behind each metric (B). Outfield players only.

        {player_dropdown}
        """
    )
    return


@app.cell
def _focal(id_by_label, player_dropdown):
    focal_id = id_by_label[player_dropdown.value]
    return (focal_id,)


@app.cell
def _panel_a(render_panel_a, data, focal_id, mo):
    fig_a = render_panel_a(focal_id, data.value, season_label=data.season_label)
    mo.as_html(fig_a)
    return (fig_a,)


@app.cell
def _panel_b(render_panel_b, data, focal_id, mo):
    fig_b = render_panel_b(focal_id, data.season)
    mo.as_html(fig_b)
    return (fig_b,)


if __name__ == "__main__":
    app.run()
