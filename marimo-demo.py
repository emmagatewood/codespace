import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import altair as alt
    import pandas as pd
    import umap
    from datasets import load_dataset

    return alt, load_dataset, pd, umap


@app.cell
def _(load_dataset, pd):
    # Embeddings (CLIP) and the matching test images
    emb = pd.read_csv(
        "https://raw.githubusercontent.com/UNC-BIOS-512/jupyterlite/main/data/bloodmnist-emb.csv.gz"
    )
    images = load_dataset("danjacobellis/bloodmnist_224", split="test")
    cell_types = [
        "basophil",
        "eosinophil",
        "erythroblast",
        "immature granulocyte",
        "lymphocyte",
        "monocyte",
        "neutrophil",
        "platelet",
    ]
    assert len(emb) == len(images)
    assert emb["label"].tolist() == [x[0] for x in images["label"]]
    return cell_types, emb, images


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Steps

    1. Make a UPMAP of the embeddings
    2. Select points in the UMAP and visualize the images
    """)
    return


@app.cell
def _(cell_types, emb, pd, umap):
    emb_cols = [c for c in emb.columns if c.startswith("dim_")]

    embedding = umap.UMAP(
        n_neighbors=15, min_dist=0.1, random_state=0
    ).fit_transform(emb[emb_cols])

    umap_df = pd.DataFrame(embedding, columns=["umap_1", "umap_2"])
    umap_df["cell_type"] = emb["label"].map(dict(enumerate(cell_types)))
    umap_df["idx"] = range(len(umap_df))

    return (umap_df,)


@app.cell
def _(alt, mo, umap_df):
    umap_chart = mo.ui.altair_chart(
        (
            alt.Chart(umap_df)
            .mark_circle(size=15, opacity=0.6)
            .encode(
                x=alt.X("umap_1", title="UMAP 1"),
                y=alt.Y("umap_2", title="UMAP 2"),
                color=alt.Color("cell_type", title="Cell type"),
                tooltip=["cell_type"],
            )
            .properties(
                width=520,
                height=420,
                title="Brush a rectangle to select cells",
            )
        ),
        chart_selection="interval",
    )
    umap_chart

    return (umap_chart,)


@app.cell(hide_code=True)
def _(images, mo, umap_chart):
    selected = umap_chart.value

    if len(selected) == 0:
        cell_gallery = mo.md(
            "*Brush a rectangle in the UMAP above to see the selected cell images.*"
        )
    else:
        total = len(selected)
        shown = selected if total <= 40 else selected.sample(40, random_state=0)
        tiles = [
            mo.vstack(
                [
                    mo.image(
                        images[int(row.idx)]["image"],
                        width=72,
                        height=72,
                        rounded=True,
                    ),
                    mo.md(
                        "<div style='font-size:10px;width:72px;text-align:center'>"
                        f"{row.cell_type}</div>"
                    ),
                ],
                gap=0.1,
            )
            for row in shown.itertuples()
        ]
        cell_gallery = mo.vstack(
            [
                mo.md(f"**{total}** cells selected — showing {len(shown)}"),
                mo.hstack(tiles, wrap=True, justify="start", gap=0.4),
            ]
        )
    cell_gallery

    return


if __name__ == "__main__":
    app.run()
