
from pathlib import Path
import io
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

MM_TO_IN = 1.0 / 25.4
DPI_PNG = 600

COL_TEXT = "#1F2937"
COL_AXIS = "#526474"
COL_GRID = "#E3E8EE"
COL_PAIR = "#A9B6C3"
COL_BLUE = "#2364A2"
COL_ORANGE = "#BA4A16"
COL_TEAL = "#087D72"
COL_SHADE = "#EEF3F8"

MINUS = "\u2212"
ENDASH = "\u2013"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.unicode_minus": True,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.color": COL_TEXT,
    "axes.labelcolor": COL_TEXT,
    "axes.edgecolor": COL_AXIS,
    "axes.linewidth": 0.8,
    "xtick.color": COL_AXIS,
    "ytick.color": COL_AXIS,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.minor.width": 0.55,
    "ytick.minor.width": 0.55,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.edgecolor": "none",
})

def fmt_num(val, decimals=2, signed=False):
    if signed:
        s = f"{val:+.{decimals}f}"
    else:
        s = f"{val:.{decimals}f}"
    return s.replace("-", MINUS)

def style_axes(ax, grid_axis=None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COL_AXIS)
    ax.spines["bottom"].set_color(COL_AXIS)
    ax.tick_params(axis="both", which="major", colors=COL_AXIS, labelcolor=COL_TEXT, pad=3)
    ax.tick_params(axis="both", which="minor", colors=COL_AXIS)
    if grid_axis in ("x", "y"):
        ax.grid(axis=grid_axis, which="major", color=COL_GRID, linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)

def add_panel_title(ax, letter, title, y_pad_pt=7.0, x_mm=None):
    fig = ax.figure
    pos = ax.get_position()
    fig_w_mm = fig.get_figwidth() / MM_TO_IN
    fig_h_mm = fig.get_figheight() / MM_TO_IN
    y_fig = pos.y1 + (y_pad_pt / 72.0) / fig.get_figheight()
    x_fig = pos.x0 if x_mm is None else (x_mm / fig_w_mm)
    fig.text(
        x_fig, y_fig, f"({letter})",
        ha="left", va="bottom",
        fontsize=10.0, fontweight="bold", color=COL_TEXT,
    )
    fig.text(
        x_fig + 6.5 / fig_w_mm, y_fig + 0.15 / fig_h_mm, title,
        ha="left", va="bottom",
        fontsize=9.0, fontweight="medium", color=COL_TEXT,
    )

def load_data(brief_path: Path):
    text = brief_path.read_text(encoding="utf-8")
    blocks = re.findall(r"^### (F\w+)\n\n```csv\n(.*?)\n```", text, re.M | re.S)
    T = {name: pd.read_csv(io.StringIO(body), float_precision="round_trip")
         for name, body in blocks}

    sizes = {"F1a": 2, "F1b": 4, "F1c": 4, "F2": 9, "F3a_nodes": 4, "F3a_edges": 4,
             "F3b": 5, "F3b_seeds": 8, "F4a": 10, "F4b_seeds": 8,
             "F4b": 3, "FC1a": 15, "FC1b": 6}
    assert len(blocks) == len(sizes), f"Expected {len(sizes)} blocks, got {len(blocks)}"
    assert {k: len(v) for k, v in T.items()} == sizes
    for df in T.values():
        assert not df.isna().any().any()
        if "lo" in df:
            assert df.estimate.between(df.lo, df.hi).all()
    np.testing.assert_allclose(T["F2"].dy - T["F2"].dx, T["F2"].estimate, atol=1e-10)
    np.testing.assert_allclose(T["F1a"].D_S3 - T["F1a"].D_S0, T["F1a"].estimate, atol=1e-10)
    node = T["F3a_nodes"].set_index("op").D
    for edge in T["F3a_edges"].itertuples():
        assert np.isclose(node[edge.end] - node[edge.start], edge.estimate)
    for row in T["F3b"].itertuples():
        assert np.isclose(T["F3b_seeds"][row.op].mean(), row.estimate)
    np.testing.assert_allclose(T["F4a"][["E7001", "E7002"]].mean(axis=1), T["F4a"].E)
    pairs = T["F4b_seeds"]
    np.testing.assert_allclose(pairs.E_default - pairs.E_reduced, pairs.K)
    assert (pairs.K > 0).all()
    for row in T["F4b"].itertuples():
        assert np.isclose(pairs[row.contrast].mean(), row.estimate)
    assert (T["FC1b"].query("window == '410-500'").lo < 0).all()
    return T

def save_fig_all(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.svg", format="svg")
    fig.savefig(out_dir / f"{stem}.pdf", format="pdf")
    fig.savefig(out_dir / f"{stem}.png", format="png", dpi=DPI_PNG)
    plt.close(fig)

def make_fig01(T, out_dir: Path):
    W, H = 178.0, 119.0
    fig = plt.figure(figsize=(W * MM_TO_IN, H * MM_TO_IN))

    def axes(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    def title(x, y, letter, name):
        fig.text(x / W, y / H, f"({letter})", va="center", size=10, weight="bold", color=COL_TEXT)
        fig.text((x + 6.6) / W, y / H, name, va="center", size=9, weight="medium", color=COL_TEXT)

    def legend(ax, handles, x, y):
        ax.legend(
            handles=handles, bbox_to_anchor=(x / W, y / H),
            bbox_transform=fig.transFigure, loc="center",
            borderaxespad=0, frameon=False, ncol=2, fontsize=8,
            handletextpad=0.45, columnspacing=1.5, handlelength=2.1
        )

    a = axes(25, 77, 149, 31)
    title(3, 114, "a", "Optimizer and accuracy gap")
    style_axes(a, "x")
    a.set(
        xlim=(-10, 0.5), xticks=np.arange(-10, 1, 2), ylim=(-0.53, 1.53),
        yticks=[1, 0], yticklabels=["SmallCNN", "ResNet-8-GN"],
        xlabel=f"Median {MINUS} mean accuracy (pp)"
    )
    a.tick_params(axis="y", length=0, pad=5)
    a.axvline(0, color=COL_AXIS, lw=0.8, ls="--", zorder=1)

    handles = []
    for y, model in [(1, "SmallCNN"), (0, "ResNet-8-GN")]:
        r = T["F1a"].set_index("model").loc[model]
        a.plot([r.D_S0, r.D_S3], [y, y], color=COL_PAIR, lw=2.0, zorder=2, solid_capstyle="round")
        for x, c, face, name in [
            (r.D_S0, COL_AXIS, "white", "SGD"),
            (r.D_S3, COL_BLUE, COL_BLUE, "FedAdam"),
        ]:
            dot, = a.plot(x, y, "o", ms=5.3, mfc=face, mec=c, mew=1.25, label=name, zorder=4)
            if y == 1:
                handles.append(dot)
            a.text(x, y - 0.14, fmt_num(x), ha="center", va="top", color=c, size=8.0)
        a.text(
            (r.D_S0 + r.D_S3) / 2, y + 0.14,
            f"{fmt_num(r.estimate, 2, True)} [{fmt_num(r.lo, 2)}, {fmt_num(r.hi, 2)}]",
            ha="center", va="bottom", size=8.0, color=COL_TEXT
        )
    legend(a, handles, 143, 114)

    for left, key, name, field, specs, lim, ticks in [
        (16, "F1b", "Rate ranking for mean aggregation", "eta",
         [(0.00125, r"$\eta$ = 0.00125", COL_BLUE, "o"),
          (0.0025,  r"$\eta$ = 0.0025",  COL_BLUE, "s")],
         (55.5, 62.0), [56, 58, 60, 62]),
        (107, "F1c", "Aggregator ranking under mixing", "agg",
         [("umean", "Mean", COL_AXIS, "o"),
          ("cwmed", "Coordinate-wise median", COL_TEAL, "^")],
         (66.0, 70.5), [66, 67, 68, 69, 70]),
    ]:
        ax = axes(left, 13, 67, 37)
        title(left - 13, 61, key[-1], name)
        style_axes(ax, "y")
        ax.set(
            xlim=(-0.79, 1.79), xticks=[0, 1], xticklabels=["1", "1/64"],
            ylim=lim, yticks=ticks,
            xlabel=r"Head multiplier $\gamma$", ylabel="Test accuracy (%)"
        )
        means, handles = [], []
        for i, (val, label, col, mk) in enumerate(specs):
            d = T[key]
            s = d[d[field] == val].set_index("gamma").loc[[1.0, 1 / 64]]
            v = s.estimate.to_numpy()
            means.append(v)
            xx = np.array([0.0, 1.0]) + (0.036 if i else -0.036)
            handle, = ax.plot(
                xx, v, color=col, ls="-" if i else "--", lw=1.45,
                marker=mk, ms=5.0, mfc=col if i else "white", mec=col,
                mew=1.15, label=label, zorder=4
            )
            handles.append(handle)
            ax.errorbar(
                xx, v, yerr=np.array([v - s.lo.to_numpy(), s.hi.to_numpy() - v]),
                fmt="none", ecolor=col, elinewidth=1.0, capsize=2.0, zorder=3
            )
        legend(ax, handles, left + 30, 55)
        for j, sgn in [(0, -1), (1, 1)]:
            y0, y1 = means[0][j], means[1][j]
            x = j + 0.144 * sgn
            ax.plot([x - 0.032 * sgn, x, x, x - 0.032 * sgn], [y0, y0, y1, y1],
                    color=COL_AXIS, lw=0.8, zorder=2)
            ax.text(
                x + 0.035 * sgn, (y0 + y1) / 2, fmt_num(y1 - y0, 2, True) + " pp",
                ha="left" if j else "right", va="center", size=7.6, color=COL_TEXT
            )

    save_fig_all(fig, out_dir, "Fig01")

def make_fig02(T, out_dir: Path):
    w_mm, h_mm = 178.0, 92.0
    fig = plt.figure(figsize=(w_mm * MM_TO_IN, h_mm * MM_TO_IN))

    ax1 = fig.add_axes([28.0 / w_mm, 15.0 / h_mm, 38.5 / w_mm, 64.0 / h_mm])
    ax2 = fig.add_axes([111.0 / w_mm, 15.0 / h_mm, 64.0 / w_mm, 64.0 / h_mm])

    df2 = T["F2"]

    style_axes(ax1, grid_axis="x")
    ax1.axvline(0.0, color=COL_AXIS, linewidth=0.8, linestyle="--", zorder=1)

    op_labels = {
        "S1": "S1 · Momentum",
        "S3": "S3 · FedAdam",
        "G":  "G · Global",
        "L":  "L · Per-tensor",
        "C":  "C · Coordinate",
    }

    layout_rows = [
        ("HEADER", "SmallCNN", 10.15),
        ("SmallCNN", "S1", 9.15),
        ("SmallCNN", "S3", 8.15),
        ("SmallCNN", "G",  7.15),
        ("SmallCNN", "L",  6.15),
        ("SmallCNN", "C",  5.15),
        ("HEADER", "ResNet-8-GN", 3.90),
        ("ResNet-8-GN", "S1", 2.95),
        ("ResNet-8-GN", "S3", 1.95),
        ("ResNet-8-GN", "L",  0.95),
        ("ResNet-8-GN", "C", -0.05),
    ]

    ax1.text(1.78, 10.15, "Estimate [95% CI]", transform=ax1.get_yaxis_transform(),
             ha="right", va="center", fontsize=7.8, fontweight="medium", color=COL_AXIS)

    yticks, yticklabels = [], []
    for item in layout_rows:
        if item[0] == "HEADER":
            _, m_name, y = item
            col_hdr = COL_BLUE if m_name == "SmallCNN" else COL_ORANGE
            ax1.text(-0.66, y, m_name, transform=ax1.get_yaxis_transform(),
                     ha="left", va="center",
                     fontsize=8.2, fontweight="bold", color=col_hdr)
            continue

        model, op, y = item
        row = df2[(df2["model"] == model) & (df2["op"] == op)].iloc[0]
        est, lo, hi = row["estimate"], row["lo"], row["hi"]
        col = COL_BLUE if model == "SmallCNN" else COL_ORANGE
        mk = "o" if model == "SmallCNN" else "s"

        xerr = [[est - lo], [hi - est]]
        ax1.errorbar(
            est, y, xerr=xerr, fmt=mk, markersize=4.8,
            markerfacecolor=col, markeredgecolor=col,
            ecolor=col, elinewidth=1.1, capsize=2.0, capthick=1.0, zorder=4
        )
        yticks.append(y)
        yticklabels.append(op_labels[op])

        if model == "SmallCNN" and op == "G":
            txt = f"{fmt_num(est, 3, signed=True)} [{fmt_num(lo, 3)}, {fmt_num(hi, 3)}]"
        else:
            txt = f"{fmt_num(est, 2, signed=True)} [{fmt_num(lo, 2)}, {fmt_num(hi, 2)}]"
        ax1.text(1.78, y, txt,
                 transform=ax1.get_yaxis_transform(),
                 ha="right", va="center", fontsize=7.6, color=COL_TEXT)

    ax1.set_xlim(-5.5, 7.5)
    ax1.set_xticks([-4, -2, 0, 2, 4, 6])
    ax1.set_ylim(-0.75, 10.75)
    ax1.set_yticks(yticks)
    ax1.set_yticklabels(yticklabels, fontsize=8.0, color=COL_TEXT)
    ax1.tick_params(axis="y", length=0, pad=4)
    ax1.set_xlabel("Change in gap vs. SGD (pp)", fontsize=8.5, labelpad=4)
    add_panel_title(ax1, "a", f"Change in the median{ENDASH}mean gap", y_pad_pt=7.5, x_mm=2.5)

    style_axes(ax2, grid_axis=None)
    ax2.set_aspect("equal", adjustable="box")

    ax2.axhline(0.0, color="#CBD5E1", linewidth=0.7, zorder=1)
    ax2.axvline(0.0, color="#CBD5E1", linewidth=0.7, zorder=1)
    ax2.plot([-2.0, 15.0], [-2.0, 15.0], color=COL_AXIS, linestyle="--", linewidth=0.85, zorder=1)

    ax2.text(12.2, 11.35, "Equal gains", rotation=45, ha="center", va="center",
             fontsize=8.0, color=COL_AXIS, fontstyle="italic")
    ax2.text(0.4, 14.4, "Larger gain for median", ha="left", va="top", fontsize=7.8, color=COL_AXIS)
    ax2.text(14.6, 0.4, "Larger gain for mean", ha="right", va="bottom", fontsize=7.8, color=COL_AXIS)

    offsets = {
        ("SmallCNN", "G"):     ( 6.5, -5.0, "left",  "top"),
        ("SmallCNN", "L"):     (-6.0,  0.0, "right", "center"),
        ("SmallCNN", "C"):     (-5.5,  4.0, "right", "bottom"),
        ("SmallCNN", "S1"):    ( 5.5, -4.5, "left",  "top"),
        ("SmallCNN", "S3"):    (-5.5,  4.5, "right", "bottom"),
        ("ResNet-8-GN", "L"):  ( 6.0, -4.5, "left",  "top"),
        ("ResNet-8-GN", "C"):  ( 6.0,  3.0, "left",  "bottom"),
        ("ResNet-8-GN", "S1"): ( 6.0, -4.5, "left",  "top"),
        ("ResNet-8-GN", "S3"): ( 6.0,  3.5, "left",  "bottom"),
    }

    for r in df2.itertuples():
        col = COL_BLUE if r.model == "SmallCNN" else COL_ORANGE
        mk = "o" if r.model == "SmallCNN" else "s"
        ax2.plot(r.dx, r.dy, marker=mk, markersize=5.2,
                 markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.5, zorder=4)
        ox, oy, ha, va = offsets[(r.model, r.op)]
        ax2.annotate(
            r.op, xy=(r.dx, r.dy), xytext=(ox, oy), textcoords="offset points",
            ha=ha, va=va, fontsize=8.0, fontweight="medium", color=col, zorder=5
        )

    ax2.set_xlim(-2.0, 15.0)
    ax2.set_ylim(-2.0, 15.0)
    ax2.set_xticks([0, 3, 6, 9, 12, 15])
    ax2.set_yticks([0, 3, 6, 9, 12, 15])
    ax2.set_xlabel("Mean accuracy change vs. SGD (pp)", fontsize=8.5, labelpad=4)
    ax2.set_ylabel("Median accuracy change vs. SGD (pp)", fontsize=8.5, labelpad=4)

    handles_2 = [
        Line2D([0], [0], marker="o", ms=5.0, ls="none", mfc=COL_BLUE, mec=COL_BLUE, label="SmallCNN"),
        Line2D([0], [0], marker="s", ms=5.0, ls="none", mfc=COL_ORANGE, mec=COL_ORANGE, label="ResNet-8-GN"),
    ]
    ax2.legend(handles=handles_2, loc="upper left", frameon=False,
               bbox_to_anchor=(0.0, 0.90), handletextpad=0.35, labelspacing=0.35)
    add_panel_title(ax2, "b", "Accuracy changes for each aggregator", y_pad_pt=7.5, x_mm=100.0)

    save_fig_all(fig, out_dir, "Fig02")

def make_fig03(T, out_dir: Path):
    w_mm, h_mm = 178.0, 88.0
    fig = plt.figure(figsize=(w_mm * MM_TO_IN, h_mm * MM_TO_IN))

    ax1 = fig.add_axes([2.5 / w_mm, 13.0 / h_mm, 84.0 / w_mm, 65.0 / h_mm])
    ax2 = fig.add_axes([120.0 / w_mm, 13.0 / h_mm, 55.0 / w_mm, 65.0 / h_mm])

    ax1.set_xlim(0.0, 84.0)
    ax1.set_ylim(0.0, 65.0)
    ax1.axis("off")

    nodes = T["F3a_nodes"].set_index("op")["D"].to_dict()
    edges = {(r.start, r.end): r.estimate for r in T["F3a_edges"].itertuples()}

    box_w, box_h = 21.0, 15.0
    x_left, x_right = 24.0, 62.0
    y_top, y_bot = 37.0, 6.0

    ax1.text(x_left + box_w / 2, 57.8, "Per-tensor\nhead", ha="center", va="center",
             fontsize=8.0, fontweight="medium", color=COL_AXIS, linespacing=1.15)
    ax1.text(x_right + box_w / 2, 57.8, "Coordinate-wise\nhead", ha="center", va="center",
             fontsize=8.0, fontweight="medium", color=COL_AXIS, linespacing=1.15)

    ax1.text(22.2, y_top + box_h / 2, "Per-tensor\nbackbone", ha="right", va="center",
             fontsize=8.0, fontweight="medium", color=COL_AXIS, linespacing=1.15)
    ax1.text(22.2, y_bot + box_h / 2, "Coordinate-wise\nbackbone", ha="right", va="center",
             fontsize=8.0, fontweight="medium", color=COL_AXIS, linespacing=1.15)

    box_coords = {
        "L": (x_left, y_top),
        "H": (x_right, y_top),
        "R": (x_left, y_bot),
        "C": (x_right, y_bot),
    }

    for op, (bx, by) in box_coords.items():
        bg = "#F4F7FA" if op in ("H", "C") else "white"
        ec = COL_BLUE if op in ("H", "C") else "#94A3B8"
        rect = FancyBboxPatch(
            (bx, by), box_w, box_h,
            boxstyle="round,pad=0.0,rounding_size=1.8",
            facecolor=bg, edgecolor=ec, linewidth=0.95, zorder=2
        )
        ax1.add_patch(rect)
        ax1.text(bx + box_w / 2, by + box_h * 0.66, op,
                 ha="center", va="center", fontsize=9.5, fontweight="bold", color=COL_TEXT, zorder=3)
        ax1.text(bx + box_w / 2, by + box_h * 0.27,
                 f"$D$ = {fmt_num(nodes[op], 2)} pp",
                 ha="center", va="center", fontsize=7.8, color=COL_AXIS, zorder=3)

    for (s, e, yc) in [("L", "H", y_top + box_h / 2), ("R", "C", y_bot + box_h / 2)]:
        arr = FancyArrowPatch(
            (x_left + box_w + 1.0, yc), (x_right - 1.0, yc),
            arrowstyle="-|>,head_length=4.5,head_width=2.5",
            color=COL_BLUE, linewidth=1.6, zorder=4
        )
        ax1.add_patch(arr)
        ax1.text(0.5 * (x_left + box_w + x_right), yc + 2.3,
                 f"{fmt_num(edges[(s, e)], 2, signed=True)} pp",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=COL_BLUE)

    for (s, e, xc, ha, tx) in [
        ("L", "R", x_left + box_w / 2, "right", x_left + box_w / 2 - 2.2),
        ("H", "C", x_right + box_w / 2, "left", x_right + box_w / 2 + 2.2),
    ]:
        arr = FancyArrowPatch(
            (xc, y_top - 1.0), (xc, y_bot + box_h + 1.0),
            arrowstyle="-|>,head_length=4.0,head_width=2.2",
            color=COL_AXIS, linewidth=1.0, zorder=4
        )
        ax1.add_patch(arr)
        ax1.text(tx, 0.5 * (y_top + y_bot + box_h),
                 f"{fmt_num(edges[(s, e)], 2, signed=True)} pp",
                 ha=ha, va="center", fontsize=8.0, color=COL_AXIS)

    add_panel_title(ax1, "a", "Head and backbone interventions", y_pad_pt=6.5, x_mm=3.0)

    df3b = T["F3b"].set_index("op")
    df3s = T["F3b_seeds"].sort_values("seed")

    style_axes(ax2, grid_axis="x")
    ax2.axvline(0.0, color=COL_AXIS, linewidth=0.8, linestyle="--", zorder=1)

    rows_spec = [
        ("Hconv", "Conv + GN",        "1.93%",  False, "o", COL_AXIS, COL_AXIS),
        ("Hfc1",  "FC1",              "97.59%", False, "o", COL_AXIS, COL_AXIS),
        ("N",     "Norm matched (N)", "",       False, "s", "white",  COL_TEAL),
        ("H",     "Classifier (H)",   "0.48%",  True,  "D", COL_BLUE, COL_BLUE),
        ("C",     "Full model (C)",   "100%",   False, "o", COL_TEXT, COL_TEXT),
    ]
    ys = [4.0, 3.0, 2.0, 1.0, 0.0]

    dx_pt = 55.0 / 25.4 * 72.0 / 4.10
    dy_pt = 65.0 / 25.4 * 72.0 / 5.20
    min_sep_pt = 3.7
    y_mean_off = -0.11

    def stagger_y(x_vals, y_lo=0.11, y_hi=0.41, step=0.015):
        order = np.argsort(x_vals)
        y_out = np.zeros(len(x_vals), dtype=float)
        placed = []
        cands = np.arange(y_lo, y_hi + 1e-9, step)
        for idx in order:
            xv = x_vals[idx]
            chosen = None
            for yv in cands:
                if all(np.hypot((xv - px) * dx_pt, (yv - py) * dy_pt) >= min_sep_pt for px, py in placed):
                    chosen = yv
                    break
            if chosen is None:
                chosen = max(cands, key=lambda yv: min(np.hypot((xv - px) * dx_pt, (yv - py) * dy_pt) for px, py in placed))
            y_out[idx] = chosen
            placed.append((xv, chosen))
        return y_out

    for y, (op, name, share, bold_share, mk, mfc, col) in zip(ys, rows_spec):
        s_vals = df3s[op].values
        s_yoff = stagger_y(s_vals)
        ax2.scatter(s_vals, y + s_yoff, s=6.8, color=COL_PAIR, alpha=0.95,
                    edgecolors="none", zorder=2)

        row = df3b.loc[op]
        est, lo, hi = row["estimate"], row["lo"], row["hi"]
        xerr = [[est - lo], [hi - est]]
        ax2.errorbar(
            est, y + y_mean_off, xerr=xerr, fmt=mk, markersize=5.1,
            markerfacecolor=mfc, markeredgecolor=col, markeredgewidth=1.3,
            ecolor=col, elinewidth=1.15, capsize=2.2, capthick=1.05, zorder=4
        )

        if share:
            ax2.text(-0.04, y + 0.15, name, transform=ax2.get_yaxis_transform(),
                     ha="right", va="center", fontsize=8.0, color=COL_TEXT,
                     fontweight="semibold" if op == "H" else "normal")
            ax2.text(-0.04, y - 0.16, share, transform=ax2.get_yaxis_transform(),
                     ha="right", va="center", fontsize=8.0,
                     color=COL_BLUE if bold_share else COL_AXIS,
                     fontweight="bold" if bold_share else "normal")
        else:
            ax2.text(-0.04, y + 0.02, name, transform=ax2.get_yaxis_transform(),
                     ha="right", va="center", fontsize=8.0, color=COL_TEXT)

    ax2.set_xlim(-0.65, 3.45)
    ax2.set_xticks([-0.5, 0.0, 1.0, 2.0, 3.0])
    ax2.set_xticklabels([f"{MINUS}0.5", "0", "1", "2", "3"])
    ax2.set_ylim(-0.55, 4.65)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([])
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlabel("Change in gap vs. L (pp)", fontsize=8.5, labelpad=4)

    handles_3b = [
        Line2D([0], [0], marker="o", ms=3.4, ls="none", mfc=COL_PAIR, mec="none", label="Individual seeds"),
        Line2D([0], [0], marker="o", ms=4.8, ls="-", lw=1.1, color=COL_TEXT, mfc=COL_TEXT, label="Mean (95% CI)"),
        Line2D([], [], ls="none", marker="s", ms=4.8, mfc="white", mec=COL_TEAL, mew=1.2, label="Norm matched (N)"),
        Line2D([], [], ls="none", marker="D", ms=4.8, mfc=COL_BLUE, mec=COL_BLUE, label="Classifier (H)"),
    ]
    ax2.legend(handles=handles_3b, loc="upper right", frameon=False,
               handletextpad=0.35, labelspacing=0.3, borderaxespad=0.25)
    add_panel_title(ax2, "b", "Module effects relative to L", y_pad_pt=6.5, x_mm=93.5)

    save_fig_all(fig, out_dir, "Fig03")

def make_fig04(T, out_dir: Path):
    w_mm, h_mm = 178.0, 84.0
    fig = plt.figure(figsize=(w_mm * MM_TO_IN, h_mm * MM_TO_IN))

    ax1 = fig.add_axes([16.5 / w_mm, 17.5 / h_mm, 78.5 / w_mm, 56.0 / h_mm])
    ax2 = fig.add_axes([109.5 / w_mm, 17.5 / h_mm, 65.0 / w_mm, 56.0 / h_mm])

    ylim = (-0.45, 2.65)
    yticks = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]

    df4a = T["F4a"].copy()
    df4a["x"] = -np.log2(df4a["gamma"])
    df4a = df4a.sort_values("x")

    style_axes(ax1, grid_axis="y")
    ax1.axhline(0.0, color=COL_AXIS, linewidth=0.8, linestyle="--", zorder=1)

    x_init_lo = -np.log2(1.4)
    x_init_hi = -np.log2(0.5)
    ax1.axvspan(x_init_lo, x_init_hi, color=COL_SHADE, alpha=0.95, zorder=0)
    ax1.axvline(x_init_hi, color=COL_AXIS, linestyle=":", linewidth=0.9, zorder=1)
    ax1.text(0.5 * (x_init_lo + x_init_hi), 2.54, "Initial grid", ha="center", va="top",
             fontsize=7.8, color=COL_AXIS, fontweight="medium")

    ax1.plot(df4a["x"], df4a["E7001"], color=COL_PAIR, linestyle="-", linewidth=0.85,
             zorder=2, label="Seed 7001")
    ax1.plot(df4a["x"], df4a["E7002"], color=COL_PAIR, linestyle="--", linewidth=0.85,
             zorder=2, label="Seed 7002")
    ax1.plot(df4a["x"], df4a["E"], color=COL_BLUE, linestyle="-", linewidth=1.55,
             marker="o", markersize=4.4, markerfacecolor=COL_BLUE, markeredgecolor="white",
             markeredgewidth=0.4, zorder=4, label="2-seed mean")

    r1 = df4a[np.isclose(df4a["gamma"], 1.0)].iloc[0]
    ax1.annotate(
        fmt_num(r1["E"], 2),
        xy=(r1["x"], r1["E"]), xytext=(5.5, 6.5), textcoords="offset points",
        ha="left", va="bottom", fontsize=8.0, fontweight="medium", color=COL_BLUE
    )

    r05 = df4a[np.isclose(df4a["gamma"], 0.5)].iloc[0]
    ax1.annotate(
        fmt_num(r05["E"], 2),
        xy=(r05["x"], r05["E"]), xytext=(1.75, 1.18), textcoords="data",
        ha="left", va="bottom", fontsize=8.0, fontweight="medium", color=COL_BLUE,
        arrowprops=dict(arrowstyle="-", color=COL_BLUE, lw=0.75, shrinkA=1, shrinkB=4),
        zorder=5
    )

    r64 = df4a[np.isclose(df4a["gamma"], 0.015625)].iloc[0]
    ax1.annotate(
        fmt_num(r64["E"], 2),
        xy=(r64["x"], r64["E"]), xytext=(-2.0, 8.0), textcoords="offset points",
        ha="center", va="bottom", fontsize=8.0, fontweight="medium", color=COL_BLUE
    )

    ax1.set_xlim(-0.78, 6.45)
    ax1.set_xticks(df4a["x"].to_numpy())
    ax1.set_xticklabels(["\n1.4", "1", "\n0.7", "1/2", "\n0.35",
                         "1/4", "1/8", "1/16", "1/32", "1/64"])
    ax1.set_ylim(*ylim)
    ax1.set_yticks(yticks)
    ax1.set_xlabel(r"Head multiplier $\gamma$", fontsize=8.5, labelpad=4)
    ax1.set_ylabel(r"Head-granularity effect $E(\gamma)$ (pp)", fontsize=8.5, labelpad=4)
    ax1.legend(loc="upper right", frameon=False, handlelength=1.9, handletextpad=0.45,
               labelspacing=0.3, borderaxespad=0.35)
    add_panel_title(ax1, "a", "Validation sweep · 2 seeds", y_pad_pt=6.5, x_mm=3.0)

    df4bs = T["F4b_seeds"]
    df4b = T["F4b"].set_index("contrast")

    style_axes(ax2, grid_axis="y")
    ax2.axhline(0.0, color=COL_AXIS, linewidth=0.8, linestyle="--", zorder=1)

    raw = df4bs.sort_values("seed")
    dx = np.array([.0615, -.0205, -.0615, .1025, -.1025, .0205, .1435, -.1435])
    assert raw.seed.tolist() == list(range(10701, 10709))
    for s, r in zip(dx, raw.itertuples()):
        xx = [s, 1 + s]
        yy = [r.E_default, r.E_reduced]
        ax2.plot(xx, yy, color=COL_PAIR, lw=.65, zorder=2)
        ax2.scatter(xx, yy, s=2.7**2, color=COL_AXIS, lw=0, zorder=5)
    xs = [-.23, 1.23]
    m_def, lo_def, hi_def = df4b.loc["E_default", ["estimate", "lo", "hi"]]
    m_red, lo_red, hi_red = df4b.loc["E_reduced", ["estimate", "lo", "hi"]]
    m_k, lo_k, hi_k = df4b.loc["K", ["estimate", "lo", "hi"]]

    ax2.errorbar(
        [xs[0]], [m_def], yerr=[[m_def - lo_def], [hi_def - m_def]],
        fmt="o", markersize=4.1,
        markerfacecolor=COL_BLUE, markeredgecolor=COL_BLUE,
        ecolor=COL_BLUE, elinewidth=1.2, capsize=2.5, capthick=1.1, zorder=5
    )
    ax2.errorbar(
        [xs[1]], [m_red], yerr=[[m_red - lo_red], [hi_red - m_red]],
        fmt="o", markersize=2.5, markeredgewidth=0.45,
        markerfacecolor=COL_BLUE, markeredgecolor=COL_BLUE,
        ecolor=COL_BLUE, elinewidth=0.8, capsize=1.3, capthick=0.75, zorder=5
    )

    ax2.text(-0.30, m_def, fmt_num(m_def, 2, signed=True),
             ha="right", va="center", fontsize=8.0, fontweight="bold", color=COL_BLUE)

    ax2.text(0.98, 0.95, f"Paired drop $K$ = {fmt_num(m_k, 2, signed=True)} pp",
             transform=ax2.transAxes, ha="right", va="top",
             fontsize=8.2, fontweight="bold", color=COL_TEXT)
    ax2.text(0.98, 0.85, f"95% CI [{fmt_num(lo_k, 2)}, {fmt_num(hi_k, 2)}]",
             transform=ax2.transAxes, ha="right", va="top",
             fontsize=8.0, color=COL_AXIS)

    note_txt = (
        f"$E$(1/64) = {fmt_num(m_red, 3, signed=True)} pp\n"
        f"[{fmt_num(lo_red, 3)}, {fmt_num(hi_red, 3)}]"
    )
    ax2.annotate(
        note_txt,
        xy=(xs[1], m_red), xytext=(1.79, 1.00), textcoords="data",
        ha="right", va="bottom", fontsize=7.8, color=COL_BLUE, linespacing=1.25,
        arrowprops=dict(arrowstyle="-", color=COL_BLUE, lw=0.75, shrinkA=2, shrinkB=5),
        zorder=6
    )

    ax2.set_xlim(-0.72, 1.83)
    ax2.set_xticks([0.0, 1.0])
    ax2.set_xticklabels(["1", "1/64"])
    ax2.set_ylim(*ylim)
    ax2.set_yticks(yticks)
    ax2.set_xlabel(r"Head multiplier $\gamma$", fontsize=8.5, labelpad=13.5)

    handles_4b = [
        Line2D([0], [0], color=COL_PAIR, lw=0.75, marker="o", mfc=COL_AXIS, mec="none", ms=2.8, label="8 paired seeds"),
        Line2D([0], [0], color=COL_BLUE, ls="none", marker="o", ms=4.8, label="Mean (95% CI)"),
    ]
    ax2.legend(handles=handles_4b, loc="lower left", bbox_to_anchor=(0.0, 0.16),
               frameon=False, handlelength=1.8, handletextpad=0.45,
               labelspacing=0.3, borderaxespad=0.2)
    add_panel_title(ax2, "b", "Paired test contrasts · 8 seeds", y_pad_pt=6.5, x_mm=102.0)

    save_fig_all(fig, out_dir, "Fig04")

def make_figC1(T, out_dir: Path):
    w_mm, h_mm = 178.0, 84.0
    fig = plt.figure(figsize=(w_mm * MM_TO_IN, h_mm * MM_TO_IN))

    ax1 = fig.add_axes([14.5 / w_mm, 21.0 / h_mm, 69.0 / w_mm, 53.0 / h_mm])
    ax2 = fig.add_axes([115.0 / w_mm, 21.0 / h_mm, 45.5 / w_mm, 53.0 / h_mm])

    setting_specs = [
        ("SC_low",  r"SmallCNN · $\eta = 0.00125$",  COL_BLUE,   "o", -0.09),
        ("SC_high", r"SmallCNN · $\eta = 0.0025$",   COL_TEAL,   "^",  0.00),
        ("RN",      r"ResNet-8-GN · $\eta = 0.005$", COL_ORANGE, "s", +0.09),
    ]

    df_c1a = T["FC1a"]
    style_axes(ax1, grid_axis="y")

    for key, lbl, col, mk, dx in setting_specs:
        sub = df_c1a[df_c1a["setting"] == key].sort_values("quintile")
        xs = sub["quintile"].values + dx
        ys = sub["estimate"].values
        yerr = np.vstack([ys - sub["lo"].values, sub["hi"].values - ys])

        ax1.plot(xs, ys, color=col, linewidth=1.35, zorder=3)
        ax1.errorbar(
            xs, ys, yerr=yerr, fmt=mk, markersize=4.8,
            markerfacecolor=col, markeredgecolor=col,
            ecolor=col, elinewidth=1.0, capsize=1.8, capthick=0.95, zorder=4
        )
        q5_row = sub[sub["quintile"] == 5].iloc[0]
        ax1.annotate(
            fmt_num(q5_row["estimate"], 2),
            xy=(5 + dx, q5_row["estimate"]), xytext=(6.0, 0.0), textcoords="offset points",
            ha="left", va="center", fontsize=8.0, fontweight="medium", color=col
        )

    ax1.set_xlim(0.55, 5.82)
    ax1.set_xticks([1, 2, 3, 4, 5])
    ax1.set_xticklabels(["Q1\n(Low $Z_t$)", "Q2", "Q3", "Q4", "Q5\n(High $Z_t$)"], fontsize=8.0)
    ax1.set_ylim(0.0, 8.0)
    ax1.set_yticks([0, 2, 4, 6, 8])
    ax1.set_xlabel(r"Within-block quintile of $Z_t$", fontsize=8.5, labelpad=3)
    ax1.set_ylabel(r"Median gain, $\gamma = 1 \to 1/64$ (pp)", fontsize=8.5, labelpad=4)
    add_panel_title(ax1, "a", "Accuracy gains under median aggregation", y_pad_pt=6.5, x_mm=3.0)

    df_c1b = T["FC1b"]
    style_axes(ax2, grid_axis="x")

    ax2.plot([0.0, 0.0], [-0.55, 2.42], color=COL_AXIS, linewidth=0.8, linestyle="--", zorder=1)

    y_rows = {"SC_low": 2.0, "SC_high": 1.0, "RN": 0.0}
    row_labels = [
        "SmallCNN\n" + r"($\eta = 0.00125$)",
        "SmallCNN\n" + r"($\eta = 0.0025$)",
        "ResNet-8-GN\n" + r"($\eta = 0.005$)",
    ]

    ax2.text(1.29, 2.66, "Estimate", transform=ax2.get_yaxis_transform(),
             ha="right", va="center", fontsize=7.8, fontweight="medium", color=COL_AXIS)

    for key, _, col, mk, _ in setting_specs:
        yc = y_rows[key]
        for win, dy, filled in [("110-500", +0.16, True), ("410-500", -0.16, False)]:
            row = df_c1b[(df_c1b["setting"] == key) & (df_c1b["window"] == win)].iloc[0]
            est, lo, hi = row["estimate"], row["lo"], row["hi"]
            xerr = [[est - lo], [hi - est]]
            mfc = col if filled else "white"
            ax2.errorbar(
                est, yc + dy, xerr=xerr, fmt=mk, markersize=5.0,
                markerfacecolor=mfc, markeredgecolor=col, markeredgewidth=1.25,
                ecolor=col, elinewidth=1.1, capsize=2.0, capthick=1.0, zorder=4
            )
            ax2.text(1.29, yc + dy, fmt_num(est, 2, signed=True),
                     transform=ax2.get_yaxis_transform(),
                     ha="right", va="center", fontsize=8.0,
                     color=col if filled else COL_AXIS)

    ax2.set_xlim(-2.0, 4.35)
    ax2.set_xticks([-2, -1, 0, 1, 2, 3, 4])
    ax2.set_ylim(-0.55, 2.90)
    ax2.set_yticks([2.0, 1.0, 0.0])
    ax2.set_yticklabels(row_labels, fontsize=8.0, color=COL_TEXT, linespacing=1.15)
    ax2.tick_params(axis="y", length=0, pad=4)
    ax2.set_xlabel(r"Q5 $-$ Q1 in $J(\mathrm{L})$ (pp)", fontsize=8.5, labelpad=4)

    handles_win = [
        Line2D([0], [0], marker="o", ms=4.6, ls="none", mfc=COL_TEXT, mec=COL_TEXT,
               label=f"110{ENDASH}500"),
        Line2D([0], [0], marker="o", ms=4.6, ls="none", mfc="white", mec=COL_TEXT, mew=1.2,
               label=f"410{ENDASH}500"),
    ]
    leg = ax2.legend(handles=handles_win, loc="upper left", ncol=2, frameon=True,
                     facecolor="white", edgecolor="none", framealpha=1.0,
                     columnspacing=0.9, handletextpad=0.3, borderaxespad=0.0,
                     bbox_to_anchor=(0.02, 1.01), fontsize=8.0)
    leg.set_zorder(6)

    add_panel_title(ax2, "b", "Relative gain contrast across windows", y_pad_pt=6.5, x_mm=93.5)

    handles_set = [
        Line2D([0], [0], color=col, lw=1.35, marker=mk, ms=4.8, mfc=col, mec=col, label=lbl)
        for _, lbl, col, mk, _ in setting_specs
    ]
    fig.legend(handles=handles_set, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.50, 0.015), columnspacing=1.5, handletextpad=0.45, fontsize=8.0)

    save_fig_all(fig, out_dir, "FigC1")

def make_preview_sheets(out_dir: Path):
    from PIL import Image, ImageOps
    stems = ["Fig01", "Fig02", "Fig03", "Fig04", "FigC1"]
    titles = [
        "Fig01 (178 x 119 mm)",
        "Fig02 (178 x 92 mm)",
        "Fig03 (178 x 88 mm)",
        "Fig04 (178 x 84 mm)",
        "FigC1 (178 x 84 mm)",
    ]
    ratios = [119, 92, 88, 84, 84]
    fig, axes = plt.subplots(5, 1, figsize=(8.27, 11.69), dpi=200,
                             gridspec_kw={"height_ratios": ratios})
    fig.patch.set_facecolor("white")
    for ax, stem, title in zip(axes, stems, titles):
        im = Image.open(out_dir / f"{stem}.png")
        ax.imshow(im)
        ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold", color=COL_TEXT, pad=2)
        ax.axis("off")
    plt.tight_layout(h_pad=0.5, pad=0.5)
    fig.savefig(out_dir / "Preview_All_5_Figures.png", dpi=200, facecolor="white")
    fig.savefig(out_dir / "Preview_All_5_Figures.pdf", facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(5, 1, figsize=(8.27, 11.69), dpi=180,
                             gridspec_kw={"height_ratios": ratios})
    fig.patch.set_facecolor("white")
    for ax, stem, title in zip(axes, stems, titles):
        im = ImageOps.grayscale(Image.open(out_dir / f"{stem}.png"))
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{title} [Grayscale check]", loc="left", fontsize=8.5, fontweight="bold", color="black", pad=2)
        ax.axis("off")
    plt.tight_layout(h_pad=0.5, pad=0.5)
    fig.savefig(out_dir / "Preview_Grayscale_Check.png", dpi=180, facecolor="white")
    plt.close(fig)

def main():
    base_dir = Path(__file__).resolve().parent
    brief_path = base_dir / "Figure_Brief.md"
    out_dir = base_dir / "V5_2_Figures"
    T = load_data(brief_path)
    make_fig01(T, out_dir)
    make_fig02(T, out_dir)
    make_fig03(T, out_dir)
    make_fig04(T, out_dir)
    make_figC1(T, out_dir)
    make_preview_sheets(out_dir)
    print("All 5 figures generated in:", out_dir)

if __name__ == "__main__":
    main()
