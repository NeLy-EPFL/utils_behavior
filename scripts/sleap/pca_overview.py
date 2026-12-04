#!/usr/bin/env python3
"""PCA / scatter overview and effect-size heatmap for the Optobot Vglut experiment.

Reads the per-fly feather tables produced by ``directional_velocity.py`` and writes:

- ``effect_heatmap.png``         — static Cohen's-d heatmap: PG lines × metrics,
                                   sorted by total deviation from control. Quick slide.
- ``pca_baseline.html``          — interactive Bokeh scatter of PC1 vs PC2 from the
                                   4 non-redundant baseline features.
- ``scatter_response.html``      — interactive Bokeh scatter of raw stimulus response
                                   (Δspeed and Δforward-velocity, ON − OFF).
- ``scatter_selectivity.html``   — same deltas normalised by each fly's own baseline
                                   speed, isolating response magnitude from activity level.

All three scatter plots share the same design:
  - Controls in red; PG lines in blue.
  - 95% Gaussian confidence ellipse for controls (χ²(2, 0.95) boundary of the
    bivariate distribution — not a CI of the mean).
  - Hover tool shows group name, fly ID, and key metric values.

Usage::

    uv run python scripts/sleap/pca_overview.py \\
        --input-dir /mnt/upramdya_data/SB/Optogenetics/Optobot/dv_figs/shared
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from bokeh.models import ColumnDataSource, HoverTool, Span
from bokeh.plotting import figure, output_file, save

# Non-redundant baseline features and display labels.
# Excluded intentionally:
#   mean_forward_velocity  — linear combination of mean_speed × mean_forward_bias
#   frac_forward           — nearly 1 − frac_backward
#   mean_backward_speed_rect — correlated with frac_backward
#   mean_forward_speed / mean_backward_speed — subsets of mean_speed
BASELINE_FEATURES = [
    "mean_speed",
    "frac_backward",
    "mean_abs_rotational",
    "mean_forward_bias",
]
BASELINE_LABELS = {
    "mean_speed": "Mean speed\n(mm/s)",
    "frac_backward": "Frac time\nbackward",
    "mean_abs_rotational": "Mean |rotational|\n(deg/s)",
    "mean_forward_bias": "Forward bias\n(fwd/speed)",
}

CTRL_GROUPS = ("B6VF", "B6XOGL7")
CTRL_COLOR = "#d62728"   # red
PG_COLOR = "#4878d0"     # steel blue


# --------------------------------------------------------------------------- geometry


def _control_ellipse_params(pts_2d: np.ndarray, conf: float = 0.95):
    """Return (mean, semiaxes, eigvecs) for a Gaussian conf-ellipse in 2D.

    The ellipse boundary encloses ~conf of a bivariate normal fitted to pts_2d.
    semiaxes are in the coordinate system of eigvecs (columns).
    """
    mean = pts_2d.mean(axis=0)
    cov = np.cov(pts_2d.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Scale to χ²(2, conf) — the 2-DOF chi-squared quantile
    scale = chi2.ppf(conf, df=2)
    return mean, np.sqrt(np.maximum(eigvals, 0) * scale), eigvecs


def _ellipse_xy(mean, semiaxes, eigvecs, n=300):
    """Parametric (x, y) coordinates of the confidence ellipse."""
    t = np.linspace(0, 2 * np.pi, n)
    unit = np.stack([np.cos(t), np.sin(t)], axis=1)  # (n, 2)
    pts = mean + unit @ (eigvecs * semiaxes).T
    return pts[:, 0], pts[:, 1]


# --------------------------------------------------------------------------- plotting helpers


def _make_bokeh_figure(xlabel, ylabel, title):
    p = figure(
        width=900, height=650, title=title,
        tools="pan,wheel_zoom,box_zoom,reset,save",
        toolbar_location="above",
    )
    p.xaxis.axis_label = xlabel
    p.yaxis.axis_label = ylabel
    p.add_layout(Span(location=0, dimension="width", line_color="grey",
                      line_dash="dotted", line_width=0.8))
    p.add_layout(Span(location=0, dimension="height", line_color="grey",
                      line_dash="dotted", line_width=0.8))
    return p


def _add_control_ellipse(p, ctrl_x, ctrl_y):
    if len(ctrl_x) < 3:
        return
    pts = np.column_stack([ctrl_x, ctrl_y])
    mean, semiaxes, eigvecs = _control_ellipse_params(pts)
    ex, ey = _ellipse_xy(mean, semiaxes, eigvecs)
    p.patch(ex.tolist(), ey.tolist(),
            fill_color=CTRL_COLOR, fill_alpha=0.10,
            line_color=CTRL_COLOR, line_dash="dashed", line_width=1.5)


def _scatter(p, df_sub, x_col, y_col, color, size, alpha, hover_cols):
    d = {col: df_sub[col].tolist() if df_sub[col].dtype == object
         else df_sub[col].round(4).tolist()
         for col in hover_cols if col in df_sub.columns}
    d["x"] = df_sub[x_col].tolist()
    d["y"] = df_sub[y_col].tolist()
    src = ColumnDataSource(d)
    p.scatter("x", "y", source=src, size=size, color=color, alpha=alpha,
              line_color=None)


def _add_hover(p, hover_cols, extra=()):
    tooltips = [(c, f"@{c}") for c in hover_cols + list(extra) if c not in ("x", "y")]
    p.add_tools(HoverTool(tooltips=tooltips))


def _save_bokeh(p, path):
    output_file(str(path), title=p.title.text)
    save(p)
    print(f"  Wrote {path}")


# --------------------------------------------------------------------------- outlier coloring


def _outlier_mask(pcs: np.ndarray, ctrl_mask: np.ndarray, conf: float = 0.95) -> np.ndarray:
    """Return boolean array — True where Mahalanobis distance > χ²(df=n_dims, conf).

    Uses the control distribution as the reference (mean + covariance of control PCs).
    """
    ctrl_pts = pcs[ctrl_mask]
    mean = ctrl_pts.mean(axis=0)
    cov = np.cov(ctrl_pts.T) if ctrl_pts.shape[0] > ctrl_pts.shape[1] else np.eye(pcs.shape[1])
    cov_inv = np.linalg.pinv(cov)
    delta = pcs - mean
    maha2 = np.einsum("ij,jk,ik->i", delta, cov_inv, delta)
    return maha2 > chi2.ppf(conf, df=pcs.shape[1])


def _outlier_color_map(df: pd.DataFrame, outside: np.ndarray):
    """Return (color_map, outlier_groups).

    Controls → red.  Groups with ≥1 outlier fly → distinct palette colors.
    All other PG lines → grey.
    """
    from bokeh.palettes import Category20, Category20b, Category20c

    # Build a big palette that avoids red (already used for controls).
    big_pal = [c for c in list(Category20[20]) + list(Category20b[20]) + list(Category20c[20])
               if c.lower() not in ("#d62728", "#ff7f0e")]  # drop red + default orange-ish
    big_pal = list(dict.fromkeys(big_pal))  # deduplicate while preserving order

    outlier_groups = sorted(
        g for g in df.loc[outside, "group"].unique() if g not in CTRL_GROUPS
    )
    color_map = {}
    for g in df["group"].unique():
        if g in CTRL_GROUPS:
            color_map[g] = CTRL_COLOR
        elif g in outlier_groups:
            color_map[g] = big_pal[outlier_groups.index(g) % len(big_pal)]
        else:
            color_map[g] = "#b0b0b0"  # grey for non-outlier PG lines
    return color_map, set(outlier_groups)


def _bokeh_pca_plot(df: pd.DataFrame, pcs: np.ndarray, ctrl_mask: np.ndarray,
                    xlabel: str, ylabel: str, title: str, hover_cols: list, outpath):
    """Bokeh PCA scatter with outlier-aware coloring and control ellipse.

    Groups with ≥1 fly outside the control 95% ellipse get distinct colors and
    individual legend entries.  All other PG lines are plotted in grey under a
    single "Other PG lines" legend entry.
    """
    outside = _outlier_mask(pcs, ctrl_mask)
    color_map, outlier_groups = _outlier_color_map(df, outside)

    p = _make_bokeh_figure(xlabel, ylabel, title)
    _add_control_ellipse(p, pcs[ctrl_mask, 0], pcs[ctrl_mask, 1])

    df_plot = df.copy()
    df_plot["_PC1"] = pcs[:, 0]
    df_plot["_PC2"] = pcs[:, 1]

    def _src(sub):
        d = {"x": sub["_PC1"].tolist(), "y": sub["_PC2"].tolist()}
        for col in hover_cols:
            if col in sub.columns:
                v = sub[col]
                d[col] = v.tolist() if v.dtype == object else v.round(4).tolist()
        return ColumnDataSource(d)

    # 1. Non-outlier PG lines (grey, one legend entry)
    non_ol_mask = (~ctrl_mask) & (~df_plot["group"].isin(outlier_groups).to_numpy())
    if non_ol_mask.any():
        p.scatter("x", "y", source=_src(df_plot[non_ol_mask]),
                  size=6, color="#b0b0b0", alpha=0.35, line_color=None,
                  legend_label="Other PG lines")

    # 2. Outlier PG lines (distinct color per group, sorted by group name)
    for g in sorted(outlier_groups):
        g_mask = df_plot["group"] == g
        p.scatter("x", "y", source=_src(df_plot[g_mask]),
                  size=8, color=color_map[g], alpha=0.75, line_color=None,
                  legend_label=g)

    # 3. Controls on top
    p.scatter("x", "y", source=_src(df_plot[ctrl_mask]),
              size=10, color=CTRL_COLOR, alpha=0.90, line_color=None,
              legend_label="Controls (pooled)")

    p.add_tools(HoverTool(tooltips=[(c, f"@{c}") for c in hover_cols if c in df_plot.columns]))
    p.legend.click_policy = "hide"
    p.legend.location = "top_left"
    p.legend.label_text_font_size = "9pt"
    _save_bokeh(p, outpath)


# --------------------------------------------------------------------------- main plots


def plot_effect_heatmap(df, features, feat_labels, outpath):
    """Cohen's-d heatmap: PG lines (rows, sorted) × metrics (cols)."""
    ctrl = df[df["is_control"]]
    pg_groups = sorted(g for g in df["group"].unique() if g not in CTRL_GROUPS)

    rows = {}
    for g in pg_groups:
        gd = df[df["group"] == g]
        ds = []
        for f in features:
            gv = gd[f].dropna().to_numpy()
            cv = ctrl[f].dropna().to_numpy()
            if len(gv) < 2 or len(cv) < 2:
                ds.append(np.nan)
                continue
            pooled_std = np.sqrt((gv.var(ddof=1) + cv.var(ddof=1)) / 2)
            ds.append((gv.mean() - cv.mean()) / max(pooled_std, 1e-9))
        rows[g] = ds

    heat = pd.DataFrame(rows, index=[feat_labels[f] for f in features]).T
    heat["_norm"] = np.linalg.norm(heat.fillna(0).values, axis=1)
    heat = heat.sort_values("_norm", ascending=False).drop(columns="_norm")

    n_r, n_c = heat.shape
    fig, ax = plt.subplots(figsize=(max(5, n_c * 1.6), max(3, n_r * 0.38)))
    vmax = max(np.nanmax(np.abs(heat.values)), 0.01)
    sns.heatmap(
        heat, ax=ax, cmap="RdBu_r", center=0, vmin=-vmax, vmax=vmax,
        linewidths=0.4, linecolor="white",
        cbar_kws={"label": "Cohen's d vs pooled control", "shrink": 0.6},
    )
    ax.set_xlabel("Metric")
    ax.set_ylabel("PG line  (sorted by total deviation from control)")
    ax.set_title("Baseline behavior deviation per PG line vs pooled control")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {outpath}")


def plot_pca_baseline(df, outpath):
    """PC1 vs PC2 of the 4 non-redundant baseline features."""
    X = df[BASELINE_FEATURES].to_numpy()
    X_sc = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(X_sc)
    var = pca.explained_variance_ratio_

    loads = pca.components_
    def _top_load(row):
        idx = np.argmax(np.abs(row))
        sign = "+" if row[idx] > 0 else "−"
        return f"{sign}{BASELINE_LABELS[BASELINE_FEATURES[idx]].split(chr(10))[0]}"

    xlabel = f"PC1 ({var[0]:.0%})  [{_top_load(loads[0])}]"
    ylabel = f"PC2 ({var[1]:.0%})  [{_top_load(loads[1])}]"
    title  = ("PCA — baseline behavior\n"
              f"features: {', '.join(f.replace('mean_','').replace('_',' ') for f in BASELINE_FEATURES)}")

    _bokeh_pca_plot(df, pcs, df["is_control"].to_numpy(),
                    xlabel, ylabel, title,
                    hover_cols=["group", "video"] + BASELINE_FEATURES,
                    outpath=outpath)


def plot_scatter_response(df, outpath):
    """Raw stimulus response: Δspeed vs Δforward-velocity (ON − OFF)."""
    p = _make_bokeh_figure(
        xlabel="Δ speed  (ON − OFF)  [mm/s]",
        ylabel="Δ forward velocity  (ON − OFF)  [mm/s]",
        title="Stimulus response — raw speed and forward-velocity change (ON vs OFF)",
    )
    ctrl_mask = df["is_control"].to_numpy()
    _add_control_ellipse(p, df.loc[ctrl_mask, "delta_speed"].to_numpy(),
                         df.loc[ctrl_mask, "delta_forward"].to_numpy())
    hover_cols = ["group", "video", "delta_speed", "delta_forward",
                  "mean_speed", "frac_backward"]
    _scatter(p, df[ctrl_mask], "delta_speed", "delta_forward", CTRL_COLOR, 10, 0.85, hover_cols)
    _scatter(p, df[~ctrl_mask], "delta_speed", "delta_forward", PG_COLOR, 8, 0.50, hover_cols)
    _add_hover(p, hover_cols)
    _save_bokeh(p, outpath)


def plot_scatter_selectivity(df, outpath):
    """Response normalised by baseline: removes confound of overall activity level."""
    p = _make_bokeh_figure(
        xlabel="Δ speed / speed_off  (fractional speed change with stim)",
        ylabel="Δ forward velocity / mean_speed  (normalised forward shift)",
        title=("Stimulus selectivity — response normalised by baseline activity\n"
               "(lines that deviate here but not in the baseline PCA are stim-specific)"),
    )
    ctrl_mask = df["is_control"].to_numpy()
    _add_control_ellipse(p, df.loc[ctrl_mask, "delta_speed_norm"].to_numpy(),
                         df.loc[ctrl_mask, "delta_forward_norm"].to_numpy())
    hover_cols = ["group", "video", "delta_speed_norm", "delta_forward_norm",
                  "mean_speed", "frac_backward", "mean_forward_bias"]
    _scatter(p, df[ctrl_mask], "delta_speed_norm", "delta_forward_norm",
             CTRL_COLOR, 10, 0.85, hover_cols)
    _scatter(p, df[~ctrl_mask], "delta_speed_norm", "delta_forward_norm",
             PG_COLOR, 8, 0.50, hover_cols)
    _add_hover(p, hover_cols)
    _save_bokeh(p, outpath)


# Selectivity features: ON-period means (averaged over pulses) normalised by
# each fly's own baseline. Five non-redundant dimensions → proper PCA.
SEL_FEATURES = [
    "sel_speed",       # (speed_on_avg    − mean_speed)              / mean_speed
    "sel_forward",     # (forward_on_avg  − mean_forward_velocity)   / mean_speed
    "sel_backward",    # (backward_on_avg − mean_backward_speed_rect)/ mean_speed
    "sel_rotational",  # (|rotational_on_avg| − mean_abs_rotational) / mean_abs_rotational
    "sel_bias",        # forward_bias_on_avg − mean_forward_bias      (dimensionless Δ)
]
SEL_LABELS = {
    "sel_speed":      "Δ speed\n(norm by baseline)",
    "sel_forward":    "Δ forward vel\n(norm by baseline speed)",
    "sel_backward":   "Δ backward speed\n(norm by baseline speed)",
    "sel_rotational": "Δ |rotational|\n(norm by baseline rot)",
    "sel_bias":       "Δ forward bias\n(ON − baseline)",
}


def _build_selectivity_df(pf: pd.DataFrame, pp: pd.DataFrame) -> pd.DataFrame:
    """Merge per-fly baseline with per-pulse ON means; compute normalised deltas."""
    # Average each metric over all pulses per fly → one row per fly
    on_avg = (
        pp.groupby(["group", "is_control", "video", "track"], dropna=False)[
            ["speed", "forward_velocity", "backward_speed", "rotational_velocity", "forward_bias"]
        ]
        .mean()
        .reset_index()
    )

    df = pf.merge(on_avg, on=["group", "is_control", "video", "track"], how="inner")

    base_speed = df["mean_speed"].clip(lower=1e-6)
    base_rot   = df["mean_abs_rotational"].clip(lower=1e-6)

    df["sel_speed"]      = (df["speed"]            - df["mean_speed"])              / base_speed
    df["sel_forward"]    = (df["forward_velocity"] - df["mean_forward_velocity"])   / base_speed
    df["sel_backward"]   = (df["backward_speed"]   - df["mean_backward_speed_rect"])/ base_speed
    df["sel_rotational"] = (df["rotational_velocity"].abs() - df["mean_abs_rotational"]) / base_rot
    df["sel_bias"]       =  df["forward_bias"]     - df["mean_forward_bias"]

    return df.dropna(subset=SEL_FEATURES).reset_index(drop=True)


def plot_pca_selectivity(sel_df: pd.DataFrame, outpath):
    """PC1 vs PC2 of the 5 stimulus-response features normalised by each fly's baseline."""
    X_sc = StandardScaler().fit_transform(sel_df[SEL_FEATURES].to_numpy())
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(X_sc)
    var = pca.explained_variance_ratio_

    loads = pca.components_
    def _top_load(row):
        idx = np.argmax(np.abs(row))
        sign = "+" if row[idx] > 0 else "−"
        return f"{sign}{SEL_LABELS[SEL_FEATURES[idx]].split(chr(10))[0]}"

    xlabel = f"PC1 ({var[0]:.0%})  [{_top_load(loads[0])}]"
    ylabel = f"PC2 ({var[1]:.0%})  [{_top_load(loads[1])}]"
    title  = ("PCA — stimulus response normalised by individual baseline\n"
              "features: Δspeed, Δforward, Δbackward, Δ|rotational|, Δbias  (all / own baseline)")

    _bokeh_pca_plot(sel_df, pcs, sel_df["is_control"].to_numpy(),
                    xlabel, ylabel, title,
                    hover_cols=["group", "video"] + SEL_FEATURES,
                    outpath=outpath)


def plot_pca_selectivity_3d(sel_df: pd.DataFrame, outpath):
    """Interactive 3D Plotly scatter: PC1–PC3 of stimulus-response features.

    Includes a translucent 95% Gaussian ellipsoid for the control distribution.
    Groups with ≥1 fly outside the ellipsoid are coloured distinctly; others grey.
    """
    import plotly.graph_objects as go

    X_sc = StandardScaler().fit_transform(sel_df[SEL_FEATURES].to_numpy())
    pca = PCA(n_components=3)
    pcs = pca.fit_transform(X_sc)
    var = pca.explained_variance_ratio_

    ctrl_mask = sel_df["is_control"].to_numpy()
    outside = _outlier_mask(pcs, ctrl_mask)
    color_map, outlier_groups = _outlier_color_map(sel_df, outside)

    # Control 95% ellipsoid surface
    ctrl_pts = pcs[ctrl_mask]
    mean_c = ctrl_pts.mean(axis=0)
    cov_c = np.cov(ctrl_pts.T)
    eigvals, eigvecs = np.linalg.eigh(cov_c)
    scale = np.sqrt(np.maximum(eigvals, 0) * chi2.ppf(0.95, df=3))
    M = eigvecs * scale  # (3, 3)

    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 30)
    sphere = np.stack([
        np.outer(np.cos(u), np.sin(v)),
        np.outer(np.sin(u), np.sin(v)),
        np.outer(np.ones_like(u), np.cos(v)),
    ])  # (3, 40, 30)
    ell = mean_c[:, None, None] + np.einsum("ij,jkl->ikl", M, sphere)

    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=ell[0], y=ell[1], z=ell[2],
        opacity=0.12,
        colorscale=[[0, "rgba(214,39,40,0.25)"], [1, "rgba(214,39,40,0.25)"]],
        showscale=False, name="Control 95% ellipsoid",
        hoverinfo="skip", showlegend=True,
    ))

    # Non-outlier PG lines (one grey trace)
    non_ol_mask = (~ctrl_mask) & (~sel_df["group"].isin(outlier_groups).to_numpy())
    if non_ol_mask.any():
        sub = sel_df[non_ol_mask]
        hover = [f"Group: {r.group}<br>" + "<br>".join(f"{f}: {r[f]:.3f}" for f in SEL_FEATURES)
                 for _, r in sub.iterrows()]
        fig.add_trace(go.Scatter3d(
            x=pcs[non_ol_mask, 0], y=pcs[non_ol_mask, 1], z=pcs[non_ol_mask, 2],
            mode="markers",
            marker=dict(size=3, color="#b0b0b0", opacity=0.30),
            name="Other PG lines", text=hover, hoverinfo="text",
        ))

    # Outlier PG lines (one trace per group)
    for g in sorted(outlier_groups):
        g_mask = sel_df["group"] == g
        sub = sel_df[g_mask]
        hover = [f"Group: {r.group}<br>" + "<br>".join(f"{f}: {r[f]:.3f}" for f in SEL_FEATURES)
                 for _, r in sub.iterrows()]
        fig.add_trace(go.Scatter3d(
            x=pcs[g_mask, 0], y=pcs[g_mask, 1], z=pcs[g_mask, 2],
            mode="markers",
            marker=dict(size=6, color=color_map[g], opacity=0.85),
            name=g, text=hover, hoverinfo="text",
        ))

    # Controls
    sub = sel_df[ctrl_mask]
    hover = [f"Group: {r.group}<br>" + "<br>".join(f"{f}: {r[f]:.3f}" for f in SEL_FEATURES)
             for _, r in sub.iterrows()]
    fig.add_trace(go.Scatter3d(
        x=pcs[ctrl_mask, 0], y=pcs[ctrl_mask, 1], z=pcs[ctrl_mask, 2],
        mode="markers",
        marker=dict(size=7, color=CTRL_COLOR, opacity=0.90),
        name="Controls (pooled)", text=hover, hoverinfo="text",
    ))

    fig.update_layout(
        title=("3D PCA — stimulus response normalised by individual baseline<br>"
               "features: Δspeed, Δforward, Δbackward, Δ|rotational|, Δbias"),
        scene=dict(
            xaxis_title=f"PC1 ({var[0]:.0%})",
            yaxis_title=f"PC2 ({var[1]:.0%})",
            zaxis_title=f"PC3 ({var[2]:.0%})",
        ),
        legend=dict(font=dict(size=11)),
        width=1000, height=750,
    )
    fig.write_html(str(outpath))
    print(f"  Wrote {outpath}")


def plot_effect_heatmap_response(sel_df: pd.DataFrame, outpath):
    """Cohen's-d heatmap on the stimulus-response features normalised by individual baseline."""
    ctrl = sel_df[sel_df["is_control"]]
    pg_groups = sorted(g for g in sel_df["group"].unique() if g not in CTRL_GROUPS)

    rows = {}
    for g in pg_groups:
        gd = sel_df[sel_df["group"] == g]
        ds = []
        for f in SEL_FEATURES:
            gv = gd[f].dropna().to_numpy()
            cv = ctrl[f].dropna().to_numpy()
            if len(gv) < 2 or len(cv) < 2:
                ds.append(np.nan)
                continue
            pooled_std = np.sqrt((gv.var(ddof=1) + cv.var(ddof=1)) / 2)
            ds.append((gv.mean() - cv.mean()) / max(pooled_std, 1e-9))
        rows[g] = ds

    heat = pd.DataFrame(rows, index=[SEL_LABELS[f].split("\n")[0] for f in SEL_FEATURES]).T
    heat["_norm"] = np.linalg.norm(heat.fillna(0).values, axis=1)
    heat = heat.sort_values("_norm", ascending=False).drop(columns="_norm")

    n_r, n_c = heat.shape
    fig, ax = plt.subplots(figsize=(max(5, n_c * 1.8), max(3, n_r * 0.38)))
    vmax = max(np.nanmax(np.abs(heat.values)), 0.01)
    sns.heatmap(
        heat, ax=ax, cmap="RdBu_r", center=0, vmin=-vmax, vmax=vmax,
        linewidths=0.4, linecolor="white",
        cbar_kws={"label": "Cohen's d vs pooled control", "shrink": 0.6},
    )
    ax.set_xlabel("Metric (stimulus response, normalised by individual baseline)")
    ax.set_ylabel("PG line  (sorted by total deviation from control)")
    ax.set_title("Stimulus response deviation per PG line vs pooled control\n"
                 "(each fly's response normalised by its own baseline)")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {outpath}")


# --------------------------------------------------------------------------- CLI


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input-dir", type=Path,
        default=Path("/mnt/upramdya_data/SB/Optogenetics/Optobot/dv_figs/shared"),
        help="Directory containing per_fly.feather and per_fly_on_off.feather",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output directory (default: same as --input-dir)",
    )
    args = parser.parse_args()
    outdir = args.output_dir or args.input_dir
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {args.input_dir}...")
    pf = pd.read_feather(args.input_dir / "per_fly.feather")
    oo = pd.read_feather(args.input_dir / "per_fly_on_off.feather")
    pp = pd.read_feather(args.input_dir / "per_pulse_means.feather")

    df = pf.merge(oo, on=["group", "is_control", "video", "track"], how="inner")
    df["delta_speed"] = df["speed_on"] - df["speed_off"]
    df["delta_forward"] = df["forward_on"] - df["forward_off"]
    df["delta_speed_norm"] = df["delta_speed"] / df["speed_off"].clip(lower=1e-6)
    df["delta_forward_norm"] = df["delta_forward"] / df["mean_speed"].clip(lower=1e-6)

    needed = BASELINE_FEATURES + ["delta_speed", "delta_forward",
                                   "delta_speed_norm", "delta_forward_norm"]
    df = df.dropna(subset=needed).reset_index(drop=True)
    print(f"  {len(df)} flies across {df['group'].nunique()} groups after dropping NaN.")

    sel_df = _build_selectivity_df(pf, pp)
    print(f"  {len(sel_df)} flies for selectivity PCA "
          f"({sel_df['group'].nunique()} groups).")

    print("Generating baseline effect-size heatmap...")
    plot_effect_heatmap(df, BASELINE_FEATURES, BASELINE_LABELS,
                        outdir / "effect_heatmap.png")

    print("Generating stimulus-response effect-size heatmap...")
    plot_effect_heatmap_response(sel_df, outdir / "effect_heatmap_response.png")

    print("Generating baseline PCA...")
    plot_pca_baseline(df, outdir / "pca_baseline.html")

    print("Generating response scatter...")
    plot_scatter_response(df, outdir / "scatter_response.html")

    print("Generating selectivity 2D scatter...")
    plot_scatter_selectivity(df, outdir / "scatter_selectivity.html")

    print("Generating selectivity PCA 2D (5 features)...")
    plot_pca_selectivity(sel_df, outdir / "pca_selectivity.html")

    print("Generating selectivity PCA 3D...")
    plot_pca_selectivity_3d(sel_df, outdir / "pca_selectivity_3d.html")

    print(f"\nAll outputs written to {outdir}")


if __name__ == "__main__":
    main()
