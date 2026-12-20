"""Figures of flown episodes (analysis/episode.py) for a two-column IEEE paper and for the report page.

    import analysis.figures as F
    with F.style("en"):                         # "en" | "zh", fonts and line widths; page=True: for a screen
        fig = F.path3d([("PD", ep)])            # 3D path with its projections on the walls
        F.save(fig, "out/fig_path")             # .pdf (vector, embedded TrueType) and .png (300 dpi)

  path3d    path against reference in 3D, wide=True adds the top and the side view
  tracking  position against reference, and the error, per axis;  errors: the error alone (one column)
  control   commanded roll, pitch, thrust
  ages      age of attitude, mocap sample and command confirmation against their limits (ground-clock runs)
  compare   several controllers on one task: 3D, error over time, every run as a dot
  dots      one metric per panel, one row per group, every run a dot

Widths are IEEE's 3.5 in and 7.16 in. The reference is a wide light band under the flown line, so both stay
visible where they coincide. Controllers differ in line style and marker as well as in colour, and the first
is much darker than the others, so a black-and-white print can be read. Colours: blue, orange, aqua, violet,
checked for colour-blind readers as a set in this order; at most MAX_LINES lines share a panel.
y points to the right of x and z down, so views from above have y pointing down.
"""
from __future__ import annotations

import base64
import io
import math
import sys
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from analysis import episode as E  # noqa: E402
from analysis import labels  # noqa: E402

COL, PAGE = 3.5, 7.16                                  # in
INK, INK2, GRID, BAND = "#191919", "#666666", "#e7e7e7", "#c4c4c4"
LINES = (("#1b64be", "-", "o"), ("#f47230", (0, (5, 1.4)), "s"), ("#00b894", (0, (5, 1.4, 1, 1.4)), "^"), ("#6a4ce2", (0, (1, 1.1)), "D"))
MAX_LINES = len(LINES)
CJK = ("Microsoft YaHei", "Noto Sans SC", "Noto Sans CJK SC", "SimHei")
CJK_FILES = ("C:/Windows/Fonts/msyh.ttc", "/mnt/c/Windows/Fonts/msyh.ttc", "/mnt/c/Windows/Fonts/simhei.ttf")
_lang = "en"


def _fonts(lang: str) -> list[str]:
    have = {f.name for f in font_manager.fontManager.ttflist}
    serif = [f for f in ("Times New Roman", "Liberation Serif", "STIXGeneral") if f in have]
    if lang != "zh":
        return serif
    if not have & set(CJK):                              # WSL has none of its own: the one of Windows
        for p in filter(lambda p: Path(p).exists(), CJK_FILES):
            font_manager.fontManager.addfont(p)
            break
        have = {f.name for f in font_manager.fontManager.ttflist}
    cjk = [f for f in CJK if f in have]
    if not cjk:
        raise RuntimeError(f"no Chinese font found (looked for {', '.join(CJK)})")
    return cjk


class style:
    """with style("en"): ...   Text language and rcParams of the figures made inside."""

    def __init__(self, lang: str = "en", page: bool = False):
        self.lang = lang
        k = 1.15 if page else 1.0                        # a screen is read from further away
        fam = _fonts(lang)
        self.rc = plt.rc_context({
            "font.family": fam, "mathtext.fontset": "stix", "font.size": 8 * k, "axes.labelsize": 8 * k, "axes.titlesize": 8 * k,
            "xtick.labelsize": 7 * k, "ytick.labelsize": 7 * k, "legend.fontsize": 7 * k, "axes.linewidth": 0.6,
            "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
            "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
            "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
            "axes.axisbelow": True, "lines.linewidth": 1.0, "lines.solid_capstyle": "round", "legend.frameon": False,
            "legend.handlelength": 2.4, "axes.unicode_minus": False, "pdf.fonttype": 42, "ps.fonttype": 42,
            "figure.facecolor": "white", "savefig.facecolor": "white"})

    def __enter__(self):
        global _lang
        self.old, _lang = _lang, self.lang
        self.rc.__enter__()
        return self

    def __exit__(self, *a):
        global _lang
        _lang = self.old
        return self.rc.__exit__(*a)


def word(key: str, **kw) -> str:
    return labels.FIG[key][_lang].format(**kw)


def text(v) -> str:
    """A {zh, en} label in the language of the figure, or plain text."""
    return v[_lang] if isinstance(v, dict) else str(v)


def save(fig, stem: str | Path, close: bool = True) -> list[Path]:
    out = [Path(f"{stem}.pdf"), Path(f"{stem}.png")]
    fig.savefig(out[0], metadata={"CreationDate": None})
    fig.savefig(out[1], dpi=300)
    if close:
        plt.close(fig)
    return out


def png_base64(fig, dpi: int = 150) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- data of one line

def _path(ep):
    """(t, position, reference), height up-positive: what the metrics were computed from."""
    t, p, sp, _ = E.position(ep)
    up = np.array([1.0, 1.0, -1.0])
    return t, p * up, sp * up


def _paths(runs):
    """_path() of every run, moved so that all references start where the first one does. The reference starts at
    the measured handover point, which differs by centimetres from run to run: drawn where it was flown, a path
    would seem to miss the one reference shown."""
    out = [_path(ep) for _, ep in runs]
    first = lambda sp: sp[np.isfinite(sp).all(axis=1)][:1]                  # noqa: E731
    o = first(out[0][2])
    return [(t, p + (o - first(sp) if len(o) and len(first(sp)) else 0.0), sp + (o - first(sp) if len(o) and len(first(sp)) else 0.0))
            for t, p, sp in out]


def _stopped(ep) -> bool:
    return ep.info["status"] in ("trip", "takeover")


def _check(runs):
    if not 1 <= len(runs) <= MAX_LINES:
        raise ValueError(f"{len(runs)} lines in one panel: 1 to {MAX_LINES}")


def _stop_mark(ax, *xy):
    ax.plot(*[[v] for v in xy], marker="X", ms=5.5, mfc=INK, mec="white", mew=0.7, ls="none", zorder=6)


def _handles(runs, ref: bool = True, stop: bool = False) -> list[Line2D]:
    out = [Line2D([], [], color=c, ls=ls, lw=1.2, label=text(lab)) for (lab, _), (c, ls, _) in zip(runs, LINES)]
    if ref:
        out.append(Line2D([], [], color=BAND, lw=3, label=word("ref")))
    if stop:
        out.append(Line2D([], [], marker="X", color=INK, mec="white", ls="none", ms=5.5, label=word("stop")))
    return out


def _ticks(n: int) -> MaxNLocator:
    return MaxNLocator(n, steps=[1, 2, 5, 10])


def _top_legend(fig, hs) -> float:
    """One legend above all panels, in as few rows as fit the width; returns where the panels may begin."""
    w, h = fig.get_size_inches() * fig.dpi
    for n in range(len(hs), 0, -1):
        leg = fig.legend(handles=hs, loc="upper center", ncols=n, bbox_to_anchor=(0.5, 1.0), columnspacing=1.3, handletextpad=0.5,
                         borderaxespad=0.1)
        box = leg.get_window_extent(fig.canvas.get_renderer())
        if box.width <= w or n == 1:
            return 1.0 - (box.height + 0.03 * fig.dpi) / h
        leg.remove()


def _metric_label(key: str) -> str:
    """Name and unit in two lines, the window in the second."""
    s, _ = labels.find_spec(key)
    a, sep, b = text(s.name).partition(" · " if _lang == "zh" else ", ")
    unit = f" [{s.unit}]" if s.unit else ""
    return f"{a}\n{b}{unit}" if sep else a + unit


def _clock(ax, label=True):
    ax.xaxis.set_major_locator(_ticks(7))
    ax.margins(x=0.01)
    if label:
        ax.set_xlabel(word("t"))
    else:
        ax.tick_params(labelbottom=False)


# ---------------------------------------------------------------- 3D

def _draw3d(ax, runs):
    paths = _paths(runs)
    allp = np.vstack([np.vstack([p, sp]) for _, p, sp in paths])
    allp = allp[np.isfinite(allp).all(axis=1)]
    lo, hi = allp.min(0), allp.max(0)
    mid, half = (lo + hi) / 2, np.maximum((hi - lo) / 2 * 1.12, [0.3, 0.3, 0.12])
    half[2] = max(half[2], 0.15 * max(half[:2]))
    lo, hi = mid - half, mid + half
    lo[2] -= 0.35 * half[2]                              # room between the path and its shadow on the floor
    ax.set(xlim=(lo[0], hi[0]), ylim=(hi[1], lo[1]), zlim=(lo[2], hi[2]))     # y inverted: a right-handed picture
    size = hi - lo
    ax.set_box_aspect((size[0], size[1], max(size[2], 0.45 * max(size[:2]))), zoom=1.06)
    ax.view_init(elev=24, azim=-58)
    ax.computed_zorder = False
    walls = ((0, lo[0]), (1, lo[1]), (2, lo[2]))         # the far sides as seen from there
    sp = paths[0][2]
    for k, v in walls:
        q = sp.copy(); q[:, k] = v
        ax.plot(*q.T, color=BAND, lw=0.7, zorder=1)
    for (_, p, _), (c, ls, _) in zip(paths, LINES):
        for k, v in walls:
            q = p.copy(); q[:, k] = v
            ax.plot(*q.T, color=c, lw=0.6, ls=ls, alpha=0.45, zorder=2)
    ax.plot(*sp.T, color=BAND, lw=3.2, zorder=3)
    for (_, ep), (_, p, _), (c, ls, _) in zip(runs, paths, LINES):
        ax.plot(*p.T, color=c, lw=1.1, ls=ls, zorder=5)
        if _stopped(ep):
            _stop_mark(ax, *p[-1])
    for a, key in ((ax.xaxis, "x"), (ax.yaxis, "y"), (ax.zaxis, "h")):
        a.set_major_locator(_ticks(4 if key != "h" else 3))
        a.set_pane_color((1, 1, 1, 0))
        a._axinfo["grid"].update(color=GRID, linewidth=0.5)
        a.line.set_color(INK2)
        a.line.set_linewidth(0.6)
    for ln in ax.lines:
        ln.set_clip_on(False)                            # the drawing may reach over the rectangle of its axes
    ax.tick_params(pad=-3, length=0)
    ax.set_xlabel(word("x"), labelpad=-4.5)
    ax.set_ylabel(word("y"), labelpad=-4.5)
    ax.set_zlabel(word("h"), labelpad=-7)


def _fence(ep):
    s = (ep.info.get("scenario") or {}).get("safety") or {}
    if s.get("fence_type") != "rect" or not s.get("fence_rect_m"):
        return None
    m = s.get("body_radius_m", 0.0) + s.get("fence_margin_m", 0.0)
    x0, x1, y0, y1 = s["fence_rect_m"]
    return x0 + m, x1 - m, y0 + m, y1 - m, s["alt_min_m"], s["alt_max_m"]


def path3d(runs, wide: bool = False):
    """runs: [(label, episode), ...]. The projections on the walls have the colour of the line, the reference
    is the light band. The height axis is stretched; its ticks say how much."""
    _check(runs)
    stop = any(_stopped(ep) for _, ep in runs)
    if not wide:
        fig = plt.figure(figsize=(COL, 2.5))
        ax = fig.add_axes((-0.05, 0.0, 0.99, 0.99), projection="3d")
        _draw3d(ax, runs)
        _top_legend(fig, _handles(runs, stop=stop))
        return fig
    h = 3.3
    fig = plt.figure(figsize=(PAGE, h))
    ax = fig.add_axes((-0.035, 0.04, 0.505, 0.9), projection="3d")
    _draw3d(ax, runs)
    top, side = fig.add_axes((0.565, 1.29 / h, 0.425, 1.73 / h)), fig.add_axes((0.565, 0.44 / h, 0.425, 0.76 / h))
    fence = _fence(runs[0][1])
    if fence:
        x0, x1, y0, y1, h0, h1 = fence
        for a, box in ((top, (x0, y0, x1 - x0, y1 - y0)), (side, (x0, h0, x1 - x0, h1 - h0))):
            a.add_patch(Rectangle(box[:2], *box[2:], fill=False, ec=INK2, lw=0.8, ls=(0, (6, 3)), zorder=1))
    for k, ((_, ep), (_, p, sp), (c, ls, _)) in enumerate(zip(runs, _paths(runs), LINES)):
        for a, j in ((top, 1), (side, 2)):
            if k == 0:
                a.plot(sp[:, 0], sp[:, j], color=BAND, lw=3)
            a.plot(p[:, 0], p[:, j], color=c, ls=ls, lw=1.0, zorder=4)
            if _stopped(ep):
                _stop_mark(a, p[-1, 0], p[-1, j])
    top.set_aspect("equal", adjustable="datalim")
    for a in (top, side):
        a.margins(0.04)
        a.yaxis.set_major_locator(_ticks(4))
    top.invert_yaxis()
    side.sharex(top)
    top.tick_params(labelbottom=False)
    top.set(ylabel=word("y")), side.set(ylabel=word("h"), xlabel=word("x"))
    fig.align_ylabels([top, side])
    hs = _handles(runs, stop=stop)
    if fence:
        hs.append(Line2D([], [], color=INK2, lw=0.8, ls=(0, (6, 3)), label=word("fence")))
    _top_legend(fig, hs)
    return fig


# ---------------------------------------------------------------- over time

_ERR = ("ex", "ey", "eh")


def _draw_errors(axs, runs):
    for (_, ep), (c, ls, _) in zip(runs, LINES):
        t, p, sp = _path(ep)
        for a, j in zip(axs, range(3)):
            a.plot(t, (p - sp)[:, j], color=c, ls=ls, lw=0.9)
            if _stopped(ep):
                _stop_mark(a, t[-1], (p - sp)[-1, j])
    for a, key in zip(axs, _ERR):
        a.axhline(0, color=INK2, lw=0.5, zorder=1)
        a.set_ylabel(word(key))
        a.yaxis.set_major_locator(_ticks(4))
        _clock(a, key == "eh")


def tracking(runs):
    """Left: position and reference; right: position minus reference. 7.16 in."""
    _check(runs)
    h = 3.3
    fig, axs = plt.subplots(3, 2, figsize=(PAGE, h), sharex=True)
    for k, ((_, ep), (t, p, sp), (c, ls, _)) in enumerate(zip(runs, _paths(runs), LINES)):
        for j, key in enumerate(("x", "y", "h")):
            a = axs[j, 0]
            if k == 0:
                a.plot(t, sp[:, j], color=BAND, lw=3)
            a.plot(t, p[:, j], color=c, ls=ls, lw=1.0, zorder=3)
            if _stopped(ep):
                _stop_mark(a, t[-1], p[-1, j])
            a.set_ylabel(word(key))
            a.yaxis.set_major_locator(_ticks(4))
            _clock(a, j == 2)
    _draw_errors(axs[:, 1], runs)
    top = _top_legend(fig, _handles(runs, stop=any(_stopped(ep) for _, ep in runs)))
    fig.align_ylabels()
    fig.tight_layout(pad=0.3, h_pad=0.5, w_pad=1.2, rect=(0, 0, 1, top))
    return fig


def errors(runs):
    """The error per axis. 3.5 in."""
    _check(runs)
    h = 2.7
    fig, axs = plt.subplots(3, 1, figsize=(COL, h), sharex=True)
    _draw_errors(axs, runs)
    stop = any(_stopped(ep) for _, ep in runs)
    top = _top_legend(fig, _handles(runs, ref=False, stop=stop)) if len(runs) > 1 or stop else 1.0
    fig.align_ylabels()
    fig.tight_layout(pad=0.3, h_pad=0.5, rect=(0, 0, 1, top))
    return fig


def control(runs):
    """Commanded roll, pitch and thrust as sent; with one run also its attitude and the hover thrust. 3.5 in."""
    _check(runs)
    h, one = 2.7, len(runs) == 1
    fig, axs = plt.subplots(3, 1, figsize=(COL, h), sharex=True)
    for (_, ep), (c, ls, _) in zip(runs, LINES):
        cmd, tab = E.commands(ep), ep.table
        for a, k in zip(axs, ("roll", "pitch", "thrust")):
            if one and k != "thrust":
                src = "t_" + k if tab["t_" + k].notna().any() else k
                a.plot(cmd.t, np.degrees(cmd[k]), color=c, lw=0.7)
                a.plot(tab.t, np.degrees(tab[src]), color=INK, lw=0.9, zorder=3)
            else:
                a.plot(cmd.t, cmd[k] if k == "thrust" else np.degrees(cmd[k]), color=c, ls=ls, lw=0.7)
    if one:
        hov, dash = E.hover_thrust(runs[0][1]), dict(color=INK2, lw=1.0, ls=(0, (6, 3)))
        axs[2].axhline(hov, zorder=3, **dash)
        unsent = runs[0][1].info["status"] == "shadow"
        hs = [Line2D([], [], color=LINES[0][0], lw=1.2, label=word("cmd_unsent" if unsent else "cmd")), Line2D([], [], color=INK, lw=1.2, label=word("actual")),
              Line2D([], [], label=word("hover", v=f"{hov:.3f}"), **dash)]
    else:
        hs = _handles(runs, ref=False)
    for a, k in zip(axs, ("roll", "pitch", "thrust")):
        a.set_ylabel(word(k))
        a.yaxis.set_major_locator(_ticks(4))
        _clock(a, k == "thrust")
    top = _top_legend(fig, hs)
    fig.align_ylabels()
    fig.tight_layout(pad=0.3, h_pad=0.5, rect=(0, 0, 1, top))
    return fig


def ages(ep):
    """How old the data of every step were, and the limits that stop the loop. 3.5 in. None: nothing to show."""
    s = (ep.info.get("scenario") or {}).get("safety") or {}
    cols = [(c, k, lim) for c, k, lim in (("att_age_ms", "att_age", s.get("att_timeout_s") or s.get("state_timeout_s")),
                                          ("mc_age_ms", "mocap_age", s.get("mocap_timeout_s")), ("echo_ms", "echo", s.get("echo_timeout_s")))
            if ep.table[c].max() > 0]                   # 0 all the time: a loop paced by the FC's own clock
    if not cols:
        return None
    h = 0.35 + 0.78 * len(cols)
    fig, axs = plt.subplots(len(cols), 1, figsize=(COL, h), sharex=True, squeeze=False)
    for a, (c, k, lim) in zip(axs[:, 0], cols):
        v = ep.table[c]
        a.plot(ep.table.t, v, color=LINES[0][0], lw=0.8)
        if lim:
            a.axhline(lim * 1e3, color=INK2, lw=1.0, ls=(0, (6, 3)))
            a.annotate(word("limit", v=f"{lim * 1e3:g} ms"), (0.01, lim * 1e3), xycoords=("axes fraction", "data"), xytext=(0, -2),
                       textcoords="offset points", ha="left", va="top", fontsize=plt.rcParams["legend.fontsize"])
        if _stopped(ep):
            _stop_mark(a, ep.table.t.iloc[-1], v.iloc[-1])
        a.set_ylim(0, 1.15 * max(v[np.isfinite(v)].max(), (lim or 0) * 1e3))
        a.set_ylabel(word(k))
        a.yaxis.set_major_locator(_ticks(3))
        _clock(a, k == cols[-1][1])
    fig.align_ylabels()
    fig.tight_layout(pad=0.3, h_pad=0.5)
    return fig


# ---------------------------------------------------------------- several controllers, several groups

def _row_dots(ax, y, vals, c, marker="o"):
    """Every run a dot, the mean a short bar."""
    v = np.asarray([x for x in vals if labels.is_num(x)], float)
    if not len(v):
        return
    off = (np.arange(len(v)) - (len(v) - 1) / 2) * min(0.14, 0.5 / len(v))
    ax.vlines(v.mean(), y - 0.36, y + 0.36, color=INK, lw=1.4, zorder=3)
    ax.plot(v, y + off, marker=marker, ms=4.6, mfc=c, mec="white", mew=0.6, ls="none", zorder=4)


def compare(groups, metrics=("move_rmse_m", "move_rmse_h_m", "move_rmse_v_m", "move_max_m")):
    """Several controllers (or conditions) on one task: 3D path and error over time of one run each, and every
    completed run as a dot. groups: [(label, episode shown, [metric dict of each completed run]), ...]. 7.16 in."""
    runs = [(g[0], g[1]) for g in groups]
    _check(runs)
    h = 3.7
    fig = plt.figure(figsize=(PAGE, h))
    ax = fig.add_axes((-0.035, 0.29, 0.5, 0.68), projection="3d")
    _draw3d(ax, runs)
    et = fig.add_axes((0.545, 0.47, 0.445, 0.43))
    for (_, ep), (c, ls, _) in zip(runs, LINES):
        t, p, sp = _path(ep)
        e = np.linalg.norm(p - sp, axis=1)
        et.plot(t, e, color=c, ls=ls, lw=1.0)
        if _stopped(ep):
            _stop_mark(et, t[-1], e[-1])
    et.set_ylim(bottom=0)
    et.set_ylabel(word("e3"))
    _clock(et)
    w, n = 0.985 / len(metrics), len(groups)
    for i, k in enumerate(metrics):
        a = fig.add_axes((0.018 + i * w, 0.145, w - 0.03, 0.165))
        for r, (g, (c, _, mk)) in enumerate(zip(groups, LINES)):
            _row_dots(a, n - 1 - r, [m.get(k) for m in g[2]], c, mk)
        a.set(ylim=(-0.6, n - 0.4), yticks=[])
        a.spines["left"].set_visible(False)
        vals = [m.get(k) for g in groups for m in g[2] if labels.is_num(m.get(k))]
        if vals:
            a.set_xlim(0, 1.12 * max(vals))
        a.xaxis.set_major_locator(_ticks(4))
        a.set_xlabel(_metric_label(k))
    hs = _handles(runs, stop=any(_stopped(ep) for _, ep in runs))
    for hd, _, (c, _, mk) in zip(hs, runs, LINES):
        hd.set(marker=mk, ms=4.2, mec="white", mew=0.5, mfc=c)
    hs.append(Line2D([], [], color=INK, marker="|", ls="none", ms=7, mew=1.4, label=word("mean")))
    _top_legend(fig, hs)
    return fig


def dots(rows, metrics, width: float = PAGE):
    """One panel per metric, one row per group. rows: [(label, n planned, [metric dict of each completed run])];
    the number of completed runs stands next to every row, so a group that did not fly is not mistaken for zero."""
    n = len(rows)
    size = plt.rcParams["ytick.labelsize"]
    names = [text(r[0]) for r in rows]
    lines = max(x.count("\n") + 1 for x in names)
    h = 0.75 + n * max(0.24, size / 72 * 1.35 * lines + 0.07)
    fig, axs = plt.subplots(1, len(metrics), figsize=(width, h), sharey=True, squeeze=False)
    for j, (a, k) in enumerate(zip(axs[0], metrics)):
        vals = []
        for r, (_, _, ms) in enumerate(rows):
            v = [m.get(k) for m in ms]
            vals += [x for x in v if labels.is_num(x)]
            _row_dots(a, n - 1 - r, v, LINES[0][0])
        a.set_xlim(0, 1.1 * max(vals) if vals and max(vals) > 0 else 1.0)
        a.xaxis.set_major_locator(_ticks(4))
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0)
        a.grid(axis="y", visible=False)
        a.set_xlabel(_metric_label(k))
        if j == len(metrics) - 1:
            for r, (_, planned, ms) in enumerate(rows):
                a.annotate(word("flown_of", k=len(ms), n=planned), (1.02, n - 1 - r), xycoords=("axes fraction", "data"), va="center",
                           fontsize=size, color=INK2 if len(ms) == planned else INK)
    axs[0][0].set_yticks(range(n)[::-1], names)
    axs[0][0].tick_params(axis="y", labelcolor=INK)
    axs[0][0].set_ylim(-0.6, n - 0.4)
    hs = [Line2D([], [], color=LINES[0][0], marker="o", ls="none", ms=4.6, mec="white", label=word("one")),
          Line2D([], [], color=INK, marker="|", ls="none", ms=7, mew=1.4, label=word("mean"))]
    top = _top_legend(fig, hs)
    fig.tight_layout(pad=0.3, w_pad=1.0, rect=(0, 0, 0.995, top))
    return fig
