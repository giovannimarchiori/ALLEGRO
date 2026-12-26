#!/usr/bin/env python3

# -------------------------------------------------------------------------------------------
#
# plot_paper.py
#
# Energy resolution vs energy of the calibrated clusters for one or more detector variants (e.g. LAr/Pb and
# LKr/W), with the fits a/sqrt(E) (+) c (or noise/E (+) a/sqrt(E) (+) c), from the files
# <label><suffix>_with_fitparams.json written by test_calibration.py (or calibration_with_fitparams.json of the
# workflow).
#
# Examples:
#   python plot_paper.py --json data/EMB_calo_wo_noise_LArPb_with_fitparams.json --label "LAr/Pb" \
#       --json data/EMB_calo_topo_wo_noise_LKrW_with_fitparams.json --label "LKr/W" \
#       --style allegro --emin 1 -o energy_resolution_caloclusters_barrel.pdf
#
# --style allegro uses the ALLEGRO plot style (../plot_style); --emin drops the points below a given energy and
# fits the resolution again on the other points (the fits stored in the files use all the points).
#
# Author: Giovanni Marchiori (giovanni.marchiori@cern.ch)
#
# -------------------------------------------------------------------------------------------

import os
import sys
import json
import argparse
import itertools
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import ticker

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils'))
import mva_tools  # noqa: E402

DEFAULT_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans"],   # falls back if not available
    "font.size": 14,                    # global base size
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "legend.title_fontsize": 13,
}
mpl.rcParams.update(DEFAULT_RC)

MARKERS = ["o", "s", "^", "D", "v", "P"]


def resol_curve_no_noise(E, a, c):
    """
    Resolution in percent:
        sigma/E = a/sqrt(E) ⊕ c
    E in GeV
    """
    return np.sqrt((a / np.sqrt(E))**2 + c**2)


def resol_curve(E, noise, a, c):
    """
    Resolution in percent:
        sigma/E = noise/E ⊕ a/sqrt(E) ⊕ c
    E in GeV
    """
    return np.sqrt((noise / E)**2 + (a / np.sqrt(E))**2 + c**2)


def fit_curve(E, fit):
    return resol_curve_no_noise(E, *fit) if len(fit) == 2 else resol_curve(E, *fit)


def fit_label(fit):
    # a noise term compatible with zero is not written
    if len(fit) == 2 or abs(fit[0]) < 0.0005:
        return rf"{fit[-2]:.1f}%/$\sqrt{{E}}$ $\oplus$ {fit[-1]:.1f}%"
    return (rf"{fit[0]:.3f}/E $\oplus$ {fit[1]:.1f}%/$\sqrt{{E}}$"
            rf" $\oplus$ {fit[2]:.1f}%")


def load_series(fname, collection, emin=None):
    """Energies (GeV), resolutions and their errors (%) and fit parameters of one collection in one file.
    With emin (GeV), only the points at E >= emin, fitted again with a/sqrt(E) (+) c"""
    with open(fname) as f:
        data = json.load(f)
    if collection not in data["resolutions_cal"]:
        raise SystemExit(f"{fname}: no collection '{collection}'. Available: {list(data['resolutions_cal'])}")
    s = {
        "E": np.asarray(data["energies"], dtype=float) / 1000.0,  # MeV -> GeV
        "R": np.asarray(data["resolutions_cal"][collection], dtype=float),
        "err": np.asarray(data["resolutions_cal_err"][collection], dtype=float),
        "fit": data["fitparams"][collection],
    }
    if emin is not None:
        keep = s["E"] >= emin
        for k in ("E", "R", "err"):
            s[k] = s[k][keep]
        if keep.sum() < 3:
            raise SystemExit(f"{fname}: only {keep.sum()} points with E >= {emin:g} GeV, cannot fit")
        popts, perr = mva_tools.fit_resolution(s["E"], s["R"], s["err"], noise=False)
        s["fit"] = [float(v) for v in popts]
        print(f"{fname}: {keep.sum()} points with E >= {emin:g} GeV, fit a = {popts[0]:.3f} +- {perr[0]:.3f} %, "
              f"c = {popts[1]:.3f} +- {perr[1]:.3f} %")
    return s


def plot_default(series, labels, xfit, showfit, outpath):
    """Resolution vs energy for all series, with or without the fitted curves."""
    plt.figure(figsize=(8, 6))
    handles = []
    for s, label, marker in zip(series, labels, itertools.cycle(MARKERS)):
        eb = plt.errorbar(s["E"], s["R"], yerr=s["err"], fmt=marker, label=label, ms=8)
        handles.append(eb)
        if showfit:
            line, = plt.plot(xfit, fit_curve(xfit, s["fit"]), linewidth=2, label=fit_label(s["fit"]),
                             color=eb[0].get_color())
            handles.append(line)
    plt.xscale("log")
    plt.grid(True, which="both", alpha=0.3)
    plt.xlabel(r"$E$ [GeV]")
    plt.ylabel("Resolution [%]")
    plt.legend(handles=handles)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def plot_allegro(series, labels, xfit, showfit, outpath, info):
    """Same plot in the ALLEGRO style (../plot_style): style colours and markers, fit curves in the colour of
    their points with the style line styles, grid in x and y, 'ALLEGRO Simulation' label, info text top left and
    legend top right, with room left above the points for both"""
    try:
        from allegro_style import mpl as amp
    except ImportError:
        sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plot_style'))
        from allegro_style import mpl as amp
    amp.use()
    fig, ax = plt.subplots()
    handles = []
    for i, (s, label) in enumerate(zip(series, labels)):
        handles.append(ax.errorbar(s["E"], s["R"], yerr=s["err"], linestyle="none", label=label,
                                   **amp.points(i)))
        if showfit:
            handles += ax.plot(xfit, fit_curve(xfit, s["fit"]), label=fit_label(s["fit"]), **amp.line(i))
    ax.set_xscale("log")
    emin = min(s["E"].min() for s in series)
    emax = max(s["E"].max() for s in series)
    ax.set_xlim(0.7 * emin, 1.4 * emax)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(0, 1.65 * max(np.max(s["R"] + s["err"]) for s in series))
    ax.set_xlabel(r"$E$ [GeV]")
    ax.set_ylabel("Resolution [%]")
    ax.set_axisbelow(True)
    ax.grid(True, which="both", color="#d9d9d9", linewidth=0.5)
    amp.label(ax)
    amp.info(ax, process=info)
    # left-aligned so that the fit formulas fit inside the frame
    amp.legend(ax, x=0.5, align="left", handles=handles)
    fig.savefig(outpath)
    plt.close(fig)
    mpl.rcParams.update(mpl.rcParamsDefault)
    mpl.rcParams.update(DEFAULT_RC)


def main():
    parser = argparse.ArgumentParser(description="Energy resolution vs energy of the calibrated clusters, from the "
                                                 "*_with_fitparams.json files of test_calibration.py")
    parser.add_argument("--json", action="append",
                        help="*_with_fitparams.json file; repeat it for several files (overrides --json1/--json2)")
    parser.add_argument("--label", action="append",
                        help="label of the file given with --json, in the same order")
    parser.add_argument("--json1", default="EMB_calo_topo_wo_noise_with_fitparams.json",
                        help="First *_with_fitparams.json file")
    parser.add_argument("--json2", default="EMB_calo_topo_wo_noise_with_fitparams_LKrW.json",
                        help="Second *_with_fitparams.json file")
    parser.add_argument("--label1", default="LAr/Pb", help="Label for 1st dataset")
    parser.add_argument("--label2", default="LKr/W", help="Label for 2nd dataset")
    parser.add_argument("--collection", default="EMBCaloClusters",
                        help="Cluster collection to plot (EMBCaloClusters, EMBCaloTopoClusters, ...)")
    parser.add_argument("--emin", type=float, default=None,
                        help="drop the points below this energy (GeV) and fit a/sqrt(E) (+) c on the others")
    parser.add_argument("--style", choices=["default", "allegro"], default="default",
                        help="'allegro': ALLEGRO plot style of ../plot_style (or of allegro_style in PYTHONPATH)")
    parser.add_argument("--info", default="Single photons, ECAL barrel",
                        help="text at the top left of the plot with --style allegro ('\\n' for a new line)")
    parser.add_argument("--no-fit", action="store_true", help="do not draw the fitted curves")
    parser.add_argument("--outdir", default="plots", help="output directory")
    parser.add_argument("-o", "--output", default="comparison.pdf", help="output file name")
    args = parser.parse_args()

    if args.json:
        files = args.json
        labels = list(args.label or [])
        labels += [os.path.basename(f) for f in files[len(labels):]]
    else:
        files = [args.json1, args.json2]
        labels = [args.label1, args.label2]
    series = [load_series(f, args.collection, args.emin) for f in files]

    xfit = np.geomspace(min(s["E"].min() for s in series), max(s["E"].max() for s in series), 500)
    os.makedirs(args.outdir, exist_ok=True)
    outpath = os.path.join(args.outdir, args.output)
    if args.style == "allegro":
        plot_allegro(series, labels, xfit, not args.no_fit, outpath, args.info.replace("\\n", "\n"))
    else:
        plot_default(series, labels, xfit, not args.no_fit, outpath)
    print(f"Saved {outpath}")


if __name__ == "__main__":
    main()
