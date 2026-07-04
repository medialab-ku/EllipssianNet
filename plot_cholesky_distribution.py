import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from argparse import ArgumentParser


def k_formatter(x, pos):
    if x == 0:
        return "0"
    return f"{int(x / 1000)}k"


def reverse_log_norm(a_log, b_norm, c_log):
    """Reverse the log1p normalization to recover raw Cholesky values."""
    a = np.expm1(a_log)
    c = np.expm1(c_log)
    b = np.sign(b_norm) * np.expm1(np.abs(b_norm))
    return a, b, c


def collect_values(dataset_dir, n_files=100):
    files = sorted(os.listdir(dataset_dir))[:n_files]
    a_log_all, b_norm_all, c_log_all = [], [], []
    a_all, b_all, c_all = [], [], []
    for f in files:
        d = np.load(os.path.join(dataset_dir, f))
        a_log_all.append(d[0].flatten())
        b_norm_all.append(d[1].flatten())
        c_log_all.append(d[2].flatten())
    a_log_all = np.concatenate(a_log_all)
    b_norm_all = np.concatenate(b_norm_all)
    c_log_all = np.concatenate(c_log_all)

    a_all, b_all, c_all = reverse_log_norm(a_log_all, b_norm_all, c_log_all)
    return (a_all, b_all, c_all), (a_log_all, b_norm_all, c_log_all)


def plot_single_histogram(values, out_path, color='steelblue', xlim=None):
    plt.rcParams.update({'font.size': 16, 'font.family': 'Times New Roman', 'mathtext.fontset': 'stix'})
    fig, ax = plt.subplots(figsize=(5, 4))
    hist_range = xlim if xlim is not None else None
    ax.hist(values, bins=200, range=hist_range, color=color, edgecolor='none')
    ax.yaxis.set_major_formatter(FuncFormatter(k_formatter))
    ax.grid(True, alpha=0.3)
    if xlim is not None:
        ax.set_xlim(xlim)
    fig.subplots_adjust(left=0.17, right=0.83, top=0.95, bottom=0.12)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_combined_histograms(values_list, out_path, color='steelblue', xlims=None, titles=None):
    plt.rcParams.update({'font.size': 16, 'font.family': 'Times New Roman', 'mathtext.fontset': 'stix'})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for i, (ax, v) in enumerate(zip(axes, values_list)):
        xlim = xlims[i] if xlims is not None else None
        hist_range = xlim if xlim is not None else None
        ax.hist(v, bins=200, range=hist_range, color=color, edgecolor='none')
        ax.yaxis.set_major_formatter(FuncFormatter(k_formatter))
        ax.grid(True, alpha=0.3)
        if xlim is not None:
            ax.set_xlim(xlim)
        if titles is not None:
            ax.set_title(titles[i], fontsize=30)
    fig.subplots_adjust(left=0.06, right=0.94, top=0.88, bottom=0.12, wspace=0.3)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--dataset_dir', type=str,
                        default=os.path.expanduser("~/work/dataset/voronoi_revision_60K/cov_cholesky_norm"))
    parser.add_argument('--n_files', type=int, default=100)
    parser.add_argument('--out_prefix', type=str, default="cholesky_hist")
    parser.add_argument('--raw_color', type=str, default="steelblue")
    parser.add_argument('--log_color', type=str, default="darkorange")
    args = parser.parse_args()

    print(f"Loading {args.n_files} files from {args.dataset_dir}")
    (a, b, c), (a_log, b_norm, c_log) = collect_values(args.dataset_dir, args.n_files)

    print(f"raw   a: {a.min():.2f} ~ {a.max():.2f}")
    print(f"raw   b: {b.min():.2f} ~ {b.max():.2f}")
    print(f"raw   c: {c.min():.2f} ~ {c.max():.2f}")
    print(f"log   a: {a_log.min():.4f} ~ {a_log.max():.4f}")
    print(f"log   b: {b_norm.min():.4f} ~ {b_norm.max():.4f}")
    print(f"log   c: {c_log.min():.4f} ~ {c_log.max():.4f}")

    # Match x-axis max between a and c (both raw and log)
    raw_ac_max = max(a.max(), c.max())
    raw_ac_xlim = (0, raw_ac_max)
    log_ac_xlim = (0, 6.2)

    # Symmetric x-axis around 0 for b (both raw and log)
    raw_b_abs = max(abs(b.min()), abs(b.max()))
    log_b_abs = max(abs(b_norm.min()), abs(b_norm.max()))
    raw_b_xlim = (-raw_b_abs, raw_b_abs)
    log_b_xlim = (-log_b_abs, log_b_abs)

    plot_single_histogram(a,      f"{args.out_prefix}_raw_a.png", color=args.raw_color, xlim=raw_ac_xlim)
    plot_single_histogram(b,      f"{args.out_prefix}_raw_b.png", color=args.raw_color, xlim=raw_b_xlim)
    plot_single_histogram(c,      f"{args.out_prefix}_raw_c.png", color=args.raw_color, xlim=raw_ac_xlim)

    plot_single_histogram(a_log,  f"{args.out_prefix}_log_a.png", color=args.log_color, xlim=log_ac_xlim)
    plot_single_histogram(b_norm, f"{args.out_prefix}_log_b.png", color=args.log_color, xlim=log_b_xlim)
    plot_single_histogram(c_log,  f"{args.out_prefix}_log_c.png", color=args.log_color, xlim=log_ac_xlim)

    plot_combined_histograms(
        values_list=[a, b, c],
        out_path=f"{args.out_prefix}_raw_combined.png",
        color=args.raw_color,
        xlims=[raw_ac_xlim, raw_b_xlim, raw_ac_xlim],
        titles=[r"$a$", r"$b$", r"$c$"],
    )

    plot_combined_histograms(
        values_list=[a_log, b_norm, c_log],
        out_path=f"{args.out_prefix}_log_combined.png",
        color=args.log_color,
        xlims=[log_ac_xlim, log_b_xlim, log_ac_xlim],
        titles=[r"$\tilde{a}$", r"$\tilde{b}$", r"$\tilde{c}$"],
    )
