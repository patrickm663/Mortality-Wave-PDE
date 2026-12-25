"""Frequency of each selected monomial by sex, with unanimous selections."""
import numpy as np
from make_figures import plt, PLOT_DIR, CRIMSON, NAVY
from summarise_ude import TERMS, read


def plot():
    data = read("ude_stability")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    labels = (r"$z$", r"$s$", r"$z^2$", r"$zs$", r"$s^2$", r"$z^3$",
              r"$z^2s$", r"$zs^2$", r"$s^3$")
    y = np.arange(8, -1, -1)
    for ax, field, title in zip(axes, ("v", "r"), ("Velocity correction", "Reaction correction")):
        for sex, colour, offset in (("Female", CRIMSON, 0.16), ("Male", NAVY, -0.16)):
            rows = [r for r in data if r["sex"] == sex and r["field"] == field]
            assert len(rows) == 21
            counts = np.array([[int(r[t]) for t in TERMS] for r in rows])
            any_start = (counts > 0).sum(axis=0)
            all_starts = (counts == 3).sum(axis=0)
            ax.barh(y+offset, any_start, height=0.28, color=colour, alpha=0.20)
            ax.barh(y+offset, all_starts, height=0.28, color=colour, label=sex)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xticks([0, 3, 6, 9, 12, 15, 18, 21])
        ax.set_xlim(0, 21)
        ax.set_title(title)
        ax.set_xlabel("Countries selecting the term")
    axes[0].legend(loc="lower right")
    fig.savefig(PLOT_DIR/"fig9_ude_terms.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plot()
