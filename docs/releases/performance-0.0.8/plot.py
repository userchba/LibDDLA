"""Validate the published rows, print the tables and regenerate the figure."""
import csv
import math
from pathlib import Path
from statistics import geometric_mean, mean, median

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

HERE = Path(__file__).resolve().parent
PLATFORMS = {"HIP": ("gfx906", 6.9632, 5.117), "CUDA": ("V100", 7.8336, 7.746)}
SIZES = list(range(128, 1025, 128))
ERRORS = ("eigenvalue_error", "residual", "orthogonality")


def rows(name):
    with (HERE / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def summarize():
    runs = {}
    worst = {}
    shapes = [(n, 32, n // 4) for n in SIZES] + [(536, 32, 154), (536, 64, 154)]
    for row in rows("batched.csv"):
        platform, kind, rev = row["platform"], row["type"], row["revision"]
        stage = int(row["round"])
        assert 1 <= stage <= 4
        assert rev == ("9ab0c45" if stage in (1, 4) else "5aedfae")
        key = (platform, kind, int(row["n"]), int(row["batch"]), int(row["nev"]))
        group = runs.setdefault(key, {})
        times = [float(row[f"ms{i}"]) for i in range(1, 6)]
        assert stage not in group and all(math.isfinite(t) and t > 0 for t in times)
        group[stage] = median(times)
        for name in ERRORS:
            x = float(row[name])
            assert 0 <= x < 1e-10
            k = platform, kind, rev, name
            worst[k] = max(x, worst.get(k, 0))
    assert set(runs) == {(p, t, *s) for p in PLATFORMS for t in "DZ" for s in shapes}

    summary = {}
    for p, (_, peak, dgemm) in PLATFORMS.items():
        for t in "DZ":
            print(f"\n{p} {t}   n  batch  nev     base ms   new ms  speedup   TF/s   %peak   %DGEMM")
            ratios = []
            separated = 0
            for n, b, k in shapes:
                group = runs[p, t, n, b, k]
                separated += max(group[2], group[3]) < min(group[1], group[4])
                old = mean([group[1], group[4]])
                new = mean([group[2], group[3]])
                rate = (8 if t == "D" else 32) / 3 * b * n**3 / (new * 1e9)
                ratio = old / new
                if n in SIZES:
                    ratios.append(ratio)
                summary[p, t, n, b] = (ratio, rate / peak)
                print(f"{n:9} {b:5} {k:4} {old:11.3f} {new:8.3f} {ratio:8.3f}"
                      f" {rate:7.3f} {100 * rate / peak:7.2f} {100 * rate / dgemm:8.2f}")
            print(f"Both candidate medians below both baseline medians: {separated}/{len(shapes)}")
            print(f"Geometric mean over the fixed-batch sweep: {geometric_mean(ratios):.3f}")
            for rev in ("9ab0c45", "5aedfae"):
                print(rev, *(f"{worst[p, t, rev, name]:.3e}" for name in ERRORS))
    return summary


def distributed():
    groups = {}
    for row in rows("distributed.csv"):
        key = row["operation"], int(row["n"]), row["k"], int(row["calls"])
        stage = int(row["round"])
        assert 1 <= stage <= 4 and key[-1] in (5, 15)
        baseline_rounds = (1, 4) if key[-1] == 5 else (2, 3)
        expected = "v0.0.7" if stage in baseline_rounds else "528c7c1+version"
        assert row["revision"] == expected
        group = groups.setdefault(key, {})
        ms = float(row["median_ms"])
        assert math.isfinite(ms) and ms > 0 and stage not in group
        assert 0 <= float(row["max_error"]) < 1e-9
        group[stage] = ms
    assert len(groups) == 7
    for key, group in groups.items():
        assert set(group) == {1, 2, 3, 4}
        old, new = mean([group[1], group[4]]), mean([group[2], group[3]])
        if key[-1] == 15:
            old, new = new, old
        print(key, f"{old:.3f} -> {new:.3f} ms, {100 * (new / old - 1):+.2f}%")


def plot(summary):
    ink, muted = "#142f46", "#456176"
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.1), sharex=True, sharey="row")
    fig.subplots_adjust(left=.087, right=.969, top=.78, bottom=.125, wspace=.10, hspace=.28)
    fig.text(.035, .937, "Batched eigensolvers on one device", color=ink, size=19, weight="bold")
    fig.text(.035, .886, "32 matrices per call   /   First n/4 eigenvectors   /   FP64   /   Automatic dispatch",
             size=11, color=muted)
    for col, (p, (model, _, _)) in enumerate(PLATFORMS.items()):
        top, bottom = axes[:, col]
        top.set_title(f"{p}   ·   {model}", color=ink, size=13, pad=11, weight="bold")
        top.axhline(1, lw=1.2, color="#8596a2", ls="--")
        for t, name, color, marker in [("D", "Real", "#006e78", "o"), ("Z", "Complex", "#b34718", "s")]:
            for index, ax in enumerate((top, bottom)):
                y = [summary[p, t, n, 32][index] for n in SIZES]
                ax.plot(SIZES, y, color=color, lw=2.25, marker=marker, ms=6, label=name,
                        markeredgecolor="white", markeredgewidth=.9)
        for ax in (top, bottom):
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce4eb", lw=.85)
            ax.tick_params(length=0, colors=muted, pad=5)
            ax.set_xticks(SIZES)
        bottom.set_xlabel("Matrix order n", color=muted, labelpad=8)
    axes[0, 0].set_ylabel("Speedup over 9ab0c45", color=ink, labelpad=10)
    axes[1, 0].set_ylabel("Modeled rate / FP64 peak", color=ink, labelpad=10)
    axes[0, 0].yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}×"))
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0, 0].set_ylim(.95, max(1.8, axes[0, 0].get_ylim()[1]))
    axes[1, 0].set_ylim(0, max(.14, axes[1, 0].get_ylim()[1]))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=2,
               bbox_to_anchor=(.965, .975), frameon=False, labelcolor=ink, fontsize=11)
    fig.text(.035, .022, "Above 1× is faster. Bottom panels show the candidate rate under a fixed work model independent of nev.",
             size=10, color=muted)
    fig.savefig(HERE / "batched.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(summarize())
    distributed()
