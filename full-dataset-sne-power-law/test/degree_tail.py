"""Discrete degree-tail fits for the four full-corpus similarity graphs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import load_npz
from scipy.special import log_ndtr, zeta
from scipy.stats import beta, norm


HERE = Path(__file__).resolve().parent
DATA = HERE.parent
GRAPHS = {
    "SNE k=6": "graphs/k006.npz",
    "SNE k=5": "graphs/k005.npz",
    "SNE k=7": "graphs/k007.npz",
    "Euclidean k=5": "matrices/sne_fixed_edges_k005.npz",
}
MIN_TAIL = 50


def degree_counts(path):
    graph = load_npz(DATA / path).tocsr()
    graph.sum_duplicates()
    graph.eliminate_zeros()
    assert graph.shape == (55607, 55607) and not graph.diagonal().any()
    assert np.all(graph.data > 0) and (graph != graph.T).nnz == 0
    counts = np.bincount(np.diff(graph.indptr))
    if path == GRAPHS["SNE k=6"]:
        table = np.genfromtxt(DATA / "degree_k6_histogram.csv", delimiter=",", names=True)
        reference = np.zeros_like(counts)
        reference[table["degree"].astype(int)] = table["node_count"].astype(int)
        np.testing.assert_array_equal(counts, reference)
    return counts


def fit_power(counts):
    """Minimize discrete KS over observed cutoffs, with zeta MLE at each."""
    degree = np.flatnonzero(counts)
    freq = counts[degree]
    sizes = np.cumsum(freq[::-1])[::-1]
    eligible = (sizes >= MIN_TAIL) & (degree < degree[-1])
    cuts, n = degree[eligible], sizes[eligible]
    mean_log = np.cumsum((freq * np.log(degree))[::-1])[::-1][eligible] / n
    alpha = 1 + 1 / (mean_log - np.log(cuts - 0.5))
    for _ in range(12):
        h = 0.0001 * alpha
        logz = np.log(zeta(alpha, cuts))
        plus = np.log(zeta(alpha + h, cuts))
        minus = np.log(zeta(alpha - h, cuts))
        score = (plus - minus) / (2 * h) + mean_log
        curvature = (plus + minus - 2 * logz) / h**2
        step = score / curvature
        alpha -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    if not np.all(np.isfinite(alpha)) or np.max(np.abs(score)) > 1e-7:
        raise ArithmeticError("Discrete MLE failed to converge")
    # CDF jumps at observations. Check both sides to include unobserved degrees.
    points = np.unique(np.r_[degree, degree + 1])
    survival_counts = np.r_[sizes, 0][np.searchsorted(degree, points)]
    model = zeta(alpha[:, None], points) / zeta(alpha, cuts)[:, None]
    discrepancy = np.abs(model - survival_counts / n[:, None])
    ks = np.max(np.where(points >= cuts[:, None], discrepancy, 0), axis=1)
    best = np.argmin(ks)
    return int(cuts[best]), float(alpha[best]), float(ks[best]), int(n[best])


def bootstrap(counts, fit, repetitions, rng):
    cut, alpha, observed_ks, n = fit
    body = counts[:cut]
    # Multinomial categories are empirical body degrees and one pooled tail.
    probabilities = np.r_[body, n] / counts.sum()
    denominator = zeta(alpha, cut)
    exceed = 0
    for _ in range(repetitions):
        sample = rng.multinomial(counts.sum(), probabilities)
        uniforms = rng.random(sample[-1])
        upper = 2 * cut
        while 1 - zeta(alpha, upper + 1) / denominator <= uniforms.max():
            upper *= 2
        cdf = 1 - zeta(alpha, np.arange(cut + 1, upper + 2)) / denominator
        tail = cut + np.searchsorted(cdf, uniforms, side="right")
        simulated = np.bincount(tail)
        simulated[:cut] += sample[:-1]
        exceed += fit_power(simulated)[2] >= observed_ks
    return int(exceed)


def compare_models(counts, fit):
    cut, alpha, _, n = fit
    d = np.flatnonzero(counts[cut:]) + cut
    freq = counts[d]
    power_ll = -alpha * np.log(d) - np.log(zeta(alpha, cut))
    excess = np.average(d - cut, weights=freq)
    rate = np.log1p(1 / excess)
    exp_ll = np.log(-np.expm1(-rate)) - rate * (d - cut)

    # Round a continuous lognormal to the nearest integer and condition on D >= cut.
    def lognormal_ll(theta):
        mu, log_sigma = theta
        sigma = np.exp(log_sigma)
        left = log_ndtr((mu - np.log(d - 0.5)) / sigma)
        right = log_ndtr((mu - np.log(d + 0.5)) / sigma)
        with np.errstate(divide="ignore"):
            return left + np.log(-np.expm1(right - left)) - log_ndtr(
                (mu - np.log(cut - 0.5)) / sigma)

    def objective(theta):
        return -np.average(lognormal_ll(theta), weights=freq)

    attempts = [minimize(objective, [mu, -0.5], method="Nelder-Mead",
                         options={"maxiter": 2500, "xatol": 1e-8, "fatol": 1e-12})
                for mu in (0, np.log(cut))]
    solution = min((a for a in attempts if a.success), key=lambda a: a.fun)
    mu, log_sigma = solution.x
    comparisons = {}
    for name, ll in [("exponential", exp_ll), ("lognormal", lognormal_ll(solution.x))]:
        delta = power_ll - ll
        ratio = np.dot(freq, delta)
        variance = np.average((delta - ratio / n)**2, weights=freq)
        comparisons[name + "_R"] = ratio
        if name == "exponential":
            comparisons["exponential_vuong_p"] = 2 * norm.sf(abs(ratio) / np.sqrt(n * variance))
    return dict(exp_rate=rate, lognormal_mu=mu, lognormal_sigma=np.exp(log_sigma), **comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    seeds = np.random.SeedSequence(args.seed).spawn(len(GRAPHS))
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
    rows = []
    for (name, path), seed, ax in zip(GRAPHS.items(), seeds, axes.flat):
        counts = degree_counts(path)
        fit = fit_power(counts)
        cut, alpha, ks, n = fit
        models = compare_models(counts, fit)
        hits = bootstrap(counts, fit, args.bootstrap, np.random.default_rng(seed))
        p = (hits + 1) / (args.bootstrap + 1)
        low = beta.ppf(0.025, hits, args.bootstrap - hits + 1) if hits else 0
        high = beta.ppf(0.975, hits + 1, args.bootstrap - hits) if hits < args.bootstrap else 1
        fraction = n / counts.sum()
        rows.append(dict(graph=name, file=path, nodes=counts.sum(),
                         edges=np.dot(np.arange(len(counts)), counts) // 2,
                         max_degree=len(counts)-1, xmin=cut, alpha=alpha, tail_n=n,
                         tail_fraction=fraction, KS=ks, bootstrap_exceed=hits,
                         bootstrap_B=args.bootstrap, seed=args.seed, p=p,
                         mc_low=low, mc_high=high, **models))
        print(name, rows[-1], flush=True)
        degrees = np.flatnonzero(counts)
        empirical = np.cumsum(counts[::-1])[::-1] / counts.sum()
        x = np.arange(cut, len(counts) + 1)
        ax.loglog(degrees, empirical[degrees], "o", ms=3.5, color="#263553", label="Observed")
        ax.plot(x, fraction*zeta(alpha, x)/zeta(alpha, cut), color="#c14f23", label="Power law")
        mu, sigma = models["lognormal_mu"], models["lognormal_sigma"]
        log_survival = log_ndtr((mu-np.log(x-0.5))/sigma) - log_ndtr((mu-np.log(cut-0.5))/sigma)
        ax.plot(x, fraction*np.exp(log_survival), "--", color="#087d74", label="Lognormal")
        ax.plot(x, fraction*np.exp(-models["exp_rate"]*(x-cut)), ":", color="#7953a8", label="Exponential")
        ax.axvline(cut, color="0.65", lw=1, zorder=0)
        ax.set_title(f"{name}   |   cutoff {cut}, bootstrap p = {p:.4f}", fontsize=11)
        ax.set_xlabel("Undirected degree d")
        ax.set_ylabel("Fraction with degree ≥ d")
        ticks = [v for v in (degrees[0], 10, 20, 30, 40, 60, 80) if v <= x[-1]]
        ax.set_xticks(ticks, labels=[str(v) for v in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(alpha=0.2)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(HERE / "degree_ccdf.png", dpi=200)
    plt.close(fig)
    with (HERE / "fits.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
