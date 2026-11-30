"""Simulated arrays for the estimator tests, built directly with numpy (no simulator layers).

Genotypes are dosages of allele "A"; LD comes from a latent Gaussian AR(1) process within
blocks of adjacent sites, thresholded at each site's allele frequency (two haplotypes summed).
"""

from __future__ import annotations

import numpy as np

from popstatgensim.cohort import GRM, LDBlocks, SumStats


def genotypes(rng, n, m, *, block=None, rho=0.0, freq_range=(0.05, 0.5)):
    """(n, m) int dosages and the (m,) allele frequencies used to draw them.

    ``rho`` is the latent correlation of each site with the previous one: a scalar, or an (m,)
    array for LD that varies along the genome (see :func:`varying_rho`); ``block`` restarts the
    process every ``block`` sites (no LD across blocks, e.g. chromosomes).
    """
    p = rng.uniform(*freq_range, m)
    rho = np.broadcast_to(np.asarray(rho, dtype=np.float64), (m,))
    if np.all(rho == 0.0):
        return rng.binomial(2, p, (n, m)).astype(np.int8), p
    block = block or m
    hap = np.empty((2, n, m), dtype=np.int8)
    thr = _norm_ppf(p)
    for h in range(2):
        z = np.empty((n, m))
        for start in range(0, m, block):
            z[:, start] = rng.standard_normal(n)
            for j in range(start + 1, min(m, start + block)):
                z[:, j] = rho[j] * z[:, j - 1] + np.sqrt(1 - rho[j] ** 2) * rng.standard_normal(n)
        hap[h] = z < thr
    return (hap[0] + hap[1]).astype(np.int8), p


def varying_rho(m, period=600, high=0.97):
    """(m,) latent correlations cycling between 0 (no LD) and ``high`` along the genome, so LD
    Scores vary from site to site (what identifies the LDSC intercept)."""
    return high * 0.5 * (1 - np.cos(2 * np.pi * np.arange(m) / period))


def _norm_ppf(p):
    from scipy.special import ndtri

    return ndtri(p)


def standardize(G, p=None):
    """(x - 2p) / sqrt(2p(1-p)), with in-sample p by default; monomorphic columns set to 0."""
    G = np.asarray(G, dtype=np.float64)
    p = G.mean(axis=0) / 2 if p is None else p
    sd = np.sqrt(2 * p * (1 - p))
    X = np.where(sd > 0, (G - 2 * p) / np.where(sd > 0, sd, 1), 0.0)
    return X


def grm(X, label="snp"):
    """GRM record K = X X' / m."""
    return GRM(X @ X.T / X.shape[1], X.shape[1], label=label)


def phenotype(rng, Xs, variances, var_e):
    """y = sum_k X_k beta_k + e with beta_k ~ N(0, v_k / m_k): Cov(y) = sum v_k K_k + var_e I."""
    n = Xs[0].shape[0]
    y = rng.normal(0, np.sqrt(var_e), n)
    for X, v in zip(Xs, variances):
        y += X @ rng.normal(0, np.sqrt(v / X.shape[1]), X.shape[1])
    return y


def sumstats(G, y, site=None, chrom=None):
    """Per-site OLS of y on the dosage with an intercept, computed directly."""
    G = np.asarray(G, dtype=np.float64)
    n, m = G.shape
    Gc = G - G.mean(axis=0)
    yc = y - y.mean()
    ss = np.sum(Gc * Gc, axis=0)
    beta = Gc.T @ yc / ss
    resid = np.sum(yc * yc) - beta * beta * ss
    se = np.sqrt(resid / (n - 2) / ss)
    site = np.arange(m) if site is None else site
    return SumStats(site=site, chrom=np.ones(m, int) if chrom is None else chrom, pos_bp=np.asarray(site) * 1000,
                    beta=beta, se=se, n=np.full(m, n), freq=G.mean(axis=0) / 2, trait="y")


def ld_blocks(G_ref, block, site=None):
    """LDBlocks of the reference dosages: within-block correlations (float32), panel frequency."""
    G_ref = np.asarray(G_ref, dtype=np.float64)
    m = G_ref.shape[1]
    X = standardize(G_ref)
    n = X.shape[0]
    blocks = []
    for start in range(0, m, block):
        stop = min(m, start + block)
        R = X[:, start:stop].T @ X[:, start:stop] / n
        blocks.append((slice(start, stop), R.astype(np.float32)))
    return LDBlocks(site=np.arange(m) if site is None else site, blocks=blocks, n_ref=n,
                    freq=G_ref.mean(axis=0) / 2)
