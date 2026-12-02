"""PCA scatter plots: the figure, its panels, labels, and the cohort's color_by resolution."""

from __future__ import annotations

import numpy as np
import pytest
from helpers.populations import falconer_available, simple_arch, small_population

import popstatgensim as psg
from popstatgensim.core import OptionalDependencyError

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

pytestmark = pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")


@pytest.fixture(scope="module")
def pop():
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.4, n_causal=40), psg.Group(by="deme", var=0.2),
               psg.Noise(var=0.4))
    p = psg.Population(genome=psg.GenomeMap.uniform(600, n_chrom=3, morgans=3.0),
                       founders=psg.founders.Structured.islands(3, n=40, fst=0.08),
                       structure=psg.Structure.islands(3, n=40, m=0.01), traits=arch, seed=2)
    p.run(2)
    return p


@pytest.fixture(scope="module")
def cohort(pop):
    return pop.cohort(generations=[0, 1, 2])


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_returns_a_figure_with_labeled_axes(cohort):
    fig = cohort.plot_pca("subpopulation")
    assert isinstance(fig, matplotlib.figure.Figure)
    ax = fig.axes[0]
    assert ax.get_xlabel().startswith("PC1 (") and ax.get_xlabel().endswith("%)")
    assert ax.get_ylabel().startswith("PC2 (")
    pca = cohort.pca(2)
    assert ax.get_xlabel() == f"PC1 ({100 * pca.explained[0]:.2f}%)"
    npts = sum(len(c.get_offsets()) for c in ax.collections)
    assert npts == cohort.n
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert len(legend) == 3                                  # the three demes


def test_color_by_options(cohort):
    n = cohort.n
    for by in ("generation", "subpopulation", "subpop", "deme", "family", "sex", "y", "y.additive",
               None, np.arange(n) % 4, np.linspace(0, 1, n), np.array(["a", "b"] * (n // 2))):
        fig = cohort.plot_pca(by)
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)
    gen = cohort.plot_pca("generation")
    assert [t.get_text() for t in gen.legends[0].get_texts()] == ["0", "1", "2"]
    cont = cohort.plot_pca("y")
    assert not cont.legends and len(cont.axes) == 2          # colorbar axes
    fam = cohort.plot_pca("family", n_families=4)
    assert len(fam.legends[0].get_texts()) == 5               # four families and "other"
    with pytest.raises(Exception, match="no attribute"):
        cohort.plot_pca("nonexistent")
    with pytest.raises(ValueError, match="one value per member"):
        cohort.plot_pca(np.arange(5))


def test_pairs_panels_and_validation(cohort):
    fig = cohort.plot_pca("generation", pcs=[(1, 2), (3, 4), (2, 3), (1, 4)])
    shown = [a for a in fig.axes if a.get_visible()]
    assert len(shown) == 4
    assert shown[1].get_xlabel().startswith("PC3") and shown[1].get_ylabel().startswith("PC4")
    pca = cohort.pca(3)
    for bad in ((1, 1), (0, 2), (1, 2, 3), (1, 4)):
        with pytest.raises(ValueError):
            cohort.plot_pca(None, pcs=bad, pca=pca)


def test_precomputed_pca_ax_and_result_method(cohort):
    pca = cohort.pca(3)
    fig, ax = plt.subplots()
    out = cohort.plot_pca("sex", pca=pca, pcs=(2, 3), ax=ax, title="t")
    assert out is fig and ax.get_title() == "t" and ax.get_xlabel().startswith("PC2")
    fig2 = pca.plot(cohort.attr("generation"), pcs=(1, 3), kind="ordered", label="gen")
    assert fig2.legends[0].get_title().get_text() == "gen"
    with pytest.raises(ValueError, match="other individuals"):
        cohort.subset(np.arange(50)).plot_pca("sex", pca=pca)
    with pytest.raises(ValueError, match="single pair"):
        cohort.plot_pca(None, pcs=[(1, 2), (2, 3)], ax=ax)


def test_many_ordered_levels_become_a_colorbar(cohort):
    fig = cohort.pca(2).plot(np.arange(cohort.n) // 3, kind="ordered", max_legend=5)
    assert not fig.legends and len(fig.axes) == 2


def test_subpopulation_separates_on_the_leading_components(cohort):
    """The plot shows what the PCA finds: demes with different frequencies split on PC1/PC2."""
    pca = cohort.pca(2)
    deme = cohort.attr("deme")
    sc = pca.scores[:, :2]
    cent = np.array([sc[deme == d].mean(0) for d in np.unique(deme)])
    within = np.mean([sc[deme == d].std(0).mean() for d in np.unique(deme)])
    assert np.min([np.linalg.norm(a - b) for i, a in enumerate(cent) for b in cent[:i]]) > 2 * within


def test_matplotlib_is_optional(cohort, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "matplotlib.pyplot", None)
    with pytest.raises(OptionalDependencyError, match="matplotlib"):
        cohort.plot_pca("sex")
