"""Path signatures and the writeup's closed-form covariance predictor (ported from the alpha)."""

import pytest

from popstatgensim.theory.relatives import (
    KNOWN_SIGNATURES,
    PathSignature,
    chain_weight,
    implied_covariance,
    predicted_corr,
    predicted_cov,
    proband_correction,
    signature_name,
)

RHO_Y, RHO_G, V_A = 0.4, 0.2, 1.3


# eq:chain-weight -----------------------------------------------------------------------

def test_implied_covariance_cases():
    assert implied_covariance(0, RHO_Y, RHO_G) == 1.0
    assert implied_covariance(1, RHO_Y, RHO_G) == pytest.approx(RHO_G)
    assert implied_covariance(2, RHO_Y, RHO_G) == pytest.approx(RHO_G * RHO_Y)
    assert implied_covariance(3, RHO_Y, RHO_G) == pytest.approx(RHO_G * RHO_Y ** 2)


def test_chain_weight_reproduces_the_three_named_cases():
    assert chain_weight(1, 2, RHO_Y, RHO_G) == pytest.approx((1 + RHO_G) / 2)
    assert chain_weight(2, 2, RHO_Y, RHO_G) == pytest.approx(
        (1 + 2 * RHO_G + RHO_G * RHO_Y) / 4)
    assert chain_weight(3, 2, RHO_Y, RHO_G) == pytest.approx(RHO_G * ((1 + RHO_Y) / 2) ** 2)


def test_chain_weight_matches_the_n_s_zero_row_for_long_chains():
    """eq:chain-weight-cases, N_S = 0 row: rho_g rho_y^(N_mu-1-N_o) ((1+rho_y)/2)^N_o."""
    for n_mu in range(3, 7):
        for n_o in range(0, min(2, n_mu - 1) + 1):
            row = RHO_G * RHO_Y ** (n_mu - 1 - n_o) * ((1 + RHO_Y) / 2) ** n_o
            assert chain_weight(n_mu, n_o, RHO_Y, RHO_G) == pytest.approx(row)


def test_chain_weight_no_mating_is_unity():
    assert chain_weight(0, 0, RHO_Y, RHO_G) == pytest.approx(1.0)


def test_chain_weight_validation():
    with pytest.raises(ValueError, match="N_o"):
        chain_weight(1, 3, RHO_Y, RHO_G)
    with pytest.raises(ValueError, match="N_mu"):
        chain_weight(-1, 1, RHO_Y, RHO_G)


def test_chain_weight_is_at_most_one():
    """Every factor lies in [0, 1], so the strongest path is also the shortest-ish one."""
    for rho_y in (0.0, 0.3, 0.6, 0.9):
        for rho_g in (0.0, 0.2, 0.5):
            for n_mu in range(5):
                for n_o in range(3):
                    w = chain_weight(n_mu, n_o, rho_y, rho_g)
                    assert 0.0 <= w <= 1.0 + 1e-12


def test_chain_weight_honours_per_mating_rho_y():
    assert chain_weight(3, 0, RHO_Y, RHO_G) == pytest.approx(RHO_G * RHO_Y ** 2)
    assert chain_weight(3, 0, RHO_Y, RHO_G, rho_y_chain=(0.3, 0.5)) == pytest.approx(
        RHO_G * 0.3 * 0.5)
    assert chain_weight(3, 0, RHO_Y, RHO_G, rho_y_chain=(RHO_Y, RHO_Y)) == pytest.approx(
        RHO_G * RHO_Y ** 2)
    with pytest.raises(ValueError, match="rho_y_chain"):
        implied_covariance(3, RHO_Y, RHO_G, rho_y_chain=(0.3,))


# eq:proband-correction -----------------------------------------------------------------

def test_proband_corrections():
    assert proband_correction("sink", RHO_Y, RHO_G) == 1.0
    assert proband_correction("source", RHO_Y, RHO_G) == pytest.approx(
        (1 + RHO_Y) / (1 + RHO_G))
    assert proband_correction("terminal_mating", RHO_Y, RHO_G) == pytest.approx(RHO_Y / RHO_G)


def test_terminal_mating_correction_is_one_over_h2():
    h2, rho_y = 0.5, 0.4
    assert proband_correction("terminal_mating", rho_y, rho_y * h2) == pytest.approx(1 / h2)


def test_proband_correction_validation():
    with pytest.raises(ValueError, match="case must be"):
        proband_correction("nonsense", RHO_Y, RHO_G)
    with pytest.raises(ValueError, match="singular"):
        proband_correction("terminal_mating", RHO_Y, 0.0)
    with pytest.raises(ValueError, match="singular"):
        proband_correction("source", RHO_Y, -1.0)


# eq:path-product, against the writeup's worked example --------------------------------

def example_signature():
    """fig:path-example: sum N_lin = 2+3+1 = 6, chains (N_mu=2, N_o=0) and (N_mu=3, N_o=2)."""
    return PathSignature(6, 2, ((2, 0), (3, 2)), "source", "sink")


def test_worked_example_genetic_covariance():
    expected = V_A * RHO_G ** 2 * RHO_Y * ((1 + RHO_G) / 2) ** 4 * ((1 + RHO_Y) / 2) ** 2
    assert predicted_cov(example_signature(), V_A, RHO_Y, RHO_G,
                         phenotypic=False) == pytest.approx(expected)


def test_worked_example_phenotypic_covariance():
    expected = V_A * RHO_G ** 2 * RHO_Y * ((1 + RHO_G) / 2) ** 3 * ((1 + RHO_Y) / 2) ** 3
    assert predicted_cov(example_signature(), V_A, RHO_Y, RHO_G,
                         phenotypic=True) == pytest.approx(expected)


def test_predictor_is_symbolic_when_given_symbols():
    sympy = pytest.importorskip("sympy")
    rg, ry, va = sympy.symbols("rho_g rho_y V_A", positive=True)
    got = predicted_cov(example_signature(), va, ry, rg, phenotypic=True)
    expected = va * rg ** 2 * ry * ((1 + rg) / 2) ** 3 * ((1 + ry) / 2) ** 3
    assert sympy.simplify(got - expected) == 0


# The writeup's table of relationship classes -----------------------------------------

TABLE = {
    # name: (signature, Cov[g_A, g_B] / V_A as a function of (rho_y, rho_g))
    "self": (PathSignature(0, 0, ()), lambda y, g: 1.0),
    "parent--parent (mates)": (
        PathSignature(0, 0, ((1, 0),), "terminal_mating", "terminal_mating"), lambda y, g: g),
    "parent-offspring": (PathSignature(1, 0, (), "source", "sink"), lambda y, g: (1 + g) / 2),
    "grandparent": (PathSignature(2, 0, (), "source", "sink"), lambda y, g: ((1 + g) / 2) ** 2),
    "full siblings": (PathSignature(2, 2, ((1, 2),)), lambda y, g: (1 + g) / 2),
    "avuncular (full)": (PathSignature(3, 2, ((1, 2),)), lambda y, g: ((1 + g) / 2) ** 2),
    "first cousins": (PathSignature(4, 2, ((1, 2),)), lambda y, g: ((1 + g) / 2) ** 3),
    "half siblings": (PathSignature(2, 2, ((2, 2),)), lambda y, g: (1 + 2 * g + g * y) / 4),
    "step siblings": (PathSignature(2, 2, ((3, 2),)), lambda y, g: g * ((1 + y) / 2) ** 2),
    "step-step siblings": (PathSignature(2, 2, ((4, 2),)),
                           lambda y, g: g * y * ((1 + y) / 2) ** 2),
    "parents of a married couple": (PathSignature(2, 0, ((1, 0),), "source", "source"),
                                    lambda y, g: g * ((1 + g) / 2) ** 2),
}


@pytest.mark.parametrize("name", sorted(TABLE))
def test_relationship_table_rows(name):
    sig, cov_g = TABLE[name]
    assert signature_name(sig) == name
    assert predicted_cov(sig, V_A, RHO_Y, RHO_G, phenotypic=False) == pytest.approx(
        V_A * cov_g(RHO_Y, RHO_G))
    corr = (proband_correction(sig.proband_A_case, RHO_Y, RHO_G)
            * proband_correction(sig.proband_B_case, RHO_Y, RHO_G))
    assert predicted_cov(sig, V_A, RHO_Y, RHO_G, phenotypic=True) == pytest.approx(
        V_A * cov_g(RHO_Y, RHO_G) * corr)


def test_parent_parent_phenotypic_is_rho_y_squared_over_rho_g():
    sig = TABLE["parent--parent (mates)"][0]
    assert predicted_cov(sig, V_A, RHO_Y, RHO_G) == pytest.approx(V_A * RHO_Y ** 2 / RHO_G)


def test_no_assortative_mating_collapses_to_classical_coefficients():
    cases = {
        "self": (PathSignature(0, 0, ()), 1.0),
        "parent-offspring": (PathSignature(1, 0, ()), 0.5),
        "grandparent": (PathSignature(2, 0, ()), 0.25),
        "full sibs": (PathSignature(2, 2, ((1, 2),)), 0.5),
        "half sibs": (PathSignature(2, 2, ((2, 2),)), 0.25),
        "first cousins": (PathSignature(4, 2, ((1, 2),)), 0.125),
        "half first cousins": (PathSignature(4, 2, ((2, 2),)), 0.0625),
        "step sibs": (PathSignature(2, 2, ((3, 2),)), 0.0),
    }
    for name, (sig, expected) in cases.items():
        assert predicted_cov(sig, 1.0, 0.0, 0.0, phenotypic=False) == pytest.approx(expected), name


def test_sibling_ladder_is_ordered():
    covs = [predicted_cov(PathSignature(2, 2, ((n, 2),)), V_A, RHO_Y, RHO_G) for n in (1, 2, 3, 4)]
    assert covs[0] > covs[1] > covs[2] > covs[3] > 0


# Signature mechanics -------------------------------------------------------------------

def test_signature_validates():
    with pytest.raises(ValueError, match="sum_N_o"):
        PathSignature(2, 5, ((1, 2),))
    with pytest.raises(ValueError, match="N_o"):
        PathSignature(2, 3, ((1, 3),))
    with pytest.raises(ValueError, match="N_mu"):
        PathSignature(2, 2, ((-1, 2),))
    with pytest.raises(ValueError, match="proband case"):
        PathSignature(2, 2, ((1, 2),), proband_A_case="middle")


def test_systematic_name_is_stable_and_descriptive():
    assert example_signature().systematic_name() == "Lin6-Mu[2/0,3/2]-snk+src"
    assert PathSignature(2, 2, ((1, 2),)).systematic_name() == "Lin2-Mu[1/2]-snk+snk"
    assert signature_name(example_signature()) == "Lin6-Mu[2/0,3/2]-snk+src"


def test_signature_key_is_symmetric_in_the_probands():
    a = PathSignature(1, 0, (), "sink", "source")
    assert a.key == a.swapped().key
    assert a.swapped().proband_A_case == "source"


def test_label_key_prefers_fewer_steps():
    full = PathSignature(2, 2, ((1, 2),))
    po = PathSignature(1, 0, (), "source", "sink")
    half = PathSignature(2, 2, ((2, 2),))
    assert po.label_key < full.label_key < half.label_key


def test_known_signatures_are_all_admissible_keys():
    for key in KNOWN_SIGNATURES:
        sum_lin, sum_o, chains, cases = key
        sig = PathSignature(sum_lin, sum_o, chains, *cases)
        assert sig.key == key


def test_predicted_corr_divides_by_V_Y():
    sig = PathSignature(2, 2, ((1, 2),))
    assert predicted_corr(sig, V_A, 2.0, RHO_Y, RHO_G) == pytest.approx(
        predicted_cov(sig, V_A, RHO_Y, RHO_G) / 2.0)
    with pytest.raises(ValueError, match="V_Y"):
        predicted_corr(sig, V_A, 0.0, RHO_Y, RHO_G)


# Guards --------------------------------------------------------------------------------

def test_predicted_cov_rejects_an_inadmissible_1_1_chain():
    bad = PathSignature(1, 1, ((1, 1),), "terminal_mating", "sink")
    with pytest.raises(ValueError, match="inadmissible"):
        predicted_cov(bad, V_A, RHO_Y, RHO_G)
    with pytest.raises(ValueError, match="inadmissible"):
        predicted_corr(bad, V_A, 1.0, RHO_Y, RHO_G)


def test_chain_weight_1_1_is_still_defined():
    assert chain_weight(1, 1, RHO_Y, RHO_G) == pytest.approx((1 + RHO_G) / 2)


def test_excluded_cell_would_have_inflated_parent_offspring():
    """The spurious route A -- Q -> B scores higher than the lineal one, by (1+rho_g)/(h2(1+rho_y))."""
    spurious = (V_A * chain_weight(1, 1, RHO_Y, RHO_G)
                * proband_correction("terminal_mating", RHO_Y, RHO_G))
    correct = predicted_cov(PathSignature(1, 0, (), "source", "sink"), V_A, RHO_Y, RHO_G)
    assert spurious > correct
    h2 = RHO_G / RHO_Y
    assert spurious / correct == pytest.approx((1 + RHO_G) / (h2 * (1 + RHO_Y)))


def test_other_N_o_1_chains_are_still_accepted():
    ok = PathSignature(1, 1, ((2, 1),), "terminal_mating", "sink")
    assert predicted_cov(ok, V_A, RHO_Y, RHO_G) > 0


def test_multi_round_chain_refuses_to_pool_silently():
    sig = PathSignature(2, 2, ((2, 2),), mating_round_ids=((0, 1),))
    with pytest.raises(ValueError, match="crosses matching rounds"):
        predicted_cov(sig, V_A, RHO_Y, RHO_G)
    with pytest.raises(ValueError, match="rho_y_by_round"):
        predicted_cov(sig, V_A, RHO_Y, RHO_G, rho_y_by_round="mean")


def test_pooled_is_available_as_an_explicit_opt_in():
    sig = PathSignature(2, 2, ((2, 2),), mating_round_ids=((0, 1),))
    plain = PathSignature(2, 2, ((2, 2),))
    assert predicted_cov(sig, V_A, RHO_Y, RHO_G, rho_y_by_round="pooled") == pytest.approx(
        predicted_cov(plain, V_A, RHO_Y, RHO_G))


def test_single_round_chains_pool_without_complaint():
    sig = PathSignature(2, 2, ((2, 2),), mating_round_ids=((0, 0),))
    assert predicted_cov(sig, V_A, RHO_Y, RHO_G) == pytest.approx(
        predicted_cov(PathSignature(2, 2, ((2, 2),)), V_A, RHO_Y, RHO_G))


def test_mapping_gives_the_per_round_product():
    sig = PathSignature(2, 2, ((2, 2),), mating_round_ids=((0, 1),))
    got = predicted_cov(sig, V_A, RHO_Y, RHO_G, rho_y_by_round={0: 0.3, 1: 0.9})
    assert got == pytest.approx(V_A * chain_weight(2, 2, RHO_Y, RHO_G, rho_y_chain=[0.3]))
