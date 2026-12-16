import pytest

from dau_optimizer import ADMM, FastGradient, Portfolio
from dau_optimizer.model import (
    CARDS,
    XC7A200T,
    XC7K325T,
    XCVU9P,
    Card,
    LargeWorkload,
    Workload,
    dsps_per_multiplier,
    dsps_per_product,
    estimate,
    estimate_large,
    gate,
    main,
)

CARD = Card(XC7K325T, clock_hz=150e6, link_bytes_per_second=3.36e9, job_seconds=0.36e-3, shell_luts=30_000)


def test_dsps_per_multiplier():
    assert [dsps_per_multiplier(bits) for bits in (16, 18, 24, 25, 32)] == [1, 1, 2, 2, 4]


def test_workload_counts_the_golden_products():
    qp = Portfolio(n=20).qp(Portfolio(n=20).sample(0))
    admm = Workload.of(ADMM(iterations=100), qp)
    assert (admm.method, admm.n, admm.m, admm.iterations, admm.word_bits) == ("admm", 20, 21, 100, 32)
    assert admm.macs_per_iteration() == 2 * 20 * 20 + 3 * 21 * 20 + 2 * 20 + 5 * 21
    fgm = Workload.of(FastGradient(iterations=50, word_bits=24), qp)
    assert (fgm.bisection_steps, fgm.word_bits) == (32, 24)
    assert fgm.macs_per_iteration() == 20 * 20 + 20
    assert fgm.link_bytes() == (20 + 42 + 20 + 21) * 3
    with pytest.raises(ValueError):
        Workload("interior-point", 20, 21)


@pytest.mark.parametrize("card", [CARD, Card(XC7A200T, 100e6, 0.505e9, 0.36e-3)], ids=["k325t", "a200t"])
def test_engines_fit_the_part(card):
    for workload in (Workload("admm", 200, 201), Workload("fast-gradient", 20, 21, word_bits=18)):
        e = estimate(workload, card, batch=10_000)
        assert e.engines >= 1
        assert e.engines * e.dsps_per_engine <= card.part.dsps
        assert e.engines * e.luts_per_engine <= card.part.luts - card.shell_luts
        assert e.engines * e.bram36_per_engine <= card.part.bram36
        assert e.compute_us == pytest.approx(e.cycles_per_solve / (e.engines * card.clock_hz) * 1e6)
        assert e.card_us == pytest.approx(max(e.compute_us, e.link_us) + 0.36e-3 / 10_000 * 1e6)


def test_dense_admm_is_dsp_bound_at_32_bits():
    e = estimate(Workload("admm", 200, 201), CARD, batch=10_000)
    assert e.limited_by == "DSP"
    # Every multiplier lane busy on every cycle is the ceiling.
    lanes = XC7K325T.dsps // 4
    assert e.compute_us >= 100 * e.macs_per_iteration / (lanes * 150e6) * 1e6


def test_gate_adds_rates_and_prices_the_build():
    e = estimate(Workload("admm", 50, 51), CARD, batch=10_000)
    slower = gate(e, host_us=e.card_us / 2, solves=1e12)
    assert slower.split_us == pytest.approx(e.card_us / 3)
    assert slower.speedup == pytest.approx(1.5)
    assert slower.build
    assert not gate(e, host_us=e.card_us / 4, solves=1e12).build
    faster = gate(e, host_us=4 * e.card_us, solves=1e12, build_seconds=1200)
    assert faster.speedup == pytest.approx(5.0)
    assert faster.break_even_solves == pytest.approx(1200 / (4 * e.card_us - 0.8 * e.card_us) * 1e6)
    assert faster.build and faster.break_even_solves is not None
    assert not gate(e, host_us=4 * e.card_us, solves=faster.break_even_solves / 2, build_seconds=1200).build


def test_utilization_caps_the_engines():
    workload = Workload("fast-gradient", 20, 21)
    full, capped = estimate(workload, CARD, 10_000), estimate(workload, CARD, 10_000, utilization=0.7)
    assert capped.engines * capped.dsps_per_engine <= 0.7 * XC7K325T.dsps
    assert capped.compute_us > full.compute_us


def test_command_line(capsys):
    main(["--word-bits", "32", "--host-us", "portfolio-20=10", "mpc=36"])
    out = capsys.readouterr().out
    assert out.startswith("XC7K325T, 150 MHz, 3.36 GB/s, 0.36 ms per job")
    assert "| portfolio-20 | fast-gradient | 32 |" in out and "| STOP |" in out
    assert "| portfolio-50 | fast-gradient | 32 |" in out


def test_dsps_per_product_uses_the_wide_port():
    assert dsps_per_product(18, 25) == 1
    assert dsps_per_product(25, 18) == 1
    assert dsps_per_product(18, 27) == 2
    assert dsps_per_product(18, 27, XCVU9P.multiplier) == 1
    assert dsps_per_product(18, 32, XCVU9P.multiplier) == 2
    assert dsps_per_product(32, 32, XCVU9P.multiplier) == 4


def test_large_estimate_is_bounded_by_the_dsps():
    w = LargeWorkload("factor", 3000, 50, iterations=200)
    for card in CARDS.values():
        e = estimate_large(w, card, batch=250)
        assert e.resident
        assert e.lanes <= card.part.dsps
        floor = w.iterations * w.macs_per_iteration() / (card.part.dsps * card.clock_hz) * 1e6
        assert e.compute_us >= floor
        assert e.card_us == pytest.approx(max(e.compute_us, e.link_us) + 0.36e-3 / 250 * 1e6)


def test_large_matrix_off_chip_streams_from_card_memory():
    big = LargeWorkload("dense", 5000, 5000, iterations=100)
    k325t = estimate_large(big, CARDS["k325t"], batch=1)
    assert not k325t.resident
    assert k325t.limited_by == "memory"
    shared = estimate_large(big, CARDS["k325t"], batch=1000)
    assert shared.compute_us < k325t.compute_us
    assert estimate_large(big, CARDS["vu9p"], batch=1).resident


def test_per_solve_matrix_crosses_the_link():
    shared = LargeWorkload("factor", 1000, 20, iterations=100)
    per_solve = LargeWorkload("factor", 1000, 20, iterations=100, shared=False)
    assert per_solve.link_bytes() - shared.link_bytes() == 1000 * 4 + 1000 * 20 * 18 // 8
    with pytest.raises(ValueError):
        LargeWorkload("sparse", 10, 10, 10)


def test_large_command_line(capsys):
    main(["--large", "--sizes", "1000", "--factors", "20", "--scenarios", "1000", "--host-us", "factor-1000-20-shared=500"])
    out = capsys.readouterr().out
    assert "| factor-1000-20-shared | k325t |" in out and "| factor-1000-20-shared | vu9p |" in out
    assert "| cvar-1000-1000-shared | vu9p |" in out
