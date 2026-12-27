import pytest

from dau_optimizer import ADMM, FastGradient, Portfolio
from dau_optimizer.model import (
    Card,
    LargeWorkload,
    Part,
    Workload,
    card_facts,
    dsps_per_multiplier,
    dsps_per_product,
    estimate,
    estimate_large,
    gate,
    main,
)

MID = Part("mid", luts=170_000, dsps=840, bram36=445, uram=0, multiplier=(25, 18))
SMALL = Part("small", luts=130_000, dsps=740, bram36=365, uram=0, multiplier=(25, 18))
BIG = Part("big", luts=1_000_000, dsps=6_840, bram36=2_160, uram=960, multiplier=(27, 18))
CARD = Card(MID, clock_hz=150e6, link_bytes_per_second=3.36e9, job_seconds=0.36e-3, memory_bytes_per_second=12.8e9)
BIG_CARD = Card(BIG, clock_hz=250e6, link_bytes_per_second=13e9, job_seconds=0.36e-3, memory_bytes_per_second=57.6e9)


def test_dsps_per_multiplier():
    assert [dsps_per_multiplier(bits, (25, 18)) for bits in (16, 18, 24, 25, 32)] == [1, 1, 2, 2, 4]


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


@pytest.mark.parametrize("card", [CARD, Card(SMALL, 100e6, 0.505e9, 0.36e-3)], ids=["mid", "small"])
def test_engines_fit_the_part(card):
    for workload in (Workload("admm", 200, 201), Workload("fast-gradient", 20, 21, word_bits=18)):
        e = estimate(workload, card, batch=10_000)
        assert e.engines >= 1
        assert e.engines * e.dsps_per_engine <= card.part.dsps
        assert e.engines * e.luts_per_engine <= card.part.luts
        assert e.engines * e.bram36_per_engine <= card.part.bram36
        assert e.compute_us == pytest.approx(e.cycles_per_solve / (e.engines * card.clock_hz) * 1e6)
        assert e.card_us == pytest.approx(max(e.compute_us, e.link_us) + 0.36e-3 / 10_000 * 1e6)


def test_dense_admm_is_dsp_bound_at_32_bits():
    e = estimate(Workload("admm", 200, 201), CARD, batch=10_000)
    assert e.limited_by == "DSP"
    # Every multiplier lane busy on every cycle is the ceiling.
    lanes = MID.dsps // 4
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
    assert capped.engines * capped.dsps_per_engine <= 0.7 * MID.dsps
    assert capped.compute_us > full.compute_us


def _platform():
    from types import SimpleNamespace

    return SimpleNamespace(
        name="board",
        part="part-1",
        budget=SimpleNamespace(lut=100_000, dsp=600, bram36=300.0, uram=8, dsp_multiplier_bits=(27, 18)),
        host_link=SimpleNamespace(h2c_bytes_per_s=2_000_000_000, job_tail_seconds=5e-4),
        memory=SimpleNamespace(bandwidth_bytes_per_s=3_200_000_000),
        width_tiers=(64, 128),
        job_clock_tiers_mhz=(125, 200),
        effective_job_clock_mhz=lambda: 125,
    )


def test_card_facts_come_from_the_platform():
    card = card_facts(_platform())
    assert card.part == Part("part-1", luts=100_000, dsps=600, bram36=300, uram=8, multiplier=(27, 18))
    assert (card.clock_hz, card.link_bytes_per_second, card.job_seconds, card.memory_bytes_per_second) == (200e6, 2e9, 5e-4, 3.2e9)
    slow = _platform()
    slow.job_clock_tiers_mhz = ()
    assert (card_facts(slow).clock_hz, card_facts(slow).memory_bytes_per_second) == (125e6, 2e9)
    slow.memory.bandwidth_bytes_per_s = None
    assert card_facts(slow).memory_bytes_per_second == 0.0


def test_card_facts_name_what_the_platform_does_not_state():
    unmeasured = _platform()
    unmeasured.host_link.h2c_bytes_per_s = None
    unmeasured.budget.dsp_multiplier_bits = None
    with pytest.raises(ValueError, match=r"'board' states no budget\.dsp_multiplier_bits, host_link\.h2c_bytes_per_s"):
        card_facts(unmeasured)


def test_command_line(capsys):
    pytest.importorskip("dau_build")
    main(["--platform", "platforms/example/probe", "--word-bits", "32", "--build-minutes", "25", "--host-us", "portfolio-20=10", "mpc=36"])
    out = capsys.readouterr().out
    assert out.startswith("platforms/example/probe (xc7k325tffg676-2), 125 MHz, 2 GB/s, 0.5 ms per job")
    assert "| portfolio-20 | fast-gradient | 32 |" in out and "| STOP |" in out
    assert "| portfolio-50 | fast-gradient | 32 |" in out
    assert "| unmixing-5 | fast-gradient | 32 |" in out and "| nnls-20 | fast-gradient | 32 |" in out
    assert "| mpc-condensed | fast-gradient | 32 |" in out and "| mpc | fast-gradient |" not in out


def test_dsps_per_product_uses_the_wide_port():
    assert dsps_per_product(18, 25, MID.multiplier) == 1
    assert dsps_per_product(25, 18, MID.multiplier) == 1
    assert dsps_per_product(18, 27, MID.multiplier) == 2
    assert dsps_per_product(18, 27, BIG.multiplier) == 1
    assert dsps_per_product(18, 32, BIG.multiplier) == 2
    assert dsps_per_product(32, 32, BIG.multiplier) == 4


def test_large_estimate_is_bounded_by_the_dsps():
    w = LargeWorkload("factor", 3000, 50, iterations=200)
    for card in (CARD, BIG_CARD):
        e = estimate_large(w, card, batch=250)
        assert e.resident
        assert e.lanes <= card.part.dsps
        floor = w.iterations * w.macs_per_iteration() / (card.part.dsps * card.clock_hz) * 1e6
        assert e.compute_us >= floor
        assert e.card_us == pytest.approx(max(e.compute_us, e.link_us) + 0.36e-3 / 250 * 1e6)


def test_large_matrix_off_chip_streams_from_card_memory():
    big = LargeWorkload("dense", 5000, 5000, iterations=100)
    mid = estimate_large(big, CARD, batch=1)
    assert not mid.resident
    assert mid.limited_by == "memory"
    shared = estimate_large(big, CARD, batch=1000)
    assert shared.compute_us < mid.compute_us
    assert estimate_large(big, BIG_CARD, batch=1).resident
    with pytest.raises(ValueError, match="no memory rate"):
        estimate_large(big, Card(MID, 150e6, 3.36e9, 0.36e-3), batch=1)


def test_per_solve_matrix_crosses_the_link():
    shared = LargeWorkload("factor", 1000, 20, iterations=100)
    per_solve = LargeWorkload("factor", 1000, 20, iterations=100, shared=False)
    assert per_solve.link_bytes() - shared.link_bytes() == 1000 * 4 + 1000 * 20 * 18 // 8
    with pytest.raises(ValueError):
        LargeWorkload("sparse", 10, 10, 10)


def test_large_command_line(capsys):
    pytest.importorskip("dau_build")
    probe = "platforms/example/probe"
    sizes = ["--sizes", "1000", "--factors", "20", "--scenarios", "1000"]
    main(["--large", "--platforms", probe, *sizes, "--build-hours", "0.5", "--host-us", "factor-1000-20-shared=500"])
    out = capsys.readouterr().out
    assert f"| factor-1000-20-shared | {probe} |" in out
    assert f"| cvar-1000-1000-shared | {probe} |" in out
    with pytest.raises(SystemExit):
        main(["--large", "--platforms", probe, *sizes, "--host-us", "factor-1000-20-shared=500"])
