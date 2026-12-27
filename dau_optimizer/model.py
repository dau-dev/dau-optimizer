"""Rate and resource model for a card running a golden method over a batch.

Every board fact comes from a platform option: :func:`card_facts` reads its
budget into a :class:`Part` and its clock, host link rate and job cost into a
:class:`Card`, and this module holds no part or board. :func:`estimate` sizes
an engine for a
:class:`Workload` (one method at one word length on one problem size), fits
as many engines as the part allows and returns the rate in microseconds per
solve over a batch. :func:`gate` puts that next to the host's best measured
form (``python -m dau_optimizer.bench``) and says whether the card is worth
building for the structure.

The model is deliberately generous to the card, so a loss under it is a loss:

* every DSP48 is available to the engines and busy on every cycle;
* control, pipeline latency and the dependency between the products of one
  iteration cost nothing (solves are interleaved to hide them);
* the link streams while the engines compute, so a solve costs the larger
  of compute and transfer, plus the fixed job cost spread over the batch.

An engine has ``lanes`` multiply-accumulate lanes, each producing one output
row of a matrix-vector product per row length of cycles, and its own copy of
the method's matrices in block RAM. A lane multiplies two words exactly, so on
slices that multiply 25 x 18 signed bits a 32-bit word takes four and an
18-bit word one. The fast gradient method's budget projection runs one bisection
round per cycle on ``n`` clamp-and-add units beside the lanes; ADMM clamps
``z`` on ``n + m`` units. LUTs per engine are estimated as
:data:`LUTS_PER_ENGINE` plus four per bit for each lane and each clamp unit
(accumulate, round, saturate, compare).

``python -m dau_optimizer.model --platform OPTION`` prints the estimate for
the problem families on that platform (``dau-build`` resolves the option);
pass ``--host-us family=µs`` to apply the gate.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, replace

from .golden import ADMM, FastGradient
from .problems import QP

__all__ = (
    "Card",
    "Estimate",
    "LargeEstimate",
    "LargeWorkload",
    "Part",
    "Verdict",
    "Workload",
    "card_facts",
    "estimate",
    "estimate_large",
    "gate",
)

BRAM36_BITS = 36 * 1024
LUTS_PER_ENGINE = 2_000
"""Control, sequencing and the register interface of one engine (assumed)."""


@dataclass(frozen=True)
class Part:
    """What a design may place: a platform's budget. ``multiplier`` is the
    signed operand widths of one DSP slice and ``uram`` counts 288 Kb
    UltraRAM blocks."""

    name: str
    luts: int
    dsps: int
    bram36: int
    uram: int
    multiplier: tuple[int, int]

    @property
    def memory_bits(self) -> int:
        """On-chip RAM: block RAM and UltraRAM."""
        return self.bram36 * BRAM36_BITS + self.uram * URAM_BITS


URAM_BITS = 288 * 1024


@dataclass(frozen=True)
class Card:
    """A part on a board in a host: the clock the engines run at, the
    measured host-to-card rate and the fixed cost of one job."""

    part: Part
    clock_hz: float
    link_bytes_per_second: float
    job_seconds: float
    memory_bytes_per_second: float = 0.0
    """Card memory read rate, for a data matrix that does not fit on chip;
    zero when the platform states none."""


def card_facts(platform) -> Card:
    """The card a platform option states (a
    ``dau_build.platforms.PlatformDefinition``, or anything shaped like
    one): its budget, its fastest job clock, the host-to-card rate and job
    cost measured on its host, and the read rate of its memory (the lesser
    of its bandwidth and one widest beat a cycle). A fact the option does
    not state is an error naming it."""
    budget, link = platform.budget, platform.host_link
    stated = {
        "budget.dsp_multiplier_bits": budget.dsp_multiplier_bits,
        "host_link.h2c_bytes_per_s": link.h2c_bytes_per_s,
        "host_link.job_tail_seconds": link.job_tail_seconds,
    }
    missing = [name for name, value in stated.items() if value is None]
    if missing:
        raise ValueError(f"platform {platform.name!r} states no {', '.join(missing)}; compose an option that does")
    part = Part(
        platform.part, luts=budget.lut, dsps=budget.dsp, bram36=int(budget.bram36), uram=budget.uram, multiplier=tuple(budget.dsp_multiplier_bits)
    )
    clock_hz = max(platform.job_clock_tiers_mhz, default=platform.effective_job_clock_mhz()) * 1e6
    memory = min(platform.memory.bandwidth_bytes_per_s or 0, max(platform.width_tiers) / 8 * clock_hz)
    return Card(part, clock_hz, link.h2c_bytes_per_s, link.job_tail_seconds, float(memory))


@dataclass(frozen=True)
class Workload:
    """A golden method at one word length on a QP with ``n`` variables and
    ``m`` constraint rows."""

    method: str
    n: int
    m: int
    iterations: int = 100
    word_bits: int = 32
    bisection_steps: int = 32

    def __post_init__(self) -> None:
        if self.method not in ("admm", "fast-gradient"):
            raise ValueError(f"method must be 'admm' or 'fast-gradient', got {self.method!r}")

    @classmethod
    def of(cls, golden: ADMM | FastGradient, qp: QP) -> Workload:
        method = "admm" if isinstance(golden, ADMM) else "fast-gradient"
        steps = golden.bisection_steps if isinstance(golden, FastGradient) else 0
        return cls(method, qp.P.shape[0], qp.A.shape[0], golden.iterations, golden.word_bits, steps)

    def products(self) -> list[tuple[int, int]]:
        """``(rows, columns)`` of each matrix-vector product in one iteration,
        as the golden method forms them (dense)."""
        n, m = self.n, self.m
        if self.method == "admm":
            return [(n + m, n), (n, m), (n, n), (m, n)]
        return [(n, n)]

    def elementwise_multiplies(self) -> int:
        """Multiplies per iteration outside the matrix-vector products."""
        n, m = self.n, self.m
        return 2 * n + 5 * m if self.method == "admm" else n

    def macs_per_iteration(self) -> int:
        return sum(r * c for r, c in self.products()) + self.elementwise_multiplies()

    def matrix_words(self) -> int:
        return sum(r * c for r, c in self.products())

    def vector_words(self) -> int:
        """Per-engine vector storage: the per-solve inputs ``q``, ``l``, ``u``
        double-buffered, the iterate, and the outputs ``x``, ``y`` double-buffered."""
        n, m = self.n, self.m
        return 3 * (n + 2 * m) + 2 * (n + m)

    def link_bytes(self) -> int:
        """Bytes per solve over the link: ``q``, ``l``, ``u`` in, ``x``, ``y`` out."""
        return (self.n + 2 * self.m + self.n + self.m) * math.ceil(self.word_bits / 8)


def dsps_per_multiplier(word_bits: int, multiplier: tuple[int, int]) -> int:
    """DSP slices for an exact signed ``word_bits`` x ``word_bits`` product."""
    return dsps_per_product(word_bits, word_bits, multiplier)


def dsps_per_product(a_bits: int, b_bits: int, multiplier: tuple[int, int]) -> int:
    """DSP slices for an exact signed ``a_bits`` x ``b_bits`` product on
    slices that multiply ``multiplier`` signed bits. The wider operand goes
    to the wide port; operands too wide split into a signed top part and
    unsigned lower parts one bit narrower than the port."""
    wide, narrow = multiplier
    a, b = max(a_bits, b_bits), min(a_bits, b_bits)

    def parts(bits: int, port: int) -> int:
        return 1 if bits <= port else 1 + math.ceil((bits - port) / (port - 1))

    return min(parts(a, wide) * parts(b, narrow), parts(b, wide) * parts(a, narrow))


@dataclass(frozen=True)
class Estimate:
    """The best engine for a workload on a card, and its rate over ``batch`` solves.

    ``cycles_per_solve`` is one engine's; ``compute_us`` is the time per solve
    with every engine busy, ``link_us`` the transfer time per solve and
    ``fixed_us`` the job cost spread over the batch. ``card_us`` is
    ``max(compute_us, link_us) + fixed_us``.
    """

    workload: Workload
    card: Card
    batch: int
    lanes: int
    dsps_per_engine: int
    luts_per_engine: int
    bram36_per_engine: int
    engines: int
    limited_by: str
    macs_per_iteration: int
    cycles_per_solve: int
    compute_us: float
    link_us: float
    fixed_us: float

    @property
    def card_us(self) -> float:
        return max(self.compute_us, self.link_us) + self.fixed_us


def _cycles_per_solve(w: Workload, lanes: int) -> int:
    products = sum(math.ceil(rows / lanes) * columns for rows, columns in w.products())
    per_iteration = products + math.ceil(w.elementwise_multiplies() / lanes) + w.bisection_steps * (w.method == "fast-gradient")
    return w.iterations * per_iteration + math.ceil(w.n / lanes)


def _engine(w: Workload, card: Card, lanes: int, utilization: float) -> tuple[int, int, int, int, str]:
    dsps = lanes * dsps_per_multiplier(w.word_bits, card.part.multiplier)
    projection_units = w.n if w.method == "fast-gradient" else w.n + w.m
    luts = LUTS_PER_ENGINE + 4 * w.word_bits * (lanes + projection_units)
    words_per_bram = BRAM36_BITS // w.word_bits
    matrix_bram = max(math.ceil(w.matrix_words() / words_per_bram), math.ceil(lanes / 2))
    bram = matrix_bram + math.ceil(w.vector_words() / words_per_bram)
    part = card.part
    fits = {
        "DSP": int(part.dsps * utilization) // dsps,
        "LUT": int(part.luts * utilization) // luts,
        "BRAM": int(part.bram36 * utilization) // bram,
    }
    limit = min(fits, key=fits.__getitem__)
    return dsps, luts, bram, fits[limit], limit


def estimate(workload: Workload, card: Card, batch: int, utilization: float = 1.0) -> Estimate:
    """Size the engine (lanes per engine) for the highest rate on ``card`` and
    return the rate over ``batch`` solves, with engines taking at most
    ``utilization`` of each resource (1.0 is the generous bound; a design
    that closes timing usually stays under 0.7 to 0.8). Raises
    ``ValueError`` if not even a one-lane engine fits."""
    best = None
    for lanes in range(1, card.part.dsps // dsps_per_multiplier(workload.word_bits, card.part.multiplier) + 1):
        dsps, luts, bram, engines, limit = _engine(workload, card, lanes, utilization)
        if engines == 0:
            continue
        cycles = _cycles_per_solve(workload, lanes)
        rate = engines / cycles
        if best is None or rate > best[0]:
            best = (rate, lanes, dsps, luts, bram, engines, limit, cycles)
    if best is None:
        raise ValueError(f"no engine for {workload} fits {card.part.name}")
    _, lanes, dsps, luts, bram, engines, limit, cycles = best
    return Estimate(
        workload=workload,
        card=card,
        batch=batch,
        lanes=lanes,
        dsps_per_engine=dsps,
        luts_per_engine=luts,
        bram36_per_engine=bram,
        engines=engines,
        limited_by=limit,
        macs_per_iteration=workload.macs_per_iteration(),
        cycles_per_solve=cycles,
        compute_us=cycles / (engines * card.clock_hz) * 1e6,
        link_us=workload.link_bytes() / card.link_bytes_per_second * 1e6,
        fixed_us=card.job_seconds / batch * 1e6,
    )


@dataclass(frozen=True)
class Verdict:
    """The card against the host's best form on the same batch.

    ``split_us`` is the batch split between card and host so both finish
    together (their rates add); ``speedup`` is ``host_us / split_us``.
    ``break_even_solves`` is the number of solves whose saving pays for one
    build of the structure, ``None`` if there is no saving. ``build`` is true
    when the speedup reaches ``margin`` and the structure will see at least
    ``break_even_solves`` solves.
    """

    host_us: float
    card_us: float
    split_us: float
    speedup: float
    break_even_solves: float | None
    build: bool


def gate(estimate: Estimate | LargeEstimate, host_us: float, solves: float, build_seconds: float = 25 * 60, margin: float = 1.5) -> Verdict:
    """Compare the card's estimated rate, split with the host, against the
    host's best measured form, for a structure that will be solved
    ``solves`` times in all. A speedup under ``margin`` is parity, and a
    build that the saving over ``solves`` does not pay for is a loss; either
    says stop before RTL."""
    card_us = estimate.card_us
    split_us = 1.0 / (1.0 / card_us + 1.0 / host_us)
    saving = host_us - split_us
    break_even = build_seconds / saving * 1e6 if saving > 0 else None
    return Verdict(
        host_us=host_us,
        card_us=card_us,
        split_us=split_us,
        speedup=host_us / split_us,
        break_even_solves=break_even,
        build=host_us / split_us >= margin and break_even is not None and break_even <= solves,
    )


@dataclass(frozen=True)
class LargeWorkload:
    """A first-order method on a large portfolio (:mod:`dau_optimizer.large_portfolio`),
    its cost per iteration set by one data matrix.

    * ``factor``: accelerated proximal gradient with ``S = GG' + diag(d)``;
      ``G`` is ``n x size`` (factors), read twice per iteration (``G'y``,
      then ``G u``).
    * ``dense``: the same with a dense ``S``, ``n x n``, stored as its upper
      triangle and read once per iteration.
    * ``cvar``: PDHG on the mean-CVaR saddle point; ``R`` is ``size x n``
      (scenarios), read twice per iteration (``R'y``, ``R w``).

    Products are ``data_bits`` (the matrix) times ``word_bits`` (the
    iterate). Every iteration also projects ``w`` onto the box and budget
    with ``bisection_steps`` rounds over ``n`` coordinates. ``shared`` says
    whether the matrix is the same for every solve of the batch (a frontier,
    a resampled frontier with a fixed model, or a backtest whose model is
    fixed for the batch) or arrives with each solve (a model re-estimated
    per day or per resample).
    """

    family: str
    n: int
    size: int
    iterations: int
    shared: bool = True
    data_bits: int = 18
    word_bits: int = 25
    bisection_steps: int = 29

    def __post_init__(self) -> None:
        if self.family not in ("factor", "dense", "cvar"):
            raise ValueError(f"family must be 'factor', 'dense' or 'cvar', got {self.family!r}")

    @property
    def matrix_words(self) -> int:
        """Words of the data matrix as stored (dense: the upper triangle)."""
        if self.family == "dense":
            return self.n * (self.n + 1) // 2
        return self.n * self.size

    def macs_per_iteration(self) -> int:
        """Matrix products plus the elementwise multiplies (specific risk,
        momentum, restart test; the dual step of PDHG)."""
        n = self.n
        if self.family == "factor":
            return 2 * n * self.size + 3 * n
        if self.family == "dense":
            return n * n + 2 * n
        return 2 * n * self.size + 2 * n + 2 * self.size

    def link_bytes(self) -> int:
        """Per solve: ``mu`` (and ``w0`` for the variance families) in and
        ``w`` out at word size; the matrix too when it is not shared."""
        word = math.ceil(self.word_bits / 8)
        vectors = (2 if self.family == "cvar" else 3) * self.n * word
        if self.shared:
            return vectors
        extra = self.n * word if self.family == "factor" else 0
        return vectors + extra + math.ceil(self.matrix_words * self.data_bits / 8)


@dataclass(frozen=True)
class LargeEstimate:
    """The card's rate for a :class:`LargeWorkload` over ``batch`` solves.

    ``lanes`` multiply-accumulate lanes (``data_bits x word_bits``) take all
    the DSPs the utilization allows; ``projection_units`` clamp-and-add
    units take the LUTs left. ``resident`` says the matrix (two copies when
    not shared: one in use, one loading) fits on-chip RAM; if not it streams
    from card memory on every pass, shared by every solve in flight when the
    batch shares it. ``cycles_per_iteration`` is the larger of the products,
    the projection and the memory stream (solves interleave so they
    overlap); ``card_us`` adds the link (overlapped) and the job cost spread
    over the batch.
    """

    workload: LargeWorkload
    card: Card
    batch: int
    lanes: int
    projection_units: int
    resident: bool
    limited_by: str
    cycles_per_iteration: float
    compute_us: float
    link_us: float
    fixed_us: float

    @property
    def card_us(self) -> float:
        return max(self.compute_us, self.link_us) + self.fixed_us


LUTS_PER_LANE_BIT = 2
"""Round and saturate on a lane's output, per word bit (the DSP accumulates)."""
LUTS_PER_PROJECTION_BIT = 8
"""Shift, soft threshold, clamp and the adder-tree share of one projection
unit, per word bit."""


def estimate_large(workload: LargeWorkload, card: Card, batch: int, utilization: float = 0.8) -> LargeEstimate:
    """The card's rate for ``workload`` with engines taking at most
    ``utilization`` of each resource. Generous to the card: every lane and
    unit busy every cycle, no latency, and with a shared matrix enough
    solves in flight that a streamed word serves every one of them."""
    part, w = card.part, workload
    per_lane = dsps_per_product(w.data_bits, w.word_bits, part.multiplier)
    lanes = int(part.dsps * utilization) // per_lane
    luts = int(part.luts * utilization) - LUTS_PER_ENGINE - lanes * LUTS_PER_LANE_BIT * w.word_bits
    units = max(1, min(w.n, luts // (LUTS_PER_PROJECTION_BIT * w.word_bits)))
    copies = 1 if w.shared else 2
    resident = copies * w.matrix_words * w.data_bits <= part.memory_bits * utilization
    product = w.macs_per_iteration() / lanes
    projection = w.bisection_steps * math.ceil(w.n / units)
    passes = 1 if w.family == "dense" else 2
    stream = 0.0
    if not resident:
        if card.memory_bytes_per_second <= 0:
            raise ValueError(f"{w} does not fit on chip and the card has no memory rate")
        bytes_per_iteration = passes * w.matrix_words * w.data_bits / 8
        # a shared matrix serves every solve in flight; assume enough of them that it costs one pass per batch
        per_solve = bytes_per_iteration / (batch if w.shared else 1)
        stream = per_solve / card.memory_bytes_per_second * card.clock_hz
    costs = {"DSP": product, "LUT": float(projection), "memory": stream}
    limit = max(costs, key=costs.__getitem__)
    cycles = costs[limit]
    return LargeEstimate(
        workload=w,
        card=card,
        batch=batch,
        lanes=lanes,
        projection_units=units,
        resident=resident,
        limited_by=limit,
        cycles_per_iteration=cycles,
        compute_us=w.iterations * cycles / card.clock_hz * 1e6,
        link_us=w.link_bytes() / card.link_bytes_per_second * 1e6,
        fixed_us=card.job_seconds / batch * 1e6,
    )


def _resolve(option: str, config_dir: str | None) -> Card:
    from dau_build.config import resolve_platform

    return card_facts(resolve_platform(option, config_dir=config_dir))


def large_main(argv: list[str] | None = None) -> None:
    """``python -m dau_optimizer.model --large``: the large families on each platform."""
    parser = argparse.ArgumentParser(prog="python -m dau_optimizer.model --large")
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--platforms", nargs="+", required=True, metavar="OPTION", help="platform options, e.g. platforms/example/probe")
    parser.add_argument("--config-dir", help="config directory holding platform options of your own")
    parser.add_argument("--sizes", nargs="+", type=int, default=[1000, 3000, 5000])
    parser.add_argument("--factors", nargs="+", type=int, default=[20, 50, 100])
    parser.add_argument("--scenarios", nargs="+", type=int, default=[1000, 5000])
    parser.add_argument("--factor-iterations", type=int, default=200)
    parser.add_argument("--dense-iterations", type=int, default=150)
    parser.add_argument("--cvar-iterations", type=int, default=15_000)
    parser.add_argument("--data-bits", type=int, default=18)
    parser.add_argument("--word-bits", type=int, default=25)
    parser.add_argument("--batch", type=int, default=250)
    parser.add_argument("--utilization", type=float, default=0.8)
    parser.add_argument("--build-hours", nargs="+", type=float, default=[], help="hours to build a design, one per platform; needed with --host-us")
    parser.add_argument("--host-us", nargs="*", default=[], metavar="CASE=US", help="host's best µs/solve per case label")
    args = parser.parse_args(argv)
    host = {k: float(v) for k, v in (item.split("=") for item in args.host_us)}
    if host and len(args.build_hours) != len(args.platforms):
        parser.error("--host-us needs --build-hours with one value per platform")
    cards = {option: _resolve(option, args.config_dir) for option in args.platforms}
    build = {option: hours * 3600 for option, hours in zip(args.platforms, args.build_hours)}

    workloads = []
    for n in args.sizes:
        for shared in (True, False):
            for k in args.factors:
                workloads.append(LargeWorkload("factor", n, k, args.factor_iterations, shared, args.data_bits, args.word_bits))
        workloads.append(LargeWorkload("dense", n, n, args.dense_iterations, True, args.data_bits, args.word_bits))
        for t in args.scenarios:
            workloads.append(LargeWorkload("cvar", n, t, args.cvar_iterations, True, args.data_bits, args.word_bits))

    header = "| case | platform | MAC/iter | matrix Mb | resident | lanes | proj units | limit | card µs/solve |"
    if host:
        header += " host µs | speedup | break-even solves |"
    print(f"{args.data_bits} x {args.word_bits} bits, batch {args.batch}, utilization {args.utilization:g}\n")
    print(header)
    print("|" + "---|" * (header.count("|") - 1))
    for w in workloads:
        size = "" if w.family == "dense" else f"-{w.size}"
        case = f"{w.family}-{w.n}{size}-{'shared' if w.shared else 'per-solve'}"
        for name, card in cards.items():
            e = estimate_large(w, card, args.batch, args.utilization)
            line = (
                f"| {case} | {name} | {w.macs_per_iteration():,} | {w.matrix_words * w.data_bits / 1e6:.1f} | {'yes' if e.resident else 'no'} "
                f"| {e.lanes} | {e.projection_units} | {e.limited_by} | {e.card_us:,.1f} |"
            )
            if case in host:
                v = gate(e, host[case], math.inf, build[name], margin=2.0)
                even = "never" if v.break_even_solves is None else f"{v.break_even_solves:.2g}"
                line += f" {v.host_us:,.1f} | {v.speedup:.2f}x | {even} |"
            elif host:
                line += " | | |"
            print(line)


def main(argv: list[str] | None = None) -> None:
    if "--large" in (sys.argv[1:] if argv is None else argv):
        large_main(argv)
        return
    from .bench import FAMILIES

    parser = argparse.ArgumentParser(prog="python -m dau_optimizer.model", description=__doc__.splitlines()[0])
    parser.add_argument("--platform", required=True, metavar="OPTION", help="platform option, e.g. platforms/example/probe")
    parser.add_argument("--config-dir", help="config directory holding platform options of your own")
    parser.add_argument("--batch", type=int, default=10_000)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--word-bits", type=int, nargs="+", default=[32, 18])
    parser.add_argument("--utilization", type=float, default=1.0, help="largest fraction of each resource the engines may take")
    parser.add_argument("--solves", type=float, default=None, help="solves of each structure over its life (default: one batch)")
    parser.add_argument("--build-minutes", type=float, help="minutes to build a design for one structure; needed with --host-us")
    parser.add_argument("--margin", type=float, default=1.5)
    parser.add_argument("--host-us", nargs="*", default=[], metavar="FAMILY=US", help="best host µs/solve per family, from the bench")
    args = parser.parse_args(argv)
    host = {k: float(v) for k, v in (item.split("=") for item in args.host_us)}
    if host and args.build_minutes is None:
        parser.error("--host-us needs --build-minutes")
    card = _resolve(args.platform, args.config_dir)

    print(
        f"{args.platform} ({card.part.name}), {card.clock_hz / 1e6:g} MHz, {card.link_bytes_per_second / 1e9:g} GB/s, "
        f"{card.job_seconds * 1e3:g} ms per job, batch {args.batch}\n"
    )
    header = "| family | method | bits | MAC/iter | DSP/lane | lanes | DSP/engine | engines | limit | cycles/solve | compute µs | link µs | card µs/solve |"
    if host:
        header += " host µs | split µs | speedup | break-even solves | verdict |"
    print(header)
    print("|" + "---|" * (header.count("|") - 1))
    for name, family in FAMILIES.items():
        qp = family.qp(family.sample(0))
        goldens = (
            [FastGradient(iterations=args.iterations), ADMM(iterations=args.iterations)]
            if name.startswith(("unmixing", "nnls", "mpc-condensed", "portfolio"))
            else [ADMM(iterations=args.iterations)]
        )
        for golden in goldens:
            for bits in args.word_bits:
                w = replace(Workload.of(golden, qp), word_bits=bits)
                e = estimate(w, card, args.batch, args.utilization)
                line = (
                    f"| {name} | {w.method} | {bits} | {e.macs_per_iteration} | {dsps_per_multiplier(bits, card.part.multiplier)} | {e.lanes} | {e.dsps_per_engine} "
                    f"| {e.engines} | {e.limited_by} | {e.cycles_per_solve} | {e.compute_us:.2f} | {e.link_us:.2f} | {e.card_us:.2f} |"
                )
                if name in host:
                    v = gate(e, host[name], args.solves or args.batch, args.build_minutes * 60, args.margin)
                    even = "never" if v.break_even_solves is None else f"{v.break_even_solves:.2g}"
                    line += f" {v.host_us:.2f} | {v.split_us:.2f} | {v.speedup:.2f}x | {even} | {'build' if v.build else 'STOP'} |"
                elif host:
                    line += " | | | | |"
                print(line)


if __name__ == "__main__":
    main()
