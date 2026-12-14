"""Rate and resource model for a card running a golden method over a batch.

Every board fact is a parameter: a :class:`Part` carries the FPGA's resources
from its data sheet and a :class:`Card` the clock, the host link rate and the
fixed cost of one job. :func:`estimate` sizes an engine for a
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
the method's matrices in block RAM. A lane multiplies two words exactly, so a
32-bit word takes four DSP48E1 (25 x 18 signed multipliers) and an 18-bit
word one. The fast gradient method's budget projection runs one bisection
round per cycle on ``n`` clamp-and-add units beside the lanes; ADMM clamps
``z`` on ``n + m`` units. LUTs per engine are estimated as
:data:`LUTS_PER_ENGINE` plus four per bit for each lane and each clamp unit
(accumulate, round, saturate, compare).

``python -m dau_optimizer.model`` prints the estimate for the problem
families; pass ``--host-us family=µs`` to apply the gate.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace

from .golden import ADMM, FastGradient
from .problems import QP

__all__ = ("XC7A200T", "XC7K325T", "Card", "Estimate", "Part", "Verdict", "Workload", "estimate", "gate")

BRAM36_BITS = 36 * 1024
LUTS_PER_ENGINE = 2_000
"""Control, sequencing and the register interface of one engine (assumed)."""


@dataclass(frozen=True)
class Part:
    """FPGA resources, from the vendor's data sheet."""

    name: str
    luts: int
    dsps: int
    bram36: int


XC7K325T = Part("XC7K325T", luts=203_800, dsps=840, bram36=445)
XC7A200T = Part("XC7A200T", luts=134_600, dsps=740, bram36=365)


@dataclass(frozen=True)
class Card:
    """A part on a board: the clock the engines run at, the measured
    host-to-card rate, the fixed cost of one job and the LUTs the board's
    shell (PCIe endpoint, memory controller, registers) leaves out of reach."""

    part: Part
    clock_hz: float
    link_bytes_per_second: float
    job_seconds: float
    shell_luts: int = 0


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


def dsps_per_multiplier(word_bits: int) -> int:
    """DSP48E1 slices for an exact signed ``word_bits`` x ``word_bits`` product.

    One slice multiplies 25 x 18 signed bits; wider operands split into a
    signed top part and unsigned lower parts of 24 and 17 bits.
    """
    a = 1 if word_bits <= 25 else 1 + math.ceil((word_bits - 25) / 24)
    b = 1 if word_bits <= 18 else 1 + math.ceil((word_bits - 18) / 17)
    return a * b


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
    dsps = lanes * dsps_per_multiplier(w.word_bits)
    projection_units = w.n if w.method == "fast-gradient" else w.n + w.m
    luts = LUTS_PER_ENGINE + 4 * w.word_bits * (lanes + projection_units)
    words_per_bram = BRAM36_BITS // w.word_bits
    matrix_bram = max(math.ceil(w.matrix_words() / words_per_bram), math.ceil(lanes / 2))
    bram = matrix_bram + math.ceil(w.vector_words() / words_per_bram)
    part = card.part
    fits = {
        "DSP": int(part.dsps * utilization) // dsps,
        "LUT": int((part.luts - card.shell_luts) * utilization) // luts,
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
    for lanes in range(1, card.part.dsps // dsps_per_multiplier(workload.word_bits) + 1):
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


def gate(estimate: Estimate, host_us: float, solves: float, build_seconds: float = 25 * 60, margin: float = 1.5) -> Verdict:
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


def main(argv: list[str] | None = None) -> None:
    from .bench import FAMILIES

    parts = {p.name: p for p in (XC7K325T, XC7A200T)}
    parser = argparse.ArgumentParser(prog="python -m dau_optimizer.model", description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=sorted(parts), default=XC7K325T.name)
    parser.add_argument("--clock-mhz", type=float, default=150.0)
    parser.add_argument("--link-gbps", type=float, default=3.36, help="host-to-card GB/s")
    parser.add_argument("--job-ms", type=float, default=0.36, help="fixed cost of one job")
    parser.add_argument("--shell-luts", type=int, default=30_000, help="LUTs the shell takes")
    parser.add_argument("--batch", type=int, default=10_000)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--word-bits", type=int, nargs="+", default=[32, 18])
    parser.add_argument("--utilization", type=float, default=1.0, help="largest fraction of each resource the engines may take")
    parser.add_argument("--solves", type=float, default=None, help="solves of each structure over its life (default: one batch)")
    parser.add_argument("--build-minutes", type=float, default=25.0)
    parser.add_argument("--margin", type=float, default=1.5)
    parser.add_argument("--host-us", nargs="*", default=[], metavar="FAMILY=US", help="best host µs/solve per family, from the bench")
    args = parser.parse_args(argv)
    card = Card(parts[args.part], args.clock_mhz * 1e6, args.link_gbps * 1e9, args.job_ms * 1e-3, args.shell_luts)
    host = {k: float(v) for k, v in (item.split("=") for item in args.host_us)}

    print(
        f"{card.part.name}, {args.clock_mhz:g} MHz, {args.link_gbps:g} GB/s, {args.job_ms:g} ms per job, {args.shell_luts} shell LUTs, batch {args.batch}\n"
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
            if name.startswith("portfolio")
            else [ADMM(iterations=args.iterations)]
        )
        for golden in goldens:
            for bits in args.word_bits:
                w = replace(Workload.of(golden, qp), word_bits=bits)
                e = estimate(w, card, args.batch, args.utilization)
                line = (
                    f"| {name} | {w.method} | {bits} | {e.macs_per_iteration} | {dsps_per_multiplier(bits)} | {e.lanes} | {e.dsps_per_engine} "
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
