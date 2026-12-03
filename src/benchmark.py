"""Run the micro-datacenter study and write tables and figures."""

from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[1] / ".mplconfig"),
)

import matplotlib.pyplot as plt
import numpy as np

from src.classical import best_insertion_order, brute_force, greedy_marginal_cost, local_search
from src.instances import scale_instance, scheduler_trap_family, showcase_instances
from src.models import Assignment, Instance, format_assignment, placement_cost
from src.qaoa import QAOAResult, solve_qaoa
from src.qubo import encode

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Same constraints and objective for every solver. The blocked pair gets a
# deeper circuit because the cheap rack has to be left for the hot services.
QAOA_SETTINGS = {
    "co_located": dict(reps=1, maxiter=60, restarts=3, shots=4096, top_k=32),
    "full_rack": dict(reps=1, maxiter=80, restarts=3, shots=4096, top_k=32),
    "hot_path": dict(reps=2, maxiter=100, restarts=4, shots=8192, top_k=64),
    "blocked_hot_pair": dict(reps=2, maxiter=100, restarts=4, shots=8192, top_k=64),
}


@dataclass
class QualityRow:
    instance: Instance
    optimal: Assignment
    optimal_cost: float
    n_feasible: int
    brute_s: float
    greedy: Assignment | None
    greedy_cost: float | None
    greedy_s: float
    n_qubits: int
    n_slack: int
    penalty: float
    qaoa: QAOAResult


def _ratio(cost: float | None, optimal: float) -> float | None:
    if cost is None:
        return None
    return cost / optimal


def _tick(name: str) -> str:
    words = name.split("_")
    if len(words) <= 2:
        return "\n".join(words)
    mid = len(words) // 2
    return " ".join(words[:mid]) + "\n" + " ".join(words[mid:])


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def run_quality(instance: Instance, seed: int = 7) -> QualityRow:
    print(f"\n=== {instance.name} ===")
    print(instance.note)
    encoded = encode(instance)
    print(
        f"QUBO qubits: {encoded.n_qubits} "
        f"({encoded.n_assignment_vars} assignment + {encoded.n_slack_vars} slack), "
        f"penalty {encoded.penalty:g}, Hamiltonian terms {len(encoded.hamiltonian)}"
    )

    t0 = time.perf_counter()
    optimal, optimal_cost, n_feasible = brute_force(instance)
    brute_s = time.perf_counter() - t0
    if optimal is None or optimal_cost is None:
        raise RuntimeError(f"{instance.name} has no feasible placement")
    print(f"Optimal cost {optimal_cost:g}  ({n_feasible} feasible placements, {brute_s:.4f}s)")
    print(format_assignment(instance, optimal))

    t1 = time.perf_counter()
    greedy = greedy_marginal_cost(instance)
    greedy_s = time.perf_counter() - t1
    greedy_cost = None if greedy is None else placement_cost(instance, greedy)
    print(f"Greedy cost {_fmt(greedy_cost, 0)}  (ratio {_fmt(_ratio(greedy_cost, optimal_cost))})")
    if greedy is not None:
        print(format_assignment(instance, greedy))

    settings = QAOA_SETTINGS[instance.name]
    print(f"QAOA p={settings['reps']}, restarts={settings['restarts']}, maxiter={settings['maxiter']}")
    qaoa = solve_qaoa(encoded, seed=seed, optimal=optimal, verbose=True, **settings)
    print(
        f"QAOA cost {_fmt(qaoa.cost, 0)}  ratio {_fmt(_ratio(qaoa.cost, optimal_cost))}  "
        f"time {qaoa.runtime_s:.1f}s  evals {qaoa.evaluations}"
    )
    print(
        f"most probable bitstring: cost {_fmt(qaoa.mode_cost, 0)}, "
        f"probability {qaoa.mode_probability:.4f}, feasible={qaoa.mode_feasible}"
    )
    print(
        f"P(optimal assignment)={_fmt(qaoa.optimal_probability)}, "
        f"P(any feasible)={_fmt(qaoa.feasible_probability)}"
    )
    if qaoa.assignment is not None:
        print(format_assignment(instance, qaoa.assignment))

    return QualityRow(
        instance=instance,
        optimal=optimal,
        optimal_cost=optimal_cost,
        n_feasible=n_feasible,
        brute_s=brute_s,
        greedy=greedy,
        greedy_cost=greedy_cost,
        greedy_s=greedy_s,
        n_qubits=encoded.n_qubits,
        n_slack=encoded.n_slack_vars,
        penalty=encoded.penalty,
        qaoa=qaoa,
    )


@dataclass
class ScaleRow:
    name: str
    n_tasks: int
    n_servers: int
    n_qubits: int
    n_slack: int
    brute_s: float
    optimal_cost: float
    greedy_cost: float | None
    greedy_ratio: float | None
    qaoa_cost: float | None
    qaoa_ratio: float | None
    qaoa_s: float | None


def run_scaling(task_counts: list[int], qaoa_qubit_limit: int = 14) -> list[ScaleRow]:
    rows: list[ScaleRow] = []
    for n_tasks in task_counts:
        instance = scale_instance(n_tasks)
        encoded = encode(instance)
        t0 = time.perf_counter()
        optimal, optimal_cost, _ = brute_force(instance)
        brute_s = time.perf_counter() - t0
        if optimal is None or optimal_cost is None:
            raise RuntimeError(f"{instance.name} is infeasible")
        greedy = greedy_marginal_cost(instance)
        greedy_cost = None if greedy is None else placement_cost(instance, greedy)
        qaoa_cost = None
        qaoa_s = None
        if encoded.n_qubits <= qaoa_qubit_limit:
            print(f"\n=== scaling QAOA {instance.name} ({encoded.n_qubits} qubits) ===")
            result = solve_qaoa(
                encoded,
                reps=1,
                maxiter=40,
                restarts=2,
                shots=2048,
                top_k=32,
                seed=11,
                optimal=optimal,
                verbose=True,
            )
            qaoa_cost = result.cost
            qaoa_s = result.runtime_s
            print(
                f"optimal {optimal_cost:g}  greedy {_fmt(greedy_cost, 0)}  "
                f"qaoa {_fmt(qaoa_cost, 0)}  time {result.runtime_s:.1f}s"
            )
        else:
            print(
                f"{instance.name}: {encoded.n_qubits} qubits, "
                f"optimal {optimal_cost:g}, greedy {_fmt(greedy_cost, 0)}, "
                f"exhaustive {brute_s:.4f}s (QAOA skipped)"
            )
        rows.append(
            ScaleRow(
                name=instance.name,
                n_tasks=n_tasks,
                n_servers=instance.n_servers,
                n_qubits=encoded.n_qubits,
                n_slack=encoded.n_slack_vars,
                brute_s=brute_s,
                optimal_cost=optimal_cost,
                greedy_cost=greedy_cost,
                greedy_ratio=_ratio(greedy_cost, optimal_cost),
                qaoa_cost=qaoa_cost,
                qaoa_ratio=_ratio(qaoa_cost, optimal_cost),
                qaoa_s=qaoa_s,
            )
        )
    return rows


def _write_quality_csv(rows: list[QualityRow], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "instance",
                "tasks",
                "servers",
                "qubits",
                "slack_qubits",
                "penalty",
                "qaoa_reps",
                "optimal_cost",
                "greedy_cost",
                "qaoa_cost",
                "greedy_ratio",
                "qaoa_ratio",
                "qaoa_feasible",
                "mode_feasible",
                "mode_cost",
                "mode_probability",
                "optimal_probability",
                "feasible_probability",
                "qaoa_seconds",
                "brute_seconds",
                "evaluations",
                "hamiltonian_terms",
                "cnots",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "instance": row.instance.name,
                    "tasks": row.instance.n_tasks,
                    "servers": row.instance.n_servers,
                    "qubits": row.n_qubits,
                    "slack_qubits": row.n_slack,
                    "penalty": row.penalty,
                    "qaoa_reps": row.qaoa.reps,
                    "optimal_cost": row.optimal_cost,
                    "greedy_cost": row.greedy_cost,
                    "qaoa_cost": row.qaoa.cost,
                    "greedy_ratio": _ratio(row.greedy_cost, row.optimal_cost),
                    "qaoa_ratio": _ratio(row.qaoa.cost, row.optimal_cost),
                    "qaoa_feasible": row.qaoa.feasible,
                    "mode_feasible": row.qaoa.mode_feasible,
                    "mode_cost": row.qaoa.mode_cost,
                    "mode_probability": row.qaoa.mode_probability,
                    "optimal_probability": row.qaoa.optimal_probability,
                    "feasible_probability": row.qaoa.feasible_probability,
                    "qaoa_seconds": round(row.qaoa.runtime_s, 3),
                    "brute_seconds": f"{row.brute_s:.6f}",
                    "evaluations": row.qaoa.evaluations,
                    "hamiltonian_terms": row.qaoa.hamiltonian_terms,
                    "cnots": row.qaoa.cnots,
                }
            )


def _write_scaling_csv(rows: list[ScaleRow], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].__dict__.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def _write_history(row: QualityRow, path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["evaluation", "expectation"])
        for index, value in enumerate(row.qaoa.history, start=1):
            writer.writerow([index, value])


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
        }
    )


def plot_costs(rows: list[QualityRow], path: Path) -> None:
    _style()
    labels = [_tick(row.instance.name) for row in rows]
    x = np.arange(len(rows))
    width = 0.25
    optimal = [row.optimal_cost for row in rows]
    greedy = [row.greedy_cost if row.greedy_cost is not None else 0 for row in rows]
    qaoa = [row.qaoa.cost if row.qaoa.cost is not None else 0 for row in rows]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.bar(x - width, optimal, width, label="Exhaustive optimum", color="#1b4f72")
    ax.bar(x, greedy, width, label="Marginal-cost greedy", color="#b9770e")
    ax.bar(x + width, qaoa, width, label="QAOA best sample", color="#117a65")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Placement cost")
    ax.set_title("Service placement cost (power, traffic, and migration)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_ratios(rows: list[QualityRow], path: Path) -> None:
    _style()
    labels = [_tick(row.instance.name) for row in rows]
    x = np.arange(len(rows))
    width = 0.35
    greedy = [_ratio(row.greedy_cost, row.optimal_cost) or 0 for row in rows]
    qaoa = [_ratio(row.qaoa.cost, row.optimal_cost) or 0 for row in rows]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.bar(x - width / 2, greedy, width, label="Marginal-cost greedy", color="#b9770e")
    ax.bar(x + width / 2, qaoa, width, label="QAOA", color="#117a65")
    ax.axhline(1.0, color="#1b4f72", linewidth=1, linestyle="--", label="Optimum (ratio 1)")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Approximation ratio  (cost / optimal)")
    ax.set_title("Lower is better. 1.0 matches exhaustive search.")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_scaling(rows: list[ScaleRow], path: Path) -> None:
    _style()
    tasks = [row.n_tasks for row in rows]
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 6.4), sharex=True)
    axes[0].plot(tasks, [row.n_qubits for row in rows], marker="o", color="#1b4f72")
    axes[0].set_ylabel("Qubits after slack encoding")
    axes[0].set_title("QUBO size grows with every task and every capacity bit")
    axes[1].plot(tasks, [row.brute_s for row in rows], marker="s", color="#922b21")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Exhaustive search seconds")
    axes[1].set_xlabel("Number of tasks (2 servers)")
    axes[1].set_title("Exhaustive search time on a log scale (straight line means exponential)")
    axes[1].set_xticks(tasks)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_convergence(row: QualityRow, path: Path) -> None:
    _style()
    history = row.qaoa.history
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.plot(range(1, len(history) + 1), history, color="#117a65", linewidth=1.4)
    ax.set_xlabel("Cost evaluations in the best restart")
    ax.set_ylabel("Expectation of the cost Hamiltonian")
    ax.set_title(f"QAOA optimization trace ({row.instance.name}, p={row.qaoa.reps})")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_summary(quality: list[QualityRow], scaling: list[ScaleRow], path: Path) -> None:
    lines = [
        "Quantum-optimized resource allocation: run summary",
        "",
        "Approximation ratio = algorithm cost / exhaustive-search cost. 1.0 is optimal.",
        "",
        "Returned QAOA cost is the best feasible bitstring among the shots and the most probable states.",
        "Mode cost is the single most probable bitstring, before that selection.",
        "",
        f"{'instance':<18} {'qubits':>7} {'optimal':>8} {'greedy':>8} {'qaoa':>8} {'mode':>8} {'g-ratio':>8} {'q-ratio':>8} {'P(opt)':>8}",
    ]
    for row in quality:
        lines.append(
            f"{row.instance.name:<18} {row.n_qubits:7d} {row.optimal_cost:8.1f} "
            f"{(row.greedy_cost if row.greedy_cost is not None else float('nan')):8.1f} "
            f"{(row.qaoa.cost if row.qaoa.cost is not None else float('nan')):8.1f} "
            f"{(row.qaoa.mode_cost if row.qaoa.mode_cost is not None else float('nan')):8.1f} "
            f"{(_ratio(row.greedy_cost, row.optimal_cost) or float('nan')):8.3f} "
            f"{(_ratio(row.qaoa.cost, row.optimal_cost) or float('nan')):8.3f} "
            f"{(row.qaoa.optimal_probability if row.qaoa.optimal_probability is not None else float('nan')):8.3f}"
        )
    lines.append("")
    lines.append(f"{'scale':<16} {'tasks':>6} {'qubits':>7} {'opt':>6} {'greedy':>8} {'qaoa':>8} {'brute_s':>10}")
    for row in scaling:
        qaoa = "—" if row.qaoa_cost is None else f"{row.qaoa_cost:.1f}"
        greedy = "—" if row.greedy_cost is None else f"{row.greedy_cost:.1f}"
        lines.append(
            f"{row.name:<16} {row.n_tasks:6d} {row.n_qubits:7d} {row.optimal_cost:6.1f} "
            f"{greedy:>8} {qaoa:>8} {row.brute_s:10.4f}"
        )
    path.write_text("\n".join(lines) + "\n")


@dataclass
class TrapRow:
    power: float
    optimal_cost: float
    greedy_cost: float
    local_cost: float
    order_cost: float
    qaoa_cost: float | None
    qaoa_ratio: float | None
    local_ratio: float


def run_scheduler_traps() -> list[TrapRow]:
    """Sweep the expensive-rack price on instances whose local minimum is not global.

    Greedy placement plus one- and two-service hill-climbing uses the same
    cost and the same constraints as QAOA. On this family it cannot reach the
    optimum. QAOA is scored the same way.
    """
    rows: list[TrapRow] = []
    print("\n=== scheduler traps: local search versus QAOA ===")
    for instance in scheduler_trap_family():
        optimal, optimal_cost, _ = brute_force(instance)
        if optimal is None or optimal_cost is None:
            raise RuntimeError(f"{instance.name} has no feasible placement")
        greedy = greedy_marginal_cost(instance)
        searched = local_search(instance)
        ordered = best_insertion_order(instance)
        if greedy is None or searched is None or ordered is None:
            raise RuntimeError(f"{instance.name} classical search failed")
        greedy_cost = placement_cost(instance, greedy)
        local_cost = placement_cost(instance, searched)
        order_cost = placement_cost(instance, ordered)
        encoded = encode(instance)
        result = solve_qaoa(
            encoded,
            reps=2,
            maxiter=80,
            restarts=3,
            shots=4096,
            top_k=64,
            seed=7,
            optimal=optimal,
            verbose=True,
        )
        row = TrapRow(
            power=instance.servers[1].power_cost,
            optimal_cost=optimal_cost,
            greedy_cost=greedy_cost,
            local_cost=local_cost,
            order_cost=order_cost,
            qaoa_cost=result.cost,
            qaoa_ratio=_ratio(result.cost, optimal_cost),
            local_ratio=local_cost / optimal_cost,
        )
        rows.append(row)
        print(
            f"{instance.name}: optimal {optimal_cost:g}, "
            f"greedy {greedy_cost:g}, local search {local_cost:g}, "
            f"best order {order_cost:g}, QAOA {_fmt(result.cost, 0)}"
        )
    return rows


def _write_trap_csv(rows: list[TrapRow], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].__dict__.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def plot_trap_costs(rows: list[TrapRow], path: Path) -> None:
    _style()
    power = [row.power for row in rows]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(power, [row.optimal_cost for row in rows], marker="o", color="#1b4f72", label="Exhaustive optimum")
    ax.plot(
        power,
        [row.local_cost for row in rows],
        marker="s",
        color="#b9770e",
        label="Greedy + local search",
    )
    qaoa = [row.qaoa_cost if row.qaoa_cost is not None else np.nan for row in rows]
    ax.plot(power, qaoa, marker="D", color="#117a65", label="QAOA")
    ax.set_xlabel("Power price of the expensive rack")
    ax.set_ylabel("Placement cost")
    ax.set_xticks(power)
    ax.set_title("Same constraints and cost. Local search stays above the optimum.")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_trap_ratios(rows: list[TrapRow], path: Path) -> None:
    _style()
    power = [row.power for row in rows]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.axhline(1.0, color="#1b4f72", linewidth=1, linestyle="--", label="Optimum (ratio 1)")
    ax.plot(power, [row.local_ratio for row in rows], marker="s", color="#b9770e", label="Greedy + local search")
    ax.plot(
        power,
        [row.qaoa_ratio if row.qaoa_ratio is not None else np.nan for row in rows],
        marker="D",
        color="#117a65",
        label="QAOA",
    )
    ax.set_xlabel("Power price of the expensive rack")
    ax.set_ylabel("Approximation ratio  (cost / optimal)")
    ax.set_xticks(power)
    ax.set_title("Lower is better. QAOA is scored against exhaustive search.")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    quality = [run_quality(instance) for instance in showcase_instances()]
    scaling = run_scaling([2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18])
    _write_quality_csv(quality, RESULTS / "quality.csv")
    _write_scaling_csv(scaling, RESULTS / "scaling.csv")
    trap = next(row for row in quality if row.instance.name == "blocked_hot_pair")
    for stale_name in ("convergence_complement_trap.csv", "convergence_hot_path.csv"):
        stale = RESULTS / stale_name
        if stale.exists():
            stale.unlink()
    _write_history(trap, RESULTS / "convergence_blocked_hot_pair.csv")
    plot_costs(quality, RESULTS / "cost_comparison.png")
    plot_ratios(quality, RESULTS / "approximation_ratio.png")
    plot_scaling(scaling, RESULTS / "scaling.png")
    plot_convergence(trap, RESULTS / "convergence.png")
    traps = run_scheduler_traps()
    _write_trap_csv(traps, RESULTS / "scheduler_traps.csv")
    plot_trap_costs(traps, RESULTS / "scheduler_trap_cost.png")
    plot_trap_ratios(traps, RESULTS / "scheduler_trap_ratio.png")
    write_summary(quality, scaling, RESULTS / "summary.txt")
    print("\nWrote results to", RESULTS)


if __name__ == "__main__":
    main()
