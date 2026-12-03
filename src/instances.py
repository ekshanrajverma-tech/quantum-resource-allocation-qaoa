"""Cluster snapshots a scheduler would actually score.

Power, traffic, and data gravity are all live in the cost. Every solver
sees that same cost and the same capacity and anti-affinity rules.
"""

from __future__ import annotations

import numpy as np

from src.models import Instance, Server, Task


def _racks(low_power: float, high_power: float, capacity: int) -> tuple[Server, Server]:
    return (
        Server("rack-a", cpu_capacity=capacity, memory_capacity=capacity, power_cost=low_power),
        Server("rack-b", cpu_capacity=capacity, memory_capacity=capacity, power_cost=high_power),
    )


def co_located() -> Instance:
    """API and cache fit together on the low-power rack, which also keeps their traffic local."""
    return Instance(
        name="co_located",
        tasks=(
            Task("api", cpu=1, memory=1),
            Task("cache", cpu=1, memory=1),
        ),
        servers=_racks(low_power=1, high_power=5, capacity=2),
        traffic=((0, 1, 4),),
        note="API and cache both fit on the low-power rack, so their traffic stays on-box.",
    )


def full_rack() -> Instance:
    """Three light services fill the low-power rack, and every link stays local."""
    return Instance(
        name="full_rack",
        tasks=(
            Task("web", cpu=1, memory=1),
            Task("cache", cpu=1, memory=1),
            Task("queue", cpu=1, memory=1),
        ),
        servers=_racks(low_power=1, high_power=6, capacity=3),
        traffic=((0, 1, 2), (1, 2, 2)),
        note="Three light services fill the low-power rack exactly.",
    )


def hot_path() -> Instance:
    """web and cache share a heavy link. analytics data already lives on rack-b.

    A cost-aware one-pass placement sees the migration penalty and the link,
    so it keeps web with cache on rack-a and leaves analytics on rack-b.
    """
    return Instance(
        name="hot_path",
        tasks=(
            Task("analytics", cpu=2, memory=2, migration=(3, 0)),
            Task("web", cpu=2, memory=2),
            Task("cache", cpu=1, memory=1),
        ),
        servers=_racks(low_power=1, high_power=2, capacity=3),
        traffic=((1, 2, 8),),
        note="Hot web-cache link. analytics is cheaper on rack-b, where its data already lives.",
    )


def blocked_hot_pair() -> Instance:
    """Same objective and constraints, but one pass fills the cheap rack too early.

    batch is the largest service and, considered alone, is cheaper on rack-a.
    After that, web and cache no longer fit there together, so the pass puts
    both on the expensive rack. The optimum reserves rack-a for web and cache
    and sends batch to rack-b. Nothing is hidden from the heuristic: it uses
    the same cost, and it rejects the same illegal placements.
    """
    return Instance(
        name="blocked_hot_pair",
        tasks=(
            Task("batch", cpu=2, memory=2),
            Task("web", cpu=2, memory=1),
            Task("cache", cpu=1, memory=2),
        ),
        servers=_racks(low_power=1, high_power=5, capacity=3),
        traffic=((1, 2, 10),),
        note="One pass seats batch on the cheap rack, which then cannot hold web and cache.",
    )


def replica_pair() -> Instance:
    """Two database replicas must not share a server. Used by the constraint test."""
    return Instance(
        name="replica_pair",
        tasks=(
            Task("db-primary", cpu=1, memory=1),
            Task("db-replica", cpu=1, memory=1),
        ),
        servers=_racks(low_power=1, high_power=1, capacity=2),
        separate=((0, 1),),
        note="Primary and replica cannot share a server.",
    )


def scheduler_trap(high_power: float, link_weight: float = 10) -> Instance:
    """Family of local minima for one-pass placement plus hill-climbing.

    batch fills the cheap rack if it is placed first. web and cache are the
    hot pair and fit together only on an empty rack. Once batch is seated,
    moving one or two services cannot reach the global placement, which keeps
    the pair on the cheap rack and sends batch to the expensive one.
    """
    if high_power <= 1:
        raise ValueError("the second rack must be strictly more expensive")
    if link_weight <= 0:
        raise ValueError("link weight must be positive")
    return Instance(
        name=f"trap_p{high_power:g}",
        tasks=(
            Task("batch", cpu=2, memory=2),
            Task("web", cpu=2, memory=1),
            Task("cache", cpu=1, memory=1),
        ),
        servers=_racks(low_power=1, high_power=high_power, capacity=3),
        traffic=((1, 2, link_weight),),
        note=f"Cheap rack power 1, expensive rack power {high_power:g}, web-cache link {link_weight:g}.",
    )


def tight_separation() -> Instance:
    """Capacity and anti-affinity leave two legal packings, and they differ in every job.

    web and cache share a link and their data already lives on the cheap center.
    batch and worker belong on the expensive center. batch cannot sit with web
    because that pair exceeds CPU, and it cannot sit with cache because of
    anti-affinity. One pass still seats batch on the cheap center: power 1 plus
    a migration of 8 beats power 10. From there every one-job or two-job move
    breaks a constraint, so local search stays on the expensive packing.
    """
    return Instance(
        name="tight_separation",
        tasks=(
            Task("batch", cpu=2, memory=2, migration=(8, 0)),
            Task("web", cpu=2, memory=1, migration=(0, 8)),
            Task("cache", cpu=1, memory=1, migration=(0, 8)),
            Task("worker", cpu=1, memory=1, migration=(8, 0)),
        ),
        servers=_racks(low_power=1, high_power=10, capacity=3),
        traffic=((1, 2, 10),),
        separate=((0, 2),),
        note="CPU forbids batch with web. Anti-affinity forbids batch with cache. Migration is 8.",
    )


def scheduler_trap_family() -> list[Instance]:
    # Link weight is 10, so these prices keep web and cache together on the
    # expensive rack after batch takes the cheap one. Moving one or two
    # services cannot reach the optimum from that placement.
    return [scheduler_trap(power) for power in (4, 6, 8, 10)]


def showcase_instances() -> list[Instance]:
    return [co_located(), full_rack(), hot_path(), blocked_hot_pair()]


def scale_instance(n_tasks: int, n_servers: int = 2, seed: int = 11) -> Instance:
    """Feasible packing plus a few traffic links, so larger cases stay communication-aware.

    Capacities are the loads of one feasible packing. Server s0 is the
    lower-power machine. Neighboring services may have a link, and the
    one-pass baseline scores that link the same way QAOA does.
    """
    if n_tasks < n_servers:
        raise ValueError("need at least as many tasks as servers")
    rng = np.random.default_rng(seed + n_tasks * 17 + n_servers)
    tasks = tuple(
        Task(f"svc{i}", cpu=int(rng.integers(1, 3)), memory=int(rng.integers(1, 3)))
        for i in range(n_tasks)
    )
    cpu_load = [0] * n_servers
    mem_load = [0] * n_servers
    order = sorted(range(n_tasks), key=lambda i: (-(tasks[i].cpu + tasks[i].memory), i))
    for task_index in order:
        server_index = min(range(n_servers), key=lambda j: (cpu_load[j] + mem_load[j], j))
        cpu_load[server_index] += tasks[task_index].cpu
        mem_load[server_index] += tasks[task_index].memory
    servers = tuple(
        Server(
            f"s{j}",
            cpu_capacity=cpu_load[j],
            memory_capacity=mem_load[j],
            power_cost=float(1 + j),
        )
        for j in range(n_servers)
    )
    traffic = []
    for left in range(n_tasks - 1):
        if int(rng.integers(0, 2)) == 1:
            traffic.append((left, left + 1, float(int(rng.integers(1, 3)))))
    return Instance(
        name=f"scale_n{n_tasks}_k{n_servers}",
        tasks=tasks,
        servers=servers,
        traffic=tuple(traffic),
        note="Capacities come from one feasible packing. Neighboring services may have traffic.",
    )
