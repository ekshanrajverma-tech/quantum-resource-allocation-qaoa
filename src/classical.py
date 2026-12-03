"""Classical baselines under the same model QAOA solves.

Both the heuristic and exhaustive search use the full cost (power, migration,
and traffic) and the same feasibility rules (one server per service, CPU,
memory, anti-affinity). The heuristic is one pass: larger services first,
each placed on the feasible server with the smallest immediate cost increase.
It cannot revise an earlier choice, so it can still miss the global minimum.
Exhaustive search enumerates the k^n assignments and is the optimum.
"""

from __future__ import annotations

from itertools import combinations, permutations, product

from src.models import Assignment, Instance, is_feasible, migration_penalty, placement_cost


def _respects_affinity(instance: Instance, assignment: Assignment, task_index: int, server_index: int) -> bool:
    for first, second, *_rest in instance.separate:
        other = None
        if first == task_index:
            other = second
        elif second == task_index:
            other = first
        if other is not None and assignment.get(other) == server_index:
            return False
    return True


def _incremental_cost(instance: Instance, assignment: Assignment, task_index: int, server_index: int) -> float:
    """Power, migration, and traffic to services that are already placed."""
    cost = instance.servers[server_index].power_cost + migration_penalty(instance, task_index, server_index)
    for first, second, weight in instance.traffic:
        if first == task_index:
            other = second
        elif second == task_index:
            other = first
        else:
            continue
        if other in assignment and assignment[other] != server_index:
            cost += float(weight)
    return cost


def _largest_first(instance: Instance) -> list[int]:
    return sorted(
        range(instance.n_tasks),
        key=lambda i: (
            -(instance.tasks[i].cpu + instance.tasks[i].memory),
            -instance.tasks[i].cpu,
            -instance.tasks[i].memory,
            instance.tasks[i].name,
        ),
    )


def greedy_marginal_cost(instance: Instance, order: list[int] | None = None) -> Assignment | None:
    """Place services one at a time onto the feasible server with the lowest added cost.

    The default order is largest-first. The added cost uses the same objective
    as QAOA. A server is feasible only when the remaining CPU, remaining
    memory, and anti-affinity rules allow it. Ties break toward the lower
    server index. An earlier placement is never revised.
    """
    task_order = list(order) if order is not None else _largest_first(instance)
    remaining_cpu = [server.cpu_capacity for server in instance.servers]
    remaining_mem = [server.memory_capacity for server in instance.servers]
    assignment: Assignment = {}
    for task_index in task_order:
        task = instance.tasks[task_index]
        candidates = []
        for server_index in range(instance.n_servers):
            fits = task.cpu <= remaining_cpu[server_index] and task.memory <= remaining_mem[server_index]
            if fits and _respects_affinity(instance, assignment, task_index, server_index):
                added = _incremental_cost(instance, assignment, task_index, server_index)
                candidates.append((added, server_index))
        if not candidates:
            return None
        _, server_index = min(candidates)
        assignment[task_index] = server_index
        remaining_cpu[server_index] -= task.cpu
        remaining_mem[server_index] -= task.memory
    return assignment


def local_search(instance: Instance, start: Assignment | None = None) -> Assignment | None:
    """Hill-climb from the greedy placement by moving one or two services at a time.

    Each step keeps the same constraints and accepts only a strictly cheaper
    feasible placement. The search stops at a local minimum. On the scheduler
    traps, that minimum is not the global one: reaching it requires moving
    every service at once.
    """
    current = greedy_marginal_cost(instance) if start is None else dict(start)
    if current is None:
        return None
    current_cost = placement_cost(instance, current)
    improved = True
    while improved:
        improved = False
        for count in (1, 2):
            for chosen in combinations(range(instance.n_tasks), count):
                for servers in product(range(instance.n_servers), repeat=count):
                    if all(current[task] == server for task, server in zip(chosen, servers)):
                        continue
                    trial = dict(current)
                    for task, server in zip(chosen, servers):
                        trial[task] = server
                    if not is_feasible(instance, trial):
                        continue
                    cost = placement_cost(instance, trial)
                    if cost < current_cost - 1e-9:
                        current = trial
                        current_cost = cost
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
    return current


def best_insertion_order(instance: Instance) -> Assignment | None:
    """Best one-pass placement over every service order.

    There are n! orders, so this is only for the three- and four-service traps.
    It uses the same cost and the same constraints as QAOA.
    """
    if instance.n_tasks > 7:
        raise ValueError("too many insertion orders to enumerate")
    best: Assignment | None = None
    best_cost: float | None = None
    for order in permutations(range(instance.n_tasks)):
        assignment = greedy_marginal_cost(instance, list(order))
        if assignment is None:
            continue
        cost = placement_cost(instance, assignment)
        if best_cost is None or cost < best_cost:
            best = assignment
            best_cost = cost
    return best


def brute_force(instance: Instance) -> tuple[Assignment | None, float | None, int]:
    """Return the minimum-cost feasible placement, its cost, and how many were feasible."""
    best: Assignment | None = None
    best_cost: float | None = None
    n_feasible = 0
    for choices in product(range(instance.n_servers), repeat=instance.n_tasks):
        assignment = {task_index: choices[task_index] for task_index in range(instance.n_tasks)}
        if not is_feasible(instance, assignment):
            continue
        n_feasible += 1
        cost = placement_cost(instance, assignment)
        if best_cost is None or cost < best_cost:
            best = assignment
            best_cost = cost
    return best, best_cost, n_feasible
