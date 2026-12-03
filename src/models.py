"""Service placement on a small cluster.

A placement maps each service to one server. It is feasible when every
service is placed once, no server exceeds its CPU or memory, and no
anti-affinity pair shares a server.

Cost has three parts that a scheduler actually trades off:

* power: each hosted service pays the server's power price
* data gravity: a service pays a migration penalty off the server that
  already holds its dataset
* traffic: a link pays its weight when the two services are on different
  servers, and nothing when they stay on the same server
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    name: str
    cpu: int
    memory: int
    # Extra cost of this service on each server, aligned with Instance.servers.
    # Empty means the dataset is not pinned.
    migration: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.cpu <= 0 or self.memory <= 0:
            raise ValueError(f"{self.name} must have positive CPU and memory demand")
        if any(value < 0 for value in self.migration):
            raise ValueError(f"{self.name} has a negative migration penalty")


@dataclass(frozen=True)
class Server:
    name: str
    cpu_capacity: int
    memory_capacity: int
    power_cost: float

    def __post_init__(self) -> None:
        if self.cpu_capacity <= 0 or self.memory_capacity <= 0:
            raise ValueError(f"{self.name} must have positive capacity")
        if self.power_cost <= 0:
            raise ValueError(f"{self.name} must have positive power cost")


@dataclass(frozen=True)
class Instance:
    """Services, servers, traffic links, and pairs that must not share a server."""

    name: str
    tasks: tuple[Task, ...]
    servers: tuple[Server, ...]
    traffic: tuple[tuple[int, int, float], ...] = ()
    separate: tuple[tuple[int, int], ...] = ()
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "tasks", tuple(self.tasks))
        object.__setattr__(self, "servers", tuple(self.servers))
        object.__setattr__(self, "traffic", tuple(self.traffic))
        object.__setattr__(self, "separate", tuple(self.separate))
        if not self.tasks or not self.servers:
            raise ValueError("an instance needs at least one task and one server")
        for task in self.tasks:
            if task.migration and len(task.migration) != len(self.servers):
                raise ValueError(f"{task.name} migration length does not match the server list")
        self._check_pairs(self.traffic, "traffic")
        self._check_pairs(self.separate, "anti-affinity")
        for _, _, weight in self.traffic:
            if weight <= 0:
                raise ValueError("traffic weight must be positive")

    def _check_pairs(self, pairs: tuple[tuple[int, ...], ...], label: str) -> None:
        for pair in pairs:
            if len(pair) < 2:
                raise ValueError(f"bad {label} pair {pair}")
            a, b = int(pair[0]), int(pair[1])
            if a == b or a < 0 or b < 0 or a >= len(self.tasks) or b >= len(self.tasks):
                raise ValueError(f"bad {label} pair {(a, b)}")

    @property
    def n_tasks(self) -> int:
        return len(self.tasks)

    @property
    def n_servers(self) -> int:
        return len(self.servers)


# task index -> server index
Assignment = dict[int, int]


def migration_penalty(instance: Instance, task_index: int, server_index: int) -> float:
    migration = instance.tasks[task_index].migration
    if not migration:
        return 0.0
    return float(migration[server_index])


def loads(instance: Instance, assignment: Assignment) -> tuple[list[int], list[int]]:
    cpu = [0] * instance.n_servers
    memory = [0] * instance.n_servers
    for task_index, server_index in assignment.items():
        task = instance.tasks[task_index]
        cpu[server_index] += task.cpu
        memory[server_index] += task.memory
    return cpu, memory


def _separated(instance: Instance, assignment: Assignment) -> bool:
    for first, second, *_rest in instance.separate:
        if assignment.get(first) is None or assignment.get(second) is None:
            continue
        if assignment[first] == assignment[second]:
            return False
    return True


def is_feasible(instance: Instance, assignment: Assignment) -> bool:
    if set(assignment) != set(range(instance.n_tasks)):
        return False
    if any(server_index < 0 or server_index >= instance.n_servers for server_index in assignment.values()):
        return False
    cpu, memory = loads(instance, assignment)
    for server_index, server in enumerate(instance.servers):
        if cpu[server_index] > server.cpu_capacity or memory[server_index] > server.memory_capacity:
            return False
    return _separated(instance, assignment)


def placement_cost(instance: Instance, assignment: Assignment) -> float:
    power = sum(instance.servers[assignment[i]].power_cost for i in range(instance.n_tasks))
    migration = sum(
        migration_penalty(instance, task_index, server_index)
        for task_index, server_index in assignment.items()
    )
    traffic = 0.0
    for first, second, weight in instance.traffic:
        if assignment[first] != assignment[second]:
            traffic += float(weight)
    return float(power + migration + traffic)


def format_assignment(instance: Instance, assignment: Assignment) -> str:
    cpu, memory = loads(instance, assignment)
    lines = []
    for task_index, server_index in sorted(assignment.items()):
        task = instance.tasks[task_index]
        server = instance.servers[server_index]
        moved = migration_penalty(instance, task_index, server_index)
        lines.append(
            f"  {task.name} (cpu {task.cpu}, mem {task.memory}) -> {server.name} "
            f"(power {server.power_cost:g}, migration {moved:g})"
        )
    for server_index, server in enumerate(instance.servers):
        lines.append(
            f"  {server.name} load cpu {cpu[server_index]}/{server.cpu_capacity}, "
            f"mem {memory[server_index]}/{server.memory_capacity}"
        )
    for first, second, weight in instance.traffic:
        same = assignment[first] == assignment[second]
        link = f"{instance.tasks[first].name}-{instance.tasks[second].name}"
        lines.append(f"  link {link}: {'on-box' if same else f'split +{weight:g}'}")
    lines.append(f"  total cost {placement_cost(instance, assignment):g}")
    return "\n".join(lines)
