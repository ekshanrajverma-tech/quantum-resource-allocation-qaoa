"""QUBO encoding of service placement.

Decision variables
    x_{i,j} in {0,1} is 1 when service i runs on server j.

Objective
    power       sum_{i,j} power_j * x_{i,j}
    migration   sum_{i,j} migration_{i,j} * x_{i,j}
    traffic     sum_{links (a,b)} weight * (1 - sum_j x_{a,j} x_{b,j})

The traffic term is quadratic: co-locating a and b on server j contributes
the product x_{a,j} x_{b,j}. No extra qubits are required for links or for
data gravity.

Constraints, enforced by penalties
    sum_j x_{i,j} = 1                         for every service i
    sum_i cpu_i * x_{i,j} <= CPU_j            for every server j
    sum_i mem_i * x_{i,j} <= MEM_j            for every server j
    x_{a,j} + x_{b,j} <= 1                    for every anti-affinity pair (a, b)

Each inequality becomes an equality with a binary-encoded slack. If the
load already exceeds capacity, no slack can cancel the residual, so the
penalty stays positive. Qiskit then substitutes x = (1 - Z) / 2 to produce
the cost Hamiltonian that QAOA minimizes.
"""

from __future__ import annotations

from dataclasses import dataclass

from qiskit.quantum_info import SparsePauliOp
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.converters import QuadraticProgramToQubo

from src.models import Assignment, Instance, is_feasible, migration_penalty


@dataclass
class EncodedProblem:
    instance: Instance
    program: QuadraticProgram
    qubo: QuadraticProgram
    hamiltonian: SparsePauliOp
    offset: float
    penalty: float
    # qubit index -> (task index, server index), assignment bits only
    assignment_qubits: tuple[tuple[int, int, int], ...]

    @property
    def n_qubits(self) -> int:
        return self.qubo.get_num_vars()

    @property
    def n_assignment_vars(self) -> int:
        return len(self.assignment_qubits)

    @property
    def n_slack_vars(self) -> int:
        return self.n_qubits - self.n_assignment_vars


def build_program(instance: Instance) -> QuadraticProgram:
    program = QuadraticProgram(instance.name)
    for task_index in range(instance.n_tasks):
        for server_index in range(instance.n_servers):
            program.binary_var(name=f"x_{task_index}_{server_index}")

    linear = {
        f"x_{task_index}_{server_index}": (
            instance.servers[server_index].power_cost
            + migration_penalty(instance, task_index, server_index)
        )
        for task_index in range(instance.n_tasks)
        for server_index in range(instance.n_servers)
    }
    # weight * (1 - sum_j x_aj x_bj): constant weight, and -weight on each co-location product.
    quadratic: dict[tuple[str, str], float] = {}
    constant = 0.0
    for first, second, weight in instance.traffic:
        constant += float(weight)
        for server_index in range(instance.n_servers):
            pair = (
                f"x_{first}_{server_index}",
                f"x_{second}_{server_index}",
            )
            quadratic[pair] = quadratic.get(pair, 0.0) - float(weight)
    program.minimize(constant=constant, linear=linear, quadratic=quadratic)

    for task_index in range(instance.n_tasks):
        program.linear_constraint(
            linear={
                f"x_{task_index}_{server_index}": 1
                for server_index in range(instance.n_servers)
            },
            sense="==",
            rhs=1,
            name=f"assign_{task_index}",
        )

    for server_index, server in enumerate(instance.servers):
        program.linear_constraint(
            linear={
                f"x_{task_index}_{server_index}": instance.tasks[task_index].cpu
                for task_index in range(instance.n_tasks)
            },
            sense="<=",
            rhs=server.cpu_capacity,
            name=f"cpu_{server_index}",
        )
        program.linear_constraint(
            linear={
                f"x_{task_index}_{server_index}": instance.tasks[task_index].memory
                for task_index in range(instance.n_tasks)
            },
            sense="<=",
            rhs=server.memory_capacity,
            name=f"mem_{server_index}",
        )

    for first, second, *_rest in instance.separate:
        for server_index in range(instance.n_servers):
            program.linear_constraint(
                linear={
                    f"x_{first}_{server_index}": 1,
                    f"x_{second}_{server_index}": 1,
                },
                sense="<=",
                rhs=1,
                name=f"separate_{first}_{second}_{server_index}",
            )
    return program


def encode(instance: Instance, penalty_scale: float = 1.0) -> EncodedProblem:
    """Convert the constrained program into a penalty QUBO and an Ising Hamiltonian.

    ``penalty_scale`` multiplies Qiskit's automatic penalty, which is chosen
    just large enough that violating a constraint costs more than any
    improvement in the placement objective.
    """
    if penalty_scale <= 0:
        raise ValueError("penalty_scale must be positive")
    program = build_program(instance)
    probe = QuadraticProgramToQubo()
    probe.convert(program)
    penalty = float(probe.penalty) * penalty_scale
    qubo = QuadraticProgramToQubo(penalty=penalty).convert(program)
    hamiltonian, offset = qubo.to_ising()
    assignment_qubits = []
    for qubit, variable in enumerate(qubo.variables):
        if not variable.name.startswith("x_"):
            continue
        _, task_text, server_text = variable.name.split("_")
        assignment_qubits.append((qubit, int(task_text), int(server_text)))
    return EncodedProblem(
        instance=instance,
        program=program,
        qubo=qubo,
        hamiltonian=hamiltonian,
        offset=float(offset),
        penalty=penalty,
        assignment_qubits=tuple(assignment_qubits),
    )


def decode_assignment(encoded: EncodedProblem, bits: list[int]) -> Assignment | None:
    """Read assignment bits. Return None when a task is not on exactly one server.

    Slack bits are ignored. A decoded placement can still be infeasible if it
    breaks a capacity constraint; callers check that separately.
    """
    chosen: dict[int, list[int]] = {task_index: [] for task_index in range(encoded.instance.n_tasks)}
    for qubit, task_index, server_index in encoded.assignment_qubits:
        if bits[qubit] == 1:
            chosen[task_index].append(server_index)
    assignment: Assignment = {}
    for task_index, servers in chosen.items():
        if len(servers) != 1:
            return None
        assignment[task_index] = servers[0]
    return assignment


def bits_from_index(index: int, n_qubits: int) -> list[int]:
    """Little-endian bits: qubit q is bit q of ``index``, matching ``Statevector``."""
    return [(index >> qubit) & 1 for qubit in range(n_qubits)]


def feasible_assignment(encoded: EncodedProblem, index: int) -> Assignment | None:
    assignment = decode_assignment(encoded, bits_from_index(index, encoded.n_qubits))
    if assignment is None or not is_feasible(encoded.instance, assignment):
        return None
    return assignment
