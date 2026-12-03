# Quantum-Optimized Resource Allocation in Data Centers

Group: Ekshan Raj Verma, Sahil Shroff, Arvind Balajee Anantha Krishnan

Services are placed on a two-rack cluster. The cost is not a flat server price. It is power, plus a migration penalty when a service leaves the rack that already holds its data, plus the traffic weight of every link whose endpoints land on different racks. CPU, memory, and replica anti-affinity are hard constraints. The assignment is a QUBO, solved with QAOA on the small instances and compared with a power-only greedy packer and with exhaustive search.

## Formulation

Service \(i\) has CPU demand \(c_i\), memory demand \(m_i\), and a migration penalty \(g_{ij}\) on server \(j\). Server \(j\) has capacities \(C_j\), \(M_j\) and a power price \(p_j\). A link \((a,b)\) has weight \(t_{ab}\), paid only when the two services are separated. An anti-affinity pair is forbidden from sharing a server.

\[
x_{ij} \in \{0,1\}
\]

\[
\min
\sum_{i,j} (p_j + g_{ij}) x_{ij}
+
\sum_{(a,b)} t_{ab}\left(1 - \sum_j x_{aj} x_{bj}\right)
\]

\[
\sum_j x_{ij} = 1
\qquad
\sum_i c_i x_{ij} \le C_j
\qquad
\sum_i m_i x_{ij} \le M_j
\qquad
x_{aj} + x_{bj} \le 1
\]

The traffic term is quadratic, so links and data gravity do not add qubits. Capacity and anti-affinity inequalities become equalities with binary slack. Qiskit converts the QUBO into an Ising Hamiltonian \(H\). QAOA alternates \(\mathrm{e}^{-i\gamma H}\) with the mixer \(\mathrm{e}^{-i\beta \sum X}\). COBYLA updates the angles from the expectation value of \(H\). The returned placement is the lowest-cost feasible bitstring among the measurement shots and the most probable basis states.

Every solver uses that same objective and the same constraints. The classical baseline places larger services first, and for each one chooses the feasible server with the smallest immediate increase in power, migration, and traffic. It cannot undo an earlier placement. Exhaustive search scores every legal assignment with the same cost and is the optimum.

## Layout

| File | Role |
| --- | --- |
| `src/instances.py` | The racks, including the case a one-pass placement still misses |
| `src/qubo.py` | Power, migration, traffic, and the penalty constraints |
| `src/qaoa.py` | Hybrid loop and measurement |
| `src/classical.py` | Marginal-cost greedy and exhaustive search, same model as QAOA |
| `src/benchmark.py` | Comparison, CSV tables, figures |
| `run_benchmark.py` | Entry point |

The cost Hamiltonian is diagonal. The simulator applies those phases directly, then the X mixer. QAOA runs stay at or below 14 qubits. Larger instances are encoded so the qubit count is visible, and only the classical solvers are executed.

## Run

The environment in `.venv` is Python 3.12.

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest
.venv/bin/python run_benchmark.py
```

Figures and tables land in `results/`.

## Results

Approximation ratio is algorithm cost divided by the exhaustive-search cost. A ratio of 1 matches the optimum.

| Instance | Qubits | Optimum | Greedy | QAOA | Greedy ratio | QAOA ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| co_located | 12 | 2 | 2 | 2 | 1.00 | 1.00 |
| full_rack | 14 | 3 | 3 | 3 | 1.00 | 1.00 |
| hot_path | 14 | 4 | 4 | 4 | 1.00 | 1.00 |
| blocked_hot_pair | 14 | 7 | 11 | 7 | 1.57 | 1.00 |

On `hot_path`, giving the heuristic the traffic weight and the migration penalty removes the old gap. It keeps `web` with `cache` on rack-a and leaves `analytics` on rack-b, cost 4, the same placement QAOA returns.

`blocked_hot_pair` uses that same cost and the same CPU, memory, and assignment rules. `batch` is largest, and by itself it is cheaper on rack-a, so the one pass puts it there. `web` and `cache` then no longer fit on that rack and both go to rack-b, cost 11. The optimum reserves rack-a for the pair and sends `batch` to rack-b, cost 7. QAOA returns that placement. The heuristic is feasible and fully informed; it loses because it cannot revise the first decision.

On the synthetic family the same cost is used, with a few random neighbor links. QAOA was run only while the encoding stayed at or below 14 qubits.

| Tasks | Qubits | Optimum | Greedy | Exhaustive time |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 11 | 3 | 3 | < 0.001 s |
| 3 | 14 | 4 | 4 | < 0.001 s |
| 4 | 16 | 6 | 6 | < 0.001 s |
| 6 | 23 | 11 | 11 | 0.0001 s |
| 8 | 28 | 13 | no feasible plan | 0.0004 s |
| 12 | 40 | 18 | no feasible plan | 0.007 s |
| 16 | 48 | 24 | no feasible plan | 0.14 s |
| 18 | 52 | 26 | 32 | 0.60 s |

## Where QAOA beats local search

The showcase above includes easy clusters, so the one-pass heuristic often matches the optimum. The scheduler-trap family is the comparison against a classical algorithm that gets stuck.

`batch` is placed first and takes the cheap rack. `web` and `cache` then share the expensive rack. Greedy hill-climbing may move one or two services, and every such move is still legal only if it lowers the same cost. None of them reaches the optimum, which is to reserve the cheap rack for `web` and `cache`. QAOA uses that same cost and the same constraints.

| Expensive-rack power | Optimum | Greedy + local search | QAOA | Local-search ratio | QAOA ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 6 | 9 | 6 | 1.50 | 1.00 |
| 6 | 8 | 13 | 8 | 1.63 | 1.00 |
| 8 | 10 | 17 | 10 | 1.70 | 1.00 |
| 10 | 12 | 21 | 12 | 1.75 | 1.00 |

Trying all six insertion orders also finds the optimum at three services, and exhaustive search does too, in well under a millisecond. The advantage on this benchmark is solution quality against greedy search that cannot leave its local minimum. It is not a runtime advantage over enumerating the assignments.

## Harder constraints

`tight_separation` adds a fourth job and an anti-affinity rule. Each center has 3 CPU and 3 memory. `batch` cannot share a center with `web` because that pair needs 4 CPU, and it cannot share a center with `cache` because the pair is forbidden. The only legal packing is `{web, cache}` on one center and `{batch, worker}` on the other. Two of the 16 assignments survive.

`web` and `cache` already have their data on the cheap center. `batch` and `worker` have theirs on the expensive center. Keeping each pair where its data lives costs 22. The other legal packing moves all four jobs off their data and costs 54.

One pass still seats `batch` on the cheap center, because power 1 plus a migration of 8 is cheaper than power 10. `cache` then cannot join it. Local search tries every one-job and two-job repair, and each one breaks the CPU limit or the anti-affinity rule, so it stays at 54. QAOA, depth 2 on 16 qubits, returns the packing of cost 22. So does trying all 24 seating orders, and so does listing the 16 assignments. The ratio against local search is 54/22 = 2.45. The run took about 1.3 seconds; enumeration is still the faster solver.

## How to read the quantum numbers

On `blocked_hot_pair` (depth p = 2) about 2.5% of the probability sits on the optimal assignment, and that assignment is also the single most likely bitstring. On `co_located` the most likely bitstring is a feasible but expensive layout (cost 10); the optimum is still in the shot record. Taking the best feasible sample from several thousand shots is the usual QAOA readout.

Exhaustive search is still the faster solver on every instance this simulator can run. Its time follows \(k^{n}\). The QUBO grows because each service-server pair is a qubit and each capacity bit adds slack: 11 qubits at 2 services, 52 qubits at 18. The useful statement at this size is about placement quality.

## Figures

- `results/cost_comparison.png` — power + traffic + migration for optimum, greedy, and QAOA
- `results/approximation_ratio.png` — cost divided by the optimum
- `results/scaling.png` — qubit count, and exhaustive-search time on a log scale
- `results/convergence.png` — Hamiltonian expectation during the best COBYLA restart on `blocked_hot_pair`
- `results/scheduler_trap_cost.png` — optimum, local search, and QAOA as the expensive rack gets costlier
- `results/scheduler_trap_ratio.png` — approximation ratio on that same sweep
