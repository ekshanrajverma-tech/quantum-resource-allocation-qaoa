"""Encoding and one small QAOA run. The full study is run_benchmark.py."""

import unittest

import numpy as np

from src.classical import brute_force
from src.instances import co_located, hot_path, tight_separation
from src.models import placement_cost
from src.qaoa import apply_mixer, solve_qaoa
from src.qubo import bits_from_index, build_program, encode


class EncodingTest(unittest.TestCase):
    def test_ising_diagonal_matches_qubo_objective(self) -> None:
        encoded = encode(co_located())
        diagonal = np.real(np.asarray(encoded.hamiltonian.to_matrix(sparse=True).diagonal()))
        for index in range(diagonal.size):
            objective = encoded.qubo.objective.evaluate(bits_from_index(index, encoded.n_qubits))
            self.assertAlmostEqual(objective, diagonal[index] + encoded.offset, places=6)

    def test_mixer_flips_the_all_zero_state(self) -> None:
        # exp(-i * pi/2 * X) on each qubit sends |0> to -i|1>, so |00> goes to -|11>.
        state = np.zeros(4, dtype=np.complex128)
        state[0] = 1
        out = apply_mixer(state, np.pi / 2, 2)
        self.assertAlmostEqual(abs(out[3] + 1), 0.0, places=6)
        self.assertAlmostEqual(float(np.sum(np.abs(out[:3]))), 0.0, places=6)


class ObjectiveTest(unittest.TestCase):
    def test_program_objective_matches_power_traffic_and_migration(self) -> None:
        instance = hot_path()
        program = build_program(instance)
        names = [variable.name for variable in program.variables]
        optimal, cost, _ = brute_force(instance)
        assert optimal is not None and cost is not None
        values = [0] * len(names)
        for task_index, server_index in optimal.items():
            values[names.index(f"x_{task_index}_{server_index}")] = 1
        self.assertAlmostEqual(program.objective.evaluate(values), cost, places=6)
        self.assertAlmostEqual(cost, placement_cost(instance, optimal), places=6)


class QAOASmokeTest(unittest.TestCase):
    def test_easy_instance_reaches_the_optimum(self) -> None:
        instance = co_located()
        encoded = encode(instance)
        optimal, cost, _ = brute_force(instance)
        result = solve_qaoa(
            encoded,
            reps=1,
            maxiter=40,
            restarts=2,
            shots=1024,
            top_k=16,
            seed=7,
            optimal=optimal,
        )
        self.assertTrue(result.feasible)
        self.assertEqual(result.cost, cost)
        self.assertGreater(result.optimal_probability or 0.0, 0.05)


class TightSeparationTest(unittest.TestCase):
    def test_qaoa_reaches_the_only_cheap_packing(self) -> None:
        instance = tight_separation()
        optimal, cost, n_feasible = brute_force(instance)
        assert optimal is not None and cost is not None
        self.assertEqual(n_feasible, 2)
        encoded = encode(instance)
        self.assertEqual(encoded.n_qubits, 16)
        result = solve_qaoa(
            encoded,
            reps=2,
            maxiter=80,
            restarts=3,
            shots=8192,
            top_k=128,
            seed=7,
            optimal=optimal,
        )
        self.assertTrue(result.feasible)
        self.assertEqual(result.cost, cost)


class TrapEncodingTest(unittest.TestCase):
    def test_trap_optimal_is_feasible_in_the_qubo_variables(self) -> None:
        instance = hot_path()
        encoded = encode(instance)
        self.assertEqual(encoded.n_assignment_vars, 6)
        self.assertGreater(encoded.n_slack_vars, 0)
        self.assertEqual(encoded.n_qubits, encoded.n_assignment_vars + encoded.n_slack_vars)


if __name__ == "__main__":
    unittest.main()
