"""Classical baselines on the cluster instances. QAOA is covered by the benchmark."""

import unittest

from src.classical import best_insertion_order, brute_force, greedy_marginal_cost, local_search
from src.instances import (
    blocked_hot_pair,
    co_located,
    full_rack,
    hot_path,
    replica_pair,
    scheduler_trap,
    tight_separation,
)
from src.models import is_feasible, placement_cost


class ClassicalBaselineTest(unittest.TestCase):
    def test_co_located_pair_stays_on_the_low_power_rack(self) -> None:
        instance = co_located()
        optimal, cost, _ = brute_force(instance)
        greedy = greedy_marginal_cost(instance)
        self.assertIsNotNone(optimal)
        self.assertIsNotNone(greedy)
        assert optimal is not None and greedy is not None and cost is not None
        self.assertTrue(is_feasible(instance, optimal))
        self.assertTrue(is_feasible(instance, greedy))
        self.assertEqual(cost, 2)
        self.assertEqual(placement_cost(instance, greedy), 2)
        self.assertEqual(optimal[0], optimal[1])

    def test_full_rack_uses_only_the_low_power_rack(self) -> None:
        instance = full_rack()
        optimal, cost, _ = brute_force(instance)
        greedy = greedy_marginal_cost(instance)
        assert optimal is not None and greedy is not None and cost is not None
        self.assertEqual(cost, 3)
        self.assertEqual(placement_cost(instance, greedy), 3)
        self.assertTrue(all(server == 0 for server in optimal.values()))

    def test_hot_path_cost_aware_greedy_matches_the_optimum(self) -> None:
        instance = hot_path()
        optimal, cost, n_feasible = brute_force(instance)
        greedy = greedy_marginal_cost(instance)
        assert optimal is not None and greedy is not None and cost is not None
        self.assertGreater(n_feasible, 0)
        # web + cache on rack-a (power 1+1), analytics on its data at rack-b (power 2).
        self.assertEqual(cost, 4)
        self.assertEqual(placement_cost(instance, greedy), 4)
        self.assertEqual(greedy, optimal)

    def test_blocked_pair_uses_the_same_cost_and_still_misses(self) -> None:
        instance = blocked_hot_pair()
        optimal, cost, n_feasible = brute_force(instance)
        greedy = greedy_marginal_cost(instance)
        assert optimal is not None and greedy is not None and cost is not None
        self.assertGreater(n_feasible, 0)
        self.assertTrue(is_feasible(instance, greedy))
        self.assertTrue(is_feasible(instance, optimal))
        # web + cache on the cheap rack, batch on the expensive one.
        self.assertEqual(cost, 7)
        self.assertEqual(optimal[0], 1)
        self.assertEqual(optimal[1], 0)
        self.assertEqual(optimal[2], 0)
        # The one-pass rule seats batch first because that step is locally cheapest.
        self.assertEqual(placement_cost(instance, greedy), 11)
        self.assertEqual(greedy[0], 0)
        self.assertEqual(greedy[1], greedy[2])
        searched = local_search(instance)
        assert searched is not None
        self.assertEqual(placement_cost(instance, searched), 11)
        ordered = best_insertion_order(instance)
        assert ordered is not None
        self.assertEqual(placement_cost(instance, ordered), cost)

    def test_trap_family_local_search_cannot_cross_the_gap(self) -> None:
        for power in (4, 10):
            instance = scheduler_trap(power)
            optimal, cost, _ = brute_force(instance)
            searched = local_search(instance)
            assert optimal is not None and searched is not None and cost is not None
            self.assertGreater(placement_cost(instance, searched), cost)
            ordered = best_insertion_order(instance)
            assert ordered is not None
            self.assertEqual(placement_cost(instance, ordered), cost)

    def test_tight_separation_blocks_every_small_repair(self) -> None:
        instance = tight_separation()
        optimal, cost, n_feasible = brute_force(instance)
        greedy = greedy_marginal_cost(instance)
        searched = local_search(instance)
        ordered = best_insertion_order(instance)
        assert optimal is not None and greedy is not None and searched is not None
        assert ordered is not None and cost is not None
        self.assertEqual(n_feasible, 2)
        self.assertEqual(cost, 22)
        # web + cache stay on the cheap rack, where their data lives. batch + worker take the other.
        self.assertEqual(optimal[1], 0)
        self.assertEqual(optimal[2], 0)
        self.assertEqual(optimal[0], 1)
        self.assertEqual(optimal[3], 1)
        self.assertEqual(placement_cost(instance, greedy), 54)
        self.assertEqual(placement_cost(instance, searched), 54)
        self.assertEqual(greedy[0], 0)
        self.assertEqual(greedy[1], 1)
        self.assertEqual(placement_cost(instance, ordered), cost)

    def test_replicas_cannot_share_a_server(self) -> None:
        instance = replica_pair()
        self.assertFalse(is_feasible(instance, {0: 0, 1: 0}))
        self.assertTrue(is_feasible(instance, {0: 0, 1: 1}))
        optimal, cost, n_feasible = brute_force(instance)
        greedy = greedy_marginal_cost(instance)
        assert optimal is not None and greedy is not None and cost is not None
        self.assertEqual(n_feasible, 2)
        self.assertNotEqual(optimal[0], optimal[1])
        self.assertNotEqual(greedy[0], greedy[1])
        self.assertEqual(cost, 2)


if __name__ == "__main__":
    unittest.main()
