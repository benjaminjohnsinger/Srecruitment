"""Focused continuation tests: python -m unittest discover -s Analyses -p test_run_mcmc.py."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_mcmc as mcmc
import jax
import numpy as np


class InitialEnsembleTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "source.csv"
        self.positions = np.array([
            [0.2, 0.1, 0.3], [0.3, 0.2, 0.4],
            [0.4, 0.3, 0.5], [0.5, 0.4, 0.6],
        ])
        np.savetxt(self.path, np.concatenate([self.positions / 2, self.positions]), delimiter=",")
        self.names = ["BETA", "AGE_OBS_1", "XIMM", "DAYCARE"]
        self.bounds = np.array([[0, 1], [0, 1], [0, 0.05], [0, 1]])

    def load(self, n_walkers=4, **kwargs):
        return mcmc.load_initial_positions(
            jax.random.PRNGKey(1), self.path, 4, n_walkers,
            ["BETA", "AGE_OBS_1", "DAYCARE"], self.names, self.bounds, **kwargs,
        )

    def test_inserts_uniform_ximm_without_changing_source_coordinates(self):
        positions = self.load()
        self.assertEqual(positions.shape, (4, 4))
        self.assertTrue(np.all((positions[:, 2] >= 0) & (positions[:, 2] <= 0.05)))
        self.assertEqual(len(np.unique(positions[:, 2])), 4)
        restored = np.delete(positions, 2, axis=1)
        np.testing.assert_array_equal(restored[np.argsort(restored[:, 0])], self.positions)
        np.testing.assert_array_equal(positions, self.load())

    def test_transforms_beta_once(self):
        positions = self.load(transform_first_param=True)
        restored = np.asarray(mcmc._inverse_transform_first_param(positions))
        restored = np.delete(restored, 2, axis=1)
        np.testing.assert_allclose(restored[np.argsort(restored[:, 0])], self.positions)

    def test_transformed_source_stays_in_sampling_space(self):
        source = np.asarray(mcmc._transform_first_param(self.positions))
        np.savetxt(self.path, source, delimiter=",")
        positions = self.load(source_transform_first_param=True, transform_first_param=True)
        restored = np.delete(positions, 2, axis=1)
        np.testing.assert_array_equal(restored[np.argsort(restored[:, 0])], source)

    def test_rejects_incomplete_source_generation(self):
        np.savetxt(self.path, self.positions[:3], delimiter=",")
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.load()

    def test_rejects_parameter_mismatch(self):
        self.names[1] = "OTHER"
        with self.assertRaisesRegex(ValueError, "missing source parameters"):
            self.load()

    def test_rejects_invalid_walker_count(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            mcmc.load_initial_positions(
                jax.random.PRNGKey(1), self.path, 0, 4,
                ["BETA", "AGE_OBS_1", "DAYCARE"], self.names, self.bounds,
            )

    def test_identical_models_copy_every_parameter(self):
        self.names = ["BETA", "AGE_OBS_1", "DAYCARE"]
        self.bounds = np.array([[0, 1]] * 3)
        positions = self.load()
        np.testing.assert_array_equal(positions[np.argsort(positions[:, 0])], self.positions)

    def test_maps_reordered_parameters_by_name(self):
        self.names = ["DAYCARE", "BETA", "AGE_OBS_1"]
        self.bounds = np.array([[0, 1]] * 3)
        positions = self.load()
        positions = positions[np.argsort(positions[:, 1])]
        np.testing.assert_array_equal(positions, self.positions[:, [2, 0, 1]])

    def test_initializes_multiple_new_parameters_independently(self):
        self.names = ["BETA", "INTERFERENCE", "AGE_OBS_1", "XIMM", "DAYCARE"]
        self.bounds = np.array([[0, 1], [2, 3], [0, 1], [0, 0.05], [0, 1]])
        positions = self.load()
        self.assertEqual(positions.shape, (4, 5))
        for index in (1, 3):
            self.assertTrue(np.all(positions[:, index] >= self.bounds[index, 0]))
            self.assertTrue(np.all(positions[:, index] <= self.bounds[index, 1]))
            self.assertEqual(len(np.unique(positions[:, index])), 4)
        self.assertFalse(np.array_equal(positions[:, 1] - 2, positions[:, 3] / 0.05))
        copied = positions[:, [0, 2, 4]]
        np.testing.assert_array_equal(copied[np.argsort(copied[:, 0])], self.positions)

    def test_rejects_duplicate_names(self):
        self.names[-1] = "BETA"
        with self.assertRaisesRegex(ValueError, "unique"):
            self.load()

    def test_rejects_invalid_bounds(self):
        self.bounds[2] = [0.05, 0]
        with self.assertRaisesRegex(ValueError, "bounds"):
            self.load()

    def test_rejects_copied_parameters_outside_target_bounds(self):
        self.bounds[0, 1] = 0.1
        with self.assertRaisesRegex(ValueError, "target parameter bounds"):
            self.load()

    def test_transformed_source_can_return_to_physical_space(self):
        source = np.asarray(mcmc._transform_first_param(self.positions))
        np.savetxt(self.path, source, delimiter=",")
        positions = self.load(source_transform_first_param=True)
        copied = positions[:, [0, 1, 3]]
        np.testing.assert_allclose(copied[np.argsort(copied[:, 0])], self.positions)

    def test_growing_ensemble_preserves_sources_and_perturbs_additions(self):
        positions = self.load(n_walkers=10)
        self.assertEqual(positions.shape, (10, 4))
        copied = positions[:, [0, 1, 3]]
        original = copied[:4]
        np.testing.assert_array_equal(original[np.argsort(original[:, 0])], self.positions)
        spread = 0.03 * np.std(self.positions, axis=0)
        for addition in copied[4:]:
            distances = np.abs(self.positions - addition)
            self.assertTrue(np.any(np.all(distances <= spread + 1e-15, axis=1)))
            self.assertFalse(np.any(np.all(distances == 0, axis=1)))
        self.assertTrue(np.all(positions >= self.bounds[:, 0]))
        self.assertTrue(np.all(positions <= self.bounds[:, 1]))
        self.assertEqual(len(np.unique(positions[:, 2])), 10)
        np.testing.assert_array_equal(positions, self.load(n_walkers=10))

    def test_growing_transformed_ensemble_perturbs_in_physical_space(self):
        np.savetxt(self.path, mcmc._transform_first_param(self.positions), delimiter=",")
        positions = self.load(n_walkers=10, source_transform_first_param=True, transform_first_param=True)
        physical = np.asarray(mcmc._inverse_transform_first_param(positions))
        self.assertTrue(np.isfinite(positions).all())
        self.assertTrue(np.all(physical >= self.bounds[:, 0]))
        self.assertTrue(np.all(physical <= self.bounds[:, 1]))
        copied = physical[:4, [0, 1, 3]]
        np.testing.assert_allclose(copied[np.argsort(copied[:, 0])], self.positions)
        self.assertEqual(len(np.unique(physical[:, 0])), 10)

    def test_constant_parameters_at_bounds_produce_distinct_valid_additions(self):
        source = self.positions.copy()
        source[:, 1] = 0
        np.savetxt(self.path, source, delimiter=",")
        positions = self.load(n_walkers=10)
        self.assertTrue(np.all(positions[4:, 1] > 0))
        self.assertTrue(np.all(positions[4:, 1] <= 0.001))
        self.assertEqual(len(np.unique(positions[4:, 1])), 6)

    def test_more_parameters_than_source_walkers_yields_nondegenerate_ensemble(self):
        rng = np.random.default_rng(12)
        source = rng.uniform(0.2, 0.8, (8, 8))
        np.savetxt(self.path, source, delimiter=",")
        source_names = [f"P{i}" for i in range(8)]
        names = source_names + ["XIMM", "INTERFERENCE"]
        bounds = np.array([[0., 1.]] * 10)
        positions = mcmc.load_initial_positions(
            jax.random.PRNGKey(4), self.path, 8, 2 * len(names),
            source_names, names, bounds,
        )
        self.assertEqual(positions.shape, (20, 10))
        self.assertTrue(mcmc.emcee.ensemble.walkers_independent(positions))
        with patch.object(mcmc, "_get_sampling_bounds", return_value=(bounds[:, 0], bounds[:, 1])), patch.object(
            mcmc, "_worker_log_posterior",
            side_effect=lambda x: -0.5 * np.sum(x ** 2) if np.all((x >= 0) & (x <= 1)) else -np.inf,
        ):
            sampler = mcmc.run_emcee(
                jax.random.PRNGKey(5), "RSV", "Default", "dedupsac", "maxagep028",
                260612, startx=positions[0], initial_pos=positions, num_walkers=20,
                num_steps=2, progress_interval=100,
            )
        self.assertEqual(sampler.get_chain().shape, (2, 20, 10))
        self.assertTrue(np.isfinite(sampler.get_log_prob()).all())


class BurnInTests(unittest.TestCase):
    def run_burnin(self, schedule, positions):
        return mcmc.run_burn_in_for_pathogen(
            jax.random.PRNGKey(1), "RSV", "ExponentialODipp25",
            "dedupsacximmmpv", "maxagep028", 260612, 7, "emcee",
            len(positions), schedule, np.ones(7), positions,
            progress_interval=100,
        )

    def test_each_stage_rebuilds_workers_and_inherits_only_coordinates(self):
        positions = np.arange(12, dtype=float).reshape(4, 3)
        chains = [np.stack([positions + i, positions + i + 1]) for i in range(3)]
        samplers = [
            SimpleNamespace(
                get_last_sample=lambda chain=chain: SimpleNamespace(coords=chain[-1]),
                get_chain=lambda chain=chain: chain,
                acceptance_fraction=np.ones(4) / 4,
            )
            for chain in chains
        ]
        with patch.object(mcmc, "Pool") as pool, patch.object(
            mcmc, "run_emcee", side_effect=samplers,
        ) as run:
            result = self.run_burnin([(0, 2), (0.1, 2), (1, 2)], positions)
        self.assertIs(result, samplers[-1])
        self.assertEqual([call.kwargs["initargs"][-1] for call in pool.call_args_list], [0, 0.1, 1])
        self.assertEqual(pool.return_value.__exit__.call_count, 3)
        np.testing.assert_array_equal(run.call_args_list[0].kwargs["initial_pos"], positions)
        for i in (1, 2):
            np.testing.assert_array_equal(run.call_args_list[i].kwargs["initial_pos"], chains[i - 1][-1])
            np.testing.assert_array_equal(run.call_args_list[i].kwargs["history_samples"], chains[i - 1])
            self.assertTrue(run.call_args_list[i].kwargs["startx_in_sampling_space"])

    def test_saves_one_scale_labelled_trace_per_stage(self):
        positions = np.arange(12, dtype=float).reshape(4, 3)
        chain = np.stack([positions, positions + 1])
        sampler = SimpleNamespace(
            get_last_sample=lambda: SimpleNamespace(coords=chain[-1]),
            get_chain=lambda: chain,
            acceptance_fraction=np.ones(4) / 4,
        )
        with tempfile.TemporaryDirectory() as tmp:
            trace_dir = Path(tmp) / "burnin"
            trace_dir.mkdir()
            (trace_dir / "stage_09_coupling_scale_0.5.png").write_bytes(b"stale")
            (trace_dir / "notes.txt").write_text("keep")
            with patch.object(mcmc, "Pool"), patch.object(mcmc, "run_emcee", return_value=sampler):
                mcmc.run_burn_in_for_pathogen(
                    jax.random.PRNGKey(1), "RSV", "ExponentialODipp25",
                    "dedupsacximmmpv", "maxagep028", 260612, 7, "emcee",
                    4, [(0, 2), (0.01, 2), (1, 2)], np.ones(7), positions,
                    progress_interval=100, trace_dir=str(trace_dir), param_names=["A", "B", "C"],
                )
            self.assertEqual(
                sorted(p.name for p in trace_dir.iterdir()),
                ["notes.txt", "stage_01_coupling_scale_0.png",
                 "stage_02_coupling_scale_0.01.png", "stage_03_coupling_scale_1.png"],
            )

    def test_trace_plot_title_includes_scale(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(mcmc.plt, "savefig") as savefig, patch.object(
            mcmc.plt.Figure, "suptitle",
        ) as suptitle:
            path = str(Path(tmp) / "stage.png")
            mcmc.plot_traces(
                np.zeros((2, 4, 3)), ["A", "B", "C"], "RSV", "L", "o1", "o2", 1,
                separate_walkers=False, output_path=path, title="coupling_scale=0.03",
            )
        suptitle.assert_called_once_with("coupling_scale=0.03")
        self.assertEqual(savefig.call_args.args[0], path)

    def test_rejects_invalid_schedule_before_starting_workers(self):
        for schedule in ([], [(0, 1)], [(1, 0)], [(0.5, 1), (0.1, 1), (1, 1)], [(float("nan"), 1), (1, 1)]):
            with self.subTest(schedule=schedule), patch.object(mcmc, "Pool") as pool:
                with self.assertRaises(ValueError):
                    self.run_burnin(schedule, np.ones((4, 2)))
                pool.assert_not_called()

    def test_pool_cleanup_on_sampling_error(self):
        with patch.object(mcmc, "Pool") as pool, patch.object(
            mcmc, "run_emcee", side_effect=RuntimeError("sampling failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "sampling failed"):
                self.run_burnin([(1, 2)], np.ones((4, 2)))
        self.assertEqual(pool.return_value.__exit__.call_count, 1)

    def test_real_emcee_reevaluates_starting_positions_at_each_target(self):
        evaluations = []

        class LocalPool:
            def __init__(self, **kwargs):
                scale = kwargs["initargs"][-1]
                self.evaluated = []
                evaluations.append((scale, self.evaluated))

                def posterior(x):
                    self.evaluated.append(np.copy(x))
                    if np.any((x < 0) | (x > 1)):
                        return -np.inf
                    return -0.5 * np.sum((x - scale) ** 2)

                self.posterior = posterior

            def __enter__(self):
                self.worker_patch = patch.object(mcmc, "_worker_log_posterior", self.posterior)
                self.worker_patch.start()
                return self

            def __exit__(self, *args):
                self.worker_patch.stop()

            def map(self, function, positions):
                return list(map(function, positions))

        positions = np.random.default_rng(12).uniform(0.2, 0.8, (8, 2))
        bounds = (np.zeros(2), np.ones(2))
        samplers = []
        run_emcee = mcmc.run_emcee

        def record_sampler(*args, **kwargs):
            sampler = run_emcee(*args, **kwargs)
            samplers.append(sampler)
            return sampler

        with patch.object(mcmc, "Pool", LocalPool), patch.object(
            mcmc, "_get_sampling_bounds", return_value=bounds,
        ), patch.object(mcmc, "run_emcee", side_effect=record_sampler):
            sampler = self.run_burnin([(0, 3), (1, 4)], positions)
        self.assertEqual(sampler.get_chain().shape, (4, 8, 2))
        np.testing.assert_array_equal(evaluations[0][1][:8], positions)
        start = np.asarray(evaluations[1][1][:8])
        np.testing.assert_array_equal(start, samplers[0].get_last_sample().coords)
        final = sampler.get_last_sample()
        np.testing.assert_allclose(final.log_prob, -0.5 * np.sum((final.coords - 1) ** 2, axis=1))


class RefinementTests(unittest.TestCase):
    def test_traces_support_more_than_sixteen_parameters(self):
        samples = np.zeros((2, 1, 17))
        names = [f"P{i}" for i in range(17)]
        for separate in (True, False):
            with self.subTest(separate=separate), patch.object(mcmc.os, "makedirs"), patch.object(
                mcmc.plt, "savefig",
            ) as save:
                mcmc.plot_traces(samples, names, "RSV", "Default", "dedupsac", "", 1, separate_walkers=separate)
                save.assert_called_once()

    def test_shared_scale_is_forwarded_to_the_likelihood(self):
        with patch.object(mcmc, "parameters_names_bounds", return_value=(
            ["BETA", "XIMM", "INTERFERENCE"], np.array([[0, 1]] * 3),
        )), patch.object(mcmc, "get_likelihood") as factory:
            for scale in (0, 0.1, 1):
                factory.return_value = (lambda x, scale=scale: x[0] + scale * (x[1] + 2 * x[2]), None)
                posterior = mcmc.get_emcee_model(
                    "RSV", "ExponentialODipp25", "dedupsacximmmpv",
                    "maxagep028", coupling_scale=scale,
                )
                self.assertEqual(factory.call_args.kwargs["coupling_scale"], scale)
                self.assertAlmostEqual(float(posterior(np.array([0.2, 0.3, 0.4]))), -(0.2 + scale * 1.1))

    def test_invalid_scales_fail_before_loading_model_data(self):
        for scale in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, "coupling_scale"):
                mcmc.get_likelihood(
                    "RSV", "ExponentialODipp25", "dedupsacximmmpv",
                    "maxagep028", 1e-9, coupling_scale=scale,
                )

    def test_first_refinement_load_uses_only_full_strength_burnin(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("burn.csv", "burn_log.csv", "ref.csv", "ref_log.csv")]
            chain = np.arange(24, dtype=float).reshape(3, 4, 2)
            log_prob = np.arange(12, dtype=float).reshape(3, 4)
            np.savetxt(paths[0], chain.reshape(-1, 2), delimiter=",")
            np.savetxt(paths[1], log_prob, delimiter=",")
            samples, logs, best, chunks = mcmc.load_refined_chain_or_burnin(*paths, 4, 10, 2)
        np.testing.assert_array_equal(samples[-1], chain[-1])
        np.testing.assert_array_equal(logs, log_prob)
        np.testing.assert_array_equal(best, chain[-1, -1])
        self.assertEqual(chunks, 0)

    def test_parameter_order_matches_cross_immunity_before_daycare(self):
        names, bounds = mcmc.parameters_names_bounds(
            "RSV", "ExponentialODipp25", "dedupsacximmmpv", "maxagep028daycare",
        )
        self.assertEqual(names[-2:], ["XIMM", "DAYCARE"])
        np.testing.assert_array_equal(bounds[-2], [0, 0.05])


if __name__ == "__main__":
    unittest.main()
