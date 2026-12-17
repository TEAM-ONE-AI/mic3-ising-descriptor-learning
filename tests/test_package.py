"""Fast deterministic tests; no benchmark Monte Carlo banks are generated."""
import unittest

import numpy as np

from pathlib import Path

FIXTURE = Path(__file__).with_name("reference_fixture.npz")
from ising_descriptors.learned_descriptors import (
    KawasakiSimulator,
    bootstrap_grid_metrics,
    candidate_offsets,
    describe_posterior,
    evaluate_grid,
    fit_grid_discriminator,
    fit_image_axis,
    posterior_spins,
    predict_grid,
    render_and_register,
    register_image,
    describe_raw_image,
)
from ising_descriptors.learned_descriptors import _core


class ReferenceParityTests(unittest.TestCase):
    def test_candidate_offsets_and_render_kernel_match_reference(self):
        with np.load(FIXTURE, allow_pickle=False) as fixture:
            np.testing.assert_array_equal(np.asarray(_core.raw_sets), fixture["offsets"])
        rng = np.random.default_rng(42)
        spins = (rng.random((8, 8)) < 0.45).astype(np.int8)
        actual = _core.render_fast(spins, 6, 0.12, 1234)
        with np.load(FIXTURE, allow_pickle=False) as fixture:
            np.testing.assert_allclose(actual, fixture["render"], atol=1e-12)

    def test_axis_posterior_and_descriptor_match_reference(self):
        rng = np.random.default_rng(123)
        images = []
        for seed in range(8):
            spins = (rng.random((8, 8)) < 0.45).astype(np.int8)
            image, _ = render_and_register(spins, seed=seed)
            images.append(image)
        axis = fit_image_axis(images)
        with np.load(FIXTURE, allow_pickle=False) as fixture:
            np.testing.assert_allclose(axis, fixture["axis"], atol=1e-8)
            posterior = posterior_spins(images[0], axis)
            np.testing.assert_allclose(posterior, fixture["posterior"], atol=1e-8)
            actual = describe_posterior(posterior, ((7, 11),))
            np.testing.assert_allclose(actual, fixture["descriptor"], atol=1e-8)

    def test_raw_image_registration_and_descriptor(self):
        rng = np.random.default_rng(77)
        spins = (rng.random((8, 8)) < 0.45).astype(np.int8)
        seed = 77
        raw, _ = _core.render_shift(
            {"s": spins, "seed": seed}, 6, 0.12, 10_000_000
        )
        registered, metadata = register_image(raw)
        expected, _ = render_and_register(spins, seed=seed)
        np.testing.assert_array_equal(registered, expected)
        self.assertEqual(registered.shape, (48, 48))
        self.assertEqual(metadata["estimated_lattice_shape"], (8, 8))
        self.assertEqual(metadata["output_pitch_pixels_per_cell"], 6)
        self.assertTrue(all(x > 0 for x in metadata["registration_quality"]))

        axis = fit_image_axis([registered])
        feature, raw_metadata = describe_raw_image(raw, axis, ((7, 11),))
        self.assertEqual(feature.shape, (1,))
        self.assertTrue(np.isfinite(feature).all())
        self.assertEqual(raw_metadata["estimated_lattice_shape"], (8, 8))

        with self.assertRaises(ValueError):
            register_image(np.ones((8, 8), dtype=float))
        with self.assertRaises(ValueError):
            register_image(np.full((48, 48), np.nan))


class DescriptorGeometryTests(unittest.TestCase):
    def test_candidate_offsets_are_twelve_undirected_classes(self):
        offsets = candidate_offsets()
        self.assertEqual(len(offsets), 12)
        self.assertEqual(len(set(offsets)), 12)
        for group in offsets:
            self.assertEqual(len(group), 2)
            self.assertEqual(group[1], tuple(-x for x in group[0]))

    def test_pair_descriptor_invariances_and_bounds(self):
        rng = np.random.default_rng(42)
        q = rng.uniform(0.0, 1.0, size=(12, 12))
        groups = ((7, 11), (0,), (1, 2))
        baseline = describe_posterior(q, groups)
        flipped = describe_posterior(1.0 - q, groups)
        translated = describe_posterior(np.roll(q, (3, -2), axis=(0, 1)), groups)
        self.assertEqual(baseline.shape, (3,))
        self.assertTrue(np.all((baseline >= 0.0) & (baseline <= 1.0)))
        np.testing.assert_allclose(baseline, flipped, atol=1e-12)
        np.testing.assert_allclose(baseline, translated, atol=1e-12)

    def test_pair_descriptor_rejects_invalid_groups(self):
        q = np.full((8, 8), 0.5)
        with self.assertRaises(ValueError):
            describe_posterior(q, ((12,),))
        with self.assertRaises(ValueError):
            describe_posterior(q, ((1,), (1,)))
        with self.assertRaises(ValueError):
            describe_posterior(q, ((),))


class SimulatorTests(unittest.TestCase):
    def test_local_swap_delta_matches_full_energy_difference(self):
        rng = np.random.default_rng(2026)
        weights = rng.normal(0.0, 0.2, size=12)
        model = KawasakiSimulator(6, weights)
        spins = model.initial(rng, composition=0.45)
        checked = 0
        for i in range(36):
            for j in range(i + 1, 36):
                if spins[i] == spins[j]:
                    continue
                before = model.energy(spins)
                delta = model.delta(spins, i, j)
                spins[i], spins[j] = spins[j], spins[i]
                after = model.energy(spins)
                spins[i], spins[j] = spins[j], spins[i]
                self.assertAlmostEqual(after - before, delta, places=10)
                checked += 1
                if checked == 12:
                    break
            if checked == 12:
                break
        self.assertEqual(checked, 12)

    def test_simulation_is_seeded_and_conserves_composition(self):
        weights = np.zeros(12)
        weights[[7, 11]] = 0.3
        model = KawasakiSimulator(6, weights)
        first, _ = model.simulate(991, sweeps=3, composition=0.45)
        second, _ = model.simulate(991, sweeps=3, composition=0.45)
        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.all((first == 0) | (first == 1)))
        self.assertEqual(int(first.sum()), round(36 * 0.45))


class GridInferenceTests(unittest.TestCase):
    def test_mahalanobis_grid_prediction_and_metrics(self):
        rng = np.random.default_rng(17)
        grid = np.array([0.0, 0.5, 1.0])
        means = np.array([[0.0, 0.0], [1.0, 0.8], [2.0, -0.2]])
        calibration = np.stack(
            [
                mean + rng.normal(0.0, 0.08, size=(12, 2))
                for mean in means
            ]
        )
        test = np.stack(
            [
                mean + rng.normal(0.0, 0.025, size=(5, 2))
                for mean in means
            ]
        )
        model = fit_grid_discriminator(calibration, grid)
        flat_test = np.concatenate(list(test), axis=0)
        prediction = predict_grid(model, flat_test)
        truth = np.repeat(np.arange(3), 5)
        np.testing.assert_array_equal(prediction.class_indices, truth)
        metrics = evaluate_grid(model, flat_test, truth)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["mae"], 0.0)
        self.assertEqual(int(metrics["confusion_matrix"].sum()), 15)

    def test_histogram_distance_and_bootstrap(self):
        rng = np.random.default_rng(23)
        grid = np.array([0.0, 0.5, 1.0])
        centers = np.array(
            [
                [0.80, 0.15, 0.05],
                [0.10, 0.80, 0.10],
                [0.05, 0.15, 0.80],
            ]
        )
        calibration = np.stack(
            [
                np.stack(
                    [rng.dirichlet(center * 100.0) for _ in range(10)]
                )
                for center in centers
            ]
        )
        test = np.stack(
            [
                np.stack(
                    [rng.dirichlet(center * 200.0) for _ in range(4)]
                )
                for center in centers
            ]
        )
        model = fit_grid_discriminator(
            calibration, grid, metric="bhattacharyya"
        )
        rows = np.concatenate(list(test), axis=0)
        truth = np.repeat(np.arange(3), 4)
        metrics = evaluate_grid(model, rows, truth)
        self.assertGreaterEqual(metrics["accuracy"], 0.9)
        intervals = bootstrap_grid_metrics(
            calibration,
            test,
            grid,
            metric="bhattacharyya",
            replicates=12,
            seed=99,
        )
        self.assertEqual(
            set(intervals), {"accuracy", "mae", "rmse", "bias"}
        )
        for interval in intervals.values():
            self.assertEqual(len(interval), 2)
            self.assertLessEqual(interval[0], interval[1])


if __name__ == "__main__":
    unittest.main()
