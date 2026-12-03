"""Focused numerical checks; run with Python -B and MPLCONFIGDIR under _tmp."""
import unittest

import numpy as np
import torch

from multitask_ti_td.model import BatchedYangRNN
from multitask_ti_td.tasks import Battery
from holo_predictions.lib.readout import behavior, window_rates
from holo_predictions.lib.stim import (chained_forward, rate_change_fraction,
                                       seeded_rng, state_dict_hash, total_input_sd,
                                       within_condition_input_sd)
from holo_predictions.lib.trials import epoch_bounds, render_inputs, ring_channels, trials


class StimulationTests(unittest.TestCase):
    def setUp(self):
        self.net = BatchedYangRNN(3, 2, [11, 12], n_units=5, act="softplus").double()
        self.u = torch.linspace(-0.2, 1.0, 2 * 4 * 12 * 3).reshape(2, 4, 12, 3).double()

    def test_zero_current_chaining_and_empty_edges(self):
        with torch.no_grad():
            R, Z = self.net(self.u, noise=False)
        for start, stop in ((0, 12), (0, 5), (4, 12), (4, 8), (0, 0), (12, 12)):
            r, z = chained_forward(self.net, self.u, start, stop)
            torch.testing.assert_close(r, R, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(z, Z, atol=1e-12, rtol=1e-12)

    def test_noise_replay_preserves_stream_and_matches_full_run(self):
        before = torch.random.get_rng_state().clone()
        with torch.no_grad(), seeded_rng(123, "cpu"):
            R, Z = self.net(self.u, noise=True)
        r, z = chained_forward(self.net, self.u, 4, 8, noise=True, seed=123)
        torch.testing.assert_close(r, R, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(z, Z, atol=1e-12, rtol=1e-12)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_current_and_silencing_leave_original_parameters_untouched(self):
        original_hash = state_dict_hash(self.net)
        mask = np.array([1, 0, 0, 0, 0])
        baseline, _ = chained_forward(self.net, self.u, 4, 8)
        stimulated, _ = chained_forward(self.net, self.u, 4, 8, mask=mask, current=2)
        silenced, _ = chained_forward(self.net, self.u, 4, 8, mask=mask, silence=True)
        self.assertEqual(original_hash, state_dict_hash(self.net))
        self.assertTrue(torch.equal(stimulated[:, :, :4], baseline[:, :, :4]))
        self.assertTrue(bool((stimulated[:, :, 4:8, 0] > baseline[:, :, 4:8, 0]).all()))
        self.assertTrue(bool((silenced[:, :, 4:8, 0] == 0).all()))
        self.assertTrue(bool((silenced[:, :, 8:, 0] > 0).all()))

    def test_total_input_sd_matches_explicit_previous_state_and_noise(self):
        R, _ = chained_forward(self.net, self.u, 0, 12, noise=True, seed=88)
        previous = torch.cat([torch.zeros_like(R[:, :, :1]), R[:, :, :-1]], 2)
        explicit = (torch.einsum("kbti,kni->kbtn", self.u, self.net.W_in)
                    + torch.einsum("kbtj,knj->kbtn", previous, self.net.W_rec)
                    + self.net.b[:, None, None])
        with seeded_rng(88, "cpu"):
            for t in range(12):
                explicit[:, :, t] += (np.sqrt(2 / self.net.alpha) * self.net.sigma_rec
                                      * torch.randn_like(R[:, :, t].contiguous()))
        for start, stop in ((0, 1), (0, 12), (3, 9)):
            sd = total_input_sd(self.net, self.u, R, start, stop, noise_seed=88)
            expected = explicit[:, :, start:stop].mean(2).std(1, correction=1)
            torch.testing.assert_close(sd, expected, atol=1e-12, rtol=1e-12)

    def test_within_condition_sd_matches_explicit_residuals(self):
        R, _ = chained_forward(self.net, self.u, 0, 12, noise=True, seed=88)
        previous = torch.cat([torch.zeros_like(R[:, :, :1]), R[:, :, :-1]], 2)
        explicit = (torch.einsum("kbti,kni->kbtn", self.u, self.net.W_in)
                    + torch.einsum("kbtj,knj->kbtn", previous, self.net.W_rec)
                    + self.net.b[:, None, None])
        with seeded_rng(88, "cpu"):
            for t in range(12):
                explicit[:, :, t] += (np.sqrt(2 / self.net.alpha) * self.net.sigma_rec
                                      * torch.randn_like(R[:, :, t].contiguous()))
        codes = np.array([[0, 0, 1, 1], [0, 1, 1, 1]])
        sd = within_condition_input_sd(self.net, self.u, R, 3, 9, codes, noise_seed=88)
        for k in range(2):
            x = explicit[k, :, 3:9].detach().numpy()
            res = np.concatenate([x[codes[k] == c] - x[codes[k] == c].mean(0) for c in np.unique(codes[k])])
            dof = (4 - len(np.unique(codes[k]))) * 6
            np.testing.assert_allclose(sd[k].numpy(), np.sqrt((res ** 2).sum((0, 1)) / dof), rtol=1e-10)

    def test_stimulate_from_matches_chained_forward(self):
        from holo_predictions.lib.stim import stimulate_from
        mask = np.array([1, 0, 1, 0, 0])
        with torch.no_grad(), seeded_rng(5, "cpu"):
            R0, _ = self.net(self.u, noise=True)
        for start, stop, kw in ((4, 8, dict(current=1.5)), (0, 3, dict(current=-2.0)),
                                (6, 12, dict(silence=True)), (5, 5, dict(current=3.0))):
            r, z = chained_forward(self.net, self.u, start, stop, mask=mask, noise=True, seed=5, **kw)
            r2, z2 = stimulate_from(self.net, self.u, R0, start, stop, mask=mask, noise=True, seed=5, **kw)
            torch.testing.assert_close(r2, r[:, :, start:], atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(z2, z[:, :, start:], atol=1e-12, rtol=1e-12)
        with self.assertRaisesRegex(ValueError, "recurrent seed"):
            stimulate_from(self.net, self.u, R0, 4, 8, mask=mask, noise=True)

    def test_zero_selectivity_is_not_reported_as_zero_fraction(self):
        baseline = np.ones((1, 4, 2, 2))
        baseline[0, :2, :, 0] = 3
        stimulated = baseline + 1
        out = rate_change_fraction(baseline, stimulated, np.array([[1, 1, 0, 0]]), 0, 2)
        self.assertEqual(out["fraction"][0, 0], 0.5)
        self.assertTrue(np.isnan(out["fraction"][0, 1]))


class TrialAndReadoutTests(unittest.TestCase):
    def test_stimulus_degradation_preserves_rule_and_fixation(self):
        bat = Battery(layout="partial", pursuit_share=1.0, mouse_tasks=True)
        net = BatchedYangRNN(bat.n_inputs, bat.n_outputs, [0, 1], n_units=5)
        P = trials(bat, "T-maze Vis", 12, 713)
        original_dirs = P["resp_dir"].copy()
        base = render_inputs(net, bat, {"sigma_in": 0.01}, P, seed=15, noise=False)
        degraded = render_inputs(net, bat, {"sigma_in": 0.01}, P, seed=15, noise=False,
                                 stimulus_scale=[0.25, 0.5], extra_input_noise=0.2)
        end = ring_channels(bat).stop
        self.assertTrue(torch.equal(base[..., 0], degraded[..., 0]))
        self.assertTrue(torch.equal(base[..., end:], degraded[..., end:]))
        self.assertFalse(torch.equal(base[..., 1:end], degraded[..., 1:end]))
        np.testing.assert_array_equal(original_dirs, P["resp_dir"])
        aud = trials(bat, "T-maze Aud", 12, 713)
        aud_u = render_inputs(net, bat, {}, aud, seed=15, noise=False)
        self.assertTrue(torch.equal(base[..., end:], aud_u[..., end:]))

    def test_epoch_definitions_and_empty_whole(self):
        bat = Battery()
        P = trials(bat, "Go Mod1", 12, 15)
        self.assertEqual(epoch_bounds(P, "pre"), (60, 75))
        self.assertEqual(epoch_bounds(P, "cue"), (25, 40))
        self.assertEqual(epoch_bounds(P, "whole"), (25, 75))
        with self.assertRaisesRegex(ValueError, "Empty or invalid"):
            epoch_bounds(trials(bat, "RT Go", 12, 15), "whole")

    def test_response_average_differs_from_last_step_yang_rule(self):
        P = dict(T=np.array([10, 10]), resp_on=np.array([0, 0]), respond=np.array([True, False]),
                 resp_dir=np.array([0., 0.]), resp_ring=np.array([0, 0]), resp_share=np.zeros(2))
        Z = np.zeros((1, 2, 10, 65))
        Z[0, 0, 5:9, 1] = 1.0
        Z[0, 0, 9, 17] = 1.0
        Z[0, 1, :, 0] = 0.8
        out = behavior(Z, P)
        self.assertEqual(out["choice"][0, 0], 1)
        self.assertAlmostEqual(out["decision_variable"][0, 0], 0.6)
        self.assertFalse(out["yang_correct"][0, 0])
        self.assertTrue(out["yang_correct"][0, 1])
        self.assertTrue(np.isnan(out["choice"][0, 1]))
        self.assertTrue(np.isnan(out["choice_correct"][0, 1]))

    def test_window_rates_respects_each_trial_go(self):
        R = np.arange(40, dtype=float)[None, None, :, None].repeat(2, axis=1)
        P = dict(T=np.array([40, 40]), resp_on=np.array([15, 20]))
        out = window_rates(R, P, "pre")
        np.testing.assert_array_equal(out[0, :, 0], [7, 12])


class DifficultyTests(unittest.TestCase):
    def test_replay_settings_and_label_shapes(self):
        from holo_predictions.lib.difficulty import label_features, simulate
        bat = Battery(layout="partial", pursuit_share=1.0, mouse_tasks=True)
        net = BatchedYangRNN(bat.n_inputs, bat.n_outputs, [0, 1], n_units=6, act="relu")
        P = trials(bat, "T-maze Vis", 10, 5)
        a, wa = simulate(net, bat, {}, P, seed=9, windows=("pre",), chunk=4)
        b, wb = simulate(net, bat, {}, P, seed=9, windows=("pre",), chunk=4)
        np.testing.assert_array_equal(wa["pre"], wb["pre"])
        np.testing.assert_array_equal(a["decision_variable"], b["decision_variable"])
        c, wc = simulate(net, bat, {}, P, seed=9, windows=("pre",), extra_input_noise=[0.0, 5.0], chunk=4)
        np.testing.assert_array_equal(wa["pre"][0], wc["pre"][0])
        self.assertFalse(np.array_equal(wa["pre"][1], wc["pre"][1]))
        settings = {"tasks": {"T-maze Vis": {"extra_input_noise": [0.0, 0.0]}}}
        ceiling = label_features(net, bat, {}, ["T-maze Vis"], None, n=10)
        matched = label_features(net, bat, {}, ["T-maze Vis"], settings, n=10)
        for key in ("pre", "resp", "choice"):
            np.testing.assert_array_equal(ceiling["T-maze Vis"][key], matched["T-maze Vis"][key])
        self.assertEqual(ceiling["T-maze Vis"]["pre"].shape, (2, 10, 6))
        self.assertTrue(np.isin(ceiling["T-maze Vis"]["choice"], [0, 1]).all())
        unit_scale = {"tasks": {"T-maze Vis": {"stimulus_scale": [1.0, 1.0]}}}
        same = label_features(net, bat, {}, ["T-maze Vis"], unit_scale, n=10)
        np.testing.assert_array_equal(ceiling["T-maze Vis"]["pre"], same["T-maze Vis"]["pre"])
        _, dim = simulate(net, bat, {}, P, seed=9, windows=("pre",), stimulus_scale=[1.0, 0.1], chunk=4)
        np.testing.assert_array_equal(wa["pre"][0], dim["pre"][0])
        self.assertFalse(np.array_equal(wa["pre"][1], dim["pre"][1]))

    def test_contrast_calibration_brackets_downward(self):
        from holo_predictions.lib import difficulty
        bat = Battery(layout="partial", pursuit_share=1.0, mouse_tasks=True)
        net = BatchedYangRNN(bat.n_inputs, bat.n_outputs, [0, 1], n_units=6, act="relu")
        original = difficulty.choice_accuracy
        # Fake monotone accuracy: 0.5 + 0.5 * scale, so the target 0.71 sits at scale 0.42.
        difficulty.choice_accuracy = lambda result: np.full(2, np.nan)
        calls = []
        def fake_simulate(net_, bat_, cfg_, P_, *, seed, extra_input_noise=0.0, stimulus_scale=1.0, **_):
            calls.append(np.asarray(stimulus_scale, float).copy())
            return {"choice_correct": None, "scale": np.broadcast_to(stimulus_scale, 2)}, {}
        difficulty.choice_accuracy = lambda result: 0.5 + 0.5 * np.asarray(result["scale"], float)
        simulate = difficulty.simulate
        difficulty.simulate = fake_simulate
        try:
            level, acc, flags, _ = difficulty.calibrate(net, bat, {}, "T-maze Vis", 8, mode="contrast")
        finally:
            difficulty.simulate, difficulty.choice_accuracy = simulate, original
        np.testing.assert_allclose(level, 0.42, atol=0.01)
        np.testing.assert_allclose(acc, 0.71, atol=0.005)
        self.assertEqual(list(flags), ["ok", "ok"])
        self.assertTrue(all((c <= 1.0).all() and (c > 0).all() for c in calls))


class BalancedIndexTests(unittest.TestCase):
    def test_balanced_accuracy_ignores_choice_lean(self):
        from holo_predictions.lib.labels import _centroid_acc
        x_train = np.array([[0.0], [0.0], [1.0], [1.0]])
        y_train = np.array([0, 0, 1, 1])
        x_test = np.array([[0.9], [0.8], *[[1.0]] * 8])          # both left trials misread as right
        y_test = np.array([0, 0] + [1] * 8)
        self.assertAlmostEqual(_centroid_acc(x_train, y_train, x_test, y_test)[0], 0.8)
        self.assertAlmostEqual(_centroid_acc(x_train, y_train, x_test, y_test, True)[0], 0.5)

    def test_balanced_equals_plain_when_choices_are_even(self):
        from holo_predictions.lib.labels import compute_pair_indices
        rng = np.random.default_rng(0)
        y = np.tile([0, 1], 40)[None]
        xa = rng.normal(size=(1, 80, 4)) + y[..., None] * np.array([1.0, 0.5, 0.0, -1.0])
        xb = rng.normal(size=(1, 80, 4)) + y[..., None] * np.array([1.0, -0.5, 0.0, -1.0])
        kw = dict(task_a="A", task_b="B", seeds=[0], window="pre")
        plain = compute_pair_indices(xa, xb, y, y, **kw)
        balanced = compute_pair_indices(xa, xb, y, y, balanced=True, **kw)
        np.testing.assert_allclose(plain.snCCGP, balanced.snCCGP)


class EnsembleTests(unittest.TestCase):
    def table(self, n_group=60, n_nonchoice=12):
        import pandas as pd
        n = n_group + n_nonchoice
        index = np.linspace(0.3, 0.8, n)
        pref = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        group = np.arange(n) < n_group
        label = np.where(~group, "non-choice", np.where(index >= 0.7, "TI", np.where(index <= 0.4, "TD", "Int")))
        return pd.DataFrame(dict(seed=3, unit=np.arange(n), snCCGP=index, group=group, active=True, label=label,
                                 lo=0.4, hi=0.7, task_a="A", task_b="B", d1=pref, d2=-pref))

    def test_intermediate_ensembles_sit_mid_band(self):
        from holo_predictions.lib.ensembles import draw_ensembles
        t = self.table()
        t.loc[t.group, "snCCGP"] += 0.2                                   # pair mostly above the TI cut
        e = draw_ensembles(t, stim_task="A", kinds=("Int-R",), draws=5)
        right = t[t.group & (t.d1 > 0)]
        nearest = set(right.iloc[np.argsort(np.abs(right.snCCGP.to_numpy() - 0.55), kind="stable")[:15]].unit)
        self.assertTrue(all(set(members) <= nearest for members in e.units))
        self.assertTrue((e.mean_index < t[t.group].snCCGP.median()).all())

    def test_extreme_kinds_draw_from_top_of_one_preference(self):
        from holo_predictions.lib.ensembles import draw_ensembles
        t = self.table()
        e = draw_ensembles(t, stim_task="A", draws=5)
        group = t[t.group]
        top_r = set(group[group.d1 > 0].nlargest(15, "snCCGP").unit)
        bottom_l = set(group[group.d1 < 0].nsmallest(15, "snCCGP").unit)
        for members in e[e.kind == "TI-R"].units:
            self.assertEqual(len(members), 10)
            self.assertTrue(set(members) <= top_r)
        for members in e[e.kind == "TD-L"].units:
            self.assertTrue(set(members) <= bottom_l)
        mixed = e[e.kind == "TI-mixed"]
        self.assertTrue((mixed.frac_pref_R == 0.5).all())
        self.assertTrue((e[e.kind == "TI-R"].frac_pref_agrees == 0).all())   # d2 = -d1 here
        self.assertEqual(len(e[e.kind == "nonchoice"].iloc[0].units), 10)

    def test_preference_follows_the_stimulated_task(self):
        from holo_predictions.lib.ensembles import draw_ensembles
        e = draw_ensembles(self.table(), stim_task="B", kinds=("TI-R",), draws=3)
        self.assertTrue(all(u % 2 == 1 for members in e.units for u in members))   # d2 > 0 on odd units

    def test_small_pool_is_reported_not_padded(self):
        from holo_predictions.lib.ensembles import draw_ensembles, ensemble_mask
        e = draw_ensembles(self.table(n_nonchoice=6), stim_task="A", kinds=("nonchoice", "TI-R"), draws=1)
        small = e[e.kind == "nonchoice"].iloc[0]
        self.assertEqual((small.draw, small.units, small.pool_size), (-1, None, 6))
        mask = ensemble_mask(e[e.kind == "TI-R"], 2, 66, [3, 4])
        self.assertEqual(mask[0].sum(), 10)
        self.assertEqual(mask[1].sum(), 0)


if __name__ == "__main__":
    unittest.main()
