"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen; Reglergrenzen und die dokumentierten Ausgänge."""

import pytest

import vpl_constants as C
import vpl_evaluation as ev
import vpl_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_widget_bounds_and_on_the_step_grid():
    for name, p in C.PRESETS.items():
        assert C.N_MIN <= p["n"] <= C.N_MAX and (p["n"] - C.N_MIN) % C.N_STEP == 0, name
        assert C.W_MIN <= p["w"] <= C.W_MAX and (p["w"] - C.W_MIN) / C.W_STEP == pytest.approx(round((p["w"] - C.W_MIN) / C.W_STEP)), name
        assert p["noise"] in C.NOISE_CHOICES and p["m"] in C.M_CHOICES and p["design"] in C.DESIGNS and p["crit"] in C.CRITERIA and p["lam"] in C.LAM_CHOICES, name
        assert p["truth"] in C.TRUTHS and 0 <= p["seed"] <= C.SEED_MAX, name


def test_default_preset_equals_the_default_settings():
    assert ev.Settings(**C.PRESETS["Standard"]) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_every_default_is_a_valid_widget_value():
    for key, spec in P.SETTING_SPECS.items():
        if spec.choices is not None:
            assert spec.default in spec.choices, key
        else:
            assert spec.lo <= spec.default <= spec.hi, key


def test_the_presets_show_the_documented_outcomes():
    res = {name: ev.analyse(ev.Settings(**p)) for name, p in C.PRESETS.items()}
    std, eq, gr, rnd, few, prior, wide = (res[k] for k in C.PRESETS)
    assert ev.verdict_instance(std)[0] == "success" and abs(std.gap) < 1e-9 and std.ref_kind == "Brute Force" and std.directions == 5
    assert ev.verdict_instance(eq)[0] == "warning" and eq.gap == pytest.approx(0.076, abs=0.005)
    assert ev.verdict_instance(gr)[0] == "warning" and gr.gap == pytest.approx(0.082, abs=0.005) and gr.gap > eq.gap
    assert ev.verdict_instance(rnd)[0] == "warning" and rnd.gap == pytest.approx(0.25, abs=0.03) and rnd.random_mean / rnd.ref_value - 1.0 == pytest.approx(0.25, abs=0.03)
    assert few.directions == 3 and few.nullity == 45 and few.fwhm_center > std.fwhm_center and ev.verdict_instance(few)[0] == "success"
    assert prior.settings.truth == "prior" and prior.err / prior.expected_err == pytest.approx(0.9, abs=0.2) and std.err / std.expected_err < 0.8
    assert wide.settings.design == "equi" and wide.fwhm_center == pytest.approx(9.82, abs=0.1) and wide.trace_r == pytest.approx(7.88, abs=0.05) and wide.directions == 8


def test_experiment_constants_are_consistent():
    assert C.SPIKE_REPS >= 40 and C.RANDOM_DRAWS == 200 and C.ORACLE_DRAWS >= 5000 and C.PRIOR_M in C.M_CHOICES and set(C.DESIGN_MS) <= set(C.M_CHOICES) and set(C.WIDE_MS) <= set(C.M_CHOICES)
    assert C.NULL_MS[-1] == C.DEFAULT_N and C.CAND_STEP == 3 and C.DEFAULT_N % C.CAND_STEP == 0 and C.BRUTE_MAX >= 12870 and set(C.DESIGN_NOISE) <= set(C.NOISE_CHOICES)
    assert C.GAP_OK == 0.03 and 0.0 < C.TWO_SPIKE_LEVEL < 1.0 and C.DEFAULT_M in C.M_CHOICES and C.DEFAULT_DESIGN in C.DESIGNS and C.DEFAULT_CRITERION in C.CRITERIA
