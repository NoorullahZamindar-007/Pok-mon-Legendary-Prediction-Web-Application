"""Regression tests for form parsing and feature-vector building.

app.py imports Flask at module level, so a minimal stub stands in for it
here; the tests only exercise the pure parsing helpers, never the web
server. Runnable with pytest or directly: ``python3 tests/test_feature_vector.py``.
"""

import io
import sys
import os
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# test_app_routes.py imports the real Flask when it runs first in the
# suite; these tests need the stub, so drop the real module (it has a
# __file__) and any app module imported against it, then install the
# stub below as usual.
for _name in ("flask",):
    _mod = sys.modules.get(_name)
    if _mod is not None and getattr(_mod, "__file__", None) is not None:
        del sys.modules[_name]
        sys.modules.pop("app", None)

if "flask" not in sys.modules:
    flask_stub = types.ModuleType("flask")

    class _Flask:
        def __init__(self, *args, **kwargs):
            self.secret_key = None
            self.config = {}

        def route(self, *args, **kwargs):
            def deco(func):
                return func

            return deco

        def errorhandler(self, *args, **kwargs):
            def deco(func):
                return func

            return deco

        def after_request(self, *args, **kwargs):
            def deco(func):
                return func

            return deco

    flask_stub.Flask = _Flask
    flask_stub.abort = lambda *a, **k: None
    flask_stub.jsonify = lambda obj, **k: obj
    flask_stub.render_template = lambda *a, **k: ""
    flask_stub.request = types.SimpleNamespace(
        form={}, content_length=None, stream=io.BytesIO(b"")
    )
    flask_stub.redirect = lambda *a, **k: None
    flask_stub.url_for = lambda *a, **k: ""
    flask_stub.flash = lambda *a, **k: None
    sys.modules["flask"] = flask_stub

import app  # noqa: E402  (import after the flask stub is intentional)


class FakeForm(dict):
    """Dict-like stand-in for Flask's request.form (adds getlist)."""

    def getlist(self, key):
        value = self.get(key)
        if value is None:
            return []
        return value if isinstance(value, list) else [value]


FULL_FEATURES = [
    "Total",
    "HP",
    "Attack",
    "Defense",
    "Sp_Atk",
    "Sp_Def",
    "Speed",
    "Generation",
    "hasGender",
    "hasMegaEvolution",
    "Pr_Male",
    "Height_m",
    "Weight_kg",
    "Catch_Rate",
    "Body_Style_new",
    *app.TYPE_FEATURES,
    *app.COLOR_FEATURES,
]


def test_to_float_rejects_non_finite_values():
    # float("nan") / float("inf") parse successfully, so without an
    # isfinite check they would reach the model as NaN/inf features.
    assert app.to_float("nan", 0.0) == 0.0
    assert app.to_float("inf", 0.0) == 0.0
    assert app.to_float("-inf", 5.0) == 5.0
    assert app.to_float("42.5", 0.0) == 42.5


def test_to_float_falls_back_on_unparseable_values():
    # A string that does not parse at all ("abc", "12px") must fall
    # back to the default like an empty field, instead of raising out
    # of the form parser and losing the prediction.
    assert app.to_float("abc", 3.0) == 3.0
    assert app.to_float("12px", 3.0) == 3.0


def test_get_features_returns_empty_without_a_model():
    # With no model loaded there is no feature list to build against:
    # the caller gets [] and the route renders the 503 page.
    previous_get_model = app.get_model
    app.get_model = lambda: None
    try:
        assert app.get_features() == []
    finally:
        app.get_model = previous_get_model


def test_get_features_tolerates_unusable_feature_names():
    # A retrained/custom model can expose feature_names_in_ as None, a
    # scalar, or a bare string: list(None) raised TypeError (crashing
    # /, /predict and /dashboard with a 500) and list("Total") split
    # the name into characters. Non-string entries (nested lists,
    # ints, None) are equally unusable: nested lists crashed
    # set(features) as unhashable, ints built a nonsense vector.
    # No usable list means [], like no model.
    previous_get_model = app.get_model
    try:
        for bad in (None, 42, "Total", b"Total", [["Total"], ["HP"]], [1, "HP"], [None]):
            app.get_model = lambda bad=bad: types.SimpleNamespace(
                feature_names_in_=bad
            )
            assert app.get_features() == []
        app.get_model = lambda: types.SimpleNamespace(
            feature_names_in_=["Total", "HP"]
        )
        assert app.get_features() == ["Total", "HP"]
    finally:
        app.get_model = previous_get_model


def test_to_int_rejects_fractional_strings():
    # "3.9" used to truncate silently to 3 via int(float(...)); a
    # fractional string is not a valid integer input, so it must fall
    # back to the default like any other unparseable value.
    assert app.to_int("3.9", 1, minimum=1, maximum=9) == 1
    assert app.to_int(" 4 ", 1, minimum=1, maximum=9) == 4
    assert app.to_int("4.0", 1, minimum=1, maximum=9) == 1


def test_to_int_clamps_to_range():
    assert app.to_int("99", 1, minimum=1, maximum=8) == 8
    assert app.to_int("-3", 1, minimum=1, maximum=8) == 1
    assert app.to_int("4", 1, minimum=1, maximum=8) == 4
    assert app.to_int("junk", 1, minimum=1, maximum=8) == 1
    assert app.to_int("", 1, minimum=1, maximum=8) == 1
    assert app.to_int(None, 1, minimum=1, maximum=8) == 1


def test_to_int_clamps_digit_strings_beyond_int_parse_limit():
    # int() refuses strings over Python's 4300-digit parse limit, so
    # a 5000-digit Generation used to fall back to the default 1
    # while Generation=999 clamps to the maximum — a huge number
    # silently became the smallest generation. Clamp it like the
    # overflowing float fields instead; leading zeros are not
    # magnitude, so a long zero-padded 9 is still 9.
    assert app.to_int("9" * 5000, 1, minimum=1, maximum=9) == 9
    assert app.to_int("-" + "9" * 5000, 5, minimum=1, maximum=9) == 1
    assert app.to_int("+" + "9" * 5000, 1, minimum=1, maximum=9) == 9
    assert app.to_int("0" * 5000 + "9", 1, minimum=1, maximum=9) == 9
    # Junk that merely looks long still falls back to the default.
    assert app.to_int("9__" + "9" * 5000, 1, minimum=1, maximum=9) == 1
    form = FakeForm({"Generation": "9" * 5000})
    _, x = app.build_feature_vector(form, FULL_FEATURES)
    assert x["Generation"] == 9.0


def test_to_float_clamps_to_maximum():
    assert app.to_float("99999", 45.0, minimum=0, maximum=255) == 255.0
    assert app.to_float("100", 45.0, minimum=0, maximum=255) == 100.0
    assert app.to_float("-5", 45.0, minimum=0, maximum=255) == 0.0


def test_height_and_weight_clamped_to_plausible_ranges():
    # The tallest/heaviest real Pokemon are ~20 m / ~1000 kg; a tampered
    # value above that must not reach the model unclamped.
    form = FakeForm({"Height_m": "1000000000", "Weight_kg": "1e9"})
    _, x = app.build_feature_vector(form, FULL_FEATURES)
    assert x["Height_m"] == 30.0
    assert x["Weight_kg"] == 1000.0

    form = FakeForm({"Height_m": "1.7", "Weight_kg": "90.5"})
    _, x = app.build_feature_vector(form, FULL_FEATURES)
    assert x["Height_m"] == 1.7
    assert x["Weight_kg"] == 90.5


def test_only_first_two_types_are_encoded():
    # Real Pokemon have at most two types; ticking more must not produce
    # an 11-hot vector the model never saw in training.
    form = FakeForm({"types": ["Fire", "Water", "Grass", "Electric"]})
    _, x = app.build_feature_vector(form, FULL_FEATURES)
    # First two in TYPE_FEATURES order, not form order.
    assert x["Electric"] == 1.0 and x["Fire"] == 1.0
    assert x["Grass"] == 0.0 and x["Water"] == 0.0


def test_catch_rate_clamped_to_game_range():
    # Catch rates in the games run 0..255; a tampered value above that
    # must not reach the model unclamped.
    form = FakeForm({"Catch_Rate": "99999"})
    _, x = app.build_feature_vector(form, FULL_FEATURES)
    assert x["Catch_Rate"] == 255.0

    form = FakeForm({"Catch_Rate": "45"})
    _, x = app.build_feature_vector(form, FULL_FEATURES)
    assert x["Catch_Rate"] == 45.0


def test_body_style_clamped_to_dataset_size():
    # Body_Style_new is a frequency count (Pokemon sharing that body
    # style), so real values run ~1-800 and the dataset holds ~1000
    # Pokemon; a tampered value above that must not reach the model.
    form = FakeForm({"Body_Style_new": "99999"})
    _, x = app.build_feature_vector(form, FULL_FEATURES)
    assert x["Body_Style_new"] == 1000.0

    form = FakeForm({"Body_Style_new": "12"})
    _, x = app.build_feature_vector(form, FULL_FEATURES)
    assert x["Body_Style_new"] == 12.0


def test_generation_clamped_to_real_generations():
    form = FakeForm({"Generation": "25"})
    _, x = app.build_feature_vector(form, FULL_FEATURES)
    assert x["Generation"] == 9.0

    form = FakeForm({"Generation": "-2"})
    _, x = app.build_feature_vector(form, FULL_FEATURES)
    assert x["Generation"] == 1.0


def test_feature_vector_shape_and_order():
    form = FakeForm(
        {
            "Total": "600",
            "HP": "80",
            "types": ["Fire", "Flying"],
            "color": "Red",
            "hasGender": "on",
        }
    )
    vector, x = app.build_feature_vector(form, FULL_FEATURES)
    assert vector.shape == (1, len(FULL_FEATURES))
    assert x["Total"] == 600.0
    assert x["Fire"] == 1.0 and x["Flying"] == 1.0
    assert x["Water"] == 0.0
    assert x["Red"] == 1.0 and x["Blue"] == 0.0
    assert x["hasGender"] == 1.0 and x["hasMegaEvolution"] == 0.0
    # unknown form fields never crash the builder
    form["nonsense"] = "x"
    vector2, _ = app.build_feature_vector(form, FULL_FEATURES)
    assert vector2.shape == vector.shape


def test_total_derived_from_base_stats_when_blank():
    # The browser auto-fills Total from the six stats, but a
    # curl/API-style POST bypasses the JS — the server silently
    # accepted Total=0 with real stats. Derive it as the stats' sum
    # instead, the same rule as the JS auto-fill.
    form = FakeForm(
        {
            "HP": "60",
            "Attack": "70",
            "Defense": "60",
            "Sp_Atk": "70",
            "Sp_Def": "60",
            "Speed": "70",
        }
    )
    _, x = app.build_feature_vector(form, FULL_FEATURES)
    assert x["Total"] == 390.0

    # An explicitly entered Total is still honoured.
    form = FakeForm({"Total": "600", "HP": "80"})
    _, x = app.build_feature_vector(form, FULL_FEATURES)
    assert x["Total"] == 600.0

    # An unparseable or non-finite Total is no more usable than a
    # blank one: it used to fall back to Total=0 via to_float while
    # the real base stats were present.
    for bad_total in ("abc", "nan", "inf", ""):
        form = FakeForm(
            {
                "Total": bad_total,
                "HP": "60",
                "Attack": "70",
                "Defense": "60",
                "Sp_Atk": "70",
                "Sp_Def": "60",
                "Speed": "70",
            }
        )
        _, x = app.build_feature_vector(form, FULL_FEATURES)
        assert x["Total"] == 390.0


def test_display_inputs_hides_unset_one_hots():
    # The result table used to list every one-hot column, so ~20 rows
    # of 0.0 (every unpicked type and color) buried the values the
    # user actually entered. Only the set one-hots are shown now.
    form = FakeForm(
        {
            "Total": "600",
            "HP": "80",
            "types": ["Fire", "Flying"],
            "color": "Red",
        }
    )
    _, x = app.build_feature_vector(form, FULL_FEATURES)
    shown = app.display_inputs(x)
    assert shown["Total"] == 600.0 and shown["HP"] == 80.0
    assert shown["Fire"] == 1.0 and shown["Flying"] == 1.0
    assert shown["Red"] == 1.0
    assert "Water" not in shown and "Grass" not in shown
    assert "Blue" not in shown and "Green" not in shown
    # Numeric features stay visible even when zero, and the order of
    # the model's feature list is preserved.
    assert "Attack" in shown
    assert list(shown)[:2] == ["Total", "HP"]


def test_missing_model_features_raise_clear_error():
    form = FakeForm({"Total": "600"})
    features = [f for f in FULL_FEATURES if f != "Total"]
    try:
        app.build_feature_vector(form, features)
    except ValueError as exc:
        assert "Total" in str(exc)
    else:
        raise AssertionError("expected ValueError for missing feature")


def test_optional_missing_features_degrade_gracefully():
    # A retrained model without the color one-hots still predicts.
    form = FakeForm({"Total": "600", "color": "Red"})
    features = [f for f in FULL_FEATURES if f not in app.COLOR_FEATURES]
    vector, x = app.build_feature_vector(form, features)
    assert vector.shape == (1, len(features))
    assert "Red" not in x


def test_env_int_falls_back_on_bad_values():
    # A malformed env var must not crash the app at startup.
    os.environ["POKEMON_TEST_PORT"] = "not-a-number"
    try:
        assert app._env_int("POKEMON_TEST_PORT", 5000) == 5000
        os.environ["POKEMON_TEST_PORT"] = "8080"
        assert app._env_int("POKEMON_TEST_PORT", 5000) == 8080
        del os.environ["POKEMON_TEST_PORT"]
        assert app._env_int("POKEMON_TEST_PORT", 5000) == 5000
    finally:
        os.environ.pop("POKEMON_TEST_PORT", None)


def test_valid_port_rejects_out_of_range_values():
    # A PORT typo used to crash app.run at startup instead of starting
    # on the default port; 0 would bind a random port the user cannot find.
    assert app._valid_port(5000) == 5000
    assert app._valid_port(8080) == 8080
    assert app._valid_port(1) == 1
    assert app._valid_port(65535) == 65535
    assert app._valid_port(0) == 5000
    assert app._valid_port(-1) == 5000
    assert app._valid_port(65536) == 5000
    assert app._valid_port(70000) == 5000
    assert app._valid_port("abc") == 5000
    assert app._valid_port(None) == 5000


def test_positive_class_proba_handles_single_class_models():
    # Normal two-class model: positive class is True, wherever it sits.
    assert app.positive_class_proba([0.25, 0.75], [False, True]) == 0.75
    assert app.positive_class_proba([0.9, 0.1], [True, False]) == 0.9
    # Single-class models used to crash on a fallback index of 1.
    assert app.positive_class_proba([1.0], [True]) == 1.0
    assert app.positive_class_proba([1.0], [False]) == 0.0
    # No positive class and no single class to infer from: unknown.
    assert app.positive_class_proba([0.5, 0.5], [0, 2]) is None
    # A non-finite probability is unknown, not a renderable percentage.
    # (The NaN/inf must sit in the positive class's own column.)
    assert app.positive_class_proba([float("nan"), 0.5], [True, False]) is None
    assert app.positive_class_proba([0.5, float("inf")], [False, True]) is None
    assert app.positive_class_proba([float("nan"), 0.5], [False, True]) == 0.5


def test_positive_class_proba_rejects_out_of_range_and_non_numeric_values():
    # A probability outside [0, 1] is not a usable percentage: 1.5
    # used to render as "150%" and -0.2 as "-20%" on the result page.
    # Report unknown instead, like the non-finite case above.
    assert app.positive_class_proba([0.5, 1.5], [False, True]) is None
    assert app.positive_class_proba([-0.2, 0.5], [True, False]) is None
    # The [0, 1] endpoints themselves are legitimate probabilities.
    assert app.positive_class_proba([0.0, 1.0], [False, True]) == 1.0
    assert app.positive_class_proba([1.0, 0.0], [False, True]) == 0.0
    # A non-numeric entry used to raise ValueError out of the helper.
    assert app.positive_class_proba([0.5, "high"], [False, True]) is None
    assert app.positive_class_proba([0.5, None], [False, True]) is None


def test_positive_class_proba_returns_none_when_row_shorter_than_classes():
    # A model whose predict_proba row is shorter than its classes_ has
    # no column for the positive class: report unknown instead of
    # indexing past the end of the row.
    assert app.positive_class_proba([0.9], [False, True]) is None
    assert app.positive_class_proba([0.9], [True, False]) == 0.9


class _RaisingProbaModel:
    classes_ = [False, True]

    def predict_proba(self, X):
        raise RuntimeError("not fitted")


class _WorkingProbaModel:
    classes_ = [False, True]

    def predict_proba(self, X):
        return [[0.2, 0.8]]


def test_safe_positive_proba_returns_none_when_predict_proba_raises():
    # A predict_proba failure must not lose the prediction: the route
    # renders it with an unknown probability instead of redirecting.
    assert app.safe_positive_proba(_RaisingProbaModel(), [[0.0]]) is None
    assert app.safe_positive_proba(_WorkingProbaModel(), [[0.0]]) == 0.8
    assert app.safe_positive_proba(object(), [[0.0]]) is None


class _OneDimensionalProbaModel:
    classes_ = [False, True]

    def predict_proba(self, X):
        # A 1-D row instead of a (1, 2) row: [0] is a scalar float, and
        # positive_class_proba used to raise TypeError on len() outside
        # the try, losing a prediction predict() could have rendered.
        return [0.2, 0.8]


def test_safe_positive_proba_returns_none_for_1d_proba_row():
    assert app.safe_positive_proba(_OneDimensionalProbaModel(), [[0.0]]) is None


class _NoClassesModel:
    # predict_proba but no classes_: there is no positive-class column
    # to index, so the probability is unknown rather than a crash.

    def predict_proba(self, X):
        return [[0.2, 0.8]]


def test_safe_positive_proba_returns_none_without_classes():
    assert app.safe_positive_proba(_NoClassesModel(), [[0.0]]) is None


def test_interpret_prediction_handles_string_labels():
    # bool("False") is True, so string labels must be read explicitly.
    assert app.interpret_prediction(True) is True
    assert app.interpret_prediction(False) is False
    assert app.interpret_prediction(1) is True
    assert app.interpret_prediction(0) is False
    assert app.interpret_prediction("True") is True
    assert app.interpret_prediction("False") is False
    assert app.interpret_prediction("false") is False
    assert app.interpret_prediction("1") is True
    assert app.interpret_prediction("0") is False
    assert app.interpret_prediction("maybe") is False
    # Non-1 labels are not the positive class (bool(2)/bool(-1)/
    # bool(nan) are True, which rendered every prediction Legendary
    # for a [1, 2]-label model).
    assert app.interpret_prediction(2) is False
    assert app.interpret_prediction(-1) is False
    assert app.interpret_prediction(float("nan")) is False
    assert app.interpret_prediction(b"False") is False


def test_positive_class_proba_handles_string_labels():
    # A model retrained with string labels used to report the
    # probability as unknown: `True in ["False", "True"]` is False,
    # so no positive column was ever found even though predict_proba
    # returned a usable row.
    assert app.positive_class_proba([0.2, 0.8], ["False", "True"]) == 0.8
    assert app.positive_class_proba([0.8, 0.2], ["True", "False"]) == 0.8
    assert app.positive_class_proba([0.2, 0.8], ["0", "1"]) == 0.8
    # bool and numeric labels keep working as before
    assert app.positive_class_proba([0.2, 0.8], [False, True]) == 0.8
    assert app.positive_class_proba([0.2, 0.8], [0, 1]) == 0.8
    # single-class string models: ["False"] is the negative class, so
    # its Legendary probability is 0.0, not 1.0 (bool("False") is True).
    assert app.positive_class_proba([1.0], ["False"]) == 0.0
    assert app.positive_class_proba([1.0], ["True"]) == 1.0
    assert app.positive_class_proba([1.0], [False]) == 0.0
    assert app.positive_class_proba([1.0], [True]) == 1.0


class _ScalarImportanceModel:
    feature_names_in_ = ["Total", "HP"]
    feature_importances_ = 0.5


class _RankedImportanceModel:
    feature_names_in_ = ["Total", "HP", "Attack"]
    feature_importances_ = [0.1, float("nan"), 0.9]


class _MixedImportanceModel:
    feature_names_in_ = ["A", "B", "C"]
    feature_importances_ = [0.5, "junk", 0.2]


def test_top_feature_importances_handles_scalar_importances():
    # A retrained estimator can expose feature_importances_ as a scalar;
    # len() on it used to raise TypeError inside the dashboard route and
    # crash /dashboard with a 500 instead of the "not available" warning.
    assert app.top_feature_importances(_ScalarImportanceModel(), ["Total", "HP"]) == ([], [])


def test_top_feature_importances_ranks_and_drops_non_finite():
    labels, values = app.top_feature_importances(
        _RankedImportanceModel(), ["Total", "HP", "Attack"]
    )
    assert labels == ["Attack", "Total"]
    assert values == [0.9, 0.1]


def test_top_feature_importances_skips_unparseable_values():
    # One importance that float() cannot parse (a stray string from a
    # retrained model) must not lose the whole ranking: skip it and
    # rank the values that do parse.
    labels, values = app.top_feature_importances(
        _MixedImportanceModel(), ["A", "B", "C"]
    )
    assert labels == ["A", "C"]
    assert values == [0.5, 0.2]


def test_is_positive_label_returns_false_for_array_labels():
    # Comparing an array label with == yields an array, and bool() on
    # it raises: a class label that is itself an array must read as
    # "not positive", not crash the probability lookup.
    assert app._is_positive_label(np.array([1, 0])) is False
    assert app._is_positive_label(np.array([True])) is True
    # Length mismatch: no usable ranking.
    assert app.top_feature_importances(_RankedImportanceModel(), ["Total"]) == ([], [])
    # No importances attribute at all.
    assert app.top_feature_importances(object(), ["Total"]) == ([], [])


def test_unknown_color_and_type_degrade_to_all_zero_one_hots():
    # "Orange" is not a trained color and Fairy/Ghost are not among the
    # 11 modelled types: the vector must stay well-formed (all-zero
    # type/color one-hots) instead of raising or mis-assigning a feature.
    form = FakeForm({"Total": "600", "types": ["Fairy", "Ghost"], "color": "Orange"})
    vector, x = app.build_feature_vector(form, FULL_FEATURES)

    assert vector.shape == (1, len(FULL_FEATURES))
    for name in app.TYPE_FEATURES + app.COLOR_FEATURES:
        assert x[name] == 0.0
    assert x["Total"] == 600.0


def test_type_and_color_match_case_insensitively():
    # The browser sends the canonical "Fire"/"Red", but a curl/API-style
    # POST naturally sends "fire"/"red": the old exact match silently
    # encoded those as no type and no color at all.
    form = FakeForm(
        {"Total": "600", "types": ["fire", " FLYING "], "color": " red "}
    )
    _, x = app.build_feature_vector(form, FULL_FEATURES)
    assert x["Fire"] == 1.0 and x["Flying"] == 1.0
    assert x["Red"] == 1.0
    # The two-type cap still applies after normalising case.
    form = FakeForm({"types": ["water", "grass", "electric"]})
    _, x = app.build_feature_vector(form, FULL_FEATURES)
    assert sum(x[t] for t in app.TYPE_FEATURES) == 2.0


def test_gray_spelling_maps_to_the_trained_grey_feature():
    # The trained color feature is "Grey"; a US-English API client
    # sending "gray" used to get an all-zero color vector.
    for value in ("gray", " Gray ", "GREY"):
        _, x = app.build_feature_vector(
            FakeForm({"Total": "600", "color": value}), FULL_FEATURES
        )
        assert x["Grey"] == 1.0, value


def test_boolean_fields_accept_api_style_true_values():
    # A ticked browser checkbox sends "on", but a curl/API-style POST
    # naturally sends "true"/"1"/"yes": those used to encode as 0, so
    # hasGender=true reached the model as "no gender".
    for value in ("on", "true", "True", "1", "yes", " ON "):
        form = FakeForm({"hasGender": value, "hasMegaEvolution": value})
        _, x = app.build_feature_vector(form, FULL_FEATURES)
        assert x["hasGender"] == 1.0, value
        assert x["hasMegaEvolution"] == 1.0, value
    for value in ("off", "false", "0", "no", "", "banana"):
        form = FakeForm({"hasGender": value, "hasMegaEvolution": value})
        _, x = app.build_feature_vector(form, FULL_FEATURES)
        assert x["hasGender"] == 0.0, value
        assert x["hasMegaEvolution"] == 0.0, value
    # Unticked checkboxes send nothing at all.
    _, x = app.build_feature_vector(FakeForm({}), FULL_FEATURES)
    assert x["hasGender"] == 0.0
    assert x["hasMegaEvolution"] == 0.0


def test_genderless_pr_male_matches_training_imputation():
    # Genderless Pokemon have no Pr_Male in the dataset; the notebook
    # imputed the 77 missing values with exactly 0.5, so unticking
    # hasGender while leaving Pr_Male at 0.875 used to send a
    # combination no training row has. It must encode as 0.5, while a
    # gendered Pokemon keeps the submitted proportion.
    _, x = app.build_feature_vector(FakeForm({"Pr_Male": "0.875"}), FULL_FEATURES)
    assert x["hasGender"] == 0.0
    assert x["Pr_Male"] == 0.5
    _, x = app.build_feature_vector(
        FakeForm({"hasGender": "on", "Pr_Male": "0.875"}), FULL_FEATURES
    )
    assert x["hasGender"] == 1.0
    assert x["Pr_Male"] == 0.875


def test_dashboard_degrades_gracefully_for_scalar_importances():
    # End-to-end through the route: a scalar-importance model must render
    # (stubbed render_template returns ""), not raise.
    previous = app._model
    app._model = _ScalarImportanceModel()
    try:
        assert app.dashboard() == ""
    finally:
        app._model = previous


def test_predict_hides_model_valueerror_from_user():
    # A retrained pickle whose predict() raises ValueError (e.g. a
    # feature-count mismatch) used to flash the raw sklearn message to
    # the user; only build_feature_vector errors are user-friendly.
    # The stubbed Flask harness: capture flash, feed an empty form
    # (defaults fill the vector), and restore module state afterwards.
    import types as _types

    class _MismatchModel:
        feature_names_in_ = FULL_FEATURES
        classes_ = [False, True]

        def predict_proba(self, X):
            return [[0.2, 0.8]]

        def predict(self, X):
            raise ValueError(
                "X has 37 features, but RandomForestClassifier is expecting 42"
            )

    messages = []
    previous_model = app._model
    previous_form = app.request.form
    previous_flash = app.flash
    app._model = _MismatchModel()
    app.request.form = FakeForm({})
    app.flash = lambda message, *a, **k: messages.append(message)
    try:
        app.predict()
    finally:
        app._model = previous_model
        app.request.form = previous_form
        app.flash = previous_flash
    assert len(messages) == 1
    assert messages[0] == "Prediction failed — please try again."
    assert "RandomForestClassifier" not in messages[0]
    assert "37 features" not in messages[0]


def test_predict_still_shows_friendly_build_errors():
    # The split must not swallow the friendly message: a model missing
    # a required feature still reports it by name.
    class _MissingFeatureModel:
        feature_names_in_ = [f for f in FULL_FEATURES if f != "Total"]
        classes_ = [False, True]

        def predict_proba(self, X):
            return [[0.2, 0.8]]

        def predict(self, X):
            return [True]

    messages = []
    previous_model = app._model
    previous_form = app.request.form
    previous_flash = app.flash
    app._model = _MissingFeatureModel()
    app.request.form = FakeForm({})
    app.flash = lambda message, *a, **k: messages.append(message)
    try:
        app.predict()
    finally:
        app._model = previous_model
        app.request.form = previous_form
        app.flash = previous_flash
    assert len(messages) == 1
    assert "Total" in messages[0]


def test_health_reports_model_state():
    # Liveness probe for PaaS hosts: always 200 while the app is up;
    # the model field says whether a prediction is currently possible.
    previous_model = app._model
    app._model = object()
    try:
        body, status = app.health()
        assert status == 200
        assert body == {"status": "ok", "model": "loaded"}
    finally:
        app._model = previous_model

    # A missing pickle must not fail the probe: the app is up and
    # serves the friendly error page, so the model just reports
    # unavailable.
    previous_path = app.MODEL_PATH
    app._model = None
    app._model_error = None
    app.MODEL_PATH = "/nonexistent/pokemon_model.pickle"
    try:
        body, status = app.health()
        assert status == 200
        assert body == {"status": "ok", "model": "unavailable"}
    finally:
        app._model = previous_model
        app._model_error = None
        app.MODEL_PATH = previous_path


def test_first_prediction_tolerates_scalar_returns():
    # sklearn predict() normally returns a 1-element array, but a
    # retrained/custom model can return a 0-d array or a bare scalar:
    # [0] on those raises IndexError/TypeError and used to lose the
    # prediction to the generic error page even though the model
    # answered.
    import numpy as _np

    class _ScalarModel:
        def __init__(self, value):
            self._value = value

        def predict(self, X):
            return self._value

    assert app.first_prediction(_ScalarModel(_np.array(True)), [[0.0]]) == True
    assert app.first_prediction(_ScalarModel(True), [[0.0]]) == True
    assert app.first_prediction(_ScalarModel([False]), [[0.0]]) == False
    assert app.first_prediction(_ScalarModel(_np.array([True])), [[0.0]]) == True
    # An empty result (or None) is still an error: there is no
    # prediction to render.
    for bad in ([], _np.array([]), None):
        try:
            app.first_prediction(_ScalarModel(bad), [[0.0]])
        except ValueError as exc:
            assert "no prediction" in str(exc)
        else:
            raise AssertionError("expected ValueError for %r" % (bad,))


def test_predict_renders_a_scalar_prediction():
    # End-to-end through the route: a model whose predict() returns a
    # 0-d array must render (stubbed render_template returns ""), not
    # flash the generic error.
    import numpy as _np

    class _ScalarPredictModel:
        feature_names_in_ = FULL_FEATURES
        classes_ = [False, True]

        def predict_proba(self, X):
            return [[0.2, 0.8]]

        def predict(self, X):
            return _np.array(True)

    messages = []
    previous_model = app._model
    previous_form = app.request.form
    previous_flash = app.flash
    app._model = _ScalarPredictModel()
    app.request.form = FakeForm({})
    app.flash = lambda message, *a, **k: messages.append(message)
    try:
        assert app.predict() == ""
    finally:
        app._model = previous_model
        app.request.form = previous_form
        app.flash = previous_flash
    assert messages == []


def test_predict_errors_on_empty_prediction():
    # A model returning no predictions has nothing to render: the
    # route must flash the generic error, not crash on [0].
    class _EmptyPredictModel:
        feature_names_in_ = FULL_FEATURES
        classes_ = [False, True]

        def predict_proba(self, X):
            return [[0.2, 0.8]]

        def predict(self, X):
            return []

    messages = []
    previous_model = app._model
    previous_form = app.request.form
    previous_flash = app.flash
    app._model = _EmptyPredictModel()
    app.request.form = FakeForm({})
    app.flash = lambda message, *a, **k: messages.append(message)
    try:
        app.predict()
    finally:
        app._model = previous_model
        app.request.form = previous_form
        app.flash = previous_flash
    assert len(messages) == 1
    assert messages[0] == "Prediction failed — please try again."



def test_to_float_overflow_clamps_instead_of_defaulting():
    # "1e999" parses to inf; HP=999 clamps to 255, so an overflowing
    # magnitude must clamp too instead of silently zeroing the stat.
    assert app.to_float("1e999", 0, minimum=0, maximum=255) == 255.0
    assert app.to_float("-1e999", 0, minimum=0, maximum=255) == 0.0
    assert app.to_float("inf", 0, minimum=0, maximum=255) == 0.0


def test_total_and_pr_male_overflow_clamps_instead_of_defaulting():
    # Total and Pr_Male were the two numeric fields the overflow
    # clamp missed: Total parsed separately and treated 1e999 as
    # non-finite (deriving the stats' sum, 390, instead of clamping
    # to 1530 like Total=9999), and Pr_Male clamped only outside
    # to_float, so 1e999 fell back to the 0.5 default instead of
    # clamping to 1.0 like Pr_Male=2. A literal inf keeps the old
    # derive/default behaviour.
    stats = {
        "HP": "60",
        "Attack": "70",
        "Defense": "60",
        "Sp_Atk": "70",
        "Sp_Def": "60",
        "Speed": "70",
        "hasGender": "on",
    }
    _, x = app.build_feature_vector(
        FakeForm({**stats, "Total": "1e999", "Pr_Male": "1e999"}),
        FULL_FEATURES,
    )
    assert x["Total"] == 1530.0
    assert x["Pr_Male"] == 1.0

    _, x = app.build_feature_vector(
        FakeForm({**stats, "Total": "-1e999", "Pr_Male": "-1e999"}),
        FULL_FEATURES,
    )
    assert x["Total"] == 0.0
    assert x["Pr_Male"] == 0.0

    _, x = app.build_feature_vector(
        FakeForm({**stats, "Total": "inf", "Pr_Male": "inf"}),
        FULL_FEATURES,
    )
    assert x["Total"] == 390.0
    assert x["Pr_Male"] == 0.5


if __name__ == "__main__":
    # Kept at the end of the file: Python executes top to bottom, so a
    # block placed earlier runs before later tests are defined — the old
    # hand-listed block crashed on a not-yet-defined test and silently
    # skipped six others on direct runs (pytest still collected them).
    # Auto-discover every test_* function so a new test can never be
    # missed from the direct run again.
    for _name, _func in sorted(globals().items()):
        if _name.startswith("test_") and callable(_func):
            _func()
    print("all feature-vector tests pass")


class _NegativeImportanceModel:
    feature_names_in_ = ["A", "B", "C"]
    feature_importances_ = [0.5, -0.2, 0.3]


def test_top_feature_importances_drops_negative_and_bad_limit():
    # Importances are shares: a negative value rendered as a
    # negative dashboard bar, and a negative limit sliced from
    # the end instead of showing none.
    labels, values = app.top_feature_importances(
        _NegativeImportanceModel(), ["A", "B", "C"]
    )
    assert labels == ["A", "C"]
    assert values == [0.5, 0.3]
    assert app.top_feature_importances(
        _NegativeImportanceModel(), ["A", "B", "C"], limit=-1
    ) == ([], [])
