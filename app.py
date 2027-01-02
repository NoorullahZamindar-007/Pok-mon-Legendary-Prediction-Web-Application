import math
import os
import sys
import pickle
import threading
import warnings
import numpy as np 
from flask import Flask, abort, jsonify, render_template, request, redirect, url_for, flash 

# build_feature_vector returns a bare ndarray, so sklearn warns on
# every prediction ("X does not have valid feature names, but ... was
# fitted with feature names"). Install the filter once at import:
# the old per-call warnings.catch_warnings() mutated global warning
# state, which is not thread-safe under the threaded dev server (one
# thread's __exit__ could restore state another thread saved
# mid-flight). The filter is identical on every call, so installing it
# once buys nothing less and leaks nothing across threads.
warnings.filterwarnings(
    "ignore",
    message=".*valid feature names.*",
    category=UserWarning,
)
 
# ---- Fix for pickles created with newer numpy paths (numpy._core) ----
# If your pickle throws: ModuleNotFoundError: No module named 'numpy._core'
# this alias usually fixes it. Only install it when numpy._core is
# genuinely missing (numpy 1.x): on numpy 2 it already ships natively,
# and overwriting sys.modules["numpy._core"] with the deprecated
# numpy.core shim made every numpy._core import recurse until unpickling
# the model died with "maximum recursion depth exceeded" — the whole app
# answered 503 on numpy 2 even though the pickle loads fine there.
try:
    import numpy._core  # noqa: F401  (exists natively on numpy >= 2)
except ImportError:
    try:
        import numpy as _np
        sys.modules["numpy._core"] = _np.core
        sys.modules["numpy._core._multiarray_umath"] = _np.core._multiarray_umath
        sys.modules["numpy._core.multiarray"] = _np.core.multiarray
        sys.modules["numpy._core.umath"] = _np.core.umath
    except Exception:
        pass

app = Flask(__name__)
# The prediction form is ~2 KB; without a cap an unbounded POST body is
# read into memory. 16 KB leaves ample room for the form plus overhead.
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
# Read the session-signing key from the environment so every deployment can
# use its own secret. The fallback keeps local development working; set
# SECRET_KEY in production because anyone with the default key can forge
# session cookies. An empty SECRET_KEY (a blank line in a PaaS/container
# env template) must fall back too: Flask treats "" as no key at all, so
# every flash() raised RuntimeError and prediction errors answered 500
# instead of redirecting back to the form — and the warning below never
# printed, because "" is not the default string it compares against.
# A whitespace-only value is the same blank line with spaces: it is
# truthy, so it used to become the signing key itself — a predictable
# "   " anyone can forge session cookies with — again with no warning.
# Strip padding (as FLASK_HOST does) and fall back when nothing remains.
app.secret_key = (
    (os.environ.get("SECRET_KEY") or "").strip() or "change-this-secret-key"
)
# The session only carries flash messages, but without SameSite the
# cookie rides along on cross-site POSTs to /predict; Lax keeps it
# first-party while still allowing normal top-level navigation.
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
if app.secret_key == "change-this-secret-key":
    print("WARNING: using the default Flask secret key; set the SECRET_KEY env var.") 

MODEL_PATH = os.path.join(os.path.dirname(__file__), "pokemon_model.pickle")


def _env_int(name, default):
    """Read an integer environment variable, falling back to *default* when
    unset or malformed instead of crashing the app at startup."""
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _valid_port(port, default=5000):
    """Return a usable TCP port, falling back to *default* when the
    configured value is out of range.

    A PORT of 0 asks the OS for a random port the user cannot find, and
    a negative or >65535 value crashes app.run at startup; a typo like
    70000 used to kill the app instead of starting on the default port.
    """
    try:
        port = int(port)
    except (TypeError, ValueError):
        return default
    if 1 <= port <= 65535:
        return port
    return default

# Load the model lazily on first use instead of at import time, so a
# missing or corrupt pickle no longer crashes the whole app on startup.
# Callers check get_model() and render a friendly 503 page when it fails.
_model = None
_model_error = None
# Guards the lazy load: without it, two concurrent first requests could
# both unpickle the model and race on the globals above.
_model_lock = threading.Lock()


def get_model():
    """Return the trained model, loading it on first call.

    Returns None when the model file is missing or cannot be unpickled;
    the reason is stored in _model_error for the error page.
    """
    global _model, _model_error
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:
            return _model
        # Not cached yet: retry the load on every call so that dropping the
        # model file into place is enough to recover (no app restart needed).
        _model_error = None
        try:
            with open(MODEL_PATH, "rb") as f:
                loaded = pickle.load(f)
            if loaded is None or not callable(getattr(loaded, "predict", None)):
                # A pickle that unpickles to None contains no model:
                # the load "succeeded", so without this check the 503
                # page rendered the literal text "None" instead of an
                # explanation. The same goes for a pickle of the wrong
                # object entirely (a dict, a DataFrame, a list saved by
                # mistake): it "loaded", /health reported it loaded and
                # the form rendered, but every prediction then failed
                # with the generic flash. Treat both as load failures
                # like a corrupt pickle, so the error page says what to
                # do — and do not cache the bad object, so replacing
                # the file recovers without a restart.
                _model_error = (
                    f"Model file {os.path.basename(MODEL_PATH)} contains no model. "
                    "Train the model with Pokemon.ipynb and place "
                    "pokemon_model.pickle next to app.py."
                )
            else:
                _model = loaded
        except FileNotFoundError:
            _model_error = (
                f"Model file not found: {os.path.basename(MODEL_PATH)}. "
                "Train the model with Pokemon.ipynb and place "
                "pokemon_model.pickle next to app.py."
            )
        except Exception as exc:
            _model_error = f"Could not load the model from {os.path.basename(MODEL_PATH)}: {exc}"
    return _model


def get_features():
    """Feature names in the order the model expects (empty if no model)."""
    model = get_model()
    if model is None:
        return []
    names = getattr(model, "feature_names_in_", [])
    # A retrained/custom model can expose feature_names_in_ as None, a
    # scalar, or a bare string: list(None)/list(42) raised TypeError
    # and crashed /, /predict and /dashboard with a 500, while
    # list("Total") silently split the name into single characters.
    # Report no usable feature list instead — build_feature_vector
    # then raises its friendly missing-feature error on /predict.
    if names is None or isinstance(names, (str, bytes)):
        return []
    try:
        names = list(names)
    except TypeError:
        return []
    # Non-string entries are just as unusable: nested lists crashed
    # build_feature_vector's set(features) with "unhashable type"
    # (a 500 on /predict), and integer entries silently built a
    # vector against features that do not exist. np.str_ is a str
    # subclass, so the real model's names pass unchanged.
    if not all(isinstance(name, str) for name in names):
        return []
    return names


def model_unavailable():
    """Friendly 503 response used when the model could not be loaded."""
    # _model_error is shared state: under the threaded server a
    # concurrent request's retry clears it (get_model resets it before
    # reloading) while this request is between get_model() returning
    # None and rendering here, so the page could show the literal
    # text "None" instead of an explanation. Fall back to a generic
    # message when the recorded reason has been cleared that way.
    error = _model_error or (
        "The model file could not be loaded. Train the model with "
        "Pokemon.ipynb and place pokemon_model.pickle next to app.py."
    )
    return render_template("model_error.html", error=error), 503

TYPE_FEATURES = [
    "Dark", "Dragon", "Electric", "Fighting", "Fire", "Flying",
    "Grass", "Normal", "Poison", "Rock", "Water"
]

COLOR_FEATURES = [
    "Black", "Blue", "Brown", "Green", "Grey", "Pink",
    "Purple", "Red", "White", "Yellow"
]


def to_float(val, default=0.0, minimum=None, maximum=None):
    """Parse a numeric form field, falling back to default on bad input.

    minimum/maximum clamp the result; game stats and measurements can
    never be negative, so a tampered form value cannot poison the model.
    Non-finite values (nan/inf) also fall back: float("nan") parses fine
    but would otherwise flow straight into the model as a NaN feature.
    """
    try:
        if val is None or str(val).strip() == "":
            result = float(default)
        else:
            result = float(val)
    except Exception:
        result = float(default)
    if not math.isfinite(result):
        # An overflowing magnitude ("1e999") parses to inf but is a
        # huge number, not a non-number: HP=999 clamps to the 255
        # maximum, so 1e999 falling back to the default (0) silently
        # zeroed the stat. Clamp overflow to the nearer bound; a
        # literal inf/nan still falls back to the default.
        raw = str(val).strip().lower() if val is not None else ""
        if result == math.inf and maximum is not None and "inf" not in raw:
            result = float(maximum)
        elif result == -math.inf and minimum is not None and "inf" not in raw:
            result = float(minimum)
        else:
            result = float(default)
    if minimum is not None:
        result = max(minimum, result)
    if maximum is not None:
        result = min(maximum, result)
    return result


def to_int(val, default=0, minimum=None, maximum=None):
    """Parse an integer form field, falling back to default on bad input.

    minimum/maximum clamp the result, so a tampered form value cannot
    smuggle out-of-range numbers into the model. A fractional string
    such as "3.9" is not a valid integer: the old int(float(val))
    silently truncated it to 3, so it now falls back to default
    instead of quietly changing the user's input.
    """
    raw = "" if val is None else str(val).strip()
    # A digit string longer than Python's int-parsing limit (4300
    # digits by default, well inside the 16 KB form cap) makes int()
    # raise ValueError, so Generation=999...9 (5000 digits) fell
    # back to the default 1 while Generation=999 (or an overflowing
    # float field) clamps to the maximum. It is a huge number, not
    # a non-number: clamp it to the nearer bound like to_float
    # does. Leading zeros carry no magnitude, so strip them before
    # judging length — "000...09" is still just 9.
    digits = raw[1:] if raw[:1] in ("+", "-") else raw
    if (
        digits
        and all(c.isdecimal() or c == "_" for c in digits)
        and not digits.startswith("_")
        and not digits.endswith("_")
        and "__" not in digits
    ):
        significant = digits.replace("_", "").lstrip("0")
        if len(significant) > 18:
            bound = minimum if raw.startswith("-") else maximum
            return int(bound) if bound is not None else int(default)
        # Parse the significant digits, not raw: int() counts the
        # leading zeros toward its digit limit too, so a zero-padded
        # "000...09" raised and fell back to the default as well.
        result = int(significant or "0", 10)
        if raw.startswith("-"):
            result = -result
    else:
        try:
            result = int(raw, 10) if raw else int(default)
        except Exception:
            result = int(default)
    if minimum is not None:
        result = max(minimum, result)
    if maximum is not None:
        result = min(maximum, result)
    return result


def _form_bool(val):
    """Read a boolean form field as 1.0/0.0.

    A ticked browser checkbox sends "on" and an unticked one sends
    nothing, but a curl/API-style POST naturally sends "true", "1" or
    "yes" — the old ``== "on"`` check silently encoded those as 0, so
    hasGender=true reached the model as "no gender". Anything else
    ("off", "false", "0", absent, garbage) stays 0.
    """
    return 1.0 if str(val).strip().lower() in {"on", "true", "1", "yes"} else 0.0


# Battle stats every trained model must provide; a model missing one of
# these cannot produce a meaningful prediction.
_REQUIRED_FEATURES = {
    "Total",
    "HP",
    "Attack",
    "Defense",
    "Sp_Atk",
    "Sp_Def",
    "Speed",
}


def build_feature_vector(form, features):
    """
    Build a single-row feature vector in the exact order model expects.

    Assignments are guarded by the model's actual feature list: if the
    pickle was retrained with different features, a missing column raises
    a clear error instead of a bare KeyError, and extra form fields are
    ignored instead of crashing the prediction.
    """
    known = set(features)

    # The core battle stats must exist in the trained model; anything else
    # degrades gracefully to its default below.
    missing = sorted(n for n in _REQUIRED_FEATURES if n not in known)
    if missing:
        raise ValueError(
            "The trained model is missing expected feature(s): "
            + ", ".join(missing)
            + ". Retrain it with Pokemon.ipynb."
        )

    values = {}

    def put(name, value):
        if name in known:
            values[name] = value

    # numeric inputs; base stats are capped at 255 in the games, so
    # Total cannot exceed 6 x 255 — a tampered value must not reach
    # the model as a wildly out-of-distribution feature.
    # The six base stats first: when Total is blank/missing the browser
    # auto-fill (static/js/app.js syncTotal) is the only thing keeping
    # it consistent, and a curl/API-style POST bypasses it — the server
    # silently accepted Total=0 with HP 60/Attack 70/... Derive it as
    # the stats' sum here, the same rule as the JS. An explicitly
    # entered Total is still honoured. An unparseable or non-finite
    # Total ("abc", "nan") is no more usable than a blank one, so it
    # derives too instead of falling back to Total=0 via to_float.
    # An overflowing magnitude ("1e999") is different, as in
    # to_float: Total=9999 clamps to 1530, so 1e999 must clamp too
    # instead of deriving the stats' sum as if it were blank (and
    # -1e999 clamps to 0). Only a literal inf/nan derives.
    base_stats = {
        name: to_float(form.get(name), 0, minimum=0, maximum=255)
        for name in ("HP", "Attack", "Defense", "Sp_Atk", "Sp_Def", "Speed")
    }
    raw_total = form.get("Total")
    try:
        parsed_total = float(raw_total)
    except (TypeError, ValueError):
        parsed_total = None
    if parsed_total is not None and math.isinf(parsed_total) and (
        "inf" not in str(raw_total).strip().lower()
    ):
        put("Total", 1530.0 if parsed_total > 0 else 0.0)
    elif parsed_total is None or not math.isfinite(parsed_total):
        put("Total", sum(base_stats.values()))
    else:
        put("Total", max(0.0, min(1530.0, parsed_total)))
    for name, value in base_stats.items():
        put(name, value)

    # Generation is 1-based; nine generations exist since Scarlet/Violet
    # (Gen 9, 2022). A tampered form value outside that range is clamped
    # instead of reaching the model.
    put("Generation", to_int(form.get("Generation"), 1, minimum=1, maximum=9))

    # bool-ish
    has_gender = _form_bool(form.get("hasGender"))
    put("hasGender", has_gender)
    put("hasMegaEvolution", _form_bool(form.get("hasMegaEvolution")))

    # proportion male (0..1). Genderless Pokemon have no Pr_Male in
    # the dataset: the notebook imputed those 77 missing values with
    # exactly 0.5, so every genderless training row is
    # hasGender=0/Pr_Male=0.5. Unticking hasGender while leaving the
    # Pr_Male field at e.g. 0.875 used to send that combination the
    # model never saw; force the imputed value the same way.
    if has_gender:
        # Pass the bounds into to_float (instead of clamping only
        # outside it) so an overflowing Pr_Male=1e999 clamps to 1.0
        # like Pr_Male=2 does, instead of falling back to the 0.5
        # default; -1e999 clamps to 0.0 the same way.
        pr_male = to_float(form.get("Pr_Male"), 0.5, minimum=0.0, maximum=1.0)
    else:
        pr_male = 0.5
    put("Pr_Male", pr_male)

    # size + catch: the tallest/heaviest real Pokemon are ~20 m / ~1000 kg,
    # so generous caps keep tampered values from reaching the model as
    # wildly out-of-distribution features, like the other numeric fields.
    put("Height_m", to_float(form.get("Height_m"), 1.0, minimum=0, maximum=30))
    put("Weight_kg", to_float(form.get("Weight_kg"), 10.0, minimum=0, maximum=1000))
    # Catch rates in the games run 0..255; a tampered value above that is
    # outside anything the model was trained on, so clamp it like
    # Generation instead of feeding it straight to the model.
    put("Catch_Rate", to_float(form.get("Catch_Rate"), 45.0, minimum=0, maximum=255))

    # Body_Style_new was frequency-encoded in your notebook (how many
    # Pokemon share that body style), so real values run ~1-800 and the
    # dataset holds ~1000 Pokemon; cap it like the other numeric fields
    # so a tampered value cannot reach the model out-of-distribution.
    put("Body_Style_new", to_float(form.get("Body_Style_new"), 1.0, minimum=0, maximum=1000))

    # types (multi-select): real Pokemon have at most two types, so an
    # 11-hot vector is input the model never saw in training. Keep only
    # the first two selected types, in TYPE_FEATURES order. Match
    # case-insensitively and ignore surrounding whitespace, like the
    # boolean fields above: the browser sends the canonical "Fire",
    # but a curl/API-style POST naturally sends "fire", which the old
    # exact match silently encoded as no type at all.
    submitted_types = {
        str(t).strip().lower() for t in form.getlist("types")
    }
    selected_types = [
        t for t in TYPE_FEATURES if t.lower() in submitted_types
    ][:2]
    for t in TYPE_FEATURES:
        put(t, 1.0 if t in selected_types else 0.0)

    # colors (single-select), matched the same forgiving way. The
    # trained feature is spelled "Grey", but an API-style POST from a
    # US-English client naturally sends "gray", which used to encode
    # as no color at all.
    submitted_color = str(form.get("color") or "").strip().lower()
    if submitted_color == "gray":
        submitted_color = "grey"
    selected_color = next(
        (c for c in COLOR_FEATURES if c.lower() == submitted_color), None
    )
    if selected_color is not None:
        put(selected_color, 1.0)

    # Return np array in correct column order
    x = {name: values.get(name, 0.0) for name in features}
    return np.array([[x[name] for name in features]], dtype=float), x


def display_inputs(x_dict):
    """Inputs worth showing on the result page.

    The raw feature dict lists every one-hot column, so the result
    table showed ~20 rows of 0.0 (every unpicked type and color) that
    bury the values the user actually entered. Keep every numeric
    feature and only the one-hot type/color features that are set.
    """
    shown = {}
    for name, value in x_dict.items():
        if name in TYPE_FEATURES or name in COLOR_FEATURES:
            if value == 1.0:
                shown[name] = value
        else:
            shown[name] = value
    return shown


def _is_positive_label(value):
    """True when a class label means the positive (Legendary) class.

    String labels are read explicitly (bool("False") is True), and a
    numeric label counts only when it equals 1: a two-class model with
    labels [0, 2] has no identifiable positive class, so its
    probability stays unknown instead of picking column 1.
    """
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "legendary"}
    try:
        return bool(value == 1)
    except Exception:
        return False


def positive_class_proba(proba_row, classes):
    """Probability of the positive (True) class from a predict_proba row.

    Returns None when the positive class cannot be determined. A model
    trained on a single class has no positive-class column to index:
    its probability is 1.0 if that class is the positive one, else 0.0.
    The old inline code fell back to index 1 here, crashed with
    IndexError, and lost the whole prediction to a redirect.
    """
    classes = list(classes)
    # String labels need the same explicit reading as predictions:
    # `True in ["False", "True"]` is False, so a retrained model with
    # string labels used to report its probability as unknown even
    # though predict_proba returned a usable row.
    positive_idx = next(
        (i for i, label in enumerate(classes) if _is_positive_label(label)),
        None,
    )
    if positive_idx is not None:
        if positive_idx >= len(proba_row):
            return None
        # A NaN/inf probability is not a usable percentage: report it
        # as unknown instead of rendering "nan%" on the result page.
        # The same goes for a value outside [0, 1] (a miscalibrated or
        # hand-rolled predict_proba returning 1.5 rendered "150%") and
        # for a non-numeric entry, whose float() conversion used to
        # raise out of this helper instead of reporting unknown.
        try:
            value = float(proba_row[positive_idx])
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) and 0.0 <= value <= 1.0 else None
    if len(classes) == 1:
        # No positive label among a single class means that class is
        # the negative one (e.g. ["False"]): its Legendary probability
        # is 0.0. The old `1.0 if classes[0] else 0.0` read
        # bool("False") as True and reported 1.0 instead.
        return 0.0
    return None


def _call_model_quietly(model, method, X):
    """Call model.predict/predict_proba without the feature-names warning.

    build_feature_vector returns a bare ndarray, so sklearn warns on
    every prediction (see the module-level filter above). Anything
    else still warns.
    """
    return getattr(model, method)(X)


def safe_positive_proba(model, X):
    """Probability of the positive class, or None when it cannot be computed.

    A model with predict_proba but no classes_ already degrades to
    unknown; a model whose predict_proba itself raises (unfitted
    estimator, mismatched features) used to lose the whole prediction
    to the error redirect even though predict() still works. The
    probability is decorative — render the prediction without it.
    """
    if not hasattr(model, "predict_proba"):
        return None
    classes = getattr(model, "classes_", None)
    if classes is None:
        return None
    try:
        proba_row = _call_model_quietly(model, "predict_proba", X)[0]
        # The row conversion itself can fail too: a model returning a
        # 1-D array makes [0] a scalar, and positive_class_proba then
        # raises TypeError on len() — the same lost-prediction failure
        # as a raising predict_proba, so it belongs inside this try.
        return positive_class_proba(proba_row, classes)
    except Exception:
        return None


def interpret_prediction(prediction) -> bool:
    """Interpret a raw model prediction as a boolean.

    bool("False") is True, so a model retrained with string labels
    would render every "Not Legendary" prediction as Legendary. The
    same applies to non-1 numeric labels: bool(2), bool(-1) and
    bool(nan) are all True, so a model with classes [1, 2] rendered
    every prediction Legendary while positive_class_proba treated
    only 1 as the positive class. Share _is_positive_label so the
    label and its probability can never disagree.
    """
    return _is_positive_label(prediction)


def first_prediction(model, X):
    """First prediction from model.predict, tolerating scalar returns.

    sklearn predict() normally returns a 1-element array, but a
    retrained or custom model can return a 0-d array or a bare scalar,
    and [0] on those raises IndexError/TypeError and loses the
    prediction to the generic error page even though the model
    answered. An empty result (or None) is still an error: there is
    no prediction to render.
    """
    result = np.asarray(_call_model_quietly(model, "predict", X)).ravel()
    if result.size == 0:
        raise ValueError("Model returned no prediction.")
    value = result[0]
    if value is None:
        raise ValueError("Model returned no prediction.")
    return value


# Without these, a missing page, a wrong-method request, an oversized
# form or a server error showed Flask's bare default pages with no way
# back to the predictor.
_ERROR_MESSAGES = {
    404: ("Page not found", "That page does not exist on this app."),
    405: ("Method not allowed", "This page only accepts form submissions — use the predictor form instead."),
    413: ("Form too large", "The submitted form was larger than the 16 KB limit."),
    500: ("Something went wrong", "An unexpected error occurred. Please try again."),
}


@app.errorhandler(404)
@app.errorhandler(405)
@app.errorhandler(413)
@app.errorhandler(500)
def handle_error(error):
    """Render the app's own error page instead of Flask's bare default."""
    title, message = _ERROR_MESSAGES.get(
        error.code, ("Something went wrong", "An unexpected error occurred.")
    )
    # A 405 must carry an Allow header listing the methods the URL does
    # accept (RFC 9110 §15.5.6); Flask's default error response sets it,
    # but returning a bare (body, status) tuple here dropped it, so
    # clients and crawlers could not tell /predict wants POST.
    headers = {}
    valid_methods = getattr(error, "valid_methods", None)
    if valid_methods:
        headers["Allow"] = ", ".join(valid_methods)
    return (
        render_template(
            "error.html", code=error.code, title=title, message=message
        ),
        error.code,
        headers,
    )


@app.after_request
def _add_security_headers(response):
    """Hardening headers on every response, including error pages.

    nosniff stops a crafted response being MIME-sniffed, DENY stops
    the predictor being framed for clickjacking, and the CSP keeps
    scripts, styles and fonts to the app itself plus the jsDelivr CDN
    the pages already load Bootstrap, Bootstrap Icons and Chart.js
    from (base.html, dashboard.html). The dashboard's inline script
    that hands the chart its data needs 'unsafe-inline' for
    script-src; there are no inline styles, so style-src stays tight.
    form-action and frame-ancestors do not fall back to default-src,
    so they are named explicitly: without them an injected form could
    post to another origin and framing relied only on the legacy
    X-Frame-Options header. The only form posts to /predict itself.
    Referrer-Policy keeps the page URL out of requests to the CDN,
    and Permissions-Policy switches off device APIs (camera, mic,
    geolocation) this app never uses.
    """
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = (
        "camera=(), microphone=(), geolocation=()"
    )
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self' https://cdn.jsdelivr.net 'unsafe-inline'; "
        "style-src 'self' https://cdn.jsdelivr.net; "
        "font-src 'self' https://cdn.jsdelivr.net; "
        "img-src 'self'; object-src 'none'; base-uri 'self'; "
        "form-action 'self'; frame-ancestors 'none'"
    )
    return response


@app.route("/health", methods=["GET"])
def health():
    """Liveness probe for PaaS/container hosts: always 200 while the
    app is up. The model field is informational — a missing pickle
    still serves the friendly error page, so it must not fail the
    probe. get_model() triggers the lazy load, so a first probe after
    a deploy also warms the model for the first prediction."""
    model = get_model()
    return jsonify({"status": "ok", "model": "loaded" if model is not None else "unavailable"}), 200


@app.route("/", methods=["GET"])
def index():
    model = get_model()
    if model is None:
        return model_unavailable()
    return render_template(
        "index.html",
        features=get_features(),
        type_features=TYPE_FEATURES,
        color_features=COLOR_FEATURES,
        model_name=type(model).__name__
    )


@app.route("/predict", methods=["POST"])
def predict():
    # Enforce the form-size cap before the model check: Flask only
    # raises 413 when the form is parsed, and the route below returns
    # the 503 model page first — so with a missing or corrupt pickle
    # an oversized form answered 503 instead of 413. The cap is about
    # the request, not the model, so check the declared length up
    # front; a missing Content-Length (e.g. chunked upload) still
    # hits Flask's own check when the form is read.
    limit = app.config.get("MAX_CONTENT_LENGTH")
    if (
        limit is not None
        and request.content_length is not None
        and request.content_length > limit
    ):
        abort(413)
    # Parse the form before the model check: an oversized chunked
    # upload (no Content-Length, so the check above is skipped) used
    # to reach the 503 model page instead of 413 when the pickle was
    # missing. Parsing here lets the size check below run first,
    # whatever the model state; a normal form parses exactly as
    # before, and build_feature_vector below reuses it.
    form = request.form
    # request.form only consumes the body for form mimetypes, so the
    # probe below used to fire on any non-empty chunked body with a
    # non-form Content-Type (e.g. a curl user posting JSON): the stream
    # was untouched, read(1) returned a byte, and a small body got a
    # misleading "Form too large" 413. Gate the probe to form bodies,
    # where it is load-bearing (Werkzeug truncates those at the cap
    # instead of raising).
    if (
        request.content_length is None
        and getattr(request, "mimetype", "") in ("application/x-www-form-urlencoded", "multipart/form-data")
        and request.stream.read(1)
    ):
        # A chunked body is parsed by Werkzeug with a single bounded
        # read, so an oversized one is silently truncated to the cap
        # instead of raising 413 — the prediction would run on partial
        # data. request.stream is the same limited stream the parser
        # used, so one more read raises 413 exactly when the body
        # reached the cap (and returns b"" when the body ended inside
        # it). The abort() is a fallback for a stream that returns the
        # extra byte instead of raising. Only probed for
        # unknown-length bodies: declared lengths are covered by the
        # check above.
        abort(413)
    model = get_model()
    if model is None:
        return model_unavailable()
    try:
        X, x_dict = build_feature_vector(form, get_features())
    except ValueError as e:
        # ValueErrors from build_feature_vector are already user-friendly
        # (e.g. missing model features), so show them as-is.
        flash(f"Prediction error: {e}")
        return redirect(url_for("index"))
    try:
        proba = safe_positive_proba(model, X)

        # Interpret the raw label explicitly: bool("False") is True,
        # so a model retrained with string labels would otherwise
        # render every "Not Legendary" prediction as Legendary.
        # first_prediction also tolerates a scalar/0-d predict return.
        pred = interpret_prediction(first_prediction(model, X))
    except Exception:
        # A failure inside the model itself (e.g. a retrained pickle
        # whose predict raises ValueError over a feature-count
        # mismatch) must not flash the raw sklearn message: it leaks
        # server internals and means nothing to the user. The build
        # step above is the only place a ValueError is user-friendly.
        flash("Prediction failed — please try again.")
        return redirect(url_for("index"))

    return render_template(
        "result.html",
        pred=pred,
        proba=proba,
        input_data=display_inputs(x_dict)
    )


@app.route("/dashboard", methods=["GET"])
def dashboard():
    model = get_model()
    if model is None:
        return model_unavailable()
    labels, values = top_feature_importances(model, get_features())

    return render_template(
        "dashboard.html",
        top_labels=labels,
        top_values=values,
        model_name=type(model).__name__
    )


def top_feature_importances(model, features, limit=12):
    """Top *limit* (feature, importance) pairs, most important first.

    Returns ([], []) when the model has no usable importances, so the
    dashboard shows its "not available" warning. A retrained estimator
    can expose feature_importances_ as a scalar (or another unexpected
    shape): len() on it used to raise TypeError inside the route and
    crash /dashboard with a 500. Non-finite importances (NaN/inf from
    a degenerate model) are dropped: they sort unpredictably and render
    as "nan" on the chart, while a finite-only list still ranks the
    real features.
    """
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return [], []
    try:
        if len(features) != len(importances):
            return [], []
        pairs = []
        for name, importance in zip(features, importances):
            try:
                value = float(importance)
            except (TypeError, ValueError):
                continue
            # Importances are shares, so a negative value (from a
            # degenerate/hand-rolled model) is as unusable as a
            # non-finite one: it rendered as a negative bar on the
            # dashboard chart instead of being dropped.
            if math.isfinite(value) and value >= 0:
                pairs.append((name, value))
    except TypeError:
        # feature_importances_ is a scalar or otherwise unsized: there
        # is no per-feature list to rank, so report "not available".
        return [], []
    pairs.sort(key=lambda x: x[1], reverse=True)
    # A negative limit sliced from the end (pairs[:-1] dropped the
    # least important feature instead of showing none), and a
    # non-integer limit crashed the slice; neither is a usable
    # "top N", so show nothing like the other unusable cases.
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        return [], []
    top = pairs[:limit]
    return [p[0] for p in top], [float(p[1]) for p in top]


if __name__ == "__main__":
    # Debug mode only when explicitly enabled; the reloader and debugger
    # must never run in production because they expose the Werkzeug console.
    # Host/port are overridable so container and PaaS hosts that assign $PORT
    # (Render, Railway, ...) can start the app.
    app.run(
        # A blank FLASK_HOST (a blank line in a PaaS/container env
        # template) must fall back like an unset one: Werkzeug binds
        # host="" to 0.0.0.0, silently exposing the dev server on
        # every interface instead of localhost, and a whitespace-only
        # value crashes startup with a name-resolution error. Strip
        # padding from a real value for the same reason.
        host=os.environ.get("FLASK_HOST", "").strip() or "127.0.0.1",
        # A malformed PORT (e.g. "abc") used to crash the app at startup;
        # fall back to 5000 instead. _valid_port also rejects out-of-range
        # values (0, negative, >65535) that would crash app.run.
        port=_valid_port(_env_int("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG", "0") == "1",
    )
