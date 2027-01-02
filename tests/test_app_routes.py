"""Route tests for the Pokémon app's error pages and body-size limit.

test_feature_vector.py stubs Flask entirely, so the error handlers and
the MAX_CONTENT_LENGTH cap had zero coverage. These tests use the real
Flask test client; the model is never loaded (the 404/413 paths and
the stubbed 500 path do not touch it). The /dashboard tests stub the
model so the page renders for real without the pickle.
"""

import io
import os
import pickle
import runpy
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# test_feature_vector.py installs a minimal flask stub in sys.modules
# when it runs first in the suite; the route tests need the real Flask,
# so drop the stub (a stub module has no __file__) and any app module
# imported against it.
_dropped_stub = False
for _name in ("flask",):
    _mod = sys.modules.get(_name)
    if _mod is not None and getattr(_mod, "__file__", None) is None:
        del sys.modules[_name]
        _dropped_stub = True
if _dropped_stub:
    sys.modules.pop("app", None)

import app  # noqa: E402


def _ensure_real_flask():
    """Restore the real Flask package in sys.modules.

    test_feature_vector.py swaps in a minimal stub at collection time;
    the real app's test_client() lazily imports flask.testing, which
    fails against the stub. The feature-vector tests only use names
    bound into the stub-imported app module, so restoring the real
    package here does not disturb them.
    """
    import importlib

    mod = sys.modules.get("flask")
    if mod is not None and getattr(mod, "__file__", None) is None:
        del sys.modules["flask"]
        importlib.import_module("flask")


@pytest.fixture
def client():
    _ensure_real_flask()
    app.app.testing = False
    return app.app.test_client()


def test_missing_page_renders_error_page(client):
    response = client.get("/no-such-page")

    assert response.status_code == 404
    assert b"404" in response.data
    assert b"Page not found" in response.data
    assert b"Back to the predictor" in response.data


def test_get_predict_returns_branded_405_page(client):
    # /predict only accepts POST: a direct GET (typed URL, crawler)
    # used to show Flask's bare 405 page instead of the app's own
    # error page with a way back to the predictor.
    response = client.get("/predict")

    assert response.status_code == 405
    assert b"405" in response.data
    assert b"Method not allowed" in response.data
    assert b"Back to the predictor" in response.data
    # A 405 must say which methods are allowed (Allow header); the
    # branded handler used to drop Flask's, so nothing told clients
    # /predict wants POST. The index route is GET-only the same way.
    assert "POST" in response.headers["Allow"]
    index_response = client.post("/")
    assert index_response.status_code == 405
    assert "GET" in index_response.headers["Allow"]


def test_flash_error_is_announced_as_an_alert(client):
    # A failed prediction redirects back to the form with only the
    # flash box changed; without role="alert" a screen reader user
    # heard the same page again and never learned it failed.
    with client.session_transaction() as session:
        session["_flashes"] = [("message", "Prediction failed — please try again.")]

    response = client.get("/")

    assert response.status_code == 200
    assert b'class="alert alert-danger" role="alert"' in response.data
    assert "Prediction failed".encode() in response.data


def test_pages_offer_a_skip_link_to_the_main_content(client):
    # Without a skip link, keyboard and screen-reader users tab through
    # the whole navbar on every page before reaching the content. The
    # link must come before the nav and point at a focusable <main>.
    response = client.get("/no-such-page")

    assert response.status_code == 404
    skip = b'<a class="visually-hidden-focusable" href="#main-content">'
    assert skip in response.data
    assert b"Skip to main content" in response.data
    assert b'<main id="main-content" tabindex="-1"' in response.data
    assert response.data.index(skip) < response.data.index(b"<nav")


def test_navbar_marks_the_current_page(client):
    # Both navbar links rendered identically on every page, so screen
    # readers (and sighted users) got no indication of which page they
    # were on. Exactly one link carries aria-current="page" (and
    # Bootstrap's .active), matching the page being served; the 404
    # page is neither, so it marks none.
    for path, current, other in [
        ("/", b"Predict", b"Dashboard"),
        ("/dashboard", b"Dashboard", b"Predict"),
    ]:
        response = client.get(path)
        assert response.status_code == 200
        assert response.data.count(b'aria-current="page"') == 1
        assert b'class="nav-link active"' in response.data
        current_at = response.data.index(b'aria-current="page"')
        assert response.data.index(current, current_at) < response.data.index(
            b"</a>", current_at
        )
        assert other not in response.data[current_at:response.data.index(b"</a>", current_at)]

    response = client.get("/no-such-page")
    assert response.status_code == 404
    assert b'aria-current="page"' not in response.data


def test_oversized_form_returns_413_page(client):
    # MAX_CONTENT_LENGTH is 16 KB: a 20 KB form must hit the 413
    # handler, not the bare Flask default page.
    assert app.app.config["MAX_CONTENT_LENGTH"] == 16 * 1024
    response = client.post("/predict", data={"Total": "9" * 20_000})

    assert response.status_code == 413
    assert b"413" in response.data
    assert b"Form too large" in response.data


def test_oversized_form_returns_413_even_when_model_unavailable(client, monkeypatch):
    # The size cap is about the request, not the model: with a missing
    # or corrupt pickle the route used to answer 503 (the model page)
    # for an oversized form, because get_model() ran before the form
    # was ever parsed and Flask's lazy 413 never fired.
    monkeypatch.setattr(app, "get_model", lambda: None)

    response = client.post("/predict", data={"Total": "9" * 20_000})

    assert response.status_code == 413
    assert b"413" in response.data
    assert b"Form too large" in response.data


def _chunked_predict_environ(body):
    """WSGI environ for a chunked POST: a body with no Content-Length.

    The Flask test client always sends a Content-Length, so it cannot
    build one. wsgi.input_terminated is what conforming servers
    (gunicorn, the Werkzeug dev server) set for a de-chunked body;
    without it Werkzeug returns an empty stream instead of enforcing
    the cap, so a test without it would prove nothing.
    """
    return {
        "REQUEST_METHOD": "POST",
        "PATH_INFO": "/predict",
        "SCRIPT_NAME": "",
        "SERVER_NAME": "localhost",
        "SERVER_PORT": "5000",
        "SERVER_PROTOCOL": "HTTP/1.1",
        "wsgi.version": (1, 0),
        "wsgi.url_scheme": "http",
        "wsgi.input": io.BytesIO(body),
        "wsgi.errors": io.StringIO(),
        "wsgi.multithread": False,
        "wsgi.multiprocess": False,
        "wsgi.run_once": False,
        "wsgi.input_terminated": True,
        "CONTENT_TYPE": "application/x-www-form-urlencoded",
    }


def _wsgi_status_and_body(environ):
    status = {}

    def start_response(status_line, _headers, exc_info=None):
        status["code"] = int(status_line.split()[0])

    return status, b"".join(app.app.wsgi_app(environ, start_response))


def test_chunked_oversized_form_returns_413_even_when_model_unavailable(
    client, monkeypatch
):
    # Same cap, chunked upload: with no Content-Length the route's
    # declared-length check is skipped, so the form must be parsed
    # before the model check for Flask's own 413 to fire — otherwise
    # this answered 503 (the model page) for a 24 KB chunked form
    # while the pickle was missing (verified live against the dev
    # server with the pickle moved aside).
    monkeypatch.setattr(app, "get_model", lambda: None)

    status, data = _wsgi_status_and_body(
        _chunked_predict_environ(b"Total=1&" * 3000)  # ~24 KB, over 16 KB
    )

    assert status["code"] == 413
    assert b"413" in data
    assert b"Form too large" in data


def test_chunked_small_form_still_reaches_model_error_page(client, monkeypatch):
    # Control for the chunked test above: a small chunked form parses
    # fine, so with a missing model the route still answers the 503
    # model page — the parse-before-model-check change must not turn
    # every chunked submission into a 413.
    monkeypatch.setattr(app, "get_model", lambda: None)
    monkeypatch.setattr(
        app, "_model_error", "Model file not found: pokemon_model.pickle."
    )

    status, data = _wsgi_status_and_body(
        _chunked_predict_environ(b"Total=100&HP=60")
    )

    assert status["code"] == 503
    assert b"Prediction model unavailable" in data


def test_chunked_small_json_body_is_not_a_413(client, monkeypatch):
    # request.form only consumes form bodies, so the chunked probe
    # used to fire on any non-empty chunked body: a small chunked JSON
    # POST got a misleading "Form too large" 413. With the model
    # missing it must reach the 503 model page like a small chunked
    # form does.
    monkeypatch.setattr(app, "get_model", lambda: None)
    monkeypatch.setattr(
        app, "_model_error", "Model file not found: pokemon_model.pickle."
    )

    environ = _chunked_predict_environ(b'{"Total": 100}')
    environ["CONTENT_TYPE"] = "application/json"
    status, data = _wsgi_status_and_body(environ)

    assert status["code"] == 503
    assert b"Prediction model unavailable" in data


def test_health_returns_ok(client):
    # Liveness probe: always 200 while the app is up. The model field
    # is not asserted — the probe must pass whether or not the pickle
    # loads.
    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_responses_carry_security_headers(client):
    # The predictor page is framed and sniffed like any other page:
    # nosniff stops MIME-sniffing, DENY stops clickjacking, and the
    # CSP keeps scripts, styles and fonts to the app and the jsDelivr
    # CDN the templates already load Bootstrap, icons and Chart.js
    # from. The dashboard's inline chart-data script needs
    # 'unsafe-inline' for script-src; there are no inline styles.
    response = client.get("/health")

    assert response.status_code == 200
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    # No page URL leaks to the CDN, and device APIs the app never
    # uses stay switched off.
    assert response.headers["Referrer-Policy"] == "no-referrer"
    assert response.headers["Permissions-Policy"] == (
        "camera=(), microphone=(), geolocation=()"
    )
    assert response.headers["Content-Security-Policy"] == (
        "default-src 'self'; "
        "script-src 'self' https://cdn.jsdelivr.net 'unsafe-inline'; "
        "style-src 'self' https://cdn.jsdelivr.net; "
        "font-src 'self' https://cdn.jsdelivr.net; "
        "img-src 'self'; object-src 'none'; base-uri 'self'; "
        # form-action/frame-ancestors do not fall back to
        # default-src: without them an injected form could post
        # elsewhere and framing relied only on X-Frame-Options.
        "form-action 'self'; frame-ancestors 'none'"
    )


def test_error_page_carries_security_headers(client):
    # after_request must run on error pages too, not just the routes.
    response = client.get("/no-such-page")

    assert response.status_code == 404
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "Content-Security-Policy" in response.headers


def test_flash_session_cookie_is_samesite_lax(client, monkeypatch):
    # The session cookie only carries flash messages, but without
    # SameSite it rode along on cross-site POSTs to /predict. A model
    # missing required features makes /predict flash + redirect, which
    # sets the cookie on the response.
    class _MissingFeatures:
        feature_names_in_ = ["HP"]

        def predict(self, X):  # pragma: no cover - never reached
            raise AssertionError

    monkeypatch.setattr(app, "get_model", lambda: _MissingFeatures())

    response = client.post("/predict", data={})

    assert response.status_code == 302
    assert "SameSite=Lax" in response.headers["Set-Cookie"]


class _StubModel:
    """Stand-in for the trained model: feature names + importances only."""

    feature_names_in_ = ["Total", "HP", "Attack"]
    feature_importances_ = [0.5, 0.3, 0.2]


def test_dashboard_renders_chart_with_stub_model(client, monkeypatch):
    # /dashboard had no real-Flask coverage: the helper tests call the
    # view against a render stub, so a typo in dashboard.html (or a
    # missing template variable) would ship silently. Render it for
    # real with a stub model and check the chart lands on the page.
    monkeypatch.setattr(app, "get_model", lambda: _StubModel())

    response = client.get("/dashboard")

    assert response.status_code == 200
    assert b"importanceChart" in response.data
    assert b"window.__IMPORTANCE__" in response.data
    assert b"Total" in response.data
    # A bare canvas is invisible to screen readers: it needs an image
    # role and a label naming the most important feature.
    assert b'role="img"' in response.data
    assert b"Most important: Total (0.5)" in response.data
    # The canvas label names only the top feature; a visually hidden
    # table must carry every value for screen-reader users.
    assert b'<table class="visually-hidden">' in response.data
    for label, value in [(b"Total", b"0.5"), (b"HP", b"0.3"), (b"Attack", b"0.2")]:
        assert b'<th scope="row">' + label + b"</th><td>" + value + b"</td>" in response.data


def test_dashboard_shows_warning_without_importances(client, monkeypatch):
    # A model with no feature_importances_ must show the dashboard's
    # "not available" warning, not an empty chart card.
    class _NoImportances:
        feature_names_in_ = ["Total", "HP"]

    monkeypatch.setattr(app, "get_model", lambda: _NoImportances())

    response = client.get("/dashboard")

    assert response.status_code == 200
    assert b"Feature importance not available" in response.data
    assert b"importanceChart" not in response.data


def test_index_renders_predictor_form_with_real_model(client):
    # index.html had no real-Flask coverage: the predict tests call
    # the view against a render stub, so a typo in the form template
    # (or a missing variable like model_name) would ship silently.
    # The real pickle loads here, so the form renders for real.
    response = client.get("/")

    assert response.status_code == 200
    assert b"Legendary Prediction" in response.data
    # Heading outline starts at h1 (dashboard/error pages already did;
    # the predictor page used to start at h2).
    assert b'<h1 class="h4 fw-bold mb-2">' in response.data
    assert b"Generation" in response.data
    assert b"RandomForestClassifier" in response.data
    # The mobile nav toggle is icon-only: without an accessible name
    # and state a screen reader announced just "button". Bootstrap
    # keeps aria-expanded updated once it is present.
    assert b'aria-label="Toggle navigation"' in response.data
    assert b'aria-controls="nav"' in response.data
    assert b'aria-expanded="false"' in response.data
    # The type checkboxes are a named group (fieldset/legend), not a
    # bare <label> with no for= that named nothing for screen readers.
    assert b'<fieldset aria-describedby="types-hint">' in response.data
    assert b"Types (pick up to two)</legend>" in response.data
    assert b'id="types-hint"' in response.data


def test_auto_total_clamps_stats_to_the_server_range():
    # The server clamps each base stat to 0..255 but honours an
    # explicitly sent Total, so the auto-fill must clamp too: typing
    # HP 999 used to send a Total that disagreed with the clamped
    # stats the model predicts on. Run app.js under Node with a stub
    # DOM and check the filled value.
    import shutil

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not available")
    script = """
const fs = require("fs");
const elements = {};
function makeEl(id, value) {
  return elements[id] = {
    // defaultValue mirrors a real input's value attribute: app.js
    // tells a stale page-default Total from a restored manual one.
    id, value, defaultValue: value, listeners: {},
    addEventListener(name, fn) { this.listeners[name] = fn; },
  };
}
makeEl("Total", "390");
makeEl("HP", "999"); makeEl("Attack", "-50"); makeEl("Defense", "60");
makeEl("Sp_Atk", "70"); makeEl("Sp_Def", "60"); makeEl("Speed", "70");
global.document = {
  readyState: "complete",
  getElementById: (id) => elements[id] || null,
  querySelectorAll: () => [],
  addEventListener: () => {},
};
global.window = {};
eval(fs.readFileSync(process.argv[1], "utf8"));
// Initial sync already ran: 255 + 0 + 60 + 70 + 60 + 70.
if (elements.Total.value !== 515) {
  console.error("Total=" + elements.Total.value);
  process.exit(1);
}
"""
    app_js = Path(__file__).resolve().parents[1] / "static" / "js" / "app.js"
    result = subprocess.run(
        [node, "-e", script, str(app_js)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_predict_renders_result_with_real_model(client):
    # The predict happy path was only ever exercised against a render
    # stub, so result.html itself (the probability line, the inputs
    # table) was never rendered for real. Post the form's own defaults
    # and check the page that comes back.
    response = client.post(
        "/predict",
        data={
            "Generation": "1",
            "Catch_Rate": "45",
            "Total": "390",
            "HP": "60",
            "Attack": "70",
            "Defense": "60",
            "Sp_Atk": "70",
            "Sp_Def": "60",
            "Speed": "70",
            "Height_m": "1.0",
            "Weight_kg": "10",
            "Pr_Male": "0.5",
            "Body_Style_new": "1",
            "hasGender": "on",
        },
    )

    assert response.status_code == 200
    assert b"Prediction Result" in response.data
    assert b'<h1 class="h4 fw-bold mb-3">' in response.data
    assert b'<h2 class="h5 fw-bold mb-3">' in response.data
    assert b"Probability (Legendary)" in response.data
    assert b"Total" in response.data


def test_predict_with_real_model_emits_no_feature_names_warning(tmp_path):
    # build_feature_vector returns a bare ndarray, so sklearn warned
    # on every prediction ("X does not have valid feature names..."),
    # polluting the server logs. app.py installs an import-time filter
    # for just that message — but an in-process assertion cannot
    # observe it: pytest's own warning capture installs
    # simplefilter("always") ahead of the app's ignore filter, so the
    # warning is recorded here no matter what the app does (the
    # previous version of this test failed for exactly that reason).
    # Verify the real behaviour in a subprocess, where plain Python's
    # default filters let the app's ignore filter govern — the same
    # pattern as test_app_imports_when_numpy_core_alias_fails below.
    probe = tmp_path / "probe_no_warning.py"
    probe.write_text(
        "import warnings\n"
        "\n"
        "import app\n"
        "\n"
        "client = app.app.test_client()\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    response = client.post(\n"
        "        '/predict',\n"
        "        data={\n"
        "            'Generation': '1',\n"
        "            'Catch_Rate': '45',\n"
        "            'Total': '390',\n"
        "            'HP': '60',\n"
        "            'Attack': '70',\n"
        "            'Defense': '60',\n"
        "            'Sp_Atk': '70',\n"
        "            'Sp_Def': '60',\n"
        "            'Speed': '70',\n"
        "            'Height_m': '1.0',\n"
        "            'Weight_kg': '10',\n"
        "            'Pr_Male': '0.5',\n"
        "            'Body_Style_new': '1',\n"
        "            'hasGender': 'on',\n"
        "        },\n"
        "    )\n"
        "assert response.status_code == 200\n"
        "names_warnings = [\n"
        "    w for w in caught if 'valid feature names' in str(w.message)\n"
        "]\n"
        "print(\n"
        "    'NO_FEATURE_NAMES_WARNING'\n"
        "    if not names_warnings\n"
        "    else 'WARNING_EMITTED'\n"
        ")\n"
    )
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    result = subprocess.run(
        [sys.executable, str(probe)],
        env=env,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert "NO_FEATURE_NAMES_WARNING" in result.stdout


def test_index_and_dashboard_render_model_error_page_when_model_unavailable(
    client, monkeypatch
):
    # With a missing or corrupt pickle both pages answer 503 with the
    # branded model_error.html; that page had no real-Flask coverage,
    # so a typo in it (or a renamed template variable) would ship
    # silently. The error text is set explicitly: monkeypatching
    # get_model alone leaves _model_error at whatever a previous
    # load left behind.
    monkeypatch.setattr(app, "get_model", lambda: None)
    monkeypatch.setattr(
        app,
        "_model_error",
        "Model file not found: pokemon_model.pickle. Train the model "
        "with Pokemon.ipynb and place pokemon_model.pickle next to app.py.",
    )

    index_response = client.get("/")
    assert index_response.status_code == 503
    assert b"Prediction model unavailable" in index_response.data
    assert b"Model file not found" in index_response.data
    assert b"Try again" in index_response.data

    dashboard_response = client.get("/dashboard")
    assert dashboard_response.status_code == 503
    assert b"Prediction model unavailable" in dashboard_response.data


def test_model_error_page_never_renders_none_when_error_cleared(
    client, monkeypatch
):
    # _model_error is shared state: under the threaded server a
    # concurrent request's retry clears it (get_model resets it
    # before reloading) while another request is between get_model()
    # returning None and rendering the 503 page, so the page showed
    # the literal text "None" instead of an explanation. Simulate
    # that interleaving by leaving _model_error cleared.
    monkeypatch.setattr(app, "get_model", lambda: None)
    monkeypatch.setattr(app, "_model_error", None)

    response = client.get("/")

    assert response.status_code == 503
    assert b"Prediction model unavailable" in response.data
    assert b"The model file could not be loaded" in response.data
    assert b">None<" not in response.data


def test_server_error_renders_error_page(client, monkeypatch):
    def _boom():
        raise RuntimeError("boom")

    monkeypatch.setitem(app.app.view_functions, "index", _boom)

    response = client.get("/")

    assert response.status_code == 500
    assert b"500" in response.data
    assert b"Something went wrong" in response.data


def test_predict_renders_model_error_page_when_model_unavailable(
    client, monkeypatch
):
    # / and /dashboard already render the branded 503 page without a
    # model, but /predict had no route-level coverage: with a missing
    # or corrupt pickle a prediction must answer 503 there too.
    monkeypatch.setattr(app, "get_model", lambda: None)
    monkeypatch.setattr(
        app, "_model_error", "Model file not found: pokemon_model.pickle."
    )

    response = client.post("/predict", data={"Total": "390"})

    assert response.status_code == 503
    assert b"Prediction model unavailable" in response.data
    assert b"Model file not found" in response.data


def test_index_renders_model_error_for_corrupt_pickle(
    client, monkeypatch, tmp_path
):
    # A pickle that cannot be unpickled must surface the branded 503
    # page with the load error, not a 500: get_model() catches the
    # failure and records it in _model_error for the error page.
    bad_pickle = tmp_path / "pokemon_model.pickle"
    bad_pickle.write_bytes(b"this is not a pickle")
    monkeypatch.setattr(app, "MODEL_PATH", str(bad_pickle))
    monkeypatch.setattr(app, "_model", None)
    monkeypatch.setattr(app, "_model_error", None)

    response = client.get("/")

    assert response.status_code == 503
    assert b"Prediction model unavailable" in response.data
    assert b"Could not load the model" in response.data


def test_index_renders_model_error_for_empty_pickle(
    client, monkeypatch, tmp_path
):
    # A pickle that unpickles to None contains no model: get_model()
    # used to report success (no _model_error) and the 503 page
    # rendered the literal text "None" in the error alert instead of
    # an explanation.
    empty_pickle = tmp_path / "pokemon_model.pickle"
    empty_pickle.write_bytes(pickle.dumps(None))
    monkeypatch.setattr(app, "MODEL_PATH", str(empty_pickle))
    monkeypatch.setattr(app, "_model", None)
    monkeypatch.setattr(app, "_model_error", None)

    response = client.get("/")

    assert response.status_code == 503
    assert b"Prediction model unavailable" in response.data
    assert b"contains no model" in response.data


def test_index_renders_model_error_for_non_model_pickle(
    client, monkeypatch, tmp_path
):
    # A pickle of the wrong object (here a dict saved by mistake)
    # unpickles fine, so get_model() used to cache it as the model:
    # /health reported "loaded", the form rendered, and every
    # prediction then failed with the generic flash. It must surface
    # the same 503 explanation as the empty-pickle case, and must not
    # be cached, so replacing the file recovers without a restart.
    wrong_pickle = tmp_path / "pokemon_model.pickle"
    wrong_pickle.write_bytes(pickle.dumps({"not": "a model"}))
    monkeypatch.setattr(app, "MODEL_PATH", str(wrong_pickle))
    monkeypatch.setattr(app, "_model", None)
    monkeypatch.setattr(app, "_model_error", None)

    response = client.get("/")

    assert response.status_code == 503
    assert b"Prediction model unavailable" in response.data
    assert b"contains no model" in response.data
    assert app._model is None


def test_index_renders_model_error_for_missing_pickle(
    client, monkeypatch, tmp_path
):
    # The FileNotFoundError branch of get_model(): a fresh clone has
    # no pickle yet, so the first visit must explain that instead of
    # failing to start.
    monkeypatch.setattr(app, "MODEL_PATH", str(tmp_path / "no-such-model.pickle"))
    monkeypatch.setattr(app, "_model", None)
    monkeypatch.setattr(app, "_model_error", None)

    response = client.get("/")

    assert response.status_code == 503
    assert b"Prediction model unavailable" in response.data
    assert b"Model file not found" in response.data


def test_get_model_loads_pickle_once_under_concurrent_first_calls(monkeypatch):
    # The lazy load is guarded by a lock with a second _model check
    # inside it: eight threads racing the first request must still
    # unpickle the model exactly once and all get the same object.
    # Without the inner check every thread would load (and overwrite)
    # the model once it got the lock.
    # A real model object: get_model() now rejects pickles without a
    # callable predict(), so a bare object() would not be cached.
    stub_model = types.SimpleNamespace(predict=lambda X: [True])
    calls = {"n": 0}
    count_lock = threading.Lock()

    def counting_load(*args, **kwargs):
        with count_lock:
            calls["n"] += 1
        # Widen the race window so the other threads are waiting on
        # the lock when the first load finishes.
        time.sleep(0.01)
        return stub_model

    monkeypatch.setattr(app, "_model", None)
    monkeypatch.setattr(app, "_model_error", None)
    monkeypatch.setattr(pickle, "load", counting_load)

    results = []
    threads = [
        threading.Thread(target=lambda: results.append(app.get_model()))
        for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert calls["n"] == 1
    assert results == [stub_model] * 8


def test_main_block_starts_server_with_validated_env(monkeypatch):
    # The `if __name__ == "__main__"` block was the only untested code
    # left in app.py: a malformed PORT must fall back to 5000 and
    # FLASK_DEBUG must stay off unless explicitly "1", so a typo in
    # the deploy config cannot crash startup or leak the debugger.
    import flask

    captured = {}

    def fake_run(self, *args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(flask.Flask, "run", fake_run)
    monkeypatch.setenv("PORT", "abc")
    monkeypatch.setenv("FLASK_HOST", "127.0.0.1")
    monkeypatch.delenv("FLASK_DEBUG", raising=False)

    runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "app.py"), run_name="__main__"
    )

    assert captured == {"host": "127.0.0.1", "port": 5000, "debug": False}


def test_main_block_honours_valid_host_port_and_debug(monkeypatch):
    # The other side of the startup config: valid env values must
    # reach app.run untouched, including an out-of-range PORT falling
    # back to 5000 instead of crashing app.run.
    import flask

    captured = {}

    def fake_run(self, *args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(flask.Flask, "run", fake_run)
    monkeypatch.setenv("PORT", "70000")
    monkeypatch.setenv("FLASK_HOST", "0.0.0.0")
    monkeypatch.setenv("FLASK_DEBUG", "1")

    runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "app.py"), run_name="__main__"
    )

    assert captured == {"host": "0.0.0.0", "port": 5000, "debug": True}


def test_app_imports_when_numpy_core_alias_fails(tmp_path):
    # The numpy._core alias block at the top of app.py is the only
    # untested code left: a NumPy layout change (numpy 2 moved
    # ``numpy.core`` to ``numpy._core``) can make ``_np.core`` raise,
    # and the except-pass must let the app import anyway instead of
    # failing startup. Exercised in a subprocess because the alias
    # only runs at import time, with a stub numpy whose ``core``
    # attribute is missing.
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    (stub_dir / "numpy.py").write_text(
        "def __getattr__(name):\n"
        "    raise AttributeError(f\"module 'numpy' has no attribute {name!r}\")\n"
    )
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(stub_dir), str(repo_root)])
    code = (
        "import app, sys; "
        "print('ALIAS_SKIPPED' if 'numpy._core' not in sys.modules "
        "else 'ALIAS_APPLIED')"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert "ALIAS_SKIPPED" in result.stdout


def test_numpy_core_alias_not_installed_when_numpy_core_exists():
    # Regression test: on numpy 2, numpy._core ships natively, and
    # app.py used to overwrite sys.modules["numpy._core"] with the
    # deprecated numpy.core shim anyway — every numpy._core import then
    # recursed until unpickling the model died with "maximum recursion
    # depth exceeded", so the whole app answered 503 (the three
    # real-model tests above failed for exactly that reason). The alias
    # must only be installed when numpy._core is genuinely missing
    # (numpy 1.x), where this test skips.
    import numpy

    if not hasattr(numpy, "_core"):
        pytest.skip("numpy 1.x: the alias is expected here")
    assert sys.modules["numpy._core"].__name__ == "numpy._core"


def test_decorative_icons_are_hidden_from_screen_readers(client):
    # Bootstrap Icons render via a private-use-area glyph in ::before;
    # without aria-hidden some screen readers announce that glyph (or
    # an unnamed element) next to every heading, button and nav link.
    # The navbar/h1 icons were fixed earlier, but 15 others across the
    # templates still lacked it. Every icon is decorative — the text
    # beside it carries the meaning — so all of them must be hidden.
    import re

    for path in ("/", "/dashboard", "/no-such-page"):
        response = client.get(path)
        icons = re.findall(rb'<i class="bi [^>]*>', response.data)
        assert icons, path
        assert all(b'aria-hidden="true"' in icon for icon in icons), (
            path,
            icons,
        )


def test_empty_secret_key_env_falls_back_instead_of_breaking_flash(monkeypatch):
    # A blank SECRET_KEY in a PaaS/container env template used to reach
    # Flask as "": Flask treats that as no key at all, so every flash()
    # raised RuntimeError and a failed prediction answered 500 instead
    # of redirecting back to the form (and the default-key warning
    # never printed). Empty must fall back like unset.
    import flask

    monkeypatch.setenv("SECRET_KEY", "")
    globals_ = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "app.py"),
        run_name="app_empty_secret_key",
    )
    flask_app = globals_["app"]
    assert flask_app.secret_key == "change-this-secret-key"
    with flask_app.test_request_context("/"):
        flask.flash("Prediction failed — please try again.")
        assert flask.get_flashed_messages() == [
            "Prediction failed — please try again."
        ]


def test_form_hints_are_described_by_their_inputs(client):
    # The Total and Body_Style_new hints sat in bare .form-text divs:
    # sighted users read "auto-filled — edit to override" / "if
    # unknown, keep default", but nothing associated them with their
    # inputs, so screen readers tabbing to those fields never heard
    # them (the types hint was already wired up this way).
    response = client.get("/")
    assert response.status_code == 200
    assert b'aria-describedby="total-hint"' in response.data
    assert b'id="total-hint"' in response.data
    assert b'aria-describedby="body-style-hint"' in response.data
    assert b'id="body-style-hint"' in response.data


def test_main_block_blank_flask_host_falls_back_to_localhost(monkeypatch):
    # A blank FLASK_HOST (a blank line in a PaaS/container env
    # template) used to reach app.run as "": Werkzeug binds that to
    # 0.0.0.0, silently exposing the dev server on every interface
    # instead of localhost, and a whitespace-only value crashed
    # startup with a name-resolution error. Blank must fall back
    # like unset, and padding around a real value must be stripped.
    import flask

    captured = {}

    def fake_run(self, *args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(flask.Flask, "run", fake_run)
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.delenv("FLASK_DEBUG", raising=False)

    for value, expected in (
        ("", "127.0.0.1"),
        ("   ", "127.0.0.1"),
        (" 0.0.0.0 ", "0.0.0.0"),
    ):
        monkeypatch.setenv("FLASK_HOST", value)
        runpy.run_path(
            str(Path(__file__).resolve().parents[1] / "app.py"),
            run_name="__main__",
        )
        assert captured["host"] == expected, value


def test_third_type_rejection_is_announced(client):
    # app.js unchecks a third ticked type (the server keeps only
    # two), but the rejection was silent: a screen-reader user heard
    # the box flip back off with no reason. The form must carry an
    # aria-live status region and app.js must announce into it (and
    # clear it once a type is unchecked again). Run app.js under
    # Node with a stub DOM, like the auto-Total test above.
    import shutil

    response = client.get("/")
    assert response.status_code == 200
    assert b'id="types-status" aria-live="polite"' in response.data

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not available")
    script = """
const fs = require("fs");
const status = { textContent: "" };
const boxes = [0, 1, 2].map(() => ({
  checked: false, listeners: {},
  addEventListener(name, fn) { this.listeners[name] = fn; },
}));
global.document = {
  readyState: "complete",
  getElementById: (id) => (id === "types-status" ? status : null),
  querySelectorAll: (selector) =>
    selector.endsWith(":checked") ? boxes.filter((b) => b.checked) : boxes,
  addEventListener: () => {},
};
global.window = {};
eval(fs.readFileSync(process.argv[1], "utf8"));
// Tick two types, then a third: it must flip back off and announce.
boxes[0].checked = true; boxes[0].listeners.change();
boxes[1].checked = true; boxes[1].listeners.change();
boxes[2].checked = true; boxes[2].listeners.change();
if (boxes[2].checked) { console.error("third type stayed checked"); process.exit(1); }
if (!status.textContent.includes("Only two types")) {
  console.error("status=" + JSON.stringify(status.textContent));
  process.exit(1);
}
// Unchecking one clears the announcement.
boxes[1].checked = false; boxes[1].listeners.change();
if (status.textContent !== "") {
  console.error("status not cleared: " + JSON.stringify(status.textContent));
  process.exit(1);
}
"""
    app_js = Path(__file__).resolve().parents[1] / "static" / "js" / "app.js"
    result = subprocess.run(
        [node, "-e", script, str(app_js)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_whitespace_secret_key_env_falls_back_instead_of_becoming_the_key(
    monkeypatch,
):
    # A whitespace-only SECRET_KEY is the same blank env-template line
    # as "" but with spaces: it is truthy, so it used to become the
    # signing key itself ("   " — predictable, so session cookies are
    # forgeable) and the default-key warning never printed. Padding
    # around a real key is stripped, like FLASK_HOST.
    for value, expected in (
        ("   ", "change-this-secret-key"),
        ("  a-real-secret  ", "a-real-secret"),
    ):
        monkeypatch.setenv("SECRET_KEY", value)
        globals_ = runpy.run_path(
            str(Path(__file__).resolve().parents[1] / "app.py"),
            run_name="app_whitespace_secret_key",
        )
        assert globals_["app"].secret_key == expected, value


def test_pr_male_is_disabled_for_genderless_pokemon(client):
    # The server encodes a genderless Pokemon's Pr_Male as 0.5 whatever
    # the field holds, but the field stayed editable after unticking
    # hasGender: typing 0.875 looked used while the result showed 0.5.
    # app.js must disable it (showing 0.5) until hasGender is ticked
    # again, including on load, when browsers restore an unticked
    # hasGender without firing change. The hint explains why.
    import shutil

    response = client.get("/")
    assert response.status_code == 200
    assert b'aria-describedby="pr-male-hint"' in response.data
    assert b'id="pr-male-hint"' in response.data

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not available")
    script = """
const fs = require("fs");
const hasGender = {
  checked: false, listeners: {},
  addEventListener(name, fn) { this.listeners[name] = fn; },
};
const prMale = { value: "0.875", disabled: false };
const elements = { hasGender, Pr_Male: prMale };
global.document = {
  readyState: "complete",
  getElementById: (id) => elements[id] || null,
  querySelectorAll: () => [],
  addEventListener: () => {},
};
global.window = {};
eval(fs.readFileSync(process.argv[1], "utf8"));
// Restored unticked on load: disabled, showing the encoded 0.5.
if (!prMale.disabled || prMale.value !== "0.5") {
  console.error("on load: disabled=" + prMale.disabled + " value=" + prMale.value);
  process.exit(1);
}
// Ticking hasGender re-enables it for editing.
hasGender.checked = true; hasGender.listeners.change();
if (prMale.disabled) { console.error("still disabled"); process.exit(1); }
prMale.value = "0.875";
// Unticking again disables it and shows 0.5, not the typed value.
hasGender.checked = false; hasGender.listeners.change();
if (!prMale.disabled || prMale.value !== "0.5") {
  console.error("unticked: disabled=" + prMale.disabled + " value=" + prMale.value);
  process.exit(1);
}
"""
    app_js = Path(__file__).resolve().parents[1] / "static" / "js" / "app.js"
    result = subprocess.run(
        [node, "-e", script, str(app_js)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_manual_total_survives_restore_and_clearing_resumes_auto_fill():
    # A manual Total override used to be lost two ways: the initial
    # sync overwrote a browser-restored override with the stats' sum,
    # and clearing the field never handed control back to the
    # auto-fill (manualTotal stayed true, so later stat edits left
    # Total blank). Run app.js under Node with a stub DOM.
    import shutil

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not available")
    script = """
const fs = require("fs");
const elements = {};
function makeEl(id, value, defaultValue) {
  return elements[id] = {
    id, value, defaultValue: defaultValue ?? value, listeners: {},
    addEventListener(name, fn) { this.listeners[name] = fn; },
  };
}
// Restored form: stats sum to the 390 default, Total was manually
// overridden to 900 before submitting.
makeEl("Total", "900", "390");
makeEl("HP", "60"); makeEl("Attack", "70"); makeEl("Defense", "60");
makeEl("Sp_Atk", "70"); makeEl("Sp_Def", "60"); makeEl("Speed", "70");
global.document = {
  readyState: "complete",
  getElementById: (id) => elements[id] || null,
  querySelectorAll: () => [],
  addEventListener: () => {},
};
global.window = {};
eval(fs.readFileSync(process.argv[1], "utf8"));
if (elements.Total.value !== "900") {
  console.error("restored manual Total overwritten: " + elements.Total.value);
  process.exit(1);
}
// Editing a stat must not clobber the manual override either.
elements.HP.value = "100"; elements.HP.listeners.input();
if (elements.Total.value !== "900") {
  console.error("manual Total clobbered by stat edit: " + elements.Total.value);
  process.exit(1);
}
// Clearing Total resumes auto-fill on the next stat edit (and does
// not refill instantly, so a replacement value can be typed).
elements.Total.value = ""; elements.Total.listeners.input();
if (elements.Total.value !== "") {
  console.error("cleared Total refilled instantly: " + elements.Total.value);
  process.exit(1);
}
elements.HP.listeners.input();
if (elements.Total.value !== 430) {
  console.error("auto-fill did not resume: Total=" + elements.Total.value);
  process.exit(1);
}
"""
    app_js = Path(__file__).resolve().parents[1] / "static" / "js" / "app.js"
    result = subprocess.run(
        [node, "-e", script, str(app_js)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_restored_third_type_is_unchecked_on_load():
    # Browsers can restore three ticked type boxes without firing
    # change; the form showed three types while the server kept only
    # the first two. app.js must uncheck extras on load and announce.
    import shutil

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not available")
    script = """
const fs = require("fs");
const mk = () => ({ checked: true, listeners: {},
  addEventListener(name, fn) { this.listeners[name] = fn; } });
const boxes = [mk(), mk(), mk()];
const status = { textContent: "" };
global.document = {
  readyState: "complete",
  getElementById: (id) => (id === "types-status" ? status : null),
  querySelectorAll: (sel) =>
    sel.includes(":checked") ? boxes.filter((b) => b.checked) : boxes,
  addEventListener: () => {},
};
global.window = {};
eval(fs.readFileSync(process.argv[1], "utf8"));
if (!boxes[0].checked || !boxes[1].checked || boxes[2].checked) {
  console.error("checked=" + boxes.map((b) => b.checked));
  process.exit(1);
}
if (!status.textContent.includes("Only two types")) {
  console.error("status=" + status.textContent);
  process.exit(1);
}
"""
    app_js = Path(__file__).resolve().parents[1] / "static" / "js" / "app.js"
    result = subprocess.run(
        [node, "-e", script, str(app_js)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_pr_male_step_allows_real_gender_ratios(client):
    # Real gender ratios are eighths (0.125 / 0.875 for the
    # 87.5%-male starters). With step="0.01" the browser's step
    # validation refused to submit those values at all, so the
    # commonest non-0.5 Pr_Male could never be entered through
    # the form even though the server accepts it.
    response = client.get("/")
    assert response.status_code == 200
    assert b'id="Pr_Male" name="Pr_Male" type="number" step="0.001"' in (
        response.data
    )
