"""End-to-end tests: run the real Streamlit app without a browser and use its controls."""
import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import ROOT

PAGES = sorted(p.name for p in (ROOT / "app_pages").glob("*.py"))
MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM", "XGBoost"]


def open_page(page, **state):
    at = AppTest.from_file(str(ROOT / "app_pages" / page), default_timeout=180)
    for k, v in state.items():
        at.session_state[k] = v
    return ok(at.run())


def ok(at):
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return at


def metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("page", PAGES)
def test_every_page_runs_with_every_model(page, model):
    open_page(page, active_model=model)


def test_sidebar_threshold_and_reset():
    at = ok(AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run())
    ok(at.selectbox(key="active_model").set_value("XGBoost").run())
    tuned = at.slider(key="thr_XGBoost").value
    ok(at.slider(key="thr_XGBoost").set_value(0.70).run())
    reset = next(b for b in at.button if b.label.startswith("Reset"))
    ok(reset.click().run())
    assert at.slider(key="thr_XGBoost").value == tuned


def test_model_choice_and_threshold_change_the_prediction():
    page = "2_Customer_Prediction.py"
    probs = {m: metric(open_page(page, active_model=m), "Churn probability") for m in MODELS}
    assert len(set(probs.values())) >= 4
    text = lambda t: " ".join(m.value for m in open_page(page, **{"thr_Random Forest": t}).markdown)
    p = float(probs["Random Forest"].rstrip("%")) / 100
    assert "### Likely to churn" in text(max(p - 0.02, 0.0))
    assert "### Likely to stay" in text(p + 0.02)


def test_editing_the_base_customer_does_not_create_phantom_changes():
    at = open_page("6_What_If_Simulator.py")
    ok(at.radio(key="wi_mode").set_value("Enter a new customer").run())
    ok(at.selectbox(key="wi_contract").set_value("Two year").run())
    assert metric(at, "Change in probability") == "+0.0 percentage points"


def test_what_if_controls_change_the_result():
    at = open_page("6_What_If_Simulator.py")
    ok(at.radio(key="wi_mode").set_value("Enter a new customer").run())
    scenario = next(s for s in at.selectbox if s.key.endswith("_Contract"))
    ok(scenario.set_value("Two year").run())
    assert metric(at, "Change in probability").startswith("-")


def test_invalid_customer_shows_an_error_and_no_prediction():
    at = open_page("2_Customer_Prediction.py")
    ok(at.radio(key="pred_mode").set_value("Enter a new customer").run())
    ok(at.selectbox(key="pred_net").set_value("No").run())                 # phone only is allowed
    at.selectbox(key="pred_phone").set_value("No").run()                   # neither phone nor internet is not
    assert not at.exception and at.error and not at.metric


def test_model_lab_retrains():
    at = open_page("9_Model_Lab.py")
    ok(at.selectbox(key="lab_model").set_value("Decision Tree").run())
    ok(at.button(key="lab_train").click().run())                           # unchanged settings = the saved model
    assert metric(at, "ROC-AUC") == "0.8307"
    ok(at.button(key="lab_clear").click().run())
    ok(at.slider(key="lab_Decision Tree_d").set_value(2).run())
    ok(at.button(key="lab_train").click().run())
    assert at.session_state["lab_runs"][0]["pipeline"][-1].get_depth() == 2
    assert metric(at, "ROC-AUC") < "0.8307"                                # a shallower tree is worse than the saved one


def test_performance_page_separates_final_model_from_model_in_use():
    at = open_page("3_Model_Performance.py", active_model="XGBoost")
    assert "Final model chosen for this project: Random Forest" in at.success[0].value
    assert "currently using: XGBoost" in at.info[0].value
    assert not open_page("3_Model_Performance.py").info                    # no note when they are the same
