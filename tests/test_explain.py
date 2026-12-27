"""Unit tests for the analyst-console presentation helpers (pure functions, no Streamlit / network)."""

from app.ui.explain import fmt_prob, humanize_factors, model_agreement, priority_for

TAKEOVER = {
    "type": "TRANSFER", "amount": 1_450_000, "oldbalanceOrg": 1_485_000, "oldbalanceDest": 0,
    "account_age_days": 210, "is_new_device": 1, "billing_country": "US", "shipping_country": "NG",
    "ip_country": "RU", "ip_to_billing_distance_km": 8450, "failed_payment_attempts_24h": 2,
    "prior_tx_count_24h": 2, "time_since_last_tx_hours": 1.2, "tx_hour_of_day": 3,
    "channel": "web", "browser_family": "Other_Headless",
}


def _f(name, v):
    return {"feature": name, "shap_value": v}


def test_engineered_features_fold_into_one_reason():
    out = humanize_factors([_f("failed_payment_attempts_24h", 0.4), _f("failed_attempts_x_log_amount", 0.3)], TAKEOVER)
    assert len(out["up"]) == 1 and out["up"][0]["group"] == "failed"
    assert out["up"][0]["impact"] == 0.7


def test_balance_drain_sentence_uses_real_values():
    out = humanize_factors([_f("oldbalanceOrg", 2.0)], TAKEOVER)
    assert "98%" in out["up"][0]["text"] and "drain" in out["up"][0]["text"]


def test_negative_shap_does_not_claim_a_value_property_it_lacks():
    # A $1.45M amount with a negative SHAP must NOT be described as "modest".
    out = humanize_factors([_f("amount", -0.4)], TAKEOVER)
    assert "Modest" not in out["down"][0]["text"]
    assert "not a risk driver" in out["down"][0]["text"]


def test_priority_bands_and_decisions():
    assert priority_for(150_000, "MANUAL_REVIEW").startswith("P1")
    assert priority_for(12_000, "MANUAL_REVIEW").startswith("P2")
    assert priority_for(5, "MANUAL_REVIEW").startswith("P4")
    assert priority_for(1e6, "AUTO_BLOCK") == "BLOCKED"


def test_fmt_prob_is_readable():
    assert fmt_prob(0.00003) == "<0.01%"
    assert fmt_prob(0.00034) == "0.03%"
    assert fmt_prob(0.0345) == "3.5%"
    assert fmt_prob(0.9993) == ">99%"


def test_model_agreement_verdicts():
    th = {"a": {"tau_review": 0.01, "tau_block": 0.8}}
    assert model_agreement({"a": 0.9}, th)[0]["verdict"] == "Block"
    assert model_agreement({"a": 0.05}, th)[0]["verdict"] == "Review"
    assert model_agreement({"a": 0.001}, th)[0]["verdict"] == "Approve"
