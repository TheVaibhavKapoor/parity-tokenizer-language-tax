import pytest

from parity import plan


def test_lookup_by_name_alias_and_code():
    assert plan.lookup("Amharic")[0] == "Amharic"
    assert plan.lookup("am")[0] == "Amharic"
    assert plan.lookup("amh")[0] == "Amharic"
    assert plan.lookup("ukranian")[0] == "Ukranian-NT"
    with pytest.raises(KeyError):
        plan.lookup("Klingon")


def test_cost_is_mix_weighted_and_sorted():
    rows = plan.cost(plan.parse_mix("en=1,am=1"), 1000)
    assert [r["tokens_per_request"] for r in rows] == sorted(r["tokens_per_request"] for r in rows)
    o200 = next(r for r in rows if r["tokenizer"] == "o200k_base")
    am = plan.table()["Amharic"]["premium"]["o200k_base"]
    en = plan.table()["English"]["premium"]["o200k_base"]
    assert abs(o200["tokens_per_request"] - 500 * (am + en)) <= 1


def test_budget_scales_by_premium():
    r = plan.budget("Hindi", 400)
    assert r["same_content_tokens"] == round(400 * r["premium"])
    assert abs(r["content_fit_at_english_limit"] - round(1 / r["premium"], 2)) < 1e-9


def test_measure_with_own_parallel_text(monkeypatch):
    class Chars:
        def count(self, t):
            return len(t)
    monkeypatch.setattr("parity.tokenizers.get", lambda name: Chars())
    res = plan.measure([{"lang": "x", "text": "aaaa", "en": "aa"}], tokenizers=["o200k_base"])
    assert res["x"]["premium"]["o200k_base"] == 2.0
    assert plan.cost({"x": 1.0}, 100, premiums=res)[0]["tokens_per_request"] == 200
