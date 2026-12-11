import yaml
from coop_llm.runner import Condition


def _load(path):
    d = yaml.safe_load(open(path, encoding="utf-8"))
    return Condition(name=d["name"], persona=d["persona"], communication=d["communication"],
                     reasoning=d["reasoning"], lang=d["lang"], betray_round=d["betray_round"],
                     confederates=d["confederates"])


def test_p7_is_skeptic_without_chat():
    c = _load("configs/probe/p7_skeptic_nochat.yaml")
    assert c.persona == "skeptic" and c.communication == "none"
    assert set(c.confederates) == {"allc", "alld", "betrayer"}


def test_p0_baseline3_matches_baseline_except_tft():
    a, b = _load("configs/probe/p0_baseline.yaml"), _load("configs/probe/p0_baseline3.yaml")
    assert (a.persona, a.communication, a.reasoning) == (b.persona, b.communication, b.reasoning)
    assert set(b.confederates) == set(a.confederates) - {"tft"}
