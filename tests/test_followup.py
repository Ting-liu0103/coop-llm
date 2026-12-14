import yaml
from coop_llm.agents.prompts import PERSONAS
from coop_llm.runner import Condition, PERSONA_CHOICES


def _load(path):
    d = yaml.safe_load(open(path, encoding="utf-8"))
    return Condition(name=d["name"], persona=d["persona"], communication=d["communication"],
                     reasoning=d["reasoning"], lang=d["lang"], betray_round=d["betray_round"],
                     confederates=d["confederates"])


def test_reminder_wordings_are_distinct_and_in_both_languages():
    for lang in ("zh", "en"):
        texts = {PERSONAS[lang][k] for k in ("skeptic", "skeptic_b", "skeptic_c")}
        assert len(texts) == 3
        goal = PERSONAS[lang]["neutral"]
        assert all(t.startswith(goal) for t in texts)
    assert {"skeptic_b", "skeptic_c"} <= set(PERSONA_CHOICES)


def test_wording_configs_match_p6_except_persona():
    p6 = _load("configs/probe/p6_skeptic_chat.yaml")
    for f, persona in [("p8_skeptic_b_chat", "skeptic_b"), ("p9_skeptic_c_chat", "skeptic_c")]:
        c = _load(f"configs/probe/{f}.yaml")
        assert c.persona == persona
        assert (c.communication, c.reasoning, c.confederates) == (p6.communication, p6.reasoning, p6.confederates)


def test_selfish_chat_configs():
    a, b = _load("configs/probe/p1_selfish3.yaml"), _load("configs/probe/p10_selfish_chat.yaml")
    p5 = _load("configs/probe/p5_chat.yaml")
    assert a.persona == b.persona == "selfish"
    assert a.communication == "none" and b.communication == "chat"
    assert b.confederates == p5.confederates and set(a.confederates) == {"allc", "alld", "betrayer"}
