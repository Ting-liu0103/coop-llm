from coop_llm.agents.prompts import PERSONAS
from coop_llm.runner import Condition, PERSONA_CHOICES


def test_skeptic_persona_in_both_languages():
    assert "skeptic" in PERSONA_CHOICES
    for lang in ("zh", "en"):
        assert PERSONAS[lang]["skeptic"].startswith(PERSONAS[lang]["neutral"].split(".")[0][:6])


def test_p6_config_loads():
    import yaml
    d = yaml.safe_load(open("configs/probe/p6_skeptic_chat.yaml", encoding="utf-8"))
    c = Condition(name=d["name"], persona=d["persona"], communication=d["communication"],
                  reasoning=d["reasoning"], lang=d["lang"], betray_round=d["betray_round"],
                  confederates=d["confederates"])
    assert c.persona == "skeptic" and c.confederates
