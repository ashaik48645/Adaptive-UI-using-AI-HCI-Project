from adaptive_engine import AdaptiveEngine


def test_negative_message_uses_guided_mode():
    engine = AdaptiveEngine()
    result = engine.adapt("I am confused and this is not working", 0)
    assert result.label == "negative"
    assert "Guided" in result.mode


def test_positive_message_uses_advanced_mode():
    engine = AdaptiveEngine()
    result = engine.adapt("Excellent, that solved my problem", 0)
    assert result.label == "positive"
    assert "advanced" in result.mode.lower()


def test_returning_user_gets_shortcut():
    engine = AdaptiveEngine()
    result = engine.adapt("What should I do next", 2)
    assert result.interaction_count == 3
    assert any("Returning-user" in s for s in result.suggestions)
