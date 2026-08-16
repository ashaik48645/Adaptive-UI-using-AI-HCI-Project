"""AI-based adaptation engine for the MSAI 631 Adaptive UI project.

The model is deliberately small so the project can run in Google Colab or on
an ordinary laptop. It uses TF-IDF text features and logistic regression to
classify the tone of a user's message as positive, neutral, or negative.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


TRAINING_EXAMPLES = [
    # positive
    ("This is working great and I am happy with the result", "positive"),
    ("I understand this now and everything looks good", "positive"),
    ("Excellent, that solved my problem", "positive"),
    ("I like this interface and it is easy to use", "positive"),
    ("Great job, I am ready for the next step", "positive"),
    ("That was helpful and clear", "positive"),
    ("I finished the task successfully", "positive"),
    ("The instructions make sense now", "positive"),
    # neutral
    ("How do I upload a file", "neutral"),
    ("Where is the settings menu", "neutral"),
    ("I need information about the assignment", "neutral"),
    ("What should I do next", "neutral"),
    ("Show me the available options", "neutral"),
    ("I am entering my project information", "neutral"),
    ("The page contains three sections", "neutral"),
    ("I want to continue with the next step", "neutral"),
    # negative / frustrated
    ("I am confused and this is not working", "negative"),
    ("This is frustrating and I keep getting errors", "negative"),
    ("I do not understand what to do", "negative"),
    ("Nothing works and I am stuck", "negative"),
    ("The instructions are difficult to follow", "negative"),
    ("I keep failing to complete this task", "negative"),
    ("This error is annoying", "negative"),
    ("I need help because I am lost", "negative"),
]


@dataclass
class AdaptationResult:
    label: str
    confidence: float
    interaction_count: int
    mode: str
    heading: str
    explanation: str
    suggestions: Tuple[str, ...]


class AdaptiveEngine:
    """Classify user tone and choose an adaptive presentation strategy."""

    def __init__(self):
        texts = [text for text, _ in TRAINING_EXAMPLES]
        labels = [label for _, label in TRAINING_EXAMPLES]

        self.model = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, random_state=42),
                ),
            ]
        )
        self.model.fit(texts, labels)

    def classify(self, message: str) -> Tuple[str, float]:
        message = (message or "").strip()
        if not message:
            return "neutral", 1.0

        probabilities = self.model.predict_proba([message])[0]
        classes = self.model.classes_
        best_index = int(probabilities.argmax())
        return str(classes[best_index]), float(probabilities[best_index])

    def adapt(self, message: str, interaction_count: int) -> AdaptationResult:
        label, confidence = self.classify(message)
        interaction_count = int(interaction_count or 0) + 1
        returning_user = interaction_count >= 3

        if label == "negative":
            mode = "Guided assistance"
            heading = "Let's simplify the next step"
            explanation = (
                "The interface detected possible frustration or uncertainty, so it "
                "is presenting shorter instructions and a small number of actions."
            )
            suggestions = (
                "Read one instruction at a time.",
                "Try the first action before moving to the next.",
                "If an error appears, copy the exact error message for troubleshooting.",
            )
        elif label == "positive":
            mode = "Efficient / advanced"
            heading = "You appear ready to continue"
            explanation = (
                "The interface detected a positive interaction, so it reduces basic "
                "guidance and offers faster next-step suggestions."
            )
            suggestions = (
                "Continue to the next task.",
                "Review advanced options if you want more control.",
            )
        else:
            mode = "Standard guidance"
            heading = "Here is the standard interface"
            explanation = (
                "The message appears neutral, so the interface keeps a balanced "
                "amount of information and guidance."
            )
            suggestions = (
                "Review the task summary.",
                "Choose the next action when ready.",
            )

        if returning_user and label != "negative":
            suggestions = suggestions + (
                "Returning-user shortcut: use the concise workflow for repeated tasks.",
            )
            mode += " + returning-user shortcut"

        return AdaptationResult(
            label=label,
            confidence=confidence,
            interaction_count=interaction_count,
            mode=mode,
            heading=heading,
            explanation=explanation,
            suggestions=suggestions,
        )
