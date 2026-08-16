# MSAI 631 AI-Based Adaptive User Interface

This educational prototype demonstrates an adaptive user interface using a small AI text classifier.

## What the system does

1. A user enters a short message describing the current interaction.
2. TF-IDF converts the message to numerical text features.
3. Logistic regression classifies the message as positive, neutral, or negative.
4. The interface adapts its presentation and guidance:
   - negative -> simplified guided assistance;
   - neutral -> standard guidance;
   - positive -> concise/advanced guidance.
5. After three interactions, non-frustrated users receive a returning-user shortcut.

The adaptation therefore uses both an AI-inferred signal (message tone) and interaction history.

## Run in Google Colab

Upload this ZIP, unzip it, and run:

```python
%cd /content/MSAI631_Adaptive_AI_UI_Project
!pip install -q -r requirements.txt
!pytest -q
%run app.py
```

Open the Gradio link. Try the included example messages and capture screenshots showing how the presentation changes.

## Files

- `app.py` - Gradio interface.
- `adaptive_engine.py` - TF-IDF + logistic-regression classifier and adaptation logic.
- `test_adaptive_ui.py` - lightweight tests.
- `requirements.txt` - dependencies.
- `CREDITS.md` - sources and libraries.
- `AI_USE_DISCLOSURE.md` - AI assistance disclosure.
- `screenshots/` - place assignment screenshots here.

## Suggested screenshots

1. Negative/frustrated input showing guided assistance.
2. Neutral input showing standard guidance.
3. Positive input showing efficient/advanced guidance.
4. Third interaction showing the returning-user shortcut.

## GitHub

Create a GitHub repository, upload these files, and invite the instructor as a collaborator if the repository is private.
