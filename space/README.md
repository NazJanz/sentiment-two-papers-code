---
title: Sentiment Model Comparison
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
python_version: "3.12"
short_description: Two IEEE sentiment models compared on one review
pinned: false
---

# Sentiment: two IEEE papers compared (Amazon Fine Food Reviews)

One review in, two answers out:
- **Model B**: RoBERTa embeddings + XGBoost (Mollah et al., IEEE 2024)
- **Model C**: Word2Vec + hybrid CNN-RNN (Abdalla et al., IEEE Access 2023)

Both models run on the CPU (the ZeroGPU placeholder function is never called, so no GPU quota is used).

## API

Step 1, start a prediction:
```
curl -X POST https://<your-space>.hf.space/gradio_api/call/predict \
  -H "Content-Type: application/json" \
  -d '{"data": ["Great taste, will buy again!"]}'
```
returns `{"event_id": "..."}`. Step 2, read the result:
```
curl https://<your-space>.hf.space/gradio_api/call/predict/<event_id>
```
Python: `Client("<user>/<space>").predict("Great taste!", api_name="/predict")`.

Result: `{"input": "...", "model_b": {"label": "positive", "confidence": 0.97, "prob_positive": 0.97, "time_ms": 210.5}, "model_c": {...}, "agree": true}`

No tokens or secrets are used by this Space.
