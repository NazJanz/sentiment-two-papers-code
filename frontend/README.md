# 3D Sentiment Comparison: Model B vs Model C

Interactive Three.js page that sends a food review to a Hugging Face Space and shows both models' live answers as 3D pillars.
Pillar height = the model's probability that the review is positive; the ring marks 50%. The beam between the models is green when they agree and orange when they disagree.

- **Model B**: RoBERTa embeddings + XGBoost (Mollah et al., IEEE 2024)
- **Model C**: Word2Vec + hybrid CNN-RNN (Abdalla et al., IEEE Access 2023)
- Dataset: Amazon Fine Food Reviews (50,000-review stratified sample)

## Setup
1. Copy `results/metrics.json` (made by `evaluate.py`) into this folder, next to `index.html`.
2. Open `index.html` and check `API_BASE` (near the top of the script): it must be your Space URL, e.g. `https://your-username-sentiment-compare.hf.space`.
3. Run a local server (the page uses ES modules, so opening the file directly will not work):
   ```
   python -m http.server 8000
   ```
   then open http://localhost:8000
4. Optional deploy: push this folder to GitHub, then Settings > Pages > Deploy from branch (`main`, root). Your live URL appears there.

## What it uses
- The Space's Gradio API for live predictions: `POST {API_BASE}/gradio_api/call/predict` with `{"data": ["review text"]}`, then `GET {API_BASE}/gradio_api/call/predict/{event_id}` for the result
- `metrics.json` (our evaluation results, a static file) for the comparison table
- No hard-coded results, no tokens or secrets in this repo.

## Controls
Drag to rotate, scroll to zoom, hover a pillar or orb for details. `Ctrl+Enter` submits.

## Credits
Three.js (MIT), loaded from the jsDelivr CDN.
