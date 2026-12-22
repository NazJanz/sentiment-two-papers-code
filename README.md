# Sentiment Analysis: Two IEEE Papers Compared (Amazon Fine Food Reviews)

University project: two IEEE papers that solve binary sentiment analysis on the same dataset are reproduced, evaluated on the same split, deployed on Hugging Face and shown in an interactive 3D page.

| | Paper | Our model |
|---|---|---|
| **Model B** | Mollah et al., IEEE 2024: RoBERTa embeddings + XGBoost | frozen `roberta-base` (mean pooling) + XGBoost |
| **Model C** | Abdalla et al., IEEE Access 2023: Word2Vec + hybrid CNN-RNN | Word2Vec (400-d) + Conv1D-RNN (without BCA feature selection) |

## Links
- Hugging Face Space (live API): https://huggingface.co/spaces/nazjan/sentiment-compare
- Model B: https://huggingface.co/nazjan/sentiment-model-b-roberta-xgboost
- Model C: https://huggingface.co/nazjan/sentiment-model-c-cnn-rnn
- 3D frontend (live): https://NazJanz.github.io/sentiment-3d-frontend/
- 3D frontend (code): https://github.com/NazJanz/sentiment-3d-frontend

## Results (10,000 test reviews, 50,000-review stratified sample)
| Metric | Model B | Model C |
|---|---|---|
| Accuracy | 92.90% | 88.99% |
| Macro-F1 | 85.94% | 73.33% |
| F1 (negative) | 76.05% | 52.89% |
| Inference (ms/review, laptop CPU) | 147.9 | 1.9 |
| Size (MB) | 500.9 | 35.1 |

Papers claim 93.29% (B) and 74.28% without / 97.91% with BCA (C) on the full 568k dataset. Full numbers: `results/metrics.json`, `results/comparison.csv`.

## Project structure
```
make_sample.py          creates data/reviews_50k.csv (stratified sample, seed 42)
src/split_data.py       80/20 stratified split, saved once
src/train_model_c.py    Model C (Word2Vec + CNN-RNN, PyTorch)
src/train_model_b.py    Model B (RoBERTa embeddings + XGBoost)
src/predict.py          predict_model_b / predict_model_c
src/evaluate.py         metrics, timing, size, paper comparison
space/                  Hugging Face Space (Gradio, ZeroGPU)
upload_to_hub.py        uploads models and Space (login with `hf auth login`, no token in code)
results/                metrics.json, comparison.csv
```

## How to run
1. `pip install -r requirements.txt`
2. Download `Reviews.csv` from Kaggle (`snap/amazon-fine-food-reviews`) into `data/` (the raw file is not in this repo). Adjust the file name inside `make_sample.py` if needed.
3. Run in this order:
```
python make_sample.py
python src/split_data.py
python src/train_model_c.py
python src/train_model_b.py      # slow: RoBERTa embeddings (about 2 hours on CPU)
python src/predict.py
python src/evaluate.py
```
4. Deployment: `hf auth login`, then `python upload_to_hub.py --username YOUR_HF_USERNAME`.

## API
```
POST https://nazjan-sentiment-compare.hf.space/gradio_api/call/predict   {"data": ["review text"]}   -> {"event_id": "..."}
GET  https://nazjan-sentiment-compare.hf.space/gradio_api/call/predict/{event_id}                       -> both models' answers
```

## Notes and limitations
- 50,000-review sample instead of the full 568,454 reviews; single split.
- BCA feature selection (Paper C) is not implemented; Model B is not fine-tuned.
- No tokens or passwords are stored in this repository.

## References
1. M. A. R. Mollah et al., "Adapting Contextual Embedding to Identify Sentiment of E-commerce Consumer Reviews with Addressing Class Imbalance Issues," IEEE, 2024.
2. M. H. Abdalla et al., "Sentiment Analysis Based on Hybrid Neural Network Techniques Using Binary Coordinate Ascent Algorithm," IEEE Access, vol. 11, 2023, doi: 10.1109/ACCESS.2023.3334980.
3. J. McAuley and J. Leskovec, WWW 2013; Kaggle dataset "Amazon Fine Food Reviews".
