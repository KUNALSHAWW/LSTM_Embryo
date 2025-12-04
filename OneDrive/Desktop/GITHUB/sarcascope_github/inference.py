# ---- inference.py ----
"""
Loads the HF model/tokenizer once and provides a batch prediction helper that returns a pandas DataFrame.

Usage:
    from inference import load_predictor, predict_texts_list
    predictor = load_predictor(MODEL_DIR="./sarcasm_model")
    df = predict_texts_list(predictor, texts)

The `predictor` object is a small namespace-like object containing the loaded pipeline, vader, and detector.
"""

import os
from dataclasses import dataclass
from typing import List
import pandas as pd

# Transformers + VADER
try:
    from transformers import pipeline
except Exception:
    pipeline = None

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
except Exception:
    SentimentIntensityAnalyzer = None

from model import SarcasmDetector, SarcasmAwareSentimentAnalyzer


@dataclass
class Predictor:
    hf_pipeline: object
    vader: object
    sarcasm_detector: SarcasmDetector
    analyzer: SarcasmAwareSentimentAnalyzer


def load_predictor(MODEL_DIR: str = None) -> Predictor:
    """Load or connect to model/tokenizer/pipeline once.
    MODEL_DIR can be a local folder containing a HF model/tokenizer, or a HF Hub repo id (e.g. "username/repo").
    """
    model_dir = MODEL_DIR or os.getenv('MODEL_DIR', './sarcasm_model')

    # load HF pipeline if available
    hf_pipe = None
    if pipeline is not None:
        try:
            hf_pipe = pipeline('sentiment-analysis', model=model_dir, tokenizer=model_dir, truncation=True)
        except Exception as e:
            # fallback: try without specifying model_dir (use internet to fetch default)
            hf_pipe = pipeline('sentiment-analysis')

    # VADER
    vader = None
    if SentimentIntensityAnalyzer is not None:
        try:
            vader = SentimentIntensityAnalyzer()
        except Exception:
            vader = None

    detector = SarcasmDetector()
    analyzer = SarcasmAwareSentimentAnalyzer(hf_pipeline=hf_pipe, vader_analyzer=vader, sarcasm_detector=detector)
    return Predictor(hf_pipeline=hf_pipe, vader=vader, sarcasm_detector=detector, analyzer=analyzer)


def predict_texts_list(predictor: Predictor, texts: List[str], batch_size: int = 32) -> pd.DataFrame:
    """Run batch inference over a list of texts and return a DataFrame.

    Columns: text, is_sarcastic, hf_label, hf_score, vader_compound, final_compound, final_label
    """
    # sanitize input
    texts = [str(t) if t is not None else "" for t in texts]

    # batch HF predictions (if pipeline available)
    hf_results = [None] * len(texts)
    if predictor.hf_pipeline is not None:
        try:
            # pipeline accepts list inputs and returns list outputs
            # we chunk to avoid memory spikes
            for i in range(0, len(texts), batch_size):
                chunk = texts[i:i+batch_size]
                res = predictor.hf_pipeline(chunk, truncation=True, batch_size=batch_size)
                # res should be list of dicts
                for j, r in enumerate(res):
                    hf_results[i + j] = r
        except Exception:
            # fallback: per-text
            for i, t in enumerate(texts):
                try:
                    hf_results[i] = predictor.hf_pipeline(t)
                except Exception:
                    hf_results[i] = None

    # run VADER and sarcasm detection + compose final rows
    rows = []
    for i, txt in enumerate(texts):
        row_meta = {
            'text': txt,
            'is_sarcastic': False,
            'hf_label': None,
            'hf_score': None,
            'vader_compound': None,
            'final_compound': None,
            'final_label': None
        }

        # sarcasm
        try:
            row_meta['is_sarcastic'] = bool(predictor.sarcasm_detector.detect(txt))
        except Exception:
            row_meta['is_sarcastic'] = False

        # HF
        res = hf_results[i] if hf_results else None
        if res is not None:
            try:
                if isinstance(res, list) and len(res) > 0:
                    res = res[0]
                row_meta['hf_label'] = res.get('label')
                row_meta['hf_score'] = float(res.get('score', 0.0))
            except Exception:
                row_meta['hf_label'] = None
                row_meta['hf_score'] = None

        # VADER
        if predictor.vader is not None:
            try:
                v = predictor.vader.polarity_scores(txt)
                row_meta['vader_compound'] = float(v.get('compound', 0.0))
            except Exception:
                row_meta['vader_compound'] = None

        # combine
        hf_signed = 0.0
        if row_meta['hf_label'] is not None and row_meta['hf_score'] is not None:
            lab = row_meta['hf_label'].lower()
            if 'neg' in lab:
                hf_signed = -row_meta['hf_score']
            elif 'pos' in lab:
                hf_signed = row_meta['hf_score']
            else:
                hf_signed = 0.0

        vader_val = row_meta['vader_compound'] if row_meta['vader_compound'] is not None else 0.0
        final_compound = (hf_signed + vader_val) / 2.0
        row_meta['final_compound'] = float(final_compound)
        row_meta['final_label'] = 'positive' if final_compound > 0.05 else ('negative' if final_compound < -0.05 else 'neutral')

        if row_meta['is_sarcastic']:
            row_meta['final_label'] = row_meta['final_label'] + '_sarcastic'

        rows.append(row_meta)

    df = pd.DataFrame(rows)
    return df


# small convenience wrapper that loads a predictor and runs on texts
def predict_from_model_dir(texts: List[str], model_dir: str = None, batch_size: int = 32) -> pd.DataFrame:
    pred = load_predictor(MODEL_DIR=model_dir)
    return predict_texts_list(pred, texts, batch_size=batch_size)


# ---- end of inference.py ----

# ---- quick usage example (save in a separate script or run interactively):
# from inference import load_predictor, predict_texts_list
# predictor = load_predictor(MODEL_DIR='./sarcasm_model')
# df = predict_texts_list(predictor, ['I love this product', 'Yeah right, like that will happen /s'])
# print(df)
