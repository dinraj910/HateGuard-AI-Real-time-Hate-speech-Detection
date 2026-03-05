import os
import json
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences
from preprocessing import clean_instagram_comment, build_vocab_from_dataset

app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# Paths — resolve relative to this file to avoid cwd issues
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, os.pardir, os.pardir))
MODELS_DIR = os.path.join(PROJECT_DIR, 'models')
VOCAB_PATH = os.path.join(PROJECT_DIR, 'vocab.json')

# ---------------------------------------------------------------------------
# Config — must match training exactly
# ---------------------------------------------------------------------------
CONFIG = {
    'vocab_size':   20_000,
    'max_seq_len':  50,
    'num_classes':  3,
}

LABEL_MAP = {0: 'hate', 1: 'offensive', 2: 'neither'}


# ---------------------------------------------------------------------------
# Custom objects required to load .keras models
# ---------------------------------------------------------------------------
class FocalLoss(keras.losses.Loss):
    def __init__(self, gamma=2.0, alpha=0.25, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.alpha = alpha

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        y_true_onehot = tf.one_hot(y_true, depth=CONFIG['num_classes'])
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        ce = -y_true_onehot * tf.math.log(y_pred)
        p_t = tf.reduce_sum(y_true_onehot * y_pred, axis=-1, keepdims=True)
        focal_weight = tf.pow(1.0 - p_t, self.gamma)
        loss = self.alpha * focal_weight * ce
        return tf.reduce_mean(tf.reduce_sum(loss, axis=-1))

    def get_config(self):
        config = super().get_config()
        config.update({'gamma': self.gamma, 'alpha': self.alpha})
        return config


class HateClassRecall(keras.metrics.Metric):
    def __init__(self, name='hate_recall', **kwargs):
        super().__init__(name=name, **kwargs)
        self.true_positives = self.add_weight(name='tp', initializer='zeros')
        self.false_negatives = self.add_weight(name='fn', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred_class = tf.argmax(y_pred, axis=1)
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int64)
        actual_hate = tf.equal(y_true, tf.zeros_like(y_true))
        predicted_hate = tf.equal(y_pred_class, tf.zeros_like(y_pred_class))
        tp = tf.reduce_sum(tf.cast(
            tf.logical_and(actual_hate, predicted_hate), tf.float32))
        fn = tf.reduce_sum(tf.cast(
            tf.logical_and(actual_hate, tf.logical_not(predicted_hate)),
            tf.float32))
        self.true_positives.assign_add(tp)
        self.false_negatives.assign_add(fn)

    def result(self):
        return tf.math.divide_no_nan(
            self.true_positives,
            self.true_positives + self.false_negatives)

    def reset_state(self):
        self.true_positives.assign(0.0)
        self.false_negatives.assign(0.0)


CUSTOM_OBJECTS = {
    'FocalLoss':      FocalLoss,
    'HateClassRecall': HateClassRecall,
}

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
models = {}
vocab = None


# ---------------------------------------------------------------------------
# Startup helpers
# ---------------------------------------------------------------------------
def load_vocab():
    global vocab
    if os.path.exists(VOCAB_PATH):
        with open(VOCAB_PATH, 'r', encoding='utf-8') as f:
            vocab = json.load(f)
        print(f"[vocab] Loaded from cache ({len(vocab):,} tokens)")
    else:
        print("[vocab] Building from dataset (first run — will be cached)...")
        vocab = build_vocab_from_dataset(CONFIG['vocab_size'])
        with open(VOCAB_PATH, 'w', encoding='utf-8') as f:
            json.dump(vocab, f, ensure_ascii=False, indent=2)
        print(f"[vocab] Built and saved to {VOCAB_PATH}")


def load_models():
    model_files = {
        'bilstm': 'bilstm_hate_detection_final.keras',
        'gru':    'gru_hate_detection_final.keras',
    }
    for name, filename in model_files.items():
        path = os.path.join(MODELS_DIR, filename)
        if os.path.exists(path):
            models[name] = keras.models.load_model(
                path, custom_objects=CUSTOM_OBJECTS)
            print(f"[model] Loaded {name} from {path}")
        else:
            print(f"[model] SKIP — {path} not found")

    if not models:
        print("[model] WARNING: No models loaded. Check the models/ directory.")


# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------
def text_to_sequence(text):
    return [vocab.get(token, 1) for token in text.split()]   # 1 = OOV


def encode_texts(texts):
    seqs = [text_to_sequence(t) for t in texts]
    return pad_sequences(seqs, maxlen=CONFIG['max_seq_len'],
                         padding='post', truncating='post', value=0)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict_single(text, model_name='bilstm', threshold=0.35):
    if model_name not in models:
        return None

    cleaned = clean_instagram_comment(text)
    encoded = encode_texts([cleaned])
    probas  = models[model_name].predict(encoded, verbose=0)[0]

    hate_prob      = float(probas[0])
    offensive_prob = float(probas[1])
    neutral_prob   = float(probas[2])

    if hate_prob >= threshold:
        prediction = 'hate'
        confidence = hate_prob
    else:
        idx = int(np.argmax(probas))
        prediction = LABEL_MAP[idx]
        confidence = float(probas[idx])

    return {
        'text':          text,
        'cleaned':       cleaned,
        'prediction':    prediction,
        'confidence':    round(confidence, 4),
        'probabilities': {
            'hate':      round(hate_prob, 4),
            'offensive': round(offensive_prob, 4),
            'neither':   round(neutral_prob, 4),
        },
        'flagged': prediction == 'hate',
        'model':   model_name,
    }


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------
@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json(silent=True)
    if not data or 'text' not in data:
        return jsonify({'error': 'Missing "text" field'}), 400

    text       = str(data['text'])
    model_name = str(data.get('model', 'bilstm'))
    threshold  = float(data.get('threshold', 0.35))

    if not text.strip():
        return jsonify({'error': 'Empty text'}), 400

    result = predict_single(text, model_name, threshold)
    if result is None:
        return jsonify({'error': f'Model "{model_name}" not available'}), 404

    return jsonify(result)


@app.route('/api/predict/batch', methods=['POST'])
def api_predict_batch():
    data = request.get_json(silent=True)
    if not data or 'texts' not in data:
        return jsonify({'error': 'Missing "texts" field'}), 400

    texts      = data['texts']
    model_name = str(data.get('model', 'bilstm'))
    threshold  = float(data.get('threshold', 0.35))

    results = []
    for t in texts:
        r = predict_single(str(t), model_name, threshold)
        if r:
            results.append(r)

    return jsonify({'results': results})


@app.route('/api/models', methods=['GET'])
def api_models():
    return jsonify({
        'available': list(models.keys()),
        'config':    CONFIG,
        'labels':    LABEL_MAP,
    })


@app.route('/api/health', methods=['GET'])
def api_health():
    return jsonify({
        'status':        'ok',
        'models_loaded': list(models.keys()),
        'vocab_size':    len(vocab) if vocab else 0,
    })


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print("=" * 50)
    print("  HateGuard AI — Backend Starting")
    print("=" * 50)
    load_vocab()
    load_models()
    print("=" * 50)
    print(f"  Models : {list(models.keys())}")
    print(f"  Vocab  : {len(vocab):,} tokens")
    print("  Server : http://localhost:5000")
    print("=" * 50)
    app.run(debug=False, port=5000)
