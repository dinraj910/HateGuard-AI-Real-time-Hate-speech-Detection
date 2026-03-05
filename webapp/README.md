# HateGuard AI — Content Moderation Demo

A real-time hate speech detection web application that simulates Instagram/Twitter-style content moderation. Built on BiLSTM and GRU models trained on the Davidson 2017 dataset.

## Project Structure

```
webapp/
├── backend/
│   ├── app.py              # Flask API server
│   ├── preprocessing.py    # Text preprocessing pipeline
│   └── requirements.txt    # Python dependencies
└── frontend/
    ├── package.json        # React dependencies
    ├── vite.config.js      # Vite dev server + API proxy
    ├── index.html
    └── src/
        ├── main.jsx
        ├── App.jsx          # Main layout + sidebar
        ├── App.css          # Styles
        └── components/
            └── Feed.jsx     # Social media post + comments
```

## Setup

### 1. Backend

```bash
cd webapp/backend
pip install -r requirements.txt
python app.py
```

On first run the server will:
- Download the Davidson 2017 dataset via HuggingFace (cached after first download)
- Build and cache `vocab.json` (~20K tokens)
- Load the trained BiLSTM and GRU models from `models/`

The API starts on **http://localhost:5000**.

### 2. Frontend

```bash
cd webapp/frontend
npm install
npm run dev
```

Opens on **http://localhost:3000** with API requests proxied to the Flask backend.

## How It Works

1. A simulated social media post appears with seed comments.
2. All comments are analyzed by the selected model (BiLSTM or GRU).
3. Type a new comment and press **Post** — the model classifies it in real-time.
4. Results:
   - **hate** — comment is blocked behind a warning banner (red)
   - **offensive** — comment is shown with a warning badge (amber)
   - **neither** — comment appears normally (green check)
5. The sidebar shows the full prediction breakdown: preprocessing output, probability distribution, and model confidence.
6. Adjust the **hate threshold** slider to explore the precision-recall tradeoff.

## API Endpoints

| Method | Path                | Description                  |
|--------|---------------------|------------------------------|
| POST   | `/api/predict`      | Classify a single comment    |
| POST   | `/api/predict/batch` | Classify multiple comments  |
| GET    | `/api/models`       | List available models        |
| GET    | `/api/health`       | Server health check          |

### Example Request

```json
POST /api/predict
{
  "text": "I love this content!",
  "model": "bilstm",
  "threshold": 0.35
}
```

### Example Response

```json
{
  "text": "I love this content!",
  "cleaned": "i love this content!",
  "prediction": "neither",
  "confidence": 0.9812,
  "probabilities": {
    "hate": 0.0034,
    "offensive": 0.0154,
    "neither": 0.9812
  },
  "flagged": false,
  "model": "bilstm"
}
```

## Models

| Model  | Architecture                          | Params   |
|--------|---------------------------------------|----------|
| BiLSTM | Embedding → BiLSTM×2 → GlobalMaxPool | ~1.3M    |
| BiGRU  | Embedding → BiGRU×2 → GlobalMaxPool  | ~1.1M    |

Both use GloVe 100d embeddings, Focal Loss, and class weights to optimize hate-class recall.

## Tech Stack

- **Frontend**: React 18, Bootstrap 5, Vite
- **Backend**: Flask, TensorFlow/Keras
- **Models**: BiLSTM, BiGRU (trained on Davidson 2017 — 24,802 tweets, 3-class)
