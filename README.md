# 🧠 LSTM Next Word Predictor

A Streamlit web app that uses a trained LSTM (Long Short-Term Memory) language model to predict the next word in a sentence and generate additional text based on user input.

---

## 📖 Overview

This project is a next-word prediction system built with **TensorFlow/Keras** and served through a **Streamlit** front end. Given a partial sentence, the model predicts the most probable next word (with confidence scores) and can also chain predictions together to generate multi-word continuations of the input text.

---

## ✨ Features

- **Next-word prediction** — enter any sentence and get the top 5 most likely next words, each with a confidence score.
- **Text generation** — generate a configurable number of additional words (1–10) by repeatedly feeding predictions back into the model.
- **Example prompts** — quick-start dropdown with sample sentences ("Life is", "The best way to", etc.).
- **Visual confidence bars** — top predictions are shown with progress bars for easy comparison.
- **Clean, styled UI** — custom CSS for a polished hero section, prediction cards, and layout.
- **Graceful error handling** — clear warnings for missing model files, failed model loads, or unrecognized/out-of-vocabulary input.

---

## 🏗️ Model Architecture

| Component        | Detail                          |
|-------------------|----------------------------------|
| Embedding Layer  | 50 dimensions                   |
| LSTM Layer       | 128 units                       |
| Dense Layer      | 8,978-way softmax (vocabulary size) |
| Activation       | Softmax                         |
| Optimizer        | Adam                            |
| Loss Function    | Categorical Crossentropy        |
| Training Epochs  | 5                                |
| Batch Size       | 128                              |
| Max Sequence Length | 745 tokens (pre-padded)      |

The model was trained to predict the next word in a sequence given the preceding words, using a standard tokenizer-based text-to-sequence pipeline.

---

## 📂 Project Structure

```
.
├── app.py              # Streamlit application (UI + inference logic)
├── lstm_model.h5        # Trained Keras LSTM model
├── tokenizer.pkl         # Fitted Keras Tokenizer (word <-> index mappings)
├── max_len.pkl           # Pickled integer: max sequence length used for padding
└── requirements.txt      # Python dependencies
```

All four files (`app.py`, `lstm_model.h5`, `tokenizer.pkl`, `max_len.pkl`) must be kept in the **same directory** — the app resolves paths relative to `app.py` and will show an error if any file is missing.

---

## ⚙️ How It Works

### 1. Text Preprocessing (`clean_text`)
- Converts input to lowercase.
- Strips all punctuation.

### 2. Sequence Preparation (`predict_next_words`)
- Cleans the input text.
- Converts it to a token sequence using the fitted `tokenizer`.
- Pre-pads the sequence to `max_len` using Keras' `pad_sequences`.
- Runs the padded sequence through the LSTM model to get a probability distribution over the vocabulary.
- Selects the top-k most probable words (default `k=5`) and maps their indices back to words via an inverted `tokenizer.word_index`.

### 3. Multi-Word Generation (`generate_text`)
- Starts from the seed text.
- Repeatedly predicts the single most likely next word (`top_k=1`), appends it to the text, and feeds the extended text back into the model.
- Stops early if no valid prediction can be made, or after `n_words` iterations.

### 4. Streamlit UI
- **Sidebar**: displays model architecture details and required file names.
- **Main panel**: text input (with example selector), a "Predict Next Word" button, and a "Generate" word-count selector.
- **Results**: a highlighted card for the top prediction, a ranked list of top-5 predictions with confidence bars, and a generated-text preview.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation

1. Clone or download this repository, ensuring all model files are included.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the App

```bash
streamlit run app.py
```

The app will open in your browser (typically at `http://localhost:8501`).

---

## 📦 Dependencies

```
streamlit
tensorflow
numpy
```

> Note: `tensorflow` also brings in the Keras APIs used for model loading (`load_model`) and sequence padding (`pad_sequences`).

---

## 🖥️ Usage

1. Launch the app with `streamlit run app.py`.
2. Choose an example sentence from the dropdown, or select "Custom input" and type your own sentence.
3. Click **🔮 Predict Next Word**.
4. Review:
   - The single best predicted word with its confidence percentage.
   - The top 5 candidate words ranked by probability.
   - A generated continuation of your text (length controlled by the "Generate" number input, 1–10 words).

---

## ⚠️ Limitations

- Predictions are only as good as the training corpus — words outside the tokenizer's vocabulary are ignored, which can result in an empty token sequence and a warning to the user.
- The model was trained for only 5 epochs, so predictions reflect a relatively lightly-trained language model rather than a state-of-the-art LLM.
- Punctuation is stripped during preprocessing, so the model does not account for punctuation-based context.
- Generation is greedy (always picks the single most probable next word), which can lead to repetitive or generic continuations rather than diverse, sampled text.

---

## 🔮 Possible Improvements

- Add temperature-based or nucleus (top-p) sampling for more diverse text generation.
- Expand training data and epochs to improve prediction quality.
- Add beam search for multi-word generation instead of greedy selection.
- Support saving/exporting generated text.
- Add unit tests for the preprocessing and prediction functions.

---

## 📝 License

This project is provided as-is for educational and demonstration purposes.