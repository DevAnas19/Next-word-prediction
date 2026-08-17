import pickle
import string
from pathlib import Path

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="LSTM Next Word Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

        .block-container {
            max-width: 1100px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        .hero {
            padding: 2.2rem 2.4rem;
            border-radius: 22px;
            background: linear-gradient(
                135deg,
                #111827 0%,
                #1f2937 100%
            );
            color: white;
            margin-bottom: 1.5rem;
        }

        .hero h1 {
            font-size: 2.7rem;
            margin: 0 0 0.5rem 0;
        }

        .hero p {
            color: #d1d5db;
            font-size: 1.05rem;
            margin: 0;
        }

        .prediction-card {
            padding: 1.5rem;
            border-radius: 18px;
            background: #f8fafc;
            border: 1px solid #e5e7eb;
            text-align: center;
            margin-top: 1rem;
        }

        .prediction-word {
            font-size: 2.3rem;
            font-weight: 700;
            margin: 0.5rem 0;
        }

        .confidence {
            font-size: 1rem;
            color: #4b5563;
        }

        .section-title {
            font-size: 1.35rem;
            font-weight: 700;
            margin: 1.4rem 0 0.7rem 0;
        }

        .small-note {
            color: #6b7280;
            font-size: 0.9rem;
        }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# FILE PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "lstm_model.h5"
TOKENIZER_PATH = BASE_DIR / "tokenizer.pkl"
MAX_LEN_PATH = BASE_DIR / "max_len.pkl"


# =========================================================
# LOAD MODEL + TOKENIZER
# =========================================================

@st.cache_resource
def load_artifacts():

    model = load_model(
        MODEL_PATH,
        compile=False
    )

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    with open(MAX_LEN_PATH, "rb") as f:
        max_len = pickle.load(f)

    return model, tokenizer, int(max_len)


# =========================================================
# TEXT PREPROCESSING
# =========================================================

def clean_text(text):

    # Convert text to lowercase
    text = text.lower()

    # Remove punctuation
    translator = str.maketrans(
        "",
        "",
        string.punctuation
    )

    text = text.translate(translator)

    return text


# =========================================================
# NEXT WORD PREDICTION
# =========================================================

def predict_next_words(
    model,
    tokenizer,
    text,
    max_len,
    top_k=5
):

    cleaned_text = clean_text(text)

    # Convert text to token sequence
    sequence = tokenizer.texts_to_sequences(
        [cleaned_text]
    )[0]

    if not sequence:
        return []

    # Pre-padding
    padded_sequence = pad_sequences(
        [sequence],
        maxlen=max_len,
        padding="pre"
    )

    # Model prediction
    probabilities = model.predict(
        padded_sequence,
        verbose=0
    )[0]

    # Get top predictions
    top_indices = np.argsort(
        probabilities
    )[-top_k:][::-1]

    # Convert index back to word
    index_to_word = {
        index: word
        for word, index
        in tokenizer.word_index.items()
    }

    results = []

    for index in top_indices:

        word = index_to_word.get(
            int(index),
            ""
        )

        if word:

            results.append(
                (
                    word,
                    float(probabilities[index])
                )
            )

    return results


# =========================================================
# GENERATE MULTIPLE WORDS
# =========================================================

def generate_text(
    model,
    tokenizer,
    seed_text,
    max_len,
    n_words=5
):

    generated_text = seed_text.strip()

    for _ in range(n_words):

        predictions = predict_next_words(
            model,
            tokenizer,
            generated_text,
            max_len,
            top_k=1
        )

        if not predictions:
            break

        next_word = predictions[0][0]

        generated_text += " " + next_word

    return generated_text


# =========================================================
# HEADER
# =========================================================

st.markdown(
    """
    <div class="hero">

        <h1>🧠 LSTM Next Word Predictor</h1>

        <p>
            Enter a sentence and let the trained LSTM
            language model predict what word is most likely
            to come next.
        </p>

    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header("⚙️ Model Information")

    st.markdown(
        """
        **Architecture**

        - Embedding: 50 dimensions
        - LSTM: 128 units
        - Dense: 8,978 vocabulary classes
        - Activation: Softmax
        - Optimizer: Adam
        - Loss: Categorical Crossentropy
        - Training Epochs: 5
        - Batch Size: 128
        """
    )

    st.divider()

    st.subheader("📦 Model Files")

    st.code(
        "lstm_model.h5\n"
        "tokenizer.pkl\n"
        "max_len.pkl",
        language="text"
    )

    st.caption(
        "The preprocessing follows the training notebook:"
        " lowercase → remove punctuation → tokenize → pre-pad."
    )


# =========================================================
# CHECK REQUIRED FILES
# =========================================================

missing_files = [
    path.name
    for path in (
        MODEL_PATH,
        TOKENIZER_PATH,
        MAX_LEN_PATH
    )
    if not path.exists()
]

if missing_files:

    st.error(
        "Missing required model files: "
        + ", ".join(missing_files)
        + ". Place them in the same folder as app.py."
    )

    st.stop()


# =========================================================
# LOAD MODEL
# =========================================================

try:

    model, tokenizer, max_len = load_artifacts()

except Exception as error:

    st.error(
        "The model could not be loaded."
    )

    st.exception(error)

    st.stop()


# =========================================================
# INPUT SECTION
# =========================================================

st.markdown(
    '<div class="section-title">✍️ Enter your text</div>',
    unsafe_allow_html=True
)


examples = [
    "What are you of",
    "Life is",
    "The best way to",
    "Success is",
    "You can",
]


example = st.selectbox(
    "Try an example",
    ["Custom input"] + examples
)


if example == "Custom input":

    default_text = ""

else:

    default_text = example


text = st.text_area(
    "Input sentence",
    value=default_text,
    height=120,
    placeholder="Example: The best way to learn",
    label_visibility="collapsed"
)


# =========================================================
# BUTTONS
# =========================================================

col1, col2 = st.columns([3, 1])


with col1:

    predict_clicked = st.button(
        "🔮 Predict Next Word",
        type="primary",
        use_container_width=True
    )


with col2:

    generate_count = st.number_input(
        "Generate",
        min_value=1,
        max_value=10,
        value=5,
        step=1
    )


# =========================================================
# PREDICTION RESULT
# =========================================================

if predict_clicked:

    if not text.strip():

        st.warning(
            "Please enter some text first."
        )

        st.stop()


    predictions = predict_next_words(
        model,
        tokenizer,
        text,
        max_len,
        top_k=5
    )


    if not predictions:

        st.warning(
            "The tokenizer could not produce a valid "
            "token sequence from this input. "
            "Try using common words from the training vocabulary."
        )

        st.stop()


    # Best prediction

    best_word = predictions[0][0]

    best_probability = predictions[0][1]


    # =====================================================
    # MAIN PREDICTION CARD
    # =====================================================

    st.markdown(
        f"""
        <div class="prediction-card">

            <div class="small-note">
                Predicted next word
            </div>

            <div class="prediction-word">
                {best_word}
            </div>

            <div class="confidence">
                Confidence: {best_probability * 100:.2f}%
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


    # =====================================================
    # TOP PREDICTIONS
    # =====================================================

    st.markdown(
        '<div class="section-title">📊 Top Predictions</div>',
        unsafe_allow_html=True
    )


    for rank, (word, probability) in enumerate(
        predictions,
        start=1
    ):

        col_a, col_b = st.columns([4, 1])


        with col_a:

            st.write(
                f"**{rank}. {word}**"
            )


        with col_b:

            st.write(
                f"{probability * 100:.2f}%"
            )


        st.progress(
            float(probability)
        )


    # =====================================================
    # TEXT GENERATION
    # =====================================================

    st.markdown(
        '<div class="section-title">✨ Generate More Text</div>',
        unsafe_allow_html=True
    )


    generated = generate_text(
        model,
        tokenizer,
        text,
        max_len,
        n_words=int(generate_count)
    )


    st.info(generated)


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    f"LSTM Language Model • "
    f"Maximum Sequence Length: {max_len} • "
    f"Vocabulary Size: {model.output_shape[-1]:,}"
)