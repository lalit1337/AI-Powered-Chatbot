"""
nlp_engine.py
-------------
The "brain" of the chatbot.

Pipeline
1. Preprocess text with NLTK (tokenize, lowercase, remove stop words, lemmatize).
2. Match the user's message to the closest intent:
   - Primary method : sentence embeddings from a Transformers model
                      (sentence-transformers / all-MiniLM-L6-v2) + cosine similarity.
   - Fallback method: keyword overlap (Dice coefficient) on NLTK-processed tokens.
                      Used automatically if the transformer model cannot be loaded
                      (no internet, low RAM, package missing, USE_TRANSFORMER=0).
3. Use conversation context (the last matched intent) so follow-up questions work.
4. If confidence is below the threshold, return a polite fallback reply.
"""

import json
import os
import random
import re
from pathlib import Path

try:
    import nltk
    from nltk.stem import WordNetLemmatizer

    _NLTK_OK = True
except ImportError:  # keeps the bot running (with simpler preprocessing) if nltk is missing
    nltk = None
    WordNetLemmatizer = None
    _NLTK_OK = False

BASE_DIR = Path(__file__).parent
INTENTS_PATH = BASE_DIR / "intents.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# NLTK setup (downloads small corpora once; fails gracefully if offline)
# ---------------------------------------------------------------------------
if _NLTK_OK:
    for _pkg in ("stopwords", "wordnet", "omw-1.4"):
        try:
            nltk.download(_pkg, quiet=True)
        except Exception:
            pass

_BASIC_STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "to", "of", "and",
    "or", "in", "on", "at", "for", "with", "it", "this", "that", "i", "me", "my",
    "you", "your", "do", "does", "did", "can", "could", "would", "will", "please",
    "so", "if", "as", "by", "from", "about", "there", "have", "has", "had",
}

try:
    from nltk.corpus import stopwords

    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    STOP_WORDS = set(_BASIC_STOPWORDS)

# Words like "not"/"no" change meaning, so keep them.
STOP_WORDS -= {"not", "no"}

_lemmatizer = WordNetLemmatizer() if _NLTK_OK else None
try:
    _lemmatizer.lemmatize("tests")
    _LEMMATIZER_OK = True
except Exception:
    _LEMMATIZER_OK = False


def _lemma(word: str) -> str:
    if not _LEMMATIZER_OK:
        return word
    return _lemmatizer.lemmatize(_lemmatizer.lemmatize(word), pos="v")


def preprocess(text: str) -> list:
    """Lowercase -> tokenize -> lemmatize -> remove stop words."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    lemmas = [_lemma(w) for w in words]
    filtered = [w for w in lemmas if w not in STOP_WORDS]
    # If everything was a stop word (e.g. "how are you"), keep the raw lemmas.
    return filtered if filtered else lemmas


def _dice(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))


# ---------------------------------------------------------------------------
# Chatbot engine
# ---------------------------------------------------------------------------
class ChatbotEngine:
    FALLBACK_REPLIES = [
        "Sorry, I didn't quite understand that. Could you rephrase it?",
        "I'm not sure I can help with that yet. Try asking about orders, refunds, shipping or payments.",
        "Hmm, I couldn't find an answer to that. You can type 'talk to agent' to reach our support team.",
    ]
    CONTEXT_BOOST = 0.10  # small bonus for follow-up intents that match the context

    def __init__(self, intents_path=INTENTS_PATH, use_transformer=None):
        with open(intents_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.intents = {item["tag"]: item for item in data["intents"]}

        # Flatten all example patterns: (tag, original_text, token_set)
        self.samples = []
        for item in data["intents"]:
            for pattern in item["patterns"]:
                self.samples.append((item["tag"], pattern, set(preprocess(pattern))))

        if use_transformer is None:
            use_transformer = os.environ.get("USE_TRANSFORMER", "1") != "0"

        self.model = None
        self.embeddings = None
        self.method = "keyword"
        self.threshold = 0.45  # keyword (Dice) threshold

        if use_transformer:
            self._load_transformer()

        print(f"[ChatbotEngine] Matching method: {self.method} "
              f"(threshold={self.threshold}, patterns={len(self.samples)})")

    def _load_transformer(self):
        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(MODEL_NAME)
            self.embeddings = self.model.encode(
                [s[1] for s in self.samples],
                convert_to_tensor=True,
                normalize_embeddings=True,
            )
            self.method = "transformer"
            self.threshold = 0.55  # cosine similarity threshold
        except Exception as exc:  # missing package, no internet, out of memory...
            print(f"[ChatbotEngine] Transformer unavailable ({exc}). Using keyword matching.")
            self.model = None
            self.embeddings = None

    # ------------------------------------------------------------------
    def _similarities(self, text: str) -> list:
        if self.model is not None:
            from sentence_transformers import util

            query = self.model.encode(text, convert_to_tensor=True, normalize_embeddings=True)
            return util.cos_sim(query, self.embeddings)[0].tolist()

        query_tokens = set(preprocess(text))
        return [_dice(query_tokens, tokens) for _, _, tokens in self.samples]

    def predict(self, text: str, last_intent: str = None) -> dict:
        """Return {'intent', 'confidence', 'response'} for a user message."""
        scores = self._similarities(text)

        best_tag, best_score = None, 0.0
        for (tag, _, _), score in zip(self.samples, scores):
            required = self.intents[tag].get("context_filter")
            if required:
                # Follow-up intents only match when the previous intent fits.
                if last_intent not in required:
                    continue
                score += self.CONTEXT_BOOST
            if score > best_score:
                best_tag, best_score = tag, score

        if best_tag is None or best_score < self.threshold:
            return {
                "intent": "fallback",
                "confidence": round(min(best_score, 1.0), 3),
                "response": random.choice(self.FALLBACK_REPLIES),
            }

        return {
            "intent": best_tag,
            "confidence": round(min(best_score, 1.0), 3),
            "response": random.choice(self.intents[best_tag]["responses"]),
        }
