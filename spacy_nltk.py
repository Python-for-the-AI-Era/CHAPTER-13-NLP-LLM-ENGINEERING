import spacy, nltk

# ── spaCy models ──────────────────────────────────────────
nlp = spacy.load("en_core_web_sm")      # small, fast
nlp = spacy.load("en_core_web_lg")      # large, with vectors
nlp = spacy.load("en_core_web_trf")     # transformer-based, most accurate

doc = nlp("Hila launched Vaultryn in Lagos last year.")

# Tokens
for tok in doc:
    tok.text, tok.lemma_, tok.pos_, tok.tag_, tok.dep_
    tok.is_stop, tok.is_alpha, tok.is_digit, tok.ent_type_
    tok.head.text       # syntactic parent token
    [c.text for c in tok.children]   # syntactic children

# Named entities
for ent in doc.ents:
    ent.text, ent.label_, ent.start_char, ent.end_char
# Labels: PERSON, ORG, GPE, LOC, DATE, MONEY, PRODUCT, EVENT

# Noun chunks (phrases)
for chunk in doc.noun_chunks:
    chunk.text, chunk.root.dep_, chunk.root.head.text

# Semantic similarity — requires lg/md models with vectors
doc1 = nlp("emergency alert")
doc2 = nlp("safety notification")
doc1.similarity(doc2)    # cosine similarity

# ── Custom pipeline component ─────────────────────────────
from spacy.language import Language

@Language.component("emergency_detector")
def emergency_detector(doc):
    DANGER = {"emergency", "sos", "help", "danger", "urgent"}
    doc.set_extension("is_emergency", default=False, force=True)
    doc._.is_emergency = any(t.lower_ in DANGER for t in doc)
    return doc

nlp.add_pipe("emergency_detector", last=True)
doc = nlp("Please help, it is an emergency!")
doc._.is_emergency    # True

# Batch — efficient, multiprocessing
docs = list(nlp.pipe(texts, batch_size=50, n_process=4))

# disable components you do not need
with nlp.select_pipes(disable=["ner", "lemmatizer"]):
    docs = list(nlp.pipe(texts))   # faster if you only need tokenization

# ── NLTK — classic toolkit ────────────────────────────────
from nltk.tokenize import word_tokenize, sent_tokenize, TweetTokenizer
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk import pos_tag, ne_chunk

stop = set(stopwords.words("english"))
tokens = [w for w in word_tokenize(text) if w.lower() not in stop]
lemma = WordNetLemmatizer()
lemma.lemmatize("running", pos="v")   # "run"
pos_tag(tokens)                          # [("word", "NN"), ...]
sia = SentimentIntensityAnalyzer()
sia.polarity_scores(text)               # {neg, neu, pos, compound}