# CHAPTER 13 — NLP & LLM ENGINEERING

A comprehensive collection of Python NLP and LLM engineering examples covering spaCy, NLTK, Hugging Face Transformers, and modern LLM applications.

## 📁 Project Structure

```
CHAPTER 13 — NLP & LLM ENGINEERING/
├── spacy_nltk.py              # spaCy and NLTK fundamentals
├── huggingface_complete.py    # Hugging Face Transformers and fine-tuning
├── langchain_rag.py          # LangChain and RAG applications
└── README.md                  # This file
```

## 🚀 Features

### Traditional NLP
- **spaCy**: Industrial-strength NLP with pipelines and custom components
- **NLTK**: Classic toolkit for tokenization, stemming, and sentiment analysis
- **Text Processing**: Tokenization, lemmatization, POS tagging, NER

### Modern NLP
- **Hugging Face**: Pre-trained models, tokenizers, and fine-tuning
- **Transformers**: Classification, generation, NER, QA, and summarization
- **Model Training**: Trainer API, data collation, and optimization

### LLM Engineering
- **LangChain**: Chain composition and RAG (Retrieval-Augmented Generation)
- **Vector Databases**: Embeddings and similarity search
- **Production Patterns**: Efficient inference and deployment

## 📋 Usage Examples

### spaCy & NLTK (`spacy_nltk.py`)
```python
import spacy, nltk

# spaCy models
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

# Custom pipeline component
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

# Batch processing — efficient, multiprocessing
docs = list(nlp.pipe(texts, batch_size=50, n_process=4))

# Disable components you don't need
with nlp.select_pipes(disable=["ner", "lemmatizer"]):
    docs = list(nlp.pipe(texts))   # faster if you only need tokenization

# NLTK — classic toolkit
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
```

### Hugging Face Transformers (`huggingface_complete.py`)
```python
from transformers import (
    pipeline, AutoTokenizer, AutoModelForSequenceClassification,
    AutoModelForCausalLM, AutoModelForTokenClassification,
    Trainer, TrainingArguments, DataCollatorWithPadding,
    EarlyStoppingCallback
)
from datasets import load_dataset, Dataset

# Pipeline API
clf  = pipeline("text-classification", model="distilbert-base-uncased-finetuned-sst-2-english")
gen  = pipeline("text-generation", model="gpt2", device=0)
ner  = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
qa   = pipeline("question-answering")
summ = pipeline("summarization", model="facebook/bart-large-cnn")
emb  = pipeline("feature-extraction", model="sentence-transformers/all-MiniLM-L6-v2")

clf(["I love this!", "Terrible."])
gen("Once upon a time", max_new_tokens=100, do_sample=True,
    temperature=0.7, top_p=0.9, repetition_penalty=1.1)
qa(question="What is SOS mode?", context=docs_text)
summ(long_text, max_length=130, min_length=30, do_sample=False)

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
enc = tokenizer(
    text, text_pair=text2,
    max_length=512, truncation=True,
    padding="max_length",          # "longest" for batch efficiency
    return_tensors="pt",
)
enc.input_ids, enc.attention_mask
tokenizer.decode(enc.input_ids[0], skip_special_tokens=True)
tokenizer.batch_encode_plus(texts, padding=True, truncation=True)

# Fine-tuning with Trainer
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=2)

args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    warmup_ratio=0.1,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    fp16=True,                         # mixed precision training
    gradient_accumulation_steps=4,    # simulate larger batch
    report_to="none",
)
trainer = Trainer(
    model=model, args=args,
    train_dataset=train_ds, eval_dataset=val_ds,
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
)
trainer.train()
trainer.push_to_hub("username/my-model")  # upload to HF Hub
```

### LangChain & RAG (`langchain_rag.py`)
```python
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS, Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA, ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.llms import HuggingFaceHub, OpenAI
from langchain.prompts import PromptTemplate

# Embeddings and Vector Store
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Document processing
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
)
documents = text_splitter.split_documents(raw_documents)

# Vector store for retrieval
vectorstore = FAISS.from_documents(documents, embeddings)
# Or Chroma for persistent storage
# vectorstore = Chroma.from_documents(documents, embeddings, persist_directory="./chroma_db")

# RAG Chain
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

qa_chain = RetrievalQA.from_chain_type(
    llm=HuggingFaceHub(repo_id="google/flan-t5-large"),
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

# Query
result = qa_chain("What is the emergency protocol?")
result["result"]      # answer
result["source_documents"]  # retrieved chunks

# Conversational RAG with memory
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

convo_chain = ConversationalRetrievalChain.from_llm(
    llm=OpenAI(),
    retriever=retriever,
    memory=memory,
    return_source_documents=True
)

# Custom prompt template
template = """
Use the following context to answer the question.
If you don't know the answer, say "I don't know".

Context: {context}

Question: {question}

Answer:"""
prompt = PromptTemplate(
    template=template,
    input_variables=["context", "question"]
)

# Chain composition
from langchain.chains import SimpleSequentialChain

summarize_chain = load_summarize_chain(llm, chain_type="stuff")
qa_chain = RetrievalQA.from_chain_type(llm, chain_type="stuff", retriever=retriever)

combined_chain = SimpleSequentialChain(
    chains=[summarize_chain, qa_chain],
    verbose=True
)
```

## 🛠️ Requirements

### Core NLP Libraries
- **spaCy**: `pip install spacy`
- **NLTK**: `pip install nltk`
- **Hugging Face**: `pip install transformers datasets torch`
- **LangChain**: `pip install langchain faiss-cpu chromadb`

### Models and Data
```bash
# spaCy models
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_lg
python -m spacy download en_core_web_trf

# NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger'); nltk.download('vader_lexicon')"
```

### Development
- **jupyter**: `pip install jupyterlab`
- **matplotlib**: `pip install matplotlib`
- **seaborn**: `pip install seaborn`
- **pandas**: `pip install pandas`

## 📚 Learning Objectives

This codebase demonstrates:

1. **Traditional NLP**: Tokenization, POS tagging, NER, and text processing
2. **Modern NLP**: Pre-trained transformers and fine-tuning
3. **Vector Embeddings**: Text representation and similarity search
4. **RAG Systems**: Retrieval-augmented generation for LLMs
5. **Chain Composition**: Building complex NLP workflows
6. **Production Patterns**: Efficient inference and deployment
7. **Model Training**: Fine-tuning with Trainer API

## 🔧 Getting Started

1. Install core dependencies:
   ```bash
   pip install spacy nltk transformers datasets torch
   pip install langchain faiss-cpu chromadb sentence-transformers
   pip install jupyterlab matplotlib seaborn pandas
   ```

2. Download models and data:
   ```bash
   python -m spacy download en_core_web_sm en_core_web_lg en_core_web_trf
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('vader_lexicon')"
   ```

3. Run individual examples:
   ```bash
   python spacy_nltk.py
   python huggingface_complete.py
   python langchain_rag.py
   ```

4. Start Jupyter for interactive experimentation:
   ```bash
   jupyter lab
   ```

## 📖 Best Practices Covered

- **Pipeline Architecture**: Modular and reusable NLP components
- **Model Selection**: Choosing appropriate models for different tasks
- **Efficient Processing**: Batch processing and component disabling
- **Custom Components**: Extending spaCy pipelines with custom logic
- **Fine-tuning**: Proper training setup and evaluation
- **Vector Search**: Efficient retrieval with embeddings
- **Memory Management**: Conversation history and context

## 🚀 Advanced Topics

- **Transformer Models**: BERT, GPT, and specialized architectures
- **Custom Training**: Fine-tuning on domain-specific data
- **Vector Databases**: FAISS, Chroma, and persistent storage
- **Chain Engineering**: Complex prompt composition and routing
- **Production Deployment**: Model serving and optimization
- **Multilingual NLP**: Cross-lingual models and processing

## 🤝 Contributing

This is an educational repository. Feel free to:
- Add more NLP techniques and models
- Improve fine-tuning examples
- Add more chain compositions
- Update documentation with additional use cases
- Share deployment and optimization strategies

---

*Part of a larger educational series on Python NLP and AI engineering.*

