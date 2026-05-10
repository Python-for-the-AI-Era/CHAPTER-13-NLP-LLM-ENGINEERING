from transformers import (
    pipeline, AutoTokenizer, AutoModelForSequenceClassification,
    AutoModelForCausalLM, AutoModelForTokenClassification,
    Trainer, TrainingArguments, DataCollatorWithPadding,
    EarlyStoppingCallback
)
from datasets import load_dataset, Dataset

# ── Pipeline API ──────────────────────────────────────────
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

# ── Tokenizer ─────────────────────────────────────────────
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

# ── Fine-tuning with Trainer ──────────────────────────────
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