"""Fine-tune a BERT-family model for news/social tension classification.

Needs a GPU for comfort (a CPU works for distilbert in ~20-40 min) and internet access to
download the base model once.

    pip install -r requirements-nlp.txt
    python -m app.nlp.finetune_bert --base distilbert-base-uncased --out ./models/news_bert
    # multilingual / Hinglish-friendly:
    python -m app.nlp.finetune_bert --base bert-base-multilingual-cased --out ./models/news_bert

Training data: the simulator's labelled corpus by default. To use real annotated posts, pass
--csv with columns text,label (labels must be among LABELS). Evaluation always reports scores on
held-out template phrasing, the same test the TF-IDF model is judged by, so the two are comparable.
Once ./models/news_bert exists, the platform picks it up automatically.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="distilbert-base-uncased")
    ap.add_argument("--out", default=os.path.join(os.getenv("MODEL_DIR", "./models"), "news_bert"))
    ap.add_argument("--csv", default=None, help="optional real labelled data: text,label")
    ap.add_argument("--n", type=int, default=8000, help="synthetic training examples")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback, Trainer, TrainingArguments, set_seed)

    from app.nlp.classifier import evaluate
    from app.simulator.news import LABELS, labelled_corpus

    set_seed(args.seed)
    l2i = {l: i for i, l in enumerate(LABELS)}
    X, y = labelled_corpus(args.n, seed=11)
    if args.csv:
        import pandas as pd
        df = pd.read_csv(args.csv)
        df = df[df.label.isin(LABELS)]
        X, y = X + df.text.tolist(), y + df.label.tolist()
    Xv, yv = labelled_corpus(1000, seed=5, heldout=True, noise=0.0)

    tok = AutoTokenizer.from_pretrained(args.base)
    enc = lambda b: tok(b["text"], truncation=True, max_length=args.max_len)  # noqa: E731
    tr = Dataset.from_dict({"text": X, "label": [l2i[v] for v in y]}).map(enc, batched=True)
    va = Dataset.from_dict({"text": Xv, "label": [l2i[v] for v in yv]}).map(enc, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=l2i)

    def metrics(p):
        from sklearn.metrics import f1_score
        pred = np.argmax(p.predictions, axis=-1)
        return {"accuracy": float((pred == p.label_ids).mean()), "macro_f1": float(f1_score(p.label_ids, pred, average="macro"))}

    targs = TrainingArguments(
        output_dir=args.out + "_ckpt", num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch, per_device_eval_batch_size=64, weight_decay=0.01,
        warmup_ratio=0.1, eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="macro_f1", save_total_limit=1, fp16=torch.cuda.is_available(),
        logging_steps=50, report_to=[], seed=args.seed,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=tr, eval_dataset=va, tokenizer=tok,
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)

    from transformers import pipeline as hf_pipeline
    clf = hf_pipeline("text-classification", model=args.out, tokenizer=args.out, truncation=True)
    res = evaluate(lambda texts: [r["label"] for r in clf(texts, batch_size=64)])
    with open(os.path.join(args.out, "eval.json"), "w") as f:
        json.dump({"base": args.base, **{k: v for k, v in res.items() if k != "report"}}, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "report"}, indent=2))


if __name__ == "__main__":
    main()
