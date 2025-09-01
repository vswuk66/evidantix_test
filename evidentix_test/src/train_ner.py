"""Train a lightweight NER model for PRODUCT using weak labels.

Pipeline:
- Read URLs from URL_list.csv
- Crawl pages and extract heuristic candidate names
- Build weak BIO dataset from page text using candidates
- Fine-tune a token classification model (Roberta/XLM-R)
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import List, Tuple

from datasets import Dataset, DatasetDict
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from src.crawl import crawl
from src.preprocess import html_to_chunks_and_hints
from src.parse import extract_candidates
from src.weak_label import bio_from_text


@dataclass
class Config:
    url_csv: str = "URL_list.csv"
    output_dir: str = "models/ner-product"
    base_model: str = "xlm-roberta-base"
    max_pages_per_site: int = 30
    num_train_epochs: float = 1.0
    batch_size: int = 8
    learning_rate: float = 5e-5
    warmup_ratio: float = 0.1


def read_urls(path: str) -> List[str]:
    urls: List[str] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            u = row[0].strip()
            if u and not u.lower().startswith("max("):
                urls.append(u)
    return urls


def build_weak_examples(urls: List[str], max_pages_per_site: int) -> List[Tuple[List[str], List[str]]]:
    examples: List[Tuple[List[str], List[str]]] = []
    for url in tqdm(urls, desc="Crawling sites", unit="site"):
        pages = crawl(url, limit=max_pages_per_site)
        for u, html in tqdm(pages, desc=f"Pages for {url}", unit="page", leave=False):
            # Heuristic candidates
            candidates = extract_candidates(html, u)
            # Page text
            chunks, _ = html_to_chunks_and_hints(html, u)
            text = " ".join(chunks)
            tokens, labels = bio_from_text(text, candidates)
            if tokens and labels and len(tokens) == len(labels):
                examples.append((tokens, labels))
    return examples


def train_model(cfg: Config):
    urls = read_urls(cfg.url_csv)
    if not urls:
        raise RuntimeError(f"No URLs found in {cfg.url_csv}")

    examples = build_weak_examples(urls, cfg.max_pages_per_site)
    if not examples:
        raise RuntimeError("No weak-labeled examples built. Check URLs.")

    # Prepare datasets
    id2label = {0: "O", 1: "B-PRODUCT", 2: "I-PRODUCT"}
    label2id = {v: k for k, v in id2label.items()}

    def to_dict_batch(batch):
        return {
            "tokens": [ex[0] for ex in batch],
            "labels": [[label2id[l] for l in ex[1]] for ex in batch],
        }

    tokens_list = [ex[0] for ex in examples]
    labels_list = [[label2id[l] for l in ex[1]] for ex in examples]
    ds = Dataset.from_dict({"tokens": tokens_list, "labels": labels_list})
    # simple split
    dsd = ds.train_test_split(test_size=0.1, seed=42)
    dsd = DatasetDict(train=dsd["train"], test=dsd["test"])

    def build_with_model(model_id: str):
        tokenizer_local = AutoTokenizer.from_pretrained(model_id)

        def tokenize_align(batch):
            tokenized = tokenizer_local(
                batch["tokens"],
                is_split_into_words=True,
                truncation=True,
                padding=False,
            )
            new_labels = []
            for i, labels in enumerate(batch["labels"]):
                word_ids = tokenized.word_ids(batch_index=i)
                aligned = []
                prev_word = None
                for w_id in word_ids:
                    if w_id is None:
                        aligned.append(-100)
                    else:
                        label = labels[w_id]
                        # For subwords, propagate I- for continuity
                        if w_id != prev_word:
                            aligned.append(label)
                        else:
                            aligned.append(2 if label in (1, 2) else label)
                        prev_word = w_id
                new_labels.append(aligned)
            tokenized["labels"] = new_labels
            return tokenized

        dsd_tok_local = dsd.map(tokenize_align, batched=True, remove_columns=["tokens"]) 

        model_local = AutoModelForTokenClassification.from_pretrained(
            model_id, num_labels=3, id2label=id2label, label2id=label2id
        )
        return tokenizer_local, dsd_tok_local, model_local

    # Try preferred model, then fall back to a smaller multilingual model if download fails
    model_try_order = [cfg.base_model, "distilbert-base-multilingual-cased"]
    last_exc = None
    for model_id in model_try_order:
        try:
            tokenizer, dsd_tok, model = build_with_model(model_id)
            break
        except Exception as exc:  # noqa: BLE001 - training should continue with fallback
            last_exc = exc
            continue
    else:
        raise last_exc

    args = TrainingArguments(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        num_train_epochs=cfg.num_train_epochs,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        fp16=False,
        logging_steps=50,
        report_to=[],
    )

    data_collator = DataCollatorForTokenClassification(tokenizer)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dsd_tok["train"],
        eval_dataset=dsd_tok["test"],
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()
    os.makedirs(cfg.output_dir, exist_ok=True)
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)


if __name__ == "__main__":
    cfg = Config()
    train_model(cfg)


