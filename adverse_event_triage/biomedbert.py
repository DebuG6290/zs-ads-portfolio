"""Train BiomedBERT with the exact ADE article split used by the baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from .benchmark import SEED, pick_threshold, read_corpus, score_model, split_data

CHECKPOINT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"


def run(data_dir, out, checkpoint, revision, epochs, batch_size):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers import get_linear_schedule_with_warmup

    samples = read_corpus(data_dir)
    train, validation, test = split_data(samples)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, revision=revision, trust_remote_code=False, num_labels=2,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    num_updates = epochs * ((len(train) + batch_size - 1) // batch_size)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.06 * num_updates), num_training_steps=num_updates,
    )
    train_labels = samples.labels[train]
    class_weights = torch.tensor(
        len(train) / (2 * np.bincount(train_labels)), dtype=torch.float32, device=device,
    )
    random = np.random.default_rng(SEED)

    def batches(indices):
        for start in range(0, len(indices), batch_size):
            subset = indices[start:start + batch_size]
            encoded = tokenizer(
                samples.text[subset].tolist(), max_length=128, padding=True, truncation=True,
                return_tensors="pt",
            )
            batch = {name: tensor.to(device) for name, tensor in encoded.items()}
            labels = torch.as_tensor(samples.labels[subset], dtype=torch.long, device=device)
            yield batch, labels

    def probabilities(indices):
        model.eval()
        scores = []
        with torch.inference_mode():
            for batch, _ in batches(indices):
                scores.append(model(**batch).logits.softmax(dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(scores)

    best_ap, best_state, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        for batch, labels in batches(random.permutation(train)):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(**batch).logits, labels, weight=class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
        ap = float(average_precision_score(samples.labels[validation], probabilities(validation)))
        history.append({"epoch": epoch, "validation_average_precision": ap})
        print(json.dumps(history[-1]), flush=True)
        if ap > best_ap:
            best_ap = ap
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    del best_state
    validation_scores = probabilities(validation)
    threshold, validation_f1 = pick_threshold(samples.labels[validation], validation_scores)
    metrics = score_model(samples.labels[test], probabilities(test), threshold, samples.groups[test])
    metrics.update({
        "checkpoint": checkpoint, "checkpoint_revision": getattr(model.config, "_commit_hash", None) or revision,
        "device": str(device), "seed": SEED, "epochs": epochs, "batch_size": batch_size,
        "test_pairs": len(test), "validation_f1": validation_f1,
        "validation_average_precision": best_ap, "validation_history": history,
    })
    out.mkdir(parents=True, exist_ok=True)
    (out / "biomedbert_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results-bio"))
    parser.add_argument("--checkpoint", default=CHECKPOINT, help="Hugging Face ID or local model folder")
    parser.add_argument("--revision", help="Commit on the model repository to pin the checkpoint")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    print(json.dumps(run(args.data_dir, args.out, args.checkpoint, args.revision,
                         args.epochs, args.batch_size), indent=2))


if __name__ == "__main__":
    main()
