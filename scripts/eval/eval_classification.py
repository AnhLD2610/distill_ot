"""
Classification evaluation for distilled models on TREC and AG News.
Supports multi-GPU data-parallel evaluation.

Usage:
    # Single GPU (default)
    python scripts/eval/eval_classification.py \
        --model-path model_hub/tinyllama/tinyllama-1.1b-3T \
        --dataset trec \
        --data-path data/classification/test_trec.jsonl

    # Multi-GPU (e.g. 4 GPUs)
    python scripts/eval/eval_classification.py \
        --model-path model_hub/tinyllama/tinyllama-1.1b-3T \
        --dataset trec \
        --data-path data/classification/test_trec.jsonl \
        --num-gpus 4

    # Evaluate LoRA checkpoint
    python scripts/eval/eval_classification.py \
        --model-path model_hub/tinyllama/tinyllama-1.1b-3T \
        --peft-path outputs/.../epoch6_step642_... \
        --dataset trec \
        --data-path data/classification/test_trec.jsonl

    # Evaluate on AG News
    python scripts/eval/eval_classification.py \
        --model-path model_hub/tinyllama/tinyllama-1.1b-3T \
        --peft-path outputs/.../epoch6_step642_... \
        --dataset agnews \
        --data-path data/classification/test_agnews.jsonl

    # Both datasets at once
    python scripts/eval/eval_classification.py \
        --model-path model_hub/tinyllama/tinyllama-1.1b-3T \
        --peft-path outputs/.../epoch6_step642_... \
        --dataset all \
        --trec-path data/classification/test_trec.jsonl \
        --agnews-path data/classification/test_agnews.jsonl
"""

import argparse
import json
import os
import re
import torch
import torch.multiprocessing as mp
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from collections import defaultdict


# ============================================================
# Dataset configs
# ============================================================

TREC_LABELS = {
    0: "Abbreviation", "0": "Abbreviation", "ABBR": "Abbreviation",
    1: "Entity", "1": "Entity", "ENTY": "Entity",
    2: "Description", "2": "Description", "DESC": "Description",
    3: "Human", "3": "Human", "HUM": "Human",
    4: "Location", "4": "Location", "LOC": "Location",
    5: "Numeric", "5": "Numeric", "NUM": "Numeric",
}

AGNEWS_LABELS = {
    1: "World", "1": "World",
    2: "Sports", "2": "Sports",
    3: "Business", "3": "Business",
    4: "Sci/Tech", "4": "Sci/Tech",
}

TREC_PROMPT_TEMPLATE = """Document classification task. Classify the following question into one of these categories: Abbreviation, Entity, Description, Human, Location, Numeric.

Question: {text}

Let's think step by step.
Category:"""

AGNEWS_PROMPT_TEMPLATE = """Document classification task. Classify the following news article into one of these categories: World, Sports, Business, Sci/Tech.

Title: {title}
Description: {description}

Let's think step by step.
Category:"""


# ============================================================
# Data loading
# ============================================================

def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def prepare_trec(samples):
    """Prepare TREC samples → (prompt, gold_label_name)."""
    items = []
    for s in samples:
        prompt = TREC_PROMPT_TEMPLATE.format(text=s["text"])
        gold = TREC_LABELS[s["coarse_label"]]
        items.append({"prompt": prompt, "gold": gold, "gold_id": s["coarse_label"]})
    return items


def prepare_agnews(samples):
    """Prepare AG News samples → (prompt, gold_label_name)."""
    items = []
    for s in samples:
        prompt = AGNEWS_PROMPT_TEMPLATE.format(
            title=s["title"], description=s["description"]
        )
        gold = AGNEWS_LABELS[s["label"]]
        items.append({"prompt": prompt, "gold": gold, "gold_id": s["label"]})
    return items


# ============================================================
# Model loading
# ============================================================

def load_model_on_device(model_path, peft_path, device):
    """Load model and tokenizer onto a specific device."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": device},
        trust_remote_code=True,
    )

    if peft_path:
        model = PeftModel.from_pretrained(model, peft_path)
        model = model.merge_and_unload()

    model.eval()
    return model, tokenizer


def load_model(args):
    """Load model with device_map='auto' (single-GPU / model-parallel fallback)."""
    print(f"Loading tokenizer from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print(f"Loading model from {args.model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    if args.peft_path:
        print(f"Loading LoRA adapter from {args.peft_path}")
        model = PeftModel.from_pretrained(model, args.peft_path)
        model = model.merge_and_unload()

    model.eval()
    return model, tokenizer


# ============================================================
# Inference
# ============================================================

def parse_label(generated_text, valid_labels):
    """Extract predicted label from generated text."""
    generated_text = generated_text.strip()
    # Try exact match first (case-insensitive)
    for label in valid_labels:
        if generated_text.lower().startswith(label.lower()):
            return label

    # Try partial match
    for label in valid_labels:
        if label.lower() in generated_text.lower():
            return label

    # Return raw text if no match
    return generated_text


@torch.no_grad()
def evaluate_classification(model, tokenizer, items, valid_labels, batch_size=16, max_new_tokens=256, desc="Evaluating"):
    """Run classification and return accuracy + predictions."""
    correct = 0
    total = 0
    predictions = []

    for i in tqdm(range(0, len(items), batch_size), desc=desc):
        batch = items[i : i + batch_size]
        prompts = [item["prompt"] for item in batch]

        inputs = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=512
        ).to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy for classification
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )

        # Decode only new tokens
        for j, (inp_ids, out_ids) in enumerate(zip(inputs["input_ids"], outputs)):
            new_tokens = out_ids[len(inp_ids):]
            generated = tokenizer.decode(new_tokens, skip_special_tokens=True)
            pred_label = parse_label(generated, valid_labels)
            gold_label = batch[j]["gold"]

            is_correct = pred_label.lower() == gold_label.lower()
            correct += int(is_correct)
            total += 1

            predictions.append({
                "prompt": batch[j]["prompt"][:100] + "...",
                "gold": gold_label,
                "pred": pred_label,
                "raw_output": generated.strip()[:50],
                "correct": is_correct,
            })

    accuracy = correct / total if total > 0 else 0
    return accuracy, predictions


# ============================================================
# Multi-GPU worker
# ============================================================

def gpu_worker(rank, num_gpus, model_path, peft_path, items, valid_labels, batch_size, result_queue):
    """Worker function: loads model on assigned GPU, evaluates its data shard."""
    device = f"cuda:{rank}"
    print(f"  [GPU {rank}] Loading model on {device}...")
    model, tokenizer = load_model_on_device(model_path, peft_path, device)

    # Split data into shards
    shard = items[rank::num_gpus]
    print(f"  [GPU {rank}] Processing {len(shard)} samples...")

    _, predictions = evaluate_classification(
        model, tokenizer, shard, valid_labels,
        batch_size=batch_size, desc=f"GPU-{rank}"
    )

    # Put results in queue
    result_queue.put((rank, predictions))

    # Free memory
    del model
    torch.cuda.empty_cache()


def evaluate_multi_gpu(num_gpus, model_path, peft_path, items, valid_labels, batch_size):
    """Run evaluation across multiple GPUs using multiprocessing."""
    mp.set_start_method("spawn", force=True)
    result_queue = mp.Queue()

    processes = []
    for rank in range(num_gpus):
        p = mp.Process(
            target=gpu_worker,
            args=(rank, num_gpus, model_path, peft_path, items, valid_labels, batch_size, result_queue),
        )
        p.start()
        processes.append(p)

    # Collect results
    all_predictions = {}
    for _ in range(num_gpus):
        rank, preds = result_queue.get()
        all_predictions[rank] = preds

    for p in processes:
        p.join()

    # Merge predictions in original order (interleaved sharding: rank::num_gpus)
    merged = []
    max_shard_len = max(len(v) for v in all_predictions.values())
    for i in range(max_shard_len):
        for rank in range(num_gpus):
            if i < len(all_predictions[rank]):
                merged.append(all_predictions[rank][i])

    correct = sum(1 for p in merged if p["correct"])
    accuracy = correct / len(merged) if merged else 0
    return accuracy, merged


# ============================================================
# Main
# ============================================================

def run_eval_on_dataset(model, tokenizer, dataset_name, data_path, batch_size, num_gpus=1, model_path=None, peft_path=None):
    print(f"\n{'='*60}")
    print(f"  Evaluating on: {dataset_name.upper()}")
    print(f"  Data: {data_path}")
    print(f"  GPUs: {num_gpus}")
    print(f"{'='*60}")

    samples = load_jsonl(data_path)
    print(f"  Loaded {len(samples)} samples")

    if dataset_name == "trec":
        items = prepare_trec(samples)
        valid_labels = list(set(TREC_LABELS.values()))
    elif dataset_name == "agnews":
        items = prepare_agnews(samples)
        valid_labels = list(set(AGNEWS_LABELS.values()))
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    if num_gpus > 1:
        print(f"  Using {num_gpus} GPUs for data-parallel evaluation")
        accuracy, predictions = evaluate_multi_gpu(
            num_gpus, model_path, peft_path, items, valid_labels, batch_size
        )
    else:
        accuracy, predictions = evaluate_classification(
            model, tokenizer, items, valid_labels, batch_size=batch_size
        )

    print(f"\n  Accuracy: {accuracy*100:.2f}% ({int(accuracy*len(items))}/{len(items)})")

    # Show some examples
    print(f"\n  Sample predictions:")
    for p in predictions[:5]:
        status = "✓" if p["correct"] else "✗"
        print(f"    {status} Gold={p['gold']:15s} Pred={p['pred']:15s} Raw=\"{p['raw_output']}\"")

    # Per-class accuracy
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    for p in predictions:
        class_total[p["gold"]] += 1
        if p["correct"]:
            class_correct[p["gold"]] += 1

    print(f"\n  Per-class accuracy:")
    for label in sorted(class_total.keys()):
        acc = class_correct[label] / class_total[label] if class_total[label] > 0 else 0
        print(f"    {label:15s}: {acc*100:6.2f}% ({class_correct[label]}/{class_total[label]})")

    return accuracy, predictions


def main():
    parser = argparse.ArgumentParser(description="Classification evaluation")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--peft-path", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="all", choices=["agnews", "all"])
    parser.add_argument("--data-path", type=str, default=None, help="Path for single dataset mode")
    parser.add_argument("--trec-path", type=str, default=None)
    parser.add_argument("--agnews-path", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-gpus", type=int, default=8, help="Number of GPUs for data-parallel eval")
    parser.add_argument("--output-dir", type=str, default=None, help="Save predictions to this dir")
    args = parser.parse_args()

    # Clamp num_gpus to available
    available_gpus = torch.cuda.device_count()
    if args.num_gpus > available_gpus:
        print(f"  Warning: requested {args.num_gpus} GPUs but only {available_gpus} available. Using {available_gpus}.")
        args.num_gpus = available_gpus
    if args.num_gpus < 1:
        args.num_gpus = 1

    # Only load model in main process for single-GPU mode
    model, tokenizer = None, None
    if args.num_gpus == 1:
        model, tokenizer = load_model(args)

    results = {}

    if args.dataset in ["trec", "all"]:
        path = args.data_path if args.dataset == "trec" else args.trec_path
        if path:
            acc, preds = run_eval_on_dataset(
                model, tokenizer, "trec", path, args.batch_size,
                num_gpus=args.num_gpus, model_path=args.model_path, peft_path=args.peft_path,
            )
            results["trec"] = {"accuracy": acc, "predictions": preds}

    if args.dataset in ["agnews", "all"]:
        path = args.data_path if args.dataset == "agnews" else args.agnews_path
        if path:
            acc, preds = run_eval_on_dataset(
                model, tokenizer, "agnews", path, args.batch_size,
                num_gpus=args.num_gpus, model_path=args.model_path, peft_path=args.peft_path,
            )
            results["agnews"] = {"accuracy": acc, "predictions": preds}

    # Summary
    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    for ds, r in results.items():
        print(f"  {ds.upper():10s}: {r['accuracy']*100:.2f}%")

    # Save results
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        for ds, r in results.items():
            out_path = os.path.join(args.output_dir, f"classification_{ds}.json")
            with open(out_path, "w") as f:
                json.dump({"accuracy": r["accuracy"], "predictions": r["predictions"]}, f, indent=2, ensure_ascii=False)
            print(f"  Saved {ds} results to {out_path}")


if __name__ == "__main__":
    main()
