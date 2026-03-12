import torch
import time
from datasets import load_dataset
from transformers import Trainer, TrainingArguments, AutoModelForCausalLM, AutoTokenizer

# ----------------------------
# SETTINGS
# ----------------------------
USE_FIX = True  # Toggle to False to see the slowdown/crash
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct" 

# ----------------------------
# The Solution: MyTrainer
# ----------------------------
class MyTrainer(Trainer):
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        # 1. Run the standard prediction
        loss, logits, labels = super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)
        
        if USE_FIX:
            # FIX 1: Strip 'past_key_values' (The memory leak source)
            if isinstance(logits, (list, tuple)):
                logits = logits[0]
            # FIX 2: Argmax here to prevent the massive NumPy array allocation
            if logits is not None:
                logits = logits.argmax(dim=-1)
        
        return loss, logits, labels

# 1. Load Model & Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True
)

# 2. Load the full SST-2 validation set (872 rows)
print("📥 Loading SST-2 validation set...")
eval_ds = load_dataset("glue", "sst2", split="validation")
# Dynamically select the whole dataset (Fixes the IndexError)
eval_ds = eval_ds.select(range(len(eval_ds)))

def tokenize(batch):
    tokens = tokenizer(batch["sentence"], truncation=True, padding="max_length", max_length=64)
    # Align labels with input_ids for CausalLM evaluation
    tokens["labels"] = [ids.copy() for ids in tokens["input_ids"]]
    return tokens

eval_ds = eval_ds.map(tokenize, batched=True)
eval_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

# 3. Compute Metrics
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    
    # Handle raw logits if fix is False
    if not USE_FIX and predictions is not None:
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        import numpy as np
        predictions = np.argmax(predictions, axis=-1)
    
    acc = (predictions == labels).mean()
    return {"accuracy": float(acc)}

# 4. Trainer Initialization
trainer = MyTrainer(
    model=model,
    args=TrainingArguments(
        output_dir="./test_results",
        per_device_eval_batch_size=8,
        report_to="none",
        remove_unused_columns=False
    ),
    eval_dataset=eval_ds,
    compute_metrics=compute_metrics
)

if __name__ == "__main__":
    mode = "FIXED" if USE_FIX else "BROKEN"
    print(f"🚀 Starting evaluation in {mode} mode (872 rows)...")
    
    start_time = time.time()
    try:
        results = trainer.evaluate()
        duration = time.time() - start_time
        print(f"\n✅ Done in {duration:.2f} seconds.")
        print(f"Results: {results}")
    except Exception as e:
        print(f"\n❌ CRASHED: {e}")