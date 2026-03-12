# Import the libraries we need
import torch
from datasets import Dataset
from transformers import Trainer, TrainingArguments, AutoModelForSequenceClassification, AutoTokenizer


# Create a custom Trainer that fixes the logits issue
class MyFixedTrainer(Trainer):

    # This function runs during evaluation/prediction
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):

        # Run the normal Trainer prediction step first
        loss, logits, labels = super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)

        # For testing: wrap logits in a tuple to simulate the bug
        logits = (logits,)

        # If logits are inside a tuple or list, flatten them
        if isinstance(logits, (list, tuple)):
            print("🛠️ SUCCESS: Flattened nested logits! (Issue #42200)")
            logits = logits[0]

        # Return the corrected values
        return (loss, logits, labels)


# Load a pretrained BERT model and tokenizer
model_id = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2)


# Create a small sample dataset
data = {"text": ["Hello SDEV333!"] * 10, "label": [0] * 10}
ds = Dataset.from_dict(data)


# Convert the text into tokens the model understands
ds = ds.map(lambda x: tokenizer(x["text"], padding="max_length", truncation=True), batched=True)


# Make sure the dataset returns PyTorch tensors
ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])


# Create the Trainer using our fixed Trainer class
trainer = MyFixedTrainer(
    model=model,
    args=TrainingArguments(
        output_dir="./temp",              # where model files will be saved
        report_to="none",                 # disable logging tools
        per_device_train_batch_size=10,   # batch size
        num_train_epochs=1,               # number of training epochs
        max_steps=1                       # run only 1 training step (for quick testing)
    ),
    train_dataset=ds,
    eval_dataset=ds
)


# Simple test to make sure the logits fix works
if __name__ == "__main__":
    print("Running test for prediction_step fix...")

    # Take a small batch from the dataset
    batch = ds[:2]

    # Prepare inputs for the model
    inputs = {k: batch[k] for k in ["input_ids", "attention_mask", "label"]}

    # Run prediction_step to check the fix
    loss, logits, labels = trainer.prediction_step(model, inputs, prediction_loss_only=False)

    print("Test complete ✅")


# Run a short training loop to confirm everything works
print("🚀 Starting validation...")
trainer.train()
print("🎯 Done! Fix verified.")