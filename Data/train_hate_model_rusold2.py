
# === File: train_hate_model_rusold.py ===
# Fine-grained hate classification using RUSOLD Task 2 labels

import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import torch
import numpy as np
import evaluate
from datetime import datetime

MODEL_NAME = "bert-base-uncased"
LABELS = ["Abusive", "Normal", "Religious Hate", "Sexism", "Profane"]
ID2LABEL = {0: "Abusive", 1: "Normal", 2: "Religious Hate", 3: "Sexism", 4: "Profane"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

# === Load RUSOLD Task 2 CSV ===
df = pd.read_csv("RUSOLD_task2.csv", header=None, names=["text", "label"])

df = df[pd.to_numeric(df['label'], errors='coerce').notnull()]
df["label"] = df["label"].astype(int)

# === Train/Validation Split ===
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["text"], df["label"], test_size=0.1, stratify=df["label"], random_state=42
)

# === Tokenizer ===
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(texts):
    return tokenizer(texts, padding="max_length", truncation=True, max_length=256)

train_encodings = tokenize(train_texts.tolist())
val_encodings = tokenize(val_texts.tolist())

class HateDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = HateDataset(train_encodings, train_labels.tolist())
val_dataset = HateDataset(val_encodings, val_labels.tolist())

# === Model ===
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(ID2LABEL),
    id2label=ID2LABEL,
    label2id={v: k for k, v in ID2LABEL.items()}
)

# === Evaluation ===
accuracy = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return accuracy.compute(predictions=predictions, references=labels)


# Define some base values that we'll tune
BASE_LEARNING_RATE = 2e-5
BASE_BATCH_SIZE = 16  # Keep this small initially
BASE_NUM_EPOCHS = 5  # Start a bit higher, but use early stopping
BASE_WEIGHT_DECAY = 0.01

training_args = TrainingArguments(
    output_dir=f"./hate_model_roberta_uncased_{datetime.now().strftime('%Y%m%d_%H%M%S')}",

    # 1. Evaluation, Saving, and Logging Strategy: More Granular for Small Datasets
    # This is crucial for early stopping and fine-grained monitoring.
    eval_strategy="steps",
    save_strategy="steps",
    logging_strategy="steps",

    # Calculate steps based on your dataset size and batch size
    # 10,000 rows / 16 batch size = 625 steps per epoch
    # So, logging/evaluating every 100-200 steps is good.
    logging_steps=50,  # Log training metrics frequently
    eval_steps=200,  # Evaluate on validation set more often to catch overfitting
    save_steps=200,  # Save model checkpoints frequently

    # 2. Hyperparameters: Fine-Tune Aggressively
    learning_rate=BASE_LEARNING_RATE,  # Start with this, then tune
    per_device_train_batch_size=BASE_BATCH_SIZE,
    per_device_eval_batch_size=BASE_BATCH_SIZE * 2,  # Can be larger for eval
    num_train_epochs=BASE_NUM_EPOCHS,
    weight_decay=BASE_WEIGHT_DECAY,

    # Learning Rate Scheduler and Warmup: Essential for Transformers
    lr_scheduler_type="cosine",  # "linear" is also a good default. Cosine can sometimes be smoother.
    warmup_ratio=0.1,  # 10% of total steps for learning rate warmup
    # This helps stabilize training at the beginning.

    # 3. Early Stopping (Critically Important for Small Datasets)
    # This combination prevents overfitting by stopping training when validation performance plateaus.
    load_best_model_at_end=True,
    metric_for_best_model="f1",  # Choose your primary evaluation metric (e.g., "f1", "accuracy", "roc_auc")
    greater_is_better=True,  # Set to False if minimizing a loss (e.g., "eval_loss")
    # You'll implement the actual early stopping patience in the Trainer callback, not here directly.


    save_total_limit=2,  # Keeps only the best model and the last one. Increase if you want more checkpoints.

    # 6. Reproducibility
    seed=42,  # Set a random seed for consistent results across runs

    )

# === Trainer ===
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

trainer.train()

model.save_pretrained("hate_model")
tokenizer.save_pretrained("hate_model")
