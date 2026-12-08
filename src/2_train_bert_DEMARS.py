import os
import joblib
import numpy as np
import pandas as pd
from collections import Counter
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score

# --- CONFIGURATION ---
YOUR_NAME = "DEMARS"  # <-- Remplacez par votre nom
DATA_PATH = "data/stackoverflow_posts.csv"
SAVE_DIR = f"models/dl_bert_finetuned_{YOUR_NAME}"
MODEL_NAME = "bert-base-uncased"
TOP_N_TAGS = 25
MAX_LEN = 64
BATCH_SIZE = 32
EPOCHS = 4
LR = 3e-5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class StackOverflowDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = list(texts)
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float)
        }

def load_data(filepath: str, top_n: int = 25):
    df = pd.read_csv(filepath).dropna(subset=["tag_name", "title"])
    grouped = df.groupby("post_id").agg({"title": "first", "tag_name": list}).reset_index()
    all_tags = [tag for tags in grouped["tag_name"] for tag in tags]
    top_tags = set([tag for tag, _ in Counter(all_tags).most_common(top_n)])
    grouped["filtered_tags"] = grouped["tag_name"].apply(lambda tags: [t for t in tags if t in top_tags])
    grouped = grouped[grouped["filtered_tags"].map(len) > 0].reset_index(drop=True)
    return grouped, sorted(list(top_tags))

def main():
    print(f"Utilisation du device : {device}")
    df, top_tags = load_data(DATA_PATH, TOP_N_TAGS)

    mlb = MultiLabelBinarizer(classes=top_tags)
    Y = mlb.fit_transform(df["filtered_tags"])

    X_train, X_val, y_train, y_val = train_test_split(
        df["title"], Y, test_size=0.2, random_state=42
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_dataset = StackOverflowDataset(X_train, y_train, tokenizer, MAX_LEN)
    val_dataset = StackOverflowDataset(X_val, y_val, tokenizer, MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(top_tags),
        problem_type="multi_label_classification"
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        # Validation
        model.eval()
        val_probs, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                probs = torch.sigmoid(logits).cpu().numpy()
                val_probs.append(probs)
                val_targets.append(batch["labels"].numpy())

        val_probs = np.vstack(val_probs)
        val_targets = np.vstack(val_targets)
        micro_f1 = f1_score(val_targets, (val_probs >= 0.45).astype(int), average="micro")
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {total_loss/len(train_loader):.4f} | Val Micro-F1: {micro_f1:.4f}")

    # Sauvegarde du modèle fine-tuné avec votre nom
    os.makedirs(SAVE_DIR, exist_ok=True)
    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    joblib.dump(mlb, os.path.join(SAVE_DIR, f"mlb_{YOUR_NAME}.joblib"))
    print(f"Modèle BERT sauvegardé dans : {SAVE_DIR}")

if __name__ == "__main__":
    main()