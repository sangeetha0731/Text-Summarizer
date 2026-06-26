import pandas as pd 
from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments
import re



train_df = pd.read_csv("sansum_dataset/samsum-train.csv")
val_df = pd.read_csv("sansum_dataset/samsum-validation.csv")

train_df = train_df.dropna(subset=["dialogue", "summary"])
val_df = val_df.dropna(subset=["dialogue", "summary"])

#data preprocessing
def clean_data(text):
    if pd.isna(text):
        return ""

    text = re.sub(r"\r\n", " ", str(text))
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = text.strip().lower()
    return text


train_df["dialogue"] = train_df["dialogue"].apply(clean_data)
train_df["summary"] = train_df["summary"].apply(clean_data)
val_df["dialogue"] = val_df["dialogue"].apply(clean_data)
val_df["summary"] = val_df["summary"].apply(clean_data)

#tokenizer
tokenizer = T5Tokenizer.from_pretrained("t5-small")

def tokenize(data):
   inputs = tokenizer( data["dialogue"], padding="max_length", max_length=512, truncation=True)
   targets = tokenizer(data["summary"], padding="max_length", max_length=150, truncation=True)

   inputs["labels"] = targets["input_ids"]
   return inputs

train_dataset = train_df.apply(tokenize, axis=1).to_list()
val_dataset = val_df.apply(tokenize, axis=1).to_list()

model = T5ForConditionalGeneration.from_pretrained("t5-small")

import torch

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


model.to(device)

# Training Arguments

training_args = TrainingArguments(
    output_dir = "./results",

    num_train_epochs=10,
    weight_decay=0.01,

    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,

    eval_strategy="epoch",
    save_strategy="epoch",

    warmup_steps=500
    # 0 => lr default
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset
)


# train the model
trainer.train()

model.save_pretrained("./saved_summary_model")
tokenizer.save_pretrained("./saved_summary_model")
