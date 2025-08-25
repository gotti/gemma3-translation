
import logging
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import argparse
import random
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import get_peft_model, LoraConfig, TaskType
from datasets import load_dataset

def set_random_seeds(random_seed):
    torch.manual_seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)

import numpy as np
import evaluate

bleu = evaluate.load("bleu")

# compute_metrics は tokenizer が準備された後で定義する必要がある

def main():
    # デバイスの指定
    device = torch.device('cuda', 0)

    model_name = "unsloth/gemma-3-270m"
    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=True,
        attn_implementation="eager"
    )
    #peft_config = LoraConfig(task_type=TaskType.CAUSAL_LM, inference_mode=False, r=8, lora_alpha=32, lora_dropout=0.1)
    #model = get_peft_model(model, peft_config)
    #model.print_trainable_parameters()

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True
    )
    # トークナイザーの語彙サイズがモデルの埋め込み行列より大きい場合に備えてリサイズ
    model.resize_token_embeddings(len(tokenizer))

    # ryo0634/bsd_ja_en には en_sentence と ja_sentence 列がある
    dataset = load_dataset("ryo0634/bsd_ja_en")

    # gemma は PAD トークンが未設定の場合があるため、EOS を PAD として使う
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        # PAD トークン追加で語彙が増える可能性があるため再リサイズ
        model.resize_token_embeddings(len(tokenizer))

    def preprocess_function(examples):
        inputs = [f"英語: {en}\n日本語:" for en in examples["en_sentence"]]
        targets = examples["ja_sentence"]

        full_texts = [inp + " " + tgt for inp, tgt in zip(inputs, targets)]
        tokenized = tokenizer(full_texts, truncation=True, max_length=256, padding="max_length")

        labels = tokenized["input_ids"].copy()
        for i, inp in enumerate(inputs):
            inp_ids = tokenizer(inp, truncation=True, max_length=256)["input_ids"]
            # 入力部分は損失計算しないよう -100 に置換
            labels[i][:len(inp_ids)] = [-100] * len(inp_ids)
        tokenized["labels"] = labels
        return tokenized

    tokenized_datasets = dataset.map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names)

    def compute_metrics(eval_pred):
        """Compute BLEU score based on generated translations vs. reference Japanese sentences."""
        predictions, labels = eval_pred
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [[label.strip()] for label in decoded_labels]

        result = bleu.compute(predictions=decoded_preds, references=decoded_labels)
        return {"bleu": result["score"]}

    train_dataset = tokenized_datasets["train"]
    eval_dataset = tokenized_datasets["validation"]

    from transformers import DataCollatorWithPadding
    data_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)

    model = model.to(device)
    
    training_args = TrainingArguments(
        output_dir="./gemma-3-270m-finetuned",
        learning_rate=1e-3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        eval_strategy="epoch",
        num_train_epochs=2,
        weight_decay=0.01,
        save_strategy="epoch",
        metric_for_best_model="bleu",
        load_best_model_at_end=True,
    )
 
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # 学習開始
    trainer.train()

    # テストセットで評価
    test_results = trainer.evaluate(tokenized_datasets["test"], metric_key_prefix="test")
    print(test_results)


if __name__ == '__main__':
    main()


