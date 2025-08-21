import logging
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import argparse
import random
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import get_peft_model, LoraConfig, TaskType
from datasets import load_dataset

special_tokens = {
    "additional_special_tokens": [
        "<gemma-trans from-lang=en>",
        "<gemma-trans from-lang=ja>",
        "<gemma-trans to-lang=en>",
        "<gemma-trans to-lang=ja>"
    ]
}

def set_random_seeds(random_seed):
    torch.manual_seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)

import numpy as np
import evaluate

metric = evaluate.load("sacrebleu")

prefix = "<gemma-trans from-lang=en> "
source_lang = "en_sentence"
target_lang = "ja_sentence"



def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)

def postprocess_text(preds, labels):
    preds = [pred.strip() for pred in preds]
    labels = [label.strip() for label in labels]
    return preds, labels


def main():
    # デバイスの指定
    device = torch.device('cuda', 0)

    model_name = "google/gemma-3-270m"
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        attn_implementation="eager"  # Gemma3 推奨設定
    )
    #peft_config = LoraConfig(task_type=TaskType.CAUSAL_LM, inference_mode=False, r=8, lora_alpha=32, lora_dropout=0.1)
    #model = get_peft_model(model, peft_config)
    #model.print_trainable_parameters()

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True
    )

    tokenizer.add_special_tokens(special_tokens)

    #tokenizer = gm.text.Gemma3Tokenizer(
    #    custom_tokens={
    #        0: "<gemma-trans from-lang=en>",
    #        1: "<gemma-trans to-lang=ja>",
    #    },
    #)
    # pad_token が未定義の場合は eos_token を使う
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    model.resize_token_embeddings(len(tokenizer))

    max_seq_length = 512  # 追加: シーケンス長を 256 に固定

    def preprocess_function(examples):
        model_inputs = {"input_ids": [], "labels": []}

        for src, tgt in zip(examples[source_lang], examples[target_lang]):
            prompt_ids = tokenizer(
                f"<gemma-trans from-lang=en> {src}\n<gemma-trans to-lang=ja> ",
                add_special_tokens=False
            ).input_ids
            target_ids = tokenizer(
                tgt, add_special_tokens=False
            ).input_ids + [tokenizer.eos_token_id]

            input_ids = prompt_ids + target_ids
            labels    = [-100]*len(prompt_ids) + target_ids

            # 長すぎる場合は切り詰め
            if len(input_ids) > max_seq_length:
                input_ids = input_ids[:max_seq_length]
                labels    = labels[:max_seq_length]

            # パディング
            padding_len = max_seq_length - len(input_ids)
            input_ids += [tokenizer.pad_token_id] * padding_len
            labels    += [-100] * padding_len

            model_inputs["input_ids"].append(input_ids)
            model_inputs["labels"].append(labels)

        return model_inputs
   
    # ryo0634/bsd_ja_en have en_sentence and ja_sentence columns
    # and train, validation, test splits
    dataset = load_dataset("ryo0634/bsd_ja_en")

    # データセットのトークナイズと分割
    tokenized_datasets = dataset.map(preprocess_function, batched=True)
    train_dataset = tokenized_datasets["train"]
    eval_dataset = tokenized_datasets["validation"]
    test_dataset = tokenized_datasets["test"]
    from transformers import default_data_collator
    data_collator = default_data_collator

    model = model.to(device)
    
    training_args = TrainingArguments(
        output_dir="./gemma-3-270m-finetuned",
        learning_rate=2e-5,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        num_train_epochs=2,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        bf16=True,
    )
 
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()

    trainer.evaluate()

    trainer.save_model("./gemma-3-270m-finetuned")


if __name__ == '__main__':
    with torch.cuda.profiler.profile(), torch.autograd.profiler.emit_nvtx():
        main()



