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

    model_name = "./gemma-3-270m-finetuned/checkpoint-20000"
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

    prompt = "<gemma-trans from-lang=en> The annotations themselves have minimal overhead and only capture information when executed with nsys.  <gemma-trans to-lang=ja> "

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    outputs = model.generate(
        input_ids,
        max_new_tokens=128,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    print(tokenizer.decode(outputs[0], skip_special_tokens=False))



if __name__ == '__main__':
    with torch.cuda.profiler.profile(), torch.autograd.profiler.emit_nvtx():
        main()



