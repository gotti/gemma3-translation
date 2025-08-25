from unsloth import FastModel
from transformers import EvalPrediction
import numpy as np
import evaluate
import torch
import yaml
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str)
args = parser.parse_args()

with open(args.config, "r") as f:
    config = yaml.safe_load(f)
    config["learning_rate"] = float(config["learning_rate"]) if config["learning_rate"] is not None else 2e-5

max_seq_length = 2048

model_name = config["checkpoint_or_hub"]
load_from_checkpoint = True if model_name[0] == "." else False

if load_from_checkpoint:
    model, tokenizer = FastModel.from_pretrained(
        model_name = model_name,
        max_seq_length = max_seq_length, # Choose any for long context!
        load_in_4bit = False,  # 4 bit quantization to reduce memory
        load_in_8bit = False, # [NEW!] A bit more accurate, uses 2x memory
        full_finetuning = False, # [NEW!] We have full finetuning now!
        return_logits = True,
        # token = "hf_...", # use one if using gated models
    )
else:
    model, tokenizer = FastModel.from_pretrained(
        model_name = model_name,
        max_seq_length = max_seq_length, # Choose any for long context!
        load_in_4bit = False,  # 4 bit quantization to reduce memory
        load_in_8bit = False, # [NEW!] A bit more accurate, uses 2x memory
        full_finetuning = False, # [NEW!] We have full finetuning now!
        return_logits = True,
        # token = "hf_...", # use one if using gated models
    )

    model = FastModel.get_peft_model(
        model,
        r = 128, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj",],
        lora_alpha = 128,
        lora_dropout = 0, # Supports any, but = 0 is optimized
        bias = "none",    # Supports any, but = "none" is optimized
        # [NEW] "unsloth" uses 30% less VRAM, fits 2x larger batch sizes!
        use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
        random_state = 3407,
        use_rslora = False,  # We support rank stabilized LoRA
        loftq_config = None, # And LoftQ
    )

from unsloth.chat_templates import get_chat_template
tokenizer = get_chat_template(
    tokenizer,
    chat_template = "gemma3",
)

bleu_metric = evaluate.load("bleu")


def compute_metrics(p: EvalPrediction):
    print("in compute")
    logits, labels = p
    if isinstance(logits, tuple):
        logits = logits[0]

    if isinstance(logits, np.ndarray):
        logits = torch.from_numpy(logits)
    if isinstance(labels, np.ndarray):
        labels = torch.from_numpy(labels)

    preds = torch.argmax(logits, dim=-1)

    preds = preds.detach().cpu()
    labels = labels.detach().cpu()

    labels[labels == -100] = tokenizer.pad_token_id

    preds_list = preds.tolist()
    labels_list = labels.tolist()

    decoded_preds = tokenizer.batch_decode(preds_list, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels_list, skip_special_tokens=True)
    decoded_labels = [[label] for label in decoded_labels]

    bleu = bleu_metric.compute(predictions=decoded_preds, references=decoded_labels)

    return {
        "bleu": bleu["bleu"],
    }
def preprocess_logits_for_metrics(logits, labels):
    print("in preprocess_logits_for_metrics")
    #This is a workaround to avoid storing too many tensors that are not needed.
    pred_ids = torch.argmax(logits, dim=-1)
    return pred_ids, labels

def formatting_prompts_func(examples):
   convos = examples["conversations"]
   texts = [tokenizer.apply_chat_template(convo, tokenize = False, add_generation_prompt = False).removeprefix('<bos>') for convo in convos]
   return { "text" : texts, }

from dataload import load_dataset_with
train_dataset, eval_dataset = load_dataset_with(config["train_dataset"])

train_dataset = train_dataset.map(formatting_prompts_func, batched = True)
eval_dataset = eval_dataset.map(formatting_prompts_func, batched = True)

from trl import SFTTrainer, SFTConfig
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = train_dataset,
    eval_dataset = eval_dataset, # Can set up evaluation!
    args = SFTConfig(
        dataset_text_field = "text",
        eval_strategy = "steps",
        do_eval = True,
        eval_steps = 10,
        save_steps = 10,
        per_device_train_batch_size = config["batch_size"],
        per_device_eval_batch_size = config["batch_size"],
        gradient_accumulation_steps = 1, # Use GA to mimic batch size!
        warmup_steps = 5,
        num_train_epochs = config["epochs"], # Set this for 1 full training run.
        #max_steps = 100,
        learning_rate = 2e-5 if config["learning_rate"] is None else config["learning_rate"], # Reduce to 2e-5 for long training runs
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir="outputs",
        report_to = "none", # Use this for WandB etc
    ),
)

from unsloth.chat_templates import train_on_responses_only
trainer = train_on_responses_only(
    trainer,
    instruction_part = "<start_of_turn>user\n",
    response_part = "<start_of_turn>model\n",
)

#tokenizer.decode([tokenizer.pad_token_id if x == -100 else x for x in eval_dataset[100]["labels"]]).replace(tokenizer.pad_token, " ")

trainer_stats = trainer.train()

messages = [
    {'role': 'system','content':eval_dataset['conversations'][10][0]['content']},
    {"role" : 'user', 'content' : eval_dataset['conversations'][10][1]['content']}
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize = False,
    add_generation_prompt = True, # Must add for generation
).removeprefix('<bos>')

from transformers import TextStreamer
_ = model.generate(
    **tokenizer(text, return_tensors = "pt").to("cuda"),
    max_new_tokens = 125,
    temperature = 1, top_p = 0.95, top_k = 64,
    streamer = TextStreamer(tokenizer),
)

model.save_pretrained("lora_model-helsinki")  # Local saving
tokenizer.save_pretrained("lora_model-helsinki")
# model.push_to_hub("your_name/lora_model", token = "...") # Online saving
# tokenizer.push_to_hub("your_name/lora_model", token = "...") # Online saving
