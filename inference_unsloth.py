from unsloth import FastModel
import torch
max_seq_length = 2048

model, tokenizer = FastModel.from_pretrained(
    model_name = "./outputs/checkpoint-10",
    max_seq_length = max_seq_length, # Choose any for long context!
    load_in_4bit = False,  # 4 bit quantization to reduce memory
    load_in_8bit = False, # [NEW!] A bit more accurate, uses 2x memory
    full_finetuning = False, # [NEW!] We have full finetuning now!
    # token = "hf_...", # use one if using gated models
)

example_texts = [
    "I am a student",
    "I am a student at the University of Tokyo.",
    "I am a student at the University of Electro-Communications.",
    "We now add LoRA adapters so we only need to update a small amount of parameters!",
    "Don't Decay the Learning Rate, Increase the Batch Size.",
    "At least 11 people were killed Dec. 26 and 27 in neighborhood gang turf fights between drug dealers at shantytown \"morro da Mineira\" (Miner Hill) in the Catumbi neighborhood of Rio de Janeiro, Brazil.",
    "Over the past decade, our lives have changed through technology, with many working from home, and Sydney has gained an impressive network of metro and light rail systems.",
]

for text in example_texts:
    messages = [
        {'role': 'system','content': "translate below to Japanese"},
        {"role" : 'user', 'content' : text}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize = False,
        add_generation_prompt = True, # Must add for generation
    ).removeprefix('<bos>')

    outputs = model.generate(
        **tokenizer(text, return_tensors = "pt").to("cuda"),
        max_new_tokens = 125,
        temperature = 1, top_p = 0.95, top_k = 64,
        no_repeat_ngram_size = 2,
        do_sample = True,
        num_return_sequences = 10,
        num_beams = 10,
        eos_token_id = tokenizer.eos_token_id or tokenizer.pad_token_id,
    )

    for output in outputs:
        str = tokenizer.decode(output, skip_special_tokens = False)
        print(str)
        print("-"*100)


# model.push_to_hub("your_name/lora_model", token = "...") # Online saving
# tokenizer.push_to_hub("your_name/lora_model", token = "...") # Online saving
