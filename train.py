import os
import json
import torch
from datasets import load_dataset, DatasetDict

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)



MODEL_ID = "Qwen/Qwen3-8B"        
DATASET_ID = "Codemaster67/chem_mixture_tokens_100000"
HUB_MODEL_ID = None   # <-- repo the trained model is pushed to
HUB_PRIVATE = False

BATCH_SIZE = 1
GRAD_ACCUM = 1
SEQ_LENGTH = 8192                  
EPOCH = 1
EVAL_RATIO = 0.1                   

LEARNING_RATE = 5e-5
MIN_LR = 5e-6                       
WARMUP_RATIO = 0.01                  


MODEL_DTYPE = torch.bfloat16

OUTPUT_DIR = "cpt-chem-out"       
WANDB_PROJECT = "chem-cpt"
RUN_NAME = "cpt-lr5e-5-seq4096"

SOURCES = ["smiles", "fineweb", "chempile", "instruction"]


HF_TOKEN = os.environ.get("HF_TOKEN")
WANDB_API_KEY = os.environ.get("WANDB_API_KEY")



def setup_logins():
    from huggingface_hub import login, whoami
    import wandb

    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN is not set. Run: export HF_TOKEN='hf_...' (write token)")
    if not WANDB_API_KEY:
        raise RuntimeError("WANDB_API_KEY is not set. Run: export WANDB_API_KEY='...'")

    login(token=HF_TOKEN)
    print(f"Logged in to Hugging Face as: {whoami(token=HF_TOKEN)['name']}")

    wandb.login(key=WANDB_API_KEY)
    print("Logged in to wandb")



def setup_tokenizer(name):
    tokenizer = AutoTokenizer.from_pretrained(
        name,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def setup_model(name):
    model = AutoModelForCausalLM.from_pretrained(
        name,
        dtype=MODEL_DTYPE,          
        trust_remote_code=True,
    )
    model.config.use_cache = False 
    return model



def tokenize_instruction(tokenizer, text):

    messages = json.loads(text) if isinstance(text, str) else text

    messages = [m for m in messages if not (m["role"] == "system" and not m["content"].strip())]

    if "{% generation %}" in (tokenizer.chat_template or ""):
        out = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
            enable_thinking=False,
        )
        input_ids = list(out["input_ids"])
        labels = [t if m == 1 else -100 for t, m in zip(input_ids, out["assistant_masks"])]
        return input_ids, labels


    last = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
    prompt_text = tokenizer.apply_chat_template(
        messages[:last], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, enable_thinking=False
    )
    if not full_text.startswith(prompt_text):
        print("[warn] chat template prompt is not a prefix of the full chat; check labels")

    enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = enc["input_ids"]
    labels = [
        tok_id if end > len(prompt_text) else -100
        for tok_id, (start, end) in zip(input_ids, enc["offset_mapping"])
    ]
    return input_ids, labels


def tokenize_text(tokenizer, text):

    doc_end = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    if doc_end is None or doc_end == tokenizer.unk_token_id:
        doc_end = tokenizer.eos_token_id
    ids = tokenizer(text, add_special_tokens=False)["input_ids"] + [doc_end]
    chunks = [ids[i : i + SEQ_LENGTH] for i in range(0, len(ids), SEQ_LENGTH)]
    return [c for c in chunks if len(c) > 1]


def tokenize_dataset(ds, tokenizer):
    def tokenize_batch(batch):
        out = {"input_ids": [], "labels": [], "source": []}
        for text, source in zip(batch["text"], batch["source"]):
            if not text:
                continue
            if source == "instruction":
                input_ids, labels = tokenize_instruction(tokenizer, text)
                if len(input_ids) > SEQ_LENGTH:    
                    continue
                out["input_ids"].append(input_ids)
                out["labels"].append(labels)
                out["source"].append(source)
            else:
                for chunk in tokenize_text(tokenizer, text):
                    out["input_ids"].append(chunk)
                    out["labels"].append(list(chunk))
                    out["source"].append(source)
        return out

    return ds.map(tokenize_batch, batched=True, remove_columns=ds["train"].column_names)



def generate_validation_dataset(val_split):
    smiles_dataset = val_split.filter(lambda example: example["source"] == "smiles")
    general_replay = val_split.filter(lambda example: example["source"] == "fineweb")
    chemistry = val_split.filter(lambda example: example["source"] == "chempile")
    instruction = val_split.filter(lambda example: example["source"] == "instruction")

    val_sets = {
        "overall": val_split,
        "smiles_dataset": smiles_dataset,
        "general_replay": general_replay,
        "chemistry": chemistry,
        "instruction": instruction,
    }
    return {k: v.remove_columns("source") for k, v in val_sets.items() if len(v) > 0}


def print_dataset_stats(ds):
    for split in ds:
        print(f"\n[{split}]")
        for s in SOURCES:
            sub = ds[split].filter(lambda x: x["source"] == s)
            n_tok = sum(len(x) for x in sub["input_ids"])
            n_loss = sum(sum(l != -100 for l in x) for x in sub["labels"])
            print(f"  {s:12s} rows={len(sub):5d}  tokens={n_tok:7d}  loss_tokens={n_loss:7d}")



def setup_training_args():
    os.environ["WANDB_PROJECT"] = WANDB_PROJECT
    return TrainingArguments(
        output_dir=OUTPUT_DIR,
        run_name=RUN_NAME,
        report_to="wandb",

        num_train_epochs=EPOCH,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,

        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr": MIN_LR},
        warmup_steps=WARMUP_RATIO,       
        weight_decay=0.01,
        max_grad_norm=1.0,

        bf16=True,
        gradient_checkpointing=True,

        logging_steps=1,
        eval_strategy="steps",
        eval_steps=EVAL_RATIO,          
        save_strategy="no",             
        push_to_hub=False,           
        prediction_loss_only=True,
    )


def setup_trainer(model, tokenizer, train_ds, val_sets, args):
    collator = DataCollatorForSeq2Seq(
        tokenizer,
        padding="longest",               
        label_pad_token_id=-100,         
    )
    return Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,          
        eval_dataset=val_sets,           
        data_collator=collator,
        processing_class=tokenizer,
    )


def push_to_hub(trainer, tokenizer):

    if not trainer.is_world_process_zero():    
        return
    model = trainer.model
    model.config.use_cache = True              
    model.push_to_hub(HUB_MODEL_ID, private=HUB_PRIVATE, token=HF_TOKEN,
                      commit_message="CPT on chem mixture")
    tokenizer.push_to_hub(HUB_MODEL_ID, private=HUB_PRIVATE, token=HF_TOKEN,
                          commit_message="CPT on chem mixture")
    print(f"Pushed to https://huggingface.co/{HUB_MODEL_ID}")


def main():
    setup_logins()                                   

    tokenizer = setup_tokenizer(MODEL_ID)
    model = setup_model(MODEL_ID)

    ds = load_dataset(DATASET_ID)                    
    ds = DatasetDict({"train": ds["train"], "valid": ds["valid"]})
    ds = tokenize_dataset(ds, tokenizer)
    print_dataset_stats(ds)

    train_ds = ds["train"].remove_columns("source")
    val_sets = generate_validation_dataset(ds["valid"])

    args = setup_training_args()
    trainer = setup_trainer(model, tokenizer, train_ds, val_sets, args)

    trainer.evaluate()                               
    trainer.train()
    trainer.evaluate()                               

    push_to_hub(trainer, tokenizer)


if __name__ == "__main__":
    main()