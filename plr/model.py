"""Model loading, tokenization and sequence log-probabilities for LoRA DPO."""
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_tokenizer(cfg):
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base(cfg):
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    if device() == "mps" and cfg.get("mps_bf16", False):
        dtype = torch.bfloat16
    m = AutoModelForCausalLM.from_pretrained(cfg["model_name"], dtype=dtype)
    m.to(device())
    m.config.use_cache = False
    return m


def add_lora(cfg, base, adapter_path=None, trainable=True):
    if adapter_path:
        return PeftModel.from_pretrained(base, adapter_path, is_trainable=trainable)
    lc = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                    target_modules=cfg["lora_targets"], task_type="CAUSAL_LM")
    return get_peft_model(base, lc)


class Encoder:
    """Turns (prompt, response) into token ids with a response mask (chat template)."""

    def __init__(self, cfg, tok):
        self.tok, self.cfg = tok, cfg
        self._cache = {}

    def prompt_ids(self, prompt):
        if prompt not in self._cache:
            ids = self.tok.apply_chat_template([{"role": "user", "content": prompt}],
                                               add_generation_prompt=True, tokenize=True)
            if hasattr(ids, "keys"):
                ids = ids["input_ids"]
            ids = list(ids)
            mp = self.cfg["max_prompt_len"]
            self._cache[prompt] = ids[-mp:] if len(ids) > mp else ids  # keep the end (gen prompt)
        return self._cache[prompt]

    def encode(self, prompt, response):
        p = self.prompt_ids(prompt)
        r = self.tok(response, add_special_tokens=False)["input_ids"][: self.cfg["max_resp_len"] - 1]
        r = r + [self.tok.convert_tokens_to_ids("<|im_end|>")]
        return p + r, len(p)

    def batch(self, pairs):
        """pairs: list of (prompt, response) -> padded tensors + response mask (on labels)."""
        enc = [self.encode(p, r) for p, r in pairs]
        L = max(len(ids) for ids, _ in enc)
        pad = self.tok.pad_token_id
        ids = torch.full((len(enc), L), pad, dtype=torch.long)
        att = torch.zeros((len(enc), L), dtype=torch.long)
        lab_mask = torch.zeros((len(enc), L), dtype=torch.bool)
        for k, (x, pl) in enumerate(enc):
            ids[k, : len(x)] = torch.tensor(x)
            att[k, : len(x)] = 1
            lab_mask[k, pl: len(x)] = True
        return ids, att, lab_mask


def seq_logprob(model, ids, att, lab_mask):
    """Sum of log p(response tokens | prefix), one value per sequence."""
    dev = next(model.parameters()).device
    ids, att, lab_mask = ids.to(dev), att.to(dev), lab_mask.to(dev)
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
    tgt, m = ids[:, 1:], lab_mask[:, 1:]
    out = []
    for k in range(ids.shape[0]):  # per sequence keeps the fp32 log-softmax small
        lg = logits[k][m[k]].float()
        out.append((lg.gather(-1, tgt[k][m[k]].unsqueeze(-1)).squeeze(-1) - torch.logsumexp(lg, -1)).sum())
    return torch.stack(out)


def dpo_loss(policy_c, policy_r, ref_c, ref_r, beta):
    margin = beta * ((policy_c - ref_c) - (policy_r - ref_r))
    return -F.logsigmoid(margin), margin
