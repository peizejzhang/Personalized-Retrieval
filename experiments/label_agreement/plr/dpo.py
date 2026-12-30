"""Minimal LoRA DPO trainer. The reference policy is the same model with the adapter
disabled, so no second copy of the weights is needed."""
import math
import random

import torch

from .model import Encoder, dpo_loss, seq_logprob


@torch.no_grad()
def ref_logprobs(model, enc, records, micro):
    """Reference log-probs (adapter off) for chosen/rejected of each record."""
    out = []
    was = model.training
    model.eval()
    with model.disable_adapter():
        for s in range(0, len(records), micro):
            b = records[s: s + micro]
            ids, att, m = enc.batch([(r["prompt"], r["chosen"]) for r in b] + [(r["prompt"], r["rejected"]) for r in b])
            lp = seq_logprob(model, ids, att, m).float().cpu()
            out += list(zip(lp[: len(b)].tolist(), lp[len(b):].tolist()))
    model.train(was)
    return out


def train(cfg, model, tok, records, seed, log=print):
    """Train LoRA adapter with DPO on records. Same hyperparameters for every method."""
    enc = Encoder(cfg, tok)
    micro, per_step = cfg["micro_pairs"], cfg["pairs_per_step"]
    if cfg.get("grad_checkpointing"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    refs = ref_logprobs(model, enc, records, micro)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    steps_per_epoch = math.ceil(len(records) / per_step)
    total = steps_per_epoch * cfg["epochs"]
    warm = max(1, int(cfg["warmup_ratio"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    rng = random.Random(seed)
    idx = list(range(len(records)))
    model.train()
    step, hist, skipped = 0, [], []
    for ep in range(cfg["epochs"]):
        rng.shuffle(idx)
        for s0 in range(0, len(idx), per_step):
            chunk = idx[s0: s0 + per_step]
            opt.zero_grad(set_to_none=True)
            tot_loss, tot_acc = 0.0, 0.0
            for m0 in range(0, len(chunk), micro):
                b = chunk[m0: m0 + micro]
                ids, att, msk = enc.batch([(records[i]["prompt"], records[i]["chosen"]) for i in b]
                                          + [(records[i]["prompt"], records[i]["rejected"]) for i in b])
                lp = seq_logprob(model, ids, att, msk)
                rc = torch.tensor([refs[i][0] for i in b], device=lp.device)
                rr = torch.tensor([refs[i][1] for i in b], device=lp.device)
                loss, margin = dpo_loss(lp[: len(b)], lp[len(b):], rc, rr, cfg["beta"])
                if not torch.isfinite(loss).all():
                    # never backprop a NaN/inf loss: it would poison the LoRA weights
                    skipped.append(dict(step=step + 1, rids=[records[i].get("rid") for i in b],
                                        policy=lp.detach().float().cpu().tolist(), ref=[refs[i] for i in b]))
                    log(f"WARNING non-finite loss, skipping micro-batch {skipped[-1]}")
                    continue
                (loss.sum() / len(chunk)).backward()
                tot_loss += loss.sum().item()
                tot_acc += (margin > 0).float().sum().item()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(gn):
                log(f"WARNING non-finite grad norm at step {step + 1}, skipping update")
                skipped.append(dict(step=step + 1, grad_norm="non-finite"))
                opt.zero_grad(set_to_none=True)
            else:
                opt.step()
            sched.step()
            step += 1
            hist.append(dict(step=step, epoch=ep, loss=tot_loss / len(chunk), acc=tot_acc / len(chunk)))
            if step % 10 == 0 or step == total:
                log(f"step {step}/{total} loss {hist[-1]['loss']:.4f} train_acc {hist[-1]['acc']:.3f}")
    if cfg.get("grad_checkpointing"):
        model.gradient_checkpointing_disable()
    model.eval()
    bad = [n for n, p in model.named_parameters() if p.requires_grad and not torch.isfinite(p).all()]
    if bad:
        raise RuntimeError(f"LoRA weights became non-finite after training: {bad[:5]}")
    if skipped:
        log(f"skipped {len(skipped)} micro-batches/steps with non-finite values")
    hist.append(dict(skipped=skipped))
    return hist


@torch.no_grad()
def pair_accuracy(cfg, model, tok, records):
    """Implicit-reward accuracy on (training) pairs after training: fraction of pairs where
    beta * [(log pi - log ref)(y+) - (log pi - log ref)(y-)] > 0."""
    enc = Encoder(cfg, tok)
    micro = max(1, cfg["eval_batch"] // 2)
    refs = ref_logprobs(model, enc, records, micro)
    model.eval()
    margins = []
    for s in range(0, len(records), micro):
        b = records[s: s + micro]
        ids, att, m = enc.batch([(r["prompt"], r["chosen"]) for r in b] + [(r["prompt"], r["rejected"]) for r in b])
        lp = seq_logprob(model, ids, att, m).float().cpu()
        for k in range(len(b)):
            rc, rr = refs[s + k]
            margins.append(float((lp[k] - rc) - (lp[len(b) + k] - rr)))
    mg = torch.tensor(margins)
    return dict(train_pair_acc=float((mg > 0).float().mean()), train_pair_n=len(margins),
                train_nonfinite=int((~torch.isfinite(mg)).sum()))
