"""Record representations.

emb : e_z = E([x; y+]) - E([x; y-]) with a frozen sentence encoder (bge-small-en-v1.5).
grad: e_z = R grad_theta l_DPO(theta; z) at a shared warmup checkpoint theta_0, using
      LoRA parameters only (LESS, Xia et al. 2024); R is a Rademacher JL projection.
"""
import numpy as np
import torch

from .model import Encoder, dpo_loss, seq_logprob


def embed_records(cfg, records, timing):
    from sentence_transformers import SentenceTransformer
    from .common import timer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = SentenceTransformer(cfg["encoder_name"], device=dev)
    st.max_seq_length = cfg["encoder_max_len"]
    pre = (lambda r: r["prompt"] + "\n\n") if cfg.get("emb_variant", "xy") == "xy" else (lambda r: "")
    texts_c = [pre(r) + r["chosen"] for r in records]
    texts_r = [pre(r) + r["rejected"] for r in records]
    with timer(timing, "encode_s"):
        ec = st.encode(texts_c, batch_size=cfg["encoder_batch"], normalize_embeddings=True, convert_to_numpy=True)
        er = st.encode(texts_r, batch_size=cfg["encoder_batch"], normalize_embeddings=True, convert_to_numpy=True)
    return (ec - er).astype(np.float32)


class RademacherProjector:
    """Implicit d x D matrix with entries +-1/sqrt(d), generated chunk by chunk from a
    fixed seed so the same R is used for every record and never stored."""

    def __init__(self, D, d, chunk, seed, dev):
        self.D, self.d, self.chunk, self.seed, self.dev = D, d, chunk, seed, dev

    def block(self, c):
        g = torch.Generator(device=self.dev)
        g.manual_seed(self.seed * 1_000_003 + c)
        n = min(self.chunk, self.D - c * self.chunk)
        b = torch.randint(0, 2, (n, self.d), generator=g, device=self.dev, dtype=torch.int8)
        return (b.float() * 2 - 1) / (self.d ** 0.5)

    def project(self, G):
        """G: (B, D) float32 on dev -> (B, d)."""
        out = torch.zeros(G.shape[0], self.d, device=self.dev)
        for c in range((self.D + self.chunk - 1) // self.chunk):
            s = c * self.chunk
            out += G[:, s: s + self.chunk] @ self.block(c)
        return out


def grad_records(cfg, model, tok, records, timing, log=print, drop_const=False):
    """Projected per-record DPO-loss gradients w.r.t. LoRA parameters (model = warmup θ0).

    drop_const=True drops the positive scalar beta * sigmoid(-margin) in front of the DPO
    gradient and returns the projection of -grad[log pi(y+|x) - log pi(y-|x)] (same sign).
    This skips the reference-model forward pass. The direction is unchanged, so it is only
    valid where vectors are compared after normalisation (sample-level cosine), not where
    they are averaged first (user means, the target's query mean)."""
    from .common import timer

    enc = Encoder(cfg, tok)
    model.eval()  # no dropout: deterministic gradient features
    params = [p for p in model.parameters() if p.requires_grad]
    D = sum(p.numel() for p in params)
    dev = params[0].device
    proj = RademacherProjector(D, cfg["proj_dim"], cfg["proj_chunk"], cfg["seed"], dev)
    out = np.zeros((len(records), cfg["proj_dim"]), dtype=np.float32)
    B = cfg["proj_batch"]
    buf = torch.zeros(B, D, device=dev, dtype=torch.float32)
    with timer(timing, "grad_s"):
        for s0 in range(0, len(records), B):
            batch = records[s0: s0 + B]
            for k, r in enumerate(batch):
                ids, att, m = enc.batch([(r["prompt"], r["chosen"]), (r["prompt"], r["rejected"])])
                if not drop_const:
                    with torch.no_grad(), model.disable_adapter():
                        ref = seq_logprob(model, ids, att, m)
                model.zero_grad(set_to_none=True)
                lp = seq_logprob(model, ids, att, m)
                if drop_const:
                    loss = -(lp[0:1] - lp[1:2])
                else:
                    loss, _ = dpo_loss(lp[0:1], lp[1:2], ref[0:1], ref[1:2], cfg["beta"])
                if not torch.isfinite(loss).all():
                    buf[k] = float("nan")  # excluded at retrieval time, counted in the log
                    continue
                loss.sum().backward()
                buf[k] = torch.cat([p.grad.reshape(-1).float() for p in params])
            with timer(timing, "project_s"):
                G = buf[: len(batch)]
                ok = torch.isfinite(G).all(1)
                P = proj.project(torch.where(ok[:, None], G, torch.zeros_like(G)))
                P[~ok] = float("nan")
                out[s0: s0 + len(batch)] = P.cpu().numpy()
            if (s0 // B) % 20 == 0:
                log(f"grads {s0 + len(batch)}/{len(records)}")
    model.zero_grad(set_to_none=True)
    bad = int((~np.isfinite(out).all(1)).sum())
    log(f"non-finite gradient rows: {bad}/{len(records)}")
    # A few non-finite rows (long sequences in bf16) are excluded at retrieval time and reported.
    # Only a systematic failure (e.g. a NaN warmup adapter, which makes every row NaN) stops the job.
    if bad > 0.5 * len(records):
        raise RuntimeError(f"{bad}/{len(records)} gradient rows non-finite: check the warmup adapter")
    return out, D
