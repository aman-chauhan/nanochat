"""
MoE diagnostics for the Step 4a tuning trials (base_train --moe-diag-out=path.jsonl). Off by default.

Everything here reads the model; nothing changes training. Each record is one JSON line:
  probe   at every val eval: per MoE layer, on a fixed probe batch from the val split, with the uncompiled
          model in eval mode and no grad (eval forwards don't touch the balancing counters):
            load per expert, imbalance (max/mean and CV), mean selected gate, share of gates below 0.1,
            top-1 vs top-2 score margin (raw and with the balancing bias), routed / shared output norm,
            each expert's relative contribution (mean |gate * routed_scale * expert(x)| over its tokens,
            divided by the mean over experts), dead experts (get tokens but contribute under 1% of the mean)
            and starved experts (under 0.1% of tokens), the token share they hold, route flips since the
            last probe, mean pairwise cosine of the experts' outputs on the same 256 tokens, the balancing
            bias (absmax, std) and the router weight norm.
  grads   every grad_every steps, around optimizer.step(): per parameter role (router, expert, shared,
          matrix, adamw), the gradient norm, weight norm and update-to-weight ratio.
  final   at the end: training-loss spikes (largest jump over the previous 20 steps' mean), NaNs,
          training time and peak memory.
"""
import json
import math

import torch
import torch.nn.functional as F

from nanochat.moe import MoE

DEAD_CONTRIBUTION = 0.01 # an expert contributing under 1% of the layer's mean is dead
STARVED_SHARE = 0.001    # an expert with under 0.1% of the tokens is starved
SIMILARITY_TOKENS = 256



def _grad(p):
    # fused_grad (weight_cache): routed-expert gradients sit in a main-grad buffer until the optimizer step
    return p.grad if p.grad is not None else getattr(p, "_main_grad", None)

class MoEDiag:
    def __init__(self, model, optimizer, probe_idx, path, grad_every=100):
        self.model, self.optimizer, self.path, self.grad_every = model, optimizer, path, grad_every
        self.probe_idx = probe_idx
        self.moes = [(i, b.mlp) for i, b in enumerate(model.transformer.h) if isinstance(b.mlp, MoE)]
        self.prev_selection = {}
        self.losses = []
        self.snapshot = None
        open(path, "w").close()

    def _write(self, record):
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")

    # --- probe -------------------------------------------------------------------------------------------
    @torch.no_grad()
    def probe(self, step, val_bpb=None):
        captured = {}
        hooks = [moe.register_forward_pre_hook(lambda mod, args, i=i: captured.__setitem__(i, args[0].detach()))
                 for i, moe in self.moes]
        was_training = self.model.training
        self.model.eval()
        try:
            self.model(self.probe_idx)
        finally:
            for h in hooks:
                h.remove()
            self.model.train(was_training)
        layers = [self._layer(i, moe, captured[i]) for i, moe in self.moes]
        record = dict(kind="probe", step=step, val_bpb=val_bpb, layers=layers, summary=self._summary(layers))
        self._write(record)
        return record

    def _layer(self, i, moe, x):
        r = moe.router
        x = x.reshape(-1, x.shape[-1])
        T, E, K = x.shape[0], r.num_experts, r.top_k
        scores = r.scores(x)                                              # (T, E) fp32
        biased = scores + r.expert_bias
        selected = torch.topk(biased, k=K, dim=-1).indices                # (T, K)
        gates = scores.gather(-1, selected)                               # (T, K)
        load = torch.bincount(selected.view(-1), minlength=E).float() / (T * K)
        top2_raw = torch.topk(scores, k=min(2, E), dim=-1).values
        top2_biased = torch.topk(biased, k=min(2, E), dim=-1).values
        # Routed output per (token, slot), expert by expert (the probe is small, so a loop is fine)
        w_up, w_down = moe.experts.w_up, moe.experts.w_down
        routed = torch.zeros(T, x.shape[-1], device=x.device, dtype=torch.float32)
        contrib = torch.zeros(E, device=x.device)
        for e in range(E):
            tok, slot = (selected == e).nonzero(as_tuple=True)
            if tok.numel() == 0:
                continue
            y = F.relu(x[tok] @ w_up[e].to(x.dtype).T).square() @ w_down[e].to(x.dtype).T
            y = y.float() * (gates[tok, slot] * moe.routed_scale).unsqueeze(-1)
            routed.index_add_(0, tok, y)
            contrib[e] = y.norm(dim=-1).mean()
        shared = moe.shared_expert(x).float()
        rel = contrib / contrib.mean().clamp(min=1e-30)
        starved = load < STARVED_SHARE
        dead = (~starved) & (rel < DEAD_CONTRIBUTION)
        # Pairwise similarity of the experts' (ungated) outputs on the same tokens
        xs = x[:SIMILARITY_TOKENS]
        outs = torch.stack([F.relu(xs @ w_up[e].to(xs.dtype).T).square() @ w_down[e].to(xs.dtype).T for e in range(E)]).float()
        outs = F.normalize(outs, dim=-1)                                  # (E, n, D)
        cos = torch.einsum("and,bnd->abn", outs, outs).mean(-1)          # (E, E)
        off = ~torch.eye(E, dtype=torch.bool, device=x.device)
        sim = cos[off].mean().item() if E > 1 else float("nan")
        prev = self.prev_selection.get(i)
        flips = (prev != selected).any(-1).float().mean().item() if prev is not None and prev.shape == selected.shape else None
        self.prev_selection[i] = selected
        return dict(
            layer=i,
            load=[round(v, 5) for v in load.tolist()],
            imbalance_max_over_mean=(load.max() / load.mean()).item(),
            imbalance_cv=(load.std() / load.mean()).item(),
            mean_gate=[round(v, 5) for v in [gates[selected == e].mean().item() if (selected == e).any() else 0.0 for e in range(E)]],
            low_gate_share=(gates < 0.1).float().mean().item(),
            margin_raw=(top2_raw[:, 0] - top2_raw[:, -1]).mean().item(),
            margin_biased=(top2_biased[:, 0] - top2_biased[:, -1]).mean().item(),
            routed_shared_ratio=(routed.norm(dim=-1).mean() / shared.norm(dim=-1).mean().clamp(min=1e-30)).item(),
            contribution=[round(v, 5) for v in rel.tolist()],
            dead=int(dead.sum()), starved=int(starved.sum()),
            unused_share=load[dead | starved].sum().item(),
            flips=flips, similarity=sim,
            bias_absmax=r.expert_bias.abs().max().item(), bias_std=r.expert_bias.std().item(),
            router_norm=r.gate.weight.float().norm().item(),
        )

    @staticmethod
    def _summary(layers):
        if not layers:
            return {}
        mean = lambda k: sum(l[k] for l in layers) / len(layers)
        flips = [l["flips"] for l in layers if l["flips"] is not None]
        return dict(
            max_imbalance=max(l["imbalance_max_over_mean"] for l in layers),
            mean_cv=mean("imbalance_cv"),
            dead_experts=sum(l["dead"] for l in layers), starved_experts=sum(l["starved"] for l in layers),
            unused_share_max=max(l["unused_share"] for l in layers),
            routed_shared_min=min(l["routed_shared_ratio"] for l in layers), routed_shared_mean=mean("routed_shared_ratio"),
            low_gate_share=mean("low_gate_share"), margin_raw=mean("margin_raw"), margin_biased=mean("margin_biased"),
            flips=sum(flips) / len(flips) if flips else None, similarity=mean("similarity"),
            bias_absmax=max(l["bias_absmax"] for l in layers),
        )

    # --- gradients and updates ---------------------------------------------------------------------------
    def _roles(self):
        out = {}
        for g in self.optimizer.param_groups:
            out.setdefault(g.get("role", "adamw"), []).extend(p for p in g["params"])
        return out

    @torch.no_grad()
    def before_step(self, step):
        if step % self.grad_every:
            self.snapshot = None
            return
        self.snapshot = (step, {role: [p.detach().clone() for p in ps] for role, ps in self._roles().items()},
                         {role: math.sqrt(sum(g.float().pow(2).sum().item() for g in map(_grad, ps) if g is not None))
                          for role, ps in self._roles().items()})

    @torch.no_grad()
    def after_step(self):
        if self.snapshot is None:
            return
        step, before, grad_norms = self.snapshot
        roles = {}
        for role, ps in self._roles().items():
            w = math.sqrt(sum(p.float().pow(2).sum().item() for p in ps))
            d = math.sqrt(sum((p.float() - b.float()).pow(2).sum().item() for p, b in zip(ps, before[role])))
            roles[role] = dict(grad_norm=grad_norms[role], weight_norm=w, update_ratio=d / max(w, 1e-30))
        self._write(dict(kind="grads", step=step, roles=roles))
        self.snapshot = None

    # --- training loss and the end ---------------------------------------------------------------------
    def on_train_loss(self, loss):
        self.losses.append(loss)

    def finish(self, training_minutes, peak_mib):
        spike = 0.0
        for t in range(50, len(self.losses)):
            window = self.losses[t - 20:t]
            spike = max(spike, self.losses[t] / (sum(window) / len(window)) - 1)
        nan = any(not math.isfinite(v) for v in self.losses)
        self._write(dict(kind="final", loss_spike=spike, nan=nan, training_minutes=training_minutes, peak_mib=peak_mib,
                         steps=len(self.losses)))
