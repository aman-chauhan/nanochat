"""
Held-out val_bpb (Step 4c): score final checkpoints on one training shard that no run read, with the same loader and
evaluate_bpb as base_train's validation. The usual validation shard is also the one Step 4a tuned MoE's settings on,
so this is the comparison's check against selection bias.

Refuses a shard that any given checkpoint trained on: each checkpoint's meta holds its data seed and its loader
position, which give the shards it read (in their shuffled order, if --data-seed was set).

Example (8 GPUs):
    torchrun --standalone --nproc_per_node=8 -m scripts.heldout_eval --model-tags=d24_dense,d24_moe
"""
import os
import json
import random
import argparse
import nanochat.dataloader as dataloader
from nanochat.dataset import list_parquet_files
from nanochat.common import compute_init, compute_cleanup, print0, autodetect_device_type, get_base_dir
from nanochat.checkpoint_manager import load_model, find_last_step
from nanochat.tokenizer import get_token_bytes
from nanochat.loss_eval import evaluate_bpb


def shards_read(meta, train_paths):
    """The training shards a run read, from its checkpoint's meta: all of them after a first epoch."""
    seed = meta["user_config"].get("data_seed", -1)
    state = meta["dataloader_state_dict"]
    paths = list(train_paths)
    if seed >= 0:
        random.Random(seed).shuffle(paths) # as _document_batches
    return set(paths) if state["epoch"] > 1 else set(paths[:state["pq_idx"] + 1])


def main():
    parser = argparse.ArgumentParser(description="val_bpb on a training shard no given run read")
    parser.add_argument("--model-tags", type=str, required=True, help="comma-separated base checkpoint tags")
    parser.add_argument("--shard", type=int, default=-1, help="index into the training shards (-1 = the last one no run read)")
    parser.add_argument("--eval-tokens", type=int, default=80*524288, help="as base_train's default")
    parser.add_argument("--device-batch-size", type=int, default=32)
    parser.add_argument("--device-type", type=str, default="")
    args = parser.parse_args()

    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(args.device_type or autodetect_device_type())
    tags = args.model_tags.split(",")
    paths = list_parquet_files()
    train_paths = paths[:-1]
    checkpoints_dir = os.path.join(get_base_dir(), "base_checkpoints")
    metas = {}
    for tag in tags:
        d = os.path.join(checkpoints_dir, tag)
        with open(os.path.join(d, f"meta_{find_last_step(d):06d}.json")) as f:
            metas[tag] = json.load(f)
    read = set().union(*(shards_read(m, train_paths) for m in metas.values()))
    unread = [p for p in train_paths if p not in read]
    assert unread, "every training shard was read by some run"
    shard = unread[-1] if args.shard < 0 else train_paths[args.shard]
    assert shard not in read, f"{os.path.basename(shard)} was read in training by: " + \
        ", ".join(t for t, m in metas.items() if shard in shards_read(m, train_paths))
    print0(f"Held-out shard: {os.path.basename(shard)} ({len(unread)} of {len(train_paths)} training shards unread by {', '.join(tags)})")

    dataloader.list_parquet_files = lambda **kw: [shard] # the "val" split is the last file listed: now the held-out shard
    token_bytes = get_token_bytes(device=device)
    results = {}
    for tag in tags:
        model, tokenizer, meta = load_model("base", device, phase="eval", model_tag=tag)
        T = meta["model_config"]["sequence_len"]
        steps = args.eval_tokens // (args.device_batch_size * T * ddp_world_size) # as base_train
        loader = dataloader.tokenizing_distributed_data_loader_bos_bestfit(tokenizer, args.device_batch_size, T, "val", device=device)
        results[tag] = evaluate_bpb(model, loader, steps, token_bytes)
        print0(f"{tag}: held-out val_bpb {results[tag]:.6f} (step {meta['step']}, {steps * args.device_batch_size * T * ddp_world_size:,} tokens)")
        del model
    compute_cleanup()


if __name__ == "__main__":
    main()
