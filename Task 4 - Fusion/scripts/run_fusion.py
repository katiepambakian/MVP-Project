#!/usr/bin/env python
import argparse
import ast
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

torch.set_num_threads(4)

from gsfusion import RUNS, experiment as X, train as TR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--train-split", default="train", help="train (1200 objects) or another training split file")
    ap.add_argument("--train-limit", type=int, default=None, help="training objects per category")
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--probe-every", type=int, default=4, help="epochs between validation probes")
    ap.add_argument("overrides", nargs="*", help="TrainConfig fields, key=value")
    args = ap.parse_args()

    defaults = TR.TrainConfig()
    kw = {}

    for o in args.overrides:
        k, v = o.split("=", 1)

        if isinstance(getattr(defaults, k), str):
            kw[k] = v
        else:
            kw[k] = ast.literal_eval(v)

    cfg = TR.TrainConfig(name=args.name, **kw)

    out_dir = os.path.join(RUNS, args.name)
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "log.txt"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log(f"config: {cfg.to_dict()}")

    t0 = time.time()
    use_tokens = cfg.tokens != "none"
    use_surf = cfg.w_distill > 0 or cfg.w_feat > 0

    train, _ = X.get_split(args.train_split, args.train_limit, tokens=use_tokens, surf=use_surf)
    val, val_data = X.get_split("val", need_data=True, tokens=use_tokens)
    log(f"{len(train)} training objects, {len(val)} validation objects (loaded in {time.time() - t0:.0f}s)")

    torch.manual_seed(cfg.seed)
    net = TR.build_model(cfg)

    probe = X.make_probe(cfg, val)
    info = TR.train(net, train, cfg, log=log, probe=probe, probe_every=args.probe_every)
    TR.save(net, cfg, os.path.join(out_dir, "model.pt"), train_seconds=info["seconds"])

    del train
    torch.cuda.empty_cache()

    modes = ("carve", "head")
    if args.no_refine:
        modes = ()

    res = X.evaluate(net, cfg, val, val_data, modes=modes, log=log)

    res["summary"]["train_seconds"] = info["seconds"]
    res["summary"]["config"] = cfg.to_dict()

    with open(os.path.join(out_dir, "val.json"), "w") as f:
        json.dump(res["summary"], f, indent=1)


if __name__ == "__main__":
    main()
