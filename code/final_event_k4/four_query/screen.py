"""Compare text-conditioned and constant pooling on the previous development split."""
import argparse
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from worker import check_guard, load_model
from four import BUILD, Four, Direct, setup, sample, encode_stems, infer, stats
from sources import save, sha


def fit(args, x, bank, vocab, text, train, dev, blind):
    m = args.model
    tag = "blind" if blind else "current"
    root = BUILD / m / args.name / tag
    root.mkdir(parents=True, exist_ok=True)
    z, qs, labels = train
    ids = encode_stems(vocab, qs, x.device)
    dv = encode_stems(vocab, dev[1], x.device)
    truth = torch.tensor(labels, device=x.device).flatten()
    count = len(ids)
    then = time.perf_counter()
    torch.manual_seed(args.seed)
    net = Four(bank, text, z.shape[1], blind=blind, locality=args.locality).to(x.device)
    if getattr(args, "prior_only", False):
        assert blind
        net.requires_grad_(False)
        net.keys.weight.zero_()
        net.gain.requires_grad_(True)
        net.offset.requires_grad_(True)
    reader = Direct(x, vocab, z.shape[1], not args.dense)
    opt = torch.optim.AdamW([dict(params=[net.gain, net.offset], lr=args.bias_lr),
                             dict(params=[net.query, net.gate, *net.words.parameters(), *net.keys.parameters()],
                                  lr=args.lr)], betas=(0.9, 0.98), weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * math.ceil(count/args.batch),
                                                          eta_min=min(args.lr, args.bias_lr) * .12)
    layouts = torch.randint(2, (count,), device=x.device)
    log = []
    print(m, tag, vars(args), "parameters", sum(p.numel() for p in net.parameters()),
          "amplitude", net.amplitude.item(), flush=True)
    # Replications may stop at a preselected checkpoint. Keep the original LR horizon.
    limit = getattr(args, "stop_epoch", args.epochs)
    assert 1 <= limit <= args.epochs
    for ep in range(0, limit + 1):
        hits, loss_sum = 0, 0.
        if ep > 0:
            net.train()
            for j, idx in enumerate(torch.randperm(count, device=x.device).split(args.batch)):
                order = (layouts[idx] + ep - 1) % 2
                y = torch.where(truth[idx].bool(), order, 1 - order)
                opt.zero_grad(set_to_none=True)
                four = net(z[idx // 4], text[ids[idx]])
                logits = reader(four, 2 * ids[idx] + order)
                loss = F.cross_entropy(logits, y)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                scheduler.step()
                loss_sum += loss.item() * len(idx)
                hits += int((logits.argmax(-1) == y).sum())
                if j == 0 and ep == 1:
                    print("first batch", loss.item(), norm.item(), "peak MiB",
                          torch.cuda.max_memory_allocated()//2**20, flush=True)
        row = dict(epoch=ep, train=round(hits*100/count, 2), ce=round(loss_sum/count, 4))
        screen = not hasattr(args, "stop_epoch") and (ep in {0,1,2,4,args.epochs} or ep % 4 == 0)
        if ep == limit or screen:
            net.eval()
            pred = infer(net, reader, dev[0], text, dv, args.eval_batch)
            row["development"] = stats(pred)
            file = root / f"ep{ep:02d}.npz"
            np.savez_compressed(file, logits=pred)
            ckpt = root / f"ep{ep:02d}.pt"
            torch.save({k: t.detach().cpu() for k,t in net.named_parameters()}, ckpt)
            row["pred"] = sha(file)
            row["checkpoint"] = sha(ckpt)
        row["elapsed"] = round(time.perf_counter() - then, 2)
        row["peak_MiB"] = torch.cuda.max_memory_allocated()//2**20
        print(m, tag, {k:v for k,v in row.items() if k not in ("pred", "checkpoint")}, flush=True)
        log.append(row)
        save(root / "trace.json", dict(settings=vars(args), blind=blind, records=log,
                                       device=torch.cuda.get_device_name(), torch=str(torch.__version__)))


def main():
    check_guard()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("name")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=.002)
    p.add_argument("--bias-lr", type=float, default=.008)
    p.add_argument("--locality", type=float, default=4.)
    p.add_argument("--dense", action="store_true")
    p.add_argument("--extra", action="store_true", help="Add the historical ESC mixtures to training only")
    p.add_argument("--varied", action="store_true", help="Use variable-duration historical sources")
    p.add_argument("--check-cues", action="store_true", help="Compare first and current cues on earlier development groups")
    p.add_argument("--arm", choices=["both","current","blind"], default="both")
    args = p.parse_args()
    assert not args.varied or args.extra
    x = load_model(args.model)
    if args.check_cues:
        # A separate CPU process has already serialized any existing static records.
        # Check them before touching training audio, frame files or an adapter checkpoint.
        from read_fixed import dev as read_static
        for path in sorted((BUILD/args.model/"wider"/"blind").glob("files*/dev.json")):
            read_static(x,args.model,"wider",int(path.parent.name[5:]))
    if args.extra:
        from extra_packets import encode, add_training
        encode(x, args.model, args.varied)
    bank, vocab, text = setup(x, args.model)
    train, dev = [sample(args.model, name, bank) for name in ("train", "dev")]
    if args.extra:
        train = add_training(args.model, bank, train, args.varied)
        print("training records", len(train[0]), flush=True)
    for arm in ("current","blind"):
        if args.arm in ("both", arm):
            fit(args, x, bank, vocab, text, train, dev, arm == "blind")
    if args.check_cues:
        from mechanism import run
        from sources import read
        for name in dict.fromkeys(("frame","wider",args.name)):
            path = BUILD/args.model/name/"current"/"trace.json"
            if not path.is_file():
                continue
            rows = [r for r in read(path)["records"] if "development" in r and r["epoch"]]
            row = max(rows,key=lambda r:r["development"]["redirect_pair"])
            run(x,args.model,name,row["epoch"],bank,vocab,text,dev)


if __name__ == "__main__":
    main()
