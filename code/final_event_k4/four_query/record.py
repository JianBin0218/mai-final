"""Use launch.py for write and ask. Compile a full-width writer, convert or inspect on CPU."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
from fixed import D
from codec import Writer, slots, answer, decision


def inspect(m,raw):
    value = slots(m,raw)
    return dict(model=m,bytes=len(raw),dimensions=list(value.shape),dtype=str(value.dtype),
                sha256=sha256(raw).hexdigest(),reader_geometry_seconds=10.25)


def write(m,path,raw):
    receipt = inspect(m,raw)
    with path.open("xb") as f:
        f.write(raw)
    assert path.read_bytes()==raw
    return receipt


def run(args):
    m = args.model
    if args.mode=="compile":
        from full_width import FullWidthWriter
        from codec import arrays
        import numpy as np
        writer = FullWidthWriter.from_fixed(m,args.seed)
        with args.record.open("xb") as f:
            np.savez(f,**{k:v.numpy() for k,v in writer.params.items()})
        saved = FullWidthWriter(m,arrays(args.record))
        assert all(np.array_equal(v.numpy(),saved.params[k].numpy()) for k,v in writer.params.items())
        return dict(model=m,seed=args.seed,parameters=12*D[m],payload_bytes=48*D[m],
                    file_bytes=args.record.stat().st_size,sha256=sha256(args.record.read_bytes()).hexdigest())
    if args.mode=="inspect":
        return inspect(m,args.record.read_bytes())
    if args.mode=="convert":
        return write(m,args.record,Writer(m,args.seed).from_packet(args.frame.read_bytes()))
    from worker import check_guard, load_model
    check_guard()
    if args.mode=="write":
        import soundfile as sf
        info = sf.info(args.wav)
        if info.channels!=1:
            raise ValueError("Use mono audio")
        full_width = args.full_width or args.compiled is not None
        if full_width:
            if not 10.25<=info.frames/info.samplerate<=30.:
                raise ValueError("Full width expects a 10.25 to 30 second recording")
        elif abs(info.frames-10.25*info.samplerate)>.5:
            raise ValueError("Fixed requires the 10.25 second training geometry")
        if args.record.exists():
            raise FileExistsError(args.record)
        if full_width:
            from full_width import FullWidthWriter
            from codec import arrays
            if args.compiled is not None:
                if args.seed is not None:
                    raise ValueError("A compiled writer already fixes the seed")
                writer = FullWidthWriter(m,arrays(args.compiled))
            else:
                writer = FullWidthWriter.from_fixed(m,args.seed or 17)
        x = load_model(m)
        if not full_width:
            writer = Writer(m,args.seed or 17,x.device)
        raw = writer.ingest(x.audio(str(args.wav)))
        return write(m,args.record,raw)
    raw = args.record.read_bytes()
    result = inspect(m,raw)
    from four import no_reread
    x = load_model(m)
    x.audio = x.prefix = no_reread
    result["questions"] = []
    for question in args.questions:
        score = answer(x,m,raw,question,args.layout)
        result["questions"].append(dict(stem=question,yes_first=args.layout==0,
                                        scores=score.tolist(),yes=decision(score,args.layout)))
    return result


def main():
    if not __debug__:
        raise RuntimeError("Enable Python checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=D)
    action = p.add_subparsers(dest="mode",required=True)
    for k in ("inspect","compile","convert","write","ask"):
        a = action.add_parser(k)
        a.add_argument("record",type=Path)
        if k in ("convert","write"):
            a.add_argument("frame" if k=="convert" else "wav",type=Path)
        if k in ("convert","write","compile"):
            a.add_argument("--seed",type=int,default=None if k=="write" else 17,choices=(17,23,41,53,67,79))
        if k=="write":
            technique = a.add_mutually_exclusive_group()
            technique.add_argument("--full-width",action="store_true",
                                   help="Pool encoder values directly with relative quarters")
            technique.add_argument("--compiled",type=Path,metavar="NPZ",
                                   help="Use only a previously compiled full-width writer")
        if k=="ask":
            a.add_argument("questions",nargs="+")
            a.add_argument("--layout",type=int,choices=(0,1),default=0)
    print(json.dumps(run(p.parse_args()),allow_nan=False,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
