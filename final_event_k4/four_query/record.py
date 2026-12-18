"""Write or query a four-vector record. Use launch.py for write and ask, CPU for convert and inspect."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
from fixed import D
from codec import Writer, slots, answer, decision


def inspect(m,raw):
    value = slots(m,raw)
    return dict(model=m,bytes=len(raw),dimensions=list(value.shape),dtype=str(value.dtype),
                sha256=sha256(raw).hexdigest(),seconds=10.25)


def write(m,path,raw):
    receipt = inspect(m,raw)
    with path.open("xb") as f:
        f.write(raw)
    assert path.read_bytes()==raw
    return receipt


def run(args):
    m = args.model
    if args.mode=="inspect":
        return inspect(m,args.record.read_bytes())
    if args.mode=="convert":
        return write(m,args.record,Writer(m,args.seed).from_packet(args.frame.read_bytes()))
    from worker import check_guard, load_model
    check_guard()
    if args.mode=="write":
        import soundfile as sf
        info = sf.info(args.wav)
        if abs(info.frames-10.25*info.samplerate)>.5 or info.channels!=1:
            raise ValueError("The evaluated geometry requires 10.25 seconds of mono audio")
        if args.record.exists():
            raise FileExistsError(args.record)
        x = load_model(m)
        if args.full_width:
            from full_width import FullWidthWriter
            writer = FullWidthWriter.from_fixed(m,args.seed)
        else:
            writer = Writer(m,args.seed,x.device)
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
    for k in ("inspect","convert","write","ask"):
        a = action.add_parser(k)
        a.add_argument("record",type=Path)
        if k in ("convert","write"):
            a.add_argument("frame" if k=="convert" else "wav",type=Path)
            a.add_argument("--seed",type=int,default=17,choices=(17,23,41,53,67,79))
        if k=="write":
            a.add_argument("--full-width",action="store_true",
                           help="Exploratory. Use the encoder outputs directly for keys and values")
        if k=="ask":
            a.add_argument("questions",nargs="+")
            a.add_argument("--layout",type=int,choices=(0,1),default=0)
    print(json.dumps(run(p.parse_args()),allow_nan=False,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
