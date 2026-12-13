"""Apply a fitted event-specific decoder to ONE [4, 4096] question-writer memory."""

import argparse
import numpy as np
from decoder import score_one


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", help="Path to the decoder.npz for this writer seed")
    p.add_argument("latent", help="A single question-aware memory in .npy format")
    p.add_argument(
        "question", help="Exact reader question string in the bank vocabulary"
    )
    args = p.parse_args()
    z = np.load(args.latent, allow_pickle=False)
    with np.load(args.bank, allow_pickle=False) as bank:
        if z.shape != (4, 4096) or not np.isfinite(z).all():
            p.error("expected four finite 4096-dimensional writer vectors")
        if args.question not in bank["labels"]:
            p.error("question is outside the fitted event vocabulary")
        score = score_one(bank, "ridge", args.question, z)
    print("yes" if score > 0 else "no", f"{score:.8f}")


if __name__ == "__main__":
    main()
