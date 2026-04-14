import argparse
import os
from typing import List
import numpy as np
from utils import load_json

class ByteTokenizer:
    def __init__(self, meta_path: str):
        self.meta = load_json(meta_path)
        self.pad_id = self.meta["pad_id"]
        self.bos_id = self.meta["bos_id"]
        self.eos_id = self.meta["eos_id"]

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = list(text.encode("utf-8", errors="ignore"))
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, tokens: List[int]) -> str:
        vals = [t for t in tokens if 0 <= t <= 255]
        return bytes(vals).decode("utf-8", errors="ignore")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--tokenizer_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    tok = ByteTokenizer(os.path.join(args.tokenizer_dir, "meta.json"))
    text = open(args.input_file, "r", encoding="utf-8", errors="ignore").read()
    data = np.array(tok.encode(text, add_bos=True, add_eos=True), dtype=np.uint16)
    split = int(len(data) * (1 - args.val_ratio))
    train_ids = data[:split]
    val_ids = data[split:]
    train_ids.tofile(os.path.join(args.output_dir, "train.bin"))
    val_ids.tofile(os.path.join(args.output_dir, "val.bin"))
    print(f"Saved train {len(train_ids)} tokens and val {len(val_ids)} tokens")

if __name__ == "__main__":
    main()
