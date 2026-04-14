import argparse
import os
from utils import save_json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--tokenizer_dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.tokenizer_dir, exist_ok=True)
    stoi = {f"<byte:{i}>": i for i in range(256)}
    special = ["<pad>", "<bos>", "<eos>"]
    offset = 256
    for token in special:
        stoi[token] = offset
        offset += 1
    itos = {v: k for k, v in stoi.items()}
    meta = {
        "type": "byte_level",
        "vocab_size": len(stoi),
        "stoi": stoi,
        "itos": {str(k): v for k, v in itos.items()},
        "pad_id": stoi["<pad>"],
        "bos_id": stoi["<bos>"],
        "eos_id": stoi["<eos>"]
    }
    save_json(os.path.join(args.tokenizer_dir, "meta.json"), meta)
    print(f"Tokenizer saved to {args.tokenizer_dir} with vocab {len(stoi)}")

if __name__ == "__main__":
    main()
