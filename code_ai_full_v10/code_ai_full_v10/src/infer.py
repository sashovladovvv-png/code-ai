import argparse
import os
import torch

from dataset import ByteTokenizer
from model import GPT, GPTConfig

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer_dir", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    ckpt = torch.load(args.checkpoint, map_location=device)
    model_cfg = GPTConfig(**ckpt["model_config"])
    model = GPT(model_cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    tok = ByteTokenizer(os.path.join(args.tokenizer_dir, "meta.json"))
    prompt_ids = tok.encode(args.prompt, add_bos=True)
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        y = model.generate(x, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)

    print(tok.decode(y[0].tolist()))

if __name__ == "__main__":
    main()
