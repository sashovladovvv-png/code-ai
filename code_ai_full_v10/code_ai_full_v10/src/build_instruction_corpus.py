import argparse
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_file", required=True)
    args = parser.parse_args()

    src = Path(args.input_jsonl)
    out = Path(args.output_file)
    out.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with src.open("r", encoding="utf-8") as f, out.open("w", encoding="utf-8") as g:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            instruction = obj.get("instruction", "").strip()
            context = obj.get("context", "").strip()
            response = obj.get("response", "").rstrip()
            if not instruction or not response:
                continue
            parts = ["<TASK>\n", instruction, "\n"]
            if context:
                parts.extend(["<CONTEXT>\n", context, "\n"])
            parts.extend(["<CODE>\n", response, "\n<END>\n"])
            g.write("".join(parts) + "\n")
            count += 1
    print(f"Built {count} instruction samples")

if __name__ == "__main__":
    main()
