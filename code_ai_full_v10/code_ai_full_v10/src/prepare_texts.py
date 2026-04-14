import argparse
import os
from pathlib import Path

ALLOWED_EXTENSIONS = {".py", ".md", ".txt", ".json", ".yaml", ".yml"}

def collect_files(input_dir: Path):
    for root, _, files in os.walk(input_dir):
        for name in files:
            path = Path(root) / name
            if path.suffix.lower() in ALLOWED_EXTENSIONS:
                yield path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_file", required=True)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output_file.open("w", encoding="utf-8") as out:
        for path in collect_files(input_dir):
            text = path.read_text(encoding="utf-8", errors="ignore")
            if not text.strip():
                continue
            out.write(f"\n# FILE: {path.as_posix()}\n")
            out.write(text)
            out.write("\n\n")
            count += 1
    print(f"Wrote {count} files to {output_file}")

if __name__ == "__main__":
    main()
