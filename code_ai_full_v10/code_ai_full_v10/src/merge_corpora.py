import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output_file", required=True)
    args = parser.parse_args()

    out = Path(args.output_file)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", encoding="utf-8") as g:
        for p in args.inputs:
            path = Path(p)
            if not path.exists():
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore")
            if txt.strip():
                g.write(txt)
                g.write("\n")
    print(f"Merged to {out}")

if __name__ == "__main__":
    main()
