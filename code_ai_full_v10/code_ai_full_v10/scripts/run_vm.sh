#!/usr/bin/env bash
set -e
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/prepare_texts.py --input_dir data/raw --output_file data/processed/corpus.txt
python src/build_instruction_corpus.py --input_jsonl data/instructions/coding_tasks_5500.jsonl --output_file data/processed/instruction_corpus.txt
python src/merge_corpora.py --inputs data/processed/corpus.txt data/processed/instruction_corpus.txt --output_file data/processed/full_corpus.txt
python src/tokenizer_train.py --input_file data/processed/full_corpus.txt --tokenizer_dir tokenizer
python src/dataset.py --input_file data/processed/full_corpus.txt --tokenizer_dir tokenizer --output_dir data/processed
python src/train.py --config configs/free_gpu.json
