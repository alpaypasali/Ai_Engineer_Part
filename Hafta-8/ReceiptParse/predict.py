import argparse
import json
from pathlib import Path

from src.extraction import extract_receipt

parser = argparse.ArgumentParser(
    description="ReceiptParse - Receipt Information Extraction"
)

group = parser.add_mutually_exclusive_group(required=True)
group.add_argument("--text", type=str)
group.add_argument("--file", type=str)

args = parser.parse_args()

if args.file is not None:
    document_text = Path(args.file).read_text(encoding="utf-8")
else:
    document_text = args.text

result = extract_receipt(document_text)
print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
