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

file_error = None

if args.file is not None:

    try:
        document_text = Path(args.file).read_text(encoding="utf-8")

    except FileNotFoundError:
        file_error = "FILE_NOT_FOUND"

    except (OSError, UnicodeError):
        file_error = "FILE_READ_ERROR"

else:
    document_text = args.text

if file_error is not None:

    result = {
        "status": "REQUIRES_REVIEW",
        "requires_review": True,
        "json_valid": False,
        "schema_valid": False,
        "financial_status": "NOT_VERIFIABLE",
        "data": None,
        "review_reasons": [file_error]
    }

else:

    result = extract_receipt(document_text)

print(json.dumps(
    result,
    indent=2,
    ensure_ascii=False,
    default=str
))