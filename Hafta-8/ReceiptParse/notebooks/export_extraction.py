import inspect
import textwrap
from pathlib import Path

pipeline_functions = [
    parse_llm_output,
    normalize_amount,
    validate_financial_consistency,
    make_review_decision,
    process_receipt_output,
    extract_receipt,
]

for function in pipeline_functions:
    for dependency in inspect.getclosurevars(function).globals.values():
        if (
            inspect.isfunction(dependency)
            and dependency.__module__ == extract_receipt.__module__
            and dependency not in pipeline_functions
        ):
            pipeline_functions.append(dependency)

module_code = '''import os
import json
import re
import copy
import math
import pandas as pd

from copy import deepcopy
from pathlib import Path
from decimal import Decimal, InvalidOperation
from pydantic import ValidationError
from typing import Any, Optional, Literal

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.schemas import ReceiptDocument

project_dir = Path(__file__).resolve().parent.parent
configs_dir = project_dir / "configs"

llm = ChatOllama(
    model="qwen2.5:7b",
    temperature=0,
    seed=42,
    num_ctx=4096,
    num_predict=1024
)

with open(configs_dir / "receipt_schema_v1_1.json", encoding="utf-8") as file:
    receipt_schema = json.load(file)

receipt_schema_text = json.dumps(receipt_schema, indent=2, ensure_ascii=False)
'''

for name in (
    "example_1_input", "example_1_output", "example_2_input", "example_2_output",
    "few_shot_system_prompt", "human_prompt"
):
    value = globals()[name]
    if not isinstance(value, str):
        raise TypeError(f"{name}: string bekleniyor")
    module_code += f"\n{name} = {value!r}\n"

module_code += '''

few_shot_prompt_template = ChatPromptTemplate.from_messages([
    ("system", few_shot_system_prompt),
    ("human", human_prompt)
])

str_chain = few_shot_prompt_template | llm | StrOutputParser()
'''

for function in pipeline_functions:
    module_code += "\n\n" + textwrap.dedent(inspect.getsource(function)) + "\n"

extraction_path = Path(project_dir) / "src" / "extraction.py"
compile(module_code, str(extraction_path), "exec")
extraction_path.write_text(module_code, encoding="utf-8")
print("Created:", extraction_path)
