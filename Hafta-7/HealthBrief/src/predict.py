import json
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, set_seed


PROMPT = "Summarize the following biomedical research article in plain language for a general audience:\n\n"
BASE_MODEL = "google/flan-t5-small"
BASE_REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
ADAPTER_PATH = "models/healthbrief_best_adapter"
GENERATION_C = {
    "max_length": 256,
    "max_new_tokens": None,
    "num_beams": 1,
    "repetition_penalty": 1.0,
    "no_repeat_ngram_size": 3,
    "do_sample": False,
    "forced_eos_token_id": None
}


def prepare_source_text(article, section_headings, tokenizer, max_length):
    headings = [
        "Abstract", "Introduction", "Results",
        "Discussion", "Conclusion", "Conclusions",
        "Results and Discussion", "Materials and Methods",
        "Methods", "References", "Acknowledgements"
    ]

    if section_headings is not None:
        headings.extend(section_headings)

    headings = {h.strip().lower() for h in headings}

    paragraphs = [
        line.strip()
        for line in article.splitlines()
        if line.strip()
    ]

    sections = {}
    current_section = None
    opening = []

    for paragraph in paragraphs:
        heading, separator, content = paragraph.partition(":")
        heading = heading.strip().lower()

        if heading in headings:
            current_section = heading
            sections.setdefault(heading, [])

            if content.strip():
                sections[heading].append(content.strip())

        elif current_section is None:
            opening.append(paragraph)

        else:
            sections[current_section].append(paragraph)

    sections = {
        name: "\n".join(texts)
        for name, texts in sections.items()
        if texts
    }

    selected = []
    fallback_used = False

    if "abstract" in sections:
        selected.append(("Abstract", sections["abstract"]))
    else:
        opening_text = opening[0] if opening else paragraphs[0]
        selected.append(("Opening (fallback)", opening_text))
        fallback_used = True

    secondary_names = [
        "conclusion", "conclusions", "discussion",
        "results and discussion", "results"
    ]

    secondary_name = next(
        (name for name in secondary_names if name in sections), None
    )

    if secondary_name:
        selected.append((secondary_name.title(), sections[secondary_name]))

        if secondary_name == "results":
            fallback_used = True

    else:
        fallback_used = True

        keywords = [
            "we found", "we show", "we demonstrated", "we observed",
            "our findings", "our results", "these results", "these findings",
            "taken together", "in conclusion"
        ]

        best_paragraph = None
        best_score = 0

        for paragraph in paragraphs[1:]:
            if len(paragraph.split()) < 40:
                continue

            if paragraph in selected[0][1]:
                continue

            score = sum(keyword in paragraph.lower() for keyword in keywords)

            if score > best_score:
                best_score = score
                best_paragraph = paragraph

        if best_paragraph is not None:
            selected.append(("Result-cue paragraph (fallback)", best_paragraph))

    if not sections and len(selected) == 1:
        selected = [("Opening (fallback)", article)]

    def count_tokens(text, special_tokens=False):
        return len(tokenizer.encode(
            text, add_special_tokens=special_tokens, verbose=False
        ))

    def truncate_text(text, limit):
        if limit <= 0:
            return ""

        offsets = tokenizer(
            text, add_special_tokens=False,
            return_offsets_mapping=True, verbose=False
        )["offset_mapping"]

        if len(offsets) <= limit:
            return text

        return text[:offsets[limit - 1][1]].strip()

    prompt_tokens = count_tokens(PROMPT, True)
    budget = max_length - prompt_tokens

    if budget <= 0:
        raise ValueError("Insufficient token budget.")

    lengths = [count_tokens(text) for _, text in selected]

    if len(selected) == 2:
        first = min(lengths[0], budget // 2)
        second = min(lengths[1], budget - first)
        first = min(lengths[0], budget - second)
        limits = [first, second]
    else:
        limits = [min(lengths[0], budget)]

    while True:
        retained = [
            truncate_text(text, limit)
            for (_, text), limit in zip(selected, limits)
        ]

        source_text = "\n\n".join(text for text in retained if text)
        input_text = PROMPT + source_text
        input_tokens = count_tokens(input_text, True)

        if input_tokens <= max_length:
            break

        limits[limits.index(max(limits))] -= 1

    return {
        "input_text": input_text,
        "source_sections": [
            name for (name, _), text in zip(selected, retained) if text
        ],
        "verified_headings": list(sections.keys()),
        "original_token_count": count_tokens(article),
        "retained_token_count": count_tokens(source_text),
        "prompt_token_count": prompt_tokens,
        "input_token_count": input_tokens,
        "truncated": source_text != article.strip(),
        "fallback_used": fallback_used
    }


class HealthBriefSummarizer:
    def __init__(self, device=None, project_dir=None):
        self.project_dir = (
            Path(project_dir).resolve() if project_dir is not None
            else Path(__file__).resolve().parents[1]
        )
        config_path = self.project_dir / "configs/final_inference_config.json"
        self.config = json.loads(config_path.read_text(encoding="utf-8"))

        expected = {
            "model": {
                "base_model": BASE_MODEL,
                "base_revision": BASE_REVISION,
                "adapter_path": ADAPTER_PATH,
                "checkpoint": "checkpoint-96"
            },
            "tokenizer": {"path": ADAPTER_PATH},
            "preprocessing": {
                "source_selection_version": "V1", "max_input_length": 512
            },
            "generation": {"config_name": "C", **GENERATION_C},
            "precision": {
                "inference_precision": "bf16_autocast",
                "bf16_autocast_enabled": True
            }
        }
        for section, values in expected.items():
            for key, value in values.items():
                if key not in self.config[section] or self.config[section][key] != value:
                    raise ValueError(
                        f"Frozen configuration mismatch: {section}.{key}; "
                        f"expected={value!r}, observed={self.config[section].get(key)!r}"
                    )
        if "use_cache" not in self.config["generation"]:
            raise ValueError("Frozen configuration is missing generation.use_cache")
        saved_use_cache = self.config["generation"]["use_cache"]
        if saved_use_cache is not None and not isinstance(saved_use_cache, bool):
            raise ValueError("Frozen generation.use_cache must be a boolean or null.")
        self.generation_settings = {**GENERATION_C, "use_cache": saved_use_cache}
        if self.config["seed"] != 42:
            raise ValueError("Frozen seed mismatch.")

        self.device = torch.device(
            device if device is not None else
            ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Only CPU and CUDA are supported.")
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable. Use device='cpu'.")
            with torch.cuda.device(self.device):
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError("CUDA BF16 is unavailable. Use device='cpu'.")

        self.use_bf16 = self.device.type == "cuda"
        self.precision = "bf16_autocast" if self.use_bf16 else "fp32_cpu"
        self.max_input_length = 512
        adapter_path = self.project_dir / ADAPTER_PATH
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            if not (adapter_path / filename).is_file():
                raise FileNotFoundError(adapter_path / filename)

        set_seed(self.config["seed"])
        base_model = AutoModelForSeq2SeqLM.from_pretrained(
            BASE_MODEL, revision=BASE_REVISION, torch_dtype=torch.float32
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            adapter_path, local_files_only=True
        )
        if not self.tokenizer.is_fast:
            raise RuntimeError("Source Selection V1 requires a fast tokenizer.")
        for key in ("pad_token_id", "eos_token_id"):
            if getattr(self.tokenizer, key) != self.config["tokenizer"][key]:
                raise ValueError(f"Saved tokenizer mismatch: {key}")
        if len(self.tokenizer) != self.config["tokenizer"]["vocab_size"]:
            raise ValueError("Saved tokenizer vocabulary size mismatch.")

        self.model = PeftModel.from_pretrained(
            base_model, adapter_path, is_trainable=False
        )
        self.model.to(self.device)
        self.model.eval()
        if any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("Inference model contains trainable parameters.")
        self.generation_config = deepcopy(self.model.generation_config)
        for key, value in self.generation_settings.items():
            setattr(self.generation_config, key, value)

    def validate_input(self, article, section_headings=None):
        if not isinstance(article, str):
            raise TypeError("Article must be a string.")
        if not article.strip():
            raise ValueError("Article must not be empty.")
        if section_headings is not None:
            if not isinstance(section_headings, (list, tuple)) or not all(
                isinstance(heading, str) for heading in section_headings
            ):
                raise TypeError("Section headings must be a list or tuple of strings.")
        return article

    def prepare_input(self, article, section_headings=None):
        article = self.validate_input(article, section_headings)
        prepared = prepare_source_text(
            article, section_headings, self.tokenizer, self.max_input_length
        )
        if prepared["retained_token_count"] <= 0:
            raise ValueError("No source tokens retained.")
        inputs = self.tokenizer(
            prepared["input_text"], max_length=self.max_input_length,
            truncation=True, padding=False, return_tensors="pt"
        )
        token_count = int(inputs["attention_mask"].sum().item())
        if token_count != prepared["input_token_count"]:
            raise RuntimeError("Prepared and encoded source lengths differ.")
        return {
            **prepared,
            "source_token_count": token_count,
            "model_inputs": {
                key: inputs[key].to(self.device)
                for key in ("input_ids", "attention_mask")
            }
        }

    def generate_summary(self, prepared):
        precision_context = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.use_bf16 else nullcontext()
        )
        with torch.inference_mode(), precision_context:
            generated = self.model.generate(
                **prepared["model_inputs"],
                generation_config=deepcopy(self.generation_config)
            )
        return generated[0].cpu().tolist()

    def analyze_generation(self, token_ids):
        eos_position = next((
            i for i, token_id in enumerate(token_ids)
            if i > 0 and token_id == self.tokenizer.eos_token_id
        ), None)
        effective_ids = (
            token_ids[:eos_position + 1]
            if eos_position is not None else token_ids
        )
        special_token_ids = set(self.tokenizer.all_special_ids)
        content_ids = [
            token_id for token_id in effective_ids[1:]
            if token_id not in special_token_ids
        ]
        trigrams = list(zip(content_ids, content_ids[1:], content_ids[2:]))
        repetition = (
            (len(trigrams) - len(set(trigrams))) / len(trigrams)
            if trigrams else 0.0
        )
        summary = self.tokenizer.decode(effective_ids, skip_special_tokens=True)
        return {
            "summary": summary,
            "generated_token_count": len(content_ids),
            "eos_generated": eos_position is not None,
            "eos_before_limit": (
                eos_position is not None and eos_position < GENERATION_C["max_length"] - 1
            ),
            "reached_max_length": len(effective_ids) >= GENERATION_C["max_length"],
            "repeated_trigram_ratio": repetition,
            "empty_output": not bool(summary.strip())
        }

    def predict(self, article, section_headings=None):
        prepared = self.prepare_input(article, section_headings)
        generated_ids = self.generate_summary(prepared)
        diagnostics = self.analyze_generation(generated_ids)
        return {
            **diagnostics,
            "model": BASE_MODEL,
            "adapter": Path(ADAPTER_PATH).name,
            "generation_config": "C",
            "source_token_count": prepared["source_token_count"],
            "source_selection_version": "V1",
            "source_sections": prepared["source_sections"],
            "fallback_used": prepared["fallback_used"],
            "device": str(self.device),
            "inference_precision": self.precision,
            "requires_review": True
        }


def run_smoke_test(project_dir=None, device=None):
    import time
    from collections import Counter
    from unittest.mock import patch

    import pandas as pd
    from datasets import load_from_disk

    project_dir = (
        Path(project_dir).resolve() if project_dir is not None
        else Path(__file__).resolve().parents[1]
    )
    reports_dir = project_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "inference_smoke_test.csv"
    records = []
    sample_id = 7
    summarizer = None
    loading_time = None
    inference_time = None

    def check(name, passed, observed, expected):
        records.append({
            "check": name,
            "status": "PASS" if passed else "FAIL",
            "observed": str(observed),
            "expected": str(expected)
        })

    try:
        adapter_path = project_dir / ADAPTER_PATH
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            path = adapter_path / filename
            valid = path.is_file() and path.stat().st_size > 0
            check(filename, valid, valid, True)
        if any(row["status"] == "FAIL" for row in records):
            raise FileNotFoundError("Required adapter files are missing or empty.")

        start = time.perf_counter()
        summarizer = HealthBriefSummarizer(device=device, project_dir=project_dir)
        if summarizer.device.type == "cuda":
            torch.cuda.synchronize(summarizer.device)
        loading_time = time.perf_counter() - start
        check("model_loaded", True, type(summarizer.model).__name__, "PEFT model")

        loaded_revision = getattr(summarizer.model.get_base_model().config, "_commit_hash", None)
        check("base_revision", loaded_revision == BASE_REVISION, loaded_revision, BASE_REVISION)
        check("base_model", summarizer.config["model"]["base_model"] == BASE_MODEL,
              summarizer.config["model"]["base_model"], BASE_MODEL)
        check("adapter_path", summarizer.config["model"]["adapter_path"] == ADAPTER_PATH,
              summarizer.config["model"]["adapter_path"], ADAPTER_PATH)
        check("eval_mode", not summarizer.model.training, summarizer.model.training, False)
        trainable = sum(p.numel() for p in summarizer.model.parameters() if p.requires_grad)
        check("frozen_parameters", trainable == 0, trainable, 0)
        tokenizer_path = Path(summarizer.tokenizer.name_or_path).resolve()
        check("saved_tokenizer", tokenizer_path == adapter_path.resolve(), tokenizer_path, adapter_path.resolve())
        check("max_input_length", summarizer.max_input_length == 512, summarizer.max_input_length, 512)
        expected_precision = "bf16_autocast" if summarizer.device.type == "cuda" else "fp32_cpu"
        check("precision", summarizer.precision == expected_precision, summarizer.precision, expected_precision)

        sampled = load_from_disk(str(project_dir / "data/healthbrief_sampled"))
        saved_prepared = load_from_disk(str(project_dir / "data/healthbrief_prepared"))
        saved_tokenized = load_from_disk(str(project_dir / "data/healthbrief_tokenized"))
        sample = sampled["validation"][sample_id]
        notebook_source = saved_prepared["validation"][sample_id]
        notebook_tokens = saved_tokenized["validation"][sample_id]
        prepared = summarizer.prepare_input(sample["article"], sample["section_headings"])
        check("source_selection_v1", prepared["input_text"] == notebook_source["input_text"],
              prepared["input_text"] == notebook_source["input_text"], True)
        check("source_token_limit", 0 < prepared["source_token_count"] <= 512,
              prepared["source_token_count"], "1-512")

        captured = {}
        original_generate = summarizer.model.generate

        def capture_generation(*args, **kwargs):
            captured["input_ids"] = kwargs["input_ids"][0].cpu().tolist()
            captured["attention_mask"] = kwargs["attention_mask"][0].cpu().tolist()
            captured["generation_config"] = deepcopy(kwargs["generation_config"])
            captured["autocast"] = torch.is_autocast_enabled("cuda") if summarizer.device.type == "cuda" else False
            if captured["autocast"]:
                captured["autocast_dtype"] = torch.get_autocast_dtype("cuda")
            output = original_generate(*args, **kwargs)
            captured["generated_ids"] = output[0].cpu().tolist()
            return output

        if summarizer.device.type == "cuda":
            torch.cuda.synchronize(summarizer.device)
        start = time.perf_counter()
        with patch.object(summarizer.model, "generate", side_effect=capture_generation):
            result = summarizer.predict(sample["article"], sample["section_headings"])
        if summarizer.device.type == "cuda":
            torch.cuda.synchronize(summarizer.device)
        inference_time = time.perf_counter() - start

        for name in ("input_ids", "attention_mask"):
            matches = captured[name] == notebook_tokens[name]
            check(f"notebook_{name}_match", matches, matches, True)

        for name, expected in summarizer.generation_settings.items():
            actual = getattr(captured["generation_config"], name)
            check(f"generation_{name}", actual == expected, actual, expected)
        precision_match = (
            captured["autocast"] and captured.get("autocast_dtype") == torch.bfloat16
            if summarizer.device.type == "cuda" else not captured["autocast"]
        )
        check("generation_precision", precision_match, captured.get("autocast_dtype", "autocast_disabled"), expected_precision)
        check("predict_source_length", result["source_token_count"] == len(captured["input_ids"]),
              result["source_token_count"], len(captured["input_ids"]))
        check("generated_summary", isinstance(result["summary"], str) and bool(result["summary"].strip()),
              bool(result["summary"].strip()), True)
        check("requires_review", result["requires_review"] is True, result["requires_review"], True)
        check("result_config", result["generation_config"] == "C", result["generation_config"], "C")
        check("result_model", result["model"] == BASE_MODEL, result["model"], BASE_MODEL)

        raw_ids = captured["generated_ids"]
        eos_id = summarizer.tokenizer.eos_token_id
        eos_position = next((i for i in range(1, len(raw_ids)) if raw_ids[i] == eos_id), None)
        end = eos_position + 1 if eos_position is not None else len(raw_ids)
        special_ids = set(summarizer.tokenizer.all_special_ids)
        content_ids = [token for token in raw_ids[1:end] if token not in special_ids]
        counts = Counter(tuple(content_ids[i:i + 3]) for i in range(max(0, len(content_ids) - 2)))
        total_trigrams = sum(counts.values())
        ratio = sum(count - 1 for count in counts.values()) / total_trigrams if total_trigrams else 0.0
        expected_diagnostics = {
            "generated_token_count": len(content_ids),
            "eos_generated": eos_position is not None,
            "eos_before_limit": eos_position is not None and eos_position < 255,
            "reached_max_length": end >= 256,
            "repeated_trigram_ratio": ratio,
            "empty_output": not bool(summarizer.tokenizer.decode(raw_ids[:end], skip_special_tokens=True).strip())
        }
        for name, expected in expected_diagnostics.items():
            actual = result[name]
            check(name, actual == expected, actual, expected)
        check("generation_length_limit", len(raw_ids) <= 256, len(raw_ids), "<=256 including decoder start")
        print(json.dumps(result, indent=4, ensure_ascii=False))

        for name, invalid_article, expected_error in (
            ("empty_string", "", ValueError),
            ("whitespace", "   ", ValueError),
            ("none_input", None, TypeError)
        ):
            try:
                summarizer.predict(invalid_article)
            except Exception as error:
                check(name, isinstance(error, expected_error), type(error).__name__, expected_error.__name__)
            else:
                check(name, False, "No error", expected_error.__name__)

        valid_input = summarizer.validate_input(sample["article"], sample["section_headings"])
        check("valid_input", valid_input == sample["article"], valid_input == sample["article"], True)
        long_text = "The study examined cellular responses to experimental conditions. " * 1500
        long_prepared = summarizer.prepare_input(long_text)
        long_count = long_prepared["source_token_count"]
        check("long_input", long_prepared["original_token_count"] > 512 and 0 < long_count <= 512,
              long_count, "1-512 after source selection")

    except Exception as error:
        check("smoke_test_execution", False, f"{type(error).__name__}: {error}", "Completed without unexpected errors")
        raise
    finally:
        report = pd.DataFrame(records)
        report["split"] = "validation"
        report["sample_id"] = sample_id
        report["device"] = str(summarizer.device) if summarizer is not None else str(device or "auto")
        report["precision"] = summarizer.precision if summarizer is not None else None
        report["model_loading_seconds"] = loading_time
        report["single_prediction_seconds"] = inference_time
        report.to_csv(report_path, index=False)
        print(report[["check", "status", "observed", "expected"]].to_string(index=False))
        print("Smoke Test Report:", report_path)
        print("Model Loading Time:", loading_time)
        print("Single Prediction Time:", inference_time)
        print("Passed:", report["status"].eq("PASS").sum())
        print("Failed:", report["status"].eq("FAIL").sum())

    if not report["status"].eq("PASS").all():
        raise RuntimeError("Inference smoke test failed. Inspect inference_smoke_test.csv.")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="HealthBrief validation inference smoke test")
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None)
    args = parser.parse_args()
    run_smoke_test(device=args.device)
