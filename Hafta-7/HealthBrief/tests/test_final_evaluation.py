import ast
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
CONFIG = ROOT / "configs/final_inference_config.json"
ADAPTER = ROOT / "models/healthbrief_best_adapter"
BASE_MODEL = "google/flan-t5-small"
BASE_REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
FROZEN_HASH = "b2a97efb8e480cdf168288167c9673cbbffd5cfdb4e9e4f03f69d9fb65eaaa39"
SEED = 42
MODELS = {"zero_shot", "lora"}
ROUGE_KEYS = ["rouge1", "rouge2", "rougeL"]
GENERATION = {
    "max_length": 256,
    "max_new_tokens": None,
    "num_beams": 1,
    "repetition_penalty": 1.0,
    "no_repeat_ngram_size": 3,
    "do_sample": False,
    "forced_eos_token_id": None,
    "use_cache": None
}
TEST_NAMES = {
    "test_01_model_loading": "Model Loading",
    "test_02_configuration_integrity": "Configuration Integrity",
    "test_03_holdout_integrity": "Holdout Integrity",
    "test_04_data_leakage": "Data Leakage",
    "test_05_reference_availability": "Reference Availability",
    "test_06_prediction_count": "Prediction Count",
    "test_07_metric_validity": "Metric Validity",
    "test_08_rouge_reproducibility": "ROUGE Reproducibility",
    "test_09_generation_length": "Generation Length",
    "test_10_repetition_metrics": "Repetition Metrics",
    "test_11_adapter_reload": "Adapter Reload",
    "test_12_report_consistency": "Report Consistency"
}


class _ResultRecorder:
    def __init__(self):
        self.rows = {
            name: {"test": label, "result": "NOT_RUN", "error": "", "note": ""}
            for name, label in TEST_NAMES.items()
        }
        self.path = REPORTS / "final_test_results.csv"
        REPORTS.mkdir(parents=True, exist_ok=True)
        self.write()

    def write(self):
        temporary = self.path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["test", "result", "error", "note"])
            writer.writeheader()
            writer.writerows(self.rows.values())
        temporary.replace(self.path)

    def pytest_runtest_logreport(self, report):
        path, _, name = report.nodeid.rpartition("::")
        if not path.endswith("test_final_evaluation.py") or name not in self.rows:
            return
        row = self.rows[name]
        if report.failed:
            row["result"] = "FAIL"
            row["error"] = f"{report.when}: {report.longreprtext}"
        elif report.skipped and row["result"] != "FAIL":
            row["result"] = "SKIP"
            row["error"] = str(report.longrepr)
        elif report.when == "call" and report.passed and row["result"] != "FAIL":
            row["result"] = "PASS"
        if name == "test_11_adapter_reload" and not row["note"]:
            row["note"] = "Validation sample 7; structural inference only. Scientific coherence is not automatically certified."
        self.write()


@pytest.fixture(scope="module", autouse=True)
def result_recorder(request):
    recorder = _ResultRecorder()
    request.config.pluginmanager.register(recorder, "healthbrief_final_result_recorder")
    return recorder


def read_csv(filename):
    import pandas as pd
    path = REPORTS / filename
    assert path.is_file(), f"Missing report: {path}"
    return pd.read_csv(path, keep_default_na=False)


def article_id(article):
    return hashlib.sha256(" ".join(article.lower().split()).encode("utf-8")).hexdigest()


def as_bool(value):
    assert str(value).strip().lower() in {"true", "false"}, f"Invalid boolean: {value!r}"
    return str(value).strip().lower() == "true"


def as_ids(value):
    parsed = ast.literal_eval(value) if isinstance(value, str) else value
    assert isinstance(parsed, (list, tuple)), "Expected a saved list of token IDs"
    assert all(isinstance(token, int) and token >= 0 for token in parsed)
    return list(parsed)


def close(actual, expected, tolerance=1e-5):
    import math
    assert math.isfinite(float(actual)) and math.isfinite(float(expected))
    assert math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tolerance), (
        f"Observed {actual!r}; expected {expected!r}; tolerance {tolerance}"
    )


@pytest.fixture(scope="module")
def raw_dataset():
    from datasets import load_from_disk
    return load_from_disk(str(DATA / "healthbrief_sampled"))


@pytest.fixture(scope="module")
def holdout():
    from datasets import load_from_disk
    return load_from_disk(str(DATA / "final_holdout"))


@pytest.fixture(scope="module")
def manifest():
    return read_csv("dataset_split_manifest.csv")


@pytest.fixture(scope="module")
def predictions():
    return read_csv("final_holdout_predictions.csv")


@pytest.fixture(scope="module")
def metrics():
    df = read_csv("final_holdout_metrics.csv")
    if "metric" in df.columns:
        mapping = {
            "ROUGE-1": "rouge1", "ROUGE-2": "rouge2", "ROUGE-L": "rougeL",
            "Avg Generated Tokens": "avg_generated_tokens",
            "Early EOS Rate (%)": "early_eos_rate", "Max Length Rate (%)": "max_length_rate",
            "Repeated Trigram Ratio": "repeated_trigram_ratio",
            "Empty Outputs": "empty_output_count", "Empty Output Rate (%)": "empty_output_rate"
        }
        assert not df["metric"].duplicated().any()
        result = df.set_index("metric")[["zero_shot", "lora"]].T.rename(columns=mapping)
        if "difference" in df:
            for row in df.itertuples(index=False):
                close(row.difference, float(row.lora) - float(row.zero_shot))
        return result
    assert set(df["model"]) == MODELS and len(df) == 2
    return df.set_index("model")


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(ADAPTER, local_files_only=True)


def new_summarizer():
    import torch
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.predict import HealthBriefSummarizer
    device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    return HealthBriefSummarizer(project_dir=ROOT, device=device)


def prediction_group(predictions, holdout, model):
    group = predictions.loc[predictions["model"].eq(model)].sort_values("sample_id")
    assert group["sample_id"].tolist() == list(range(100))
    assert group["article_id"].tolist() == [article_id(text) for text in holdout["article"]]
    return group


def generation_diagnostics(ids, tokenizer):
    assert ids and ids[0] == tokenizer.pad_token_id
    eos = next((i for i, value in enumerate(ids) if i > 0 and value == tokenizer.eos_token_id), None)
    effective = ids if eos is None else ids[:eos + 1]
    content = [value for value in effective[1:] if value not in set(tokenizer.all_special_ids)]
    counts = Counter(tuple(content[i:i + 3]) for i in range(max(len(content) - 2, 0)))
    total = sum(counts.values())
    text = tokenizer.decode(effective, skip_special_tokens=True)
    return {
        "generated_token_count": len(content),
        "eos_generated": eos is not None,
        "eos_before_limit": eos is not None and eos < 255,
        "reached_max_length": len(effective) >= 256,
        "repeated_trigram_ratio": (total - len(counts)) / total if total else 0.0,
        "empty_output": not text.strip(),
        "summary": text
    }


def test_01_model_loading(result_recorder):
    import torch
    from peft import PeftModel
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        path = ADAPTER / name
        assert path.is_file() and path.stat().st_size > 0, str(path)
    instance = new_summarizer()
    try:
        result_recorder.rows["test_01_model_loading"]["note"] = f"Device: {instance.device}; precision: {instance.precision}"
        assert isinstance(instance.model, PeftModel)
        assert instance.model.get_base_model().config._commit_hash == BASE_REVISION
        assert Path(instance.tokenizer.name_or_path).resolve() == ADAPTER.resolve()
        assert instance.tokenizer.is_fast
        assert sum(p.numel() for p in instance.model.parameters()) == 77305216
        assert not instance.model.training
        assert not any(p.requires_grad for p in instance.model.parameters())
        assert next(instance.model.parameters()).dtype == torch.float32
        assert instance.precision == ("bf16_autocast" if instance.device.type == "cuda" else "fp32_cpu")
        for key, expected in GENERATION.items():
            assert getattr(instance.generation_config, key) == expected, key
    finally:
        del instance
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def test_02_configuration_integrity():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    saved = read_csv("final_configuration_manifest.csv")
    assert len(saved) == 1
    digest = hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    assert digest == saved.loc[0, "config_sha256"] == FROZEN_HASH
    assert config["model"]["base_model"] == BASE_MODEL
    assert config["model"]["base_revision"] == BASE_REVISION
    assert config["model"]["loaded_base_revision"] == BASE_REVISION
    assert config["model"]["checkpoint"] == "checkpoint-96"
    assert config["model"]["adapter_path"] == "models/healthbrief_best_adapter"
    assert config["tokenizer"]["path"] == config["model"]["adapter_path"]
    assert config["preprocessing"]["source_selection_version"] == "V1"
    assert config["preprocessing"]["max_input_length"] == 512
    assert config["preprocessing"]["max_target_length"] == 768
    assert config["generation"]["config_name"] == "C"
    for key, expected in GENERATION.items():
        assert key in config["generation"] and config["generation"][key] == expected, key
    assert config["precision"]["inference_precision"] == "bf16_autocast"
    assert config["precision"]["bf16_autocast_enabled"] is True
    assert config["seed"] == SEED
    assert config["evaluation"]["configuration_selected_before_holdout"] is True


def test_03_holdout_integrity(holdout, manifest):
    ids = [article_id(text) for text in holdout["article"]]
    expected = manifest.loc[manifest["split"].eq("final_holdout"), "article_id"]
    assert len(ids) == len(set(ids)) == len(expected) == expected.nunique() == 100
    assert set(ids) == set(expected)


def test_04_data_leakage(raw_dataset, holdout, manifest):
    actual = {
        "train": [article_id(text) for text in raw_dataset["train"]["article"]],
        "validation": [article_id(text) for text in raw_dataset["validation"]["article"]],
        "final_holdout": [article_id(text) for text in holdout["article"]]
    }
    for split, count in (("train", 500), ("validation", 100), ("final_holdout", 100)):
        expected = manifest.loc[manifest["split"].eq(split), "article_id"]
        assert len(actual[split]) == len(set(actual[split])) == len(expected) == count
        assert set(actual[split]) == set(expected), split
    assert not set(actual["train"]) & set(actual["final_holdout"])
    assert not set(actual["validation"]) & set(actual["final_holdout"])
    assert not set(actual["train"]) & set(actual["validation"])


def test_05_reference_availability(holdout, manifest):
    references = holdout["summary"]
    assert len(references) == 100
    assert all(isinstance(text, str) and text.strip() for text in references)
    selected = manifest.loc[manifest["split"].eq("final_holdout")]
    assert len(selected) == 100 and selected["reference_available"].map(as_bool).all()


def test_06_prediction_count(predictions, holdout):
    assert len(predictions) == 200
    assert set(predictions["model"]) == MODELS
    assert not predictions.duplicated(["article_id", "model"]).any()
    assert predictions["config"].eq("C").all()
    for model in sorted(MODELS):
        assert len(prediction_group(predictions, holdout, model)) == 100


def test_07_metric_validity(predictions, metrics):
    import numpy as np
    for key in ROUGE_KEYS:
        assert predictions[key].between(0, 100).all(), key
        assert metrics[key].between(0, 100).all(), key
    assert predictions["repeated_trigram_ratio"].between(0, 1).all()
    assert metrics["repeated_trigram_ratio"].between(0, 1).all()
    for key in ("early_eos_rate", "max_length_rate", "empty_output_rate"):
        assert metrics[key].between(0, 100).all(), key
    for column in ("eos_generated", "eos_before_limit", "reached_max_length", "empty_output"):
        predictions[column].map(as_bool)
    assert np.isfinite(predictions[ROUGE_KEYS].to_numpy(dtype=float)).all()


def test_08_rouge_reproducibility(predictions, holdout, metrics):
    import evaluate
    import numpy as np
    references = list(holdout["summary"])
    for model in ("zero_shot", "lora"):
        group = prediction_group(predictions, holdout, model)
        texts = group["generated_text"].tolist()
        assert len(texts) == len(references) == 100
        state = np.random.get_state()
        try:
            np.random.seed(SEED)
            metric = evaluate.load("rouge", seed=SEED)
            aggregated = metric.compute(predictions=texts, references=references, use_stemmer=True)
            individual = metric.compute(predictions=texts, references=references, use_stemmer=True, use_aggregator=False)
        finally:
            np.random.set_state(state)
        for key in ROUGE_KEYS:
            np.testing.assert_allclose(np.asarray(individual[key]) * 100, group[key].to_numpy(dtype=float), rtol=0, atol=1e-5, err_msg=f"{model} {key}: sample scores differ")
            close(aggregated[key] * 100, metrics.loc[model, key])


def test_09_generation_length(predictions, tokenizer):
    for row in predictions.itertuples(index=False):
        ids = as_ids(row.generated_ids)
        assert 1 <= len(ids) <= 256, f"{row.model} sample {row.sample_id}"
        diagnostics = generation_diagnostics(ids, tokenizer)
        assert 0 <= row.generated_tokens <= 255
        assert row.generated_tokens == diagnostics["generated_token_count"]
        for name in ("eos_generated", "eos_before_limit", "reached_max_length", "empty_output"):
            assert as_bool(getattr(row, name)) == diagnostics[name], f"{row.model} sample {row.sample_id}: {name}"
        assert row.generated_text == diagnostics["summary"]


def test_10_repetition_metrics(predictions, tokenizer, metrics):
    from statistics import mean
    for model in sorted(MODELS):
        group = predictions.loc[predictions["model"].eq(model)]
        ratios = []
        for row in group.itertuples(index=False):
            diagnostics = generation_diagnostics(as_ids(row.generated_ids), tokenizer)
            ratio = diagnostics["repeated_trigram_ratio"]
            close(row.repeated_trigram_ratio, ratio, tolerance=1e-8)
            ratios.append(ratio)
        close(mean(ratios), metrics.loc[model, "repeated_trigram_ratio"])
    special = set(tokenizer.all_special_ids)
    a, b, c = [i for i in range(len(tokenizer)) if i not in special][:3]
    start, eos = tokenizer.pad_token_id, tokenizer.eos_token_id
    close(generation_diagnostics([start, a, b, eos], tokenizer)["repeated_trigram_ratio"], 0)
    close(generation_diagnostics([start, a, b, c, a, b, c, eos], tokenizer)["repeated_trigram_ratio"], 0.25)


def test_11_adapter_reload(raw_dataset, result_recorder):
    import torch
    from datasets import load_from_disk
    instance = new_summarizer()
    try:
        sample = raw_dataset["validation"][7]
        saved = load_from_disk(str(DATA / "healthbrief_tokenized"))["validation"][7]
        original = instance.model.generate
        captured = {}

        def capture(*args, **kwargs):
            captured["input_ids"] = kwargs["input_ids"][0].cpu().tolist()
            captured["attention_mask"] = kwargs["attention_mask"][0].cpu().tolist()
            captured["config"] = kwargs["generation_config"]
            captured["autocast"] = torch.is_autocast_enabled("cuda") if instance.device.type == "cuda" else False
            captured["dtype"] = torch.get_autocast_dtype("cuda") if captured["autocast"] else None
            output = original(*args, **kwargs)
            captured["ids"] = output[0].cpu().tolist()
            return output

        with patch.object(instance.model, "generate", side_effect=capture):
            result = instance.predict(sample["article"], sample["section_headings"])
        result_recorder.rows["test_11_adapter_reload"]["note"] = (
            f"Validation sample 7; device={instance.device}; precision={instance.precision}; "
            f"empty_output={result.get('empty_output')}; eos={result.get('eos_generated')}; "
            f"reached_max_length={result.get('reached_max_length')}; "
            "Structural inference only; scientific coherence requires human review."
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        assert result["model"] == BASE_MODEL
        assert result["adapter"] == ADAPTER.name
        assert result["generation_config"] == "C"
        assert result["source_selection_version"] == "V1"
        assert result["requires_review"] is True
        assert result["source_token_count"] == len(captured["input_ids"]) <= 512
        assert captured["input_ids"] == saved["input_ids"]
        assert captured["attention_mask"] == saved["attention_mask"]
        for key, expected in GENERATION.items():
            assert getattr(captured["config"], key) == expected, key
        if instance.device.type == "cuda":
            assert captured["autocast"] and captured["dtype"] == torch.bfloat16
        else:
            assert not captured["autocast"]
        assert 1 <= len(captured["ids"]) <= 256
        expected = generation_diagnostics(captured["ids"], instance.tokenizer)
        for name, value in expected.items():
            assert result[name] == value, name
        assert isinstance(result["summary"], str) and result["summary"].strip(), "Empty generated summary"
        assert any(char.isalnum() for char in result["summary"]), "No alphanumeric content"
        assert not result["empty_output"]
        print("Structural test only; scientific factuality and coherence require human review.")
    finally:
        del instance
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def test_12_report_consistency(predictions, metrics):
    import numpy as np
    for model in sorted(MODELS):
        group = predictions.loc[predictions["model"].eq(model)]
        close(group["generated_tokens"].mean(), metrics.loc[model, "avg_generated_tokens"])
        close(group["repeated_trigram_ratio"].mean(), metrics.loc[model, "repeated_trigram_ratio"])
        for raw, aggregate in (("eos_before_limit", "early_eos_rate"), ("reached_max_length", "max_length_rate"), ("empty_output", "empty_output_rate")):
            close(group[raw].map(as_bool).mean() * 100, metrics.loc[model, aggregate])
        close(group["empty_output"].map(as_bool).sum(), metrics.loc[model, "empty_output_count"])
    bootstrap = read_csv("holdout_bootstrap.csv").iloc[0]
    paired = predictions.pivot(index=["sample_id", "article_id"], columns="model", values="rougeL").sort_index()
    differences = (paired["lora"] - paired["zero_shot"]).to_numpy(dtype=float)
    assert len(differences) == int(bootstrap["sample_count"]) == 100
    assert int(bootstrap["bootstrap_iterations"]) == 1000 and int(bootstrap["seed"]) == SEED
    close(differences.mean(), bootstrap["observed_difference"])
    close(metrics.loc["lora", "rougeL"] - metrics.loc["zero_shot", "rougeL"], bootstrap["aggregated_rougeL_difference"])
    rng = np.random.default_rng(SEED)
    means = np.array([differences[rng.choice(100, size=100, replace=True)].mean() for _ in range(1000)])
    close(means.mean(), bootstrap["bootstrap_mean_difference"])
    close(means.std(ddof=1), bootstrap["bootstrap_standard_error"])
    lower, upper = np.percentile(means, [2.5, 97.5])
    close(lower, bootstrap["ci_lower"])
    close(upper, bootstrap["ci_upper"])
    assert as_bool(bootstrap["ci_contains_zero"]) == (lower <= 0 <= upper)
    assert int(bootstrap["lora_wins"]) == int((differences > 0).sum())
    assert int(bootstrap["zero_shot_wins"]) == int((differences < 0).sum())
    assert int(bootstrap["ties"]) == int((differences == 0).sum())
    factuality = read_csv("final_factual_consistency.csv")
    coverage = read_csv("final_key_finding_coverage.csv")
    errors = read_csv("final_scientific_error_analysis.csv")
    summary = read_csv("final_factuality_summary.csv").set_index("model")
    assert len(factuality) == 74 and len(coverage) == 60 and len(errors) == 20
    for model in sorted(MODELS):
        claims = factuality.loc[factuality["model"].eq(model)]
        findings = coverage.loc[coverage["model"].eq(model)]
        flags = errors.loc[errors["model"].eq(model)]
        assert claims["article_id"].nunique() == len(flags) == 10 and len(findings) == 30
        for source, prefix in (("input_grounded", "input"), ("full_article", "full_article")):
            labels = claims[source]
            assessable = labels.isin(["Supported", "Contradicted", "Not Verifiable"]).sum()
            assert assessable > 0
            close(labels.eq("Supported").sum() / assessable * 100, summary.loc[model, f"{prefix}_supported_claim_rate"])
            close(labels.eq("Contradicted").sum(), summary.loc[model, f"{prefix}_contradicted_claims"])
            close(labels.eq("Not Verifiable").sum(), summary.loc[model, f"{prefix}_not_verifiable_claims"])
        covered = findings["covered"].map(as_bool).sum()
        close(covered, summary.loc[model, "key_findings_covered"])
        close(covered / 30 * 100, summary.loc[model, "key_finding_coverage_rate"])
        close(findings["coverage_status"].eq("partial").sum(), summary.loc[model, "partial_findings"])
        for raw, aggregate in (("terminology_error", "terminology_errors"), ("severe_repetition", "severe_repetition"), ("incomplete_summary", "incomplete_summaries"), ("uninterpretable_present", "uninterpretable_summaries"), ("full_article_contradiction_present", "summaries_with_contradiction")):
            close(flags[raw].map(as_bool).sum(), summary.loc[model, aggregate])
    release = read_csv("release_decision.csv").set_index("release_type")
    assert release.loc["research_prototype", "decision"] == "APPROVED"
    assert release.loc["production_deployment", "decision"] == "REJECTED"
    assert not release["production_ready"].map(as_bool).any()
