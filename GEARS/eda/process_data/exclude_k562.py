"""Exclude K562 (ACH-000551) without changing the original DepMap CSV."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = BASE / "embeddings/DepMap/CRISPRGeneEffect.csv"
K562_MODEL_ID = "ACH-000551"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def exclude_k562(input_path, output_path=None):
    source = Path(input_path).resolve(strict=True)
    output = (Path(output_path) if output_path else source.with_name(source.stem + "_without_K562.csv")).resolve()
    report = output.with_suffix(".processing.json")
    if output == source or report == source:
        raise ValueError("Output paths must differ from the original data")
    if output.exists() or report.exists():
        raise FileExistsError("Processed CSV or processing record already exists; choose a new --output path")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {output.parent}")

    original_hash = sha256(source)
    streamed_input, expected_output = hashlib.sha256(), hashlib.sha256()
    rows_before, rows_after, removed = 0, 0, []
    seen = set()
    created_output, created_report = False, False
    try:
        with source.open("rb") as src, output.open("xb") as dst:
            created_output = True
            header = src.readline()
            columns = next(csv.reader([header.decode("utf-8-sig")]))
            if len(columns) < 2:
                raise ValueError("Expected a cell-line-by-gene CSV with ModelID in the first column")
            streamed_input.update(header)
            expected_output.update(header)
            dst.write(header)
            for raw in src:
                streamed_input.update(raw)
                if not raw.strip():
                    dst.write(raw)
                    expected_output.update(raw)
                    continue
                # Gene-effect CSV records occupy one physical line. Parse only to
                # validate shape/identity; copy retained bytes without reserializing floats.
                row = next(csv.reader([raw.decode("utf-8")]))
                if len(row) != len(columns):
                    raise ValueError(f"Malformed record {rows_before + 1}: unexpected column count")
                model_id = row[0].strip()
                if not model_id or model_id in seen:
                    raise ValueError(f"Empty or duplicate ModelID: {model_id!r}")
                seen.add(model_id)
                rows_before += 1
                if model_id == K562_MODEL_ID:
                    removed.append(model_id)
                    continue
                dst.write(raw)
                expected_output.update(raw)
                rows_after += 1
        if removed != [K562_MODEL_ID]:
            raise ValueError(f"Expected exactly one K562 row ({K562_MODEL_ID}); found {len(removed)}")
        if sha256(source) != original_hash or streamed_input.hexdigest() != original_hash:
            raise RuntimeError("Original file changed during processing")
        output_hash = sha256(output)
        if output_hash != expected_output.hexdigest() or rows_before - rows_after != 1:
            raise RuntimeError("Filtered output failed validation")
        info = dict(input=str(source), output=str(output), excluded_cell_line="K562",
            excluded_model_ids=removed, rows_before=rows_before, rows_after=rows_after,
            n_gene_columns=len(columns) - 1, input_sha256=original_hash,
            input_unchanged=True, output_sha256=output_hash,
            transformation="remove K562 row only; header and retained rows copied byte-for-byte",
            imputation=False, standardization=False, projection=False)
        with report.open("x", encoding="utf-8") as f:
            created_report = True
            json.dump(info, f, indent=2, ensure_ascii=False)
            f.write("\n")
    except BaseException:
        # Remove only files created by this invocation, never an existing input/output.
        if created_report:
            report.unlink(missing_ok=True)
        if created_output:
            output.unlink(missing_ok=True)
        raise
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, help="Default: <input_stem>_without_K562.csv beside the input")
    args = parser.parse_args()
    result = exclude_k562(args.input, args.output)
    print(f"Removed K562 ({K562_MODEL_ID}): {result['rows_before']} -> {result['rows_after']} cell lines")
    print(f"Gene columns unchanged: {result['n_gene_columns']}")
    print(f"Original SHA256 unchanged: {result['input_sha256']}")
    print(f"Saved: {result['output']}")
