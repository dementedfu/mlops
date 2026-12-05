# автор: Ильяков Максим, МО25-1м

import csv
import subprocess
import sys
from pathlib import Path

from openpyxl import Workbook


SCRIPT = Path(__file__).resolve().parents[1] / "preprocess.py"


def write_export(path, listing):
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["href", "объявление"])
    sheet.append(["https://example.test/card/sale__flat__101", listing])
    workbook.save(path)


def run_preprocess(workdir):
    return subprocess.run(
        [sys.executable, "-X", "utf8", str(SCRIPT)], cwd=workdir, capture_output=True, check=False
    )


def test_preprocess_cli_rejects_missing_exports(tmp_path):
    result = run_preprocess(tmp_path)

    assert result.returncode != 0
    assert not (tmp_path / "features/raw_features.csv").exists()


def test_preprocess_cli_rejects_partial_result_if_export_is_corrupt(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    write_export(data / "a.xlsx", "2-комн, 52 м², 3/9 эт, 8 500 000 ₽")
    (data / "b.xlsx").write_bytes(b"corrupt export")

    result = run_preprocess(tmp_path)

    assert result.returncode != 0
    assert not (tmp_path / "features/raw_features.csv").exists()


def test_preprocess_cli_keeps_first_export_in_filename_order(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    write_export(data / "b.xlsx", "2-комн, 52 м², 3/9 эт, 9 000 000 ₽")
    write_export(data / "a.xlsx", "2-комн, 52 м², 3/9 эт, 8 500 000 ₽")
    (data / "~$a.xlsx").write_bytes(b"excel lock")

    result = run_preprocess(tmp_path)

    assert result.returncode == 0, result.stderr
    with (tmp_path / "features/raw_features.csv").open(encoding="utf-8-sig", newline="") as output:
        assert list(csv.DictReader(output)) == [
            {
                "id": "101",
                "rooms": "2",
                "area": "52.0",
                "floor": "3",
                "total_floors": "9",
                "price": "8500000",
                "source_file": "a.xlsx",
            }
        ]
