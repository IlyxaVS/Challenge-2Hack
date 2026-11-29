import pytest

from tools.generate_demo_cases import main


def test_generator_skips_existing_case_without_overwriting(tmp_path, capsys):
    case_dir = tmp_path / "case_4"
    case_dir.mkdir()
    marker = case_dir / "curated.txt"
    marker.write_text("keep", encoding="utf-8")

    assert main(["--data-dir", str(tmp_path), "--only", "case_4"]) == 0

    assert marker.read_text(encoding="utf-8") == "keep"
    assert "skipped" in capsys.readouterr().out


def test_force_requires_a_single_selected_case(tmp_path):
    with pytest.raises(SystemExit) as exc_info:
        main(["--data-dir", str(tmp_path), "--force"])

    assert exc_info.value.code == 2
