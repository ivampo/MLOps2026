from importlib.resources import files

import pytest

from mlops.ui import configure_mlflow_ui


def test_ui_configuration_survives_repeated_startup(tmp_path, monkeypatch):
    index = tmp_path / "server/js/build/index.html"
    index.parent.mkdir(parents=True)
    index.write_text(
        '<html><head><script defer src="main.js"></script></head><body>UI</body></html>'
    )
    monkeypatch.setattr(
        "mlops.ui.files", lambda name: tmp_path if name == "mlflow" else files(name)
    )
    configure_mlflow_ui()
    first = index.read_text()
    configure_mlflow_ui()
    assert index.read_text() == first
    assert first.count('<script id="mlops-run-columns">') == 1
    assert 'src="main.js"' in first
    assert "<body>UI</body>" in first
    assert "val_f1_macro" in first


def test_ui_configuration_detects_incompatible_mlflow(tmp_path, monkeypatch):
    index = tmp_path / "server/js/build/index.html"
    index.parent.mkdir(parents=True)
    index.write_text("unexpected UI layout")
    monkeypatch.setattr(
        "mlops.ui.files", lambda name: tmp_path if name == "mlflow" else files(name)
    )
    with pytest.raises(RuntimeError, match="MLflow UI index changed"):
        configure_mlflow_ui()
    assert index.read_text() == "unexpected UI layout"
