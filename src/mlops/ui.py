"""Apply project defaults to the bundled MLflow 3.17 UI."""

import re
from importlib.resources import files


def configure_mlflow_ui() -> None:
    index = files("mlflow").joinpath("server/js/build/index.html")
    script = files("mlops").joinpath("static/mlflow_defaults.js").read_text(encoding="utf-8")
    html = index.read_text(encoding="utf-8")
    # Replace our own previous configuration when the tracking server restarts.
    html = re.sub(r'<script id="mlops-run-columns">.*?</script>', "", html, flags=re.DOTALL)
    if "</head>" not in html:
        raise RuntimeError("MLflow UI index changed: cannot configure default metric columns")
    html = html.replace("</head>", f'<script id="mlops-run-columns">{script}</script></head>', 1)
    index.write_text(html, encoding="utf-8")
