import argparse
import base64
import json
import os
import time
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description="Check provisioned Grafana and all three signals")
    parser.add_argument("--url", default="http://127.0.0.1:3000")
    parser.add_argument(
        "--password", default=os.getenv("GRAFANA_PASSWORD", "local-grafana-change-me")
    )
    args = parser.parse_args()
    if not args.url.startswith(("http://", "https://")):
        parser.error("Expected an HTTP(S) Grafana URL")
    auth = base64.b64encode(f"admin:{args.password}".encode()).decode()

    def read(path, params=None):
        suffix = "?" + urlencode(params) if params else ""
        request = Request(args.url + path + suffix, headers={"Authorization": f"Basic {auth}"})
        with urlopen(request, timeout=5) as response:
            return json.load(response)

    def check():
        dashboard = read("/api/dashboards/uid/pipeline")
        assert dashboard["dashboard"]["panels"]
        rules = read("/api/v1/provisioning/alert-rules")
        assert {rule["uid"] for rule in rules} >= {"queue-full", "dlq-nonempty"}
        metric = read(
            "/api/datasources/proxy/uid/prometheus/api/v1/query",
            {"query": "pipeline_api_requests_total"},
        )
        assert metric["data"]["result"], "No API metrics"
        logs = read(
            "/api/datasources/proxy/uid/loki/loki/api/v1/query_range",
            {"query": '{service="app"} | json | path="/api/v1/tasks" | status="202"', "limit": 20},
        )
        identifiers = {
            item["trace_id"]
            for stream in logs["data"]["result"]
            for _, line in stream["values"]
            if (item := json.loads(line)).get("trace_id")
        }
        assert identifiers, "No task submission logs with trace IDs"
        for identifier in identifiers:
            trace = read(f"/api/datasources/proxy/uid/tempo/api/traces/{identifier}")
            payload = json.dumps(trace)
            if all(name in payload for name in ("inference", "process", "db.write_result")):
                return identifier
        raise AssertionError("No complete API-to-worker-to-database trace")

    deadline = time.monotonic() + 120
    while True:
        try:
            identifier = check()
            print(f"Dashboard, alerts, metrics, logs and end-to-end trace verified: {identifier}")
            return
        except (URLError, TimeoutError, AssertionError, KeyError) as error:
            if time.monotonic() >= deadline:
                raise TimeoutError("Observability check did not succeed") from error
            time.sleep(1)


if __name__ == "__main__":
    main()
