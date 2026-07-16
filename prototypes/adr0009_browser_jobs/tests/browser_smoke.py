"""Headless browser lifecycle test with Hugging Face HTTP responses mocked."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import Request, Route, sync_playwright


HERE = Path(__file__).resolve().parents[1]
PORT = 8961
LOCAL_URL = f"http://127.0.0.1:{PORT}"
TEST_TOKEN = "hf_browser_test_secret_never_send_to_gradio"


def wait_for_server(process: subprocess.Popen[str]) -> None:
    for _ in range(100):
        if process.poll() is not None:
            raise RuntimeError(f"Gradio exited early with status {process.returncode}")
        try:
            with urllib.request.urlopen(LOCAL_URL, timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("Timed out waiting for Gradio")


def main() -> None:
    env = os.environ.copy()
    env["GRADIO_SERVER_PORT"] = str(PORT)
    env["GRADIO_ANALYTICS_ENABLED"] = "False"
    process = subprocess.Popen(
        [sys.executable, str(HERE / "app.py")],
        cwd=HERE,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        wait_for_server(process)
        run_browser_test()
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def run_browser_test() -> None:
    jobs: list[dict[str, object]] = []
    submitted_body: dict[str, object] | None = None
    local_requests: list[Request] = []
    console_errors: list[str] = []

    def job(stage: str = "RUNNING") -> dict[str, object]:
        return {
            "id": "browser-mock-job-1",
            "createdAt": "2026-07-16T12:00:00Z",
            "dockerImage": "python:3.12-slim",
            "environment": {},
            "flavor": "cpu-basic",
            "labels": {
                "studio-prototype": "adr0009",
                "studio-run": "browser-mock-run-1",
                "probe-mode": "quick",
            },
            "secrets": ["HF_TOKEN", "PROTOTYPE_SECRET"],
            "status": {"stage": stage, "message": None},
            "url": "https://huggingface.co/jobs/prototype-user/browser-mock-job-1",
        }

    def provider(route: Route) -> None:
        nonlocal submitted_body
        request = route.request
        url = request.url
        method = request.method
        if url.endswith("/api/whoami-v2") and method == "GET":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "type": "user",
                        "name": "prototype-user",
                        "canPay": True,
                        "auth": {"type": "accessToken", "accessToken": {"role": "fineGrained"}},
                    }
                ),
            )
        elif "/logs?tail=200" in url and method == "GET":
            route.fulfill(
                status=200,
                content_type="text/plain",
                body="secret_present=true hf_token_present=true\nsecret_sha256=redacted-digest\n",
            )
        elif url.endswith("/cancel") and method == "POST":
            jobs[:] = [job("CANCELED")]
            route.fulfill(status=200, content_type="application/json", body=json.dumps(jobs[0]))
        elif "/api/jobs/prototype-user" in url and method == "POST":
            submitted_body = request.post_data_json
            jobs[:] = [job()]
            route.fulfill(status=200, content_type="application/json", body=json.dumps(jobs[0]))
        elif "/api/jobs/prototype-user" in url and method == "GET":
            route.fulfill(status=200, content_type="application/json", body=json.dumps(jobs))
        else:
            route.fulfill(status=404, content_type="application/json", body='{"error":"unexpected mock route"}')

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.on("console", lambda message: console_errors.append(message.text) if message.type == "error" else None)
        page.on("request", lambda request: local_requests.append(request) if request.url.startswith(LOCAL_URL) else None)
        page.route("https://huggingface.co/**", provider)

        page.goto(LOCAL_URL, wait_until="networkidle")
        root = page.locator("#adr0009-prototype")
        root.wait_for(state="visible")
        assert root.get_attribute("data-controller-ready") == "true"
        assert "authority: absent" in page.locator("#session-state").inner_text()
        assert page.locator("#hf-token").input_value() == ""

        page.locator("#hf-token").fill(TEST_TOKEN)
        page.locator("#connect").click()
        page.locator("#session-state").filter(has_text="namespace: prototype-user").wait_for()
        assert page.locator("#hf-token").input_value() == ""
        assert "token role: fineGrained" in page.locator("#session-state").inner_text()

        page.locator("#submit-job").click()
        page.locator("#runs").filter(has_text="browser-mock-run-1").wait_for()
        page.locator("#job-logs").filter(has_text="secret_present=true").wait_for()
        page.screenshot(path="/tmp/adr0009-browser-smoke.png", full_page=True)
        assert submitted_body is not None
        assert submitted_body["secrets"]["HF_TOKEN"] == TEST_TOKEN
        assert submitted_body["secrets"]["PROTOTYPE_SECRET"]
        assert submitted_body["labels"]["studio-prototype"] == "adr0009"

        page.locator("#cancel-job").click()
        page.locator("#runs").filter(has_text="CANCELED").wait_for()

        page.reload(wait_until="networkidle")
        root.wait_for(state="visible")
        assert "authority: absent" in page.locator("#session-state").inner_text()
        assert page.locator("#hf-token").input_value() == ""
        assert "No authenticated provider state" in page.locator("#runs").inner_text()

        page.locator("#hf-token").fill(TEST_TOKEN)
        page.locator("#connect").click()
        page.locator("#runs").filter(has_text="browser-mock-run-1").wait_for()
        assert "CANCELED" in page.locator("#runs").inner_text()

        page.locator("#disconnect").click()
        assert "authority: absent" in page.locator("#session-state").inner_text()
        assert "No authenticated provider state" in page.locator("#runs").inner_text()

        for request in local_requests:
            assert TEST_TOKEN not in request.url
            assert TEST_TOKEN not in (request.post_data or "")
            assert TEST_TOKEN not in json.dumps(request.headers)
        assert console_errors == [], console_errors
        browser.close()

    submitted_body["secrets"]["HF_TOKEN"] = None
    submitted_body["secrets"]["PROTOTYPE_SECRET"] = None
    print("PASS: browser lifecycle, refresh reconstruction, and credential boundary")


if __name__ == "__main__":
    main()
