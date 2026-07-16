from pathlib import Path
import unittest


HERE = Path(__file__).resolve().parents[1]
JS = (HERE / "controller.js").read_text(encoding="utf-8")
HTML = (HERE / "control_plane.html").read_text(encoding="utf-8")
APP = (HERE / "app.py").read_text(encoding="utf-8")


class CredentialBoundaryTests(unittest.TestCase):
    def test_token_input_is_password_and_disables_autocomplete(self):
        self.assertIn('id="hf-token" type="password" autocomplete="off"', HTML)

    def test_browser_persistence_apis_are_absent(self):
        combined = JS + HTML + APP
        for forbidden in ("localStorage", "sessionStorage", "indexedDB", "document.cookie", "BrowserState"):
            self.assertNotIn(forbidden, combined)

    def test_gradio_backend_has_no_event_or_token_callback(self):
        for forbidden in (".click(", ".submit(", ".change(", "gr.State", "gr.Request"):
            self.assertNotIn(forbidden, APP)
        self.assertNotIn("hf-token", APP)
        self.assertNotIn("HF_TOKEN", APP)
        self.assertIn("analytics_enabled=False", APP)

    def test_controller_never_logs_to_console(self):
        self.assertNotIn("console.", JS)

    def test_disconnect_erases_authority(self):
        disconnect = JS[JS.index("function disconnect()") : JS.index("function probeCommand")]
        self.assertIn("state.token = null", disconnect)
        self.assertIn('tokenInput.value = ""', disconnect)


class ProviderContractTests(unittest.TestCase):
    def test_all_control_plane_endpoints_are_direct_provider_calls(self):
        for fragment in (
            "/api/whoami-v2",
            "/api/jobs/${encodeURIComponent(state.namespace)}",
            "/logs?tail=200",
            "/cancel",
        ):
            self.assertIn(fragment, JS)
        self.assertNotIn("gradio_api", JS)

    def test_submission_uses_labels_and_secrets(self):
        self.assertIn("secrets: { HF_TOKEN: state.token, PROTOTYPE_SECRET: canary }", JS)
        self.assertIn('"studio-prototype": PROTOTYPE_LABEL', JS)
        self.assertIn('"studio-run": runId', JS)
        self.assertIn("?label=${label}", JS)

    def test_job_command_does_not_print_secret_values(self):
        command = JS[JS.index("function probeCommand") : JS.index("async function submitJob")]
        self.assertNotIn("print(canary", command)
        self.assertNotIn("print(os.environ", command)
        self.assertIn("hashlib.sha256(canary.encode()).hexdigest()", command)

    def test_error_reporting_does_not_include_response_body(self):
        provider_fetch = JS[JS.index("async function providerFetch") : JS.index("async function connect")]
        self.assertIn("response.status", provider_fetch)
        self.assertNotIn("response.text", provider_fetch)
        self.assertNotIn("response.json", provider_fetch)

    def test_auth_and_billing_errors_are_actionable_without_echoing_provider_body(self):
        errors = JS[JS.index("function providerError") : JS.index("function renderSession")]
        for status in ("401", "402", "403", "409", "429"):
            self.assertIn(status, errors)
        self.assertIn("prepaid Jobs credit", errors)
        self.assertNotIn("response", errors)


if __name__ == "__main__":
    unittest.main()
