# ADR 0009 browser-only Jobs prototype

**PROTOTYPE — throw this directory away after the architecture decision is
captured.**

**RETIRED:** ADR 0009 was superseded by ADR 0053. Do not add Hugging Face credit
or continue live Job testing for the Studio training path. This directory is
preserved only as historical architecture evidence.

This prototype answers one question: can a public Gradio Space be only a static
delivery shell while a user's browser authenticates to Hugging Face, starts and
manages a labeled Job, passes secrets, and reconstructs the run after refresh,
without the Space's shared Python process ever receiving the user's token?

The browser implementation is deliberately plain JavaScript. The Gradio process
serves markup and installs the controller; it defines no Python event callback,
API endpoint, persistence layer, analytics, or request logger for credentials.
The token is held in a JavaScript closure, the password field is cleared after
authentication, and refresh destroys the authority. `localStorage`,
`sessionStorage`, cookies, IndexedDB, URL parameters, and Gradio state are not
used.

## Run

From the repository root:

```bash
make prototype-adr0009
```

If the repository dependencies are not installed yet, install this prototype's
small runtime first:

```bash
python -m pip install -r prototypes/adr0009_browser_jobs/requirements.txt
```

Use a short-lived, least-privilege Hugging Face token whose account can run
Jobs. Submitting a Job incurs the provider's `cpu-basic` charge until the Job
finishes or cancellation takes effect. The default quick probe sleeps for 15
seconds; cancellation mode sleeps for 180 seconds.

The UI supports this reproducible sequence:

1. Authenticate and inspect the personal namespace.
2. Submit a quick probe and observe status, the provider URL, and redacted logs.
3. Submit cancellation mode and request cancellation while it is running.
4. Refresh the page. Observe that the token and run list are gone.
5. Re-enter the token. The dashboard reconstructs all Jobs labeled
   `studio-prototype=adr0009` from Hugging Face.
6. Disconnect and confirm that all in-memory authority and rendered run data are
   cleared.

The Job receives `HF_TOKEN` and a random `PROTOTYPE_SECRET` through the Jobs
`secrets` field. The command prints only presence booleans and the SHA-256 digest
of the random canary. It never prints either secret value. Hugging Face Job
metadata returns only secret names.

## Verify

Run the dependency-free automated checks:

```bash
make prototype-adr0009-test
```

For the optional real-browser lifecycle check, install its disposable test
dependency and browser once, then run the Make target:

```bash
python -m pip install -r prototypes/adr0009_browser_jobs/requirements-test.txt
python -m playwright install chromium
make prototype-adr0009-browser-test
```

This headless test mocks only Hugging Face responses. It verifies the complete UI
lifecycle, refresh-and-reauthentication reconstruction, and that the test token
is never sent to Gradio. The separate CORS probe and authenticated provider test
cover the real network boundary.

Re-run the unauthenticated CORS evidence probe (no token is read or sent):

```bash
python prototypes/adr0009_browser_jobs/cors_probe.py \
  --origin https://example.hf.space
```

See [EVIDENCE.md](EVIDENCE.md) for the current verdict, evidence gaps, and
required ADR changes.
