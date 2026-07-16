# ADR 0009 browser-only Jobs evidence

Date: 2026-07-16 UTC  
Verdict: **RETIRED — ADR 0009 was superseded by ADR 0053.**

This prototype no longer gates the product. The intended compute is Lambda Labs,
with RunPod considered later through a separate Compute Adapter; Hugging Face is
optional artifact infrastructure and Hugging Face Jobs is outside the training
path. The evidence below is preserved as a primary source, but no additional HF
credit or live HF Job test is required.

The decisive browser boundary passed its unauthenticated checks: Hugging Face's
live API accepted CORS preflights from `https://example.hf.space` for identity,
list, submit, inspect, logs, and cancellation, including the `Authorization` and
`Content-Type` headers. The current public OpenAPI contract exposes every route
the prototype needs. Provider authentication later succeeded as `sagar007`, but
the first minimal `cpu-basic` submission was rejected with HTTP 402 because the
prepaid credit balance was insufficient. No Job was created. Requirements 2–6
therefore remain FAIL unless browser-specific or lifecycle evidence proves them.

This is a launch-gate result, not a rejection of direct browser calls. ADR 0009
must remain `proposed` until one funded personal account completes the recorded
sequence below and the evidence is reviewed.

## Requirement matrix

| # | Requirement | Result | Evidence |
|---|---|---|---|
| 1 | Token is session-only, unpersisted, and unlogged by Studio | **PASS (prototype boundary)** | Token lives only in the `controller.js` closure; the password input is cleared; disconnect/refresh erases authority; no browser storage, cookie, Gradio state, Python callback, console logging, analytics, or response-body error echo is present. Ten source-boundary tests and a headless-browser network assertion pass. This does not protect against a compromised browser, extension, dependency, or future XSS. |
| 2 | Browser authenticates and inspects personal namespace | **FAIL (live browser evidence missing)** | Headless Chromium proves the browser flow using a mocked `whoami-v2`; provider-tool identity separately succeeded as `sagar007`; live browser identity CORS passed. The live credential was not available to the prototype browser, so the combined evidence is still not a live browser PASS. |
| 3 | Browser submits a minimal user-owned Job | **FAIL (provider billing)** | Authenticated `cpu-basic` submission reached Hugging Face and returned HTTP 402: insufficient prepaid credit. An all-Jobs listing then confirmed that no Job existed. |
| 4 | Job receives required secrets without Studio persistence/log exposure | **FAIL (live evidence missing)** | Request sends `HF_TOKEN` and a random canary through `secrets`; command emits only booleans and canary SHA-256; OpenAPI job responses model `secrets` as an array of names. Provider docs say secrets are encrypted server-side. Actual Job logs/metadata were not observed. |
| 5 | Poll status, show logs/URL, cancel | **FAIL (live evidence missing)** | Implemented against list, logs, and cancel endpoints; all corresponding preflights passed. No live state transition or cancellation result was observed. |
| 6 | Refresh, reauthenticate, reconstruct from provider state | **FAIL (live evidence missing)** | Jobs are submitted with `studio-prototype=adr0009` and queried with that label after authentication. No completed cross-refresh run was observed. |
| 7 | Document CORS, scope, API, cancellation, and secrets limits | **PASS** | Reproduction commands and limitations are below; sources are current official Hugging Face documentation and OpenAPI. |

## Reproducible evidence

### Automated boundary checks

```text
$ make prototype-adr0009-test
Ran 10 tests in 0.001s
OK
```

The tests reject browser persistence APIs, credential-aware Gradio callbacks,
console logging, response-body error reflection, plaintext secret logging, or a
Gradio API hop. They also assert the direct provider routes, labels, and secret
request shape.

### Gradio and browser lifecycle check

The app was started with Gradio 6.20.0 and its configuration inspected:

```text
components 1
dependencies 0
api_endpoints []
component_js_on_load True
```

The first headless-browser run found that page-level JavaScript executed before
the HTML component existed, leaving the UI inert. Moving initialization to
Gradio's component `js_on_load` hook fixed it. A second Chromium run passed the
mocked provider lifecycle: authenticate, inspect namespace/role, submit with
secrets and labels, render logs/URL, cancel, refresh to absent authority,
reauthenticate to reconstruct the labeled Job, and disconnect. Every local
Gradio request was asserted not to contain the test token; browser console errors
were empty. This is a browser integration PASS with mocked provider responses,
not a live authenticated-provider PASS.

### Live CORS check

Command:

```bash
python prototypes/adr0009_browser_jobs/cors_probe.py \
  --origin https://example.hf.space
```

Observed on 2026-07-16: all six probes returned HTTP 200, echoed the exact origin,
allowed `authorization,content-type`, and allowed the requested GET or POST for:

```text
/api/whoami-v2                                      PASS
/api/jobs/prototype-namespace                       PASS (GET)
/api/jobs/prototype-namespace                       PASS (POST)
/api/jobs/prototype-namespace/prototype-job         PASS
/api/jobs/prototype-namespace/prototype-job/logs    PASS
/api/jobs/prototype-namespace/prototype-job/cancel  PASS
```

CORS is provider configuration, not a contractual guarantee. Re-run this probe
from the deployed Space origin before every release and fail closed if any route
or header stops passing.

### Authenticated provider submission

The requested Hugging Face provider tools authenticated as `sagar007`. A labeled
`python:3.12-slim`/`cpu-basic` probe with `HF_TOKEN` and `PROTOTYPE_SECRET` in the
provider `secrets` field was attempted. Hugging Face returned:

```text
HTTP 402 Payment Required
Pre-paid credit balance is insufficient - add more credits to your account to use Jobs.
```

A subsequent all-Jobs listing returned `No jobs found`. This proves identity and
the billing rejection path, not browser authorization or Job execution. The UI
now maps 401/402/403/409/429 to actionable messages without rendering provider
response bodies and shows the safe token-role/account-payment fields returned by
`whoami-v2`.

The provider currently requires a positive credit balance, bills Jobs by the
minute, and lists `cpu-basic` at $0.01/hour. The 15-second probe is intentionally
minimal, but it still cannot start from a zero balance:
<https://huggingface.co/docs/hub/jobs-pricing>.

### Provider contract

The official Jobs reference places the HTTP API under
`https://huggingface.co/api/jobs` and requires a Bearer token with permission to
start and manage Jobs in the target namespace:
<https://huggingface.co/docs/hub/jobs-reference>.

The live public OpenAPI document used for this prototype is:
<https://huggingface.co/.well-known/openapi.json>. On 2026-07-16 it specified:

- `GET /api/whoami-v2` for identity;
- `GET|POST /api/jobs/{namespace}` with repeatable `label=key=value` filtering;
- `GET /api/jobs/{namespace}/{jobId}`;
- `GET /api/jobs/{namespace}/{jobId}/logs?tail=N`;
- `POST /api/jobs/{namespace}/{jobId}/cancel`;
- POST fields for Docker image, command, environment, secrets, flavor, timeout,
  labels, volumes, exposed ports, and SSH;
- secret values in the POST request but only secret **names** in Job responses.

Hugging Face's Jobs configuration documentation says the token needs permission
to start/manage Jobs, secret values are encrypted server-side, and `HF_TOKEN` can
be injected as a Job secret:
<https://huggingface.co/docs/hub/jobs-configuration>. General token guidance
recommends fine-grained, per-application, least-impact credentials:
<https://huggingface.co/docs/hub/security-tokens>.

## Authenticated acceptance procedure

These steps turn requirements 2–6 into PASS or produce a concrete failure:

1. Deploy the unchanged prototype to a public Gradio Space or run it locally.
2. Open browser developer tools. Enable Preserve Log only for the test, then
   authenticate with a short-lived personal token that has Jobs permission and a
   funded Jobs account.
3. Confirm the only credential-bearing requests go from the browser to
   `https://huggingface.co`; no Gradio request contains the token or secret.
4. Submit Quick mode. Record the returned Job ID/URL, status transitions, Job
   owner, labels, and logs. Logs must contain `secret_present=true`,
   `hf_token_present=true`, a digest, and never either secret value.
5. Inspect Job metadata. It may contain the names `HF_TOKEN` and
   `PROTOTYPE_SECRET`; it must not return their values.
6. Submit Cancellation mode, wait for RUNNING, click Cancel, and record the time
   until CANCELED plus any provider billing/continued-execution behavior.
7. Refresh. Confirm the credential field and dashboard authority are empty.
8. Reauthenticate. Confirm both runs reappear solely from the
   `studio-prototype=adr0009` label query and links open the provider Jobs UI.
9. Disconnect, close the tab, revoke the test token, and attach redacted network
   export/screenshots to this report. Never attach raw Authorization headers or
   POST bodies.

## Limitations and required architecture changes

1. **Keep ADR 0009 proposed until browser and lifecycle evidence passes.** CORS,
   provider-tool identity, a 402 response, and an OpenAPI schema prove neither
   browser authorization nor execution. They do not cover billing success,
   execution, log streaming, cancellation latency, or reconstruction behavior.
2. **Specify a credential-blind static client boundary.** Production must have no
   token-valued Gradio component, Python callback, queue event, analytics, crash
   reporter, or server log path. Direct `fetch` calls must use `credentials:
   "omit"`, `cache: "no-store"`, and a no-referrer policy.
3. **Treat client integrity as the security perimeter.** A public Space can serve
   malicious or compromised JavaScript that reads the token. Require a strict
   CSP, no third-party scripts/assets, pinned dependencies, reproducible builds,
   review of every credential-handling change, and an explicit XSS/browser-
   extension threat model. “Session-only” means no Studio persistence; it does
   not mean the credential is hidden from the user agent or Hugging Face.
4. **Define the exact token permission/onboarding contract.** Detect 401/403,
   personal namespace, Jobs permission, account billing eligibility, expiration,
   and organization-policy restrictions before showing a paid submit action.
   Never silently fall back to a broader token.
5. **Separate provider secrets from Studio persistence claims.** Jobs necessarily
   receive and retain encrypted secret material at the provider for execution.
   Define deletion/retention expectations, rotation/revocation, and whether a
   narrower artifact-write token can replace the same control-plane token.
6. **Audit the workload, not only the control plane.** Any Job command can print
   its environment. Static checks and redacted diagnostics must prohibit secret
   values in commands, labels, environment variables, artifacts, exceptions, and
   logs. UI redaction after retrieval is insufficient because provider logs would
   already contain the leak.
7. **Define cancellation semantics as asynchronous.** A successful cancel request
   is not proof that compute or billing stopped. Poll to a terminal provider
   stage, show the request time and final state, and preserve ADR 0022's warning
   about charges until stop.
8. **Do not claim paid-submission idempotency from labels alone.** A preflight
   label lookup plus POST has a race and cannot resolve a lost POST response.
   ADR 0024 needs a provider-supported idempotency key/atomic create-if-absent, or
   an authorized coordinator. Disabling a button is only a UX guard.
9. **Version and monitor the raw HTTP contract.** The production client bypasses
   the Python SDK and depends on unversioned endpoints and CORS policy. Add a
   release canary, OpenAPI contract check, kill switch, and tested fallback.

## Historical decision (superseded)

The following was the decision before the compute-provider correction. It is
retained only to preserve the experiment record and must not guide current work.

Do not switch to the duplicated-private-Space fallback solely because of CORS:
the tested CORS boundary currently works. Also do not accept the public-Space
architecture yet. The evidence-supported decision is to continue with this
browser-only candidate, run the authenticated acceptance procedure, and require
the security/idempotency changes above before production implementation.
