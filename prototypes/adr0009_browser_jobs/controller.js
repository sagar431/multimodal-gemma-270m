() => {
  "use strict";

  const API = "https://huggingface.co";
  const PROTOTYPE_LABEL = "adr0009";
  const POLL_MS = 5000;
  const state = {
    token: null,
    namespace: null,
    tokenRole: null,
    canPay: null,
    jobs: [],
    selectedJobId: null,
    pollHandle: null,
  };

  const root = document.querySelector("#adr0009-prototype");
  if (!root || root.dataset.controllerReady === "true") return [];
  root.dataset.controllerReady = "true";

  const byId = (id) => root.querySelector(`#${id}`);
  const tokenInput = byId("hf-token");
  const connectButton = byId("connect");
  const disconnectButton = byId("disconnect");
  const submitButton = byId("submit-job");
  const refreshButton = byId("refresh-jobs");
  const cancelButton = byId("cancel-job");
  const statusLine = byId("action-status");
  const sessionState = byId("session-state");
  const runsBody = byId("runs");
  const logsBox = byId("job-logs");

  const escapeHtml = (value) => String(value ?? "")
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;").replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");

  const setStatus = (message) => { statusLine.textContent = message; };
  const jobUrl = (job) => job.url || `${API}/jobs/${encodeURIComponent(state.namespace)}/${encodeURIComponent(job.id)}`;
  const stageOf = (job) => job.status?.stage || "UNKNOWN";
  const isTerminal = (stage) => ["COMPLETED", "CANCELED", "ERROR", "DELETED"].includes(stage);

  function providerError(status) {
    const safeMessages = {
      401: "Hugging Face rejected the token (HTTP 401). It may be invalid or expired.",
      402: "Hugging Face rejected the paid action (HTTP 402). Check the account's prepaid Jobs credit.",
      403: "Hugging Face denied the action (HTTP 403). Check the token's Jobs permission and namespace policy.",
      409: "Hugging Face reported a conflicting Job action (HTTP 409). Refresh provider state before retrying.",
      429: "Hugging Face rate-limited the browser (HTTP 429). Wait before retrying.",
    };
    return new Error(safeMessages[status] || `Hugging Face API returned HTTP ${status}`);
  }

  function renderSession() {
    const connected = Boolean(state.token && state.namespace);
    sessionState.textContent = [
      `authority: ${connected ? "present in JavaScript memory" : "absent"}`,
      `namespace: ${state.namespace || "—"}`,
      `token role: ${state.tokenRole || "—"}`,
      `account can pay: ${state.canPay === true ? "yes (balance not guaranteed)" : state.canPay === false ? "no" : "unknown"}`,
      `token field: ${tokenInput.value ? "not cleared" : "empty"}`,
      "persisted locally: no",
    ].join("\n");
    connectButton.disabled = connected;
    disconnectButton.disabled = !connected;
    submitButton.disabled = !connected || state.canPay === false;
    refreshButton.disabled = !connected;
  }

  function renderJobs() {
    if (!state.namespace) {
      runsBody.innerHTML = '<tr><td colspan="5">No authenticated provider state.</td></tr>';
      cancelButton.disabled = true;
      return;
    }
    if (state.jobs.length === 0) {
      runsBody.innerHTML = '<tr><td colspan="5">No ADR 0009 labeled Jobs found.</td></tr>';
      cancelButton.disabled = true;
      return;
    }
    runsBody.innerHTML = state.jobs.map((job) => {
      const id = escapeHtml(job.id);
      const runId = escapeHtml(job.labels?.["studio-run"] || id);
      const stage = escapeHtml(stageOf(job));
      const created = escapeHtml(job.createdAt || "—");
      const url = escapeHtml(jobUrl(job));
      const checked = job.id === state.selectedJobId ? " checked" : "";
      return `<tr><td><input type="radio" name="selected-job" value="${id}"${checked}></td>`
        + `<td><code>${runId}</code><br><span class="muted">${id}</span></td>`
        + `<td>${stage}</td><td>${created}</td>`
        + `<td><a href="${url}" target="_blank" rel="noreferrer">Job URL</a></td></tr>`;
    }).join("");
    runsBody.querySelectorAll('input[name="selected-job"]').forEach((radio) => {
      radio.addEventListener("change", () => selectJob(radio.value));
    });
    const selected = state.jobs.find((job) => job.id === state.selectedJobId);
    cancelButton.disabled = !selected || isTerminal(stageOf(selected));
  }

  async function providerFetch(path, options = {}) {
    if (!state.token) throw new Error("Session authority is absent");
    const response = await fetch(`${API}${path}`, {
      ...options,
      cache: "no-store",
      credentials: "omit",
      referrerPolicy: "no-referrer",
      headers: {
        Authorization: `Bearer ${state.token}`,
        ...(options.body ? { "Content-Type": "application/json" } : {}),
        ...(options.headers || {}),
      },
    });
    if (!response.ok) throw providerError(response.status);
    return response;
  }

  async function connect() {
    const candidate = tokenInput.value.trim();
    tokenInput.value = "";
    if (!candidate) {
      setStatus("Enter a token first.");
      renderSession();
      return;
    }
    setStatus("Authenticating directly with Hugging Face…");
    try {
      const response = await fetch(`${API}/api/whoami-v2`, {
        cache: "no-store",
        credentials: "omit",
        referrerPolicy: "no-referrer",
        headers: { Authorization: `Bearer ${candidate}` },
      });
      if (!response.ok) throw providerError(response.status);
      const identity = await response.json();
      if (identity.type !== "user" || !identity.name) throw new Error("Token does not identify a personal namespace");
      state.token = candidate;
      state.namespace = identity.name;
      state.tokenRole = identity.auth?.accessToken?.role || identity.auth?.type || "unknown";
      state.canPay = typeof identity.canPay === "boolean" ? identity.canPay : null;
      setStatus(`Authenticated as ${identity.name}. Reconstructing labeled Jobs…`);
      renderSession();
      await refreshJobs();
      startPolling();
    } catch (error) {
      state.token = null;
      state.namespace = null;
      state.tokenRole = null;
      state.canPay = null;
      setStatus(error.message);
      renderSession();
    }
  }

  function disconnect() {
    stopPolling();
    state.token = null;
    state.namespace = null;
    state.tokenRole = null;
    state.canPay = null;
    state.jobs = [];
    state.selectedJobId = null;
    tokenInput.value = "";
    logsBox.textContent = "No Job selected.";
    setStatus("Disconnected. Browser memory and rendered provider state cleared.");
    renderSession();
    renderJobs();
  }

  function probeCommand(delaySeconds) {
    const code = [
      "import hashlib, os, time",
      "canary = os.environ.get('PROTOTYPE_SECRET', '')",
      "hf_token_present = bool(os.environ.get('HF_TOKEN'))",
      "print(f'secret_present={bool(canary)} hf_token_present={hf_token_present}')",
      "print(f'secret_sha256={hashlib.sha256(canary.encode()).hexdigest()}')",
      `time.sleep(${delaySeconds})`,
      "print('probe_complete=true')",
    ].join("; ");
    return ["python", "-c", code];
  }

  async function submitJob() {
    const mode = byId("probe-mode").value;
    const delaySeconds = mode === "cancel" ? 180 : 15;
    const runId = crypto.randomUUID();
    const canary = crypto.randomUUID();
    const request = {
      dockerImage: "python:3.12-slim",
      command: probeCommand(delaySeconds),
      environment: {},
      secrets: { HF_TOKEN: state.token, PROTOTYPE_SECRET: canary },
      flavor: "cpu-basic",
      timeoutSeconds: 300,
      labels: {
        "studio-prototype": PROTOTYPE_LABEL,
        "studio-run": runId,
        "probe-mode": mode,
      },
    };
    setStatus("Submitting paid cpu-basic Job directly from the browser…");
    try {
      const response = await providerFetch(`/api/jobs/${encodeURIComponent(state.namespace)}`, {
        method: "POST",
        body: JSON.stringify(request),
      });
      const job = await response.json();
      request.secrets.HF_TOKEN = null;
      request.secrets.PROTOTYPE_SECRET = null;
      state.selectedJobId = job.id;
      setStatus(`Submitted ${job.id}. Provider polling is active.`);
      await refreshJobs();
      await loadLogs(job.id);
    } catch (error) {
      request.secrets.HF_TOKEN = null;
      request.secrets.PROTOTYPE_SECRET = null;
      setStatus(error.message);
    }
  }

  async function refreshJobs() {
    const label = encodeURIComponent(`studio-prototype=${PROTOTYPE_LABEL}`);
    try {
      const response = await providerFetch(`/api/jobs/${encodeURIComponent(state.namespace)}?label=${label}`);
      state.jobs = await response.json();
      if (state.selectedJobId && !state.jobs.some((job) => job.id === state.selectedJobId)) {
        state.selectedJobId = null;
      }
      renderJobs();
      setStatus(`Reconstructed ${state.jobs.length} labeled Job(s) from Hugging Face.`);
      if (state.selectedJobId) await loadLogs(state.selectedJobId);
    } catch (error) {
      setStatus(error.message);
    }
  }

  async function selectJob(jobId) {
    state.selectedJobId = jobId;
    renderJobs();
    await loadLogs(jobId);
  }

  async function loadLogs(jobId) {
    try {
      const response = await providerFetch(`/api/jobs/${encodeURIComponent(state.namespace)}/${encodeURIComponent(jobId)}/logs?tail=200`);
      logsBox.textContent = await response.text() || "No logs emitted yet.";
    } catch (error) {
      logsBox.textContent = error.message;
    }
  }

  async function cancelSelectedJob() {
    if (!state.selectedJobId) return;
    setStatus(`Requesting cancellation of ${state.selectedJobId}…`);
    try {
      await providerFetch(`/api/jobs/${encodeURIComponent(state.namespace)}/${encodeURIComponent(state.selectedJobId)}/cancel`, { method: "POST" });
      await refreshJobs();
    } catch (error) {
      setStatus(error.message);
    }
  }

  function startPolling() {
    stopPolling();
    state.pollHandle = window.setInterval(refreshJobs, POLL_MS);
  }

  function stopPolling() {
    if (state.pollHandle !== null) window.clearInterval(state.pollHandle);
    state.pollHandle = null;
  }

  connectButton.addEventListener("click", connect);
  disconnectButton.addEventListener("click", disconnect);
  submitButton.addEventListener("click", submitJob);
  refreshButton.addEventListener("click", refreshJobs);
  cancelButton.addEventListener("click", cancelSelectedJob);
  tokenInput.addEventListener("keydown", (event) => { if (event.key === "Enter") connect(); });
  window.addEventListener("pagehide", stopPolling, { once: true });
  renderSession();
  renderJobs();
  return [];
}
