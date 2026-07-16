# Multimodal Training Studio

The Multimodal Training Studio enables people to create a domain-adapted vision-language model without writing code or owning a local GPU. Users still provide funded access to a supported compute provider, temporary authority where remote orchestration requires it, a compliant Training Dataset, training rights, and explicit approval of compute costs. Hugging Face is optional artifact infrastructure, not the training compute provider.

## Language

**Creator**:
The person who authorizes and pays for training in their compute-provider account and owns the resulting artifacts.
_Avoid_: Free user, customer account, platform trainee

**User-Owned Training**:
An arrangement where the person initiating training owns the cloud job, pays its compute cost, and owns its outputs; the Studio orchestrates but does not fund the run.
_Avoid_: Platform-funded training, free training

**Supported Base Model**:
A language model covered by an active Model Support Pack. The first MVP supports only `google/gemma-3-270m`; arbitrary Hugging Face model IDs are never attempted.
_Avoid_: Arbitrary model, best-effort model

**Model Support Pack**:
The active, versioned certification package that makes a base-model family selectable, covering its adapter, kernel, recipe, Foundation lineage, hardware, container, loader, contract tests, regression results, and end-to-end evidence.
_Avoid_: Model configuration, unofficial adapter

**Foundation VLM**:
A Studio-produced, immutable and versioned vision-language model created from a Supported Base Model and broad image-language data. The MVP exposes one active version; user training pins that exact revision and never upgrades automatically.
_Avoid_: Base model, user model, raw Gemma

**Legacy Baseline**:
The previously trained multimodal checkpoint retained as architectural proof, a behavioral comparison, and a cost signal, but never used as a certified parent of user Bundles.
_Avoid_: Foundation VLM v1, production foundation

**Foundation Dataset**:
The Studio-owned, immutable dataset snapshot used to train a Foundation VLM, containing pinned image content, normalized messages, provenance, licensing metadata, validation reports, and a fixed split.
_Avoid_: Training Dataset, live LLaVA dataset, COCO URLs

**Training Dataset**:
A pinned, content-identified dataset snapshot containing 500–50,000 valid examples and at least 50 distinct image groups, each with one image, one user question, and one assistant answer in the required multimodal message schema. The Studio owns a versioned split grouped by image identity: at least 50 evaluation examples, 10% through 10,000 rows, and at most 1,000 beyond that. It recommends at least 2,000 examples, warns below roughly 100 unique images, confirms accepted counts before GPU use, and never silently removes invalid or duplicate data.
_Avoid_: Uploaded dataset, best-effort dataset

**Compute Provider**:
The infrastructure account that owns and bills execution. Initial development runs on an existing Lambda Labs instance; later remote Lambda and RunPod support require independent Compute Adapters and certification. Hugging Face Jobs is not a supported compute provider.
_Avoid_: Artifact Store, Hugging Face Hub, Studio-funded GPU

**Compute Adapter**:
The versioned module that submits or executes workloads, reports price and state, polls logs, cancels work, and reconciles provider outcomes. The local Lambda executor is the first implementation; each remote provider is certified separately.
_Avoid_: Training Kernel, provider-neutral claim without tests

**Artifact Store**:
Optional user-controlled storage for pinned datasets, manifests, checkpoints, reports, and Bundles. Hugging Face Hub may be an Artifact Store, but its token and balance do not authorize or pay for compute.
_Avoid_: Compute Provider, System of Record

**Duplicate**:
Two Training Dataset rows with identical image content, user question, and assistant answer. Duplicates are identity bugs that block validation, not visually similar examples.
_Avoid_: Similar image, repeated image

**Label Conflict**:
Two Training Dataset rows with identical image content and user question but different assistant answers. Label Conflicts block validation and are reported separately from Duplicates.
_Avoid_: Duplicate, answer variation

**Text Budget**:
The maximum 128 text tokens for a fully formatted training example under the pinned Foundation tokenizer and template. Questions and answers must be non-empty; over-budget rows fail rather than truncate.
_Avoid_: Character limit, truncated example

**Image Contract**:
The embedded JPEG, PNG, or WebP input accepted for training after full decode, content hashing, EXIF orientation, and deterministic RGB conversion; it must be 32–4096 pixels per dimension and no larger than 20 MB encoded.
_Avoid_: External image URL, animated image, repaired image

**Rights Class**:
The machine-checkable basis on which a Training Dataset may be used: a counsel-approved public license compatible with commercial model use or the `private_data` classification. Non-commercial, unknown, and unsupported public rights block validation.
_Avoid_: Legal clearance, free-form license

**Rights Attestation**:
A versioned user assertion, accepted before validation, that the user has authority to train on the dataset and create the resulting VLM Bundle. It records responsibility without claiming the Studio verified ownership.
_Avoid_: Proof of ownership, legal approval

**Content Attestation**:
A versioned user assertion that a Training Dataset complies with applicable law and provider/base-model policies and does not knowingly contain prohibited material, without claiming automated clearance.
_Avoid_: Content scan, safety certification

**Publication Gate**:
The separate approval required to make a passing VLM Bundle public, including compatible output-license selection, disclosure of upstream obligations, and a versioned distribution attestation.
_Avoid_: Training consent, automatic publishing

**Publication Request**:
The owner-written, versioned artifact in a VLM Bundle that proves publication intent by binding its digest, selected license, attestation, owner, and one-time nonce without sharing Session Authority.
_Avoid_: Certification record, UI request, public toggle

**Public Report**:
The aggregate metrics, provenance, and Studio-owned examples exposed for a public VLM Bundle. It never automatically contains user Training Dataset content or row-level outputs.
_Avoid_: Quality Report, public dataset samples

**Certification Registry**:
The Studio-owned, public, append-only Hub record that proves a public Bundle digest passed Publication Gate and records any later withdrawal without deleting history.
_Avoid_: Bundle metadata, certification badge, private Bundle index

**Certification Service**:
The narrowly trusted Studio component that independently verifies public Bundle evidence and writes idempotent Certification Registry records using registry-only authority, without receiving user credentials.
_Avoid_: Studio UI, user token proxy, client PASS claim

**Operator Workflow**:
The restricted CLI and reviewed repository/Hub process for Foundation, Model Support Pack, policy, pricing, withdrawal, and certification-credential changes, unreachable from user Session Authority.
_Avoid_: Admin dashboard, public UI action

**Diagnostic Package**:
A user-triggered, redacted export of run metadata and logs for voluntary support. The Studio collects no automatic analytics, telemetry, or private crash reports.
_Avoid_: Telemetry, session replay, automatic error report

**Demo Deployment**:
A separately costed, user-triggered Space pinned to a VLM Bundle revision. It begins private, has an independent lifecycle, and can become public only after Publication Gate.
_Avoid_: VLM Bundle, automatic demo, bundled hosting

**Run Outcome**:
The terminal meaning of an attempted run: `CANCELED` for user intent, `LIMIT_REACHED` for an exhausted authorized cost or time ceiling, `ERROR` for incomplete execution, `FAIL` for a definitive failed gate, `INCONCLUSIVE` for unresolved conditioning evidence, or `PASS` for the only Bundle-producing outcome. Paid retries and limit extensions are never automatic.
_Avoid_: Generic failure, job status

**VLM Bundle**:
The private, declarative and safetensors-only result of successful training: complete adapted projector and LoRA state, references to pinned base components, Foundation VLM provenance, configuration, Training Manifest, evaluation, documentation, and a demo path, loaded through a versioned Studio loader.
_Avoid_: Checkpoint, model file, training output

**Bundle Identity**:
The unique Hub repository ID generated from a user-selected display name plus short Training Manifest and run digests. It is never overwritten, and Replicates receive distinct identities.
_Avoid_: Display name, mutable repository name

**Bundle Loader**:
The sole supported MVP interface that loads a pinned VLM Bundle into a model and processor and exposes image-plus-question generation without manual component reconstruction.
_Avoid_: Custom loader, hand-built model stack

**Generation Contract**:
The Bundle-pinned, deterministic single-image and single-question behavior that returns only normalized newly generated assistant text, with no user-exposed decoding controls.
_Avoid_: Chat, sampling controls, raw token sequence

**Training Recipe**:
The Studio-owned, tested configuration that determines how a Supported Base Model is trained, including one certified hardware profile. The MVP has one fixed Gemma-270M recipe and does not expose its infrastructure or hyperparameters.
_Avoid_: User configuration, hyperparameter form, custom recipe

**Training Kernel**:
The validated multimodal architecture shared by Validation Runs and Full Training Runs: Gemma-270M with LoRA, a frozen CLIP ViT-L/14 encoder, and a trainable two-layer patch-token projector.
_Avoid_: Training framework, selectable architecture

**Training Manifest**:
The immutable reproducibility identity of a run's Foundation VLM, dataset revision and split, Training Recipe, Training Kernel, container image, seed, and contract versions.
_Avoid_: Configuration file, mutable settings

**Replicate**:
An explicitly authorized repeat of a completed run using the same Training Manifest and seed to assess execution reproducibility, not explore alternate randomness.
_Avoid_: Retry, resume, new experiment

**Run Authorization**:
The user's versioned approval for one paid execution, recording Job kind, price, estimate, cost and time ceilings, confirmation time, and required attestation references. Resume and replicate actions require new authorization without changing Training Manifest compatibility.
_Avoid_: Training Manifest, reusable consent

**Artifact Contract**:
An append-only persisted Studio record with an explicit schema version. Missing or unknown versions are rejected, and later formats create derived artifacts rather than rewriting history.
_Avoid_: Mutable document, unversioned metadata

**Artifact Digest**:
The SHA-256 identity of an Artifact Contract's canonical JSON content, verified independently of its Hub repository and commit location.
_Avoid_: Commit hash, filename, cryptographic signature

**Run Identity**:
The cross-session billing identity derived from user namespace and Run Authorization identity. Active-Job uniqueness is additionally enforced by Training Manifest digest and Job kind.
_Avoid_: Session ID, request ID, Training Manifest digest alone

**Session Authority**:
Temporary, least-privilege permission supplied by the user for a Compute Adapter or optional Artifact Store. Authorities are kept separate, end with the Studio session, and are never retained as project artifacts.
_Avoid_: Stored credential, platform credential

**Validation Run**:
A mandatory two-Job rehearsal that combines a passing CPU Dataset Validation Job with a passing GPU Kernel Validation Job before full training is offered.
_Avoid_: Dry run, optional test, smoke test

**Dataset Validation Job**:
The CPU execution that fully validates and hashes Training Dataset images and text, detects Duplicates and Label Conflicts, and produces the deterministic split and accepted counts.
_Avoid_: Kernel Validation Job, metadata check

**Kernel Validation Job**:
The short GPU execution, available only after dataset validation passes, that proves training, persistence, reload, generation, and cost estimation for a Training Manifest.
_Avoid_: Dataset Validation Job, Full Training Run

**Validation Qualification**:
The reusable, immutable proof from passing validation reports. Dataset qualification keys exact data and validation inputs; kernel qualification keys the complete Training Manifest and neither expires merely with time.
_Avoid_: Cached result, latest validation

**Full Training Run**:
The complete paid adaptation of a Foundation VLM using a previously validated training manifest that produces a VLM Bundle.
_Avoid_: Training, production run

**Spending Limit**:
The maximum compute charge a user explicitly authorizes, enforced conservatively as a provider timeout derived from a recorded live price and safety margin. Reaching it stops the Job instead of allowing unbounded spend.
_Avoid_: Cost estimate, budget suggestion

**Price Snapshot**:
The provider price, currency, billing unit, and timestamp accepted in a Run Authorization. A change before submission invalidates that authorization.
_Avoid_: Actual invoice, permanent price

**Cost Estimate**:
The predicted provider charge calibrated separately for kernel validation and full training. For Jobs lasting at least 30 minutes, the certified profile must remain within ±20% actual cost over at least three observations.
_Avoid_: Spending Limit, provider invoice

**Recovery Checkpoint**:
A private, user-retained training state that can resume an interrupted Full Training Run when its base model, exact dataset revision, and Training Recipe are unchanged. It has no automatic expiry and is deleted only through explicit user action.
_Avoid_: VLM Bundle, backup model

**Functional Gate**:
The mandatory proof that a trained model can persist, reload, generate safely, respond to image changes, and provide complete provenance before becoming a VLM Bundle.
_Avoid_: Quality score, benchmark threshold

**Image-Conditioning Gate**:
The Functional Gate proving that correct evaluation images yield reliably lower assistant-token loss than deterministically shuffled images under a versioned, image-group-aware paired analysis. PASS is the only outcome that permits a VLM Bundle; FAIL and INCONCLUSIVE remain diagnostic artifacts.
_Avoid_: Output-difference check, visual inspection

**Quality Report**:
The disclosed evaluation metrics and examples comparing a VLM Bundle with its Foundation VLM on the user-domain holdout and the Studio Regression Set, without making general quality a publication gate.
_Avoid_: Pass/fail score, release gate

**Studio Regression Set**:
A pinned, Studio-owned suite of general image-language examples used to disclose how a VLM Bundle's broad behavior changed relative to its Foundation VLM.
_Avoid_: Training Dataset, user holdout, publication gate

**System of Record**:
The authoritative combination of compute-provider records and immutable Artifact Contracts from which the Studio can reliably reconstruct a run. Whether Lambda records are sufficient without a minimal Studio run ledger remains an implementation question that must be proved before launch.
_Avoid_: Hugging Face Jobs by assumption, browser-local history

**User Namespace**:
The personal ownership scope used by the active Compute Adapter and, when configured, an Artifact Store. It does not imply that compute runs on Hugging Face.
_Avoid_: Studio namespace, organization namespace, Hugging Face compute balance

**Studio Session**:
A Studio UI session that holds temporary provider and artifact authorities only as required while presenting and controlling the user's resources.
_Avoid_: User account, stored login

**Run Dashboard**:
The Studio view reconciled from Compute Adapter state and immutable run artifacts, showing active and terminal runs without providing Studio-managed completion notifications.
_Avoid_: Notification service, stored activity feed

**Studio Journey**:
The canonical seven-stage user flow: Connect, Choose Data, Validate, Review, Train, Certify, and Use, with the Run Dashboard available independently for return visits.
_Avoid_: Configuration page, training form

**Launch Gate**:
The evidence required before external use: certified Foundation lineage, isolated provider authority, varied end-to-end PASS runs, tested terminal outcomes, accurate cost estimates, complete Bundle lifecycle, clean secret scans, no critical/high paid-path defects, and counsel-reviewed policy text.
_Avoid_: Feature complete, beta label, internal demo

**MVP Boundary**:
The explicit set of supported users, data, models, infrastructure, controls, and outputs for the first external release. Anything outside it requires a new product decision and matching certification and end-to-end evidence; it is not an unofficial option hidden behind the UI.
_Avoid_: Temporary limitation, arbitrary model support, coming for free
