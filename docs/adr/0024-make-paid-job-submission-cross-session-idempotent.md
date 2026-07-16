# Make paid Job submission idempotent across sessions

Paid submissions will use an identity derived from user namespace and Run Authorization identity, backed by an active-Job lookup labeled with the Training Manifest digest and Job kind. Browser sessions and request IDs are tracing data only; clicks, refreshes, replays, and reopened sessions reuse the same authorization and return the existing Job, while resume and intentional replicate actions require a new Run Authorization and Spending Limit confirmation.
