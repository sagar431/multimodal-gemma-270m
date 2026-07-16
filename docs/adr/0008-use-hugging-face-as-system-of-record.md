# Use Hugging Face as the MVP system of record

> Superseded by ADR 0053. Provider Job records and optional artifact records may support reconstruction, but Hugging Face Jobs cannot be the System of Record when compute runs on Lambda or RunPod.

The MVP will reconstruct user activity from labeled Hugging Face Jobs and private repositories after the user re-establishes Session Authority, rather than maintaining a separate Studio database. Users receive the provider Job URL and may safely close the Studio; returning reconstructs the Run Dashboard, while the Studio provides no email, SMS, push, or delivery promise. This keeps ownership and state in the user's namespace and reduces the initial operational surface, while accepting that collaboration, notifications, cross-provider execution, and richer product analytics may later require a dedicated store.
