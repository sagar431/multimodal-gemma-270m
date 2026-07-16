# Version all persisted artifact contracts strictly

Training, validation, evaluation, checkpoint, Bundle, run, rights, and publication records will carry explicit schema versions and validate before paid work. MVP writers emit only v1, readers reject missing or unknown versions, published artifacts are never upgraded in place, and future migrations create derived records pointing to their sources, accepting stricter compatibility handling to preserve append-only provenance.
