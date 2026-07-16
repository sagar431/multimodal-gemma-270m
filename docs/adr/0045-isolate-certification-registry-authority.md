# Isolate Certification Registry authority in a narrow service

A minimal Studio-controlled Certification Service will hold a fine-grained token scoped only to the Certification Registry, independently fetch and verify public Bundle digests, gate evidence, licensing, and publication records, and write idempotently by Bundle digest. The browser and public UI cannot write certification or supply trusted PASS claims, user Session Authority never reaches the service, and withdrawal remains a separately restricted operator action.
