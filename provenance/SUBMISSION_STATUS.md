# Submission and source status

This archive does **not** yet identify the exact submitted PDF or matching LaTeX source. Local filenames and modification times alone cannot establish that relationship. No `submission-v1` tag has been created.

The post-submission organization branch was intentionally created from the
unchanged `candidate/local-archive` commit
`040cf94c0f81e253f3b867468843e28e639d8b1a`. This is a candidate archive,
not a claim that the commit is the submitted version. The development source
copy under `method/development_snapshot/` is likewise labeled separately and
has its own file-level SHA256 manifest.

The archived current source tree and the archived source ZIP disagree with the older `SOURCE_PACKAGE_MANIFEST_REVISION5_4_1.json` on many files. Run `python tools/audit_local_candidates.py` for per-file SHA256 evidence in `PAPER_CANDIDATE_AUDIT.json`. The manifest's embedded `status: PASS` describes its own original package; it does not certify the later current tree or ZIP.

`evidence/figure3/source_archive/SOURCE_IDENTITY.wan.json` and `.post.json` record SHA256 identities of execution source. A local copy of similarly named runtime files exists elsewhere in the workspace, but key pipeline files differ in hash. Those copies have **not** been promoted to production source in this repository.
The read-only candidate comparison in `LOCAL_RUNTIME_HASH_AUDIT.json` found 8 matching files, 3 mismatches, 2 missing files, and 1 source outside the mapped runtime tree. This is why the original runtime archive is still required.

To establish the tag, obtain the actual submission PDF from the OpenReview submission record (or another dated submission receipt), match its hash to a local file, and identify the source bundle corresponding to that PDF. Preserve the original submission assets unchanged. If the source cannot be proven to match, archive it separately with an explicit uncertainty label instead of tagging it as the verified submitted source.
