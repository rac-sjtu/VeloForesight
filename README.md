# Temporary private transport for the VeloForesight candidate archive

This is a Git bundle of branch `candidate/local-archive`, commit `040cf94c0f81e253f3b867468843e28e639d8b1a`. It is **not** the verified submitted version, and no `submission-v1` tag exists. The bundle is split into two files because direct Git HTTPS access from the local shell was unavailable when this private archive was prepared.

Check the individual SHA256 values in `BUNDLE_MANIFEST.json`, then concatenate the parts in numeric order and verify the resulting bundle hash. On Linux/macOS:

```bash
cat candidate-local-archive.part01.bin candidate-local-archive.part02.bin > VeloForesight-candidate-local-archive.bundle
sha256sum VeloForesight-candidate-local-archive.bundle
git clone -b candidate/local-archive VeloForesight-candidate-local-archive.bundle VeloForesight
```

On PowerShell, use `[IO.File]::WriteAllBytes('VeloForesight-candidate-local-archive.bundle', (([IO.File]::ReadAllBytes('candidate-local-archive.part01.bin') + [IO.File]::ReadAllBytes('candidate-local-archive.part02.bin'))))` before `Get-FileHash -Algorithm SHA256` and `git clone`.

The actual Git branch must still be pushed from the local repository once GitHub Git transport is reachable. Do not treat these transport files as a substitute for `submission-v1` or a completed reproducibility branch.
