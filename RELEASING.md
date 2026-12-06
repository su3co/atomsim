# Releasing atomsim

A release is a tag `v<version>` pushed to GitHub. The workflow
`.github/workflows/workflow.yml` then builds every wheel and the sdist, tests
them, checks that the tag matches the package version and publishes to PyPI
through trusted publishing (OpenID Connect from the GitHub environment `pypi`;
there is no token or secret). PyPI accepts `atomsim` from exactly that
workflow file and environment. Nothing else publishes. The releases so far
are in [CHANGELOG.md](CHANGELOG.md).

## The version, in one place

The version is `version` under `[workspace.package]` in `Cargo.toml`. The
crates inherit it, maturin copies it into the Python package metadata
(`pyproject.toml` declares it `dynamic`), and `atomsim.__version__` reports it.
Change it there only, then refresh the lock file with `cargo update --workspace`.

## Before tagging

1. `main` holds everything for the release, and the `tests` workflow is green
   on its last commit.
2. The `wheels` workflow, run by hand on that commit (Actions, "Run
   workflow"), is green: every wheel built, installed in a clean environment
   and tested on its platform, the sdist built from source, the Rust tests
   passed on macOS and Windows.
   The GPU path, which CI cannot run: on a machine with an NVIDIA GPU,
   install the Linux wheel from that run's artifacts in a fresh virtual
   environment and run `atomsim validate --device cuda:0`.
3. `docs/guide/install.md` no longer says that PyPI has an older version
   than the pages describe (the note stands between two releases).
4. The version in `Cargo.toml` is the one to release and has never been
   uploaded to PyPI before. A file name cannot be uploaded twice, also not
   after deleting it.

## Tag and publish

```bash
git checkout main && git pull
git tag -a v0.1.1 -m "atomsim 0.1.1"      # the version in Cargo.toml
git push origin v0.1.1
```

Follow the run under Actions. The job "publish to PyPI" waits for every build
and test job and for the tag check; if the `pypi` environment has required
reviewers, approve the deployment there. A tag that does not match the version
stops the run before anything is uploaded: delete the tag
(`git push origin :refs/tags/v0.1.1`), fix, and tag again.

## After publishing

- https://pypi.org/project/atomsim/ shows the new version with five wheels
  (`manylinux_2_28_x86_64`, `manylinux_2_28_aarch64`, `macosx_11_0_arm64`,
  `macosx_10_13_x86_64`, `win_amd64`, all `cp310-abi3`) and the sdist.
- In a fresh virtual environment: `pip install atomsim==<version>`, then
  `python .github/scripts/smoke_test.py`.
