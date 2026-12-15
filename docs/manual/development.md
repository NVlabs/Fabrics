<div id="development"></div>

# Development and tests

## Unit tests

From the checkout, in an environment with the [runtime dependencies](installation.md):

```bash
python -m pip install pytest
python -m pytest tests/
```

`./run_tests.sh` runs the same suite quietly. The first session fetches the
pinned [asset trees](asset-trees.md) into the Hugging Face cache. The default
suite needs no Kit application: it covers USD composition, session isolation,
random-state URDF/USD forward kinematics, Jacobian and velocity comparisons,
child joint-frame offsets, and parser and behaviour references. Tests that need
CUDA require a GPU; asset regeneration and simulator checks are separate.

Test files are named `*_test.py`. The `tests/test_*.py` scripts are opt-in
diagnostics, kept out of collection because several do simulator work when they
are imported. Run them explicitly; the simulator ones are listed in
[Isaac Lab examples](isaac-lab.md#simulator-checks). `./run_tests.sh --isaacsim`
runs the simulator tracking suite.

Behaviour references live under `tests/goldens/`. Regenerate one only for a
reviewed, intentional behaviour change, following
[`tests/goldens/README.md`](../../tests/goldens/README.md).

The suite caps the thread pools of PyTorch, OpenMP and the BLAS libraries at four
threads per process so that it can share a host; set `DEX_TEST_THREADS` to raise
the cap.

## Documentation

This manual is built with Sphinx from `docs/manual/` and needs no simulator, GPU
or PyTorch, but it does need Python 3.11 or newer. Use a separate environment for
it:

```bash
python -m venv .venv-docs
.venv-docs/bin/python -m pip install -r docs/requirements.txt
```

The navigation links to the companion manuals of Dex, DexRL and DexScale. Their
addresses come from the environment variables `docs/site.toml` names; set them to
the published sites, or to placeholders for a local check:

```bash
export DEX_DOCS_URL=https://example.invalid/dex
export DEX_RL_DOCS_URL=https://example.invalid/dex-rl
export DEX_SCALE_DOCS_URL=https://example.invalid/dex-scale
```

Then build, check or preview:

| Command | Does |
| --- | --- |
| `make docs-build DOCS_PYTHON=.venv-docs/bin/python` | Strict build of the website into `site/` |
| `make docs-check DOCS_PYTHON=.venv-docs/bin/python` | The documentation tests, the command check, the strict build and the link check |
| `make docs-serve DOCS_PYTHON=.venv-docs/bin/python` | Live preview on `http://127.0.0.1:8001` |

`tests/docs_build_test.py` also runs in the default suite on Python 3.11 or
newer; on Python 3.10 the suite skips it, and `make docs-check` covers it.

The build stages `docs/manual/` into `.docs-build/` and binds links to repository
files to the revision being built. It refuses a project medium whose bytes
differ from `docs/assets/media/provenance.json`, for example a Git LFS pointer
that was never pulled: run `git lfs pull` first.

The command check, `scripts/docs/check_examples.py`, reads every shell command in
the README and the manual. For each repository script it runs, it checks that the
file exists and that every option is one the script declares, including the Isaac
Lab launcher options at the pinned revision. It checks names, not values, and
imports or runs nothing.

## Publishing the manual

[`.github/workflows/docs-pages.yml`](../../.github/workflows/docs-pages.yml) builds
and checks the manual and deploys `site/` to GitHub Pages on a published release
or a manual run. It reads the repository address from the workflow context, the
site address from the repository's Pages settings and the companion manuals'
addresses from the repository variables `DEX_DOCS_URL`, `DEX_RL_DOCS_URL` and
`DEX_SCALE_DOCS_URL`. Nothing in this repository names a host.
