# Vendored wheels (no PyPI, no mirror needed)

| folder | for | contents |
|---|---|---|
| `gui/` | this repository's `.venv` (Linux x86_64, CPython 3.12) | usd-core, Pillow, numpy (`requirements.txt`) |
| `isaac/` | the Isaac Sim python (3.11 = Isaac Sim 5.1, 3.12 = Isaac Sim 6.2) | openpi-client (built from Physical-Intelligence/openpi `packages/openpi-client`), websockets, msgpack, typing-extensions (`requirements-isaac.txt`) |

`scripts/setup.sh` checks `SHA256SUMS` and installs with `--offline --no-index`. uv comes from the sibling Real_to_sim
(`.tools/bin/uv` or `wheels/tools/uv-*.whl`). To refresh (on a machine with PyPI):

```bash
pip download --only-binary=:all: --no-deps --python-version 3.12 --implementation cp --abi cp312 --abi none \
  --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 --platform any -r requirements.txt -d wheels/gui
(cd wheels && find . -name '*.whl' | sort | sed 's#^\./##' | xargs sha256sum > SHA256SUMS)
```
