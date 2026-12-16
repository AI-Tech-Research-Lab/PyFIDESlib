#!/usr/bin/env bash
# Build fideslib_py: CMake clones and compiles its own pinned copy of FIDESlib (and FIDESlib's
# own vendored OpenFHE) entirely inside build/, then builds the Python wrapper against it. No
# submodules, no external install prefixes, nothing outside this repo -- see CMakeLists.txt's
# FIDESLIB_REPOSITORY/FIDESLIB_GIT_TAG cache variables to point at a fork or a different commit.
#
# Usage: ./build.sh [/path/to/python [cmake-options...]]
# PYFIDESLIB_BUILD_DIR selects a separate build tree for a local native checkout.
#
# First run compiles FIDESlib's vendored OpenFHE from scratch (~10-30 min); later runs are fast
# since OpenFHE is only rebuilt when missing or incompatible with the pinned FIDESlib.
set -e
cd "$(dirname "$0")"

# Absolute path on purpose: CMake resolves a bare `python3` against the source directory,
# records that non-existent path in the cache and silently falls back to whatever FindPython
# picks -- so `./build.sh` would ignore its own default interpreter.
PY="$(command -v "${1:-python3}")" || { echo "Interpreter not found: ${1:-python3}" >&2; exit 1; }
echo "Building against: $PY ($("$PY" --version))"

BUILD_DIR="${PYFIDESLIB_BUILD_DIR:-build}"
cmake -B "$BUILD_DIR" -S . -DPython_EXECUTABLE="$PY" -DCMAKE_BUILD_TYPE=Release "${@:2}"
cmake --build "$BUILD_DIR" -j"${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"

# Regenerate type stubs from the freshly built module so editors (Pylance/mypy) stay in sync
# with the bindings. Requires `uv`; skipped with a warning if absent -- the committed
# fideslib_py/_core.pyi then just stays as-is.
if command -v uv >/dev/null 2>&1; then
  echo "Regenerating stubs (fideslib_py/_core.pyi)..."
  PYTHONPATH="$PWD" uv tool run --python "$PY" --with numpy --from pybind11-stubgen \
    pybind11-stubgen fideslib_py._core --numpy-array-use-type-var \
    --enum-class-locations 'PlannerMode:fideslib_py._core' \
    --enum-class-locations 'SerType:fideslib_py._core' \
    --enum-class-locations 'SecretKeyDist:fideslib_py._core' -o .
  "$PY" - <<'PY'
from pathlib import Path
stub = Path("fideslib_py/_core.pyi")
stub.write_text("\n".join(line.rstrip() for line in stub.read_text().splitlines()) + "\n")
PY
else
  echo "WARNING: uv not found -- skipping stub regeneration; fideslib_py/_core.pyi may be stale."
fi

echo
echo "Done. Module at: $(ls fideslib_py/_core*.so)"
echo "Test with: $PY -c 'import sys; sys.path.insert(0, \"$PWD\"); import fideslib_py; print(\"ok\")'"
