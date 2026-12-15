#!/bin/bash

# Patch NetworkX and urdfpy for modern Python and NumPy using the active pip,
# or /isaac-sim/python.sh -m pip with --docker. Skip when urdfpy is absent.

# Find python directory
# If command line specified had --docker arg, then this assumes an official isaac lab or
# isaac sim docker is in use. For these, isaac sim is installed at the root.

arg=
if [[ $# -eq 0 ]]; then
    arg="none"
else
  if [[ "$1" = "--docker" ]]; then
    arg="--docker"
  else
    echo "Incorrect command line parameter. Only --docker is a valid command line param."
    exit 1
  fi
fi

# Runtime-only installs omit the optional asset-tools extra. Do not patch
# NetworkX (or fail the install) when URDF authoring is absent.
pip_command=(pip)
if [[ "$arg" = "--docker" ]]; then
    pip_command=(/isaac-sim/python.sh -m pip)
fi
if ! urdfpy_info=$("${pip_command[@]}" show urdfpy 2>/dev/null); then
    echo "urdfpy is not installed; skipping optional asset-tools compatibility patches"
    exit 0
fi
urdfpy_dir=$(printf '%s\n' "$urdfpy_info" | awk '/^Location:/ {print $2}')

python_dir=
if [[ "$arg" = "--docker" ]]; then
  python_dir=$(/isaac-sim/python.sh -m pip show "networkx" | grep "Location:" | awk '{print $2}')
else
  python_dir=$(pip show "networkx" | grep "Location:" | awk '{print $2}')
fi

# Base directory of networkx
base_dir="${python_dir}/networkx"

# Patching graph.py ------------------------------
file="$base_dir/classes/graph.py"
old_code="from collections import Mapping"
new_code="from collections.abc import Mapping"

# Check if the file exists
if [[ ! -f "$file" ]]; then
    echo "File not found: $file"
    exit 1
fi

# Use sed to replace code in file
sed -i "s|$old_code|$new_code|g" "$file"

# Patching coreviews.py ------------------------------
file="$base_dir/classes/coreviews.py"
old_code="from collections import Mapping"
new_code="from collections.abc import Mapping"

# Check if the file exists
if [[ ! -f "$file" ]]; then
    echo "File not found: $file"
    exit 1
fi

# Use sed to replace code in file
sed -i "s|$old_code|$new_code|g" "$file"

# Patching reportviews.py ------------------------------
file="$base_dir/classes/reportviews.py"
old_code="from collections import Mapping, Set, Iterable"
new_code="from collections.abc import Mapping, Set, Iterable"

# Check if the file exists
if [[ ! -f "$file" ]]; then
    echo "File not found: $file"
    exit 1
fi

# Use sed to replace code in file
sed -i "s|$old_code|$new_code|g" "$file"

# Patching dag.py ------------------------------
file="$base_dir/algorithms/dag.py"
old_code="from fractions import gcd"
new_code="from math import gcd"

# Check if the file exists
if [[ ! -f "$file" ]]; then
    echo "File not found: $file"
    exit 1
fi

# Use sed to replace code in file
sed -i "s|$old_code|$new_code|g" "$file"


# Patching lowest_common_ancestors.py ------------------------------
file="$base_dir/algorithms/lowest_common_ancestors.py"
old_code="from collections import defaultdict, Mapping, Set"
new_code1="from collections.abc import Mapping, Set"
new_code2="from collections import defaultdict"

# Check if the file exists
if [[ ! -f "$file" ]]; then
    echo "File not found: $file"
    exit 1
fi

# Use sed to replace code in file
sed -i "/$old_code/c\\
$new_code1\\
$new_code2" "$file"

# Patching graphml.py so that it uses int instead of np.int (which has been deprecated)
file="$base_dir/readwrite/graphml.py"
old_code='(np.int, "int"), (np.int8, "int"),'
new_code='(int, "int"), (np.int8, "int"),'

# Check if the file exists
if [[ ! -f "$file" ]]; then
    echo "File not found: $file"
    exit 1
fi

# Use sed to replace code in file
sed -i "s|$old_code|$new_code|g" "$file"

# Patching urdfpy so that it uses float instead of np.float (which has been
# deprecated since NumPy 1.20 and removed in NumPy 1.24+). urdfpy has multiple
# call sites — `urdfpy/utils.py:264`, `urdfpy/urdf.py:314`, `urdfpy/urdf.py:2618`,
# `urdfpy/urdf.py:470` (and possibly others depending on urdfpy version) — so
# patch the deprecation generically across both files instead of pinning each
# specific old_code line.
base_dir="${urdfpy_dir}/urdfpy"
for file in "$base_dir/urdf.py" "$base_dir/utils.py"; do
    if [[ ! -f "$file" ]]; then
        echo "File not found: $file"
        exit 1
    fi
    # Catch any `.astype(np.float)` regardless of LHS or inner expression.
    # Idempotent: a re-run is a no-op once the file is already patched.
    sed -i 's|\.astype(np\.float)|.astype(float)|g' "$file"
done
