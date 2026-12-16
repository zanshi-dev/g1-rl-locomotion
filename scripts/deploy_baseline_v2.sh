#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
binary=${G1_SIM2SIM:-"$root/deploy_cpp/build/g1_sim2sim"}
scene=${G1_SCENE:-"$root/assets/g1/scene_29dof.xml"}
if [[ -n ${G1_MODEL_DIR:-} ]]; then
  policy="$G1_MODEL_DIR/policy.onnx"
  config="$G1_MODEL_DIR/deploy.yaml"
else
  policy="$root/policies/v2_baseline_v2_seed42/exported/policy.onnx"
  config="$root/policies/v2_baseline_v2_seed42/params/deploy.yaml"
fi

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  printf '%s\n' 'BaselineV2 defaults to the flat scene and the archived 3499 export.' \
    'G1_SIM2SIM selects the executable, G1_SCENE the MJCF, G1_MODEL_DIR the paired artifact directory.'
  [[ ! -x $binary ]] || exec "$binary" --help
  exit 0
fi
if [[ ! -x $binary ]]; then
  printf 'C++ executable missing: %s\n' "$binary" >&2
  exit 1
fi
for file in "$scene" "$policy" "$config"; do
  if [[ ! -s $file ]]; then
    printf 'Required file missing: %s\n' "$file" >&2
    exit 1
  fi
done

exec "$binary" --model "$scene" --policy "$policy" --config "$config" "$@"
