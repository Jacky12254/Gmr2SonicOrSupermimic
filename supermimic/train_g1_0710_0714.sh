#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'HELP'
Usage: bash train_g1_0710_0714.sh [prepare|check|smoke|train]

prepare  Convert the 52 raw BVHs to 50 Hz G1 NPZ clips, using CPU workers.
check    Verify all 52 NPZ clips using mjlab's MotionLoader. No GPU required.
smoke    Train on one clip per batch, 128 environments and 101 iterations by default.
train    Train one G1 policy on all 52 clips. This is the default.

Put this script at the SuperMimic repo root. GMR, mjlab_research, 0710 and
0714 are sibling directories. Default NPZ folder: ../motions/0710_0714.
If all required NPZs are present, check/smoke/train can run from those alone.
Environment overrides: SUPERMIMIC_ROOT, GMR_ROOT, MJLAB_ROOT, DATA_ROOT,
MOTION_DIR, PREP_JOBS,
NUM_ENVS, ITERATIONS, SAVE_INTERVAL, RUN_NAME, WANDB_MODE.
HELP
}

mode=${1:-train}
case "$mode" in
  -h|--help|help) usage; exit 0 ;;
  prepare|check|smoke|train) ;;
  *) usage >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { usage >&2; exit 2; }

fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }

launcher=$(realpath -- "${BASH_SOURCE[0]}")
script_dir=$(dirname -- "$launcher")
supermimic_root=$(realpath -m -- "${SUPERMIMIC_ROOT:-$script_dir}")
workspace=$(dirname -- "$supermimic_root")
GMR_ROOT=$(realpath -m -- "${GMR_ROOT:-$workspace/GMR}")
MJLAB_ROOT=$(realpath -m -- "${MJLAB_ROOT:-$workspace/mjlab_research}")
DATA_ROOT=$(realpath -m -- "${DATA_ROOT:-$workspace}")
MOTION_DIR=$(realpath -m -- "${MOTION_DIR:-$workspace/motions/0710_0714}")
target_xml="$MJLAB_ROOT/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
supermimic_python="$supermimic_root/.venv/bin/python"
gmr_python="$GMR_ROOT/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1
[[ -f "$supermimic_root/src/supermimic/scripts/train.py" ]] ||
  fail "SuperMimic repository not found at $supermimic_root."
[[ -f "$target_xml" ]] || fail "G1 model not found at $target_xml."

sources=()
outputs=()
add_batch() {
  local group=$1 first=$2 last=$3 number name
  for ((number=first; number<=last; number++)); do
    printf -v name 'motion%03d_chr01' "$number"
    sources+=("$DATA_ROOT/$group/$name.bvh")
    outputs+=("$MOTION_DIR/${group}_$name.npz")
  done
}
add_batch 0710 101 132
add_batch 0714 133 152

ensure_environment() {
  local repo=$1
  [[ -x "$repo/.venv/bin/python" ]] && return 0
  command -v uv >/dev/null || fail "Install uv, then build the environment in $repo."
  (cd -- "$repo" && uv sync --frozen --no-dev --python 3.13)
}

convert_one() (
  set -euo pipefail
  local source=$1 name group output log scratch
  name=$(basename -- "${source%.bvh}")
  group=$(basename -- "$(dirname -- "$source")")
  output="$MOTION_DIR/${group}_$name.npz"
  log="$MOTION_DIR/prepare_logs/${group}_$name.log"
  if [[ -s "$output" && ! "$source" -nt "$output" &&
        ! "$launcher" -nt "$output" &&
        ! "$GMR_ROOT/scripts/bvh_to_robot.py" -nt "$output" &&
        ! "$GMR_ROOT/general_motion_retargeting/ik_configs/bvh_neuron_to_g1.json" -nt "$output" &&
        ! "$GMR_ROOT/scripts/gmr_pkl_to_supermimic.py" -nt "$output" &&
        ! "$target_xml" -nt "$output" ]]; then
    printf 'Cached %s\n' "$output"
    return
  fi

  scratch=$(mktemp -d "$MOTION_DIR/.convert.XXXXXXXX")
  trap 'rm -rf -- "$scratch"' EXIT
  if {
    # These captures start with a zero-rotation calibration pose at the origin.
    # Drop it, and rebase X/Z in the Y-up BVH so IK does not have to
    # converge from the model origin to a distant capture-room start.
    "$gmr_python" - "$source" "$scratch/motion.bvh" <<'PYCODE' &&
import sys

with open(sys.argv[1], "rb") as raw:
    header = []
    for line in raw:
        header.append(line)
        if line.startswith(b"Frame Time:"):
            break
    pose = raw.readline()
    if not pose:
        raise ValueError(f"Missing motion frames: {sys.argv[1]}")
    values = list(map(float, pose.split()))
    calibration = (
        len(values) == 180 and values[0] == values[2] == 0
        and abs(values[1] - 97.12) < 0.01 and not any(values[3:])
    )
    if calibration:
        for idx, line in enumerate(header):
            if line.startswith(b"Frames:"):
                count = int(line.partition(b":")[2])
                if count < 3:
                    raise ValueError(f"Too few actual frames: {sys.argv[1]}")
                header[idx] = f"Frames: {count - 1}\n".encode()
                break
        else:
            raise ValueError(f"Missing Frames header: {sys.argv[1]}")
        pose = raw.readline()
    if not pose:
        raise ValueError(f"Missing capture pose: {sys.argv[1]}")
    origin = pose.split()
    start_x, start_z = float(origin[0]), float(origin[2])

    def recentered(line):
        x, y, z, angles = line.split(None, 3)
        x = f"{float(x) - start_x:.6f}".encode()
        z = f"{float(z) - start_z:.6f}".encode()
        return b" ".join((x, y, z, angles))

    with open(sys.argv[2], "wb") as clean:
        clean.writelines(header)
        clean.write(recentered(pose))
        for line in raw:
            if line.strip():
                clean.write(recentered(line))
PYCODE
    PYTHONPATH="$GMR_ROOT" "$gmr_python" "$GMR_ROOT/scripts/bvh_to_robot.py" \
      --bvh_file "$scratch/motion.bvh" --format neuron --robot unitree_g1 --no-viz \
      --save_path "$scratch/motion.pkl" &&
    "$gmr_python" "$GMR_ROOT/scripts/gmr_pkl_to_supermimic.py" "$scratch/motion.pkl" \
      --quat-order xyzw --target-g1-xml "$target_xml" --output "$scratch/motion.npz" &&
    mv -f -- "$scratch/motion.npz" "$output"
  } >"$log" 2>&1; then
    printf 'Converted %s/%s\n' "$group" "$name"
  else
    printf 'Failed %s; see %s\n' "$source" "$log" >&2
    tail -n 15 -- "$log" >&2
    exit 1
  fi
)

prepare_motions() {
  local jobs=${PREP_JOBS:-4} source
  [[ "$jobs" =~ ^[1-9][0-9]*$ ]] || fail "PREP_JOBS must be a positive integer."
  for source in "${sources[@]}"; do
    [[ -s "$source" ]] || fail "Missing raw BVH: $source. Supply the raw folders or all 52 prepared NPZs."
  done
  [[ -f "$GMR_ROOT/scripts/gmr_pkl_to_supermimic.py" ]] || fail "GMR converter not found at $GMR_ROOT."
  ensure_environment "$GMR_ROOT"
  mkdir -p -- "$MOTION_DIR/prepare_logs"
  export GMR_ROOT MOTION_DIR gmr_python target_xml launcher
  export -f convert_one
  printf '%s\0' "${sources[@]}" |
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    xargs -0 -r -P "$jobs" -n 1 bash -c 'set -e; convert_one "$1"' _
}

if [[ "$mode" == prepare ]]; then
  prepare_motions
  printf 'Prepared %s clips under %s\n' "${#outputs[@]}" "$MOTION_DIR"
  exit 0
fi

ensure_environment "$supermimic_root"
export PYTHONPATH="$supermimic_root/src:$MJLAB_ROOT/src"
if [[ "$mode" != check ]]; then
  "$supermimic_python" - <<'PY'
import torch
import warp

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Run on a GPU node and check nvidia-smi and the driver.")
torch.zeros(1, device="cuda:0")
print(f"GPU: {torch.cuda.get_device_name(0)}; Warp: {warp.get_device('cuda:0')}", flush=True)
PY
fi

for output in "${outputs[@]}"; do
  if [[ ! -s "$output" ]]; then
    [[ "$mode" != check ]] || fail "Missing NPZ: $output. Run prepare or upload the prepared dataset."
    prepare_motions
    break
  fi
done

"$supermimic_python" - "$target_xml" "${outputs[@]}" <<'PY'
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import mujoco
import torch
from mjlab.tasks.tracking.mdp.commands import MOTION_FIELDS, MotionLoader

xml, *files = sys.argv[1:]
model = mujoco.MjModel.from_xml_path(xml)
joint_names = [
    model.joint(index).name
    for index in range(model.njnt)
    if model.jnt_type[index] == mujoco.mjtJoint.mjJNT_HINGE
]
motions = MotionLoader(files, SimpleNamespace(joint_names=joint_names), device="cpu")
if len(joint_names) != 29 or motions.fps != 50:
    raise SystemExit(f"Expected G1 29-DoF data at 50 Hz, found {len(joint_names)} DoF at {motions.fps} Hz.")
for field in MOTION_FIELDS:
    value = getattr(motions, field)
    width = 29 if field.startswith("joint_") else 4 if field == "root_quat_w" else 3
    if value.shape != (motions.time_step_total, width) or not torch.isfinite(value).all():
        raise SystemExit(f"Invalid {field}: {tuple(value.shape)} or nonfinite values.")
norm = torch.linalg.vector_norm(motions.root_quat_w, dim=1)
if not torch.allclose(norm, torch.ones_like(norm), atol=1e-4, rtol=0):
    raise SystemExit("Non-unit root quaternion found in the prepared dataset.")
counts = Counter(Path(file).name.split("_", 1)[0] for file in files)
print(f"Validated {len(files)} clips: {dict(counts)}; {motions.time_step_total:,} frames at {motions.fps:g} Hz.")
PY
[[ "$mode" != check ]] || exit 0

if [[ "$mode" == smoke ]]; then
  selected=("${outputs[0]}" "${outputs[32]}")
  default_envs=128
  default_iterations=101
  default_save=100
  sampling=start
else
  selected=("${outputs[@]}")
  default_envs=1024
  default_iterations=100000
  default_save=1000
  sampling=return
fi
envs=${NUM_ENVS:-$default_envs}
iterations=${ITERATIONS:-$default_iterations}
save_interval=${SAVE_INTERVAL:-$default_save}
for positive in "$envs" "$iterations" "$save_interval"; do
  [[ "$positive" =~ ^[1-9][0-9]*$ ]] || fail "NUM_ENVS, ITERATIONS and SAVE_INTERVAL must be positive integers."
done

[[ "$MOTION_DIR" != *,* ]] || fail "MOTION_DIR cannot contain a comma because the training CLI uses commas to separate clips."
motion_file=$(IFS=,; printf '%s' "${selected[*]}")
stamp=$(date +%Y%m%d-%H%M%S)
cd -- "$supermimic_root"
mkdir -p logs
log="logs/g1-0710-0714-$mode-$stamp-$$.log"
export WANDB_MODE=${WANDB_MODE:-offline}
printf 'Mode %s | %s clips | %s environments | %s iterations | CUDA device 0\n' \
  "$mode" "${#selected[@]}" "$envs" "$iterations"
printf 'Launcher log: %s/%s\n' "$supermimic_root" "$log"

"$supermimic_python" -u src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion-file "$motion_file" --device cuda:0 --num-envs "$envs" \
  --runner.run-name "${RUN_NAME:-g1-0710-0714-$mode-$stamp}" \
  --runner.sampling-mode "$sampling" --runner.max-iterations "$iterations" \
  --runner.save-interval "$save_interval" \
  2>&1 | tee "$log"
