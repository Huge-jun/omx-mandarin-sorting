#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' \
        'Usage: bash training/record_demo.sh {left|right} {large|small} [--episodes=N] [--resume=DATASET] [--check]' \
        '  --episodes=N      Number of episodes to add in this run' \
        '  --resume=DATASET   Folder name of an existing recording in datasets/' \
        '  --check            Validate configuration without recording'
}

if [[ ${1:-} == --help ]]; then
    usage
    exit 0
fi
if [[ $# -lt 2 || ! "$1" =~ ^(left|right)$ || ! "$2" =~ ^(large|small)$ ]]; then
    usage >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
arm=$1
size=$2
default_episodes=1
if [[ "$arm" == left || "$size" == small ]]; then
    default_episodes=50
fi
episodes=${OMX_DEMO_EPISODES:-$default_episodes}
resume_dataset=${OMX_DEMO_RESUME:-}
check_config=false
shift 2
while (( $# > 0 )); do
    case "$1" in
        --episodes=*) episodes=${1#*=} ;;
        --episodes)
            episodes=${2:-}
            if (( $# > 1 )); then shift; fi
            ;;
        --resume=*)
            resume_dataset=${1#*=}
            if [[ -z "$resume_dataset" ]]; then
                printf '%s\n' '--resume requires a dataset folder name.' >&2
                exit 2
            fi
            ;;
        --resume)
            if [[ -z ${2:-} || "$2" == --* ]]; then
                printf '%s\n' '--resume requires a dataset folder name.' >&2
                exit 2
            fi
            resume_dataset=$2
            shift
            ;;
        --check) check_config=true ;;
        --help) usage; exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done
if [[ ! "$episodes" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s\n' '--episodes must be a positive integer.' >&2
    exit 2
fi
camera_spec="$(.venv/bin/python -c '
import json
import sys
from src.vision.capture_camera import recording_camera_settings

cameras = recording_camera_settings(sys.argv[1])
print(cameras["top"]["index_or_path"], cameras["wrist"]["index_or_path"])
print(json.dumps(cameras))
' "$arm")"
read -r top wrist <<< "${camera_spec%%$'\n'*}"
cameras="${camera_spec#*$'\n'}"
follower="/dev/omx_follower_$arm"
leader="/dev/omx_leader_$arm"

if [[ "$check_config" == false ]]; then
    missing=0
    for device in "$top" "$wrist" "$follower" "$leader"; do
        if [[ ! -c "$device" || ! -r "$device" || ! -w "$device" ]]; then
            printf 'Device unavailable: %s\n' "$device" >&2
            missing=1
        fi
    done
    if (( missing )); then
        exit 1
    fi
fi

demo_name="omx_${arm}_${size}_$(date +%Y%m%d_%H%M%S)"
resume=false
if [[ -n "$resume_dataset" ]]; then
    demo_name=$resume_dataset
    if [[ "$demo_name" != "omx_${arm}_${size}_"* || "$demo_name" == */* ||
          ! -f "$PWD/datasets/$demo_name/meta/info.json" ]]; then
        printf 'Recording dataset for %s %s not found: %s\n' "$arm" "$size" "$demo_name" >&2
        exit 1
    fi
    resume=true
fi
exec .venv/bin/lerobot-record \
    --robot.type=omx_follower --robot.port="$follower" --robot.id="omx_follower_$arm" \
    --robot.calibration_dir="$PWD/calibration/follower" --robot.cameras="$cameras" \
    --teleop.calibration_dir="$PWD/calibration/leader" --teleop.type=omx_leader --teleop.port="$leader" --teleop.id="omx_leader_$arm" \
    --pick_target.enabled=true --roi_path="$PWD/roi_config.json" --roi_arm="$arm" --roi_target_size="$size" \
    --dataset.repo_id="local/$demo_name" --dataset.root="$PWD/datasets/$demo_name" \
    --dataset.single_task="Approach, grasp, and lift the $size tangerine" \
    --dataset.num_episodes="$episodes" --dataset.episode_time_s=20 --dataset.fps=10 \
    --dataset.push_to_hub=false --play_sounds=false --resume="$resume" --check_config="$check_config"
