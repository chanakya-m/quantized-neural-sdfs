#!/usr/bin/env bash
# QAT as the main experiment (tiers 1 and 2, decided 2026-11-11), one step for all machines.
# Run on every machine with the same N:  PART=k/N bash run/18_qat_settings.sh
# Every QAT and control run also gets the field checks (evaluate_extra.py, evaluate_round3.py) right
# after it is trained, on the same machine (eval: extra: true in the configs). No separate eval step needed.
# In order (each config split into N shares):
#   configs/qat.yaml, qat_control.yaml, qat_all.yaml   70 finished runs: field checks only
#   configs/qat_settings.yaml  150 jobs  standard shapes, 8/6 bits x pc/pt and 4-bit pt, all six methods
#   configs/qat_shapenet.yaml  210 jobs  ShapeNet shapes, all six settings + control
#   configs/seeds_more.yaml     48 jobs  training of seeds 1, 2 on four standard shapes (sources for qat_seeds)
#   configs/qat_ablation.yaml  455 jobs  HotSpot Eikonal ablation, all six settings + control
#   configs/qat_seeds.yaml     504 jobs  seeds 1, 2, all six settings + control
#   configs/igr_normals.yaml    15 jobs  IGR with normals, PTQ + field checks (2026-11-13)
# qat_seeds jobs whose seed model another machine is still training report WAITING; run the step again
# when every machine has finished to pick them up.
# First, the controls (ft4pc) trained before 2026-11-11 were evaluated only at 4-bit per-channel; they
# get the other PTQ settings now, split over the machines by position (rows already present are skipped).
source "$(dirname "$0")/common.sh"
PLAN=""
pick_python
# CONFIGS picks the job groups (default: all, in this order). Two pools of machines can take different groups so
# they never run the same job.
CONFIGS="${CONFIGS:-qat qat_control qat_all qat_settings qat_shapenet seeds_more qat_ablation qat_seeds igr_normals}"
# The groups in SHARED can be split between two pools of machines (2026-11-12): one pool takes shares 10..15 of 15
# (its workers set SHARED_PART=(9+k)/15), the other sets SHARED_POOL=1-9/15 and divides shares 1..9 of 15 with its
# own PART=k/M, for any number M of machines. Every other group uses PART alone. All machines of a pool must use the
# same M.
SHARED="qat_ablation qat_seeds"
k=1; n=1
if [ -n "${PART:-}" ]; then k=${PART%%/*}; n=${PART##*/}; fi
i=0
for d in runs/*/*_50000_ft4pc; do
  [ -d "$d" ] || continue
  [ "${NSDFQ_MODE:-}" = "train" ] && continue   # evaluation only (NSDFQ_MODE, see scripts/sweep.py)
  case " $CONFIGS " in *" qat_control "*) ;; *) continue ;; esac   # the controls go with qat_control
  i=$((i + 1))
  [ $(( (i - 1) % n + 1 )) -eq "$k" ] || continue
  # several workers on one machine (WORKERS): a local lock per control run, so each is evaluated by one worker only
  lk="${NSDFQ_LOCK_DIR:-/tmp/nsdfq_locks}/control__$(basename "$(dirname "$d")")__$(basename "$d").lock"
  mkdir -p "$(dirname "$lk")"
  if command -v flock > /dev/null; then
    ( flock -n 9 || { echo "== control eval $d busy (another worker)"; exit 0; }
      echo "== control eval $d"
      "$PYTHON" scripts/evaluate.py "$d" --device "$DEVICE" --mc-res 256 ) 9> "$lk" || true
  else
    echo "== control eval $d"
    "$PYTHON" scripts/evaluate.py "$d" --device "$DEVICE" --mc-res 256 || true
  fi
done
status=0
MAIN_PART="${PART:-}"
# LAST_METHODS (2026-11-13, default igr): every group is first run without these methods, then a second pass runs
# only these, so IGR jobs come after all other jobs of every group. LAST_METHODS="" gives one pass as before.
LAST_METHODS="${LAST_METHODS-igr}"
# SKIP_METHODS (2026-11-13, default igr): methods this machine never runs. All remaining IGR work (seed models,
# igr_normals, IGR QAT) ran on a separate pool of machines, so IGR is skipped by default. Set SKIP_METHODS=""
# to run it. Comma list.
SKIP_METHODS="${SKIP_METHODS-igr}"
if [ -n "$LAST_METHODS" ] && [ "$LAST_METHODS" != "$SKIP_METHODS" ]; then PASSES="rest last"
elif [ -n "$LAST_METHODS" ]; then PASSES="rest"; else PASSES="all"; fi
for pass in $PASSES; do
  case $pass in
    rest) export NSDFQ_SKIP_METHODS="$LAST_METHODS${SKIP_METHODS:+,$SKIP_METHODS}" NSDFQ_ONLY_METHODS=""
          label="; without $LAST_METHODS${SKIP_METHODS:+,$SKIP_METHODS}" ;;
    last) export NSDFQ_SKIP_METHODS="$SKIP_METHODS" NSDFQ_ONLY_METHODS="$LAST_METHODS"; label="; only $LAST_METHODS" ;;
    all)  export NSDFQ_SKIP_METHODS="$SKIP_METHODS" NSDFQ_ONLY_METHODS=""; label="${SKIP_METHODS:+; without $SKIP_METHODS}" ;;
  esac
  for c in $CONFIGS; do
    PART="$MAIN_PART"; POOL=""
    case " $SHARED " in *" $c "*)
      if [ -n "${SHARED_PART:-}" ]; then PART="$SHARED_PART"; elif [ -n "${SHARED_POOL:-}" ]; then POOL="$SHARED_POOL"; fi ;;
    esac
    echo "==== configs/$c.yaml (part ${PART:-all}${POOL:+ of pool $POOL}$label)"
    sweep "configs/$c.yaml" || status=1   # a failed or waiting job must not stop the later configs
  done
done
# Unblocked work runs first: every group above skips jobs whose source model is not trained yet (WAITING). At the
# end, one more pass over qat_seeds picks up the jobs whose seed model was finished meanwhile, here or by another
# session (2026-11-13).
case " $CONFIGS " in *" qat_seeds "*)
  export NSDFQ_SKIP_METHODS="$SKIP_METHODS" NSDFQ_ONLY_METHODS=""
  PART="$MAIN_PART"; POOL=""
  if [ -n "${SHARED_PART:-}" ]; then PART="$SHARED_PART"; elif [ -n "${SHARED_POOL:-}" ]; then POOL="$SHARED_POOL"; fi
  echo "==== configs/qat_seeds.yaml again (part ${PART:-all}${POOL:+ of pool $POOL}): jobs unblocked meanwhile"
  sweep "configs/qat_seeds.yaml" || status=1 ;;
esac
export NSDFQ_SKIP_METHODS="" NSDFQ_ONLY_METHODS=""
PART="$MAIN_PART"; POOL=""
exit $status
