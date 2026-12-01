# Settings for the run/ scripts. Edit this file only.

# Python to use. Empty = ./.venv (made by run/1_setup.sh).
PYTHON="${PYTHON:-}"
# auto picks cuda > mps > cpu.
DEVICE="${DEVICE:-auto}"
# Split the work across several machines: PART=2/6 runs share 2 of 6. Empty = all jobs.
PART="${PART:-}"
# Frozen split of the remaining work (scripts/plan.py). Used with PART when the file exists.
PLAN="${PLAN:-run/plan.json}"

# SLURM, used only when a step is run with the "slurm" argument.
# Fill these in from the cluster's documentation (leave a value empty to omit it).
SLURM_ACCOUNT=""
SLURM_PARTITION=""
SLURM_QOS=""
SLURM_GRES="gpu:1"
SLURM_TIME="1-00:00:00"     # per job; a job that runs out of time resumes when the step is rerun
SLURM_MEM="32G"
SLURM_CPUS="4"
SLURM_MAX_PARALLEL="10"     # at most this many jobs at once
