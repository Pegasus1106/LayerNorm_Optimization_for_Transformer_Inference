# Copy to scripts/asu_config.sh and fill in the values that already worked for
# your A100 lab. Do not copy partition or GPU names from internet examples.
# scripts/asu_config.sh is git-ignored.

# Slurm request (passed to sbatch by `scripts/run_gpu_job.sh submit`)
LN_SBATCH_ACCOUNT=""        # e.g. the account/group used in the lab (-A)
LN_SBATCH_PARTITION=""      # partition used for the A100 lab (-p)
LN_SBATCH_QOS=""            # QoS if your lab used one (-q), else leave empty
LN_SBATCH_GPUS=""           # the exact GPU request from the lab, e.g. the value after --gres= or -G
LN_SBATCH_GPU_FLAG="--gres" # "--gres" or "-G", whichever the lab used
LN_SBATCH_TIME="02:00:00"
LN_SBATCH_CPUS="8"
LN_SBATCH_MEM="32G"
LN_SBATCH_EXTRA=""          # any other flags the lab required (e.g. --exclusive if permitted)

# Software environment, run before every stage. Use the module names and
# Python environment that worked in the lab.
ln_setup_env() {
  # module purge
  # module load <cuda module from the lab>
  # module load <python/mamba module from the lab>
  # source activate <env with torch>   (or: source ~/venvs/ln/bin/activate)
  :
}
