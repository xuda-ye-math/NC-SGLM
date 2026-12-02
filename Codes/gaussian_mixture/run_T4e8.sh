#!/bin/bash
# Rerun of the 4D mixture study for Tables 1 to 3 of table.py: the time T = 4e8 per chain (eight times the 5e7 of the
# earlier runs), the step sizes h = 2^-4, 2^-3.5, ..., 2^-1 from the smallest to the largest, and the single test
# function bump_mid_15. One run of simulate.jl per table, from the smallest batch size: Table 1 (SGLD, RC-SGLD and SGLM
# with P = 4, RC-SGLM with P = 2), then Table 2 (P = 8 and 4), then Table 3 (P = 16 and 8). The other settings are those
# of the earlier runs: models/multi10.toml, noise xsin with frequency 1.0, sig 1.0, seed 1, 32 chains. Each run writes
# results/run_T4.0e+08_multi10_xsin1.0_sig1.0_seed1_<name>/ with its progress.log; this driver logs to
# results/rerun_T4e8.log and stops at the first run that fails.
#
#   setsid nohup bash run_T4e8.sh
#
# then pool the three runs: python3 table.py results/run_T4.0e+08_..._P2_4 results/run_T4.0e+08_..._P4_8
# results/run_T4.0e+08_..._P8_16 tests=bump_mid_15
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$DIR/results"
exec >> "$DIR/results/rerun_T4e8.log" 2>&1
COMMON=(T=4e8 model=models/multi10.toml noise=xsin freq=1.0 sig=1.0 seed=1 hexps=4,3.5,3,2.5,2,1.5,1 tests=bump_mid_15)
echo "[$(date +%H:%M:%S)] driver started"
julia --project="$DIR" -t 32 "$DIR/simulate.jl" "${COMMON[@]}" configs=SGLD:4,RC-SGLD:4,SGLM:4,RC-SGLM:2 name=P2_4
julia --project="$DIR" -t 32 "$DIR/simulate.jl" "${COMMON[@]}" configs=SGLD:8,RC-SGLD:8,SGLM:8,RC-SGLM:4 name=P4_8
julia --project="$DIR" -t 32 "$DIR/simulate.jl" "${COMMON[@]}" configs=SGLD:16,RC-SGLD:16,SGLM:16,RC-SGLM:8 name=P8_16
echo "[$(date +%H:%M:%S)] driver finished"
