#!/usr/bin/env bash
# Reproduces every result and figure. Rough CPU time on two cores: about two hours,
# dominated by the transition tests (E6) and the protection experiments (E5, E9).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results figures
python3 experiments/e1_bank_frontier.py color results
python3 experiments/e1_bank_frontier.py surface results
python3 experiments/e2_validation.py results
python3 experiments/e234_identification.py results 3
python3 experiments/e4_monitoring_gls.py results
python3 experiments/e5_protection.py results 7,11,13,17,19
python3 experiments/e5_protection.py results 23,29,31,37,41
python3 experiments/e5_merge.py results
python3 experiments/e6_transitions.py color results
python3 experiments/e6_transitions.py surface results
python3 experiments/e7_synthesis.py results
python3 experiments/e8_synth_frontier.py color results
python3 experiments/e8_synth_frontier.py surface results
python3 experiments/e6b_synth_transitions.py color results
python3 experiments/e6b_synth_transitions.py surface results 1.0
python3 experiments/e9_targeted.py results 7 null
python3 experiments/e9_targeted.py results
python3 figures/make_figures.py results figures
python3 figures/fig2_schematic.py figures/Fig2_probe.pdf
