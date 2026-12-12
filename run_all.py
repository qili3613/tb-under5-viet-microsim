import subprocess
import sys
import time

STEPS = ["01_main.py", "02_structural_scenarios.py", "03_targeting_scenarios.py", "04_component_scenarios.py",
         "05_alternative_analyses.py", "06_paired_differences.py", "07_calibration.py", "08_flow.py", "09_prcc.py",
         "10_scenario_summaries.py", "11_costs.py", "12_false_positive_harms.py", "13_unreported_treatment_curve.py",
         "14_reach.py", "15_figures.py"]

if __name__ == "__main__":
    start = time.time()
    only = sys.argv[1:]
    for s in STEPS:
        if only and s[:2] not in only:
            continue
        t = time.time()
        subprocess.run([sys.executable, s], check=True)
        print(f"{s} finished in {time.time() - t:.0f} s", flush=True)
    print(f"all steps finished in {(time.time() - start) / 60:.1f} min")
