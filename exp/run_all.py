"""Run all experiments in sequence. Called by main test runner."""
import subprocess
import sys


def run_exp1():
    """Run experiment 1."""
    print("Running Experiment 1: Monte Carlo Comparison")
    import exp.exp1_comparison as e1
    e1.run_experiment1()


def run_exp2():
    """Run experiment 2."""
    print("Running Experiment 2: Algorithmic Validation")
    import exp.exp2_algorithm as e2
    e2.run_experiment2()


def run_exp3():
    """Run experiment 3."""
    print("Running Experiment 3: Target Convergence")
    import exp.exp3_convergence as e3
    e3.run_experiment3()


if __name__ == '__main__':
    run_exp1()
    run_exp2()
    run_exp3()
    print("All experiments complete. Results saved in /workspace/project/results/")
