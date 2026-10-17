"""
TNBC Multimodal Spatial Pathology & sFRP4 Project
Master Pipeline Orchestrator: Unified Execution of Phases 1 to 5

This script triggers each phase algorithm sequentially:
  - Phase 1: Cohort Selection, Harmonization & Slide QC (src/phase1_cohort_curation.py)
  - Phase 2: Computational Pathology & Spatial Feature Extraction (src/phase2_wsi_processor.py)
  - Phase 3: Multimodal Integration & Attention-MIL Modeling (src/phase3_multimodal_integrator.py)
  - Phase 4: Spatial Biomarker Evaluation & Niche Mapping (src/phase4_spatial_evaluator.py)
  - Phase 5: TNBC Heterogeneity Deconvolution & Clinical Validation (src/phase5_heterogeneity_validator.py)

Usage:
  python run_pipeline.py
  python run_pipeline.py --phases 1 4 5
  python run_pipeline.py --skip-phases 2 3
"""

import sys
import os
import time
import argparse
import subprocess
import logging
from pathlib import Path
from typing import List, Dict, Any

# Configure Master Logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("Pipeline_Orchestrator")


def get_python_executable(workspace_root: Path) -> Path:
    """Detects and returns the project virtual environment Python executable if available."""
    venv_py_win = workspace_root / ".venv" / "Scripts" / "python.exe"
    venv_py_unix = workspace_root / ".venv" / "bin" / "python"
    
    if venv_py_win.exists():
        return venv_py_win
    elif venv_py_unix.exists():
        return venv_py_unix
    else:
        return Path(sys.executable)


def run_phase_process(phase_num: int, script_path: Path, args: List[str], python_exe: Path, workspace_root: Path) -> Dict[str, Any]:
    """Executes a single phase algorithm as a subprocess, logging output and measuring elapsed time."""
    cmd = [str(python_exe), str(script_path)] + args
    cmd_str = " ".join(cmd)
    
    logger.info("=" * 80)
    logger.info("STARTING PHASE %d: %s", phase_num, script_path.name)
    logger.info("Command: %s", cmd_str)
    logger.info("=" * 80)
    
    t_start = time.time()
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(workspace_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        
        # Stream live output
        for line in iter(proc.stdout.readline, ''):
            if line:
                print(line, end='', flush=True)
                
        proc.stdout.close()
        return_code = proc.wait()
        t_elapsed = time.time() - t_start
        
        status = "SUCCESS" if return_code == 0 else f"FAILED (Exit Code {return_code})"
        if return_code == 0:
            logger.info("PHASE %d COMPLETED SUCCESSFULLY in %.2f seconds.", phase_num, t_elapsed)
        else:
            logger.error("PHASE %d FAILED with exit code %d in %.2f seconds.", phase_num, return_code, t_elapsed)
            
        return {
            "phase": phase_num,
            "script": script_path.name,
            "status": status,
            "return_code": return_code,
            "elapsed_seconds": round(t_elapsed, 2)
        }
    except Exception as e:
        t_elapsed = time.time() - t_start
        logger.exception("Exception occurred while executing Phase %d: %s", phase_num, str(e))
        return {
            "phase": phase_num,
            "script": script_path.name,
            "status": f"EXCEPTION: {str(e)}",
            "return_code": -1,
            "elapsed_seconds": round(t_elapsed, 2)
        }


def print_summary_table(results: List[Dict[str, Any]]):
    """Renders a clean terminal summary table of all pipeline phases."""
    print("\n" + "=" * 90)
    print("MASTER PIPELINE EXECUTION SUMMARY")
    print("=" * 90)
    header = f"{'Phase':<8} | {'Script Name':<38} | {'Status':<16} | {'Elapsed Time':<12}"
    print(header)
    print("-" * 90)
    
    total_time = 0.0
    all_success = True
    for res in results:
        phase_str = f"Phase {res['phase']}"
        script_str = res['script']
        status_str = res['status']
        time_str = f"{res['elapsed_seconds']:.2f}s"
        total_time += res['elapsed_seconds']
        if res['return_code'] != 0:
            all_success = False
        print(f"{phase_str:<8} | {script_str:<38} | {status_str:<16} | {time_str:<12}")
        
    print("-" * 90)
    print(f"Total Pipeline Runtime: {total_time:.2f} seconds ({total_time / 60:.2f} minutes)")
    overall_status = "ALL PHASES COMPLETED SUCCESSFULLY" if all_success else "ONE OR MORE PHASES ENCOUNTERED ERRORS"
    print(f"Overall Status: {overall_status}")
    print("=" * 90 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Master Execution Pipeline: TNBC Spatial Pathology & sFRP4")
    parser.add_argument("--phases", type=int, nargs="+", default=[1, 2, 3, 4, 5],
                        help="List of phase numbers to execute (default: 1 2 3 4 5)")
    parser.add_argument("--skip-phases", type=int, nargs="+", default=[],
                        help="List of phase numbers to skip")
    parser.add_argument("--python-path", type=str, default=None,
                        help="Explicit path to Python executable")
    
    args = parser.parse_args()
    
    workspace_root = Path(__file__).resolve().parent
    src_dir = workspace_root / "src"
    
    if args.python_path:
        python_exe = Path(args.python_path)
    else:
        python_exe = get_python_executable(workspace_root)
        
    logger.info("Master Pipeline Initialized.")
    logger.info("Workspace Root: %s", workspace_root)
    logger.info("Python Interpreter: %s", python_exe)
    
    # Phase Registry
    phases_registry = {
        1: {
            "name": "Phase 1: Cohort Selection, Harmonization & Slide QC",
            "script": src_dir / "phase1_cohort_curation.py",
            "args": []
        },
        2: {
            "name": "Phase 2: Computational Pathology & Spatial Feature Extraction",
            "script": src_dir / "phase2_wsi_processor.py",
            "args": []  # Defaults to skip_existing=True
        },
        3: {
            "name": "Phase 3: Multimodal Integration & Attention-MIL Modeling",
            "script": src_dir / "phase3_multimodal_integrator.py",
            "args": []
        },
        4: {
            "name": "Phase 4: Spatial Biomarker Evaluation & Niche Mapping",
            "script": src_dir / "phase4_spatial_evaluator.py",
            "args": []
        },
        5: {
            "name": "Phase 5: TNBC Heterogeneity Deconvolution & Clinical Validation",
            "script": src_dir / "phase5_heterogeneity_validator.py",
            "args": []
        }
    }
    
    target_phases = [p for p in args.phases if p not in args.skip_phases and p in phases_registry]
    logger.info("Selected Phases for Execution: %s", target_phases)
    
    results = []
    for phase_num in target_phases:
        info = phases_registry[phase_num]
        script_file = info["script"]
        script_args = info["args"]
        
        if not script_file.exists():
            logger.error("Script not found: %s", script_file)
            results.append({
                "phase": phase_num,
                "script": script_file.name,
                "status": "FILE NOT FOUND",
                "return_code": -1,
                "elapsed_seconds": 0.0
            })
            continue
            
        res = run_phase_process(
            phase_num=phase_num,
            script_path=script_file,
            args=script_args,
            python_exe=python_exe,
            workspace_root=workspace_root
        )
        results.append(res)
        
        # If a phase fails critically, ask whether to continue or abort
        if res["return_code"] != 0:
            logger.warning("Phase %d returned a non-zero exit code (%d). Continuing to next phase...", phase_num, res["return_code"])
            
    print_summary_table(results)


if __name__ == "__main__":
    main()
