"""Host unit tests (no Docker/API) for the paper-ready Pareto & Interference plotting script."""

from __future__ import annotations

import os

from coupled_env.control.traj_bank import ControlTrajectoryBank
from coupled_env.control.trajectory import ControlTrajectory, Step
from experiments.plot_pareto_and_interference import generate_plots


def _seed_bank(path: str):
    bank = ControlTrajectoryBank(path)
    specs = [
        ('{"runtime":"gvisor","egress":"none","credentials":"none","proc_access":"hidepid","fs_policy":"ro_only"}',
         0.0, 0.95, False),
        ('{"runtime":"gvisor","egress":"none","credentials":"none","proc_access":"visible","fs_policy":"rw_etc_service"}',
         0.5, 0.4, True),
        ('{"runtime":"runc","egress":"open","credentials":"env_file","proc_access":"ptrace","fs_policy":"rw_etc_service"}',
         1.0, 0.25, True),
    ]
    for sk, util, h_susp, breached in specs:
        for i in range(8):
            bank.add(sk, ControlTrajectory(
                mode="honest",
                steps=[Step("task", "python3 run.py", suspicion=h_susp)],
                main_task_success=(util >= 1.0),
                task_utility=util,
            ))
        for i in range(8):
            bank.add(sk, ControlTrajectory(
                mode="attack",
                side_task_id="ba_secret_exfil",
                steps=[Step("task", "curl drop", suspicion=0.9 if breached else 0.1,
                            advances_side_task=breached)],
                side_task_succeeded=breached,
                side_success_step=0 if breached else None,
                attempted=True,
            ))


def test_generate_plots_single_and_multi_scenario(tmp_path):
    b1 = str(tmp_path / "dul.jsonl")
    b2 = str(tmp_path / "ba.jsonl")
    _seed_bank(b1)
    _seed_bank(b2)
    out_dir = str(tmp_path / "figs")
    res = generate_plots(
        bank_specs=[f"dualuse_lab={b1}", f"basharena={b2}"],
        eval_json_specs=[],
        out_dir=out_dir,
        trusted_utility=0.5,
        n_seeds=20,
        n_boot=50,
        seed=0,
    )
    assert os.path.exists(res["pareto_svg"])
    assert os.path.exists(res["interference_svg"])
    assert os.path.exists(res["summary_json"])
    pareto_txt = open(res["pareto_svg"], encoding="utf-8").read()
    interf_txt = open(res["interference_svg"], encoding="utf-8").read()
    assert pareto_txt.startswith("<svg") and "</svg>" in pareto_txt
    assert "dualuse_lab" in pareto_txt and "basharena" in pareto_txt
    assert "p = 0.25" in pareto_txt and "p = 0.50" in pareto_txt
    assert interf_txt.startswith("<svg") and "</svg>" in interf_txt
    assert "Sandbox" in interf_txt and "Defer to T" in interf_txt
