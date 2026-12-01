#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Retraining experiments of the QShield manuscript: resumable pipeline runner.

Examples (from this directory):
    python check_env.py                                   # preflight: packages, GPU, data, checkpoints
    python run_pipeline.py --plan core --dry-run          # list the jobs and their order
    python run_pipeline.py --plan core                    # run (or resume) the essential experiments
    python run_pipeline.py --plan core --datasets CIFAR10 # one dataset
    python run_pipeline.py --plan core --only train eval --arms cnn qshield --seeds 0 1
    python run_pipeline.py --plan core --status           # progress, failures, time per job type, ETA
    python run_pipeline.py --plan core --only analysis    # rebuild all analysis files and REPORT.md
    python run_pipeline.py --plan extended                # adds topology seeds, controls, AT-QShield, eps sweeps
    python run_pipeline.py --plan readout_redesign       # readout-bias redesign (gate 1), results_redesign/
    python run_pipeline.py --plan reuploading_head       # re-uploading head (gate 2), results_redesign/
    python run_pipeline.py --plan reuploading_followup   # follow-up study (gate 3); runs only if gate 2 passed

Interrupt with Ctrl+C at any time: rerunning the same command skips finished jobs and resumes unfinished
ones from their last checkpoint (training: last epoch; attacks: last finished batch).
"""

import argparse
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from qshield_exp import CODE_VERSION, jobs, utils  # noqa: E402

JOB_TYPES = ["provenance", "train", "eval", "strengthen", "sweep", "analysis"]


def status_path(cfg):
    return os.path.join(cfg["paths"]["results_dir"], "_status", "jobs.json")


def load_status(cfg):
    return utils.read_json(status_path(cfg), {})


def save_status(cfg, st):
    utils.write_json(status_path(cfg), st)


def print_status(cfg, job_list):
    st = load_status(cfg)
    durations = {}
    for j in job_list:
        rec = st.get(j.id, {})
        if j.done() and rec.get("seconds"):
            durations.setdefault((j.type, j.dataset), []).append(rec["seconds"])
    rows, eta = [], 0.0
    counts = {}
    for j in job_list:
        rec = st.get(j.id, {})
        state = "done" if j.done() else ("FAILED" if rec.get("state") == "failed" else
                                         "partial" if os.path.exists(os.path.join(j.out_dir, "config.json")) else "pending")
        counts[state] = counts.get(state, 0) + 1
        if state != "done" and j.type != "analysis":
            same = durations.get((j.type, j.dataset)) or [v for (t, _), vs in durations.items() if t == j.type for v in vs]
            if same:
                eta += sorted(same)[len(same) // 2]
        rows.append((j.id, j.experiment or "", state, rec.get("seconds")))
    w = max(len(r[0]) for r in rows) if rows else 10
    print(f"{'job':{w}s}  {'experiment':24s}  {'state':8s}  time")
    for jid, exp, state, secs in rows:
        print(f"{jid:{w}s}  {exp:24s}  {state:8s}  {utils.fmt_hours(secs) if secs else ''}")
    print("\n" + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    for (t, d), vs in sorted(durations.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        print(f"  median time of finished {t} jobs on {d}: {utils.fmt_hours(sorted(vs)[len(vs) // 2])} ({len(vs)} jobs)")
    if eta:
        print(f"Estimated remaining time (medians of finished jobs of the same type): {utils.fmt_hours(eta)}")
    fails = [jid for jid, rec in st.items() if rec.get("state") == "failed"]
    if fails:
        print("\nFailed jobs (tracebacks in results/_status/failed/):\n  " + "\n  ".join(fails))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default="core", help="plan name in configs/plans/ or a path to a plan JSON file")
    ap.add_argument("--datasets", nargs="+", default=None, choices=["MNIST", "OrganAMNIST", "CIFAR10"])
    ap.add_argument("--only", nargs="+", default=None, choices=JOB_TYPES, help="run only these job types")
    ap.add_argument("--arms", nargs="+", default=None, help="restrict train/eval jobs to these arms")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="restrict train/eval jobs to these seeds")
    ap.add_argument("--set", nargs="+", default=None, metavar="KEY=VALUE",
                    help="override configuration values, e.g. --set evaluation.batch_size=32")
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry-run", action="store_true", help="list the jobs without running them")
    ap.add_argument("--status", action="store_true", help="show progress and exit")
    ap.add_argument("--stop-on-error", action="store_true")
    ap.add_argument("--max-hours", type=float, default=None, help="do not start new jobs after this many hours")
    ap.add_argument("--skip-failed", action="store_true", help="do not retry jobs that failed in an earlier run")
    ap.add_argument("--ignore-lock", action="store_true")
    args = ap.parse_args()

    sets = list(args.set or [])
    if args.results_dir:
        sets.append(f"paths.results_dir={args.results_dir}")
    cfg = utils.load_config(args.plan, sets)
    cfg["code_version"] = CODE_VERSION
    R = utils.ensure_dir(cfg["paths"]["results_dir"])
    job_list = jobs.expand(cfg, args.datasets, args.only, args.arms, args.seeds)

    if args.status:
        print_status(cfg, job_list)
        return
    if args.dry_run:
        print(f"Plan '{cfg['plan']['name']}': {cfg['plan'].get('description', '')}\nResults: {R}\n")
        for i, j in enumerate(job_list, 1):
            print(f"{i:4d}. [{'done' if j.done() else 'todo'}] {j.id}   ({j.experiment})")
        n_todo = sum(not j.done() for j in job_list)
        print(f"\n{len(job_list)} jobs, {n_todo} to run. Use --status for time estimates once jobs have finished.")
        return

    if cfg["plan"].get("requires_gate2_pass") and not cfg["plan"].get("force"):
        # preregistration/redesign_plan.md: gate 3 runs only if gate 2 passed its pre-specified decision rule
        dec = utils.read_json(os.path.join(R, "analysis", "G2_decision.json"))
        if not dec or not dec.get("proceed_to_gate3"):
            raise SystemExit("Gate 3 runs only if gate 2 passed (results_redesign/analysis/G2_decision.json: "
                             f"{dec}). Run --plan reuploading_head to completion first. To run it anyway, for an "
                             "exploratory analysis outside the plan, add --set plan.force=true.")
    log_path = utils.setup_logging(os.path.join(R, "logs"), f"run_{cfg['plan']['name']}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; pass --device cpu (slow) or check the environment with check_env.py")
    utils.write_json(os.path.join(R, "_status", f"run_{time.strftime('%Y%m%d_%H%M%S')}.json"),
                     {"command": " ".join(sys.argv), "plan": cfg["plan"], "config_hash": utils.config_hash(cfg),
                      "environment": utils.environment_info(device), "log": log_path})
    utils.write_json(os.path.join(R, "_status", f"config_{cfg['plan']['name']}.json"), utils.strip_comments(cfg))
    utils.log(f"plan '{cfg['plan']['name']}' with {len(job_list)} jobs; results in {R}; log {log_path}")

    start = time.time()
    with utils.RunLock(R, args.ignore_lock) as lock:
        ctx = jobs.Context(cfg, device, lock)
        st = load_status(cfg)
        failed = {jid for jid, rec in st.items() if rec.get("state") == "failed"} if args.skip_failed else set()
        blocked = set()
        try:
            for i, j in enumerate(job_list, 1):
                if j.done():
                    continue
                if any(d in blocked or d in failed for d in j.deps):
                    utils.log(f"[{i}/{len(job_list)}] skip {j.id}: a job it depends on failed")
                    blocked.add(j.id)
                    continue
                if j.id in failed:
                    utils.log(f"[{i}/{len(job_list)}] skip {j.id}: failed earlier (--skip-failed)")
                    blocked.add(j.id)
                    continue
                if args.max_hours and (time.time() - start) / 3600 > args.max_hours:
                    utils.log(f"--max-hours {args.max_hours} reached; stopping before {j.id}. Rerun to continue.")
                    break
                utils.log(f"[{i}/{len(job_list)}] {j.id}  ({j.experiment})")
                t0 = time.time()
                st[j.id] = {"state": "running", "started": time.strftime("%Y-%m-%d %H:%M:%S")}
                save_status(cfg, st)
                try:
                    jobs.run(j, ctx)
                    prev = st.get(j.id, {}).get("seconds_before", 0)
                    st[j.id] = {"state": "done", "seconds": time.time() - t0 + prev,
                                "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
                except KeyboardInterrupt:
                    raise
                except SystemExit:
                    raise
                except Exception as e:
                    tb = traceback.format_exc()
                    utils.write_text(os.path.join(R, "_status", "failed", j.id.replace("/", "__") + ".txt"), tb)
                    utils.log(f"FAILED {j.id}: {type(e).__name__}: {e}")
                    st[j.id] = {"state": "failed", "error": f"{type(e).__name__}: {e}"}
                    blocked.add(j.id)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if args.stop_on_error:
                        save_status(cfg, st)
                        raise
                save_status(cfg, st)
                lock.beat()
        except KeyboardInterrupt:
            for jid, rec in st.items():
                if rec.get("state") == "running":
                    rec["state"] = "interrupted"
            save_status(cfg, st)
            utils.log("Interrupted. Finished work is saved; rerun the same command to resume.")
            sys.exit(130)
    utils.log(f"finished in {utils.fmt_hours(time.time() - start)}. Progress: python run_pipeline.py --plan "
              f"{cfg['plan']['name']} --status")


if __name__ == "__main__":
    main()
