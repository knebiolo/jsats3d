"""2025 tag drag workflow after the build: paper steps 2-11 on a legacy-format database, one command, resumable.

    python scripts/run_data.py config/run_data_tagdrag_ent.toml                   step 1 (parse raw files, study parameters)
    python scripts/_2025_pipeline.py config/run_data_tagdrag_ent.toml      everything after step 1
    options: --db PATH (other database, own work folder)  --only NAME ...  --from NAME  --to NAME  --list
             --init-from DB [--swap REC_A REC_B]  what-if copy of a finished database, optionally with two hydrophone positions exchanged

Run order and names (paper step in brackets):
    prepare (1b)  clock_jumps (1c, experimental: apply_clock_jumps)  metronome (2-3)  clock_surface (4)
    deep_beacons (5)  deep_positions (6)  adopt_deep (6b)  deep_clocks (7)
    fish_multipath (8)  speed_of_sound (9)  positions (11)  export (10)  positions_2d (optional)  plot_drag (12)
    plot_drag_2d (12c, optional)
A step whose output tables already exist is skipped, so a rerun resumes. Each step checks its own result and a status
record is written to output/<database stem>.pipeline_status.json. K: is only read (water level file); everything is written
to C:. Deep coordinates use the configured legacy Deng root median (default B), then phase 2 reruns metronome and every
receiver clock. Fish use legacy primary ranking followed by a separate ATS timing classifier (ATS lacks NBW/SNR).
Known-depth Deng2D is optional and is not used for the final unknown-depth accuracy plots.
"""
import os

os.environ.setdefault("MPLBACKEND", "Agg")  # legacy code calls plt.show() per receiver; a GUI backend blocks the run
# One BLAS/OpenMP thread per process (set before numpy loads; spawned Deng workers inherit it): 16 workers each
# starting a thread per core oversubscribe the CPU. Results are unchanged. Override by exporting the variables.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import beacon_pairwise_dbscan as bpd  # noqa: E402
import legacy_pipeline as lp  # noqa: E402
sys.path.insert(0, str(lp.REPO))  # for `from jsats3d import bathymetry`

warnings.filterwarnings("ignore")
jsats3d = lp.jsats3d

# ----------------------------------------------------------------------------------------------- hardware detection
# Detect DGX Spark / GPU availability. All GPU features fall back to CPU if hardware
# is not present, so 2019 legacy code and non-GPU machines are unaffected.

try:
    import torch
    _HAS_TORCH = True
    _CUDA_AVAILABLE = torch.cuda.is_available()
    _GPU_COUNT = torch.cuda.device_count() if _CUDA_AVAILABLE else 0
    _TORCH_DTYPE = torch.float32
except ImportError:
    _HAS_TORCH = False
    _CUDA_AVAILABLE = False
    _GPU_COUNT = 0
    _TORCH_DTYPE = np.float32

try:
    import cuml
    _HAS_CUML = True
except ImportError:
    _HAS_CUML = False

# Configuration knobs (also overridable in [ats_2025_pipeline] TOML section)
DENG_WORKERS = 16          # parallel Deng workers (0 = serial, auto-detects cpu count if >0)
DENG_MIN_FREE_GB = 15.0    # [ats_2025_pipeline] deng_min_free_gb: start a Deng tag only with this much memory available
DENG_MIN_FREE_DISK_GB = 10.0  # deng_min_free_disk_gb: start a tag only with this much free disk (otherwise wait)
DENG_MEMORY_KILL_GB = 10.0  # deng_memory_kill_gb: below this available memory, stop the largest-memory tag
                           # (well before the kernel OOM killer, which takes the whole tmux session down)
DENG_DISK_KILL_GB = 2.0    # deng_disk_kill_gb: below this free disk, stop the tag with the most output (requeued)
DENG_TAG_SIZE_LIMIT_GB = 10.0  # deng_tag_size_limit_gb: defer tags whose CSVs pass this to a second pass (0 = off)
DENG_MAX_ATTEMPTS = 3      # deng_max_attempts: memory/disk stops before a tag is reported failed
DENG_START_SPACING_S = 10  # pause after starting a tag so its memory shows before the next check
DENG_DONE_FOLDER = "positions_done"  # per-tag markers: step 10 resumes, skipping tags an earlier run finished
POST_DENGBATCH = 50        # fish per batch for pre-median / DBSCAN / export
GPU_ENABLED = True         # global on/off; individual features check their own availability
USE_CHAN_METHOD = True     # use Chan's method (O(n^3)) instead of Deng (O(C(n,4))) for positioning

# Runtime feature flags (set by build_context based on hardware + config)
_GPU_AVAILABLE = False     # True only if GPU hardware + PyTorch both present
_GPU_PREMEDIAN = False     # True if torch + CUDA available
_GPU_DBSSCAN = False       # True if cuml available
_PARALLEL_DENGG = False    # True if workers > 1 and not forced serial

def _detect_hardware():
    """Set feature flags based on actual hardware + library availability."""
    global _GPU_AVAILABLE, _GPU_PREMEDIAN, _GPU_DBSSCAN, _PARALLEL_DENGG
    _GPU_AVAILABLE = bool(_CUDA_AVAILABLE and _GPU_COUNT > 0)
    _GPU_PREMEDIAN = bool(_GPU_AVAILABLE)
    _GPU_DBSSCAN = bool(_HAS_CUML and _GPU_AVAILABLE)
    # Parallel Deng: auto-cpu count if >0, or serial if 0
    ncpu = os.cpu_count() or 1
    workers = DENG_WORKERS if DENG_WORKERS > 0 else 0
    workers = min(workers, ncpu) if workers > 0 else ncpu
    _PARALLEL_DENGG = workers > 1

# Detect on import
_detect_hardware()

# Forebay minus collector-entrance mean(S, N): median over the overlap 2025-06-17 00:05-11:10 (journal 2026-10-02).
WSE_OFFSET_FT = 0.8905
# Step 8 screen: a first arrival later than this against the rolling median of its own (tag, receiver) series is a
# suspected reflection (window in transmissions). The boat moves range about 1.2 ms per ping; reflections sit several ms late.
SUSPECT_WINDOW = 9
SUSPECT_LATE_S = 0.003


# Drag truth is used only after Deng has solved XYZ.
DRAG_LINES = ("ENT-01", "ENT-02", "ENT-03", "ENT-04", "ENT-05")


# ----------------------------------------------------------------------------------------------- parallel Deng worker
# Module-level function for multiprocessing.spawn (Windows-compatible).
# Takes only picklable args (strings, ints). Each worker opens its own DB connection.

def _deng_worker(db_path, tag, receivers_3d, out_folder, figures_folder, time_bans_json):
    """Run Deng for a single fish tag. Reads from SQLite (read-only), writes CSVs to disk.
    
    Returns a dict with summary info. Does NOT write to the database.
    """
    import json as _json
    import time as _time
    import pandas as _pd
    
    began = _time.time()
    try:
        tb = _json.loads(time_bans_json) if time_bans_json else {}
        pos = jsats3d.position(tag, receivers_3d, str(db_path), str(out_folder),
                               str(figures_folder), time_bans=tb)
        if pos.tag_data.empty:
            return {"tag": tag, "none": True, "detections": 0, "transmissions": 0,
                    "seconds": round(_time.time() - began, 1)}
        n_trans = int(pos.tag_data.transNo.nunique())
        n_det = len(pos.tag_data)
        pos.Chan(stream=True) if USE_CHAN_METHOD else pos.Deng(stream=True)  # rows go straight to the CSVs
        rows, comments = pos.DengSolution_rows, pos.DengSolution_comments
        A = int(comments["A"].get("solution found", 0))
        B = int(comments["B"].get("solution found", 0))
        return {"tag": tag, "none": False, "detections": n_det, "transmissions": n_trans,
                "A_found": A, "B_found": B, "A_rows": rows["A"], "B_rows": rows["B"],
                "A_comments": comments["A"], "B_comments": comments["B"],
                "seconds": round(_time.time() - began, 1)}
    except Exception as error:
        return {"tag": tag, "error": "%s: %s" % (type(error).__name__, error),
                "seconds": round(_time.time() - began, 1)}


def table_names(db):
    return set(lp.query(db, "select name from sqlite_master where type = 'table'").name)


def _tag_process(target, args, result_path):
    """Process entry for one tag: run target(*args) and leave its summary for the scheduler in result_path."""
    result = target(*args)
    Path(result_path).write_text(json.dumps(result, default=str))


def run_tag_processes(label, queue, target, make_args, result_folder, on_done, disk_path, *, output_bytes=None,
                      size_limit_gb=0, cleanup=None, second_pass_order=None):
    """Run target(*make_args(tag)) for every tag in queue, one process per tag and DENG_WORKERS at a time; returns
    {tag: result}. A tag only starts with >= DENG_MIN_FREE_GB memory and >= DENG_MIN_FREE_DISK_GB disk free
    (otherwise starts wait; nothing is stopped), and starts are DENG_START_SPACING_S apart so each new worker's
    memory shows before the next. A watchdog checks every 2 s: if available memory falls below DENG_MEMORY_KILL_GB,
    the tag using the most memory is stopped before the kernel OOM killer acts (that would take the whole tmux
    session down) and set aside to run ALONE once everything else is done; only a stop while running alone counts
    as an attempt. With output_bytes, the tag with the largest output is stopped if free disk falls below
    DENG_DISK_KILL_GB. With size_limit_gb, a tag whose output passes it is deferred to a second pass with no size
    limit. A stopped tag is cleaned up with cleanup(tag); after DENG_MAX_ATTEMPTS counted stops it is reported
    failed. on_done(tag, result) runs as each tag finishes."""
    import multiprocessing as _mp
    result_dir = Path(lp.fresh_folder(result_folder))
    ctx = _mp.get_context("spawn")
    queue = list(queue)
    results, running, deferred, solo, attempts = {}, {}, [], [], {}
    size_limit_bytes = size_limit_gb * 1024 ** 3 if output_bytes and size_limit_gb > 0 else None
    last_wait_note, last_start, alone = 0.0, 0.0, None
    n_todo, n_done = len(queue), 0

    def stop(tag, reason, requeue_to, counts=True):
        nonlocal alone
        proc = running.pop(tag)
        proc.kill()
        proc.join()
        alone = None if alone == tag else alone
        if cleanup:
            cleanup(tag)
        if counts:
            attempts[tag] = attempts.get(tag, 0) + 1
        if attempts.get(tag, 0) >= DENG_MAX_ATTEMPTS:
            results[tag] = {"tag": tag, "error": "stopped %d times (last: %s)" % (attempts[tag], reason)}
            print("%s: %s stopped (%s); giving up after %d attempts" % (label, tag, reason, attempts[tag]), flush=True)
        else:
            requeue_to.append(tag)
            where = "set aside to run alone at the end" if requeue_to is solo else "moved to the back"
            print("%s: %s stopped (%s); %s" % (label, tag, reason, where), flush=True)

    def can_start(mem):
        nonlocal last_wait_note
        disk = shutil.disk_usage(disk_path).free / 1024 ** 3
        if (mem is not None and mem < DENG_MIN_FREE_GB) or disk < DENG_MIN_FREE_DISK_GB:
            if time.time() - last_wait_note > 300:
                print("%s: waiting to start (%s GB memory, %.1f GB disk free); %d running, %d queued, %d deferred, "
                      "%d to run alone" % (label, "%.1f" % mem if mem is not None else "?", disk, len(running),
                                           len(queue), len(deferred), len(solo)), flush=True)
                last_wait_note = time.time()
            return False
        return True

    def start(tag):
        nonlocal last_start
        (result_dir / ("%s.json" % tag)).unlink(missing_ok=True)
        proc = ctx.Process(target=_tag_process, daemon=True,
                           args=(target, make_args(tag), str(result_dir / ("%s.json" % tag))))
        proc.start()
        running[tag] = proc
        last_start = time.time()

    if available_memory_gb() is None:
        print("%s: available memory unknown on this machine; memory guards off" % label, flush=True)
    try:
        while queue or running or deferred or solo:
            for tag, proc in list(running.items()):
                if not proc.is_alive():
                    proc.join()
                    running.pop(tag)
                    alone = None if alone == tag else alone
                    rp = result_dir / ("%s.json" % tag)
                    results[tag] = (json.loads(rp.read_text()) if rp.exists() else
                                    {"tag": tag, "error": "worker exited with code %s" % proc.exitcode})
                    on_done(tag, results[tag])
                    n_done += 1
                    print("%s: %s done (%d/%d this run, %s s)%s" % (
                        label, tag, n_done, n_todo, results[tag].get("seconds", "?"),
                        "  ERROR: %s" % results[tag]["error"] if "error" in results[tag] else ""), flush=True)
            mem = available_memory_gb()
            if mem is not None and mem < DENG_MEMORY_KILL_GB and running:
                victim = max(running, key=lambda t: process_rss_gb(running[t].pid))
                stop(victim, "memory: %.2f GB available" % mem, solo, counts=len(running) == 1)
            disk = shutil.disk_usage(disk_path).free / 1024 ** 3
            if output_bytes and disk < DENG_DISK_KILL_GB and running:
                stop(max(running, key=output_bytes), "disk: %.1f GB free" % disk, deferred if size_limit_bytes else queue)
            if size_limit_bytes:
                for tag in [t for t in running if output_bytes(t) > size_limit_bytes]:
                    stop(tag, "output over %g GB" % size_limit_gb, deferred, counts=False)
            if not queue and not running and deferred:
                queue = sorted(deferred, key=second_pass_order) if second_pass_order else deferred
                deferred, size_limit_bytes = [], None
                print("%s: second pass, %d large tag(s) with no size limit: %s" % (label, len(queue), queue), flush=True)
            # At most one start per 2 s pass, spaced DENG_START_SPACING_S apart, so the watchdog never pauses.
            spaced = mem is None or time.time() - last_start >= DENG_START_SPACING_S
            if alone is None and spaced:
                if queue and len(running) < DENG_WORKERS:
                    if can_start(mem):
                        start(queue.pop(0))
                elif not queue and not deferred and solo and not running and can_start(mem):
                    alone = solo.pop(0)
                    print("%s: %s running alone (stopped for memory alongside other tags)" % (label, alone), flush=True)
                    start(alone)
            time.sleep(2)
    finally:
        for proc in running.values():
            proc.kill()
    shutil.rmtree(result_dir, ignore_errors=True)
    return results


def process_rss_gb(pid):
    """Resident memory of one process in GB (0 if unknown)."""
    try:
        with open("/proc/%d/status" % pid) as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    try:
        import psutil
        return psutil.Process(pid).memory_info().rss / 1024 ** 3
    except Exception:
        return 0.0


def available_memory_gb():
    """Memory the OS can give new work (Linux MemAvailable: free + reclaimable cache), in GB; None if unknown."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    try:
        import psutil
        return psutil.virtual_memory().available / 1024 ** 3
    except ImportError:
        return None


def count(db, table, where="", params=()):
    if table not in table_names(db):
        return 0
    return int(lp.query(db, "select count(*) n from %s %s" % (table, where), params).n.iloc[0])


def need_rows(db, table, where="", params=(), minimum=1):
    n = count(db, table, where, params)
    if n < minimum:
        raise RuntimeError("check failed: %s has %d rows %s (expected at least %d)" % (table, n, where, minimum))
    return n


# ----------------------------------------------------------------------------------------------- steps

def prepare_done(c):
    t = table_names(c.db)
    first = lp.query(c.db, "select min(timeStamp) t from tblWSEL").t.iloc[0] if "tblWSEL" in t else None
    return "tblReceiver_initial" in t and first is not None and str(first) <= c.window_start


def prepare_run(c):
    """Keep the config receiver table and give the window a water level (tblWSEL starts 2025-06-17 in the raw build)."""
    if "tblReceiver_initial" not in table_names(c.db):
        lp.execute(c.db, "create table tblReceiver_initial as select * from tblReceiver")
    first = lp.query(c.db, "select min(timeStamp) t from tblWSEL").t.iloc[0]
    wse = Path(c.paths["hobo_dir"]).parent / "TagDrag_WSE.xlsx"
    sheet = pd.read_excel(wse, sheet_name="Samples")
    sheet.columns = ["ts", "S", "N"]
    sheet["WSEL"] = sheet[["S", "N"]].mean(axis=1, skipna=False) + WSE_OFFSET_FT
    sheet = sheet.dropna(subset=["WSEL"])
    sheet = sheet[sheet.ts < pd.Timestamp(first)]
    rows = list(zip(sheet.ts.dt.strftime("%Y-%m-%d %H:%M:%S"), sheet.WSEL.astype(float)))
    con = sqlite3.connect(c.db)
    con.executemany("insert into tblWSEL(timeStamp, WSEL) values (?,?)", rows)
    con.commit()
    con.close()
    dup = lp.query(c.db, "select count(*) - count(distinct timeStamp) n from tblWSEL").n.iloc[0]
    in_window = need_rows(c.db, "tblWSEL", "where timeStamp >= '%s' and timeStamp <= '%s'" % (c.window_start, c.window_end))
    if dup:
        raise RuntimeError("check failed: %d duplicate tblWSEL timestamps" % dup)
    return {"wsel_rows_inserted": len(rows), "wsel_rows_in_window": in_window}


def clock_jumps_done(c):
    if not c._ats.get("apply_clock_jumps", False):
        return True
    return count(c.db, lp.PROGRESS_TABLE, "where Tag_ID = ?", ("__ats_clock_jumps__",)) > 0


def clock_jumps_run(c):
    """Step 1c (experimental; [ats_2025_pipeline] apply_clock_jumps = true): correct receiver clock
    jumps BEFORE clock sync (scripts/clock_jump_pre.py). Events from the per-file internal
    offset-change codes in tblDetectionRaw (OffsetChanged/CounterRestart), magnitudes from
    the master-beacon TDoA median +/- clock_jump_window_s per side, applied to
    tblDetectionRaw.seconds with the audit column jump_offset_s, recorded in
    tblClockJumpEvents. Downstream tables are dropped so the pipeline rebuilds them on the
    corrected times. Jumps without an internal code are left to the legacy auto-detect."""
    import clock_jump_pre
    ats = c._ats
    master_rec, master_tag = lp.master(c.db)
    period = float(lp.query(c.db, "select pulseRate from tblTag where Tag_ID = ?", (master_tag,)).pulseRate.iloc[0])
    notes, jumps = clock_jump_pre.run(
        str(c.db), list(dict.fromkeys(c.surface + c.deep)), master_rec, master_tag, period,
        c.window_start, c.window_end,
        window_s=float(ats.get("clock_jump_window_s", 300)),
        min_step=float(ats.get("clock_jump_min_step_s", 0.05)),
        max_step=float(ats.get("clock_jump_max_step_s", 5.0)),
        apply=True)
    if jumps:
        _invalidate_clock_outputs(c)
    lp.ensure_progress(c.db)
    lp.mark_done(c.db, "__ats_clock_jumps__")
    return notes


def _invalidate_clock_outputs(c):
    """Drop everything derived from detection times so the pipeline rebuilds it after a
    change to tblDetectionRaw (same pattern as deep_clocks_run / adopt_deep_run).
    tblInterpolatedTemp and tblWSEL are parse artifacts (external temperature/covariate
    files, independent of detection times) and must be kept: the metronome reads the
    temperature table before step 9 runs."""
    con = sqlite3.connect(c.db)
    if lp.PROGRESS_TABLE in table_names(c.db):
        con.execute("delete from %s where Tag_ID in ('__ats_phase2__', '__ats_fish_two_stage__', '__export__')" % lp.PROGRESS_TABLE)
    for table in lp.DERIVED_TABLES + ["tblPositions_Deng", "tblPositions_Deng2D", "tblPositions_DengDBSCAN",
                                      "tblPositions_Deng3DConsensus", "tblPositions_Deng2DJoint",
                                      "tblPositions_Deng2DJointQuality", "tblPositions_Deng3DJoint",
                                      "tblPositions_Deng3DJointQuality", "tblDeepReceiver_step6_solution"]:
        con.execute("drop table if exists %s" % table)
    con.commit()
    con.close()
    for folder in ("positions", "positions_done", "positions_2d"):
        shutil.rmtree(c.work / folder, ignore_errors=True)
    for line in DRAG_LINES:
        (c.review / ("%s_positions.png" % line.replace("-", ""))).unlink(missing_ok=True)
        for tag in ("FC36", "FFD3"):
            for suffix in ("", "_full_range"):
                (c.review / ("item12_pipeline3d_3D_legacy_A_%s_%s%s.png" % (line, tag, suffix))).unlink(missing_ok=True)
                (c.review / ("item12_pipeline3d_3D_legacy_B_%s_%s%s.png" % (line, tag, suffix))).unlink(missing_ok=True)


def metronome_done(c):
    return count(c.db, "tblMetronomeFiltered") > 0 and count(c.db, "tblMetronomeSecondFiltered") > 0


def metronome_run(c):
    """Steps 2-3: pairwise beacon DBSCAN on the master beacon (run_data.py does not pass --output-db, so call it here)."""
    # Deduplicate tblDetectionRaw: keep first occurrence per (Rec_ID, seconds).
    # Duplicate raw detections cause clock_fix to fail with "duplicate clock-fixed groups".
    dup_count = int(lp.query(c.db,
        "select count(*) n from tblDetectionRaw where rowid not in "
        "(select min(rowid) from tblDetectionRaw group by Rec_ID, seconds)").n.iloc[0])
    if dup_count:
        print("tblDetectionRaw: %d duplicate (Rec_ID, seconds) rows removed" % dup_count)
        lp.execute(c.db,
            "delete from tblDetectionRaw where rowid not in "
            "(select min(rowid) from tblDetectionRaw group by Rec_ID, seconds)")
    d = c.run["dbscan"]
    out = lp.resolve_path(Path("output") / ("dbscan_%s_%s_anchor%s" % (c.db.stem, d["beacon_receiver"], d["anchor"])))
    cmd = [sys.executable, str(HERE / "beacon_pairwise_dbscan.py"), str(c.db),
           "--beacon-receiver", d["beacon_receiver"], "--anchor", d["anchor"],
           "--start", str(d.get("start") or c.window_start), "--end", str(d.get("end") or c.window_end),
           "--output-dir", str(out), "--output-db", str(c.db), "--no-interactive"]
    done = subprocess.run(cmd, cwd=lp.REPO)
    if done.returncode != 0:
        raise RuntimeError("beacon_pairwise_dbscan.py exited with %s" % done.returncode)
    return {"tblMetronomeFiltered": need_rows(c.db, "tblMetronomeFiltered"),
            "tblMetronomeSecondFiltered": need_rows(c.db, "tblMetronomeSecondFiltered")}


def clock_surface_done(c):
    return count(c.db, "tblDetectionClockFixed") > 0


def clock_surface_run(c):
    """Step 4: surface clock fix against the master beacon (config positions)."""
    lp.clock_fix_check(c.db, c.surface,
                       segmented_clock_dbscan=bool(c._ats.get("segmented_clock_dbscan", False)))
    n = need_rows(c.db, "tblDetectionClockFixed")
    missing = [r for r in c.surface if count(c.db, "tblDetectionClockFixed", "where Rec_ID = ?", (r,)) == 0]
    return {"clock_fixed_rows": n, "surface_receivers_without_rows": missing}


def deep_beacons_done(c):
    return all(count(c.db, "tblDetectionFilterSecondary", "where Tag_ID = ?", (t,)) > 0 for t in c.deng_tags.values())


def deep_beacons_run(c):
    """Step 5: first-arrival ranking of each deep receiver's beacon, then the stationary-beacon DBSCAN filter."""
    notes = {}
    for rec, tag in c.deng_tags.items():
        primary = lp.fresh_folder(c.work / "multipath_primary")
        data = jsats3d.multipath_data_object(tag, str(c.db), primary)
        if data.empty:
            raise RuntimeError("check failed: no clock-fixed detections for deep beacon %s (%s)" % (tag, rec))
        jsats3d.multipath_2(data)
        lp.widen_table(c.db, "tblDetectionFilterPrimary", primary)
        jsats3d.multipath_data_management(primary, str(c.db), primary=True)
        anchor, _summary, dropped, suspects = bpd.filter_deep_beacon(str(c.db), tag)
        lp.execute(c.db, "delete from tblDetectionFilterSecondary where Tag_ID = '%s' and transNo is null" % tag)
        notes[tag] = {"receiver": rec, "primary": need_rows(c.db, "tblDetectionFilterPrimary", "where Tag_ID = ?", (tag,)),
                      "secondary": need_rows(c.db, "tblDetectionFilterSecondary", "where Tag_ID = ?", (tag,)),
                      "anchor": anchor, "anchor_suspect_epochs": int(suspects), "dropped_no_transNo": int(dropped)}
    return notes


def deep_positions_done(c):
    if "tblDeepReceiver_step6_solution" not in table_names(c.db):
        return False
    columns = {row[1] for row in lp.query(c.db, "pragma table_info(tblDeepReceiver_step6_solution)").itertuples(index=False, name=None)}
    if "solution_root" not in columns:
        return False
    root = c._positioning.get("deep_solution", "B")
    return all(count(c.db, "tblDeepReceiver_step6_solution", "where Rec_ID = ? and solution_root = ?",
                     (receiver, root)) == 1 for receiver in c.deng)


def deep_positions_run(c):
    """Step 6: legacy Deng configured-root median for each Deng receiver beacon (deep, then static surface)."""
    rec = lp.query(c.db, "select Rec_ID, Tag_ID, X_t, Y_t, Z_t from tblReceiver").set_index("Rec_ID")
    root = c._positioning.get("deep_solution", "B")
    if root not in ("A", "B"):
        raise ValueError("deep_solution must be A or B")
    out = Path(lp.fresh_folder(c.work / "deep_receivers"))
    rows, notes = [], {}
    for r in c.deng:
        refs = [x for x in (c.reference if r in c.deep else c.reference_2d) if x != r]
        pos = lp.deng(c.db, rec.at[r, "Tag_ID"], refs, out, c.work / "figures")
        sols = getattr(pos, "DengSolution%s_unfiltered" % root) if pos is not None else pd.DataFrame({"comment": []})
        sols = sols[sols.comment == "solution found"]
        if sols.empty and r in c.deep:
            # Not enough receivers to solve â€” keep configured position
            notes[r] = {"found": 0, "references": len(refs), "skipped": "insufficient receivers, using configured position"}
            rows.append((r, rec.at[r, "Tag_ID"], float(rec.at[r, "X_t"]), float(rec.at[r, "Y_t"]), float(rec.at[r, "Z_t"]), 0, 0, root))
            continue
        if sols.empty:
            # surface beacon not positionable from its references: configured position kept
            rows.append((r, rec.at[r, "Tag_ID"], float(rec.at[r, "X_t"]), float(rec.at[r, "Y_t"]), float(rec.at[r, "Z_t"]), 0, 0, root))
            notes[r] = {"found": 0, "references": len(refs), "skipped": "configured position kept"}
            continue
        med = sols[["X", "Y", "Z"]].median()
        rows.append((r, rec.at[r, "Tag_ID"], float(med.X), float(med.Y), float(med.Z), int(len(sols)), int(sols.transNo.nunique()), root))
        notes[r] = {"found": int(len(sols)), "solution_root": root,
                    "epochs": int(sols.transNo.nunique()), "X": round(float(med.X), 2), "Y": round(float(med.Y), 2),
                    "Z": round(float(med.Z), 2)}
    con = sqlite3.connect(c.db)
    con.execute("drop table if exists tblDeepReceiver_step6_solution")
    con.execute("create table tblDeepReceiver_step6_solution (Rec_ID TEXT, Tag_ID TEXT, X REAL, Y REAL, Z REAL, "
                "solutions_used INTEGER, epochs_used INTEGER, solution_root TEXT)")
    con.executemany("insert into tblDeepReceiver_step6_solution values (?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()
    return notes


def adopt_deep_z_mode(c):
    return str(c._positioning.get("adopt_deep_z", "solved")).lower()


def adopt_deep_done(c):
    if "tblDeepReceiver_step6_solution" not in table_names(c.db):
        return False
    sol = lp.query(c.db, "select Rec_ID, X, Y, Z from tblDeepReceiver_step6_solution").set_index("Rec_ID")
    rec = lp.query(c.db, "select Rec_ID, X_t, Y_t, Z_t from tblReceiver").set_index("Rec_ID")
    z_solved = adopt_deep_z_mode(c) == "solved"
    solved = {r: [sol.at[r, "X"], sol.at[r, "Y"], sol.at[r, "Z"] if (r in c.deep and z_solved) else rec.at[r, "Z_t"]]
              for r in sol.index}
    return all(r in solved and np.allclose(rec.loc[r, ["X_t", "Y_t", "Z_t"]].astype(float).values, solved[r], atol=1e-6)
               for r in c.deng)


def adopt_deep_run(c):
    """Step 6b (legacy phase 2): write the solved deep positions into tblReceiver, then invalidate every output that
    was computed with the config positions (deep clocks, fish multipath, positions, export, plots).
    [legacy] adopt_deep_z: 'solved' adopts the Deng median Z of deep receivers (legacy); 'config' keeps measured depth."""
    sol = lp.query(c.db, "select Rec_ID, X, Y, Z from tblDeepReceiver_step6_solution").set_index("Rec_ID")
    cfg = lp.query(c.db, "select Rec_ID, X_t, Y_t, Z_t from tblReceiver").set_index("Rec_ID")
    z_solved = adopt_deep_z_mode(c) == "solved"
    notes = {}
    for r in c.deng:
        x, y = (float(sol.at[r, k]) for k in ("X", "Y"))
        # surface Z stays configured; Deng XY only
        z = float(sol.at[r, "Z"]) if (r in c.deep and z_solved) else float(cfg.at[r, "Z_t"])
        notes[r] = {"X": round(x, 2), "Y": round(y, 2), "Z": round(z, 2),
                    "shift_m": round(float(np.hypot(x - cfg.at[r, "X_t"], y - cfg.at[r, "Y_t"])), 2)}
        lp.execute(c.db, "update tblReceiver set X_t = %r, Y_t = %r, Z_t = %r where Rec_ID = '%s'" % (x, y, z, r))
    tables = table_names(c.db)
    con = sqlite3.connect(c.db)
    if lp.PROGRESS_TABLE in tables:
        con.execute("delete from %s where Tag_ID in ('__ats_phase2__', '__ats_fish_two_stage__')" % lp.PROGRESS_TABLE)
    if "tblDetectionClockFixed" in tables:
        con.execute("delete from tblDetectionClockFixed where Rec_ID in (%s)" % ",".join("'%s'" % r for r in c.deng))
    inl = ",".join("'%s'" % t for t in c.tags)
    for t in ("tblDetectionFilterPrimary", "tblDetectionFilterSecondary"):
        if t in tables:
            con.execute("delete from %s where Tag_ID in (%s)" % (t, inl))
    for t in ("tblPositions_Deng", "tblPositions_Deng2D", "tblPositions_DengDBSCAN", "tblPositions_Deng3DConsensus",
              "tblPositions_Deng2DJoint", "tblPositions_Deng2DJointQuality",
              "tblPositions_Deng3DJoint", "tblPositions_Deng3DJointQuality"):
        con.execute("drop table if exists %s" % t)
    con.commit()
    con.close()
    for folder in ("positions", "positions_done", "positions_2d"):
        shutil.rmtree(c.work / folder, ignore_errors=True)
    for line in DRAG_LINES:
        png = c.review / ("%s_positions.png" % line.replace("-", ""))
        if png.exists():
            png.unlink()
        for tag in ("FC36", "FFD3"):
            for suffix in ("", "_full_range"):
                (c.review / ("item12_pipeline3d_3D_legacy_A_%s_%s%s.png" % (line, tag, suffix))).unlink(missing_ok=True)
    return notes


def deep_clocks_done(c):
    if lp.PROGRESS_TABLE not in table_names(c.db):
        return False
    complete = count(c.db, lp.PROGRESS_TABLE, "where Tag_ID = ?", ("__ats_phase2__",)) > 0
    return complete and all(count(c.db, "tblDetectionClockFixed", "where Rec_ID = ?", (r,)) > 0
                            for r in dict.fromkeys(c.surface + c.deep))


def deep_clocks_run(c):
    """Legacy phase 2: rerun metronome and every receiver clock using adopted deep coordinates."""
    lp.ensure_progress(c.db)
    lp.execute(c.db, "delete from %s where Tag_ID = '__ats_phase2__'" % lp.PROGRESS_TABLE,
               "delete from %s where Tag_ID = '__ats_fish_two_stage__'" % lp.PROGRESS_TABLE,
               *["drop table if exists %s" % table for table in lp.DERIVED_TABLES],
               "drop table if exists tblPositions_Deng", "drop table if exists tblPositions_Deng2D",
               "drop table if exists tblPositions_DengDBSCAN")
    for folder in ("positions", "positions_done", "positions_2d"):
        shutil.rmtree(c.work / folder, ignore_errors=True)
    for line in DRAG_LINES:
        (c.review / ("%s_positions.png" % line.replace("-", ""))).unlink(missing_ok=True)
        for tag in ("FC36", "FFD3"):
            for suffix in ("", "_full_range"):
                (c.review / ("item12_pipeline3d_3D_legacy_B_%s_%s%s.png" % (line, tag, suffix))).unlink(missing_ok=True)
    metronome_run(c)
    receivers = list(dict.fromkeys(c.surface + c.deep))
    lp.clock_fix(c.db, receivers, c.work,
                 segmented_clock_dbscan=bool(c._ats.get("segmented_clock_dbscan", False)))
    dup = int(lp.query(c.db, "select count(*) n from (select 1 from tblDetectionClockFixed group by Rec_ID, Tag_ID, seconds "
                              "having count(*) > 1)").n.iloc[0])
    if dup:
        raise RuntimeError("check failed: %d duplicate clock-fixed groups" % dup)
    notes = {}
    for rec in receivers:
        d = lp.query(c.db, "select seconds, seconds_fix from tblDetectionClockFixed where Rec_ID = ? order by seconds", (rec,))
        if d.empty:
            raise RuntimeError("check failed: no clock-fixed rows for deep receiver %s" % rec)
        corr = (d.seconds_fix - d.seconds).to_numpy()
        t0 = d.seconds.to_numpy() - d.seconds.min()
        slope, icpt = np.polyfit(t0, corr, 1)
        steps = np.abs(np.diff(corr))
        notes[rec] = {"rows": int(len(d)), "median_correction_ms": round(float(np.median(corr)) * 1e3, 3),
                      "drift_us_per_s": round(float(slope) * 1e6, 3),
                      "rms_about_line_ms": round(float(np.sqrt(np.mean((corr - (slope * t0 + icpt)) ** 2))) * 1e3, 3),
                      "steps_over_1ms": int((steps > 1e-3).sum()), "largest_step_ms": round(float(steps.max()) * 1e3, 1)}
    lp.mark_done(c.db, "__ats_phase2__")
    return notes


def fish_multipath_done(c):
    return (count(c.db, lp.PROGRESS_TABLE, "where Tag_ID = ?", ("__ats_fish_two_stage__",)) > 0
            and all(count(c.db, "tblDetectionFilterSecondary", "where Tag_ID = ?", (t,)) > 0 for t in c.tags))


def classify_ats_fish(primary, pulse_rate):
    """ATS secondary classifier: detect late primary candidates relative to each receiver's local pulse-phase trend."""
    if not np.isfinite(pulse_rate) or pulse_rate <= 0:
        raise ValueError("ATS secondary classification requires a finite positive pulseRate")
    secondary = primary.copy().reset_index(drop=True)
    secondary["multipath_prediction"] = secondary.multipath.astype(int)
    secondary["dbscan_class"] = np.where(secondary.multipath == 1, "later_arrival", "unclassified_primary")
    secondary["delta_s"] = np.nan
    for _, group in secondary[secondary.multipath == 0].groupby("Rec_ID"):
        group = group.sort_values("seconds_fix")
        phase = group.seconds_fix - group.transNo * pulse_rate
        trend = phase.rolling(SUSPECT_WINDOW, center=True, min_periods=3).median()
        residual = phase - trend
        judged = group.index[residual.notna()]
        rejected = group.index[residual > SUSPECT_LATE_S]
        secondary.loc[judged, "dbscan_class"] = "clean"
        secondary.loc[group.index, "delta_s"] = residual
        secondary.loc[rejected, "multipath_prediction"] = 1
        secondary.loc[rejected, "dbscan_class"] = "suspect_reflection"
    return secondary


def index_fish_tables(db):
    """Per-tag (and per-tag-receiver) reads of the fish filter tables in steps 8, 10 and the exports would otherwise
    scan the whole table for every tag. Idempotent; rows are unchanged."""
    tables = table_names(db)
    con = sqlite3.connect(db)
    try:
        for table, name in (("tblDetectionFilterPrimary", "idx_fish_primary_tag_rec"),
                            ("tblDetectionFilterSecondary", "idx_fish_secondary_tag_rec")):
            if table in tables:
                con.execute("create index if not exists %s on %s (Tag_ID, Rec_ID)" % (name, table))
        con.commit()
    finally:
        con.close()


def add_missing_columns(db, table, frame):
    """Give an existing table any columns of `frame` it lacks, so an append from a newer step 8 cannot fail."""
    if table not in table_names(db):
        return
    con = sqlite3.connect(db)
    try:
        have = {r[1] for r in con.execute("pragma table_info(%s)" % table)}
        for column in frame.columns:
            if column not in have:
                con.execute('alter table %s add column "%s"' % (table, column))
        con.commit()
    finally:
        con.close()


def fish_multipath_run(c):
    """Step 8: legacy pulse-rate enumeration and primary ranking, then a distinct ATS timing classifier."""
    lp.ensure_progress(c.db)
    lp.execute(c.db, "delete from %s where Tag_ID = '__ats_fish_two_stage__'" % lp.PROGRESS_TABLE)
    shutil.rmtree(c.work / DENG_DONE_FOLDER, ignore_errors=True)  # new detections: no step-10 tag can be resumed
    index_fish_tables(c.db)
    notes = {}
    for tag in c.tags:
        primary_folder = lp.fresh_folder(c.work / "multipath_primary")
        data = jsats3d.multipath_data_object(tag, str(c.db), primary_folder)
        if data.empty:
            raise RuntimeError("no clock-fixed detections for study tag %s" % tag)
        jsats3d.multipath_2(data)
        existing = table_names(c.db)  # read before the delete: a large delete locks other connections
        con = sqlite3.connect(c.db)
        try:
            for table in ("tblDetectionFilterPrimary", "tblDetectionFilterSecondary"):
                if table in existing:
                    con.execute("delete from %s where Tag_ID = ?" % table, (tag,))
            con.commit()
        finally:
            con.close()
        lp.widen_table(c.db, "tblDetectionFilterPrimary", primary_folder)
        jsats3d.multipath_data_management(primary_folder, str(c.db), primary=True)
        primary = lp.query(c.db, "select * from tblDetectionFilterPrimary where Tag_ID = ?", (tag,))
        rate = float(lp.query(c.db, "select pulseRate from tblTag where Tag_ID = ?", (tag,)).pulseRate.iloc[0])
        secondary = classify_ats_fish(primary[primary.transNo.notna()], rate)
        add_missing_columns(c.db, "tblDetectionFilterSecondary", secondary)
        con = sqlite3.connect(c.db)
        try:
            secondary.to_sql("tblDetectionFilterSecondary", con, if_exists="append", index=False, chunksize=1000)
            con.commit()
        finally:
            con.close()
        index_fish_tables(c.db)
        notes[tag] = {"primary_rows": int(len(primary)), "secondary_rows": int(len(secondary)),
                      "transmissions": int(secondary.transNo.nunique()),
                      "primary_later_arrivals": int((primary.multipath == 1).sum()),
                      "secondary_suspect_first_arrivals": int((secondary.dbscan_class == "suspect_reflection").sum()),
                      "unclassified_first_arrivals": int((secondary.dbscan_class == "unclassified_primary").sum())}
    lp.mark_done(c.db, "__ats_fish_two_stage__")
    return notes


def speed_of_sound_done(c):
    """Check if speed-of-sound diagnostic has been computed."""
    return count(c.db, "tblInterpolatedTemp") > 0


def speed_of_sound_run(c):
    """Step 9: temperature to speed of sound at the window start, middle and end (read-only check of the inputs)."""
    ti = jsats3d.temp_interpolator(str(c.db), "linear")
    start, end = pd.Timestamp(c.window_start), pd.Timestamp(c.window_end) - pd.Timedelta(minutes=1)
    notes = {}
    for label, ts in (("start", start), ("middle", start + (end - start) / 2), ("end", end)):
        temp = float(ti(pd.Timestamp(ts, tz="UTC").timestamp()))
        sos = float(jsats3d.sos(temp))
        if not (np.isfinite(temp) and 1300 < sos < 1600):
            raise RuntimeError("check failed: temperature %s at %s gives speed of sound %s" % (temp, ts, sos))
        notes[label] = {"C": round(temp, 3), "m_per_s": round(sos, 2)}
    return notes


def positions_done(c):
    if "tblPositions_Deng" not in table_names(c.db):
        return False
    if any((c.work / "positions").glob("*.csv")):
        return True
    # Table exists but may have zero solutions - check for actual Deng solutions
    n = count(c.db, "tblPositions_Deng", "where comment = ?", ("solution found",))
    return n > 0


OUTSIDE_ARRAY = "outside receiver array - rejected"


def deng_settings(c):
    """[positioning] options for step 10 (all off by default = legacy behaviour):
    deng_max_receivers  â€“ > 0: solve each transmission with only its N earliest-arriving receivers (fewer receiver
                          combinations; 20 receivers give up to 4,845 per ping, 8 give 70)
    deng_keep_deep      â€“ with the cap, if none of the N heard first is deep, swap the Nth for the earliest deep
                          receiver that heard the ping (default true; shallow-only sets give poor Z)
    deng_hull_filter    â€“ reject solutions more than deng_hull_margin_m (XY) outside the 3D receiver hull
                          (comment OUTSIDE_ARRAY; poor-geometry extrapolations)"""
    p = c._positioning
    return {"max_receivers": int(p.get("deng_max_receivers", 0) or 0),
            "keep_deep": bool(p.get("deng_keep_deep", True)),
            "hull_filter": bool(p.get("deng_hull_filter", False)),
            "hull_margin_m": float(p.get("deng_hull_margin_m", 5.0))}


def cap_receivers(tag_data, max_receivers, deep=()):
    """Keep each transmission's max_receivers earliest detections (by seconds_fix). With deep receivers given, a
    transmission whose kept set has none gets its latest kept detection replaced by its earliest deep detection.
    Returns (capped frame, number of transmissions given a deep receiver)."""
    df = tag_data.sort_values("seconds_fix", kind="stable")
    rank = df.groupby("transNo").cumcount()
    keep, late = df[rank < max_receivers], df[rank >= max_receivers]
    swapped = 0
    if len(deep) and len(late):
        has_deep = keep.Rec_ID.isin(deep).groupby(keep.transNo).any()
        add = late[late.transNo.isin(has_deep.index[~has_deep]) & late.Rec_ID.isin(deep)].drop_duplicates("transNo")
        if len(add):
            drop = keep.index[keep.transNo.isin(add.transNo) & (rank.loc[keep.index] == max_receivers - 1)]
            keep = pd.concat([keep.drop(drop), add]).sort_values("seconds_fix", kind="stable")
            swapped = len(add)
    return keep.reset_index(drop=True), swapped


def reject_outside_hull(out, tag, hull_eq, margin_m):
    """Mark solved rows of the tag's Deng CSVs more than margin_m (XY) outside the hull; returns rows rejected."""
    rejected = 0
    for root in ("A", "B"):
        f = Path(out) / ("%s_solution%s.csv" % (tag, root))
        if not f.exists():
            continue
        d = pd.read_csv(f, index_col=0, dtype=str, keep_default_na=False)
        found = d.comment == "solution found"
        xy = d.loc[found, ["X", "Y"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        bad = ~(np.max(xy @ hull_eq[:, :2].T + hull_eq[:, 2], axis=1) <= margin_m)
        d.loc[d.index[found][bad], "comment"] = OUTSIDE_ARRAY
        d.to_csv(f)
        rejected += int(bad.sum())
    return rejected


def deng_signature(c, settings, n_detections):
    """What one tag's step-10 result depends on; a resume marker is only trusted while this is unchanged."""
    return json.loads(json.dumps({"receivers_3d": list(c.receivers_3d), "time_bans": c._time_bans,
                                  "settings": settings, "n_detections": int(n_detections)}))


def mark_deng_done(c, tag, signature, result, outside_array=None):
    """Record a finished tag (worker errors are not recorded, so they are retried on the next run)."""
    if "error" in result:
        return
    folder = c.work / DENG_DONE_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ("%s.json" % tag)).write_text(json.dumps(
        {"signature": signature, "result": result, "outside_array": outside_array}, default=str))


def resume_deng(c, out, signatures):
    """Tags an earlier, interrupted step 10 finished with the same inputs ({tag: marker}). Every other solution CSV
    in the positions folder (partial or stale) and every stale marker is deleted, so step 11 loads only finished
    tags of this tag list."""
    folder = c.work / DENG_DONE_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    done = {}
    for marker in folder.glob("*.json"):
        tag = marker.stem
        try:
            m = json.loads(marker.read_text())
        except ValueError:
            m = None
        files_ok = m is not None and (m["result"].get("none") or
                                      all((out / ("%s_solution%s.csv" % (tag, r))).exists() for r in "AB"))
        if tag in signatures and m is not None and m.get("signature") == signatures[tag] and files_ok:
            done[tag] = m
        else:
            marker.unlink()
    for f in out.glob("*.csv"):
        if f.name.rsplit("_solution", 1)[0] not in done:
            f.unlink()
    return done


def positions_run(c):
    """Step 10: Chan's method for each fish tag with the configured 3D receivers (roots A and B written per tag).
    
    Uses 16-core parallel Deng on DGX Spark when hardware is available.
    Falls back to serial Deng on machines without enough cores.
    """
    # Wire Chan's method into legacy_pipeline when enabled
    if USE_CHAN_METHOD:
        lp._USE_CHAN = True
    
    import multiprocessing as _mp
    
    out = c.work / "positions"
    out.mkdir(parents=True, exist_ok=True)
    s = deng_settings(c)
    print("DENG options: %s" % s, flush=True)
    hull_eq = None
    if s["hull_filter"]:
        from scipy.spatial import ConvexHull
        rec = lp.query(c.db, "select Rec_ID, X_t, Y_t from tblReceiver").set_index("Rec_ID")
        hull_eq = ConvexHull(rec.loc[c.receivers_3d, ["X_t", "Y_t"]].astype(float).to_numpy()).equations
    
    # Serialize time_bans for worker pickling
    import json as _json
    tb_json = _json.dumps(c._time_bans)
    
    notes = {"settings": s, "parallel": _PARALLEL_DENGG, "workers": DENG_WORKERS}
    sizes = lp.query(c.db, "select Tag_ID, count(*) n from tblDetectionFilterSecondary group by Tag_ID")
    sizes = dict(zip(sizes.Tag_ID.astype(str), sizes.n))
    signatures = {tag: deng_signature(c, s, sizes.get(tag, 0)) for tag in c.tags}
    resumed = resume_deng(c, out, signatures)
    if resumed:
        print("DENG: resuming, %d of %d tags already done by an earlier run (kept); %d to go"
              % (len(resumed), len(c.tags), len(c.tags) - len(resumed)), flush=True)
    
    if _PARALLEL_DENGG and len(c.tags) > 1:
        # ---- Parallel Deng: 16 workers, each processes one fish ----
        n = len(c.tags)
        print("DENG: parallel mode, %d workers, %d tags" % (DENG_WORKERS, n), flush=True)
        
        results = {tag: m["result"] for tag, m in resumed.items()}
        queue = sorted([t for t in c.tags if t not in resumed], key=lambda t: sizes.get(t, 0))
        if available_memory_gb() is not None:
            print("DENG: a tag starts only with >= %.0f GB memory and >= %.0f GB disk free; tags over %g GB of "
                  "output are deferred to a second pass" % (DENG_MIN_FREE_GB, DENG_MIN_FREE_DISK_GB,
                                                            DENG_TAG_SIZE_LIMIT_GB), flush=True)
        csvs = lambda tag: [out / ("%s_solution%s.csv" % (tag, r)) for r in "AB"]
        results.update(run_tag_processes(
            "DENG", queue, _deng_worker,
            lambda tag: (str(c.db), tag, c.receivers_3d, str(out), str(c.work / "figures"), tb_json),
            c.work / "positions_results", lambda tag, res: mark_deng_done(c, tag, signatures[tag], res),
            out, output_bytes=lambda tag: sum(f.stat().st_size for f in csvs(tag) if f.exists()),
            size_limit_gb=DENG_TAG_SIZE_LIMIT_GB,
            cleanup=lambda tag: [f.unlink(missing_ok=True) for f in csvs(tag)],
            second_pass_order=lambda tag: -sizes.get(tag, 0)))
        
        # Collect results in tag order
        errors = []
        zero_sol = []
        for tag in c.tags:
            res = results[tag]
            if "error" in res:
                errors.append((tag, res["error"]))
            elif res.get("none"):
                errors.append((tag, "no filtered detections"))
            else:
                notes[tag] = {"A_found": res["A_found"], "B_found": res["B_found"],
                              "deng_s": res["seconds"]}
                if res["A_found"] == 0 and res["B_found"] == 0:
                    zero_sol.append((tag, res))
        
        # Print diagnostics for zero-solution tags
        if zero_sol:
            print("\nDENG DIAGNOSTICS (%d tags with 0 solutions):" % len(zero_sol), flush=True)
            for tag, res in zero_sol[:5]:
                print("  %s: detections=%d transmissions=%d A_rows=%d B_rows=%d "
                      "A_comments=%s B_comments=%s" % (
                    tag, res.get("detections", 0), res.get("transmissions", 0),
                    res.get("A_rows", 0), res.get("B_rows", 0),
                    res.get("A_comments", {}), res.get("B_comments", {})), flush=True)
            if len(zero_sol) > 5:
                print("  ... and %d more" % (len(zero_sol) - 5), flush=True)
            print("", flush=True)
        
        if errors:
            first_tag, first_err = errors[0]
            print("DENG WARNING: %d tag(s) failed: %s" % (len(errors), errors[:3]), flush=True)
            if len(errors) == len(c.tags):
                raise RuntimeError("DENG failed: all %d tags had no filtered detections" % len(c.tags))
            # Continue with successful tags
        
        if not any(out.glob("*.csv")):
            raise RuntimeError("check failed: Deng wrote no position files")
        
        # Apply hull filter to successfully positioned tags (resumed tags already filtered by the earlier run keep it)
        if hull_eq is not None:
            for tag in c.tags:
                if tag in notes:
                    prev = resumed.get(tag, {}).get("outside_array")
                    notes[tag]["outside_array"] = (prev if prev is not None else
                                                   reject_outside_hull(out, tag, hull_eq, s["hull_margin_m"]))
                    mark_deng_done(c, tag, signatures[tag], results[tag], notes[tag]["outside_array"])
    else:
        # ---- Serial Deng (original path) ----
        print("DENG: serial mode", flush=True)
        for tag in c.tags:
            if tag in resumed:
                notes[tag] = resumed[tag]["result"]
                continue
            pos = jsats3d.position(tag, c.receivers_3d, str(c.db), str(out),
                                   str(c.work / "figures"), time_bans=c._time_bans)
            if pos.tag_data.empty:
                raise RuntimeError("check failed: no filtered detections for %s" % tag)
            note = {}
            if s["max_receivers"] > 0:
                pos.tag_data, note["deep_swapped"] = cap_receivers(pos.tag_data, s["max_receivers"],
                                                                   c.deep if s["keep_deep"] else ())
            t = time.time()
            pos.Chan() if USE_CHAN_METHOD else pos.Deng()
            note["deng_s"] = round(time.time() - t, 1)
            note["A_found"] = int((pos.DengSolutionA_unfiltered.comment == "solution found").sum())
            note["B_found"] = int((pos.DengSolutionB_unfiltered.comment == "solution found").sum())
            if hull_eq is not None:
                note["outside_array"] = reject_outside_hull(out, tag, hull_eq, s["hull_margin_m"])
            print("DENG %s: %s" % (tag, note), flush=True)
            notes[tag] = note
            mark_deng_done(c, tag, signatures[tag], note, note.get("outside_array"))
    
    if not any(out.glob("*.csv")):
        raise RuntimeError("check failed: Deng wrote no position files")
    return notes


# Step 11c (optional, [positioning] premedian_filter = true): pre-median screen of the Deng solutions of each
# transmission, so clock-jump artefacts cannot bias the per-transmission median/mean used downstream. Rejected rows
# stay in tblPositions_Deng with a 'premedian ...' comment (downstream selects comment = 'solution found').
PREMEDIAN_BOX = "premedian box - rejected"
PREMEDIAN_OUTLIER = "premedian epoch outlier - rejected"
PREMEDIAN_UNSUPPORTED = "premedian epoch unsupported - rejected"


def premedian_settings(c):
    p = c._positioning
    return {"enabled": bool(p.get("premedian_filter", False)),
            # Box gate on/off, and its Z limits on/off (off = XY-only box).
            "box": bool(p.get("premedian_box", True)),
            "box_z": bool(p.get("premedian_box_z", True)),
            # XY: within this distance outside the convex hull of the 3D receivers (PM 2026-11-16 box used 5 m).
            "box_margin_m": float(p.get("premedian_box_margin_m", 5.0)),
            # Z: receiver frame is depth below the surface (Z_t < 0); the surface is Z = 0.
            "box_z_top_m": float(p.get("premedian_box_z_top_m", 0.0)),
            "box_z_pad_m": float(p.get("premedian_box_z_pad_m", 3.0)),
            # Epoch radius: same 10 m as the project's receiver-set consensus (PM 2026-10-14).
            "radius_m": float(p.get("premedian_radius_m", 10.0)),
            "min_sets": int(p.get("premedian_min_sets", 2))}


# ----------------------------------------------------------------------------------- step 11: per-fish products
# Steps 11 (export), 11b (bathymetry check), 11c (pre-median) and 12c (positions DBSCAN) and the fish figures, done
# one fish at a time by DENG_WORKERS processes (run_tag_processes: same memory/disk guards as step 10), so no step
# holds more than one fish's solutions in memory (whole-table versions ran out of memory at 486 fish). Per fish: read
# its step-10 CSVs in chunks, flag solved rows (bathymetry, pre-median), load every row into tblPositions_Deng, run
# DBSCAN on its pings into tblPositions_DengDBSCAN, then its figures and fish_positions/qc/SD pieces. A finished fish
# gets a marker (resumable; a retried fish's rows are deleted first). Fish without a step-10 marker (failed in step
# 10) are skipped and listed. A last pass combines the pieces into fish_positions.csv, fish_qc.csv and the SD maps.
FISH_DONE_FOLDER = "fish_products_done"
FISH_PARTS_FOLDER = "fish_products_parts"
BATHY_COLUMNS = ("bathymetry_check", "bathy_z", "wsel_at_time")
CSV_CHUNK_ROWS = 1_000_000
SOLVED = "solution found"


def premedian_pairwise(gpu):
    """Squared XY distances between all solutions of one transmission: GPU (PyTorch) or CPU (NumPy)."""
    if gpu:
        import torch as _torch

        def pairwise(p):
            x = _torch.from_numpy(p).to(dtype=_torch.float32)
            xx = (x * x).sum(dim=1, keepdim=True)
            return (xx + xx.T - 2.0 * (x @ x.T)).clamp(min=0.0).cpu().numpy()
        return pairwise
    return lambda p: ((p[:, None, :] - p[None, :, :]) ** 2).sum(axis=-1)


def premedian_reasons(pos, s, eq, z_min, pairwise):
    """Pre-median screen of one fish's solved rows (solution, transNo, r0-r3, X, Y, Z): box gate (3D receiver hull +
    margin, surface to deepest receiver - pad; non-finite solutions always rejected), then per transmission and root
    keep the solutions within radius_m (XY) of the densest solution; fewer than min_sets distinct receiver sets
    rejects the transmission. Returns the rejection reason per row ('' = kept) and the box mask."""
    xy = pos[["X", "Y"]].to_numpy(dtype=float)
    finite = np.isfinite(pos[["X", "Y", "Z"]].to_numpy(dtype=float)).all(axis=1)
    # Largest signed distance beyond a hull edge (unit normals); <= margin means inside the mitred margin band.
    beyond = np.max(np.nan_to_num(xy) @ eq[:, :2].T + eq[:, 2], axis=1)
    box_bad = ~finite
    if s["box"]:
        box_bad = box_bad | (beyond > s["box_margin_m"])
        if s["box_z"]:
            box_bad = box_bad | (pos.Z.to_numpy() > s["box_z_top_m"]) | (pos.Z.to_numpy() < z_min)
    reason = pd.Series("", index=pos.index, dtype=object)
    reason[box_bad] = PREMEDIAN_BOX
    keep = pos[~box_bad]
    sets = pd.Series(["+".join(r) for r in np.sort(keep[["r0", "r1", "r2", "r3"]].astype(str).to_numpy(), axis=1)],
                     index=keep.index)
    r2 = s["radius_m"] ** 2
    for _, g in keep.groupby(["solution", "transNo"], sort=False):
        d2 = pairwise(g[["X", "Y"]].to_numpy(dtype=float))
        near = d2 <= r2
        n = near.sum(axis=1)
        ties = np.flatnonzero(n == n.max())
        best = ties[np.argmin([d2[i][near[i]].sum() for i in ties])]
        inside = near[best]
        inside_sets = sets.loc[g.index[inside]]
        n_sets = inside_sets.nunique()
        # Deng produces multiple 4-receiver combos per transmission -> multiple solutions
        # per group -> min_sets cross-validates against clock artifacts. Chan produces
        # exactly ONE all-receiver least-squares solution per transmission -> single
        # solution per group -> min_sets is inapplicable (no combos to cross-validate).
        if len(g) > 1 and n_sets < s["min_sets"]:
            reason[g.index] = PREMEDIAN_UNSUPPORTED
        else:
            reason[g.index[~inside]] = PREMEDIAN_OUTLIER
    return reason, box_bad


def dbscan_settings(c):
    """[positioning] positions DBSCAN options (None when positions_dbscan = false)."""
    if not positions_dbscan_enabled(c):
        return None
    p = c._positioning
    mode = str(p.get("dbscan_mode", "distance")).lower()
    if mode not in ("distance", "acceleration"):
        raise ValueError("dbscan_mode must be 'distance' or 'acceleration', got %r" % mode)
    return {"mode": mode, "eps": float(p.get("dbscan_eps_m", 8.0 if mode == "acceleration" else 5.0)),
            "min_samples": int(p.get("dbscan_min_samples", 5)), "accel_scale": float(p.get("dbscan_accel_scale", 5.0)),
            "depth_weight": float(p.get("dbscan_depth_weight", 1.0)), "gap_s": float(p.get("dbscan_accel_gap_s", 12.0)),
            # With the pre-median filter on, the ping position is the median of the surviving solutions (robust).
            "agg": "median" if premedian_settings(c)["enabled"] else "mean"}


def dbscan_kept_transmissions(rows, d, gpu):
    """Positions DBSCAN for one fish's root-B solved rows: 'distance' clusters per-transmission XY; 'acceleration'
    clusters XY, depth * depth_weight and horizontal acceleration * accel_scale. Returns (kept transNo, note)."""
    DBSCAN, backend = None, "sklearn-cpu"
    if gpu:
        try:
            from cuml.cluster import DBSCAN
            backend = "cuml-gpu"
        except ImportError:
            DBSCAN = None
    if DBSCAN is None:
        from sklearn.cluster import DBSCAN
    rows = rows.assign(**{col: pd.to_numeric(rows[col], errors="coerce") for col in ("X", "Y", "Z", "ToA", "T01")})
    if d["mode"] == "acceleration":
        rows = rows.assign(t0=rows.ToA - rows.T01)
        rows = rows[np.isfinite(rows[["X", "Y", "Z", "t0"]]).all(axis=1) & rows[["X", "Y", "Z"]].abs().lt(1000).all(axis=1)]
    if rows.empty:
        return set(), {"mode": d["mode"], "transmissions": 0, "kept": 0, "backend": backend}
    if d["mode"] == "distance":
        ping = rows.groupby("transNo")[["X", "Y"]].agg(d["agg"])
        features = ping.to_numpy(dtype=float)
    else:
        ping = rows.groupby("transNo").agg(X=("X", d["agg"]), Y=("Y", d["agg"]), Z=("Z", d["agg"]),
                                           t0=("t0", "median")).sort_values("t0")
        accel = ping_acceleration(ping.t0.to_numpy(), ping[["X", "Y"]].to_numpy(), d["gap_s"])
        accel = np.where(np.isnan(accel), np.nanmedian(accel) if np.isfinite(accel).any() else 0.0, accel)
        features = np.column_stack([ping.X, ping.Y, d["depth_weight"] * ping.Z, d["accel_scale"] * accel])
    labels = DBSCAN(eps=d["eps"], min_samples=d["min_samples"]).fit_predict(features)
    kept = {float(t) for t in ping.index[np.asarray(labels) != -1]}
    return kept, {"mode": d["mode"], "transmissions": int(len(ping)), "kept": len(kept), "eps_m": d["eps"],
                  "min_samples": d["min_samples"], "backend": backend}


def bathymetry_mode(c):
    """Step 11b's choice: 'bathymetry' with bathy_path (or water_column and tblBathymetry already loaded), 'wsel' with
    water_column only, None when both are off."""
    if c._ats.get("bathy_path"):
        return "bathymetry"
    if c._ats.get("water_column", False):
        return "bathymetry" if "tblBathymetry" in table_names(c.db) else "wsel"
    return None


def fish_figure_settings(c):
    """[outputs] fish_figures / figure_tags and [figures] options for the per-fish figures and CSVs."""
    import fish_figures_2025 as ff
    outputs = c.run.get("outputs", {})
    if not outputs.get("fish_figures", False):
        return None
    products = list(ff.figures_section(c.run_file).get("fish_products", ff.FISH_PRODUCTS))
    unknown = set(products) - set(ff.FISH_PRODUCTS)
    if unknown:
        raise ValueError("[figures] fish_products: unknown %s (choose from %s)" % (sorted(unknown), list(ff.FISH_PRODUCTS)))
    floor_m, _ = ff.resolve_depth_floor(c.db, None, c.run_file)
    out = Path(c.paths.get("output_figures") or (c.db.parent / "figures"))
    return {"out": str(out), "products": products, "floor_m": float(floor_m),
            "tags": list(outputs.get("figure_tags") or []), "run_file": str(c.run_file)}


def fish_settings(c):
    """Everything a fish's step-11 products depend on besides its step-10 result (its marker signature)."""
    import fish_figures_2025 as ff
    con = sqlite3.connect("file:%s?mode=ro" % str(c.db).replace("\\", "/"), uri=True)
    try:
        hull = ff.hull_receivers(con, c.receivers_3d)
    finally:
        con.close()
    return json.loads(json.dumps({
        "bathymetry": bathymetry_mode(c), "bathy_path": str(c._ats.get("bathy_path") or ""),
        "bathy_crs": c._ats.get("bathy_input_crs", "EPSG:26910"), "premedian": premedian_settings(c),
        "receivers_3d": list(c.receivers_3d), "dbscan": dbscan_settings(c), "figures": fish_figure_settings(c),
        "hull": {r: [float(hull.at[r, k]) for k in ("X_t", "Y_t", "Z_t")] for r in hull.index}}, default=str))


def fish_eligible_tags(c):
    """Tags step 10 finished (marker without error); the rest are skipped by step 11."""
    folder = c.work / DENG_DONE_FOLDER
    eligible, skipped = [], []
    for tag in c.tags:
        marker = folder / ("%s.json" % tag)
        if marker.exists() and "error" not in json.loads(marker.read_text())["result"]:
            eligible.append(tag)
        else:
            skipped.append(tag)
    return eligible, skipped


def fish_signature(c, tag, settings):
    return {"positions": json.loads((c.work / DENG_DONE_FOLDER / ("%s.json" % tag)).read_text()), "settings": settings}


def fish_markers(c, signatures, prune=True):
    """Valid step-11 markers {tag: marker}; stale ones are deleted (unless prune is False)."""
    folder = c.work / FISH_DONE_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    done = {}
    for marker in folder.glob("*.json"):
        if marker.name == "_combined.json":
            continue
        try:
            m = json.loads(marker.read_text())
        except ValueError:
            m = None
        if m is not None and m.get("signature") == signatures.get(marker.stem):
            done[marker.stem] = m
        elif prune:
            marker.unlink()
    return done


def fish_products_done(c):
    combined = c.work / FISH_DONE_FOLDER / "_combined.json"
    if not combined.exists() or "tblPositions_Deng" not in table_names(c.db):
        return False
    eligible, _ = fish_eligible_tags(c)
    settings = fish_settings(c)
    signatures = {tag: fish_signature(c, tag, settings) for tag in eligible}
    markers = fish_markers(c, signatures)
    import fish_figures_2025 as ff
    return (all(tag in markers for tag in eligible) and
            json.loads(combined.read_text()) == {"tags": sorted(eligible), "settings": settings,
                                                 "parts_version": ff.PARTS_VERSION})


def delete_fish_rows(db, tag):
    con = sqlite3.connect(db, timeout=86400)
    con.execute("pragma secure_delete = off")
    try:
        for table in ("tblPositions_Deng", "tblPositions_DengDBSCAN"):
            if con.execute("select 1 from sqlite_master where type = 'table' and name = ?", (table,)).fetchone():
                con.execute("delete from %s where Tag_ID = ?" % table, (tag,))
        con.commit()
    finally:
        con.close()


def reset_fish_tables(c, settings):
    """Fresh tblPositions_Deng / tblPositions_DengDBSCAN (columns of the step-10 CSVs, indexed by Tag_ID)."""
    con = sqlite3.connect(c.db, timeout=86400)
    con.execute("pragma secure_delete = off")  # Spark's SQLite zero-fills freed pages: hours for a 250 GB drop
    for table in ("tblPositions_Deng", "tblPositions_DengDBSCAN", "tblPreMedianFilter"):
        con.execute("drop table if exists %s" % table)
    con.commit()
    con.close()
    extra = ("solution", "Tag_ID") + (BATHY_COLUMNS if settings["bathymetry"] else ())
    lp.widen_table(c.db, "tblPositions_Deng", c.work / "positions", extra=extra)
    con = sqlite3.connect(c.db, timeout=86400)
    con.execute("create index idx_positions_deng_tag on tblPositions_Deng (Tag_ID)")
    con.execute("create table tblPositions_DengDBSCAN as select * from tblPositions_Deng where 0")
    con.execute("create index idx_positions_dbscan_tag on tblPositions_DengDBSCAN (Tag_ID)")
    con.commit()
    con.close()
    for folder in (FISH_DONE_FOLDER, FISH_PARTS_FOLDER):
        shutil.rmtree(c.work / folder, ignore_errors=True)
        (c.work / folder).mkdir(parents=True)


def _fish_tag_worker(cfg_json, tag):
    """Step 11 for one fish in its own process (see run_tag_processes); returns a summary or {'error': ...}."""
    began = time.time()
    try:
        result = _fish_tag(json.loads(cfg_json), tag)
    except Exception as error:
        return {"tag": tag, "error": "%s: %s" % (type(error).__name__, error),
                "trace": traceback.format_exc()[-3000:], "seconds": round(time.time() - began, 1)}
    result["seconds"] = round(time.time() - began, 1)
    return result


def _fish_tag(cfg, tag):
    from jsats3d import bathymetry as bth
    files = {r: Path(cfg["positions"]) / ("%s_solution%s.csv" % (tag, r)) for r in "AB"}
    files = {r: f for r, f in files.items() if f.exists()}
    result = {"tag": tag, "rows": 0, "solved": 0}
    con = sqlite3.connect(cfg["db"], timeout=86400)
    con.execute("pragma secure_delete = off")
    try:
        for table in ("tblPositions_Deng", "tblPositions_DengDBSCAN"):   # a retried fish starts clean
            con.execute("delete from %s where Tag_ID = ?" % table, (tag,))
        con.commit()
        # Pass 1: the fish's solved rows (and hull-filter rejects, spatial SD only) in compact types.
        rec_type = pd.CategoricalDtype(cfg["rec_ids"])
        comment_type = pd.CategoricalDtype([SOLVED, OUTSIDE_ARRAY] + [PREMEDIAN_BOX, PREMEDIAN_OUTLIER, PREMEDIAN_UNSUPPORTED])
        pieces = []
        for root, f in files.items():
            for ch in pd.read_csv(f, chunksize=CSV_CHUNK_ROWS, dtype={"comment": str},
                                  usecols=["Unnamed: 0", "transNo", "r0", "r1", "r2", "r3", "X", "Y", "Z", "ToA", "T01",
                                           "comment"]):
                ch = ch[ch.comment.isin((SOLVED, OUTSIDE_ARRAY))]
                if len(ch):
                    ch = ch.rename(columns={"Unnamed: 0": "row"}).assign(solution=root)
                    for col in ("r0", "r1", "r2", "r3"):
                        ch[col] = ch[col].astype(str).astype(rec_type)
                    ch["comment"] = ch.comment.astype(comment_type)
                    for col in ("transNo", "X", "Y", "Z", "ToA", "T01"):
                        ch[col] = pd.to_numeric(ch[col], errors="coerce")
                    pieces.append(ch)
        sol = (pd.concat(pieces, ignore_index=True) if pieces else
               pd.DataFrame(columns=["row", "transNo", "r0", "r1", "r2", "r3", "X", "Y", "Z", "ToA", "T01", "comment",
                                     "solution"]))
        del pieces
        solved = (sol.comment == SOLVED).to_numpy()
        result["solved"] = int(solved.sum())
        # Bathymetry / water-column flags on the solved rows (step 11b rule).
        if cfg["bathymetry"]:
            ctx = bth.water_column_context(cfg["db"], cfg["bathymetry"])
            if ctx is not None and solved.any():
                s = sol[solved]
                checks, bathy_z, wsel = bth.classify_solutions(ctx, s.X, s.Y, s.Z, s.ToA)
                for col, values in zip(BATHY_COLUMNS, (checks, bathy_z, wsel)):
                    sol[col] = np.nan if col != "bathymetry_check" else None
                    sol.loc[solved, col] = values
                result["bathymetry"] = {k: int(v) for k, v in pd.Series(checks).value_counts().items()}
        # Pre-median screen (step 11c rule); rejected rows keep their row with a 'premedian ...' comment.
        audit = None
        p = cfg["premedian"]
        if p["enabled"] and solved.any():
            eq, z_min = np.array(cfg["premedian_eq"]), cfg["premedian_z_min"]
            pos = sol[solved]
            reason, box_bad = premedian_reasons(pos, p, eq, z_min, premedian_pairwise(cfg["gpu_premedian"]))
            flagged = reason[reason != ""]
            sol.loc[flagged.index, "comment"] = flagged.to_numpy()
            audit = {"tag_root": [], "receiver": {}}
            pos = pos.assign(reason=reason)
            for root, g in pos.groupby("solution"):
                audit["tag_root"].append({"scope": "tag_root", "Tag_ID": tag, "solution": root, "Rec_ID": None,
                                          "found_before": len(g), "box": int((g.reason == PREMEDIAN_BOX).sum()),
                                          "outlier": int((g.reason == PREMEDIAN_OUTLIER).sum()),
                                          "unsupported": int((g.reason == PREMEDIAN_UNSUPPORTED).sum()),
                                          "kept_transmissions": int(g[g.reason == ""].transNo.nunique()),
                                          "transmissions_before": int(g.transNo.nunique())})
            members = pos[["r0", "r1", "r2", "r3"]].astype(str)
            for r in sorted(set(members.to_numpy().ravel()) - {"nan", "None"}):
                g = pos[members.eq(r).any(axis=1)]
                audit["receiver"][r] = [len(g), int((g.reason == PREMEDIAN_BOX).sum()),
                                        int((g.reason == PREMEDIAN_OUTLIER).sum()),
                                        int((g.reason == PREMEDIAN_UNSUPPORTED).sum())]
            result["premedian"] = audit
        # Pass 2: every row into tblPositions_Deng, with the flags above (step 11 rule: one row per CSV row).
        flags = {}
        for root in files:
            sub = sol[sol.solution == root].set_index("row")
            flags[root] = (sub.comment.astype(object)[sub.comment.astype(object) != SOLVED] if p["enabled"] else None,
                           {col: sub[col] for col in BATHY_COLUMNS if col in sub})
        for root, f in files.items():
            changed, bathy = flags[root]
            for ch in pd.read_csv(f, chunksize=CSV_CHUNK_ROWS):
                ch["solution"], ch["Tag_ID"] = root, tag
                key = ch["Unnamed: 0"]
                if changed is not None and len(changed):
                    ch["comment"] = key.map(changed).fillna(ch.comment)
                for col, values in bathy.items():
                    ch[col] = key.map(values)
                ch.to_sql("tblPositions_Deng", con, if_exists="append", index=False, chunksize=10000)
                result["rows"] += len(ch)
        sol["comment"] = sol.comment.astype(object)
        # Positions DBSCAN (step 12c rule) on the root-B pings; every solved row of the kept transmissions is copied.
        if cfg["dbscan"]:
            b = sol[(sol.solution == "B") & (sol.comment == SOLVED)]
            kept, result["dbscan"] = dbscan_kept_transmissions(b[["transNo", "X", "Y", "Z", "ToA", "T01"]], cfg["dbscan"],
                                                               cfg["gpu_dbscan"])
            con.execute("create temp table if not exists dbscan_kept (transNo REAL primary key)")
            con.execute("delete from temp.dbscan_kept")
            con.executemany("insert into temp.dbscan_kept values (?)", [(t,) for t in kept])
            con.execute("insert into tblPositions_DengDBSCAN select p.* from tblPositions_Deng p "
                        "join temp.dbscan_kept k on cast(p.transNo as real) = k.transNo "
                        "where p.Tag_ID = ? and p.comment = ?", (tag, SOLVED))
            con.commit()
        # Figures and the fish's pieces of fish_positions.csv, fish_qc.csv and the SD maps.
        fig = cfg["figures"]
        if fig and (not fig["tags"] or tag in fig["tags"]):
            import fish_figures_2025 as ff
            b = sol[sol.solution == "B"].assign(Tag_ID=tag, in_hull=np.nan)
            p_all = ff.root_b_rows(b[b.comment.isin((SOLVED, OUTSIDE_ARRAY))])
            p_found = p_all[p_all.comment == SOLVED]
            part = ff.tag_part(con, tag, p_found, p_all, b[b.comment == SOLVED], fish_hull(cfg), fig["floor_m"],
                               set(fig["products"]), Path(fig["out"]), fish_hull(cfg), cfg["shift_s"], cfg["has_kind"])
            if part is not None:
                pd.to_pickle(part, Path(cfg["parts"]) / ("%s.pkl" % tag))
                result["positioned"] = int(part["positions"].x_m.notna().sum())
        return result
    finally:
        con.close()


def fish_hull(cfg):
    hull = pd.DataFrame(cfg["hull"], index=["X_t", "Y_t", "Z_t"]).T
    hull.index.name = "Rec_ID"
    return hull


def _fish_figures_worker(cfg_json, tag):
    """Figures and pieces only, for a fish whose rows are already in tblPositions_Deng (refresh of an older piece
    format); reads them back from the database. Returns a summary or {'error': ...}."""
    import fish_figures_2025 as ff
    began = time.time()
    cfg = json.loads(cfg_json)
    fig = cfg["figures"]
    try:
        con = sqlite3.connect("file:%s?mode=ro" % cfg["db"].replace("\\", "/"), uri=True, timeout=86400)
        try:
            p_found, p_all, solved = ff.tag_rows_from_db(con, tag)
            part = ff.tag_part(con, tag, p_found, p_all, solved, fish_hull(cfg), fig["floor_m"], set(fig["products"]),
                               Path(fig["out"]), fish_hull(cfg), cfg["shift_s"], cfg["has_kind"])
        finally:
            con.close()
        if part is not None:
            pd.to_pickle(part, Path(cfg["parts"]) / ("%s.pkl" % tag))
        return {"tag": tag, "positioned": int(part["positions"].x_m.notna().sum()) if part is not None else 0,
                "seconds": round(time.time() - began, 1)}
    except Exception as error:
        return {"tag": tag, "error": "%s: %s" % (type(error).__name__, error),
                "trace": traceback.format_exc()[-3000:], "seconds": round(time.time() - began, 1)}


def stale_fish_parts(c, settings, tags, results):
    """Finished fish whose saved piece is missing or in an older format (figures enabled)."""
    import fish_figures_2025 as ff
    fig = settings["figures"]
    if not fig:
        return []
    stale = []
    for tag in tags:
        if fig["tags"] and tag not in fig["tags"]:
            continue
        if "positioned" not in results.get(tag, {}):
            continue  # no root-B fixes: never had a piece
        f = c.work / FISH_PARTS_FOLDER / ("%s.pkl" % tag)
        if not f.exists() or pd.read_pickle(f).get("version", 1) < ff.PARTS_VERSION:
            stale.append(tag)
    return stale


def fish_products_run(c):
    """Step 11 (per fish): export, bathymetry check, pre-median, positions DBSCAN, fish figures and CSVs."""
    import fish_figures_2025 as ff
    from scipy.spatial import ConvexHull
    from jsats3d import bathymetry as bth
    eligible, skipped = fish_eligible_tags(c)
    if skipped:
        print("FISH: %d tag(s) without a finished step-10 result are skipped: %s" % (len(skipped), skipped), flush=True)
    if not eligible:
        raise RuntimeError("check failed: no tag finished step 10")
    settings = fish_settings(c)
    signatures = {tag: fish_signature(c, tag, settings) for tag in eligible}
    finished_only = getattr(c, "finished_only", False)
    markers = (fish_markers(c, signatures, prune=not finished_only) if "tblPositions_Deng" in table_names(c.db)
               else {})
    if not markers and finished_only:
        raise RuntimeError("--finished-only: no finished fish match the current settings; not rebuilding "
                           "tblPositions_Deng in this mode (run without --finished-only for a full step 11)")
    if not markers:
        print("FISH: building tblPositions_Deng / tblPositions_DengDBSCAN from scratch", flush=True)
        reset_fish_tables(c, settings)
        if settings["bathymetry"] == "bathymetry" and settings["bathy_path"]:
            path = lp.resolve_path(settings["bathy_path"])
            print("Bathymetry: loading %s (CRS: %s)" % (path, settings["bathy_crs"]), flush=True)
            bth.load_xyz(str(c.db), path, input_crs=settings["bathy_crs"])
    else:
        print("FISH: resuming, %d of %d tags already done (kept); %d to go"
              % (len(markers), len(eligible), len(eligible) - len(markers)), flush=True)
    (c.work / FISH_PARTS_FOLDER).mkdir(parents=True, exist_ok=True)
    if settings["figures"]:
        Path(settings["figures"]["out"]).mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect("file:%s?mode=ro" % str(c.db).replace("\\", "/"), uri=True)
    rec_ids = list(pd.read_sql("select Rec_ID from tblReceiver", con).Rec_ID.astype(str))
    shift_s, has_kind = ff.utc_shift_s(con), ff.has_clock_kind(con)
    con.close()
    cfg = dict(settings, db=str(c.db), positions=str(c.work / "positions"), parts=str(c.work / FISH_PARTS_FOLDER),
               rec_ids=rec_ids, shift_s=shift_s, has_kind=has_kind,
               gpu_premedian=bool(_GPU_PREMEDIAN), gpu_dbscan=bool(_GPU_DBSSCAN))
    if settings["premedian"]["enabled"]:
        rec = lp.query(c.db, "select Rec_ID, X_t, Y_t, Z_t from tblReceiver").set_index("Rec_ID")
        missing = [r for r in c.receivers_3d if r not in rec.index]
        if missing:
            raise RuntimeError("check failed: receivers_3d not in tblReceiver: %s" % missing)
        rec = rec.loc[c.receivers_3d, ["X_t", "Y_t", "Z_t"]].astype(float)
        cfg["premedian_eq"] = ConvexHull(rec[["X_t", "Y_t"]].to_numpy()).equations.tolist()
        cfg["premedian_z_min"] = float(rec.Z_t.min()) - settings["premedian"]["box_z_pad_m"]
    cfg_json = json.dumps(cfg)
    csvs = lambda tag: [c.work / "positions" / ("%s_solution%s.csv" % (tag, r)) for r in "AB"]
    size = lambda tag: sum(f.stat().st_size for f in csvs(tag) if f.exists())

    def on_done(tag, res):
        if "error" in res:
            print("FISH: %s failed: %s\n%s" % (tag, res["error"], res.get("trace", "")), flush=True)
            delete_fish_rows(c.db, tag)
            (c.work / FISH_PARTS_FOLDER / ("%s.pkl" % tag)).unlink(missing_ok=True)
        else:
            (c.work / FISH_DONE_FOLDER / ("%s.json" % tag)).write_text(
                json.dumps({"signature": signatures[tag], "result": res}, default=str))

    queue = sorted([t for t in eligible if t not in markers], key=size)
    later = []
    if getattr(c, "finished_only", False) and (queue or getattr(c, "fish_limit", 0)):
        later, queue = queue, []
        print("FISH: --finished-only: %d unfinished fish left for a later run: %s" % (len(later), later), flush=True)
        later = later or []
    print("FISH: %d tags, %d workers; per fish: export%s%s%s%s" % (
        len(queue), DENG_WORKERS, ", %s check" % settings["bathymetry"] if settings["bathymetry"] else "",
        ", pre-median" if settings["premedian"]["enabled"] else "", ", DBSCAN" if settings["dbscan"] else "",
        ", figures" if settings["figures"] else ""), flush=True)
    results = {tag: m["result"] for tag, m in markers.items()}
    results.update(run_tag_processes("FISH", queue, _fish_tag_worker, lambda tag: (cfg_json, tag),
                                     c.work / "fish_products_results", on_done, c.db.parent,
                                     cleanup=lambda tag: delete_fish_rows(c.db, tag)))
    done_now = [t for t in eligible if t in results and "error" not in results[t]]
    limit = getattr(c, "fish_limit", 0)
    if limit:
        # --fish-limit N (with --finished-only): first N finished fish in run-file tag order
        later = later + done_now[limit:]
        done_now = done_now[:limit]
        print("FISH: --fish-limit %d: outputs for %d fish (%s)" % (limit, len(done_now), ", ".join(done_now[:3]) + (
            " ..." if len(done_now) > 3 else "")), flush=True)
    stale = stale_fish_parts(c, settings, done_now, results)
    if stale:
        print("FIGS: refreshing figures and pieces of %d finished fish (new fish_positions.csv columns); rows are "
              "read back from the database, not reloaded" % len(stale), flush=True)
        refreshed = run_tag_processes("FIGS", sorted(stale, key=size), _fish_figures_worker,
                                      lambda tag: (cfg_json, tag), c.work / "fish_figures_results",
                                      lambda tag, res: None, c.db.parent)
        for tag, res in refreshed.items():
            if "error" in res:
                print("FIGS: %s failed: %s\n%s" % (tag, res["error"], res.get("trace", "")), flush=True)
                results[tag] = dict(results[tag], error="figure refresh: %s" % res["error"])
    failed = {t: r["error"] for t, r in results.items() if "error" in r}
    done = [t for t in done_now if t not in failed]
    if failed:
        print("FISH WARNING: %d tag(s) failed: %s" % (len(failed), list(failed.items())[:3]), flush=True)
        if not done:
            raise RuntimeError("FISH failed for every tag")
    # Combine the per-fish pieces.
    notes = {"tags": len(done), "skipped_step10": skipped, "failed": failed,
             "rows": sum(results[t]["rows"] for t in done), "solved": sum(results[t]["solved"] for t in done)}
    if settings["bathymetry"]:
        totals = {}
        for t in done:
            for k, v in results[t].get("bathymetry", {}).items():
                totals[k] = totals.get(k, 0) + v
        notes["bathymetry"] = totals
    if settings["dbscan"]:
        notes["dbscan_transmissions_kept"] = sum(results[t].get("dbscan", {}).get("kept", 0) for t in done)
        notes["dbscan_transmissions"] = sum(results[t].get("dbscan", {}).get("transmissions", 0) for t in done)
    if settings["premedian"]["enabled"]:
        notes["premedian"] = write_premedian_audit(c, [results[t].get("premedian") for t in done], notes["rows"],
                                                   settings["premedian"])
    if settings["figures"]:
        order = [t for t in ff.TAG_ORDER if t in done] + sorted(set(done) - set(ff.TAG_ORDER))
        parts = [pd.read_pickle(c.work / FISH_PARTS_FOLDER / ("%s.pkl" % t)) for t in order
                 if (c.work / FISH_PARTS_FOLDER / ("%s.pkl" % t)).exists()]
        if parts:
            con = sqlite3.connect("file:%s?mode=ro" % str(c.db).replace("\\", "/"), uri=True)
            rec_all = pd.read_sql("select * from tblReceiver", con).set_index("Rec_ID")
            con.close()
            table = ff.finish_outputs(Path(settings["figures"]["out"]), [p["positions"] for p in parts],
                                      [p["qc"] for p in parts if p["qc"] is not None], [p["sd"] for p in parts],
                                      rec_all, list(settings["hull"]), c.run_file)
            notes["fish_positions_rows"], notes["positioned"] = len(table), int(table.x_m.notna().sum())
    if failed:
        raise RuntimeError("FISH: %d tag(s) failed (%s); rerun to retry them (finished tags are kept)"
                           % (len(failed), ", ".join(failed)))
    if later:
        # Outputs cover the finished fish only; the step stays not-done so a normal run adds the rest and recombines.
        notes["left_for_later"] = later
        print("FISH: combined outputs written for %d finished fish; %d fish left for a later run (rerun without "
              "--finished-only to add them)" % (len(done), len(later)), flush=True)
    else:
        (c.work / FISH_DONE_FOLDER / "_combined.json").write_text(
            json.dumps({"tags": sorted(eligible), "settings": settings, "parts_version": ff.PARTS_VERSION}))
    return notes


def write_premedian_audit(c, audits, total_rows, s):
    """tblPreMedianFilter from the per-fish pre-median audits (per tag/root, per receiver, all)."""
    rows, receivers = [], {}
    for a in audits:
        if not a:
            continue
        rows.extend(a["tag_root"])
        for r, v in a["receiver"].items():
            receivers[r] = [x + y for x, y in zip(receivers.get(r, [0, 0, 0, 0]), v)]
    for r in sorted(receivers):
        found, box, outlier, unsupported = receivers[r]
        rows.append({"scope": "receiver", "Tag_ID": None, "solution": None, "Rec_ID": r, "found_before": found,
                     "box": box, "outlier": outlier, "unsupported": unsupported,
                     "kept_transmissions": None, "transmissions_before": None})
    summary = pd.DataFrame(rows)
    tag_rows = summary[summary.scope == "tag_root"] if len(summary) else summary
    totals = {k: int(tag_rows[k].sum()) if len(tag_rows) else 0 for k in ("found_before", "box", "outlier", "unsupported")}
    summary = pd.concat([summary, pd.DataFrame([dict(scope="all", **totals)])], ignore_index=True)
    summary["rejected_share"] = (summary.box + summary.outlier + summary.unsupported) / summary.found_before.clip(lower=1)
    summary["total_rows"] = total_rows
    summary["rejected"] = totals["box"] + totals["outlier"] + totals["unsupported"]
    summary["settings"] = json.dumps(s)
    con = sqlite3.connect(c.db, timeout=86400)
    summary.to_sql("tblPreMedianFilter", con, if_exists="replace", index=False)
    con.commit()
    con.close()
    print("PRE-MEDIAN FILTER: %d of %d found solutions rejected (box %d, epoch outlier %d, unsupported %d); settings %s"
          % (summary.rejected.iloc[0], totals["found_before"], totals["box"], totals["outlier"], totals["unsupported"], s),
          flush=True)
    return dict(totals, rejected=int(summary.rejected.iloc[0]))


def positions_2d_done(c):
    legacy_pl = c.run.get("legacy_pipeline", {})
    if not legacy_pl.get("known_depth_diagnostics", False):
        return True
    known_depth_tags = [tag for tag in c.tags if tag in c.fixed_z_2d]
    return not known_depth_tags or "tblPositions_Deng2D" in table_names(c.db)


def positions_2d_run(c):
    """Legacy Deng2D (every receiver set of three, roots A and B) with fish Z fixed per tag, over receivers_2d."""
    legacy_pl = c.run.get("legacy_pipeline", {})
    if not legacy_pl.get("known_depth_diagnostics", False):
        return {"skipped": "known-depth diagnostic disabled; final positions use legacy 3D Deng"}
    known_depth_tags = [tag for tag in c.tags if tag in c.fixed_z_2d]
    if not known_depth_tags:
        return {"skipped": "no configured known tag depths"}
    if not c.receivers_2d:
        raise RuntimeError("check failed: Deng2D needs receivers_2d")
    out = Path(lp.fresh_folder(c.work / "positions_2d"))
    notes = {}
    for tag in known_depth_tags:
        pos = lp.deng_2d(c.db, tag, c.receivers_2d, out, c.work / "figures", c.fixed_z_2d[tag])
        if pos is None:
            raise RuntimeError("check failed: no filtered detections for %s at the 2D receivers" % tag)
        notes[tag] = {"fixed_z": c.fixed_z_2d[tag], "A_found": int((pos.Deng2DSolutionA.comment == "solution found").sum()),
                      "B_found": int((pos.Deng2DSolutionB.comment == "solution found").sum())}
    found = lp.load_2d_positions(c.db, out, c.fixed_z_2d)
    if found < 1:
        raise RuntimeError("check failed: tblPositions_Deng2D has no solutions")
    notes["solution_found"] = found
    return notes


def plot_drag_done(c):
    if not {"FC36", "FFD3"} <= set(c.tags):
        return True
    return all((c.review / ("item12_pipeline3d_3D_legacy_A_%s_%s.png" % (line, tag))).exists()
               for line in DRAG_LINES for tag in ("FC36", "FFD3"))


def plot_drag_run(c):
    """Step 12: four black-GPS/blue-Deng XYZ plots; truth is used only for scoring."""
    if not {"FC36", "FFD3"} <= set(c.tags):
        return {"skipped": "ENT truth is available only for FC36 and FFD3"}
    gps_file = Path(c.paths["config_xlsx"]).parents[1] / "5_array_testing" / "array_testing_drag_GPS.csv"
    cmd = [sys.executable, str(HERE / "ent_analysis_2025.py"), "--db", str(c.db),
           "--out", c.db.stem, "--only", "12", "--gps", str(gps_file), "--lines", *DRAG_LINES]
    result = subprocess.run(cmd, cwd=lp.REPO)
    if result.returncode != 0 or not plot_drag_done(c):
        raise RuntimeError("step 12 failed to generate the four legacy Deng comparison plots")
    return {"folder": str(c.review), "blue_source": "tblPositions_Deng root A mean XYZ",
            "gps_and_tag_depth_used_for_solving": False}


def plot_drag_2d_folder(c):
    return lp.REPO / "output" / "2025_review" / (c.db.stem + "_2d")


def plot_drag_2d_done(c):
    legacy_pl = c.run.get("legacy_pipeline", {})
    return not legacy_pl.get("known_depth_diagnostics", False) or (plot_drag_2d_folder(c) / "item12_pipeline_summary.csv").exists()


def plot_drag_2d_run(c):
    """Optional: scores and plots Deng2D (fish Z fixed) root-A centroids against the drag GPS."""
    legacy_pl = c.run.get("legacy_pipeline", {})
    if not legacy_pl.get("known_depth_diagnostics", False):
        return {"skipped": "known_depth_diagnostics = false"}
    if not {"FC36", "FFD3"} <= set(c.tags):
        return {"skipped": "ENT truth is available only for FC36 and FFD3"}
    # Use the same GPS source as plot_drag_run for consistency; fallback to local copy if K: unavailable
    gps_file = Path(c.paths["config_xlsx"]).parents[1] / "5_array_testing" / "array_testing_drag_GPS.csv"
    if not gps_file.exists():
        gps_file = lp.REPO / "data" / "drag_GPS_2025.csv"
    cmd = [sys.executable, str(HERE / "ent_analysis_2025.py"), "--db", str(c.db), "--out", c.db.stem + "_2d",
           "--only", "12", "--gps", str(gps_file), "--table", "tblPositions_Deng2D", "--plots", "3D_legacy_A",
           "--lines", *DRAG_LINES]
    result = subprocess.run(cmd, cwd=lp.REPO)
    if result.returncode != 0 or not plot_drag_2d_done(c):
        raise RuntimeError("2D plot step did not write its summary")
    return {"folder": str(plot_drag_2d_folder(c)), "pngs": sorted(p.name for p in plot_drag_2d_folder(c).glob("item12_pipeline3d_*.png"))}


def positions_dbscan_enabled(c):
    return bool(c._positioning.get("positions_dbscan", False))


def ping_acceleration(t, xy, gap_s):
    """Horizontal acceleration (m/s^2) at each ping from the pings before and after it; NaN at the ends and across gaps over gap_s."""
    a = np.full(len(t), np.nan)
    if len(t) < 3:
        return a
    dt1, dt2 = t[1:-1] - t[:-2], t[2:] - t[1:-1]
    ok = (dt1 > 0) & (dt2 > 0) & (dt1 <= gap_s) & (dt2 <= gap_s)
    v1 = (xy[1:-1] - xy[:-2]) / np.where(dt1 > 0, dt1, 1)[:, None]
    v2 = (xy[2:] - xy[1:-1]) / np.where(dt2 > 0, dt2, 1)[:, None]
    accel = np.linalg.norm(v2 - v1, axis=1) / (0.5 * (dt1 + dt2))
    a[1:-1][ok] = accel[ok]
    return a


def plot_dbscan_folder(c):
    return lp.REPO / "output" / "2025_review" / (c.db.stem + "_dbscan")


def plot_drag_dbscan_done(c):
    return not positions_dbscan_enabled(c) or (plot_dbscan_folder(c) / "item12_pipeline_summary.csv").exists()


def plot_drag_dbscan_run(c):
    """Optional: step-12 plots and scores from the DBSCAN-screened positions table."""
    if not positions_dbscan_enabled(c):
        return {"skipped": "positions_dbscan = false"}
    if not {"FC36", "FFD3"} <= set(c.tags):
        return {"skipped": "ENT truth is available only for FC36 and FFD3"}
    gps_file = Path(c.paths["config_xlsx"]).parents[1] / "5_array_testing" / "array_testing_drag_GPS.csv"
    cmd = [sys.executable, str(HERE / "ent_analysis_2025.py"), "--db", str(c.db), "--out", c.db.stem + "_dbscan",
           "--only", "12", "--gps", str(gps_file), "--table", "tblPositions_DengDBSCAN", "--plots", "3D_legacy_B",
           "--lines", *DRAG_LINES]
    result = subprocess.run(cmd, cwd=lp.REPO)
    if result.returncode != 0 or not plot_drag_dbscan_done(c):
        raise RuntimeError("DBSCAN plot step did not write its summary")
    return {"folder": str(plot_dbscan_folder(c)), "pngs": sorted(p.name for p in plot_dbscan_folder(c).glob("item12_pipeline3d_*.png"))}


STEPS = [("prepare", "1b", prepare_done, prepare_run), ("clock_jumps", "1c", clock_jumps_done, clock_jumps_run),
         ("metronome", "2-3", metronome_done, metronome_run),
         ("clock_surface", "4", clock_surface_done, clock_surface_run),
         ("deep_beacons", "5", deep_beacons_done, deep_beacons_run),
         ("deep_positions", "6", deep_positions_done, deep_positions_run),
         ("adopt_deep", "6b", adopt_deep_done, adopt_deep_run),
         ("deep_clocks", "7", deep_clocks_done, deep_clocks_run),
         ("fish_multipath", "8", fish_multipath_done, fish_multipath_run),
         ("speed_of_sound", "9", speed_of_sound_done, speed_of_sound_run),
         ("positions", "10", positions_done, positions_run),
         ("fish_products", "11", fish_products_done, fish_products_run),
         ("positions_2d", "12b", positions_2d_done, positions_2d_run),
         ("plot_drag", "13", plot_drag_done, plot_drag_run),
         ("plot_drag_2d", "13c", plot_drag_2d_done, plot_drag_2d_run),
         ("plot_drag_dbscan", "13b", plot_drag_dbscan_done, plot_drag_dbscan_run)]
# Former whole-table steps, now done per fish inside fish_products (old names still work for --only/--from/--to).
STEP_ALIASES = {"export": "fish_products", "bathymetry_check": "fish_products", "premedian": "fish_products",
                "positions_dbscan": "fish_products"}


# ----------------------------------------------------------------------------------------------- driver

def build_context(args):
    run, paths = lp.read_run_file(args.run_file)
    db = lp.resolve_path(args.db) if args.db else paths["output_db"]
    if not db.exists():
        raise SystemExit("database %s not found; run scripts/run_data.py with this run file first" % db)
    # Support both new config sections ([positioning], [ats_2025_pipeline]) and legacy ([legacy]).
    positioning = run.get("positioning", {})
    ats_settings = run.get("ats_2025_pipeline", {})
    legacy = run.get("legacy", {})
    # Parse receiver time bans: {receiver: (start_epoch, end_epoch)}
    time_bans = {}
    for ban in run.get("receiver_time_bans", []):
        rec = ban.get("receiver")
        start_str = ban.get("start")
        end_str = ban.get("end")
        if rec and start_str and end_str:
            start_epoch = pd.Timestamp(start_str).value // 1_000_000_000
            end_epoch = pd.Timestamp(end_str).value // 1_000_000_000
            time_bans[rec] = (start_epoch, end_epoch)
    # Merge: new sections take priority, fall back to legacy for backward compat.
    merged_pos = {}
    merged_pos.update(legacy)
    merged_pos.update(positioning)
    merged_ats = {}
    merged_ats.update(ats_settings)
    
    # Parse GPU/parallel config from [ats_2025_pipeline] TOML section
    global DENG_WORKERS, POST_DENGBATCH, GPU_ENABLED, _PARALLEL_DENGG, _GPU_PREMEDIAN, _GPU_DBSSCAN, DENG_MIN_FREE_GB
    global DENG_MIN_FREE_DISK_GB, DENG_MEMORY_KILL_GB, DENG_DISK_KILL_GB, DENG_TAG_SIZE_LIMIT_GB, DENG_MAX_ATTEMPTS
    DENG_WORKERS = int(merged_ats.get("deng_workers", DENG_WORKERS))
    DENG_MIN_FREE_GB = float(merged_ats.get("deng_min_free_gb", DENG_MIN_FREE_GB))
    DENG_MIN_FREE_DISK_GB = float(merged_ats.get("deng_min_free_disk_gb", DENG_MIN_FREE_DISK_GB))
    DENG_MEMORY_KILL_GB = float(merged_ats.get("deng_memory_kill_gb", DENG_MEMORY_KILL_GB))
    DENG_DISK_KILL_GB = float(merged_ats.get("deng_disk_kill_gb", DENG_DISK_KILL_GB))
    DENG_TAG_SIZE_LIMIT_GB = float(merged_ats.get("deng_tag_size_limit_gb", DENG_TAG_SIZE_LIMIT_GB))
    DENG_MAX_ATTEMPTS = int(merged_ats.get("deng_max_attempts", DENG_MAX_ATTEMPTS))
    POST_DENGBATCH = int(merged_ats.get("post_deng_batch", POST_DENGBATCH))
    GPU_ENABLED = bool(merged_ats.get("gpu_enabled", GPU_ENABLED))
    # Re-detect with config overrides
    _detect_hardware()
    if not GPU_ENABLED:
        _PARALLEL_DENGG = False
        _GPU_PREMEDIAN = False
        _GPU_DBSSCAN = False
    
    study, selection = run["study"], run["selection"]
    surface, deep = list(merged_pos.get("surface_receivers") or []), list(merged_pos.get("deep_receivers") or [])
    receivers_3d = list(merged_pos.get("receivers_3d") or [])
    master_rec, _ = lp.master(db)
    if master_rec not in surface:
        raise SystemExit("master receiver %s must be in surface_receivers" % master_rec)
    # Auto-assign default pulse rate (3 s) to study tags missing one, then build tag list.
    DEFAULT_PULSE_RATE = 3.0
    all_study = lp.query(db, "select Tag_ID, pulseRate from tblTag where TagType = 'study'")
    tags_with_rate = set(all_study[all_study.pulseRate.notna()].Tag_ID)
    tags_without_rate = all_study[all_study.pulseRate.isna()].Tag_ID.tolist()
    if tags_without_rate:
        # Update tblTag in-place so downstream code (multipath, Deng, etc.) sees the rate.
        con = sqlite3.connect(str(db))
        con.executemany("update tblTag set pulseRate = ? where Tag_ID = ?",
                        [(DEFAULT_PULSE_RATE, t) for t in tags_without_rate])
        con.commit()
        con.close()
        print("AUTO-ASSIGNED pulseRate=%.1fs to %d tags without rate: %s"
              % (DEFAULT_PULSE_RATE, len(tags_without_rate), tags_without_rate[:20]), flush=True)
    # After auto-assignment, ALL study tags have a pulse rate. Use selection tags if given,
    # otherwise fall back to all study tags (now all have rates).
    study_tag_ids = set(all_study.Tag_ID)
    sel_tags = selection.get("tags")
    tags = [t for t in (sel_tags or sorted(study_tag_ids)) if t in study_tag_ids]
    if not tags:
        raise SystemExit("no study tags with a pulse rate in %s" % db)
    work = lp.resolve_path(db.parent / ("%s_legacy" % db.stem))
    work.mkdir(parents=True, exist_ok=True)
    deng = deep + ([r for r in receivers_3d if r in surface and r != master_rec]
                   if merged_pos.get("deng_surface", False) else [])  # static only; CFD floats never targets
    deng_tags = {r: lp.query(db, "select Tag_ID from tblReceiver where Rec_ID = ?", (r,)).Tag_ID.iloc[0] for r in deng}
    drag_plots = not getattr(args, "no_drag_plots", False)
    finished_only = bool(getattr(args, "finished_only", False))
    fish_limit = int(getattr(args, "fish_limit", 0) or 0)
    if fish_limit and not finished_only:
        raise SystemExit("--fish-limit needs --finished-only")
    return SimpleNamespace(run=run, paths=paths, run_file=lp.resolve_path(args.run_file), db=db, work=work, surface=surface, deep=deep, receivers_3d=receivers_3d,
                           receivers_2d=list(merged_pos.get("receivers_2d") or []),
                           fixed_z_2d=dict(merged_pos.get("fixed_z_2d_by_tag") or {}),
                           review=lp.REPO / "output" / "2025_review" / db.stem,
                           reference=[r for r in receivers_3d if r not in deep],
                           reference_2d=[r for r in (merged_pos.get("receivers_2d") or receivers_3d) if r not in deep],
                           tags=tags, deng=deng, deng_tags=deng_tags,
                           window_start=str(study["synch_time_start"]), window_end=str(study["synch_time_end"]),
                           drag_plots=drag_plots, finished_only=finished_only, fish_limit=fish_limit,
                           _positioning=merged_pos, _ats=merged_ats, _time_bans=time_bans,
                           _gpu_flags={"available": _GPU_AVAILABLE, "premedian": _GPU_PREMEDIAN,
                                       "dbscan": _GPU_DBSSCAN, "parallel_deng": _PARALLEL_DENGG})


def init_whatif(source, target, swaps):
    """New database from a finished one: derived tables dropped, tblReceiver back at config, then the listed hydrophone positions swapped.

    Only coordinates move (X, Y, Z, X_t, Y_t, Z_t, easting, northing); clock, tag and mount stay with the receiver id.
    tblReceiver_initial keeps the config rows and tblReceiverSwap records what was done."""
    if target.exists():
        raise SystemExit("%s exists; --init-from only creates a new database" % target)
    shutil.copy2(source, target)
    con = sqlite3.connect(target)
    for table in lp.DERIVED_TABLES + ["tblPositions_Deng", "tblPositions_Deng2D", "tblPositions_DengDBSCAN",
                                     "tblPositions_Deng3DConsensus",
                                     "tblPositions_Deng2DJoint", "tblPositions_Deng2DJointQuality",
                                     "tblPositions_Deng3DJoint", "tblPositions_Deng3DJointQuality",
                                     "tblDeepReceiver_step6_solution", lp.PROGRESS_TABLE]:
        con.execute("drop table if exists %s" % table)
    con.execute("drop table tblReceiver")
    con.execute("create table tblReceiver as select * from tblReceiver_initial")
    con.execute("drop table if exists tblReceiverSwap")
    con.execute("create table tblReceiverSwap (Rec_A TEXT, Rec_B TEXT)")
    columns = ["X", "Y", "Z", "X_t", "Y_t", "Z_t", "easting", "northing"]
    for a, b in swaps:
        rows = {r: con.execute("select %s from tblReceiver where Rec_ID = ?" % ", ".join(columns), (r,)).fetchone() for r in (a, b)}
        if None in rows.values():
            raise SystemExit("swap %s %s: receiver not in tblReceiver" % (a, b))
        for rec, other in ((a, b), (b, a)):
            con.execute("update tblReceiver set %s where Rec_ID = ?" % ", ".join("%s = ?" % c for c in columns), (*rows[other], rec))
        con.execute("insert into tblReceiverSwap values (?, ?)", (a, b))
    con.commit()
    con.execute("vacuum")
    con.close()


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=lp.REPO, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_file")
    parser.add_argument("--db", help="database to use instead of [paths] output_db (own work folder, own status file)")
    parser.add_argument("--only", nargs="+", metavar="NAME")
    parser.add_argument("--from", dest="first", metavar="NAME")
    parser.add_argument("--to", dest="last", metavar="NAME")
    parser.add_argument("--list", action="store_true", help="show the steps and exit")
    parser.add_argument("--init-from", metavar="DB", help="what-if: create --db as a reset copy of DB (derived tables dropped, config receivers)")
    parser.add_argument("--swap", nargs=2, action="append", metavar=("REC_A", "REC_B"), help="with --init-from: exchange two hydrophone positions")
    parser.add_argument("--no-drag-plots", action="store_true", help="skip drag plot steps (12, 12b, 12c)")
    parser.add_argument("--finished-only", action="store_true",
                        help="fish_products: combine outputs for fish already finished; leave unfinished fish for later")
    parser.add_argument("--fish-limit", type=int, default=0, metavar="N",
                        help="with --finished-only: outputs for the first N finished fish (run-file tag order) only")
    args = parser.parse_args(argv)
    names = [s[0] for s in STEPS]
    args.only = [STEP_ALIASES.get(n, n) for n in args.only] if args.only else args.only
    args.first, args.last = (STEP_ALIASES.get(n, n) if n else n for n in (args.first, args.last))
    if args.list:
        for name, label, _, run in STEPS:
            print("%-15s step %-4s %s" % (name, label, (run.__doc__ or "").strip().splitlines()[0]))
        return 0
    for given in (args.only or []) + [x for x in (args.first, args.last) if x]:
        if given not in names:
            parser.error("unknown step %r; choose from %s" % (given, names))
    if args.init_from:
        if not args.db:
            parser.error("--init-from needs --db for the new database")
        init_whatif(lp.resolve_path(args.init_from), lp.resolve_path(args.db), args.swap or [])
    elif args.swap:
        parser.error("--swap needs --init-from (it never changes an existing database)")
    c = build_context(args)
    selected = args.only or names[names.index(args.first or names[0]):names.index(args.last or names[-1]) + 1]
    status_path = c.db.parent / ("%s.pipeline_status.json" % c.db.stem)
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    status.update({"database": str(c.db), "run_file": str(Path(args.run_file)), "git_head": git_head(), "tags": c.tags})
    steps = status.setdefault("steps", {})
    print("Database %s\nTags %s | master/anchor from run file | window %s to %s | drag_plots=%s" % (c.db, c.tags, c.window_start, c.window_end, c.drag_plots))
    failed = None
    for name, label, done, run in STEPS:
        # Skip drag plot steps if --no-drag-plots was passed
        if not c.drag_plots and name.startswith("plot_drag"):
            print("\n=== step %s: %s ===" % (label, name), flush=True)
            print("skipped (--no-drag-plots)", flush=True)
            steps.setdefault(name, {})["status"] = "done (skipped, --no-drag-plots)"
            continue
        if name not in selected:
            continue
        print("\n=== step %s: %s ===" % (label, name), flush=True)
        if done(c):
            print("already done, skipped", flush=True)
            steps.setdefault(name, {})["status"] = "done (skipped, output exists)"
            continue
        began = time.time()
        steps[name] = {"label": label, "status": "running", "started": datetime.now().isoformat(timespec="seconds")}
        status_path.write_text(json.dumps(status, indent=2, default=str))
        try:
            notes = run(c)
            steps[name].update(status="ok", minutes=round((time.time() - began) / 60, 1), notes=notes)
            print("ok in %.1f min: %s" % ((time.time() - began) / 60, json.dumps(notes, default=str)[:1500]), flush=True)
        except Exception as error:  # a failed check must stop the run, not be skipped
            trace = traceback.format_exc()
            steps[name].update(status="FAILED", minutes=round((time.time() - began) / 60, 1),
                               error="%s: %s" % (type(error).__name__, error), traceback=trace.splitlines()[-12:])
            failed = name
            print("FAILED: %s: %s" % (type(error).__name__, error), flush=True)
            print("FULL TRACEBACK:")
            print(trace, flush=True)
        status_path.write_text(json.dumps(status, indent=2, default=str))
        if failed:
            break
    print("\nStatus (%s)" % status_path)
    print("| step | name | status | minutes |\n|---|---|---|---|")
    for name, label, _, _ in STEPS:
        s = steps.get(name, {})
        print("| %s | %s | %s | %s |" % (label, name, s.get("status", "not run"), s.get("minutes", "")))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
