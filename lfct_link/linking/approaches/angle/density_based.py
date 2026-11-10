import logging
import os
import re
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger(__name__)

RESULTS_DIR = "./results"
GAP_FOLDER = {}
OUTPUT = "angle"
MODEL_SUBDIR = "model4"
SAVE_BASELINE = False
SAVE_ORACLE = False
BACKUP_NAME = "tracking_links_original_backup.csv"
LINK_COLUMNS = ["frame_start", "frame_end", "source_cell_id", "target_spot_id",
                "source_x", "source_y", "target_x", "target_y", "distance", "predicted_distance",
                "method", "angle_source", "density_category", "displacement_used",
                "angle_deg_used", "predicted_angle_deg", "ground_truth_angle_deg"]

NEIGHBORHOOD_RADIUS = 200
DENSITIES = ["few", "medium", "many"]
MIN_CELLS_WARN = 30

DISP_MIN, DISP_MAX, DISP_STEP = 4.0, 120.0, 0.5
N_ROUNDS = 2
DEFAULT_DISPLACEMENT = 10.0

PRED_ANGLE = "predicted_angle_deg"
GT_ANGLE = "ground_truth_angle_deg"
HAS_PRED = "has_prediction"
NO_PRED = -1

GRID = np.arange(DISP_MIN, DISP_MAX + 1e-9, DISP_STEP)


def input_path(gap, arch, cell_line, seq, fold_idx):
    return (f"{RESULTS_DIR}/{GAP_FOLDER[gap]}/{OUTPUT}/{arch}/{cell_line}/"
            f"fold_{fold_idx}_test_FLD_{seq}/{MODEL_SUBDIR}/lap_data.csv")


def output_root(gap):
    return f"{RESULTS_DIR}/{GAP_FOLDER[gap]}/{OUTPUT}"


def output_dir(gap, arch, cell_line, seq, fold_idx):
    return (f"{output_root(gap)}/{arch}/{cell_line}/"
            f"fold_{fold_idx}_test_FLD_{seq}/{MODEL_SUBDIR}/linking/density_based")


def sequences(gap, arch, cell_line):
    root = f"{output_root(gap)}/{arch}/{cell_line}"
    out = []
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        m = re.match(r"fold_(\d+)_test_FLD_(\d+)$", name)
        if m:
            out.append((int(m.group(1)), int(m.group(2))))
    return sorted(out)


def parse_has_pred(v):
    if pd.isna(v):
        return False
    if isinstance(v, str):
        return v.strip().upper() == "TRUE"
    return bool(v)


def density_categories(xy):
    if len(xy) < 2:
        return np.zeros(len(xy), dtype=int)
    nn = NearestNeighbors(radius=NEIGHBORHOOD_RADIUS).fit(xy)
    counts = np.array([len(nb) - 1 for nb in nn.radius_neighbors(xy, return_distance=False)])
    return np.where(counts <= 3, 0, np.where(counts <= 7, 1, 2))


def load_sequence(gap, arch, cell_line, seq, fold_idx):
    path = input_path(gap, arch, cell_line, seq, fold_idx)
    if not os.path.exists(path):
        log.error(f"Input not found: {path}")
        return None

    df = pd.read_csv(path)
    ftp = f"frame_t_plus_{gap}"
    xt, yt = f"position_x_t_plus_{gap}", f"position_y_t_plus_{gap}"

    if "cell_lifecycle" in df.columns:
        df = df[df["cell_lifecycle"].isin(["normal"])]
    df = df[df["target_spot_id"].notna() & (df["target_spot_id"] != -1)]
    df = df[df["frame_t"].notna() & df[ftp].notna() & df["cell_id"].notna()].copy()
    for c in ["frame_t", ftp, "cell_id", "target_spot_id"]:
        df[c] = df[c].astype(int)
    n_gt = len(df)

    sources = defaultdict(dict)
    targets = defaultdict(dict)
    gt_target = {}
    counts = dict(fast_pred=0, fast_nopred=0, slow=0)

    for rd in df.to_dict("records"):
        ft, fp, cid, tid = rd["frame_t"], rd[ftp], rd["cell_id"], rd["target_spot_id"]
        x, y, tx, ty = rd["position_x_t"], rd["position_y_t"], rd[xt], rd[yt]
        if not (pd.isna(tx) or pd.isna(ty)):
            targets[fp][tid] = (float(tx), float(ty))
        if pd.isna(x) or pd.isna(y):
            continue

        mtype = rd.get("movement_type", "fast")
        ang = rd.get(PRED_ANGLE, NO_PRED)
        gt_ang = rd.get(GT_ANGLE, np.nan)
        valid = (parse_has_pred(rd.get(HAS_PRED, False)) and not pd.isna(ang) and ang != NO_PRED)

        if mtype == "slow":
            info = dict(moving=False, dx=0.0, dy=0.0, angle=0.0, kind="slow", pang=np.nan, gang=np.nan)
            counts["slow"] += 1
        elif valid:
            a = float(ang) % 360.0
            r = np.radians(a)
            info = dict(moving=True, dx=np.cos(r), dy=-np.sin(r), angle=a, kind="cnn",
                        pang=a, gang=float(gt_ang) if not pd.isna(gt_ang) else np.nan)
            counts["fast_pred"] += 1
        else:
            info = dict(moving=False, dx=0.0, dy=0.0, angle=0.0, kind="fast_nopred", pang=np.nan, gang=np.nan)
            counts["fast_nopred"] += 1
        info.update(x=float(x), y=float(y))
        sources[ft][cid] = info
        gt_target[(ft, cid)] = tid

    pairs = sorted(set(zip(df["frame_t"], df[ftp])))
    multi_ft = pd.Series([p[0] for p in pairs]).value_counts()
    multi_fp = pd.Series([p[1] for p in pairs]).value_counts()
    if (multi_ft > 1).any() or (multi_fp > 1).any():
        log.warning(f"  [{arch}] {cell_line} FLD_{seq}: {int((multi_ft > 1).sum())} frame_t values have more "
                    f"than one frame_t_plus_{gap}, {int((multi_fp > 1).sum())} target frames come from more "
                    f"than one frame_t -> cells can be linked twice (same as the original script)")

    frames = []
    for ft, fp in pairs:
        src, tgt = sources.get(ft, {}), targets.get(fp, {})
        if not src or not tgt:
            continue
        sids, tids = sorted(src), sorted(tgt)
        tindex = {t: j for j, t in enumerate(tids)}
        src_xy = np.array([[src[s]["x"], src[s]["y"]] for s in sids])
        frames.append(dict(
            frame_t=ft, frame_tp=fp,
            src_ids=np.array(sids), tgt_ids=np.array(tids),
            src_xy=src_xy, tgt_xy=np.array([tgt[t] for t in tids]),
            dir=np.array([[src[s]["dx"], src[s]["dy"]] for s in sids]),
            moving=np.array([src[s]["moving"] for s in sids]),
            dens=density_categories(src_xy),
            gt_col=np.array([tindex.get(gt_target.get((ft, s)), -1) for s in sids]),
            angle=np.array([src[s]["angle"] for s in sids]),
            kind=[src[s]["kind"] for s in sids],
            pang=np.array([src[s]["pang"] for s in sids], dtype=float),
            gang=np.array([src[s]["gang"] for s in sids], dtype=float),
        ))

    if counts["fast_pred"] == 0:
        log.warning(f"  [{arch}] {cell_line} FLD_{seq}: NO fast cell has a valid prediction - "
                    f"check the '{HAS_PRED}' and '{PRED_ANGLE}' columns")
    log.info(f"  [{arch}] {cell_line} FLD_{seq}: {len(frames)} frame pairs, {n_gt} GT links | "
             f"fast+pred={counts['fast_pred']}, fast-no-pred={counts['fast_nopred']}, slow={counts['slow']}")
    return dict(seq=seq, frames=frames, n_gt=n_gt)


def rows_disp(fr, disp3):
    return np.asarray(disp3, dtype=float)[fr["dens"]] * fr["moving"]


def solve_frame(fr, disp_rows):
    pred = fr["src_xy"] + fr["dir"] * disp_rows[:, None]
    cost = cdist(pred, fr["tgt_xy"])
    r, c = linear_sum_assignment(cost)
    return r, c, cost


def n_correct(frames, disp3):
    tot = 0
    for fr in frames:
        r, c, _ = solve_frame(fr, rows_disp(fr, disp3))
        tot += int(np.sum(c == fr["gt_col"][r]))
    return tot


def learn_density_displacements(train_frames):
    disp = [DEFAULT_DISPLACEMENT] * 3
    for _ in range(N_ROUNDS):
        for k in range(3):
            rel = [fr for fr in train_frames if np.any(fr["moving"] & (fr["dens"] == k))]
            if not rel:
                continue
            scores = []
            for v in GRID:
                d = list(disp); d[k] = v
                scores.append(n_correct(rel, d))
            disp[k] = float(GRID[int(np.argmax(scores))])
    n_cells = [int(sum(np.sum(fr["moving"] & (fr["dens"] == k)) for fr in train_frames)) for k in range(3)]
    return disp, n_cells


def oracle_disp_for_frame(fr):
    disp = [DEFAULT_DISPLACEMENT] * 3
    for k in range(3):
        m = fr["moving"] & (fr["dens"] == k)
        if not np.any(m):
            continue
        sxy, sdir, gcol = fr["src_xy"][m], fr["dir"][m], fr["gt_col"][m]
        best_c, best_v = -1, DEFAULT_DISPLACEMENT
        for v in GRID:
            r, c = linear_sum_assignment(cdist(sxy + sdir * v, fr["tgt_xy"]))
            nc = int(np.sum(c == gcol[r]))
            if nc > best_c:
                best_c, best_v = nc, v
        disp[k] = float(best_v)
    return disp


def track(seq_data, disp_fn):
    links = []
    correct = 0
    for fr in seq_data["frames"]:
        d3 = disp_fn(fr)
        dr = rows_disp(fr, d3)
        rows, cols, cost = solve_frame(fr, dr)
        for r, c in zip(rows, cols):
            dens = DENSITIES[fr["dens"][r]]
            kind = fr["kind"][r]
            if kind == "cnn":
                method, angle_source = f"LAP_CNN_angle_{dens}_density", "cnn_prediction"
            elif kind == "fast_nopred":
                method, angle_source = "LAP_no_CNN_treated_slow", "none"
            else:
                method, angle_source = "LAP_originally_slow", "none"
            sx, sy = fr["src_xy"][r]
            tx, ty = fr["tgt_xy"][c]
            ok = bool(c == fr["gt_col"][r])
            correct += ok
            links.append({
                "frame_start": fr["frame_t"],
                "frame_end": fr["frame_tp"],
                "source_cell_id": int(fr["src_ids"][r]),
                "target_spot_id": int(fr["tgt_ids"][c]),
                "source_x": sx, "source_y": sy,
                "target_x": tx, "target_y": ty,
                "distance": float(np.hypot(tx - sx, ty - sy)),
                "predicted_distance": float(cost[r, c]),
                "method": method,
                "angle_source": angle_source,
                "density_category": dens,
                "displacement_used": float(dr[r]),
                "angle_deg_used": float(fr["angle"][r]),
                "predicted_angle_deg": fr["pang"][r],
                "ground_truth_angle_deg": fr["gang"][r],
                "correct": ok,
            })
    n = len(links)
    p = correct / n if n else 0.0
    rc = correct / seq_data["n_gt"] if seq_data["n_gt"] else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    return dict(precision=p, recall=rc, f1=f1, correct=correct, total=n), links


def angle_error_by_density(seq_data):
    out = {}
    for k, g in enumerate(DENSITIES):
        errs = []
        for fr in seq_data["frames"]:
            m = fr["moving"] & (fr["dens"] == k) & ~np.isnan(fr["gang"])
            if np.any(m):
                errs.extend(np.abs((fr["pang"][m] - fr["gang"][m] + 180) % 360 - 180))
        out[g] = float(np.median(errs)) if errs else np.nan
    return out


def density_accuracy(links):
    out = {}
    df = pd.DataFrame(links)
    if df.empty:
        return out
    for dens in DENSITIES:
        m = (df["angle_source"] == "cnn_prediction") & (df["density_category"] == dens)
        out[dens] = (df.loc[m, "correct"].mean() if m.any() else np.nan, int(m.sum()))
    m = df["angle_source"] == "none"
    out["static"] = (df.loc[m, "correct"].mean() if m.any() else np.nan, int(m.sum()))
    return out


def run_job(gap, arch, cell_line):
    folds = sequences(gap, arch, cell_line)
    seqs = [seq for _, seq in folds]
    log.info("=" * 80)
    log.info(f"GAP {gap} | {arch} | {cell_line} | sequences {seqs}")
    data = {}
    for fold_idx, seq in folds:
        d = load_sequence(gap, arch, cell_line, seq, fold_idx)
        if d is not None and d["frames"]:
            data[seq] = d

    rows = []
    for fold_idx, test_seq in folds:
        if test_seq not in data:
            log.warning(f"  {cell_line} {arch}: skipping test FLD_{test_seq} (no data)")
            continue
        train_seqs = [s for s in seqs if s != test_seq and s in data]
        if not train_seqs:
            log.warning(f"  {cell_line} {arch}: skipping test FLD_{test_seq} (no training data)")
            continue
        train_frames = [fr for s in train_seqs for fr in data[s]["frames"]]

        learned, n_cells = learn_density_displacements(train_frames)
        test = data[test_seq]
        res_base, links_base = track(test, lambda fr: [0.0, 0.0, 0.0])
        res_learn, links_learn = track(test, lambda fr: learned)
        res_orac, links_orac = track(test, oracle_disp_for_frame)

        out = output_dir(gap, arch, cell_line, test_seq, fold_idx)
        os.makedirs(out, exist_ok=True)
        links_path = os.path.join(out, "tracking_links.csv")
        backup_path = os.path.join(out, BACKUP_NAME)
        marker = os.path.join(out, ".tracking_links_written_by_cv_density")
        if os.path.exists(links_path) and not os.path.exists(backup_path) and not os.path.exists(marker):
            shutil.copy2(links_path, backup_path)
            log.info(f"  backed up original -> {backup_path}")
        pd.DataFrame(links_learn, columns=LINK_COLUMNS + ["correct"])[LINK_COLUMNS].to_csv(links_path, index=False)
        open(marker, "w").close()
        if SAVE_BASELINE:
            pd.DataFrame(links_base, columns=LINK_COLUMNS + ["correct"])[LINK_COLUMNS].to_csv(
                os.path.join(out, f"lap_assignments_FLD_{test_seq}.csv"), index=False)
        if SAVE_ORACLE:
            pd.DataFrame(links_orac, columns=LINK_COLUMNS + ["correct"])[LINK_COLUMNS].to_csv(
                os.path.join(out, "tracking_links_oracle.csv"), index=False)

        ldf = pd.DataFrame(links_learn)
        n_dup = int(ldf.duplicated(["frame_start", "source_cell_id"]).sum()) if len(ldf) else 0
        n_uniq_gt = len(set(zip(ldf["frame_start"], ldf["frame_end"], ldf["source_cell_id"],
                                ldf["target_spot_id"]))) if len(ldf) else 0
        if n_dup:
            log.warning(f"  {cell_line} {arch} FLD_{test_seq}: {n_dup} source cells linked more than once "
                        f"({len(ldf)} links, {n_uniq_gt} unique)")
        acc = density_accuracy(links_learn)
        aerr = angle_error_by_density(test)
        small = [f"{g}(n={n})" for g, n in zip(DENSITIES, n_cells) if 0 < n < MIN_CELLS_WARN]
        log.info(f"  {cell_line} {arch} | train {'+'.join('FLD_%d' % s for s in train_seqs)} -> "
                 f"test FLD_{test_seq} | disp few/med/many = "
                 f"{learned[0]:.1f}/{learned[1]:.1f}/{learned[2]:.1f} px | "
                 f"F1 base={res_base['f1']:.4f} learned={res_learn['f1']:.4f} oracle={res_orac['f1']:.4f}"
                 + (f" | WARNING few training cells: {', '.join(small)}" if small else ""))

        rows.append(dict(
            gap=gap, architecture=arch, cell_line=cell_line, fold=fold_idx,
            test_seq=f"FLD_{test_seq}", train_seqs="+".join(f"FLD_{s}" for s in train_seqs),
            disp_few=learned[0], disp_medium=learned[1], disp_many=learned[2],
            n_train_few=n_cells[0], n_train_medium=n_cells[1], n_train_many=n_cells[2],
            precision_baseline=res_base["precision"], recall_baseline=res_base["recall"],
            f1_baseline=res_base["f1"],
            precision_learned=res_learn["precision"], recall_learned=res_learn["recall"],
            f1_learned=res_learn["f1"],
            precision_oracle=res_orac["precision"], recall_oracle=res_orac["recall"],
            f1_oracle=res_orac["f1"],
            gain_learned_vs_baseline=res_learn["f1"] - res_base["f1"],
            correct_learned=res_learn["correct"], total_links=res_learn["total"], n_gt=test["n_gt"],
            duplicate_source_links=n_dup,
            acc_few=acc.get("few", (np.nan, 0))[0], acc_medium=acc.get("medium", (np.nan, 0))[0],
            acc_many=acc.get("many", (np.nan, 0))[0], acc_static=acc.get("static", (np.nan, 0))[0],
            angle_err_few=aerr["few"], angle_err_medium=aerr["medium"], angle_err_many=aerr["many"],
        ))
    return rows


def _set_globals(results_dir, gap_folder, model_subdir, save_baseline, save_oracle):
    global RESULTS_DIR, GAP_FOLDER, MODEL_SUBDIR, SAVE_BASELINE, SAVE_ORACLE
    RESULTS_DIR, GAP_FOLDER, MODEL_SUBDIR = results_dir, gap_folder, model_subdir
    SAVE_BASELINE, SAVE_ORACLE = save_baseline, save_oracle


def run(cfg, overwrite=False):
    lcfg = cfg.get('linking', {})
    _set_globals(str(cfg['training']['results_dir']), cfg['gap_folder'], lcfg.get('input', 'model4'),
                 SAVE_BASELINE, SAVE_ORACLE)
    gaps, architectures, cell_lines = cfg['gaps'], cfg['training']['architectures'], cfg['cell_lines']
    workers = lcfg.get('workers', 1)

    start = datetime.now()
    log.info(f"ANGLE models | density-adaptive LAP, cross-validated | search {DISP_MIN}-{DISP_MAX}px "
             f"step {DISP_STEP} | results folder: {OUTPUT}")
    log.info(f"Cell lines: {cell_lines} | architectures: {architectures} | gaps: {gaps}")

    jobs = [(g, a, c) for g in gaps for a in architectures for c in cell_lines]
    if not overwrite:
        jobs = [(g, a, c) for g, a, c in jobs
                if not all(os.path.exists(os.path.join(output_dir(g, a, c, s, f), "tracking_links.csv"))
                           for f, s in sequences(g, a, c)) or not sequences(g, a, c)]
    all_rows = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_set_globals,
                                 initargs=(RESULTS_DIR, GAP_FOLDER, MODEL_SUBDIR,
                                           SAVE_BASELINE, SAVE_ORACLE)) as ex:
            futs = {ex.submit(run_job, *j): j for j in jobs}
            for f in as_completed(futs):
                try:
                    all_rows.extend(f.result())
                except Exception:
                    log.exception(f"Failed on {futs[f]}")
    else:
        for j in jobs:
            try:
                all_rows.extend(run_job(*j))
            except Exception:
                log.exception(f"Failed on {j}")

    if not all_rows:
        log.error("No results produced.")
        return

    res = pd.DataFrame(all_rows).sort_values(["gap", "cell_line", "architecture", "fold"])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)

    for gap, rg in res.groupby("gap"):
        os.makedirs(output_root(gap), exist_ok=True)
        per_fold = os.path.join(output_root(gap), f"cv_density_summary_per_fold_gap{gap}.csv")
        rg.to_csv(per_fold, index=False)

        mean = (rg.groupby(["cell_line", "architecture"])
                  [["f1_baseline", "f1_learned", "f1_oracle", "gain_learned_vs_baseline"]]
                  .agg(["mean", "std"]))
        mean.columns = [f"{a}_{b}" for a, b in mean.columns]
        mean["folds_below_baseline"] = (rg.assign(neg=rg.gain_learned_vs_baseline < 0)
                                          .groupby(["cell_line", "architecture"])["neg"].sum())
        mean_path = os.path.join(output_root(gap), f"cv_density_summary_mean_gap{gap}.csv")
        mean.reset_index().to_csv(mean_path, index=False)

        print("\n" + "=" * 120)
        print(f"PER-FOLD RESULTS  (gap {gap}, density-adaptive, displacement learned on training sequences)")
        print("=" * 120)
        print(rg[["cell_line", "architecture", "test_seq", "train_seqs", "disp_few", "disp_medium",
                  "disp_many", "f1_baseline", "f1_learned", "f1_oracle"]]
              .to_string(index=False, float_format="%.4f"))

        print("\n" + "=" * 120)
        print(f"MEAN OVER FOLDS  (gap {gap})")
        print("=" * 120)
        show = mean[["f1_baseline_mean", "f1_learned_mean", "f1_learned_std", "f1_oracle_mean",
                     "gain_learned_vs_baseline_mean", "folds_below_baseline"]].copy()
        show["gain_learned_vs_baseline_mean"] *= 100
        show = show.rename(columns={"gain_learned_vs_baseline_mean": "gain_x100"})
        print(show.to_string(float_format="%.4f"))

        print("\nLEARNED F1 (mean over folds): rows = cell line, columns = architecture")
        piv = rg.pivot_table(index="cell_line", columns="architecture", values="f1_learned", aggfunc="mean")
        piv["baseline"] = rg.groupby("cell_line")["f1_baseline"].mean()
        print(piv.to_string(float_format="%.4f"))

        print("\nMEDIAN ANGLE ERROR ON TEST SEQUENCES (deg, fast cells with a prediction; mean over folds)")
        print(rg.groupby(["cell_line", "architecture"])[["angle_err_few", "angle_err_medium", "angle_err_many"]]
              .mean().to_string(float_format="%.1f"))

        print(f"\nSaved: {per_fold}")
        print(f"Saved: {mean_path}")
        print(f"Tracking links: {output_root(gap)}/<architecture>/<cell_line>/<fold>/{MODEL_SUBDIR}/linking/density_based/tracking_links.csv")
        if SAVE_BASELINE:
            print(f"Plain LAP:      {output_root(gap)}/<architecture>/<cell_line>/<fold>/{MODEL_SUBDIR}/linking/density_based/lap_assignments_FLD_<n>.csv")
        if rg["duplicate_source_links"].sum():
            print(f"\nWARNING: {int(rg['duplicate_source_links'].sum())} duplicate source links in total - "
                  f"see column duplicate_source_links in the per-fold summary")
    print(f"\nRuntime: {datetime.now() - start}")
