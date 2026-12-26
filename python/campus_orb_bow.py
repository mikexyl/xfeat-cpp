#!/usr/bin/env python3
"""Campus ORB + DBoW2 in the same causal replay as the response communication curves."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

import eval_frame_choices as fc
from eval_frame_choices import comm, ev, score
import replay_frame_choices as verifier

ROOT = Path("output/orb_bow_campus")
OUT = ROOT
IMAGES = Path("/data/campus_kf_all")
ROBOTS = comm.SLAM_ROBOT_ORDER
LABEL = "ORB + BoW"
NSS_FLOOR = 0.05
ALPHA_YAML, ALPHA_LAUNCH = 0.70, 0.50


def prepare():
    if OUT != ROOT:
        raise SystemExit("The two vocabularies share one manifest. Run prepare without --mit.")
    OUT.mkdir(exist_ok=True, parents=True)
    poses = ev.Poses(IMAGES)
    with (OUT/"manifest.txt").open("w") as dest:
        for name in sorted(ROBOTS):
            files = sorted((IMAGES/(name+"_images")/"camera_left_image_raw").glob("*.jpg"))
            origin = ev.stamp_ns(str(files[0]))
            stamps = [int(f.stem) for f in files]
            keep = [s for s in stamps if abs(poses.nearest(name,s*1e-9)[0]-s*1e-9) <= 0.06]
            for n in fc.LENGTHS:
                selected = keep[n-1::n]
                assert len(selected) == comm.query_counts(fc.SWEEP/f"pr_nseq_{n}.log")[name]
                for t in selected:
                    print(n, ROBOTS.index(name), t, t-origin, files[0].parent/f"{t}.jpg", file=dest)
    for n in fc.LENGTHS:
        # Cross-check the last image convention against the stored MixVPR candidates.
        frames = {(ROBOTS[int(b)],int(c)) for a,b,c,d,e in
                  (line.split() for line in (OUT/"manifest.txt").read_text().splitlines()) if int(a)==n}
        mix = {(r[k+"_dataset"],ev.stamp_ns(r[k+"_image"])) for r in ev.read_detections(fc.SWEEP,n)
               if r["method"]=="MixVPR" and r["evaluation_mode"]=="last-frame" for k in ("first","second")}
        assert mix and not mix-frames, (n,len(mix-frames))
        print(n, len(frames), "group endpoints,",len(mix),"confirmed in MixVPR detections")


def key(r):
    a, b = sorted((ROBOTS[int(r[k+"_robot"])], int(r[k+"_ns"])) for k in ("later", "earlier"))
    return b+a  # Same canonical order used by the original verification cache.


def matches():
    return score.read_csv(OUT/"retrieval.csv")


def load_orb_cache(needed, extra=False):
    sources = [fc.REPLAY/"verified_salad.csv", fc.OUT/"verified.csv"]
    if OUT != ROOT and (ROOT/"verified.csv").exists():
        sources.append(ROOT/"verified.csv")
    if extra:
        sources.append(OUT/"verified.csv")
    cache = {}
    for source in sources:
        with source.open() as f:
            for row in csv.DictReader(f):
                k = fc.replay_key(row)
                if k in needed and row["pnp_direction"] != "missing":
                    assert k not in cache
                    cache[k] = row
    return cache


def pairs():
    needed = {key(r) for r in matches()}
    cached = load_orb_cache(needed)
    new = sorted(needed - cached.keys())
    with (OUT/"pairs.csv").open("w", newline="") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow("pair_id query_robot query_stamp_ns match_robot match_stamp_ns".split())
        writer.writerows(((1000000 if OUT==ROOT else 2000000)+i,*k) for i,k in enumerate(new))
    print(len(needed),"unique frame pairs,",len(cached),"cached,",len(new),"new")


def verify():
    verifier.BATCH = OUT/"batches"
    verifier.BATCH.mkdir(exist_ok=True)
    header, *lines = (OUT/"pairs.csv").read_text().splitlines(keepends=True)
    output = []
    for i in range(0,len(lines),verifier.SIZE):
        part = verifier.replay(header,lines[i:i+verifier.SIZE],str(i//verifier.SIZE),True)
        output.extend(part[1 if output else 0:])
    assert len(output)==1+len(lines)
    (OUT/"verified.csv").write_text("".join(output))


def baseline_rotation(poses):
    """Re-use the fixed baseline calibration, excluding ORB from the fit."""
    ops = {score.key(r): float(r["threshold"]) for r in score.read_csv(fc.SCORES/"operating_points.csv")
           if int(r["n_seq"]) in (0,15)}
    recordings = ev.load_verification(fc.REPLAY/"verified_salad.csv", fc.REPLAY/"pairs_salad.csv")
    alignment = score.candidates(fc.SWEEP, recordings, ops, poses)[2]
    np.savetxt(OUT/"body_from_gt.txt",alignment)
    return alignment


def curve(n, rows, mode, desc_bytes):
    # Evaluate every distinct threshold, counting a GT query only once regardless of
    # the number of matching frames. The first point sends descriptors alone.
    loops = ev.gt_loops(fc.SWEEP, n)
    assert len(loops) == 1406
    if mode == "nss":
        rows = [r for r in rows if float(r["prev_score"])>=NSS_FLOOR]
    scored = sorted([(float(r["bow_score"])/(float(r["prev_score"]) if mode=="nss" else 1),i,r)
                     for i,r in enumerate(rows)], reverse=True)
    values = np.array([s for s,_,_ in scored])
    extra = [ALPHA_LAUNCH, ALPHA_YAML] if mode=="nss" else [1.]
    cuts = np.unique(np.r_[values,extra,0.])[::-1]
    counts = np.searchsorted(-values,-cuts,side="right")
    stages = {}
    for name in ("nearby","accepted","inlier"):
        totals = np.cumsum([0]+[r[name] for _,_,r in scored])
        stages[name] = totals[counts]
        if name != "accepted":
            credit = fc.credit(loops, ((key(r),s) for s,_,r in scored if r[name]))
            stages[name+"_credit"] = np.searchsorted(np.sort(-credit),-cuts,side="right")
    # Same mean verification payload as JIST last-frame as used by SALAD.
    cost = comm.PAYLOADS["JIST"][1]
    result = []
    for i,t in enumerate(cuts):
        before = int(stages["nearby_credit"][i])
        after = int(stages["inlier_credit"][i])
        result.append(dict(n_seq=n,variant=LABEL,mode=mode,threshold=float(t),
                           query_mb=desc_bytes/1e6,verification_mb=round(counts[i]*cost/1e6,7),
                           total_mb=round((desc_bytes+counts[i]*cost)/1e6,7),
                           gt_loops=len(loops),candidates=int(counts[i]),
                           true_candidates=int(stages["nearby"][i]),
                           pnp_accepted=int(stages["accepted"][i]),inlier_transforms=int(stages["inlier"][i]),
                           recall_tolerance_s=fc.TAU,rotation_threshold_deg=fc.ANGLE,
                           unverified_credited=before,unverified_recall=fc.pct(before,len(loops)),
                           credited_loops=after,pnp_inlier_recall=fc.pct(after,len(loops))))
    return result


def evaluate(code_logs):
    poses = ev.Poses(IMAGES)
    alignment = baseline_rotation(poses)
    rows = matches()
    needed = {key(r) for r in rows}
    cache = load_orb_cache(needed,True)
    assert len({v["pair_id"] for v in cache.values()})==len(cache) and cache.keys()==needed
    assert all(float(v["query_offset_s"])==float(v["match_offset_s"])==0 for v in cache.values())
    inliers = fc.inlier_pairs(cache,needed,alignment,poses,code_logs)
    queries = score.read_csv(OUT/"queries.csv")
    caps = {int(r["n_seq"]):float(r["total_mb"]) for r in
            score.read_csv(fc.SCORES/"inlier_operating_points_1s.csv") if r["variant"]=="Ours"}
    result, points = [], []
    for r in rows:
        k = key(r)
        q,tq,m,tm = k
        r["pair_id"] = cache[k]["pair_id"]
        r["accepted"] = int(cache[k]["verified"]=="1")
        r["inlier"] = int(k in inliers)
        r["nearby"] = int(score.within_gt_limits(poses.nearest(q,tq*1e-9),poses.nearest(m,tm*1e-9)))
        assert r["inlier"]<=r["accepted"]
    ev.write_csv(OUT/"candidates.csv",rows)
    ev.write_csv(OUT/"all_verified.csv",[cache[k] for k in sorted(cache)])
    for n in fc.LENGTHS:
        qry = [q for q in queries if int(q["n_seq"])==n]
        subset = [r for r in rows if int(r["n_seq"])==n]
        assert len({key(r) for r in subset})==len(subset)
        assert len({(r["later_robot"],r["later_ns"],r["earlier_robot"]) for r in subset})==len(subset)
        desc = sum((8+8*int(q["words"]))*int(q["robot"]) for q in qry)
        raw = curve(n,subset,"raw",desc)
        nss = curve(n,subset,"nss",desc)
        yaml, = [r for r in nss if r["threshold"]==ALPHA_YAML]
        launch, = [r for r in nss if r["threshold"]==ALPHA_LAUNCH]
        budget = [r for r in raw if r["total_mb"]<=caps[n]][-1]
        result.extend(raw+nss)
        for label,r in (("raw_at_ours_cap",budget),("raw_all",raw[-1]),
                        ("nss_yaml",yaml),("nss_launch",launch),("nss_all",nss[-1])):
            points.append(dict(point=label,ours_cap_mb=caps[n],**r))
            print(n,label,r["threshold"],r["candidates"],r["total_mb"],
                  r["unverified_recall"],r["pnp_inlier_recall"],r["credited_loops"])
    ev.write_csv(OUT/"curves.csv",result)
    ev.write_csv(OUT/"points.csv",points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","pairs","verify","score"))
    parser.add_argument("--code-logs",type=Path,
                        default=Path.home()/"workspaces/kimera_noetic_ws/src/code-logs")
    parser.add_argument("--mit",action="store_true",help="Use the Kimera-Multi MIT vocabulary run")
    args = parser.parse_args()
    if args.mit:
        OUT = ROOT/"mit"
    if args.stage=="score":
        evaluate(args.code_logs)
    else:
        {"prepare":prepare,"pairs":pairs,"verify":verify}[args.stage]()
