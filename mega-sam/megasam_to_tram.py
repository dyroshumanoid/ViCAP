"""Bridge mega-sam camera output into TRAM's camera.npy.

Overwrites world_cam_R/T (and pred_cam_R/T) with mega-sam's metric camera-to-world
trajectory, and replaces img_focal with mega-sam's (more accurate, UniDepth-based)
focal rescaled to the original frame resolution. The gravity rotation R_wc is
recovered from TRAM's existing camera.npy, so SPEC does not need to be re-run.
TRAM source code is untouched; only camera.npy is replaced.
"""
import argparse
import os
import shutil

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="gns",
                    help="scene/seq name; paths derived from it unless overridden")
    ap.add_argument("--megasam_npz", default=None,
                    help="default: /home/dyros/mega-sam/outputs_cvd/<seq>_sgd_cvd_hr.npz")
    ap.add_argument("--tram_camera", default=None,
                    help="default: /home/dyros/tram/results/<seq>/camera.npy")
    args = ap.parse_args()

    args.megasam_npz = args.megasam_npz or f"/home/dyros/mega-sam/outputs_cvd/{args.seq}_sgd_cvd_hr.npz"
    args.tram_camera = args.tram_camera or f"/home/dyros/tram/results/{args.seq}/camera.npy"

    d = np.load(args.megasam_npz)
    c2w = d["cam_c2w"].astype(np.float64)   # (N,4,4) camera->world
    K = d["intrinsic"].astype(np.float64)   # at mega-sam (cropped) resolution

    cam = np.load(args.tram_camera, allow_pickle=True).item()
    pr = np.asarray(cam["pred_cam_R"], dtype=np.float64)
    wr = np.asarray(cam["world_cam_R"], dtype=np.float64)

    N, M = c2w.shape[0], pr.shape[0]
    assert N == M, f"frame count mismatch: mega-sam {N} vs TRAM {M}"

    # Gravity rotation (constant across frames in TRAM); recover from frame 0.
    R_wc = wr[0] @ pr[0].T

    # Re-base mega-sam c2w so frame 0 = identity (world := first camera frame).
    c2w_rb = np.einsum("ij,njk->nik", np.linalg.inv(c2w[0]), c2w)
    R = c2w_rb[:, :3, :3]
    T = c2w_rb[:, :3, 3]

    # Apply gravity rotation -> y-up world (same convention as TRAM visualize).
    world_R = np.einsum("ij,njk->nik", R_wc, R)
    world_T = np.einsum("ij,nj->ni", R_wc, T)

    # Original frame size from TRAM img_center (= [W/2, H/2] at original res).
    cx_o, cy_o = np.asarray(cam["img_center"], dtype=np.float64)
    W_orig = 2.0 * cx_o
    # mega-sam principal point encodes the pre-crop scaled half-width, so this
    # recovers the focal at the original resolution exactly.
    img_focal = K[0, 0] * (W_orig / (2.0 * K[0, 2]))

    # Backup original TRAM camera.npy once.
    bak = args.tram_camera.replace(".npy", "_tram_orig.npy")
    if not os.path.exists(bak):
        shutil.copy(args.tram_camera, bak)
        print(f"backed up original -> {bak}")

    cam["pred_cam_R"] = R.astype(np.float32)
    cam["pred_cam_T"] = T.astype(np.float32)
    cam["world_cam_R"] = world_R.astype(np.float32)
    cam["world_cam_T"] = world_T.astype(np.float32)
    cam["img_focal"] = np.float64(img_focal)
    # img_center, spec_focal left unchanged.

    np.save(args.tram_camera, cam)

    print(f"wrote {args.tram_camera}")
    print(f"  frames            : {N}")
    print(f"  R_wc det          : {np.linalg.det(R_wc):.4f}")
    print(f"  img_focal (orig)  : {img_focal:.2f}")
    print(f"  world_T x/y/z range:")
    for i, ax in enumerate("xyz"):
        print(f"    {ax}: [{world_T[:, i].min():.3f}, {world_T[:, i].max():.3f}]")


if __name__ == "__main__":
    main()
