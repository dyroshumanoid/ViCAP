"""Export TRAM SMPL tracks into world-frame SMPL params (AMASS-style).

Combines per-frame camera-frame SMPL (results/<seq>/hps/hps_track_*.npy) with the
world camera extrinsics in results/<seq>/camera.npy (here: mega-sam c2w, gravity
aligned). Body pose (local joint rotations) is unchanged; only the root orientation
and root translation are moved into the world frame, with the SMPL pelvis pivot
(J0 of the shaped rest pose) handled exactly.

Output per track: results/<seq>/smpl_world_track_<k>.npz with
  poses        (N,72) float32  axis-angle [global_orient(3), body_pose(69)], WORLD
  trans        (N,3)  float32  root translation, WORLD (gravity y-up)
  betas        (10,)  float32  (mean shape over the track)
  global_orient(N,3),  body_pose (N,69)  axis-angle (same content as poses, split)
  pose_rotmat  (N,24,3,3)      joint0=world global orient, 1..23 local body pose
  joints_world (N,24,3)        absolute world 3D joint positions
  frame        (N,)            video frame index
  gender 'neutral', fps 30
"""
import argparse
import os
from glob import glob

import numpy as np
import torch

from lib.models.smpl import SMPL
from lib.utils.rotation_conversions import matrix_to_axis_angle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="gns")
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    seq_folder = f"results/{args.seq}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    smpl = SMPL().to(device)

    cam = np.load(f"{seq_folder}/camera.npy", allow_pickle=True).item()
    world_cam_R = torch.tensor(np.asarray(cam["world_cam_R"]), dtype=torch.float32, device=device)
    world_cam_T = torch.tensor(np.asarray(cam["world_cam_T"]), dtype=torch.float32, device=device)

    hps_files = sorted(glob(f"{seq_folder}/hps/hps_track_*.npy"))
    print(f"tracks: {len(hps_files)}")

    for k, hf in enumerate(hps_files):
        smpl_p = np.load(hf, allow_pickle=True).item()
        pred_rotmat = torch.as_tensor(np.asarray(smpl_p["pred_rotmat"]), dtype=torch.float32, device=device)  # (N,24,3,3)
        pred_shape = torch.as_tensor(np.asarray(smpl_p["pred_shape"]), dtype=torch.float32, device=device)    # (N,10)
        pred_trans = torch.as_tensor(np.asarray(smpl_p["pred_trans"]), dtype=torch.float32, device=device).reshape(-1, 3)  # (N,3)
        frame = np.asarray(smpl_p["frame"]).astype(np.int64).reshape(-1)
        N = pred_rotmat.shape[0]

        # Mean shape (matches visualize_tram), constant over the track.
        betas = pred_shape.mean(0, keepdim=True)            # (1,10)
        betas_N = betas.repeat(N, 1)

        # Per-frame world extrinsics for this track's frames.
        Rw = world_cam_R[frame]                              # (N,3,3) camera->world
        Tw = world_cam_T[frame]                              # (N,3)

        go_cam = pred_rotmat[:, 0]                           # (N,3,3) global orient (camera)
        body_rotmat = pred_rotmat[:, 1:]                     # (N,23,3,3) local body pose
        go_world = torch.einsum("nij,njk->nik", Rw, go_cam)  # (N,3,3) global orient (world)

        # Pelvis (J0) of the shaped rest pose: pivot of SMPL global_orient.
        with torch.no_grad():
            rest = smpl(betas=betas,
                        body_pose=torch.zeros(1, 23, 3, 3, device=device),
                        global_orient=torch.eye(3, device=device).reshape(1, 1, 3, 3),
                        transl=torch.zeros(1, 3, device=device),
                        pose2rot=False, default_smpl=True)
            J0 = rest.joints[:, 0]                            # (1,3)

        # transl_world = Rw @ (pred_trans + J0) + Tw - J0
        transl_world = torch.einsum("nij,nj->ni", Rw, pred_trans + J0) + Tw - J0  # (N,3)

        # Forward in world frame -> verts + joints (absolute world coords).
        with torch.no_grad():
            out_w = smpl(betas=betas_N,
                         body_pose=body_rotmat,
                         global_orient=go_world.unsqueeze(1),
                         transl=transl_world,
                         pose2rot=False, default_smpl=True)
            v_world = out_w.vertices
            joints_world = out_w.joints[:, :24]

            # Reference (visualize_tram path) for verification.
            out_c = smpl(betas=betas_N,
                         body_pose=body_rotmat,
                         global_orient=go_cam.unsqueeze(1),
                         transl=pred_trans,
                         pose2rot=False, default_smpl=True)
            v_world_ref = torch.einsum("nij,nvj->nvi", Rw, out_c.vertices) + Tw[:, None]
            max_diff = (v_world - v_world_ref).abs().max().item()

        # Axis-angle outputs.
        go_world_aa = matrix_to_axis_angle(go_world)                    # (N,3)
        body_aa = matrix_to_axis_angle(body_rotmat.reshape(-1, 3, 3)).reshape(N, 69)  # (N,69)
        poses = torch.cat([go_world_aa, body_aa], dim=1)               # (N,72)
        pose_rotmat = torch.cat([go_world.unsqueeze(1), body_rotmat], dim=1)  # (N,24,3,3)

        out_path = f"{seq_folder}/smpl_world_track_{k}.npz"
        np.savez(
            out_path,
            poses=poses.cpu().numpy().astype(np.float32),
            trans=transl_world.cpu().numpy().astype(np.float32),
            betas=betas.squeeze(0).cpu().numpy().astype(np.float32),
            global_orient=go_world_aa.cpu().numpy().astype(np.float32),
            body_pose=body_aa.cpu().numpy().astype(np.float32),
            pose_rotmat=pose_rotmat.cpu().numpy().astype(np.float32),
            joints_world=joints_world.cpu().numpy().astype(np.float32),
            frame=frame,
            gender="neutral",
            fps=np.float32(args.fps),
            mocap_framerate=np.float32(args.fps),
        )

        gj = joints_world.cpu().numpy()
        print(f"[track {k}] wrote {out_path}  N={N}  verify max|v_world - ref|={max_diff:.2e}")
        print(f"   world joints range  x[{gj[...,0].min():.2f},{gj[...,0].max():.2f}]  "
              f"y[{gj[...,1].min():.2f},{gj[...,1].max():.2f}]  z[{gj[...,2].min():.2f},{gj[...,2].max():.2f}]")
        print(f"   pelvis(world) frame0={gj[0,0]}  feet_min_y={gj[...,1].min():.3f}  "
              f"(subtract this y to put feet on ground plane)")


if __name__ == "__main__":
    main()
