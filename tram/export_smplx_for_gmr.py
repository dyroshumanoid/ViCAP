"""Convert our world-frame SMPL output into a GMR-compatible SMPL-X npz.

GMR's load_smplx_file expects AMASS SMPL-X "stageii" keys:
  root_orient (T,3), pose_body (T,63), trans (T,3), betas, gender, mocap_frame_rate
GMR's standard path (get_smplx_data_offline_fast, used by smplx_to_robot.py) assumes
a Z-up world (AMASS convention); our world is gravity Y-up, so we apply the same
Y-up -> Z-up rotation GMR uses for GVHMR. SMPL body_pose (23 joints) -> SMPL-X
pose_body (21 joints) by dropping the two hand joints. Body kinematic tree is shared
so this is the standard pragmatic SMPL->SMPL-X conversion for body retargeting.
"""
import argparse

import numpy as np
import torch

from lib.models.smpl import SMPL
from lib.utils.rotation_conversions import matrix_to_axis_angle, axis_angle_to_matrix


# Y-up -> Z-up (same matrix GMR applies to GVHMR data)
R_CORR = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="gns")
    ap.add_argument("--src", default=None, help="world-SMPL npz from export_smpl_world.py")
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    seq_folder = f"results/{args.seq}"
    src_path = args.src or f"{seq_folder}/smpl_world_track_0.npz"
    src = np.load(src_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    go_world = torch.as_tensor(src["pose_rotmat"][:, 0], dtype=torch.float32, device=device)  # (T,3,3) world global orient
    body_aa = torch.as_tensor(src["body_pose"], dtype=torch.float32, device=device)            # (T,69)
    trans_world = torch.as_tensor(src["trans"], dtype=torch.float32, device=device)            # (T,3)
    betas = torch.as_tensor(src["betas"], dtype=torch.float32, device=device).view(1, -1)      # (1,10)
    frame = np.asarray(src["frame"]).astype(np.int64)
    T = go_world.shape[0]

    smpl = SMPL().to(device)
    body_rotmat = axis_angle_to_matrix(body_aa.reshape(-1, 3)).reshape(T, 23, 3, 3)

    # World mesh (Y-up) -> pelvis rest J0 and global feet height for grounding.
    with torch.no_grad():
        out = smpl(betas=betas.repeat(T, 1), body_pose=body_rotmat,
                   global_orient=go_world.unsqueeze(1), transl=trans_world,
                   pose2rot=False, default_smpl=True)
        feet_min_y = out.vertices[:, :, 1].min().item()

        rest = smpl(betas=betas,
                    body_pose=torch.zeros(1, 23, 3, 3, device=device),
                    global_orient=torch.eye(3, device=device).reshape(1, 1, 3, 3),
                    transl=torch.zeros(1, 3, device=device),
                    pose2rot=False, default_smpl=True)
        J0 = rest.joints[:, 0].squeeze(0).cpu().numpy().astype(np.float64)   # (3,) SMPL pelvis rest

    # Ground-align in Y-up: feet to y=0.
    trans_g = trans_world.cpu().numpy().astype(np.float64)
    trans_g[:, 1] -= feet_min_y

    # Apply Y-up -> Z-up. Global rotation about world origin with SMPL pelvis pivot.
    go_world_np = go_world.cpu().numpy().astype(np.float64)
    go_zup = np.einsum("ij,njk->nik", R_CORR, go_world_np)                    # (T,3,3)
    trans_zup = (R_CORR @ (trans_g + J0).T).T - J0                           # (T,3)

    root_orient = matrix_to_axis_angle(torch.as_tensor(go_zup)).numpy().astype(np.float32)  # (T,3)
    pose_body = body_aa[:, :63].cpu().numpy().astype(np.float32)              # (T,63) joints 1..21
    trans_out = trans_zup.astype(np.float32)

    out_path = f"{seq_folder}/{args.seq}_gmr_smplx.npz"
    np.savez(
        out_path,
        gender="neutral",
        betas=betas.squeeze(0).cpu().numpy().astype(np.float32),             # (10,)
        root_orient=root_orient,                                             # (T,3) aa, Z-up
        pose_body=pose_body,                                                 # (T,63) aa
        trans=trans_out,                                                     # (T,3) Z-up, feet at z~0
        mocap_frame_rate=np.array(args.fps, dtype=np.float64),
        frame=frame,
    )

    print(f"wrote {out_path}  (T={T})")
    print(f"  pose_body dim   : {pose_body.shape[1]} (SMPL-X body, 21 joints)")
    print(f"  feet_min_y (Y-up): {feet_min_y:.3f}  -> grounded")
    print(f"  trans z range   : [{trans_out[:,2].min():.3f}, {trans_out[:,2].max():.3f}]  (up axis = Z)")
    print(f"  trans x range   : [{trans_out[:,0].min():.3f}, {trans_out[:,0].max():.3f}]")
    print(f"  trans y range   : [{trans_out[:,1].min():.3f}, {trans_out[:,1].max():.3f}]")


if __name__ == "__main__":
    main()
