"""Phase 4 (scientist): the PICK grasp stance grounded into PICK command rows (slots 22:27) matches where the PICK
teacher actually stands and faces when its hand reaches the item. GPU test (needs the lease env vars)."""
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_pick_stance_matches_teacher_grasp_pose():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from distill_general import GeneralAdapter
    from gameborn.general_env import NI
    n = 16
    env = GeneralAdapter(n, history=4, seed=3, split="heldout", modes="PICK_AND_PLACE", sched=False, sword_in_hand=0.0,
                         pick_timeout=58.0, pick_phase="GRASP_ONLY", episode_s=70.0)
    e = env.genv
    t = env.make_teacher()
    o = env.reset()
    t.reset(torch.ones(n, dtype=torch.bool, device=e.dev))
    ar = torch.arange(n, device=e.dev)
    item = e.c["e0"].clamp(0, NI - 1)
    hand = e.c["hand"].long()
    v = o[:, -1, 198:230]
    assert (v[:, 25:27].norm(dim=1) > 0.99).all(), "PICK rows must carry cos/sin of the grasp heading"
    got = torch.zeros(n, dtype=torch.bool, device=e.dev)
    err_xy = torch.zeros(n, device=e.dev)
    err_yaw = torch.zeros(n, device=e.dev)
    with torch.no_grad():
        for _ in range(1500):
            v = e.encode_current()
            o, done, to, info = env.step(t.act(env).float())
            g = e.site[:, e.grasp_site][ar, hand]
            near = ((g - e.item_pos_i()[ar, item]).norm(dim=1) < 0.03) & ~got & ~done
            if near.any():
                err_xy = torch.where(near, v[:, 22:24].norm(dim=1), err_xy)
                err_yaw = torch.where(near, torch.atan2(v[:, 26], v[:, 25]).abs(), err_yaw)
                got |= near
    assert int(got.sum()) >= 4, f"teacher reached only {int(got.sum())}/{n} items"
    # when the hand is at the item, the robot stands on the grounded stance point, facing the grounded heading
    assert float(err_xy[got].median()) < 0.12, err_xy[got].tolist()
    assert float(err_yaw[got].median()) < 0.35, err_yaw[got].tolist()
