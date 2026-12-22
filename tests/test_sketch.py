

def test_press_holds_wait_at_the_waypoint_beside_the_button():
    import torch
    from gameborn.routes import press_holds
    from gameborn.sketch import K
    wps = torch.tensor([[[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0], [3.0, 0, 0]]])
    kind = torch.tensor([[K["press"], K["press"], K["land"]]])
    pos = torch.tensor([[[1.0, 0.4, 0.8], [1.5, 0.4, 0.8], [2.0, 0.0, 0.0]]])
    wp = torch.tensor([[2, 2, 2]])
    hold = press_holds(kind, pos, wp, wps)
    assert hold.tolist() == [[1, 2, -1]]  # beside waypoint 1; a tie (mid-air) holds at the later one; not a press


def test_token_pending_at_episode_end_counts_as_missed():
    import torch
    from gameborn.sketch import K, L, SketchTracker, pack
    toks = [[(L["right_hand"], K["press"], torch.tensor([1.0, 0.4, 0.8]), 1)]]
    sk = SketchTracker(*pack(toks, "cpu"), 1)
    tile, wi = torch.tensor([0]), torch.tensor([0])
    palm = torch.tensor([[[5.0, 5.0, 0.0], [5.0, 5.0, 0.0]]])
    no = torch.zeros(1, 2, dtype=torch.bool)
    sk.update(tile, wi, torch.zeros(1, 2), torch.zeros(1), torch.ones(1, 2, dtype=torch.bool), torch.zeros(1),
              palm=palm, grabbed=no, released=no, anchor=palm, body=torch.zeros(1, 3))
    sk.reset(torch.tensor([0]))  # the episode ended held at the button
    assert sk.pop_stats() == {"press": 0.0}


def _hand_tick(sk, palm, body, opened=None):
    import torch
    no = torch.zeros(1, 2, dtype=torch.bool)
    return sk.update(torch.tensor([0]), torch.tensor([0]), torch.zeros(1, 2), torch.zeros(1), torch.ones(1, 2, dtype=torch.bool),
                     torch.zeros(1), palm=palm, grabbed=no, released=no, anchor=palm, body=body, opened=opened)


def test_place_needs_the_hand_to_open():
    """An arm hanging near the edge is within the place radius on the bottom rungs; only letting go places."""
    import torch
    from gameborn.sketch import K, L, SketchTracker, pack
    sk = SketchTracker(*pack([[(L["right_hand"], K["place"], torch.tensor([0.5, 0.0, 0.0]), 1)]], "cpu"), 1)
    sk.place_r = 0.75
    palm = torch.tensor([[[5.0, 5.0, 5.0], [0.3, 0.0, 0.3]]])
    shut = torch.zeros(1, 2, dtype=torch.bool)
    _hand_tick(sk, palm, torch.zeros(1, 3), opened=shut)
    assert not bool(sk.placing[0])
    _hand_tick(sk, palm, torch.zeros(1, 3), opened=torch.tensor([[False, True]]))
    assert bool(sk.placing[0])


def test_strike_is_a_swing_not_a_walk_into_the_block():
    import torch
    from gameborn.sketch import K, L, SketchTracker, pack
    toks = [[(L["right_hand"], K["strike"], torch.tensor([1.0, 0.0, 1.0]), 1)]]
    # the body carries a still arm at 2 m/s into the block: no strike
    sk = SketchTracker(*pack(toks, "cpu"), 1)
    sk.strike_r, sk.strike_speed = 0.35, 1.0
    for k in range(3):
        x = 0.6 + 0.04 * k
        _hand_tick(sk, torch.tensor([[[9.0, 9.0, 9.0], [x, 0.0, 1.0]]]), torch.tensor([[x - 0.4, 0.0, 0.8]]))
    assert sk.pop_stats().get("strike", 0.0) == 0.0 and int(sk.ti[0]) == 0
    # the body still, the hand swung 40 cm at 2 m/s, ending in reach: a strike
    sk = SketchTracker(*pack(toks, "cpu"), 1)
    sk.strike_r, sk.strike_speed = 0.35, 1.0
    for k in range(14):  # the swing window needs SWING_TICKS of history
        _hand_tick(sk, torch.tensor([[[9.0, 9.0, 9.0], [0.2 + 0.04 * k, 0.0, 1.0]]]), torch.tensor([[0.2, 0.0, 0.8]]))
    assert int(sk.ti[0]) == 1


def test_a_wrist_flick_is_not_a_strike():
    """Fast but short: the palm moves 8 cm at 2 m/s right at the block. Real swings move the hand much further."""
    import torch
    from gameborn.sketch import K, L, SketchTracker, pack
    sk = SketchTracker(*pack([[(L["right_hand"], K["strike"], torch.tensor([1.0, 0.0, 1.0]), 1)]], "cpu"), 1)
    sk.strike_r, sk.strike_speed = 0.35, 1.0
    for k in range(14):
        x = 0.72 + 0.04 * max(0, k - 11)  # still, then a flick over the last ticks
        _hand_tick(sk, torch.tensor([[[9.0, 9.0, 9.0], [x, 0.0, 1.0]]]), torch.tensor([[0.2, 0.0, 0.8]]))
    assert int(sk.ti[0]) == 0
