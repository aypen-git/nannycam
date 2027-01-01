"""Tracker: persistent IDs, and a class that does not flicker.

The component exists because of one downstream fact: an adult whose class
flickers looks, to the isolation logic, like an adult who left. So the tests
that matter are about a single person surviving the detector changing its mind
about them - without letting two different people trade identities to get it.
"""

from __future__ import annotations

from nannycam.tracker import Tracker
from nannycam.types import Detection


def box(x, y, cls="adult", conf=0.9, size=40):
    return Detection(
        class_name=cls, confidence=conf, x1=x, y1=y, x2=x + size, y2=y + size
    )


class TestIdentity:
    def test_stationary_object_keeps_its_id(self):
        t = Tracker()
        first = t.update([box(10, 10)])[0]
        for _ in range(5):
            latest = t.update([box(10, 10)])[0]
        assert latest.track_id == first.track_id

    def test_moving_object_keeps_its_id(self):
        t = Tracker()
        first = t.update([box(0, 0)])[0]
        for step in range(1, 6):
            latest = t.update([box(step * 8, 0)])[0]
        assert latest.track_id == first.track_id

    def test_distinct_objects_get_distinct_ids(self):
        t = Tracker()
        out = t.update([box(0, 0), box(300, 300)])
        assert len({d.track_id for d in out}) == 2

    def test_a_jump_too_far_starts_a_new_track(self):
        t = Tracker()
        first = t.update([box(0, 0)])[0]
        second = t.update([box(500, 500)])[0]
        assert second.track_id != first.track_id

    def test_reset_clears_state(self):
        t = Tracker()
        first = t.update([box(10, 10)])[0]
        t.reset()
        assert t.update([box(10, 10)])[0].track_id == first.track_id  # ids restart


class TestDropoutTolerance:
    def test_brief_dropout_does_not_spawn_a_new_id(self):
        t = Tracker(max_age_frames=10)
        first = t.update([box(10, 10)])[0]
        for _ in range(3):
            t.update([])
        assert t.update([box(10, 10)])[0].track_id == first.track_id

    def test_a_track_does_not_outlive_the_person(self):
        """The safety asymmetry: a stale track holds the isolation timer reset,
        so an adult who leaves while occluded would suppress a real alert."""
        t = Tracker(max_age_frames=10)
        first = t.update([box(10, 10)])[0]
        for _ in range(12):
            t.update([])
        assert t.update([box(10, 10)])[0].track_id != first.track_id

    def test_default_age_is_short(self):
        """Two seconds at the 5 fps the pipeline runs at."""
        assert Tracker().max_age_frames == 10


class TestClassVoting:
    def test_single_flicker_is_absorbed(self):
        """The reason this component was changed.

        Per-class matching tore one person into a new track on every class
        flip; downstream, an adult who flickers is an adult who left.
        """
        t = Tracker()
        first = t.update([box(10, 10, "adult")])[0]
        for _ in range(4):
            t.update([box(10, 10, "adult")])
        flipped = t.update([box(10, 10, "child")])[0]
        assert flipped.track_id == first.track_id
        assert flipped.class_name == "adult"

    def test_majority_wins(self):
        t = Tracker()
        for _ in range(9):
            t.update([box(10, 10, "adult")])
        assert t.update([box(10, 10, "child")])[0].class_name == "adult"

    def test_vote_is_confidence_weighted(self):
        """Three hesitant observations should not outweigh one certain one."""
        t = Tracker()
        t.update([box(10, 10, "adult", conf=0.95)])
        for _ in range(3):
            latest = t.update([box(10, 10, "child", conf=0.20)])[0]
        assert latest.class_name == "adult"

    def test_a_genuine_change_of_mind_eventually_carries(self):
        t = Tracker()
        t.update([box(10, 10, "adult", conf=0.6)])
        for _ in range(10):
            latest = t.update([box(10, 10, "child", conf=0.9)])[0]
        assert latest.class_name == "child"

    def test_first_sighting_reports_what_was_seen(self):
        t = Tracker()
        assert t.update([box(10, 10, "child")])[0].class_name == "child"

    def test_a_new_track_after_expiry_votes_afresh(self):
        t = Tracker(max_age_frames=2)
        t.update([box(10, 10, "adult")])
        for _ in range(5):
            t.update([])
        assert t.update([box(10, 10, "child")])[0].class_name == "child"


class TestClassSwitchPenalty:
    def test_two_people_do_not_trade_identities(self):
        """What the original per-class scoping protected, kept as a soft cost."""
        t = Tracker()
        out = t.update([box(0, 0, "adult"), box(60, 0, "child")])
        adult_id = next(d.track_id for d in out if d.class_name == "adult")
        child_id = next(d.track_id for d in out if d.class_name == "child")

        for step in range(1, 4):
            out = t.update([box(step * 4, 0, "adult"), box(60 - step * 4, 0, "child")])
        assert next(d.track_id for d in out if d.class_name == "adult") == adult_id
        assert next(d.track_id for d in out if d.class_name == "child") == child_id

    def test_penalty_never_vetoes_a_match_geometry_supports(self):
        """Gating is on raw IoU; the penalty only chooses between candidates."""
        t = Tracker(class_switch_penalty=0.9)
        first = t.update([box(10, 10, "adult")])[0]
        assert t.update([box(10, 10, "child")])[0].track_id == first.track_id

    def test_zero_penalty_is_pure_geometry(self):
        t = Tracker(class_switch_penalty=0.0)
        first = t.update([box(10, 10, "adult")])[0]
        assert t.update([box(10, 10, "child")])[0].track_id == first.track_id


class TestInterfaceIsUnchanged:
    """pipeline.py calls update(detections) -> list[Detection]; that must hold."""

    def test_empty_input_is_empty_output(self):
        assert Tracker().update([]) == []

    def test_every_detection_comes_back(self):
        out = Tracker().update([box(0, 0), box(200, 200), box(400, 400)])
        assert len(out) == 3
        assert all(d.track_id is not None for d in out)

    def test_order_and_geometry_are_preserved(self):
        dets = [box(0, 0), box(200, 200)]
        out = Tracker().update(dets)
        assert [(d.x1, d.y1) for d in out] == [(d.x1, d.y1) for d in dets]

    def test_confidence_is_untouched(self):
        out = Tracker().update([box(0, 0, conf=0.42)])
        assert out[0].confidence == 0.42
