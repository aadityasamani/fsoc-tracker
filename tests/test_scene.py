import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.scene import Beacon, VirtualScene


def test_beacon_stays_in_bounds_all_trajectories():
    for traj in Beacon.TRAJECTORIES:
        scene = VirtualScene(400, 300, num_beacons=2, trajectory=traj, speed=250.0)
        for _ in range(500):
            scene.update(1 / 30.0)
        for b in scene.beacons:
            assert 0 <= b.x <= 400
            assert 0 <= b.y <= 300


def test_set_num_beacons_adjusts_count():
    scene = VirtualScene(400, 300, num_beacons=1)
    assert len(scene.beacons) == 1
    scene.set_num_beacons(4)
    assert len(scene.beacons) == 4
    scene.set_num_beacons(2)
    assert len(scene.beacons) == 2
    scene.set_num_beacons(0)
    assert len(scene.beacons) == 1  # clamped to at least 1


def test_render_shape_and_background_cached():
    scene = VirtualScene(200, 150, num_beacons=1)
    frame1 = scene.render()
    assert frame1.shape == (150, 200, 3)
    bg_id = id(scene._background)
    scene.render()
    assert id(scene._background) == bg_id  # not regenerated per frame
