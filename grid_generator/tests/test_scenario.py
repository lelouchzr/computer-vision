import json

import numpy as np
import pytest

from grid_generator.cli import main
from grid_generator.scenario import DEFECTS, SCENARIOS, Shot, draw_shot


def test_usual_scenario_changes_nothing():
    assert draw_shot("usual", np.random.default_rng(0)) == Shot()


@pytest.mark.parametrize("scenario", [*DEFECTS, "mixed"])
def test_scenario_is_reproducible_and_changes_the_shot(scenario):
    shots = [draw_shot(scenario, np.random.default_rng(seed)) for seed in (5, 5, 6)]
    assert shots[0] == shots[1] != shots[2]
    assert Shot() not in shots


def test_all_scenarios_are_generated_in_turn(tmp_path):
    count = len(SCENARIOS)
    options = ["--rows", "7", "--cols", "7", "--image-size", "500", "--split", "0/0/100", "--scenario", "all"]
    main(["-n", str(count), *options, "--output", str(tmp_path)])
    annotations = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(tmp_path.glob("annotations/test/*.json"))]
    assert [a["scenario"] for a in annotations] == list(SCENARIOS)
    for a in annotations:  # the whole grid stays in the frame, whatever the angle
        x0, y0, x1, y1 = a["grid"]["box"]
        assert 0 <= x0 < x1 <= a["width"] and 0 <= y0 < y1 <= a["height"]
