import numpy as np
from fuzzy_controller import FuzzyRobotController
from simulator import simulate

def test_controller_outputs_are_finite_and_bounded():
    turn,speed=FuzzyRobotController().compute(2.0,30.0,-20.0)
    assert np.isfinite(turn) and -90<=turn<=90
    assert np.isfinite(speed) and 0<=speed<=1

def test_rule_base_has_at_least_nine_rules():
    assert len(FuzzyRobotController().rules)>=9

def test_simulation_path_shape():
    result=simulate(max_steps=30)
    assert result["path"].shape[1]==2
    assert result["stats"]["steps"]<=30
