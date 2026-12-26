import numpy as np
import pytest
from experiment_profiles.custom_model import SafeExpression

def test_safe_expression():
    model=SafeExpression("A * exp(-t / tau) + offset", "t", ["A","tau","offset"])
    y=model.evaluate(np.array([0.,1.]),A=2.,tau=1.,offset=.5)
    assert np.allclose(y,[2.5,2*np.exp(-1)+.5])

def test_rejects_arbitrary_code():
    with pytest.raises(ValueError): SafeExpression("__import__('os').system('whoami')")

def test_requires_parameters():
    with pytest.raises(ValueError): SafeExpression("a*t", "t", ["a"]).evaluate([0,1])
