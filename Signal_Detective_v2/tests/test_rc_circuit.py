import numpy as np

from signal_generator.rc_circuit import generate_rc_reference


def test_discharging_starts_at_user_initial_voltage_and_decays():
    time = np.array([0.0, 1.0, 2.0, 5.0])
    reference = generate_rc_reference(
        time, mode="discharging", resistance=1000.0,
        capacitance=0.001, initial_voltage=1.0,
    )

    assert reference[0] == 1.0
    assert np.all(np.diff(reference) < 0)
    assert np.isclose(reference[1], np.exp(-1.0))
    assert reference[-1] > 0.0


def test_discharging_supports_nonzero_final_voltage():
    time = np.array([0.0, 1.0, 5.0])
    reference = generate_rc_reference(
        time, mode="discharging", resistance=1000.0,
        capacitance=0.001, initial_voltage=3.0, final_voltage=0.5,
    )

    assert np.isclose(reference[0], 3.0)
    assert np.all(reference > 0.5)
    assert np.all(np.diff(reference) < 0)
