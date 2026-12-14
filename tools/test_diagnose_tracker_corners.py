"""Synthetic checks for offline moving-stop extraction."""
import numpy as np

from diagnose_tracker_corners import stop_events


def test_moving_stop_reports_speed_steering_and_warning():
    data = {
        '/drive': np.array([[0., 3., .2], [.1, 0., 0.]]),
        '/ackermann_cmd': np.array([[.11, 0., 0.]]),
        '/odom': np.array([[0., 3.], [.1, 3.], [.2, 2.], [.3, 0.]]),
    }
    logs = [(.1, 40, 'mppi_node', 'Tracker rejected command: test')]
    event, = stop_events(data, logs)
    assert event['wheel_mps'] == 3.
    assert event['prior_steer_rad'] == .2
    assert event['new_steer_rad'] == 0.
    assert event['mux_first_within_100ms'] == [.11, 0., 0.]
    assert event['nearby_warnings'][0]['message'] == logs[0][3]
    assert np.isclose(event['wheel_distance_until_stop_or_2s_m'], .35)


def test_stationary_and_nonzero_commands_are_not_stops():
    data = {
        '/drive': np.array([[0., 3., .2], [.1, 2., .1], [.2, 0., 0.]]),
        '/odom': np.array([[0., 0.], [.3, 0.]]),
    }
    assert stop_events(data, []) == []
