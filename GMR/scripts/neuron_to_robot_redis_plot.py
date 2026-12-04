"""Run Neuron retargeting with per-frame IK diagnostics."""

if __package__:
    from .neuron_to_robot_redis import main
else:
    from neuron_to_robot_redis import main

if __name__ == "__main__":
    main(plot=True)
