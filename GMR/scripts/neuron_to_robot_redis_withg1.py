"""Run Neuron retargeting with the 39-value G1 Redis layout."""

if __package__:
    from .neuron_to_robot_redis import main
else:
    from neuron_to_robot_redis import main

if __name__ == "__main__":
    main(g1_full=True)
