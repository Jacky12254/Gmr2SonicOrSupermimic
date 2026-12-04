"""Run Nokov retargeting with numbered tracker topics."""

if __package__:
    from .nokov_vrpn_to_robot_realtime import main
else:
    from nokov_vrpn_to_robot_realtime import main

if __name__ == "__main__":
    main(numbered=True)
