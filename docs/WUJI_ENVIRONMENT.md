# WUJI environment

`scripts/prepare_assets.py` transforms the pinned first-generation `wujihand-right-v1.0.2` MJCF. It adds a free palm, a plane, and five reference sites while preserving original meshes, masses, joint hierarchy, limits, and actuator gains/force ranges. The original fixed-palm model remains unmodified under `outputs/repositories/`.

The initial palm is rotated 180 degrees about its x axis and placed at 0.205 m. This avoids initial collision penetration, but it is a geometric starting pose rather than the paper's 4-second settled stance with payload. It does not remain stable over a full 20-second episode. Tip sites are placed at the collision mesh origins; contact labels come from ground collisions with each distal link. This is a proxy for pad-only contact.

MuJoCo runs at 0.005 s and the controller at 0.02 s. The policy's clipped 20-value action is transformed by `0.06*tanh(action)` radians, added to joint targets, clamped to model limits, delayed one control step, and filtered at 3 Hz before reaching original position actuators. The paper's 18.7× stiffness calibration is not applied because matching MuJoCo torque limits and hardware response requires measurement.

Optional domain randomization samples distal-link friction scale in [0.3, 1.3] and position-actuator gain scale in [0.78, 1.22] at reset, following the paper's reported ranges. Both sampled scales are included in the privileged 194-value model state. Randomization is disabled by default until the nominal physical model is calibrated; changing gain without a matched hardware torque calibration is an approximation.

`scripts/view_hand.py` opens a desktop viewer. Press **R** to reset, **SPACE** to pause, and **N** to toggle random actions. The center of mass and fingertip contact indicators are drawn in the viewer; nominal actions can be supplied as 20 `--action` values. This graphical path has not been exercised on a desktop in this environment.
