# Reward design

V1 combines planar velocity tracking, yaw tracking, palm tilt/height, fingertip footprint, action smoothness and an effort proxy. V2 adds the paper's speed-dependent lift frequency (1–3.5 Hz), complex two-channel EMA with τ=0.3 s, phase, contact history gate, and swing-direction shaping. The footprint uses the paper's `diag(0.25, 1, 1)` and weight −30; the incremental action scale is 0.06 rad. See [Fingers as Legs](https://arxiv.org/pdf/2609.17172), Sections III–IV and Table III.

The nominal footprint comes from a four-second settled stance with all five fingertips grounded. A fixed quaternion offset levels the nominal palm tilt, and the forward axis points from the palm to the centroid of fingers 2–5 distal-link origins. Physical and imagined tracking, tilt, footprint, and termination use this stance-aligned frame.

**Approximations:** This is a local stance calibration without the paper's 80 g dorsal payload or hardware-measured actuator stiffness. V2 uses binary distal-link contacts in physical simulation and learned soft contact probabilities in imagination. Tip motion uses exact differentiable FK over model-predicted joints. The imagined palm-contact penalty is height-based. Effort in imagination uses target error instead of torque. Thus physical and imagined rewards still differ; current experiments cannot support a scientific PPO-versus-DWM conclusion.
