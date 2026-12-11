"""
YOUR CODE -- constraints and bias terms for the Step 3 optimization problem.

Every period the controller solves for the joint increment dq (6 unknowns):

    dq = argmin  sum_i w_i || A_i dq - b_i ||^2
         s.t.    G dq <= h          (e.g. virtual fixtures)
                 lb <= dq <= ub     (joint limits)

This module builds the G/h and lb/ub pieces and the centering bias. The
objective terms are put together in approach.py and cooperative.py.
"""

from assignments.assignment4.src.simulation.constants import PHI_MAX, WOBBLE_TILT_MAX
import numpy as np

# TODO: your design parameters (minimum clearances, gains, ...) go here
SAFETY_MARGIN = 0.98
ADDED_SAFETY_MARGIN_FOR_DISTANCE = 0.05
CLEARANCE_FACTOR = 0.1

def joint_motion_bounds(q, qdot, limits, dt):
    """
    Box constraints on the joint increment for one period.

    input:  q, qdot -- current joint positions / velocities (from ReadState)
            limits  -- JointLimits(q_min, q_max, qd_max, qdd_max)
            dt      -- controller period (s)
    output: (lb, ub), each shape (6,), so that lb <= dq <= ub keeps
              q_min <= q + dq <= q_max,
              |dq / dt| <= qd_max,
              |dq / dt - qdot| <= qdd_max dt
    Think about: what if these windows don't overlap? (lb must be <= ub.)
    A little margin below the exact limits avoids round-off tripping the robot's rc flags.
    """
    #1st safety check
    if np.any(q < limits.q_min) or np.any(q > limits.q_max):
        raise KeyError("joints surpass position limits")
    #2nd safety check
    if np.any(np.abs(qdot) > limits.qd_max):
        raise KeyError("joints surpass velocity limits")
    #3rd safety check (can't check accewleration now since it's not given but we will constrain it below)
    # if abs(q_ddot) > limits.qdd_max:
    #     raise KeyError("joints surpass acceleration limits")

    # Position constraints
    lb_disp = (limits.q_min - q)*SAFETY_MARGIN
    ub_disp = (limits.q_max - q)*SAFETY_MARGIN
    # Velocity constraints
    lb_vel = -limits.qd_max * dt*SAFETY_MARGIN
    ub_vel = limits.qd_max * dt * SAFETY_MARGIN
    # Acceleration constraints
    lb_accel = qdot*dt-limits.qdd_max*(dt**2)*SAFETY_MARGIN
    ub_accel = qdot*dt + limits.qdd_max*(dt**2)*SAFETY_MARGIN
    # Braking constraints
    remaining_dist_lower = q - limits.q_min
    remaining_dist_upper = limits.q_max - q
    max_accel = limits.qdd_max * SAFETY_MARGIN
    lb_brake = -(np.sqrt((max_accel*dt)**2 + 2*max_accel*remaining_dist_lower) - max_accel*dt)*dt
    ub_brake = (np.sqrt((max_accel*dt)**2 + 2*max_accel*remaining_dist_upper) - max_accel*dt)*dt
    # Intersection of all constraints
    final_lb = np.zeros(6)
    final_ub = np.zeros(6)

    for i in range(6):
        final_lb[i] = max(lb_disp[i], lb_vel[i], lb_accel[i], lb_brake[i])
        final_ub[i] = min(ub_disp[i], ub_vel[i], ub_accel[i], ub_brake[i])
        if final_lb[i] > final_ub[i]:
            raise ValueError("the lower bound is greater than the upper bound for the joint which makes movement impossible")
   
    return final_lb, final_ub


def structure_constraints(scene, p_R, J_p):
    """
    Linearized SDF virtual fixtures.

    input:  scene -- Scene (iterate scene.structures; each has distance_at(p_R),
                     gradient_at(p_R) in robot coordinates, d_range, type, ...)
            p_R   -- tool tip position, robot coordinates (3,)
            J_p   -- 3x6 matrix, tip displacement in robot coordinates per dq
    output: (G, h) with G of shape (m, 6) so that G dq <= h keeps the tip out of
            every structure within d_range. To first order
                D_S(p + dp) ~= D_S(p) + grad D_S . dp
            Decide how much clearance to keep from each structure type, and how
            fast the tip may use up the clearance it has.
            Return np.zeros((0, 6)), np.zeros(0) if no structure is in range.
    """
    G = []
    h = []
    for structure in scene.structures:
        dist_away = structure.distance_at(p_R)
        grad = structure.gradient_at(p_R)
        # G dq <= h so starting from D_S(p + dp) ~= D_S(p) + grad D_S . dp
        # dp = J_p dq so we have D_S(p + J_p dq) ~= D_S(p) + grad D_S . J_p dq
        # and want to be away so D_S(p + J_p dq) >= 0 tehn D_S(p) + grad D_S . J_p dq>= 0
        # then D_S(p) >= -grad D_S . J_p dq so h = D_S(p) and G = -grad D_S . J_p
        if dist_away <= structure.d_range:
            G.append(-grad @ J_p)
            remaining_usable_clearance = dist_away - ADDED_SAFETY_MARGIN_FOR_DISTANCE
            # h.append(dist_away - ADDED_SAFETY_MARGIN_FOR_DISTANCE)
            h.append(CLEARANCE_FACTOR * remaining_usable_clearance) #adding clearance factor restricts robot's acceleration jumps such that our optimizer stops failing constraint checks
    if len(h)==0:
        return np.zeros((0, 6)), np.zeros(0)
    G = np.array(G)
    h = np.array(h)
    return G, h


def centering_bias(scene, p_R) -> np.ndarray:
    """
    input:  scene, p_R -- as above
    output: a bias "force" (N, robot coordinates, shape (3,)) that pulls the tip
            toward the tube's centerline (scene.to_tube(p_R) gives tube coordinates;
            the tube axis is the tube z axis). It is added to the hand force in
            the admittance law, so keep it well below phi_max or it will fight the user.
    """
    #centerline = scene.to_tube(p_R)
    #bias_force_val = 0.15*PHI_MAX
    #bias_force = -centerline*bias_force_val
    #bias_force[2] = 0.0
    #robot_frame_rot = scene.F_tube.R.matrix
    #return robot_frame_rot @ bias_force

    centerline = scene.to_tube(p_R)
    max_bias_force = 1.15 * PHI_MAX * np.sin(WOBBLE_TILT_MAX)
    centering_gain = 0.15 * PHI_MAX  
    bias_force = -centerline * centering_gain
    bias_force[2] = 0.0
    force_magnitude = np.linalg.norm(bias_force)
    # Ensure the centering bias does not overpower the user
    if force_magnitude > max_bias_force:
        bias_force *= max_bias_force / force_magnitude
    robot_frame_rot = scene.F_tube.R.matrix
    return robot_frame_rot @ bias_force
