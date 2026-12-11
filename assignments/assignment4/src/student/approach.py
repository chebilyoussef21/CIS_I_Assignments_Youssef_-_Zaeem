"""
YOUR CODE -- the autonomous approach move F_init -> F_start (handout "Approach move").

Requirements:
* the tool tip p_RT(t) moves in a straight line from p_init to p_start,
* R_RT(t) rotates about one fixed axis from R_init to R_start,
* both are coordinated: the same fraction s(t) of each is complete at any time,
* the robot starts and ends at rest and never exceeds the joint velocity /
  acceleration limits (if it does, SendCommand clips your command and the
  tip leaves the straight line).

Structure: plan_approach() picks a motion profile s(t), interpolate_pose()
turns s into an intermediate goal, approach_step() solves one period's
optimization problem. move_tool_to() at the bottom (provided) is the
handout's MoveToolTo loop that calls them.
"""

from dataclasses import dataclass

import numpy as np

from data_types.nominal_types import Frame
from src.tools.frames import frame_Rp, make_frame, rot_exp, rot_log, pose_error_body
from src.tools.solver import LsqProblem

from .jacobian import jacobian_RT
from .virtual_fixtures import joint_motion_bounds

@dataclass
class ApproachPlan:
    """Whatever your profile needs. T (total duration, s) is required by the loop below."""
    F_start: Frame
    F_goal: Frame
    T: float
    # TODO: add the parameters of your motion profile (peak speed, acceleration, ...)


def interpolate_pose(F_start: Frame, F_goal: Frame, s: float) -> Frame:
    """
    input:  F_start, F_goal -- tool poses; s in [0, 1] -- fraction of the move completed
    output: the intermediate pose: position a fraction s along the straight line,
            orientation a fraction s of the way around the single fixed rotation axis
            taking R_start to R_goal.  (tools.rot_log / rot_exp help.)
    """
    #function is used at end before optimizer problem in move_tool_to() like this: 
    # F_intermediate = interpolate_pose(F_start, F_goal, motion_fraction(state.t - t0 + dt, plan))
    #  -> finds best intermediate pose to reach goal given the 2 bounds of our goal and the time fraction 
    #   so we can interpolate and estimatr where we're at in the process and how much to push at current step to get done on time 
    #we are given startimg pose and end goal pose and result of motion fraction of next time step

    R_goal, p_goal = frame_Rp(F_goal)
    R_start, p_start = frame_Rp(F_start)

    current_position = p_start + s * (p_goal - p_start) #current position
    
    path_rotation = rot_log(R_start.transpose() @ R_goal) #the rotation of the goal rotation relative to the start (the rotation curve to follow along this path)
    partial_rotation_from_start = rot_exp(s * path_rotation)
    current_rotation = R_start @ partial_rotation_from_start #current orientation

    F_intermediate = make_frame(current_rotation, current_position) 
    return F_intermediate

def plan_approach(robot, F_start: Frame, F_goal: Frame, q_start) -> ApproachPlan:
    """
    input:  robot   -- RobotSim (robot.limits, robot.tool_inv_kins(F, seed) are useful)
            F_start -- current tool pose; F_goal -- target tool pose; q_start -- current joints
    output: an ApproachPlan whose profile s(t) respects the joint limits.

    Hint: along the path the joints follow q(s), so
        qdot = q'(s) sdot,     qddot = q'(s) sddot + q''(s) sdot^2.
    Sampling q(s) with inverse kinematics gives you q' and q''.
    """
    #function used at beginning of move_tool_to() before the loop to get the planned approach procedure and time:
    #  -> plan = plan_approach(robot, F_start, F_goal, state.q)
    # We already have the starting and goal pose F_start and F_goal as arguments so the plan output will automatically take those 2
    # only thing missing is the expected plan time so purpose of this function is to find that
        
    SAMPLE_INTERVAL = 0.01
    SAFETY_FACTOR_FOR_DURATION = 1.10 #adding 10% of safety margin to duration to make sure it never undercounts

    current_q = q_start #initialize current joint angles at q_start
    q_samples = []
    s=0 #Initializing interpolation parameter s
    while s <= 1:
        F_current = interpolate_pose(F_start, F_goal, s) #current frame to plug into inv_kins
        current_q = robot.tool_inv_kins(F_current) #current joint angles
    
        q_samples.append(current_q.copy())
        s+=SAMPLE_INTERVAL #incrementing loop
    
    q_samples = np.array(q_samples)

    #derivatives with respect to sample s
    q_prime = np.gradient(q_samples, SAMPLE_INTERVAL, axis=0)
    q_double_prime = np.gradient(q_prime, SAMPLE_INTERVAL, axis=0)

    # maximum joint derivatives from collected samples in iterative loop above
    q_prime_max = np.max(np.abs(q_prime), axis=0)
    q_double_prime_max = np.max(np.abs(q_double_prime), axis=0)

    # inequalities for duration using velocity & acceleration constraints
    T_max_velocity = (1.5*q_prime_max ) / robot.limits.qd_max
    T_max_acceleration = np.sqrt((6*q_prime_max + 1.5**2 * q_double_prime_max) / robot.limits.qdd_max)

    # FINAL duration satisfying ALL constraints
    duration = max(np.max(T_max_velocity), np.max(T_max_acceleration))
    duration = max(duration * SAFETY_FACTOR_FOR_DURATION, 0.02) 

    plan = ApproachPlan(F_start, F_goal, duration)
    return plan

def motion_fraction(t: float, plan: ApproachPlan) -> float:
    """
    input:  t -- time since the start of the move (s); plan -- from plan_approach
    output: s(t), from 0 (t <= 0) rising smoothly to exactly 1 (t >= plan.T)
    """
    #function used twice in move_tool_to(): 
    # 1. if motion_fraction(state.t - t0, plan) >= 1.0 and close_enough(F_RT, F_goal, pos_tol, rot_tol):
    #    -> condition cehcker for if we've surpassed planned time ALONG with close enough condition
    # 2. F_intermediate = interpolate_pose(F_start, F_goal, motion_fraction(state.t - t0 + dt, plan))
    #   -> passed as argument to pose interpolation to get desired intermediate pose

    # we have to bound the fraction at a minimum of 0 and max of 1 
    # minimum of 0 when t<=0. t could be negative because time here is elapsed time RELATIVE TO start of mvt
    # t = (state.t - t0) => so even tho not likely we could have case where t0 is defined after state.t or state.t gives a time that is earlier than it should be
    # maximum of 1 when t>=plan.t could exceed it because of delayed time evaluation or discrete time steps

    T = plan.T
    if T == 0: 
        raise ValueError("duration cannot be equal to 0 !")

    if t<=0:
        return 0
    elif t>=T:
        return 1
    
    return 3*t**2/T**2 - 2*t**3/T**3

def approach_step(state, F_RT: Frame, J_RT, F_target: Frame, limits, dt) -> np.ndarray:
    """
    One period of Step 3 for the approach.

    input:  state    -- RobotState (q, qdot, ...)
            F_RT     -- current tool pose;  J_RT -- its body Jacobian (6x6)
            F_target -- where the tool should be at the end of this period
            limits, dt
    output: dq (6,), the joint increment to command (the loop sends dq / dt)

    Typical form:  min || eta_desired - J_RT dq ||^2  s.t. joint motion bounds,
    with eta_desired from tools.pose_error_body(F_RT, F_target). Think about how
    to weight rotation (radians) against translation (mm).
    """

    #function used like this at the end in move_tool_to(): 
    # dq = approach_step(state, F_RT, J_RT, F_intermediate, limits, dt)
    #  -> this is the OPTIMIZER PROBLEM for the approach procedure, uses the intermediate pose result from the interpolate_pose function
    #    to find the best dq to do this while meeting constraints
    
    # #note that rotation is measured in radians vs translation in mm, so we have different scales 
    # # since these are both used in equation, we need to balance them so they all are considered important
    # # by associating weights with them
    RADIAN_MM_WEIGHT = 100.0

    # Desired incremental tool motion
    eta_desired = pose_error_body(F_RT, F_target)
    alpha_desired = eta_desired[0:3]
    epsilon_desired = eta_desired[3:6]

    # Computing allowable joint increments from joint position, velocity and acceleration constraints
    lower_bound, upper_bound = joint_motion_bounds(state.q, state.qdot, limits, dt)

    # Initializing least-squares problem
    problem = LsqProblem(n=6)

    #Specifying problem objectives and bounds
    # Rotational objective
    problem.add_objective(J_RT[0:3, :], alpha_desired, weight=RADIAN_MM_WEIGHT**2, name="Approach rotation")
    # Translational objective
    problem.add_objective(J_RT[3:6, :], epsilon_desired, weight=1.0, name="Approach translation")
    # Joint motion constraints
    problem.set_bounds(lower_bound, upper_bound)

    # Solving the optimization problem
    result = problem.solve()

    dq = result.x
    return dq


# =====================================================================
# PROVIDED -- the MoveToolTo loop from the handout. You should not need to
# change it; it calls the functions above.
# =====================================================================

def close_enough(F_a: Frame, F_b: Frame, pos_tol: float, rot_tol: float) -> bool:
    eta = pose_error_body(F_a, F_b)
    return bool(np.linalg.norm(eta[3:]) <= pos_tol and np.linalg.norm(eta[:3]) <= rot_tol)


def move_tool_to(robot, F_goal: Frame, log=None, pos_tol: float = 0.05, rot_tol: float = 1e-4,
                 max_time: float = 120.0) -> ApproachPlan:
    """MoveToolTo(F_goal): uniform, coordinated motion of F_RT from where it is now to F_goal."""
    dt, limits = robot.dt, robot.limits
    state = robot.read_state()
    t0 = state.t
    F_start = robot.tool_pose(state.q)
    plan = plan_approach(robot, F_start, F_goal, state.q)

    def record(state, F_RT):
        if log is not None:
            log.record(state.t, state.q, state.qdot, F_RT, phase="approach", rc=robot.last_rc)

    while True:
        state = robot.read_state()
        F_RT = robot.tool_pose(state.q)
        J_RT = jacobian_RT(state.q, robot.F_WT)
        record(state, F_RT)
        if motion_fraction(state.t - t0, plan) >= 1.0 and close_enough(F_RT, F_goal, pos_tol, rot_tol):
            robot.halt(on_step=lambda: record(robot.read_state(), robot.tool_pose(robot.read_state().q)))
            return plan
        if state.t - t0 > max_time:
            raise RuntimeError(f"move_tool_to: goal not reached after {max_time} s")
        F_intermediate = interpolate_pose(F_start, F_goal, motion_fraction(state.t - t0 + dt, plan))
        dq = approach_step(state, F_RT, J_RT, F_intermediate, limits, dt)
        robot.send_command(dq / dt)
