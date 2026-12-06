"""
YOUR CODE -- robot Jacobians.

Handout convention:
    F(q + dq) = F(q) dF,   dF ~= [I + sk(alpha), epsilon],   eta = [alpha; epsilon] = J(q) dq

so J is the *body* Jacobian: alpha and epsilon are expressed in the coordinates
of the moving frame itself (F_RW for J_RW, F_RT for J_RT). Rows 0-2 are alpha,
rows 3-5 are epsilon; column k is joint k+1.

Robot (handout "Robot Kinematics"):
    F_RW(q) = F_c(q1, q2, q3) F_cw F_w(q4, q5, q6) F_we
    F_c = translation q1 x + q2 y + q3 z,   F_cw = [I, (500, 0, 0)]
    F_w = Rx(q4) Ry(q5) Rz(q6),             F_we = [I, (100, 0, 0)]

Hints:
* For a prismatic joint the tip moves along d_k (robot coordinates) and does not rotate.
* For a revolute joint with axis omega_k (robot coordinates) through the wrist
  center, the origin of F_RW moves by omega_k x (lever arm). Remember the
  intermediate rotations when expressing omega_5 and omega_6 in robot coordinates.
* Convert the robot-coordinate motions to body coordinates with R_RW^T.
* Check your answer numerically: tools.pose_error_body(F(q), F(q + h e_k)) / h
  should match column k for small h (tests/test_student.py does exactly this).

You may ask an AI system to help write these, provided you cite the prompt you
used and check the result (handout).
"""

import numpy as np

from src.tools.frames import skew, frame_Rp, rot_exp, rot_log, pose_error_body, make_frame

def jacobian_RW(q) -> np.ndarray:
    """
    input:  q -- 6 joint values (mm, mm, mm, rad, rad, rad)
    output: 6x6 body Jacobian of F_RW(q), rows [alpha; epsilon]
    """
    J_RW = np.zeros((6, 6))

    x = np.array([1, 0, 0], dtype=float)
    Rx = rot_exp(q[3] * x)
    y = np.array([0, 1, 0], dtype=float)
    Ry = rot_exp(q[4] * y)
    z = np.array([0, 0, 1], dtype=float)
    Rz = rot_exp(q[5] * z)

    R_RW = Rx @ Ry @ Rz
    
    r = R_RW @ np.array([100, 0, 0], dtype=float) # lever arm in robot coordinates

    # Prismatic joints
    J_RW[3:6, 0:3] = R_RW.transpose() 

    # Revolute joints
    omegas = [x, Rx @ y, Rx @ Ry @ z] #rotational axes of rotation
    for i, omega in enumerate(omegas, start=3):
        J_RW[0:3, i] = R_RW.T @ omega
        J_RW[3:6, i] = R_RW.T @ np.cross(omega, r)

    return J_RW


def jacobian_RT(q, F_WT) -> np.ndarray:
    """
    input:  q -- joint values; F_WT -- tool tip relative to the wrist (Frame)
    output: 6x6 body Jacobian of F_RT(q) = F_RW(q) F_WT, rows [alpha_T; epsilon_T]

    Hint: dF_T = F_WT^-1 dF_W F_WT. Work out what that does to alpha and epsilon.
    """
    J_RW = jacobian_RW(q)
    R_WT, p_WT = frame_Rp(F_WT)

    adjoint_inv = np.block([
        [R_WT.transpose(),               np.zeros((3,3))],
        [-R_WT.transpose() @ skew(p_WT), R_WT.transpose()]
    ])

    J_RT = adjoint_inv @ J_RW
    return J_RT 