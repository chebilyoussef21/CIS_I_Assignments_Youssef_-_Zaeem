"""
YOUR CODE -- admittance gain functions kappa_S (handout "Cooperative control").

Free-space admittance law:  dp_RT = kappa_A(x) phi_T  (per unit time), with
kappa_A(free space) * phi_max ~= 25 mm/s.

You design one gain curve per structure S as a function of the distance
d = D_S(x_S). It is usually easiest to think in speeds: since ||phi|| <= phi_max,
    kappa_S(d) = v_S(d) / phi_max
bounds the tip speed by v_S(d). Write v_S(d) in speed_limit(); the other
functions follow from it.

Your curves must
* enforce speed <= v_safe whenever d <= d_safe (the graders measure the actual
  tip speed from your log, so leave yourself some margin),
* be followable by the robot: slowing down from speed v to v_safe takes
  distance (v^2 - v_safe^2) / (2 a), and a is limited by the 25 mm/s^2 joint
  acceleration limit -- this may force a top speed inside the tube below 25 mm/s,
* not make the tool stall (if the gain reaches 0 the tool can never move again).

Figure 2 in the handout shows piecewise-linear examples; you may use curves.
Explain and justify your choices in the notebook (this is graded).

Structure fields you may use: s.type ('A'/'B'/'C'/'D'), s.v_safe (inf for the
tube), s.d_safe, s.d_range.
"""

import numpy as np

from src.simulation.constants import PHI_MAX, V_FREE

# TODO: your design parameters go here (and get explained in the notebook)
MAX_ACCELERATION = 25  # mm/s^2  (as specified in instructions)
SAFETY_MARGIN = 0.98

def kappa_free_space(phi_max: float = PHI_MAX) -> float:
    """kappa_A in free space, mm / (s N), so that kappa_A phi_max ~= V_FREE."""
    #this gives us the admittance gain of the best case scenario (free space)
    # so we use the maximum speed limit and maximum phi here since we have no other obstacle to account for
    if phi_max != 0:
            kappa_free_space = V_FREE / phi_max
    kappa_free_space = V_FREE / phi_max
    return kappa_free_space


def speed_limit(structure, d: float) -> float:
    """
    input:  structure -- a src.simulation.anatomy.Structure; d -- distance D_S of the tip from it (mm)
    output: v_S(d), the maximum tool-tip speed (mm/s) that structure allows at that distance
    """
    if np.isinf(structure.v_safe): #HANDLING EDGE CASE 
        return V_FREE * SAFETY_MARGIN
    current_distance_away = d - structure.d_safe
    v_S = None
    if current_distance_away <= 0:
        v_S = structure.v_safe**2
    else:
        d_range = structure.d_range
        accel_ratio = min(1.0, current_distance_away / (d_range - structure.d_safe))
        accel_ratio_avg_over_range = 0.5*accel_ratio
        v_S = structure.v_safe**2 + 2 * accel_ratio_avg_over_range * MAX_ACCELERATION * current_distance_away #BIG CHANGE - to +
        # v_S = np.sqrt(structure.v_safe**2 + 2 * MAX_ACCELERATION * current_distance_away)
    v_S = np.sqrt(max(0, v_S)) #making sure we constrain it to not go below 0
    v_S = min(v_S, V_FREE) #makig sure we constraint to not go above free space v
    # this function finds the speed limit for the tool tip at current state 
    # depending on the structure and the distance of the tool tip from it
    return v_S * SAFETY_MARGIN


def kappa_structure(structure, d: float, phi_max: float = PHI_MAX) -> float:
    """kappa_S(d) = v_S(d) / phi_max"""

    #will be used in kappa_combined to find kappa admittance gain for each structure
    # uses the speed limit result of speed_limit() and the force 
    # should be an inverse relationship to the force, because we want to counteract the force as
    # a stronger push implies a further distance, hence quicker movement
    #  and thus to balance that out we need to slow this down, by adding more resistance to go shorter distance
    # ===> FOR SAFETY

    v_S = speed_limit(structure, d)

    if phi_max != 0:
        kappa_S = v_S / phi_max

    return kappa_S


def kappa_combined(structures, distances, phi_max: float = PHI_MAX) -> float:
    """
    input:  structures -- list of Structure; distances -- matching list of D_S values
    output: the single gain the admittance law uses at this tip position
            (hint: which structure should win?)
    """

    #will be used in cooperative procedure and will use all the above functions 
    # to find the combined admittance gain for the current position of the tool tip at each iteration
    # to determine the desired intermediate pose to get closer to goal while meeting the collision avoidance constraints 

    combined_kappas_list = []

    for s,d in zip(structures, distances):
        k_S = kappa_structure(s, d, phi_max)
        combined_kappas_list.append(k_S)       

    kappa_combined = np.min(combined_kappas_list)
    return kappa_combined



