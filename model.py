def blend(current, target, rate):
    return (
        current[0] + rate * (target[0] - current[0]),
        current[1] + rate * (target[1] - current[1]),
    )


def step_tiers(m_state, u_state, a_state, input_vector):
    next_m = blend(m_state, input_vector, 0.85)
    next_u = blend(u_state, next_m, 0.35)
    next_a = blend(a_state, next_u, 0.12)
    return next_m, next_u, next_a
