import math


def vector_norm(vector):
    x, y = vector
    return math.sqrt(x * x + y * y)


def cosine_similarity(left, right):
    left_norm = vector_norm(left)
    right_norm = vector_norm(right)
    if left_norm == 0.0 or right_norm == 0.0:
        return math.nan
    return (left[0] * right[0] + left[1] * right[1]) / (left_norm * right_norm)


def update_magnitude(delta_u):
    return vector_norm(delta_u)


def cross_tier_divergence(u_state, a_state):
    return vector_norm((u_state[0] - a_state[0], u_state[1] - a_state[1]))
