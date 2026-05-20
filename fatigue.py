from config import FATIGUE_MAX, FATIGUE_MIN, EAR_THRESH, HEAD_THRESH

# -------- FATIGUE SCORE --------
def update_fatigue(score, ear, tilt):

    # Eye condition
    if ear < EAR_THRESH:
        score = min(FATIGUE_MAX, score + 3)
    else:
        score = max(FATIGUE_MIN, score - 1)

    # Head tilt condition
    if tilt < HEAD_THRESH:
        score = min(FATIGUE_MAX, score + 2)

    return score


# -------- STATUS --------
def get_status(score):

    if score < 30:
        return "ALERT", (0, 255, 0)
    elif score < 60:
        return "DROWSY", (0, 165, 255)
    else:
        return "DANGER", (0, 0, 255)