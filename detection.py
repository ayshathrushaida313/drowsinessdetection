import math

# -------- DISTANCE FUNCTION --------
def euclidean(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

# -------- EYE ASPECT RATIO --------
def eye_aspect_ratio(eye):
    A = euclidean(eye[1], eye[5])
    B = euclidean(eye[2], eye[4])
    C = euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# -------- HEAD TILT --------
def get_head_tilt(shape):
    try:
        nose = shape[30]
        chin = shape[8]
        return chin[1] - nose[1]
    except:
        return 999