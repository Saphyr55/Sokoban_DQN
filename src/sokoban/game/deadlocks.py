
def frozen_block(env, boxes, dest):
    r, c = dest

    for dr in (-1, 1):
        for dc in (-1, 1):

            block = {dest, (r + dr, c), (r, c + dc), (r + dr, c + dc)}

            if (block & boxes) - env.goals and all(p in boxes or env.is_wall(p) for p in block):
                return True

    return False
