package dev.gameborn;

import org.joml.Quaternionfc;

/**
 * Which variant of a link's model to show. The game lights a whole variant with one direction that is
 * fixed in the link frame (its "lit direction", from the pack's index), and the shading painted into the
 * variant assumes that direction points up. Entity lighting is at full brightness while the lit direction
 * is within about 52 degrees of world up and falls to 40% as it turns away, so a link keeps its variant
 * while that holds and otherwise takes the one whose lit direction is now closest to up. No Bukkit types.
 */
public final class MeshVariant {
    /** World-up component of the lit direction above which the game lights the link at full brightness. */
    public static final float KEEP = 0.62f;
    /** A new variant has to be better than the current one by this much (no flicker near a boundary). */
    public static final float MARGIN = 0.05f;

    private MeshVariant() {
    }

    /** The world-up (y) component of the link-frame vector {@code v} after the link rotation {@code q}. */
    public static float up(Quaternionfc q, float[] v) {
        float x = q.x(), y = q.y(), z = q.z(), w = q.w();
        // second row of the rotation matrix of q
        return 2f * (x * y + w * z) * v[0] + (1f - 2f * (x * x + z * z)) * v[1] + 2f * (y * z - w * x) * v[2];
    }

    /**
     * The variant to show for a link turned by {@code rotation}; {@code current} is the one shown now, or
     * negative for none.
     */
    public static int choose(int current, float[][] lit, Quaternionfc rotation) {
        int best = 0;
        float bestUp = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < lit.length; i++) {
            float u = up(rotation, lit[i]);
            if (u > bestUp) {
                bestUp = u;
                best = i;
            }
        }
        if (current < 0 || current >= lit.length) return best;
        float now = up(rotation, lit[current]);
        return now >= KEEP || bestUp <= now + MARGIN ? current : best;
    }
}
