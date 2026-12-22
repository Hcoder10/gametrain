package dev.gameborn;

import java.util.Locale;

/**
 * Names shared with the resource pack: the item model of a robot link is {@code mujocraft:<kind>/<link>},
 * both parts made safe for a resource location. tools/build_pack.py writes the pack's models under the
 * same rule, so nothing about meshes has to travel over the wire protocol.
 */
public final class MeshIds {
    public static final String NAMESPACE = "mujocraft";

    private MeshIds() {
    }

    /** A kind or link name as a resource-location path segment: lower case, [a-z0-9_.-] only. */
    public static String path(String name) {
        String lower = name.toLowerCase(Locale.ROOT);
        StringBuilder sb = new StringBuilder(lower.length());
        for (int i = 0; i < lower.length(); i++) {
            char c = lower.charAt(i);
            boolean ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
            sb.append(ok ? c : '_');
        }
        return sb.toString();
    }

    /** Path part of the model id: {@code <kind>/<link>}. */
    public static String modelPath(String kind, String link) {
        return path(kind) + "/" + path(link);
    }

    /** Path part of the item model id of one variant of a link's model: {@code <kind>/<link>/<variant>}. */
    public static String variantPath(String kind, String link, int variant) {
        return modelPath(kind, link) + "/" + variant;
    }

    /** The whole id, {@code mujocraft:<kind>/<link>}. */
    public static String modelId(String kind, String link) {
        return NAMESPACE + ":" + modelPath(kind, link);
    }
}
