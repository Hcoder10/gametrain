package dev.gameborn;

import java.util.Collection;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.UUID;

/**
 * Who sees which representation of a robot: the block boxes (any client) or the real meshes (a client
 * that reported the mesh resource pack as loaded). Pure bookkeeping, no Bukkit types.
 */
public final class ViewTracker {
    public enum Mode {
        /** Meshes if the player's client has the pack, blocks otherwise. */
        AUTO,
        BLOCKS,
        /** Meshes whether or not the client has the pack (without it the client draws placeholder cubes). */
        MESHES,
        /** Geometry inspection: draw the boxes and meshes at the same pose. */
        BOTH;

        public static Mode parse(String s) {
            try {
                return valueOf(s.toUpperCase(Locale.ROOT));
            } catch (IllegalArgumentException e) {
                return null;
            }
        }
    }

    /** What a resource pack status report from a client means for the pack. */
    public enum Outcome {
        /** The client has the pack loaded. */
        LOADED,
        /** The client does not have the pack, and this offer will not give it one. */
        ABSENT,
        /** Still under way (accepted, downloaded but not applied yet): nothing is known. */
        PENDING
    }

    private Set<String> packKinds = Set.of();
    private final Set<UUID> hasPack = new HashSet<>();
    private final Map<UUID, Mode> modes = new HashMap<>();

    /**
     * Classifies a status by the name of its PlayerResourcePackStatusEvent.Status constant. A name this
     * plugin does not know counts as PENDING: it changes nothing.
     */
    public static Outcome outcome(String status) {
        return switch (status) {
            case "SUCCESSFULLY_LOADED" -> Outcome.LOADED;
            case "DECLINED", "FAILED_DOWNLOAD", "FAILED_RELOAD", "INVALID_URL", "DISCARDED" -> Outcome.ABSENT;
            default -> Outcome.PENDING;
        };
    }

    /** The robot kinds the loaded pack has meshes for. Without a usable pack: none. */
    public void setPackKinds(Collection<String> kinds) {
        packKinds = Set.copyOf(kinds);
    }

    public boolean packHas(String kind) {
        return packKinds.contains(kind);
    }

    /**
     * The player's client reported this status for our pack. Returns true if that changed whether the
     * client has the pack.
     */
    public boolean packStatus(UUID player, String status) {
        return switch (outcome(status)) {
            case LOADED -> hasPack.add(player);
            case ABSENT -> hasPack.remove(player);
            case PENDING -> false;
        };
    }

    public boolean hasPack(UUID player) {
        return hasPack.contains(player);
    }

    public Mode mode(UUID player) {
        return modes.getOrDefault(player, Mode.AUTO);
    }

    /** Returns true if the mode changed. */
    public boolean setMode(UUID player, Mode mode) {
        Mode before = mode(player);
        if (mode == Mode.AUTO) modes.remove(player);
        else modes.put(player, mode);
        return before != mode;
    }

    /** Should this player be shown the meshes of robots of this kind (rather than the blocks)? */
    public boolean meshes(UUID player, String kind) {
        Mode mode = mode(player);
        if (mode == Mode.BLOCKS || !packKinds.contains(kind)) return false;
        return mode == Mode.MESHES || mode == Mode.BOTH || hasPack.contains(player);
    }

    /** Is this player shown meshes of the kinds the pack has? */
    public boolean meshesAny(UUID player) {
        Mode mode = mode(player);
        if (mode == Mode.BLOCKS || packKinds.isEmpty()) return false;
        return mode == Mode.MESHES || mode == Mode.BOTH || hasPack.contains(player);
    }

    /** The player left: a new connection starts from scratch. */
    public void forget(UUID player) {
        hasPack.remove(player);
        modes.remove(player);
    }

    /** Players currently set to see meshes of this kind, out of the given ones. */
    public int countMeshes(Iterable<UUID> players, String kind) {
        int n = 0;
        for (UUID p : players) if (meshes(p, kind)) n++;
        return n;
    }
}
