package dev.gameborn;

import com.destroystokyo.paper.event.player.PlayerPostRespawnEvent;
import java.net.URI;
import java.util.UUID;
import net.kyori.adventure.resource.ResourcePackInfo;
import net.kyori.adventure.resource.ResourcePackRequest;
import net.kyori.adventure.text.Component;
import org.bukkit.Bukkit;
import org.bukkit.entity.Player;
import org.bukkit.event.EventHandler;
import org.bukkit.event.EventPriority;
import org.bukkit.event.Listener;
import org.bukkit.event.player.PlayerChangedWorldEvent;
import org.bukkit.event.player.PlayerJoinEvent;
import org.bukkit.event.player.PlayerResourcePackStatusEvent;
import org.bukkit.plugin.Plugin;

/**
 * Offers the mesh resource pack to every player who joins and tells the GamebornPlugin what each client
 * answers. A vanilla client shows its usual resource pack prompt; nothing else is needed on the client.
 * Only registered when the pack is usable.
 */
public final class MeshOffer implements Listener {
    private final Plugin plugin;
    private final GamebornPlugin manager;
    private final UUID packId;
    private final ResourcePackRequest request;

    public MeshOffer(Plugin plugin, GamebornPlugin manager, MeshPack pack, URI url, String prompt, boolean required) {
        this.plugin = plugin;
        this.manager = manager;
        this.packId = pack.id();
        ResourcePackRequest.Builder b = ResourcePackRequest.resourcePackRequest()
                .packs(ResourcePackInfo.resourcePackInfo(packId, url, pack.sha1Hex()))
                .required(required)
                .replace(false); // add our pack, keep any other pack the server sent
        if (prompt != null && !prompt.isBlank()) b.prompt(Component.text(prompt));
        this.request = b.build();
    }

    /** Sends the offer; the answer arrives as PlayerResourcePackStatusEvent. */
    public void offer(Player player) {
        player.sendResourcePacks(request);
    }

    @EventHandler(priority = EventPriority.MONITOR)
    public void onJoin(PlayerJoinEvent e) {
        offer(e.getPlayer());
    }

    @EventHandler(priority = EventPriority.MONITOR)
    public void onPackStatus(PlayerResourcePackStatusEvent e) {
        if (!packId.equals(e.getID())) return; // some other plugin's pack
        Player player = e.getPlayer();
        String status = e.getStatus().name();
        if (Bukkit.isPrimaryThread()) {
            apply(player, status);
        } else {
            Bukkit.getScheduler().runTask(plugin, () -> apply(player, status));
        }
    }

    private void apply(Player player, String status) {
        if (player.isOnline()) manager.onPackStatus(player, status);
    }

    // Bukkit keeps what is hidden from or shown to a player per entity, for as long as the player stays
    // connected, so these two are not needed for correctness as far as the server code shows. They cost
    // nothing and re-assert the view at the moments the client rebuilds its entity list.

    @EventHandler(priority = EventPriority.MONITOR)
    public void onChangedWorld(PlayerChangedWorldEvent e) {
        manager.refreshView(e.getPlayer());
    }

    @EventHandler(priority = EventPriority.MONITOR)
    public void onRespawn(PlayerPostRespawnEvent e) {
        manager.refreshView(e.getPlayer());
    }
}
