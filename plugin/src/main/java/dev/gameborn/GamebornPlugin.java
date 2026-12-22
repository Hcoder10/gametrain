package dev.gameborn;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonNull;
import io.papermc.paper.event.player.PrePlayerAttackEntityEvent;
import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.Locale;
import org.bukkit.Particle;
import org.bukkit.Sound;
import org.bukkit.attribute.Attribute;
import org.bukkit.damage.DamageSource;
import org.bukkit.damage.DamageType;
import org.bukkit.Bukkit;
import org.bukkit.Location;
import org.bukkit.Material;
import org.bukkit.World;
import org.bukkit.block.Block;
import org.bukkit.command.Command;
import org.bukkit.command.CommandSender;
import org.bukkit.entity.BlockDisplay;
import org.bukkit.entity.ItemDisplay;
import org.bukkit.entity.Player;
import org.bukkit.entity.Entity;
import org.bukkit.entity.Interaction;
import org.bukkit.entity.LivingEntity;
import org.bukkit.entity.EnderCrystal;
import org.bukkit.entity.EnderDragon;
import org.bukkit.entity.HumanEntity;
import org.bukkit.event.EventHandler;
import org.bukkit.event.EventPriority;
import org.bukkit.event.Listener;
import org.bukkit.event.block.BlockBreakEvent;
import org.bukkit.event.block.BlockPlaceEvent;
import org.bukkit.event.player.PlayerJoinEvent;
import org.bukkit.event.player.PlayerQuitEvent;
import org.bukkit.plugin.java.JavaPlugin;
import org.bukkit.inventory.ItemStack;
import org.bukkit.inventory.EquipmentSlot;
import org.bukkit.util.Transformation;
import org.bukkit.util.Vector;
import org.joml.Quaternionf;
import org.joml.Vector3f;

/**
 * The game side of gameborn: a thin client of the simulation server.
 *
 * It sends raw block states and orders, and draws the body poses it gets back as display entities. It knows
 * nothing about physics, collision shapes or policies; those live in the Python server (gameborn/server.py).
 */
public final class GamebornPlugin extends JavaPlugin implements Listener {
    private static final Gson GSON = new GsonBuilder().serializeNulls().create();

    private Socket socket;
    private BufferedReader in;
    private BufferedWriter out;
    private final List<float[]> shapes = new ArrayList<>(); // per body: centre xyz, half xyz (blocks, body frame, sim axes)
    private final Map<Integer, Robot> robots = new LinkedHashMap<>();
    private int nextId = 1;
    private long lastConnectTry;
    private double tickMillis;
    private int pelvisIndex;
    private int rightWristIndex;
    private final List<String> bodyNames = new ArrayList<>();
    private final ViewTracker views = new ViewTracker();
    private MeshPack meshPack;
    private PackServer packServer;
    private float meshScale;

    private static final class Robot {
        World world;
        final List<BlockDisplay> parts = new ArrayList<>();
        final List<ItemDisplay> meshes = new ArrayList<>();
        final List<Integer> variants = new ArrayList<>();
        double x, y, z, yaw;
        boolean fallen, inWorld;
        double vx, vz;           // ordered velocity, blocks/s east and south
        UUID follow, fight;
        JsonObject order;
        Interaction hitbox;
        ItemDisplay sword;
        Material swordMat;
        ItemDisplay heldBlock;
        Material heldBlockMat;
        String navigationError;
        long chunk = Long.MIN_VALUE;
        org.bukkit.Chunk ticket;
    }

    @Override public void onEnable() {
        saveDefaultConfig();
        getServer().getPluginManager().registerEvents(this, this);
        loadMeshes();
        Bukkit.getScheduler().runTaskTimer(this, this::tick, 1L, 1L);
    }

    @Override public void onDisable() {
        for (Robot r : robots.values()) dispose(r);
        robots.clear();
        close();
        if (packServer != null) packServer.stop();
    }

    private void loadMeshes() {
        try {
            MeshPack pack = MeshPack.load(getDataFolder().toPath().resolve("g1-meshes.zip"));
            packServer = PackServer.start("0.0.0.0", getConfig().getInt("meshes.http.port", 25594), pack);
            URI url = new URI("http", null, getConfig().getString("meshes.http.public-host", "127.0.0.1"),
                    packServer.port(), pack.urlPath(), null, null);
            MeshOffer offer = new MeshOffer(this, this, pack, url,
                    "See the G1 robots with their real meshes?", false);
            meshPack = pack;
            getServer().getPluginManager().registerEvents(offer, this);
            for (Player p : Bukkit.getOnlinePlayers()) offer.offer(p);
            getLogger().info("G1 mesh pack: " + pack.links().size() + " links, sha1 " + pack.sha1Hex() + ", " + url);
        } catch (Exception e) {
            if (packServer != null) { packServer.stop(); packServer = null; }
            meshPack = null;
            getLogger().warning("G1 mesh pack unavailable; drawing blocks: " + e.getMessage());
        }
    }

    void onPackStatus(Player player, String status) {
        getLogger().info("mesh pack " + player.getName() + ": " + status);
        views.packStatus(player.getUniqueId(), status);
        refreshView(player);
    }

    void forgetPlayer(Player player) {
        views.forget(player.getUniqueId());
        refreshView(player);
    }

    void refreshView(Player player) {
        for (Robot r : robots.values()) applyView(r, player);
    }

    private void applyView(Robot r, Player player) {
        boolean showMeshes = views.meshes(player.getUniqueId(), "g1");
        for (int i = 0; i < r.parts.size(); i++) {
            ItemDisplay mesh = i < r.meshes.size() ? r.meshes.get(i) : null;
            boolean meshVisible = showMeshes && mesh != null && mesh.isValid();
            BlockDisplay box = r.parts.get(i);
            if (box != null) {
                if (meshVisible && views.mode(player.getUniqueId()) != ViewTracker.Mode.BOTH) player.hideEntity(this, box);
                else player.showEntity(this, box);
            }
            if (mesh != null) {
                if (meshVisible) player.showEntity(this, mesh); else player.hideEntity(this, mesh);
            }
        }
    }

    // ------------------------------------------------------------------ link
    private boolean connected() { return socket != null && socket.isConnected() && !socket.isClosed(); }

    private void close() {
        try { if (socket != null) socket.close(); } catch (IOException ignored) { }
        socket = null;
    }

    private void connect() {
        if (System.currentTimeMillis() - lastConnectTry < 3000) return;
        lastConnectTry = System.currentTimeMillis();
        try {
            Socket s = new Socket();
            s.connect(new InetSocketAddress(getConfig().getString("sim-host", "127.0.0.1"), getConfig().getInt("sim-port", 25690)), 500);
            s.setTcpNoDelay(true);
            s.setSoTimeout(getConfig().getInt("sim-timeout-ms", 10000));
            socket = s;
            in = new BufferedReader(new InputStreamReader(s.getInputStream(), StandardCharsets.UTF_8));
            out = new BufferedWriter(new OutputStreamWriter(s.getOutputStream(), StandardCharsets.UTF_8));
            JsonObject hello = new JsonObject();
            hello.addProperty("op", "hello");
            hello.addProperty("version", 3);
            JsonObject w = call(hello);
            if (w.get("version").getAsInt() != 3) throw new IOException("simulation protocol must be v3");
            bodyNames.clear();
            for (JsonElement e : w.getAsJsonArray("bodies")) bodyNames.add(e.getAsString());
            pelvisIndex = bodyNames.indexOf("pelvis");
            rightWristIndex = bodyNames.indexOf("right_wrist_yaw_link");
            double blockMetres = w.get("block_metres").getAsDouble();
            if (!Double.isFinite(blockMetres) || blockMetres <= 0 || pelvisIndex < 0)
                throw new IOException("invalid simulation body description or scale");
            meshScale = (float) (1 / blockMetres);
            boolean meshesFit = meshPack != null && "g1".equals(w.get("robot").getAsString())
                    && meshPack.links().keySet().equals(new java.util.HashSet<>(bodyNames));
            views.setPackKinds(meshesFit ? List.of("g1") : List.of());
            if (meshPack != null && !meshesFit) getLogger().warning("G1 mesh link names differ from the simulation; drawing blocks");
            shapes.clear();
            for (JsonElement e : w.getAsJsonArray("shapes")) {
                JsonArray a = e.getAsJsonArray();
                float[] f = new float[6];
                for (int i = 0; i < 6; i++) f[i] = a.get(i).getAsFloat();
                shapes.add(f);
            }
            getLogger().info("connected to the simulation: " + shapes.size() + " bodies per robot");
            if (meshesFit) getLogger().info("G1 meshes: " + meshScale + " blocks/metre (welcome.block_metres=" + blockMetres + ")");
            for (Map.Entry<Integer, Robot> e : robots.entrySet()) {
                clearDisplays(e.getValue());
                sendSpawn(e.getKey(), e.getValue());
                if (e.getValue().order != null) needs(send(e.getValue().order));
            }
        } catch (IOException | RuntimeException e) {
            close();
        }
    }

    private JsonObject call(JsonObject msg) throws IOException {
        out.write(GSON.toJson(msg));
        out.write('\n');
        out.flush();
        String line = in.readLine();
        if (line == null) throw new IOException("the simulation closed the link");
        return GSON.fromJson(line, JsonObject.class);
    }

    private JsonObject send(JsonObject msg) {
        if (!connected()) return null;
        try {
            return call(msg);
        } catch (IOException | RuntimeException e) {
            getLogger().warning("lost the simulation: " + e.getMessage());
            close();
            return null;
        }
    }

    // ------------------------------------------------------------------ every game tick
    private void tick() {
        if (!connected()) { connect(); return; }
        long t0 = System.nanoTime();
        Map<UUID, Entity> targets = new LinkedHashMap<>();
        for (Robot r : robots.values()) {
            for (UUID uuid : new UUID[] {r.follow, r.fight}) {
                Entity e0 = uuid != null ? Bukkit.getEntity(uuid) : null;
                if (e0 != null && e0.isValid() && !e0.isDead() && e0.getWorld() == r.world)
                    targets.put(uuid, e0);
            }
            if (r.world != null && r.inWorld) {
                Location rl = new Location(r.world, r.x, r.y, r.z);
                boolean inEnd = r.world.getEnvironment() == World.Environment.THE_END;
                int added = 0;
                for (Entity near : r.world.getNearbyEntities(rl, inEnd ? 64.0 : 18.0, inEnd ? 56.0 : 10.0, inEnd ? 64.0 : 18.0)) {
                    if (!near.isValid() || near.isDead()) continue;
                    if (near instanceof EnderDragon || near instanceof EnderCrystal) {
                        targets.putIfAbsent(near.getUniqueId(), near);
                        continue;
                    }
                    if (near instanceof LivingEntity le && !(le instanceof Player p && p.getGameMode() == org.bukkit.GameMode.SPECTATOR)) {
                        if (inEnd && near.getLocation().distanceSquared(rl) > 324.0) continue;
                        targets.putIfAbsent(le.getUniqueId(), le);
                        if (++added >= 12) break;
                    }
                }
            }
        }
        JsonArray entities = new JsonArray();
        for (Entity e : targets.values()) {
            JsonObject state = new JsonObject();
            state.addProperty("uuid", e.getUniqueId().toString());
            state.addProperty("type", e.getType().getKey().toString());
            Location at = e.getLocation();
            state.add("pos", xyz(at));
            Vector v = e.getVelocity(); // Bukkit velocity is blocks/tick; protocol is blocks/second.
            state.add("vel", array(v.getX() * 20, v.getY() * 20, v.getZ() * 20));
            state.addProperty("width", e.getWidth());
            state.addProperty("height", e.getHeight());
            state.addProperty("yaw", at.getYaw());
            state.addProperty("on_ground", e.isOnGround());
            ItemStack hand = (e instanceof LivingEntity le && le.getEquipment() != null) ? le.getEquipment().getItemInMainHand() : null;
            if (hand == null || hand.getType().isAir()) state.add("item", JsonNull.INSTANCE);
            else state.addProperty("item", hand.getType().getKey().toString());
            state.addProperty("blocking", e instanceof HumanEntity human && human.isBlocking());
            state.addProperty("sprinting", e instanceof Player player && player.isSprinting());
            entities.add(state);
        }
        JsonObject t = new JsonObject();
        t.addProperty("op", "tick");
        t.add("entities", entities);
        JsonObject poses = send(t);
        if (poses == null || !poses.has("robots")) return;
        for (JsonElement e : poses.getAsJsonArray("robots")) draw(e.getAsJsonObject());
        if (poses.has("hits")) for (JsonElement e : poses.getAsJsonArray("hits")) hit(e.getAsJsonObject());
        if (poses.has("moves")) for (JsonElement e : poses.getAsJsonArray("moves")) move(e.getAsJsonObject());
        if (poses.has("need")) for (JsonElement e : poses.getAsJsonArray("need")) sendBlocks(e.getAsJsonObject());
        tickMillis = 0.95 * tickMillis + 0.05 * (System.nanoTime() - t0) / 1e6;
    }

    /** A sparring partner the simulation moves (op "spar"): put it where the server says, facing the robot, and swing. */
    private void move(JsonObject m) {
        Entity e = Bukkit.getEntity(UUID.fromString(m.get("uuid").getAsString()));
        if (!(e instanceof LivingEntity mob) || mob.isDead()) return;
        JsonArray p = m.getAsJsonArray("pos");
        Location at = new Location(mob.getWorld(), p.get(0).getAsDouble(), p.get(1).getAsDouble(), p.get(2).getAsDouble(),
                m.get("yaw").getAsFloat(), 0f);
        mob.teleport(at);
        mob.setRotation(at.getYaw(), 0f);
        if (mob.getEquipment() != null) {
            Material weapon = Material.matchMaterial(m.get("item").getAsString());
            if (weapon != Material.IRON_SWORD && weapon != Material.IRON_AXE)
                throw new IllegalArgumentException("spar weapon must be an iron sword or axe");
            if (mob.getEquipment().getItemInMainHand().getType() != weapon)
                mob.getEquipment().setItemInMainHand(new ItemStack(weapon));
            if (m.get("shield").getAsBoolean()) {
                if (mob.getEquipment().getItemInOffHand().getType() != Material.SHIELD)
                    mob.getEquipment().setItemInOffHand(new ItemStack(Material.SHIELD));
                if (!mob.hasActiveItem() || mob.getActiveItemHand() != EquipmentSlot.OFF_HAND)
                    mob.startUsingItem(EquipmentSlot.OFF_HAND);
            } else {
                mob.clearActiveItem();
                mob.getEquipment().setItemInOffHand(null);
            }
        }
        if (m.get("swing").getAsBoolean()) {
            mob.swingMainHand();
            mob.getWorld().playSound(at, Sound.ENTITY_PLAYER_ATTACK_STRONG, 1f, 1f);
        }
    }

    private void hit(JsonObject h) {
        Robot r = robots.get(h.get("robot").getAsInt());
        Entity e = Bukkit.getEntity(UUID.fromString(h.get("target").getAsString()));
        if (r == null || r.hitbox == null || e == null || !e.isValid() || e.isDead() || e.getWorld() != r.world) return;
        if (e instanceof EnderCrystal crys) {
            Location loc = crys.getLocation();
            r.world.playSound(loc, Sound.ENTITY_GENERIC_EXPLODE, 1.5f, 1f);
            r.world.spawnParticle(Particle.EXPLOSION_EMITTER, loc, 1);
            crys.remove();
            return;
        }
        if (!(e instanceof LivingEntity target)) return;
        double dmg = h.get("damage").getAsDouble();
        if (target instanceof EnderDragon drag) {
            double before = drag.getHealth();
            DamageSource psrc = DamageSource.builder(DamageType.PLAYER_ATTACK).withCausingEntity(r.hitbox).withDirectEntity(r.hitbox).build();
            drag.damage(dmg, psrc);
            if (!drag.isDead() && drag.getHealth() >= before - 0.01) {
                drag.damage(dmg);
            }
            if (!drag.isDead() && drag.getHealth() >= before - 0.01) {
                drag.setHealth(Math.max(0.0, before - dmg));
            }
            r.world.playSound(drag.getLocation(), Sound.ENTITY_ENDER_DRAGON_HURT, 1.5f, 1f);
            r.world.spawnParticle(Particle.SWEEP_ATTACK, drag.getLocation().add(0, 2.0, 0), 3);
            return;
        }
        DamageSource source = DamageSource.builder(DamageType.MOB_ATTACK).withCausingEntity(r.hitbox).withDirectEntity(r.hitbox).build();
        target.damage(dmg, source);
        JsonArray kb = h.getAsJsonArray("knockback");
        target.setVelocity(target.getVelocity().add(new Vector(kb.get(0).getAsDouble() / 20, 0.1, kb.get(1).getAsDouble() / 20)));
        r.world.playSound(target.getLocation(), Sound.ENTITY_PLAYER_ATTACK_SWEEP, 1f, 1f);
        r.world.spawnParticle(Particle.SWEEP_ATTACK, target.getLocation().add(0, target.getHeight() * 0.7, 0), 1);
    }

    private void draw(JsonObject pose) {
        Robot r = robots.get(pose.get("id").getAsInt());
        if (r == null) return;
        if (pose.has("dead") && pose.get("dead").getAsBoolean()) {
            int id = pose.get("id").getAsInt();
            r.world.spawnParticle(Particle.SMOKE, new Location(r.world, r.x, r.y + 0.9, r.z), 25, 0.3, 0.6, 0.3, 0.02);
            Bukkit.broadcastMessage("[gameborn] robot " + id + " died");
            dispose(r);
            robots.remove(id);
            send(message("remove", id));
            return;
        }
        String error = pose.has("navigation_error") && !pose.get("navigation_error").isJsonNull() ? pose.get("navigation_error").getAsString() : null;
        if (error != null && !error.equals(r.navigationError)) getLogger().warning("robot " + pose.get("id") + ": " + error);
        r.navigationError = error;
        JsonArray pos = pose.getAsJsonArray("pos");
        r.x = pos.get(0).getAsDouble();
        r.y = pos.get(1).getAsDouble();
        r.z = pos.get(2).getAsDouble();
        r.yaw = pose.get("yaw").getAsDouble();
        r.fallen = pose.get("fallen").getAsBoolean();
        r.inWorld = true;
        long chunk = (((long) Math.floor(r.x / 16)) << 32) ^ (((long) Math.floor(r.z / 16)) & 0xffffffffL);
        if (chunk != r.chunk) {  // keep the robot's chunk loaded, or its parts vanish when no player is near
            if (r.ticket != null) r.ticket.removePluginChunkTicket(this);
            r.ticket = r.world.getChunkAt((int) Math.floor(r.x / 16), (int) Math.floor(r.z / 16));
            r.ticket.addPluginChunkTicket(this);
            r.chunk = chunk;
        }
        JsonArray bodies = pose.getAsJsonArray("bodies");
        JsonArray pelvis = bodies.get(pelvisIndex).getAsJsonArray();
        // Interaction locations are the bottom of the box; its centre follows the pelvis.
        Location boxAt = new Location(r.world, pelvis.get(0).getAsDouble(), pelvis.get(1).getAsDouble() - 0.9, pelvis.get(2).getAsDouble());
        if (r.hitbox == null || !r.hitbox.isValid()) {
            r.hitbox = r.world.spawn(boxAt, Interaction.class, e -> {
                e.setInteractionWidth(0.6f); e.setInteractionHeight(1.8f);
                e.setResponsive(true); e.setPersistent(false);
            });
        } else r.hitbox.teleport(boxAt);
        while (r.parts.size() < Math.min(bodies.size(), shapes.size())) r.parts.add(null);
        while (r.meshes.size() < r.parts.size()) { r.meshes.add(null); r.variants.add(-1); }
        boolean meshesWanted = r.world.getPlayers().stream().anyMatch(p -> views.meshes(p.getUniqueId(), "g1"));
        for (int i = 0; i < r.parts.size(); i++) {
            JsonArray b = bodies.get(i).getAsJsonArray();
            float[] sh = shapes.get(i);
            Quaternionf q = bodyRotation(b);
            Vector3f half = new Vector3f(sh[3], sh[5], sh[4]);
            Vector3f corner = new Vector3f(sh[0], sh[2], -sh[1]).sub(half);
            Transformation tf = new Transformation(q.transform(corner, new Vector3f()), q, new Vector3f(half).mul(2f), new Quaternionf());
            Location at = new Location(r.world, b.get(0).getAsDouble(), b.get(1).getAsDouble(), b.get(2).getAsDouble());
            BlockDisplay d = r.parts.get(i);
            if (d == null || !d.isValid()) {
                final int index = i;
                d = r.world.spawn(at, BlockDisplay.class, e -> {
                    e.setBlock((index % 2 == 0 ? Material.IRON_BLOCK : Material.SMOOTH_STONE).createBlockData());
                    e.setPersistent(false);
                    e.setVisibleByDefault(false);
                    e.addScoreboardTag("gameborn_box");
                    e.setTeleportDuration(1);
                    e.setInterpolationDuration(1);
                    e.setTransformation(tf);
                });
                r.parts.set(i, d);
            } else {
                d.teleport(at);
                d.setInterpolationDelay(0);
                d.setTransformation(tf);
            }
            ItemDisplay mesh = r.meshes.get(i);
            if (!meshesWanted) {
                if (mesh != null) mesh.remove();
                r.meshes.set(i, null);
                continue;
            }
            int variant = MeshVariant.choose(r.variants.get(i), meshPack.links().get(bodyNames.get(i)), q);
            // Pack vertices are already in the converted body frame. Its item definitions cancel
            // the 26.1.2 client's Ry(180) and T(-0.5): do not apply another half-turn here.
            Transformation mt = new Transformation(new Vector3f(), q, new Vector3f(meshScale), new Quaternionf());
            if (mesh == null || !mesh.isValid()) {
                ItemStack item = meshItem(i, variant);
                mesh = r.world.spawn(at, ItemDisplay.class, e -> {
                    e.setPersistent(false);
                    e.setVisibleByDefault(false);
                    e.addScoreboardTag("gameborn_mesh");
                    e.setItemDisplayTransform(ItemDisplay.ItemDisplayTransform.NONE);
                    e.setItemStack(item);
                    e.setTeleportDuration(1);
                    e.setInterpolationDuration(1);
                    e.setTransformation(mt);
                });
                r.meshes.set(i, mesh);
            } else {
                mesh.teleport(at);
                mesh.setInterpolationDelay(0);
                mesh.setTransformation(mt);
                if (variant != r.variants.get(i)) mesh.setItemStack(meshItem(i, variant));
            }
            r.variants.set(i, variant);
        }
        String swordItem = pose.has("sword_item") && !pose.get("sword_item").isJsonNull() ? pose.get("sword_item").getAsString() : null;
        drawSword(r, pose.has("sword") && pose.get("sword").isJsonArray() ? pose.getAsJsonArray("sword") : null, swordItem, bodies);
        drawHeldBlock(r, pose.has("held_block") && pose.get("held_block").isJsonObject() ? pose.getAsJsonObject("held_block") : null);
        for (Player p : r.world.getPlayers()) applyView(r, p);
    }

    private static Quaternionf bodyRotation(JsonArray b) {
        // simulation axes (x east, y north, z up) -> Minecraft (x east, y up, z south): (x, y, z) -> (x, z, -y)
        return new Quaternionf(b.get(4).getAsFloat(), b.get(6).getAsFloat(), -b.get(5).getAsFloat(), b.get(3).getAsFloat()).normalize();
    }

    private void drawSword(Robot r, JsonArray segment, String itemName, JsonArray bodies) {
        if (segment == null || rightWristIndex < 0 || rightWristIndex >= bodies.size()) {
            removeSword(r);
            return;
        }
        Material mat = itemName != null ? Material.matchMaterial(itemName) : Material.IRON_SWORD;
        if (mat == null || mat.isAir()) mat = Material.IRON_SWORD;
        final Material toolMat = mat;
        JsonArray palm = segment.get(0).getAsJsonArray();
        JsonArray tip = segment.get(1).getAsJsonArray();
        Location at = new Location(r.world, palm.get(0).getAsDouble(), palm.get(1).getAsDouble(), palm.get(2).getAsDouble());
        Vector3f blade = new Vector3f((float) (tip.get(0).getAsDouble() - at.getX()),
                (float) (tip.get(1).getAsDouble() - at.getY()), (float) (tip.get(2).getAsDouble() - at.getZ()));
        if (blade.length() < 1e-4f) {
            removeSword(r);
            return;
        }
        Transformation tf = swordTransformation(blade, bodyRotation(bodies.get(rightWristIndex).getAsJsonArray()));
        if (r.sword == null || !r.sword.isValid()) {
            r.sword = r.world.spawn(at, ItemDisplay.class, e -> {
                e.setPersistent(false);
                e.addScoreboardTag("gameborn_sword");
                e.setItemDisplayTransform(ItemDisplay.ItemDisplayTransform.NONE);
                e.setItemStack(new ItemStack(toolMat));
                e.setTeleportDuration(1);
                e.setInterpolationDuration(1);
                e.setTransformation(tf);
            });
            r.swordMat = toolMat;
        } else {
            if (r.swordMat != toolMat) {
                r.sword.setItemStack(new ItemStack(toolMat));
                r.swordMat = toolMat;
            }
            r.sword.teleport(at);
            r.sword.setInterpolationDelay(0);
            r.sword.setTransformation(tf);
        }
    }

    private void drawHeldBlock(Robot r, JsonObject hb) {
        if (hb == null) {
            removeHeldBlock(r);
            return;
        }
        Material mat = hb.has("item") ? Material.matchMaterial(hb.get("item").getAsString()) : null;
        if (mat == null || mat.isAir()) {
            removeHeldBlock(r);
            return;
        }
        final Material blockMat = mat;
        JsonArray pos = hb.getAsJsonArray("pos");
        JsonArray quat = hb.getAsJsonArray("quat");
        float sc = hb.has("scale") ? hb.get("scale").getAsFloat() : 0.42f;
        Location at = new Location(r.world, pos.get(0).getAsDouble(), pos.get(1).getAsDouble(), pos.get(2).getAsDouble());
        Quaternionf q = new Quaternionf(quat.get(1).getAsFloat(), quat.get(3).getAsFloat(), -quat.get(2).getAsFloat(), quat.get(0).getAsFloat()).normalize();
        Transformation tf = new Transformation(new Vector3f(), q, new Vector3f(sc), new Quaternionf());
        if (r.heldBlock == null || !r.heldBlock.isValid()) {
            r.heldBlock = r.world.spawn(at, ItemDisplay.class, e -> {
                e.setPersistent(false);
                e.addScoreboardTag("gameborn_held_block");
                e.setItemDisplayTransform(ItemDisplay.ItemDisplayTransform.NONE);
                e.setItemStack(new ItemStack(blockMat));
                e.setTeleportDuration(1);
                e.setInterpolationDuration(1);
                e.setTransformation(tf);
            });
            r.heldBlockMat = blockMat;
        } else {
            if (r.heldBlockMat != blockMat) {
                r.heldBlock.setItemStack(new ItemStack(blockMat));
                r.heldBlockMat = blockMat;
            }
            r.heldBlock.teleport(at);
            r.heldBlock.setInterpolationDelay(0);
            r.heldBlock.setTransformation(tf);
        }
    }

    private static void removeHeldBlock(Robot r) {
        if (r.heldBlock != null) r.heldBlock.remove();
        r.heldBlock = null;
        r.heldBlockMat = null;
    }

    static Transformation swordTransformation(Vector3f blade, Quaternionf wrist) {
        // Vanilla's centered 16x16 sprite has its grip at (2.5, 2.5) and its tip at (16, 16), in y-up pixels.
        // The client turns the item about local Y, so its drawn diagonal runs from (+X,-Y) towards (-X,+Y).
        float length = blade.length();
        float scale = length / ((float) Math.sqrt(2) * 13.5f / 16f);
        Vector3f wristForward = wrist.transform(new Vector3f(1, 0, 0));
        // Wrist +X/+Y (MuJoCo +X/+Z) spans the pitch swing plane. Align +X to the wire segment,
        // correcting for endpoint rounding, then lay the client's diagonal along +X.
        Quaternionf rotation = new Quaternionf().rotationTo(wristForward, new Vector3f(blade).div(length))
                .mul(wrist).rotateZ((float) (-3 * Math.PI / 4));
        // The display sits at the palm. Move the turned, scaled sprite so the grip lands at its origin.
        Vector3f grip = new Vector3f(5.5f / 16, -5.5f / 16, 0).mul(-scale);
        return new Transformation(rotation.transform(grip), rotation, new Vector3f(scale), new Quaternionf());
    }

    private static void removeSword(Robot r) {
        if (r.sword != null) r.sword.remove();
        r.sword = null;
        r.swordMat = null;
    }

    private ItemStack meshItem(int link, int variant) {
        ItemStack item = new ItemStack(Material.PAPER);
        var meta = item.getItemMeta();
        meta.setItemModel(new org.bukkit.NamespacedKey(MeshIds.NAMESPACE,
                MeshIds.variantPath("g1", bodyNames.get(link), variant)));
        item.setItemMeta(meta);
        return item;
    }

    // ------------------------------------------------------------------ blocks
    private void sendBlocks(JsonObject need) {
        World world = robots.values().stream().map(r -> r.world).findFirst().orElse(Bukkit.getWorlds().get(0));
        int x0 = need.get("x0").getAsInt(), y0 = need.get("y0").getAsInt(), z0 = need.get("z0").getAsInt();
        int sx = need.get("sx").getAsInt(), sy = need.get("sy").getAsInt(), sz = need.get("sz").getAsInt();
        Map<String, Integer> index = new HashMap<>();
        JsonArray palette = new JsonArray(), data = new JsonArray();
        for (int y = 0; y < sy; y++)
            for (int z = 0; z < sz; z++)
                for (int x = 0; x < sx; x++) {
                    int wy = y0 + y;
                    String s = wy < world.getMinHeight() || wy >= world.getMaxHeight() ? "minecraft:air"
                            : world.getBlockAt(x0 + x, wy, z0 + z).getBlockData().getAsString();
                    Integer i = index.get(s);
                    if (i == null) {
                        i = index.size();
                        index.put(s, i);
                        palette.add(blockJson(s));
                    }
                    data.add(i);
                }
        JsonObject m = new JsonObject();
        m.addProperty("op", "blocks");
        for (String k : new String[] {"x0", "y0", "z0", "sx", "sy", "sz"}) m.add(k, need.get(k));
        m.add("palette", palette);
        m.add("data", data);
        send(m);
    }

    /** "minecraft:oak_stairs[facing=north,half=bottom]" -> {"name": ..., "props": {...}} */
    static JsonObject blockJson(String s) {
        JsonObject o = new JsonObject(), props = new JsonObject();
        int b = s.indexOf('[');
        o.addProperty("name", b < 0 ? s : s.substring(0, b));
        if (b >= 0)
            for (String kv : s.substring(b + 1, s.length() - 1).split(",")) {
                int eq = kv.indexOf('=');
                if (eq > 0) props.addProperty(kv.substring(0, eq), kv.substring(eq + 1));
            }
        o.add("props", props);
        return o;
    }

    private void sendSet(Block b, String state) {
        if (robots.isEmpty()) return;
        JsonObject m = blockJson(state);
        m.addProperty("op", "set");
        m.addProperty("x", b.getX());
        m.addProperty("y", b.getY());
        m.addProperty("z", b.getZ());
        send(m);
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onPlace(BlockPlaceEvent e) { sendSet(e.getBlock(), e.getBlock().getBlockData().getAsString()); }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onBreak(BlockBreakEvent e) { sendSet(e.getBlock(), "minecraft:air"); }

    @EventHandler public void onJoin(PlayerJoinEvent e) { forgetPlayer(e.getPlayer()); }
    @EventHandler public void onQuit(PlayerQuitEvent e) { forgetPlayer(e.getPlayer()); }

    // Interaction entities do not take ordinary entity damage. Paper fires this before that check,
    // sometimes pre-cancelled (willAttack=false), so do not use ignoreCancelled=true here.
    @EventHandler(priority = EventPriority.HIGHEST)
    public void onAttack(PrePlayerAttackEntityEvent e) {
        if (!(e.getAttacked() instanceof Interaction) || (e.isCancelled() && e.willAttack())) return;
        for (Map.Entry<Integer, Robot> entry : robots.entrySet()) {
            if (entry.getValue().hitbox != e.getAttacked()) continue;
            Player p = e.getPlayer();
            double damage = p.getAttribute(Attribute.ATTACK_DAMAGE).getValue() * p.getAttackCooldown();
            Location from = p.getLocation();
            hurt(entry.getKey(), damage, from.getX(), from.getZ());
            p.resetCooldown();
            e.setCancelled(true);
            return;
        }
    }

    private JsonObject hurt(int id, double damage, double x, double z) {
        JsonObject m = message("hurt", id);
        m.addProperty("damage", damage); m.add("from", array(x, z));
        return send(m);
    }

    private void clearDisplays(Robot r) {
        removeSword(r);
        removeHeldBlock(r);
        r.parts.forEach(d -> { if (d != null) d.remove(); });
        r.meshes.forEach(d -> { if (d != null) d.remove(); });
        r.parts.clear(); r.meshes.clear(); r.variants.clear();
    }

    private void dispose(Robot r) {
        clearDisplays(r);
        if (r.hitbox != null) r.hitbox.remove();
        if (r.ticket != null) r.ticket.removePluginChunkTicket(this);
    }

    private static JsonArray array(double... values) {
        JsonArray a = new JsonArray();
        for (double v : values) {
            if (!Double.isFinite(v)) throw new IllegalArgumentException("coordinates must be finite");
            a.add(v);
        }
        return a;
    }

    private static JsonArray xyz(Location l) { return array(l.getX(), l.getY(), l.getZ()); }

    private static JsonObject message(String op, int id) {
        JsonObject m = new JsonObject(); m.addProperty("op", op); m.addProperty("id", id); return m;
    }

    private void needs(JsonObject reply) {
        if (reply != null && reply.has("need")) for (JsonElement e : reply.getAsJsonArray("need")) sendBlocks(e.getAsJsonObject());
    }

    private void order(CommandSender sender, int id, JsonObject m, UUID follow, UUID fight) {
        Robot r = robots.get(id);
        if (r == null) throw new IllegalArgumentException("no robot " + id);
        JsonObject reply = send(m);
        if (reply != null && "error".equals(reply.get("op").getAsString())) throw new IllegalArgumentException(reply.get("message").getAsString());
        r.order = m; r.follow = follow; r.fight = fight;
        needs(reply);
        sender.sendMessage("[gameborn] robot " + id + " " + m.get("op").getAsString() + (reply == null ? " (queued for simulation)" : ""));
    }

    // ------------------------------------------------------------------ commands
    private void sendSpawn(int id, Robot r) {
        JsonObject m = new JsonObject();
        m.addProperty("op", "spawn");
        m.addProperty("id", id);
        JsonArray p = new JsonArray();
        p.add(r.x);
        p.add(r.y);
        p.add(r.z);
        m.add("pos", p);
        m.addProperty("yaw", r.yaw);
        JsonObject reply = send(m);
        if (reply != null && reply.has("need")) for (JsonElement e : reply.getAsJsonArray("need")) sendBlocks(e.getAsJsonObject());
    }

    @Override public boolean onCommand(CommandSender sender, Command command, String label, String[] a) {
        if (a.length == 0) return false;
        try {
            switch (a[0]) {
                case "view" -> {
                    Player p = a.length > 2 ? Bukkit.getPlayerExact(a[2]) : sender instanceof Player player ? player : null;
                    if (p == null) throw new IllegalArgumentException("/gb view blocks|meshes|auto [player] (both: geometry check)");
                    ViewTracker.Mode mode = a.length == 1 ? views.mode(p.getUniqueId()) : ViewTracker.Mode.parse(a[1]);
                    if (mode == null) throw new IllegalArgumentException("/gb view blocks|meshes|auto [player] (both: geometry check)");
                    views.setMode(p.getUniqueId(), mode);
                    refreshView(p);
                    sender.sendMessage("[gameborn] view " + mode.name().toLowerCase(Locale.ROOT)
                            + ", pack " + (views.hasPack(p.getUniqueId()) ? "loaded" : "not loaded")
                            + (views.packHas("g1") ? "" : "; meshes unavailable, using blocks"));
                }
                case "spawn" -> {
                    Robot r = new Robot();
                    if (a.length >= 4) {
                        r.world = sender instanceof Player p ? p.getWorld() : Bukkit.getWorlds().get(0);
                        if (a.length >= 5) {
                            String wn = a[4].toLowerCase(Locale.ROOT);
                            World found = Bukkit.getWorld(a[4]);
                            if (found == null && wn.contains("nether")) {
                                found = Bukkit.getWorlds().stream().filter(w -> w.getEnvironment() == World.Environment.NETHER).findFirst().orElse(null);
                            } else if (found == null && wn.contains("end")) {
                                found = Bukkit.getWorlds().stream().filter(w -> w.getEnvironment() == World.Environment.THE_END).findFirst().orElse(null);
                            } else if (found == null && wn.contains("overworld")) {
                                found = Bukkit.getWorlds().stream().filter(w -> w.getEnvironment() == World.Environment.NORMAL).findFirst().orElse(null);
                            }
                            if (found != null) r.world = found;
                        }
                        r.x = Double.parseDouble(a[1]); r.y = Double.parseDouble(a[2]); r.z = Double.parseDouble(a[3]);
                    } else if (sender instanceof Player p) {
                        Location l = p.getLocation();
                        r.world = p.getWorld();
                        r.x = l.getBlockX() + 0.5 + 2 * -Math.sin(Math.toRadians(l.getYaw()));
                        r.z = l.getBlockZ() + 0.5 + 2 * Math.cos(Math.toRadians(l.getYaw()));
                        r.y = r.world.getHighestBlockYAt((int) Math.floor(r.x), (int) Math.floor(r.z)) + 1;
                    } else {
                        sender.sendMessage("from the console: /gb spawn <x> <y> <z>   (y = where its feet stand)");
                        return true;
                    }
                    int id = nextId++;
                    robots.put(id, r);
                    sendSpawn(id, r);
                    sender.sendMessage("[gameborn] robot " + id + " at " + fmt(r) + (connected() ? "" : " (waiting for the simulation)"));
                }
                case "remove" -> {
                    List<Integer> ids = a.length > 1 && !a[1].equals("all") ? List.of(Integer.parseInt(a[1])) : new ArrayList<>(robots.keySet());
                    for (int id : ids) {
                        Robot r = robots.remove(id);
                        if (r == null) continue;
                        dispose(r);
                        JsonObject m = new JsonObject();
                        m.addProperty("op", "remove");
                        m.addProperty("id", id);
                        send(m);
                    }
                    sender.sendMessage("[gameborn] removed " + ids.size());
                }
                case "walk" -> {
                    int id = Integer.parseInt(a[1]);
                    JsonObject m = message("cmd", id);
                    m.add("vel", array(Double.parseDouble(a[2]), Double.parseDouble(a[3])));
                    order(sender, id, m, null, null);
                }
                case "stop" -> {
                    int id = Integer.parseInt(a[1]);
                    order(sender, id, message("stop", id), null, null);
                }
                case "goto" -> {
                    int id = Integer.parseInt(a[1]);
                    JsonObject m = message("goto", id);
                    if (a[2].equals("me") && sender instanceof Player p) {
                        Robot r = robots.get(id);
                        if (r == null || p.getWorld() != r.world) throw new IllegalArgumentException("robot must be in your world");
                        m.add("target", xyz(p.getLocation()));
                    } else m.add("target", array(Double.parseDouble(a[2]), Double.parseDouble(a[3]), Double.parseDouble(a[4])));
                    order(sender, id, m, null, null);
                }
                case "follow" -> {
                    int id = Integer.parseInt(a[1]);
                    String who = a.length > 2 ? a[2] : sender instanceof Player p ? p.getName() : "";
                    Player target = who.equals("off") ? null : Bukkit.getPlayerExact(who);
                    if (!who.equals("off") && target == null) throw new IllegalArgumentException("player not found: " + who);
                    Robot r = robots.get(id);
                    if (target != null && (r == null || r.world != target.getWorld())) throw new IllegalArgumentException("target must be in the robot's world");
                    JsonObject m = message("follow", id);
                    UUID uuid = target == null ? null : target.getUniqueId();
                    if (uuid == null) m.add("target", JsonNull.INSTANCE); else m.addProperty("target", uuid.toString());
                    order(sender, id, m, uuid, null);
                }
                case "fight" -> {
                    int id = Integer.parseInt(a[1]);
                    String who = a[2];
                    LivingEntity target = null;
                    if (!who.equals("off")) {
                        List<Entity> selected = who.startsWith("@") ? Bukkit.selectEntities(sender, who)
                                : Bukkit.getPlayerExact(who) == null ? List.of() : List.of(Bukkit.getPlayerExact(who));
                        if (selected.size() != 1 || !(selected.getFirst() instanceof LivingEntity living))
                            throw new IllegalArgumentException("select exactly one living entity");
                        target = living;
                        Robot r = robots.get(id);
                        if (r == null || target.getWorld() != r.world) throw new IllegalArgumentException("target must be in the robot's world");
                    }
                    JsonObject m = message("fight", id);
                    UUID uuid = target == null ? null : target.getUniqueId();
                    if (uuid == null) m.add("target", JsonNull.INSTANCE); else m.addProperty("target", uuid.toString());
                    order(sender, id, m, null, uuid);
                }
                case "spar" -> {
                    // /gb spar <id> <player|selector|off> [skill 0..1] [habit]: a partner moved by training's Players
                    // opponent's rules; give it no AI so only the simulation moves it
                    int id = Integer.parseInt(a[1]);
                    String who = a[2];
                    LivingEntity target = null;
                    if (!who.equals("off")) {
                        List<Entity> selected = who.startsWith("@") ? Bukkit.selectEntities(sender, who)
                                : Bukkit.getPlayerExact(who) == null ? List.of() : List.of(Bukkit.getPlayerExact(who));
                        if (selected.size() != 1 || !(selected.getFirst() instanceof LivingEntity living))
                            throw new IllegalArgumentException("select exactly one living entity");
                        target = living;
                        Robot r = robots.get(id);
                        if (r == null || target.getWorld() != r.world) throw new IllegalArgumentException("target must be in the robot's world");
                    }
                    JsonObject m = message("spar", id);
                    UUID uuid = target == null ? null : target.getUniqueId();
                    if (uuid == null) m.add("target", JsonNull.INSTANCE); else m.addProperty("target", uuid.toString());
                    m.addProperty("skill", a.length > 3 ? Double.parseDouble(a[3]) : 0.4);
                    if (a.length > 4) m.addProperty("habit", a[4].toLowerCase(Locale.ROOT));
                    order(sender, id, m, null, uuid);
                }
                case "hurt" -> {
                    JsonObject reply = hurt(Integer.parseInt(a[1]), Double.parseDouble(a[2]), Double.parseDouble(a[3]), Double.parseDouble(a[4]));
                    if (reply == null) throw new IllegalArgumentException("simulation disconnected");
                    sender.sendMessage("[gameborn] " + reply);
                }
                case "list" -> {
                    sender.sendMessage("[gameborn] " + robots.size() + " robot(s), simulation " + (connected() ? "connected" : "NOT connected")
                            + String.format(", %.1f ms per tick", tickMillis));
                    for (Map.Entry<Integer, Robot> e : robots.entrySet()) {
                        Robot r = e.getValue();
                        sender.sendMessage("  #" + e.getKey() + " at " + fmt(r) + (r.inWorld ? "" : " (not in the world yet)")
                                + (r.fallen ? " FALLEN" : "") + ", " + r.parts.size() + " parts drawn");
                    }
                }
                default -> { return false; }
            }
        } catch (ArrayIndexOutOfBoundsException e) {
            return false;
        } catch (IllegalArgumentException e) {
            sender.sendMessage("[gameborn] " + e.getMessage());
        }
        return true;
    }

    private static String fmt(Robot r) { return String.format(Locale.ROOT, "%.2f %.2f %.2f", r.x, r.y, r.z); }
}
