package dev.gameborn;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.List;
import java.util.UUID;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;
import org.joml.Quaternionf;
import org.joml.Vector3f;

/** Exercise pack bytes/hash/HTTP, per-player fallback and lighting hysteresis without a server. */
public final class MeshChecks {
    private static void check(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }

    private static byte[] zip(String index) throws IOException {
        var bytes = new ByteArrayOutputStream();
        try (var zip = new ZipOutputStream(bytes)) {
            zip.putNextEntry(new ZipEntry("mujocraft-index.json"));
            zip.write(index.getBytes(StandardCharsets.UTF_8));
            zip.closeEntry();
        }
        return bytes.toByteArray();
    }

    public static void main(String[] args) throws Exception {
        String index = """
            {"format":3,"kinds":{"g1":{"links":{"pelvis":{"size_m":0.2,
            "lit":[[0,1,0],[0,-1,0],[1,0,0],[-1,0,0],[0,0,-1],[0,0,1]]}}}}}
            """;
        MeshPack pack = MeshPack.of(zip(index));
        check(pack.links().size() == 1, "index links");
        check(pack.sha1Hex().equals(java.util.HexFormat.of().formatHex(
                java.security.MessageDigest.getInstance("SHA-1").digest(pack.bytes()))), "hash describes served bytes");
        check(pack.id().equals(MeshPack.of(pack.bytes()).id()), "stable pack id");
        for (String invalid : List.of("{}", index.replace("\"format\":3", "\"format\":2"),
                index.replace("[0,1,0]", "[0,2,0]"), index.replace("[0,1,0]", "[0,1]"))) {
            try { MeshPack.of(zip(invalid)); throw new AssertionError("accepted malformed pack"); }
            catch (IOException expected) { }
        }
        try { MeshPack.of(new byte[0]); throw new AssertionError("accepted missing index"); }
        catch (IOException expected) { }

        PackServer server = PackServer.start("127.0.0.1", 0, pack);
        try (HttpClient client = HttpClient.newHttpClient()) {
            URI url = URI.create("http://127.0.0.1:" + server.port() + pack.urlPath());
            var response = client.send(HttpRequest.newBuilder(url).GET().build(), HttpResponse.BodyHandlers.ofByteArray());
            check(response.statusCode() == 200 && Arrays.equals(response.body(), pack.bytes()), "HTTP zip");
            var head = client.send(HttpRequest.newBuilder(url).method("HEAD", HttpRequest.BodyPublishers.noBody()).build(),
                    HttpResponse.BodyHandlers.ofByteArray());
            check(head.statusCode() == 200 && head.body().length == 0 && head.headers().firstValueAsLong("Content-Length")
                    .orElse(-1) == pack.bytes().length, "HTTP HEAD");
            check(client.send(HttpRequest.newBuilder(url.resolve("/missing.zip")).GET().build(),
                    HttpResponse.BodyHandlers.discarding()).statusCode() == 404, "HTTP unknown path");
        } finally { server.stop(); }

        ViewTracker views = new ViewTracker();
        UUID a = UUID.randomUUID(), b = UUID.randomUUID();
        views.setPackKinds(List.of("g1"));
        check(!views.meshes(a, "g1"), "join starts with blocks");
        views.packStatus(a, "ACCEPTED");
        views.packStatus(a, "DOWNLOADED");
        check(!views.meshes(a, "g1"), "wait until reload completes");
        views.packStatus(a, "SUCCESSFULLY_LOADED");
        check(views.meshes(a, "g1") && !views.meshes(b, "g1"), "per-player acceptance");
        views.setMode(a, ViewTracker.Mode.BLOCKS);
        check(!views.meshes(a, "g1"), "blocks override loaded pack");
        views.setMode(a, ViewTracker.Mode.AUTO);
        for (String failure : List.of("DECLINED", "FAILED_DOWNLOAD", "FAILED_RELOAD", "INVALID_URL", "DISCARDED")) {
            views.packStatus(a, "SUCCESSFULLY_LOADED");
            views.packStatus(a, failure);
            check(!views.meshes(a, "g1"), "failure falls back: " + failure);
        }
        views.setMode(a, ViewTracker.Mode.MESHES);
        check(views.meshes(a, "g1"), "explicit mesh override");
        views.setPackKinds(List.of());
        check(!views.meshes(a, "g1"), "missing pack still falls back");
        views.forget(a);
        check(views.mode(a) == ViewTracker.Mode.AUTO && !views.hasPack(a), "rejoin forgets overrides");

        float[][] lit = pack.links().get("pelvis");
        check(MeshVariant.choose(-1, lit, new Quaternionf()) == 0, "standing light");
        check(MeshVariant.choose(0, lit, new Quaternionf().rotationX((float) Math.PI)) == 1, "upside-down light");
        check(MeshVariant.choose(0, lit, new Quaternionf().rotationZ((float) Math.PI / 2)) == 2, "sideways light");
        check(MeshVariant.choose(0, lit, new Quaternionf().rotationZ((float) Math.toRadians(50))) == 0, "full-brightness hysteresis");
        check(MeshVariant.choose(0, lit, new Quaternionf().rotationZ((float) Math.toRadians(60))) == 2, "switch when clearly better");
        check(MeshIds.variantPath("g1", "left_ankle_roll_link", 5).equals("g1/left_ankle_roll_link/5"), "model path");
        System.out.println("Mesh checks passed: pack validation/hash, HTTP GET/HEAD/404, per-player fallback, lighting variants.");

        // Verify what the client actually draws from the vanilla sprite points after its local Y half-turn.
        Quaternionf wrist = new Quaternionf().rotateXYZ(0.7f, -0.6f, 0.4f);
        Vector3f blade = wrist.transform(new Vector3f(0.751f, 0, 0)).add(0.00003f, -0.00005f, 0.00002f);
        var sword = GamebornPlugin.swordTransformation(blade, wrist);
        Quaternionf drawn = new Quaternionf(sword.getLeftRotation()).rotateY((float) Math.PI);
        Vector3f grip = drawn.transform(new Vector3f(-5.5f / 16, -5.5f / 16, 0).mul(sword.getScale()))
                .add(sword.getTranslation());
        Vector3f tip = drawn.transform(new Vector3f(0.5f, 0.5f, 0).mul(sword.getScale())).add(sword.getTranslation());
        check(grip.length() < 1e-5f && tip.distance(blade) < 1e-5f, "sword grip and tip map to the wire segment");
        Vector3f planeNormal = drawn.transform(new Vector3f(0, 0, 1));
        check(Math.abs(planeNormal.dot(wrist.transform(new Vector3f(0, 0, 1)))) > 0.9999f, "sword follows the wrist pitch plane");
        System.out.println("Sword checks passed: grip, tip and blade plane after the client half-turn.");
    }
}
