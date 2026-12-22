package dev.gameborn;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;
import java.util.zip.ZipInputStream;

/** The existing mujocraft format-3 G1 pack; retain its namespace and baked item transformations. */
final class MeshPack {
    private final byte[] bytes;
    private final String sha1;
    private final Map<String, float[][]> links;

    private MeshPack(byte[] bytes, Map<String, float[][]> links) {
        this.bytes = bytes;
        this.links = Map.copyOf(links);
        try {
            sha1 = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-1").digest(bytes));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    static MeshPack load(Path path) throws IOException { return of(Files.readAllBytes(path)); }

    static MeshPack of(byte[] bytes) throws IOException {
        try (ZipInputStream zip = new ZipInputStream(new ByteArrayInputStream(bytes), StandardCharsets.UTF_8)) {
            for (var e = zip.getNextEntry(); e != null; e = zip.getNextEntry()) {
                if (!e.getName().equals("mujocraft-index.json")) continue;
                byte[] index = zip.readNBytes((4 << 20) + 1);
                if (index.length > 4 << 20) throw new IOException("mesh index is too large");
                JsonObject root = JsonParser.parseString(new String(index, StandardCharsets.UTF_8)).getAsJsonObject();
                if (root.get("format").getAsDouble() != 3) throw new IOException("mesh index must be format 3");
                JsonObject entries = root.getAsJsonObject("kinds").getAsJsonObject("g1").getAsJsonObject("links");
                Map<String, float[][]> links = new LinkedHashMap<>();
                for (Map.Entry<String, JsonElement> link : entries.entrySet()) {
                    var lit = link.getValue().getAsJsonObject().getAsJsonArray("lit");
                    if (lit.size() != 6) throw new IOException(link.getKey() + ": expected six lighting variants");
                    float[][] vectors = new float[6][3];
                    for (int i = 0; i < 6; i++) {
                        var v = lit.get(i).getAsJsonArray();
                        if (v.size() != 3) throw new IOException("invalid lit direction");
                        float norm = 0;
                        for (int j = 0; j < 3; j++) {
                            vectors[i][j] = v.get(j).getAsFloat();
                            norm += vectors[i][j] * vectors[i][j];
                        }
                        if (!Float.isFinite(norm) || Math.abs(norm - 1) > 0.01f)
                            throw new IOException("lit direction must be a unit vector");
                    }
                    links.put(link.getKey(), vectors);
                }
                if (links.isEmpty()) throw new IOException("no G1 links in the pack");
                return new MeshPack(bytes, links);
            }
        } catch (RuntimeException e) {
            throw new IOException("invalid mesh index", e);
        }
        throw new IOException("pack has no mujocraft-index.json");
    }

    byte[] bytes() { return bytes; }
    String sha1Hex() { return sha1; }
    Map<String, float[][]> links() { return links; }
    String urlPath() { return "/" + sha1 + ".zip"; }
    UUID id() { return UUID.nameUUIDFromBytes(("gameborn-meshes:" + sha1).getBytes(StandardCharsets.UTF_8)); }
}
