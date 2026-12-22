package dev.gameborn;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Serves one resource pack over HTTP so that players' clients can download it: GET {@code /<sha1>.zip}
 * answers with the zip, everything else with 404. No Bukkit types.
 */
public final class PackServer {
    private final HttpServer server;
    private final ExecutorService workers;

    private PackServer(HttpServer server, ExecutorService workers) {
        this.server = server;
        this.workers = workers;
    }

    /** Binds and starts serving. Port 0 picks a free port ({@link #port()}). */
    public static PackServer start(String bind, int port, MeshPack pack) throws IOException {
        InetSocketAddress address = bind == null || bind.isEmpty() || bind.equals("0.0.0.0")
                ? new InetSocketAddress(port) : new InetSocketAddress(bind, port);
        if (address.isUnresolved()) throw new IOException("cannot resolve the bind address '" + bind + "'");
        HttpServer server = HttpServer.create(address, 0);
        AtomicInteger n = new AtomicInteger();
        ExecutorService workers = Executors.newFixedThreadPool(4, r -> {
            Thread t = new Thread(r, "gameborn-pack-http-" + n.incrementAndGet());
            t.setDaemon(true);
            return t;
        });
        String path = pack.urlPath();
        byte[] body = pack.bytes();
        server.createContext("/", exchange -> {
            try (exchange) {
                serve(exchange, path, body);
            }
        });
        server.setExecutor(workers);
        server.start();
        return new PackServer(server, workers);
    }

    private static void serve(HttpExchange exchange, String path, byte[] body) throws IOException {
        String method = exchange.getRequestMethod();
        boolean head = method.equals("HEAD");
        if (!path.equals(exchange.getRequestURI().getPath()) || !(head || method.equals("GET"))) {
            exchange.sendResponseHeaders(404, -1);
            return;
        }
        exchange.getResponseHeaders().set("Content-Type", "application/zip");
        if (head) {
            exchange.getResponseHeaders().set("Content-Length", Integer.toString(body.length));
            exchange.sendResponseHeaders(200, -1);
            return;
        }
        exchange.sendResponseHeaders(200, body.length); // a fixed length: sent as Content-Length
        try (OutputStream out = exchange.getResponseBody()) {
            out.write(body);
        }
    }

    public int port() {
        return server.getAddress().getPort();
    }

    public void stop() {
        server.stop(0);
        workers.shutdownNow();
    }
}
