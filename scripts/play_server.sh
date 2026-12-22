#!/bin/bash
# A Minecraft server to play with the robots (run on the rig, in tmux): Paper with the gameborn plugin, a normal world,
# and the simulation server with a parkour and an arena checkpoint. Private to the tailnet (offline mode); everyone
# who joins is made an operator so they can use /gb.
#   bash scripts/play_server.sh <parkour checkpoint> <arena checkpoint> [port]
# Join at <your-server-ip>:<port> (default 25710) with a 26.1.2 client.
set -u
cd "$(dirname "$0")/.."
PARKOUR=$1 ARENA=$2 PORT=${3:-25710}
RCON=$((PORT + 10000)) SIM=$((PORT - 17))
SERVER=~/gb-play-server
JAVA=~/opt/jdk25/bin/java
PY=~/gameborn/.venv/bin/python
JAR=${JAR:-$HOME/gb-link/plugin/build/libs/gameborn.jar}
if [ ! -d $SERVER ]; then
  mkdir -p $SERVER
  # the server files without the old world; keep cache/ (Paper's patched jar: the rig cannot download it)
  (cd ~/gameborn-dev/out/server && tar cf - --exclude='./world*' --exclude='./logs' .) | (cd $SERVER && tar xf -)
fi
mkdir -p $SERVER/plugins/gameborn ckpt
rm -f $SERVER/plugins/gameborn*.jar
cp $JAR $SERVER/plugins/gameborn.jar
if [ -f "$HOME/gb-assets/g1-meshes.zip" ]; then
  cp "$HOME/gb-assets/g1-meshes.zip" "$SERVER/plugins/gameborn/g1-meshes.zip"
fi
printf "sim-host: 127.0.0.1\nsim-port: %s\n" $SIM > $SERVER/plugins/gameborn/config.yml
set_prop() { grep -q "^$1=" $SERVER/server.properties && sed -i "s|^$1=.*|$1=$2|" $SERVER/server.properties || echo "$1=$2" >> $SERVER/server.properties; }
set_prop server-port $PORT; set_prop rcon.port $RCON; set_prop enable-rcon true; set_prop rcon.password gbtest
set_prop online-mode false; set_prop level-type minecraft\\:normal; set_prop motd "gameborn: G1 robots (/gb help)"
set_prop spawn-protection 0; set_prop broadcast-rcon-to-ops false
set_prop server-ip ""  # listen on every address (the dev server's copy pinned 127.0.0.1: nobody could join)
cp "$PARKOUR" ckpt/play_parkour.pt
cp "$ARENA" ckpt/play_arena.pt
CUDA_VISIBLE_DEVICES= PYTHONPATH=. taskset -c 48-63 $PY -m gameborn.server --parkour ckpt/play_parkour.pt --arena ckpt/play_arena.pt \
  --port $SIM > /tmp/gb_play_sim.log 2>&1 &
SIMPID=$!
# make everyone who joins an operator (a private server on the tailnet)
(
  sleep 60
  while kill -0 $SIMPID 2>/dev/null; do
    for p in $(taskset -c 48-63 $PY scripts/rcon.py --port $RCON --password gbtest list 2>/dev/null | sed -n 's/.*online: *//p' | tr ',' ' '); do
      taskset -c 48-63 $PY scripts/rcon.py --port $RCON --password gbtest "op $p" > /dev/null 2>&1
    done
    sleep 10
  done
) &
OPPID=$!
cd $SERVER && CUDA_VISIBLE_DEVICES= taskset -c 48-63 $JAVA -Xmx4G -jar paper-*.jar --nogui
kill $SIMPID $OPPID 2>/dev/null
