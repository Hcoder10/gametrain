"""Download Minecraft's block and item tables (PrismarineJS/minecraft-data, MIT) into assets/mcdata/<version>."""
import sys
import urllib.request

from gameborn.mc.data import FILES, URL, VERSION
from gameborn.spec import ASSETS

version = sys.argv[1] if len(sys.argv) > 1 else VERSION
out = ASSETS / "mcdata" / version
out.mkdir(parents=True, exist_ok=True)
for name in FILES:
    url = URL.format(version=version, name=name)
    print("fetching", url)
    urllib.request.urlretrieve(url, out / f"{name}.json")
print("done:", out)
