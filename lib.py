"""Read the source files by link (link comes from the environment), by time range only."""
import json, os, time, urllib.request, urllib.parse as up
KEY=os.environ["DISK_KEY"]
CAM={"C0001":"/1/C0001.MP4","C0002":"/1/C0002.MP4","C0018":"/2/C0018.MP4","C0019":"/2/C0019.MP4","C0020":"/2/C0020.MP4"}
MIC={"1255":"/звук с микрофона/1255 - 29 Nov 2026/Stereo Mix.wav","1256":"/звук с микрофона/1256 - 29 Nov 2026/Stereo Mix.wav","1257":"/звук с микрофона/1257 - 29 Nov 2026/Stereo Mix.wav"}
NET=["-reconnect","1","-reconnect_streamed","1","-reconnect_on_network_error","1","-reconnect_delay_max","20"]
def href(path):
    q=up.urlencode({"public_key":KEY,"path":path})
    for k in range(6):
        try: return json.load(urllib.request.urlopen("https://cloud-api.yandex.net/v1/disk/public/resources/download?"+q,timeout=60))["href"]
        except Exception as e: print("retry",type(e).__name__,flush=True); time.sleep(5*(k+1))
    raise SystemExit("disk not reachable")
