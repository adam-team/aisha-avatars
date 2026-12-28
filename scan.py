"""Look through one stretch of a source at 5 frames a second."""
import sys, json, subprocess, numpy as np, cv2, os
from lib import *; from detect import Detect
name,a,b=sys.argv[1].split(":"); a=int(a); b=int(b); W,H=1920,1080; FPS=5
u=href(CAM[name]); print(subprocess.run(["ffprobe","-v","error","-show_entries","stream=codec_name,width,height,pix_fmt,r_frame_rate,bit_rate,color_space,color_transfer,sample_rate,channels:format=duration","-of","compact",u],capture_output=True,text=True).stdout)
p=subprocess.Popen(["ffmpeg","-v","error",*NET,"-ss",str(a),"-t",str(b-a),"-i",u,"-an","-vf",f"fps={FPS}:round=down,scale=in_color_matrix=bt709","-f","rawvideo","-pix_fmt","rgb24","-"],stdout=subprocess.PIPE,bufsize=W*H*3*2)
D=Detect(); out=[]; tiles=[]; i=0
while True:
    q=p.stdout.read(W*H*3)
    if len(q)<W*H*3: break
    f=np.frombuffer(q,np.uint8).reshape(H,W,3); d=D(f,i*200); r=dict(t=a+i/FPS)
    if "pts" in d: r["box"]=[round(float(v)) for v in d["box"]]; g=cv2.cvtColor(f[max(r["box"][1],0):r["box"][3],max(r["box"][0],0):r["box"][2]],cv2.COLOR_RGB2GRAY); r["sharp"]=round(float(cv2.Laplacian(g,cv2.CV_64F).var()),1) if g.size else 0
    for k in ("yaw","pitch","ex","ey","blink","smile","jaw","brow","sh"):
        if k in d: r[k]=round(d[k],3)
    r["hands"]=[[round(v) for v in h] for h in d["hands"]]; r["wr"]=[[round(v[0]),round(v[1]),round(v[2],2)] for v in d.get("wr",[])]; out.append(r)
    if i%(20*FPS)==0:
        t=cv2.resize(f,(480,270),interpolation=cv2.INTER_AREA).copy(); cv2.putText(t,f"{name} {a+i//FPS}",(6,20),0,.6,(255,255,0),2); tiles.append(t)
    i+=1
print("samples",len(out),"expected",(b-a)*FPS); assert out; os.makedirs("o",exist_ok=True); n=f"o/{name}_{a:05d}"
json.dump(out,open(n+".json","w"))
while len(tiles)%6: tiles.append(tiles[0]*0)
cv2.imwrite(n+".jpg",cv2.cvtColor(np.vstack([np.hstack(tiles[j:j+6]) for j in range(0,len(tiles),6)]),cv2.COLOR_RGB2BGR),[1,85])
