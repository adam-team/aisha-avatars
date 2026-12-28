"""Dense look at one candidate: every frame through the hand detector, one picture a second, and every moment when a hand comes up."""
import sys, json, subprocess, numpy as np, cv2, os
from lib import *; from detect import Detect
name,a,b=sys.argv[1].split(":"); a=float(a); b=float(b); W,H=1920,1080; N=round((b-a)*25)
p=subprocess.Popen(["ffmpeg","-v","error",*NET,"-ss",f"{max(a-.02,0):.3f}","-i",href(CAM[name]),"-an","-frames:v",str(N),"-vf","scale=in_color_matrix=bt709","-f","rawvideo","-pix_fmt","rgb24","-"],stdout=subprocess.PIPE,bufsize=W*H*6)
D=Detect(); R=[]; T=[]; U=[]; lastu=-9
for j in range(N):
    q=p.stdout.read(W*H*3)
    if len(q)<W*H*3: break
    f=np.frombuffer(q,np.uint8).reshape(H,W,3); d=D(f,j*40); r=dict(t=round(a+j/25,2),hands=[[round(v) for v in h] for h in d["hands"]],wr=[[round(v[0]),round(v[1]),round(v[2],2)] for v in d.get("wr",[])])
    if "box" in d: r["box"]=[round(float(v)) for v in d["box"]]
    for k in ("yaw","pitch","ex","ey","blink","smile","jaw","sh"):
        if k in d: r[k]=round(d[k],3)
    R.append(r); cx=int(np.clip(D.cx-340,0,W-680)); up=False
    if "box" in r:
        x0,y0,x1,y1=r["box"]; m=min([h[1] for h in r["hands"]]+[w[1] for w in r["wr"] if w[2]>.5]+[1080]); up=(m-y1)/(y1-y0)<.7
    if j%25==0 or (up and j-lastu>=3 and len(U)<96):
        t=cv2.resize(f[:,cx:cx+680],(242,384),interpolation=cv2.INTER_AREA).copy()
        cv2.putText(t,f"{a+j/25:.1f}",(6,24),0,.7,(255,255,0),2)
        if j%25==0: T.append(t)
        if up and j-lastu>=3: U.append(t); lastu=j
os.makedirs("o",exist_ok=True); n=f"o/{name}_{a:.0f}"; json.dump(R,open(n+".json","w")); print("frames",len(R),"of",N,"raised-hand pictures",len(U)); assert len(R)==N
def sheet(L,tag):
    while L and len(L)%12: L.append(L[0]*0)
    for i in range(0,len(L),48): cv2.imwrite(f"{n}_{tag}{i//48}.jpg",cv2.cvtColor(np.vstack([np.hstack(L[k:k+12]) for k in range(i,min(i+48,len(L)),12)]),cv2.COLOR_RGB2BGR),[1,85])
sheet(T,"sec"); sheet(U,"up")
