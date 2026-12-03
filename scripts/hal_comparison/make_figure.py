"""TikZ source of Fig. 10 (excess HAL hardware complexity per code)."""
import sys
import pandas as pd, numpy as np
df=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else "data/hal_comparison/hal_runs.csv"); df=df[df.ok==True].copy(); df["hc"]=pd.to_numeric(df.hardware_complexity)
order=[("gt2","BB","$[[18,4,4]]$"),("gt15","BB","$[[72,8,8]]$"),("gt32","BB","$[[144,12,12]]$"),
       ("rad2_3","Radial","$[[24,2]]$"),("rad2_4","Radial","$[[32,2]]$"),("rad3_3","Radial","$[[54,8]]$"),
       ("qtD4_3","qTanner","$[[36,8,3]]$"),("qtD6_3","qTanner","$n=54$"),("qtD8_3","qTanner","$n=72$")]
series=[("hal_default","halgray"),("b1_spectral","tspec"),("b1_mds","tmds"),("b1_spring","tspring")]
H=4.6; YMAX=1.5; Y=lambda v: v/YMAX*H; G=1.6; bw=0.33; gap=0.035
L=[r"\definecolor{halgray}{HTML}{9AA3AE}\definecolor{tspec}{HTML}{0E8C8C}\definecolor{tmds}{HTML}{6CC3BD}\definecolor{tspring}{HTML}{075454}\definecolor{gridgray}{HTML}{E6E6E6}",
   r"\begin{tikzpicture}[font=\footnotesize]"]
W=G*len(order)
for t in np.arange(0,YMAX+1e-9,0.2):
    L.append(rf"\draw[gridgray,line width=0.4pt] (0,{Y(t):.3f}) -- ({W:.3f},{Y(t):.3f});")
    L.append(rf"\node[left,text=black!70] at (0,{Y(t):.3f}) {{{t:.1f}}};")
L.append(rf"\draw[black!80,line width=0.5pt] (0,0) -- ({W:.3f},0);")
for xb in (3,6):
    L.append(rf"\draw[black!35,dashed,line width=0.4pt] ({G*xb:.3f},-0.6) -- ({G*xb:.3f},{H:.3f});")
L.append(rf"\node[rotate=90,align=center] at (-1.05,{H/2:.3f}) {{Excess hardware complexity\\ $C_{{\mathrm{{hw}}}}-1$ (surface code $=0$)}};")
n=len(series); tot=n*bw+(n-1)*gap
for i,(k,fam,par) in enumerate(order):
    d=df[df.key==k]; cx=G*(i+0.5)
    for j,(m,col) in enumerate(series):
        v=d[d.method==m].hc-1
        x=cx-tot/2+bw/2+j*(bw+gap)
        L.append(rf"\fill[{col}] ({x-bw/2:.3f},0) rectangle ({x+bw/2:.3f},{Y(v.mean()):.3f});")
        if len(v)>1:
            lo,hi=v.min(),v.max()
            L.append(rf"\draw[black!65,line width=0.45pt] ({x:.3f},{Y(lo):.3f}) -- ({x:.3f},{Y(hi):.3f}) ({x-0.06:.3f},{Y(lo):.3f}) -- ({x+0.06:.3f},{Y(lo):.3f}) ({x-0.06:.3f},{Y(hi):.3f}) -- ({x+0.06:.3f},{Y(hi):.3f});")
    L.append(rf"\node[below,align=center,font=\scriptsize] at ({cx:.3f},-0.05) {{{fam}\\{par}}};")
ly=H+0.35
leg=[("halgray","HAL default placement",0.2),("tspec","Ours: spectral",4.3),("tmds","Ours: MDS",7.0),("tspring","Ours: spring",9.4)]
for col,txt,x in leg:
    L.append(rf"\fill[{col}] ({x:.2f},{ly-0.1:.3f}) rectangle ({x+0.3:.2f},{ly+0.1:.3f}); \node[right] at ({x+0.35:.2f},{ly:.3f}) {{{txt}}};")
L.append(r"\end{tikzpicture}")
open(sys.argv[2] if len(sys.argv)>2 else "fig_hal.tex","w").write("\n".join(L)); print("ok")
