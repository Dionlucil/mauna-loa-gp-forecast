import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs("cards",exist_ok=True)
NAVY="#111b2e"; BG="#f7f8fc"; INK="#1c2942"; GREY="#5b6b87"; OR="#e2552f"; BL="#2c6fbb"; SL="#7a8aa6"; GD="#c9a227"; TL="#2a9d8f"
SRC="Data: NOAA GML, Mauna Loa monthly mean CO2, Mar 1958 to Oct 2026 (824 months)"
def T(f,x,y,s,size,c=INK,w="normal",ha="left"):
    f.text(x/1080,1-y/1080,s,fontsize=size*0.98,color=c,fontweight=w,ha=ha,va="center",linespacing=1.55)
def card(n,title,sub):
    f=plt.figure(figsize=(10.8,10.8),dpi=100,facecolor=BG)
    f.add_artist(Rectangle((0,1-38/1080),1,38/1080,color=NAVY,transform=f.transFigure))
    T(f,65,110,title,29,NAVY,"bold"); T(f,65,200,sub,17.5,GREY)
    T(f,65,1032,SRC,12,GREY); T(f,1015,1032,f"{n}/4",12.5,GREY,ha="right")
    return f
def save(f,name):
    f.savefig("cards/"+name+".png",dpi=100,facecolor=BG); plt.close(f)
    Image.open("cards/"+name+".png").convert("RGB").save("cards/"+name+".jpg",quality=95)
def axes(f,r):
    a=f.add_axes(r,facecolor=BG); a.spines[["top","right"]].set_visible(False); a.tick_params(labelsize=13); return a
d=pd.read_csv("data/co2_mm_mlo.csv",comment="#",header=0,names="year month t co2 deseason ndays sdev unc".split())
tab=pd.read_csv("results_summary.csv",index_col=0); per=pd.read_csv("results_by_origin.csv",index_col=0); cov=pd.read_csv("results_coverage.csv",index_col=0)
R=pd.read_csv("forecast_errors_long.csv"); cv=R[R.sd.notna()].groupby("model").apply(lambda g:(g.err.abs()<=1.96*g.sd).mean())
order=["seasonal naive + drift","harmonic regression","GP, raw series","GP on quadratic residuals"]
cols=dict(zip(order,[GD,BL,TL,OR]))

f=card(1,"Can a Gaussian process forecast\nCO2 better than a trend plus harmonics?","Monthly CO2 at Mauna Loa, 1958 to 2026. Forecasts 36 months ahead, scored on held-out months.")
for x,big,small in [(65,"432.3","ppm, the highest\nmonthly value"),(385,"0.77 to 2.38","ppm per year,\n1960s vs 2010s"),(735,"6.3 ppm","seasonal swing,\npeak May, trough Oct")]:
    T(f,x,330,big,34,OR,"bold"); T(f,x,415,small,16,INK)
a=axes(f,[0.12,0.2,0.82,0.30]); a.plot(d.t,d.co2,color=NAVY,lw=1.3); a.set_ylabel("CO2 (ppm)",fontsize=13); a.set_xlabel("year",fontsize=13)
T(f,65,975,"Eleven forecast cut-offs, four methods, one error measure.",17.5)
save(f,"card1_question")

f=card(2,"Method and equations","Gaussian process regression with a yearly periodic kernel.")
def H(y,s_): T(f,65,y,s_,19.5,OR,"bold")
H(250,"Posterior mean and covariance"); T(f,65,325,r"$\mu_*=K_*^{\top}(K+\sigma_n^2I)^{-1}y,\quad \Sigma_*=K_{**}-K_*^{\top}(K+\sigma_n^2I)^{-1}K_*$",20)
H(410,"Hyperparameters by marginal likelihood"); T(f,65,485,r"$\log p(y|t)=-\frac{1}{2}y^{\top}(K+\sigma_n^2I)^{-1}y-\frac{1}{2}\log|K+\sigma_n^2I|-\frac{n}{2}\log 2\pi$",20)
H(570,"Kernel: long-term + yearly periodic + irregular + noise"); T(f,65,650,r"$k(\tau)=\theta_1^2e^{-\tau^2/2\ell_1^2}+\theta_2^2e^{-\tau^2/2\ell_2^2}e^{-2\sin^2(\pi\tau/p)/\ell_3^2}+\theta_4^2\left(1+\frac{\tau^2}{2\alpha\ell_4^2}\right)^{-\alpha}+\theta_5^2e^{-\tau^2/2\ell_5^2}+\sigma_n^2\delta_{\tau 0}$",15)
T(f,65,780,"Period fixed at p = 1 year. Compared with seasonal naive plus drift and\nwith least-squares quadratic trend plus two annual harmonics.\nCut-offs: every December from 2012 to 2022, training on data up to\nthe cut-off only, forecasting the next 36 months.",17.5,INK)
T(f,65,925,"Score: RMSE by horizon, and share of months inside the 95% interval.",14.5,GREY)
save(f,"card2_equations")

f=card(3,"Forecast error by horizon","RMSE in ppm, pooled over 11 cut-offs (2012 to 2022).")
a=axes(f,[0.11,0.25,0.84,0.52]); bands=list(tab.columns[:3]); x=np.arange(3); w=.2
for i,m in enumerate(order): a.bar(x+(i-1.5)*w,tab.loc[m,bands],w,color=cols[m],label=m)
a.set_xticks(x,bands,fontsize=14); a.set_ylabel("RMSE (ppm)",fontsize=13); a.legend(frameon=False,fontsize=12,loc="upper left")
T(f,65,865,f"Over all 36 months: Gaussian process {tab.loc['GP, raw series','all 36 months']:.2f} (raw) and {tab.loc['GP on quadratic residuals','all 36 months']:.2f} (on residuals),\nseasonal naive {tab.loc['seasonal naive + drift','all 36 months']:.2f}, harmonic regression {tab.loc['harmonic regression','all 36 months']:.2f}.",17.5,NAVY,"bold")
T(f,65,960,"The windows overlap, so these are not eleven independent trials.",14.5,GREY)
save(f,"card3_chart")

hb=lambda m:int((per["GP, raw series"]<per[m]).sum())
f=card(4,"Results","The Gaussian process wins, narrowly over seasonal naive.")
T(f,690,262,"RMSE (ppm)",16,GREY,ha="right"); T(f,1015,262,"in 95% interval",16,GREY,ha="right")
ys=[(320,"Gaussian process, raw series","GP, raw series"),(380,"Gaussian process, on quadratic residuals","GP on quadratic residuals"),(440,"Seasonal naive plus drift","seasonal naive + drift"),(500,"Harmonic regression","harmonic regression")]
for y_,n_,k in ys:
    T(f,65,y_,n_,19); T(f,690,y_,f"{tab.loc[k,'all 36 months']:.2f}",22,NAVY,"bold","right")
    T(f,1015,y_,(f"{cv[k]*100:.0f}%" if k in cv.index else "no interval"),22,NAVY,"bold","right")
T(f,65,620,f"The raw-series Gaussian process beat seasonal naive in {hb('seasonal naive + drift')} of 11\ncut-offs and harmonic regression in {hb('harmonic regression')} of 11.",18.5,OR,"bold")
T(f,65,740,"Limits: overlapping windows, one series, and a global quadratic trend\nthat underpredicts recent growth (mean error -1.08 ppm) makes the\nharmonic baseline weak. The harmonic intervals assume independent\nresiduals, which monthly CO2 does not have.",16,GREY)
T(f,65,900,"github.com/Dionlucil/mauna-loa-gp-forecast",24,NAVY,"bold")
save(f,"card4_results")
print(cv.round(3).to_dict(),hb('seasonal naive + drift'),hb('harmonic regression'))
