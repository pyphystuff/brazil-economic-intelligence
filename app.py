from __future__ import annotations

from typing import Dict
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Brazil Economic Intelligence", page_icon="🇧🇷", layout="wide")

BCB = {"IPCA": 433, "Selic": 1178, "USD/BRL": 1}
TICKERS = {"Ibovespa": "^BVSP", "Gold": "GC=F", "Brent Oil": "BZ=F"}

st.markdown("""
<style>
.stApp{background:#071018;color:#eef5f7}[data-testid="stSidebar"]{background:#0b151e}
.block-container{padding-top:1.5rem;max-width:1500px}[data-testid="stMetric"]{background:linear-gradient(145deg,#101b25,#152431);border:1px solid rgba(255,255,255,.09);padding:15px 17px;border-radius:14px;min-height:112px}
.hero{padding:27px 29px;border-radius:18px;background:radial-gradient(circle at 90% 20%,rgba(85,224,163,.18),transparent 27%),linear-gradient(135deg,#112231 0%,#09131d 72%);border:1px solid rgba(255,255,255,.09);margin-bottom:18px}.hero h1{margin:8px 0 7px;font-size:clamp(2rem,5vw,3.25rem);letter-spacing:-.055em}.hero p{color:#91a4af;margin:0}.eyebrow,.section{color:#55e0a3;text-transform:uppercase;letter-spacing:.15em;font-weight:700;font-size:.76rem}.section{margin:23px 0 9px}.brief{background:#101b25;border-left:3px solid #55e0a3;border-radius:0 12px 12px 0;padding:15px 17px;margin-bottom:11px;border-top:1px solid rgba(255,255,255,.09);border-right:1px solid rgba(255,255,255,.09);border-bottom:1px solid rgba(255,255,255,.09)}
</style>
""", unsafe_allow_html=True)


def style(fig, height=420):
    fig.update_layout(height=height, margin=dict(l=10,r=10,t=48,b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#dce8ed"), legend=dict(orientation="h", y=1.02), hovermode="x unified")
    fig.update_xaxes(showgrid=False); fig.update_yaxes(gridcolor="rgba(255,255,255,.08)", zeroline=False)
    return fig


@st.cache_data(ttl=3600, show_spinner=False)
def load_bcb(code:int, n:int=120):
    url=f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados/ultimos/{n}?formato=json"
    r=requests.get(url,timeout=15); r.raise_for_status(); df=pd.DataFrame(r.json())
    df["data"]=pd.to_datetime(df["data"],format="%d/%m/%Y",errors="coerce")
    df["valor"]=pd.to_numeric(df["valor"],errors="coerce")
    return df.dropna().set_index("data")["valor"].sort_index()


@st.cache_data(ttl=3600, show_spinner=False)
def load_market():
    raw=yf.download(list(TICKERS.values()),period="2y",interval="1d",auto_adjust=True,progress=False,threads=True)
    prices=raw["Close"] if isinstance(raw.columns,pd.MultiIndex) else raw[["Close"]]
    if not isinstance(prices,pd.DataFrame): prices=prices.to_frame()
    return prices.rename(columns={v:k for k,v in TICKERS.items()}).ffill().dropna(how="all")


def demo():
    rng=np.random.default_rng(44); md=pd.date_range(end=pd.Timestamp.today(),periods=120,freq="MS"); dd=pd.bdate_range(end=pd.Timestamp.today(),periods=500)
    ipca=pd.Series(np.clip(rng.normal(.40,.25,len(md)),-.25,1.35),index=md)
    selic=pd.Series(10+np.cumsum(rng.normal(0,.12,len(dd))),index=dd).clip(5,16)
    usd=pd.Series(4.7*np.exp(np.cumsum(rng.normal(.0001,.006,len(dd)))),index=dd)
    market={}
    for i,n in enumerate(TICKERS): market[n]=100*np.exp(np.cumsum(rng.normal(.0002+i*.00003,.012+i*.001,len(dd))))
    return ipca,selic,usd,pd.DataFrame(market,index=dd)


def annual_ipca(s): return (1+s/100).rolling(12).apply(np.prod,raw=True).sub(1).mul(100)
def change(s,n):
    s=s.dropna(); return s.iloc[-1]/s.iloc[-min(n,len(s))]-1

def label(x): return "LOW" if x<.34 else "MODERATE" if x<.67 else "HIGH"

def risks(ipca,selic,usd,ibov):
    a=np.clip((ipca-3)/5,0,1); b=np.clip((selic-7)/10,0,1); c=np.clip((usd+.03)/.12,0,1); d=np.clip((-ibov+.03)/.12,0,1)
    total=.35*a+.25*b+.20*c+.20*d
    return {"Inflation":a,"Monetary":b,"Exchange":c,"Market":d,"overall":total,"health":10*(1-total)}

def simulate(ipca,years,sims,block=6):
    h=ipca.dropna().to_numpy()/100; horizon=years*12; rng=np.random.default_rng(42); paths=np.empty((horizon,sims))
    for j in range(sims):
        g=[]
        while len(g)<horizon:
            i=rng.integers(0,len(h)-block+1); g.extend(h[i:i+block])
        paths[:,j]=np.array(g[:horizon])
    return np.cumprod(1+paths,axis=0)

def brl(x): return f"R$ {x:,.0f}".replace(",", ".")
def pct(x): return f"{x*100:.1f}%"

def brief(ipca,selic,usd,ibov,r):
    return [
        f"Inflation accumulated over 12 months is {ipca:.1f}%. " + ("Price pressure remains elevated." if ipca>=5 else "Price pressure remains relatively contained."),
        f"The Selic reference is {selic:.2f}% per year. " + ("Financial conditions remain restrictive." if selic>=10 else "Monetary conditions are comparatively less restrictive."),
        f"USD/BRL moved {pct(usd)} over the selected window. " + ("Exchange-rate pressure increased." if usd>.02 else "Exchange-rate conditions remained broadly stable."),
        f"The Ibovespa changed {pct(ibov)} over the same window. " + ("Market momentum was positive." if ibov>0 else "Market momentum was negative."),
        f"Composite economic risk is {label(r['overall'])}, with an Economic Health Score of {r['health']:.1f}/10."
    ]

st.sidebar.markdown("## 🇧🇷 Economic Intelligence")
window=st.sidebar.selectbox("Market window",["1 month","3 months","6 months","1 year"],index=1)
sessions={"1 month":22,"3 months":66,"6 months":126,"1 year":252}[window]
demo_mode=st.sidebar.toggle("Use demonstration data",False)
st.sidebar.caption("BCB + Yahoo Finance. Educational portfolio project; not advice.")

using_demo=demo_mode
if not demo_mode:
    try:
        ipca=load_bcb(433,120); selic=load_bcb(1178,1200); usd=load_bcb(1,1200); market=load_market()
        if min(len(ipca),len(selic),len(usd),len(market))<2: raise ValueError
    except Exception: using_demo=True
if using_demo: ipca,selic,usd,market=demo()

ipca12=annual_ipca(ipca).dropna(); latest_ipca=float(ipca12.iloc[-1]); latest_selic=float(selic.iloc[-1])
usd_ch=change(usd,sessions); ibov_ch=change(market["Ibovespa"],sessions); gold_ch=change(market["Gold"],sessions); oil_ch=change(market["Brent Oil"],sessions)
r=risks(latest_ipca,latest_selic,usd_ch,ibov_ch)

st.markdown('<div class="hero"><div class="eyebrow">Macroeconomics · Risk · Scenario Analysis</div><h1>Brazil Economic Intelligence</h1><p>Executive monitoring of Brazilian economic conditions, market signals, purchasing power and probabilistic inflation scenarios.</p></div>',unsafe_allow_html=True)
if using_demo: st.info("Demonstration mode is active because live data were unavailable or manually disabled.")

cols=st.columns(5)
cols[0].metric("Economic Health",f"{r['health']:.1f}/10",label(r["overall"]))
cols[1].metric("IPCA · 12 months",f"{latest_ipca:.1f}%",label(r["Inflation"]))
cols[2].metric("Selic",f"{latest_selic:.2f}%",label(r["Monetary"]))
cols[3].metric("USD/BRL change",pct(usd_ch),window)
cols[4].metric("Ibovespa change",pct(ibov_ch),window)

tabs=st.tabs(["Overview","Macroeconomics","Monte Carlo","Risk Analysis","Executive Brief"])

with tabs[0]:
    st.markdown('<div class="section">Executive overview</div>',unsafe_allow_html=True)
    a,b=st.columns([1.6,1])
    with a:
        df=pd.DataFrame({"Indicator":["Ibovespa","Gold","Brent Oil","USD/BRL"],"Change":[ibov_ch,gold_ch,oil_ch,usd_ch]}).sort_values("Change")
        fig=px.bar(df,x="Change",y="Indicator",orientation="h",text="Change",title=f"Relative market movement · {window}"); fig.update_traces(texttemplate="%{text:.1%}",textposition="outside"); fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(style(fig),use_container_width=True)
    with b:
        st.markdown("#### Today’s intelligence")
        for t in brief(latest_ipca,latest_selic,usd_ch,ibov_ch,r)[:4]: st.markdown(f'<div class="brief">{t}</div>',unsafe_allow_html=True)
    c,d=st.columns(2)
    with c:
        st.plotly_chart(style(px.line(ipca12,x=ipca12.index,y=ipca12.values,title="IPCA accumulated over 12 months",labels={"x":"Date","y":"%"})),use_container_width=True)
    with d:
        sv=selic.tail(500); st.plotly_chart(style(px.line(sv,x=sv.index,y=sv.values,title="Selic annualized",labels={"x":"Date","y":"% p.a."})),use_container_width=True)

with tabs[1]:
    st.markdown('<div class="section">Macroeconomic indicators</div>',unsafe_allow_html=True)
    c,d=st.columns(2)
    with c: st.plotly_chart(style(px.bar(ipca.tail(36),x=ipca.tail(36).index,y=ipca.tail(36).values,title="Monthly IPCA · last 36 observations",labels={"x":"Date","y":"% m/m"})),use_container_width=True)
    with d: st.plotly_chart(style(px.line(usd.tail(500),x=usd.tail(500).index,y=usd.tail(500).values,title="USD/BRL",labels={"x":"Date","y":"BRL per USD"})),use_container_width=True)
    norm=market.divide(market.iloc[0]).multiply(100)
    st.plotly_chart(style(px.line(norm,x=norm.index,y=norm.columns,title="Market indicators · normalized base 100",labels={"value":"Index","index":"Date","variable":"Indicator"}),500),use_container_width=True)
    st.caption("GDP and labor-market modules are reserved for v2 to keep the MVP dependent on a small, stable set of live sources.")

with tabs[2]:
    st.markdown('<div class="section">Inflation Monte Carlo</div>',unsafe_allow_html=True)
    a,b,c,d=st.columns(4)
    cost=a.number_input("Current monthly cost",500.,100000.,4000.,250.)
    salary=b.number_input("Current monthly salary",500.,200000.,6000.,250.)
    years=c.slider("Years",1,10,5); sims=d.select_slider("Simulations",[1000,2500,5000,10000],5000)
    block=st.slider("Historical block size · months",3,12,6)
    paths=simulate(ipca.tail(120),years,sims,block); finals=cost*paths[-1]; real_salary=salary/paths[-1]
    p10,p50,p90=np.percentile(finals,[10,50,90]); prob=float(np.mean(finals>=cost*1.5))
    m=st.columns(4); m[0].metric("Median future cost",brl(p50)); m[1].metric("P10–P90 interval",f"{brl(p10)} – {brl(p90)}"); m[2].metric("Median real salary",brl(np.median(real_salary))); m[3].metric("Probability cost rises ≥50%",pct(prob))
    q=np.percentile(cost*paths,[5,25,50,75,95],axis=1); dates=pd.date_range(pd.Timestamp.today().normalize(),periods=years*12,freq="MS")
    fan=go.Figure(); fan.add_trace(go.Scatter(x=dates,y=q[4],line=dict(width=0),showlegend=False)); fan.add_trace(go.Scatter(x=dates,y=q[0],fill="tonexty",name="P5–P95",line=dict(width=0))); fan.add_trace(go.Scatter(x=dates,y=q[3],line=dict(width=0),showlegend=False)); fan.add_trace(go.Scatter(x=dates,y=q[1],fill="tonexty",name="P25–P75",line=dict(width=0))); fan.add_trace(go.Scatter(x=dates,y=q[2],name="Median",line=dict(width=3))); fan.update_layout(title="Projected monthly cost · probabilistic bands")
    st.plotly_chart(style(fan,500),use_container_width=True)
    st.plotly_chart(style(px.histogram(finals,nbins=45,title=f"Distribution after {years} years",labels={"value":"Future monthly cost"})),use_container_width=True)
    st.download_button("Download simulation results",pd.DataFrame({"future_monthly_cost":finals}).to_csv(index=False).encode(),"brazil_inflation_monte_carlo.csv","text/csv")

with tabs[3]:
    st.markdown('<div class="section">Composite risk analysis</div>',unsafe_allow_html=True)
    rdf=pd.DataFrame([{"Dimension":k,"Risk Score":r[k],"Classification":label(r[k])} for k in ["Inflation","Monetary","Exchange","Market"]])
    a,b=st.columns([1.25,1])
    with a:
        fig=px.bar(rdf.sort_values("Risk Score"),x="Risk Score",y="Dimension",orientation="h",text="Classification",range_x=[0,1],title="Risk dimensions"); st.plotly_chart(style(fig,440),use_container_width=True)
    with b:
        st.metric("Economic Health Score",f"{r['health']:.1f}/10"); st.metric("Composite Risk",label(r["overall"])); st.markdown("**Weighting**\n- Inflation: 35%\n- Monetary conditions: 25%\n- Exchange rate: 20%\n- Equity momentum: 20%")
        st.caption("Transparent portfolio indicator; not an official economic index.")

with tabs[4]:
    st.markdown('<div class="section">Rule-based executive brief</div>',unsafe_allow_html=True)
    items=brief(latest_ipca,latest_selic,usd_ch,ibov_ch,r); date=pd.Timestamp.today().strftime("%d %B %Y")
    report=f"""# Brazil Economic Brief — {date}\n\n## Executive Summary\n\n{items[-1]}\n\n## Key Developments\n\n- {items[0]}\n- {items[1]}\n- {items[2]}\n- {items[3]}\n\n## Methodology\n\nGenerated deterministically from Banco Central do Brasil series and public market data. No generative AI is used.\n\n## Disclaimer\n\nEducational portfolio project; not financial, investment or economic advice.\n"""
    st.markdown(report); st.download_button("Download brief as Markdown",report.encode(),f"brazil-economic-brief-{pd.Timestamp.today().date()}.md","text/markdown")

st.divider(); st.caption("Built with Python, pandas, NumPy, Plotly and Streamlit.")
