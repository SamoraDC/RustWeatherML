"""Offline, static HTML reports. Only tables of already measured quantities.
Use 'replication', 'separated' or 'final'. No model predictions or data search.
"""
import csv
from datetime import date,timedelta
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from statistics import mean
import hashlib
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[2]
R35=ROOT/"data/cache/r35"
R48=ROOT/"data/cache/r48"
D=R48/"h51"
SLUGS=("sao_paulo rio_de_janeiro sao_jose_dos_campos campinas new_york los_angeles "
       "london berlin oslo tokyo shanghai chongqing nanjing dubai").split()
NAMES=["São Paulo","Rio de Janeiro","São José dos Campos","Campinas","New York","Los Angeles",
       "London","Berlin","Oslo","Tokyo","Shanghai","Chongqing","Nanjing","Dubai"]
START=date(2025,9,28)
STAMP={}
def read(p):
    assert p.resolve()==p and p.is_file()
    data=p.read_bytes()
    STAMP[str(p.relative_to(ROOT))]=hashlib.sha256(data).hexdigest()
    return data.decode()

def fmt(v,signed=True,n=2):
    assert math.isfinite(v)
    # Avoid displaying a tiny change as a gain of exactly zero.
    pattern=("+" if signed else "")+",."+str(n)+"f"
    if 0<abs(v)<0.5*10**-n and signed:
        return ("+" if v>0 else "−")+fmt(abs(v),False,min(9,max(n+1,1-math.floor(math.log10(abs(v))))))
    return format(v,pattern).replace("-", "−")

def sign(v):
    return "win" if v>0 else "lose" if v<0 else "even"

def heat(v):
    return f'<td class="{sign(v)}" style="--sat:{min(abs(v)/5,1):.3f}">{fmt(v)}%</td>'

def weekly(values):
    assert len(values)==18
    maximum=max(0.001,max(map(abs,values)))
    cols=[]
    for i,v in enumerate(values):
        d=START+timedelta(days=7*i)
        span=f"{d:%b %d} to {d+timedelta(days=6):%b %d}"
        a=span+" · "+fmt(v)+"%"
        bar=abs(v)/maximum*46
        cols.append(f'<div class="bar {sign(v)}" title="{a}" tabindex="0" aria-label="{a}">'
                    f'<i style="height:{bar:.4f}%"></i><span>{span}<br>{fmt(v)}%</span></div>')
    return '<div class="chart">'+"".join(cols)+'</div><div class="ends"><b>Sep 28</b><b>Jan 31</b></div>'

def grid(main,leads):
    assert len(main["by_city"])==14 and len(leads)==3
    rows=[]
    for i,c in enumerate(NAMES):
        values=[col["by_city"][i] for col in leads]+[main["by_city"][i]]
        rows.append(f'<tr><th scope="row">{c}</th>{"".join(heat(v) for v in values)}</tr>')
    rows.append('<tr class="total"><th scope="row">14 cities</th>'+
                ''.join(heat(q["gain"]) for q in [*leads,main])+"</tr>")
    return ("<table><thead><tr><th>Station</th><th>1 day</th><th>2 days</th>"
            "<th>3 days</th><th>Combined</th></tr></thead><tbody>"+"".join(rows)+"</tbody></table>")

def check(q):
    assert q["kept"]+q["excluded"]==127008
    assert q["weeks"]==18 and q["cities"]==14 and not q["empty_blocks"]
    assert q["valid_draws"]==4096 and q["tail_units"]==0 and q["kept"]==124971
    assert abs(mean(q["by_week"])-q["gain"])<1e-9 and abs(mean(q["by_city"])-q["gain"])<1e-9
    assert q["better_cities"]==sum(v>0 for v in q["by_city"])
    assert q["better_weeks"]==sum(v>0 for v in q["by_week"])

def view(contrast,main,br,lead,score,who,vs,note,descr):
    check(main)
    assert sum(q["kept"] for q in lead)==main["kept"]
    assert all(len(q["by_city"])==14 for q in lead)
    for q in lead: assert abs(mean(q["by_city"])-q["gain"])<1e-9
    def spread(key):
        a,b=main[key]
        return f'{fmt(a)}% to {fmt(b)}%'
    gain=main["gain"]
    return contrast,f"""
    <div class="heading"><div><p class="label">{score} · {descr}</p><h2>{who} versus {vs.lower() if vs in ('Replication','Delayed baseline') else vs}</h2>
    <p>{note}</p></div><div class="effect {sign(gain)}"><strong>{fmt(gain,True,3)}%</strong>
    <small>relative {score} reduction</small></div></div>
    <div class="cards">
    <div><small>{vs}</small><strong>{fmt(main["mean_a"],False,4)} °C</strong></div>
    <div><small>{who}</small><strong>{fmt(main["mean_b"],False,4)} °C</strong></div>
    <div><small>Brazil · 4 cities</small><strong class="{sign(br['gain'])}">{fmt(br['gain'],True,3)}%</strong></div>
    <div><small>Student’s t · 95% CI</small><strong>{spread("ci")}</strong></div></div>
    <div class="columns"><div>
      <h3>Where error fell or rose</h3>
      <p class="hint"><b class="win">+ fell</b> · <b class="lose">− rose</b> · Color saturates at 5%.</p>
      {grid(main,lead)}
    </div><aside>
      <h3>Does the gain persist?</h3>
      <div class="wins"><b>{main["better_cities"]} of 14</b> cities &nbsp; <b>{main["better_weeks"]} of 18</b> weeks</div>
      {weekly(main["by_week"])}
      <p class="hint">Hover or use Tab on the bars for dates and values. Heights scale to the largest magnitude in this chart. Each week uses the same denominator for a given city.</p>
      <h3>Stability test</h3>
      <p>The 95% bootstrap interval spans <b>{spread("bootstrap")}</b>. Each of 4,096 draws keeps cities, hours and leads from the same week together.</p>
      <h3>Interpreting the difference</h3>
      <p>Errors in degrees are averages across cities. The percentage averages the relative reductions for all 14 cities. Dividing the two values in degrees can yield a different number.</p>
      <p>The combined result uses all errors for each station across three leads. The three percentages do not receive equal weight.</p>
      <details><summary>All 18 weeks</summary><table><thead><tr><th>UTC week</th><th>Contribution</th></tr></thead><tbody>
      {''.join(f'<tr><th>{START+timedelta(days=j*7):%b %d, %Y} to {START+timedelta(days=j*7+6):%b %d, %Y}</th>{heat(v)}</tr>' for j,v in enumerate(main["by_week"]))}
      </tbody></table></details></aside></div>"""

def native(path,tag):
    reported=json.loads(read(path))
    assert reported.get("release") is False or reported["hourly"]["release"] is False
    z=reported["hourly"]["comparisons"]
    who="Replication" if tag=="H35" else "Separated baseline"
    items=[]
    for ref in ("J1","v3"):
        name="V3" if ref=="v3" else "J1"
        q=z[ref+"__published"]
        note=("J1 is the hardest historical blend to beat on this data set. All three leads share one verifying temperature."
              if ref=="J1" else "V3 is the historical comparator. A gain over V3 can coexist with a loss against J1.")
        items.append(view(f"{tag} × {name}",q["all"],q["br"],[v["all"] for v in q["leads"]],
                          "MAE",who,name,note,"Historical baseline"))
    if tag=="H48":
        for metric in ("mae","crps"):
            comp=reported["comparisons"]["published"]
            q=comp["overall"][metric]
            items.append(view("H48 × H35 · "+metric.upper(),q["all"],q["br"],[v[metric]["all"] for v in comp["leads"]],
                         metric.upper(),who,"Replication",
                         "Station selection, scaling and cleaning margins changed together. This comparison measures their combined effect.",
                         "Network preparation"))
    return items

def flux():
    v=json.loads(read(D/"verdict.json"))
    check2=json.loads(read(D/"verdict-second.json"))["decision"]
    gate=v["decision_gate"]
    assert check2["criteria"]==40 and check2["failed"]==sorted(gate["failed"])
    assert check2["verdict"]==gate["verdict"] and not gate["release"]
    cells=list(csv.DictReader(read(D/"station-lead.csv").splitlines()))
    assert len(cells)==42
    items=[]
    for metric in ("mae","crps"):
        q=v["primary"][metric]
        for j,cell in enumerate(cells):
            i,l=divmod(j,3)
            assert int(cell["lead_days"])==l+1 and cell["station"]==SLUGS[i]
            a,b=(float(cell[f"{name}.{metric}"]) for name in ("lagged","full"))
            assert abs(100*(1-b/a)-q["lead"][l]["all"]["by_city"][i])<1e-8
        items.append(view("H51 × H48 · "+metric.upper(),q["all"],q["br"],[u["all"] for u in q["lead"]],
            metric.upper(),"Learned distribution","Delayed baseline",
            "Both schedules delay readings by one hour, or 24 hours for Oslo. Each forecast is checked against the same reading.",
            "Testing the new distribution"))
    return items,gate

TRANSLATE={
    "minimum":"Mean reduction of at least 0.50%",
    "student":"Lower t interval bound above zero",
    "bootstrap":"Lower bootstrap bound above zero",
    "cities":"Improvement in at least 10 cities",
    "weeks":"Improvement in at least 12 weeks",
    "br":"Gain in Brazil","each_lead":"Gain at all three leads",
    "pilot":"Beats the Gaussian pilot","logistic":"Beats the logistic pilot",
    "static":"Beats lead-specific correction","magnitude":"Beats the fit without disagreement signs",
    "no_old_gain":"Using inputs from 31 days earlier does not beat the lead-specific fit",
    "no_residual_gain":"Permuting training residuals does not beat the logistic pilot",
    "delayed":"No loss with additional delay",
    "p_threshold":"Largest one-sided p-value below 0.01",
    "both_in_ten_cities":"Both MAE and CRPS improve in at least 10 of the same cities",
    "both_in_twelve_weeks":"Both MAE and CRPS improve in at least 12 of the same weeks",
    "v3":"MAE at least 0.50% better than V3",
    "J1":"MAE at least as good as J1","rmse":"Mean city RMSE does not increase",
    "within_one":"Hit rate within 1 °C does not fall","complete":"Complete forecasts on the fixed schedule",
    "p80_score":"No deterioration in the 80% interval score","p95_score":"No deterioration in the 95% interval score",
    "p80_coverage":"80% coverage at least as close to nominal",
    "p95_coverage":"95% coverage at least as close to nominal",
}
def conditions(g):
    if not g:return ""
    names={"mae":"MAE","crps":"CRPS","joint":"Joint"}
    failed=set(g["failed"])
    rows=[]
    for group,z in g["checks"].items():
        for key,passed in z.items():
            assert passed==(group+"."+key not in failed)
            text="Passed" if passed else "Failed"
            rows.append((passed,f'<tr><th>{names[group]}</th><td>{TRANSLATE[key]}</td><td class="{"win" if passed else "lose"}">{text}</td></tr>'))
    assert len(rows)==40
    title="Failed screening" if failed else "Passed exploratory screening only"
    return f"""<details class="conditions"><summary>H51 · {title} · {len(failed)} of 40 requirements failed</summary>
    <p>Every requirement must pass. A single failure can rule out the hypothesis. Two implementations verified the verdict. This does not authorize production use.</p>
    <table><thead><tr><th>Metric</th><th>Requirement</th><th>Result</th></tr></thead>
    <tbody>{''.join(v for _,v in sorted(rows,key=lambda row:row[0]))}</tbody></table></details>"""

class Structural(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids=set()
        self.labels=[]
        self.lookups=[]
        self.ticks=self.tabs=self.checked=self.views=0
        self.danger=("script","iframe","img","link","object","embed","video","audio","source","base","form")
    def handle_starttag(self,tag,items):
        a=dict(items)
        assert tag not in self.danger
        assert not {"src","href","data","action"}&a.keys()
        assert all(not k.startswith("on") for k in a)
        if "id" in a:
            assert a["id"] not in self.ids
            self.ids.add(a["id"])
        if tag=="input":
            assert a["type"]=="radio" and a["name"]=="scenario"
            self.tabs+=1
            self.checked+=int("checked" in a)
        if tag=="label":self.labels.append(a["for"])
        if a.get("class","").startswith("bar "):self.ticks+=1
        if tag=="article":self.views+=1
        if "aria-labelledby" in a:self.lookups.append(a["aria-labelledby"])

def build(stage,out):
    assert stage in ("replication","separated","final")
    options=native(R35/"native.json","H35")
    decision=None
    if stage!="replication":
        options=native(R48/"comparison.json","H48")+options
    if stage=="final":
        test,decision=flux()
        options=test+options
    name="Research results" if stage=="final" else "Interim results"
    inputs=[]; labels=[]; bodies=[]; selectors=[]
    for j,(title,body) in enumerate(options):
        inputs.append(f'<input class="choice" type="radio" name="scenario" id="r{j}" {"checked" if not j else ""}>')
        labels.append(f'<label for="r{j}" id="l{j}">{escape(title)}</label>')
        bodies.append(f'<article id="view{j}" aria-labelledby="l{j}">{body}</article>')
        selectors.append(f"""#r{j}:checked ~ nav #l{j}{{background:#173b4c;color:white;border-color:#173b4c}}
          #r{j}:focus-visible ~ nav #l{j}{{outline:3px solid #c48a22;outline-offset:3px}}
          #r{j}:checked ~ .analyses #view{j}{{display:block}}""")
    style=read(Path(__file__).with_suffix(".css"))
    html=f"""<!doctype html><html lang="en-US"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
    <title>RustWeatherML · {name}</title>
    <style>{style}{"".join(selectors)}</style></head><body><main>
    <header><div class="label">RUSTWEATHERML &nbsp; / &nbsp; {name}</div>
    <h1>Where does the forecast improve?</h1>
    <p>Hourly temperature · September 28, 2025 through January 31, 2026 · 14 cities · 3 leads</p></header>
    <p class="caption">Select a comparison. Use Tab and the arrow keys for keyboard navigation. Positive values indicate lower error.</p>
    <div class="compare">{"".join(inputs)}
    <nav aria-label="Choose a forecast pair">{"".join(labels)}</nav>
    <div class="analyses">{"".join(bodies)}</div></div>
    {conditions(decision)}
    <section class="guide"><h3>What we measured</h3>
    <p><b>MAE</b> measures the average distance between forecast and observed temperatures. <b>CRPS</b> evaluates the full probability distribution. Both use degrees Celsius. Lower is better.</p>
    <p>The schedule includes 127,008 forecasts and 124,971 comparisons with observations. Each of the 679 missing station-hour readings affects three leads. J1 is the historical blend. H35 is the Rust replication. H48 uses separate preparation. H51 learns the temperature distribution.</p>
    <p>These dates have already been explored. Bars and cells help locate failures. Choosing cities after seeing these results would bias the evaluation. The archives lack sufficient historical receipts to verify operational availability.</p>
    </section><footer>Local study · UTC · Fixed schedule · Confirmation and final holdout excluded</footer>
    </main></body></html>"""
    parser=Structural()
    parser.feed(html);parser.close()
    assert parser.checked==1 and parser.tabs==parser.views==len(options)
    assert parser.ticks==len(options)*18 and set(parser.labels+parser.lookups)<=parser.ids
    assert all(x not in html for x in ["NaN","Infinity","url(","@import","file://","http://","https://"])
    out.mkdir(parents=True,exist_ok=True)
    def safe(name,content):
        p=out/name
        if p.exists():assert not p.is_symlink() and p.read_text()==content,p
        else:
            with p.open("x") as f:f.write(content)
    safe("Comparacoes.html",html)
    read(Path(__file__).resolve())
    record=dict(stage=stage,views=parser.views,html=hashlib.sha256(html.encode()).hexdigest(),inputs=STAMP)
    safe("painel-fontes.json",json.dumps(record,indent=2,ensure_ascii=False,sort_keys=True)+"\n")
    print(stage,parser.views,"views,",parser.ticks,"weeks total, independent local HTML")
if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=3:raise RuntimeError("explicit edition and output directory required")
    build(sys.argv[1],Path(sys.argv[2]).resolve())
