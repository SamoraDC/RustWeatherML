"""Render the local study from scores and counts, never from forecast labels.

Run under the research CPU ceiling with the system python and WeasyPrint.
An existing different edition is never silently replaced. Every page has a
fixed editorial purpose. On overflow the PDF check fails.
"""
from pathlib import Path
from html import escape
import sys
import os
import re
import hashlib
import math
import json

ROOT = Path(__file__).resolve().parents[2]
R35 = ROOT/"data/cache/r35"
R48 = ROOT/"data/cache/r48"
DATA = {}
GREEN = "#2f8f5b"
NAVY = "#13273d"
ORANGE = "#eb6834"
SKY = "#2a78d6"


def source(name, root=R35):
    p = root/(name+".json")
    if not p.is_file() or p.is_symlink():
        raise ValueError(str(p))
    data = p.read_bytes()
    DATA[str(p.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def fmt(x, n=2, sign=False):
    if not math.isfinite(x):
        raise ArithmeticError("invalid report value")
    prefix = "+" if sign else ""
    return format(x, f"{prefix},.{n}f").replace("-", "−")


def pct(x, n=2, sign=True):
    return fmt(x, n, sign)+"%"


def ci(v, n=2):
    low, high = v["ci"]
    assert low <= v["gain"] <= high
    return f'{pct(v["gain"], n)} <span class="range">[{fmt(low,n)} to {fmt(high,n)}]</span>'


def table(headers, rows, style=""):
    def row(which, cells):
        assert len(cells) == len(headers)
        return "<tr>"+"".join(f"<{which}>{v}</{which}>" for v in cells)+"</tr>"
    return f'<table class="{style}"><thead>'+row("th", headers)+'</thead><tbody>'+''.join(row("td", r) for r in rows)+'</tbody></table>'


def toc_link(url, label):
    return f'<a href="{escape(url)}">{escape(label)}</a>'


def page(section, title, text, provenance):
    text = re.sub(r'(<p class="caption">)([^<]*?\.)(?= )', r'\1<b>\2</b>', text)
    return f"""<section><div class="rubric">{section}</div>
    <h1>{title}</h1>
    {text.rstrip()}
    <div class="provenance">{provenance}</div></section>"""


def note(title, content, tone=""):
    return f'<div class="note {tone}"><b>{title}</b> {content}</div>'


def big(items):
    return '<div class="big">' + ''.join(f'<div><strong>{num}</strong>{label}</div>' for num, label in items)+'</div>'


def forest(series, xmin, xmax, ticks):
    # X axis in percentage points of relative loss reduction.
    left, right = 187, 578
    bottom = len(series)*36+19
    def px(x):
        return left+(right-left)*(x-xmin)/(xmax-xmin)
    assert xmin <= 0 <= xmax
    chunks = [f'<svg viewBox="0 0 700 {bottom+30}" width="700" height="{bottom+30}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Relative gains and 95% intervals"><g font-family="Noto Sans" font-size="13" fill="{NAVY}">']
    for t in ticks:
        u = px(t)
        col = "#8394a1" if t==0 else "#d9e2e6"
        chunks.append(f'<path d="M{u} 5 V{bottom}" stroke="{col}" stroke-width="{1.6 if t==0 else 1}"/><text x="{u}" y="{bottom+19}" font-size="11.8" text-anchor="middle">{fmt(t,1) if t else "0"}%</text>')
    for i,(label, obj) in enumerate(series):
        gain, (l, h) = obj["gain"], obj["ci"]
        assert xmin <= l <= gain <= h <= xmax, (l,gain,h)
        y = i*36+23
        color = GREEN if l>0 else ORANGE if h<0 else SKY
        chunks.append(f'<text x="2" y="{y+4}">{escape(label)}</text><path d="M{px(l)} {y}H{px(h)} M{px(l)} {y-6}v12 M{px(h)} {y-6}v12" stroke="{color}" stroke-width="2.8"/><circle cx="{px(gain)}" cy="{y}" r="5.4" fill="{color}" stroke="white" stroke-width="1.5"/><text x="696" y="{y+4}" text-anchor="end" font-weight="bold" fill="{color}">{pct(gain,3)}</text>')
    return ''.join(chunks)+'</g></svg>'


def legacy():
    p = source("reference")
    r = source("reference-rust")
    a = p["v3__J1"]["all"]
    b = p["v3__J1"]["br"]
    instrument = source("instrument")["legacy"]
    stress = instrument["all"]["mae"]
    cal = source("calendar-legacy")["v3"]
    assert cal["scheduled"] == 14*24*3*7*52 and cal["fallback"] == 0
    assert a["kept"]+a["excluded"] == cal["scheduled"]
    assert abs(a["mean_a"]-a["mean_b"]-stress["reported"])<1e-10
    rows = []
    for i, label in enumerate(["All leads", "24 h", "48 h", "72 h"]):
        u,v = [r[k]["all"][i] for k in ("v3","J1")]
        assert v["kept"] == u["kept"]
        rows.append([label,fmt(v["kept"],0),fmt(u["mean_b"],3),fmt(v["mean_b"],3),
                     pct(v["gain"]),pct(v["within_one"]*100,1,False)])
    lead_table = table(["Nominal lead","Pairs","V3 · °C","J1 · °C","Gain","J1 within 1 °C"],rows)
    return page("Historical baseline  /  52 weeks","How accurate were the earlier forecasts?",
    f"""<p class="intro">Two programs recomputed errors for the same 14 cities. J1 combined a neural network, a memory of similar events and version 3. It reduced mean absolute error by {pct(a['gain'],2,False)} relative to version 3.</p>
    {big([(fmt(stress["reported"],4)+" °C","mean absolute reduction"),(f'{a["better_weeks"]} of {a["weeks"]}',"weeks with gains"),(pct(b["gain"]),"gain in Brazil")])}
    <h2>Mean absolute error and hit rate</h2>
    {lead_table}
    <p class="caption">This historical comparison began in February 2025. We used 52 full weeks and excluded the last partial week of one day. Of {fmt(cal['scheduled'],0)} scheduled forecasts, observations were missing for {fmt(a['excluded'],0)}. A hit falls within 1 °C of the reading.</p>
    <p>J1 applies event memory to reconstructed network errors and blends the result with V3 using lead-specific weights. Each city’s gain is its error reduction as a percentage of baseline error. Averaging these 14 percentages gives a different result from taking the ratio of means in °C. The 95% interval runs from {pct(a['ci'][0])} to {pct(a['ci'][1])}. For Brazil it runs from {pct(b['ci'][0])} to {pct(b['ci'][1])}.</p>
    <h2>What if the thermometer rounds readings?</h2>
    <p>With one temperature per station and hour shared across all three leads, uniform perturbations of up to half a degree leave an advantage of {fmt(stress["uniform"],4)} °C on average. Moving each reading up to half a degree in the least favorable direction could leave an advantage of {fmt(stress["min"],4)} °C. This is a mathematical possibility with no assigned probability.</p>
    {note("Selection matters.", "We chose J1 after reviewing similar alternatives. Reproducing the historical result provides a consistency check. Independent evidence requires new data. Later trials also use the 18 weeks of overlap.", "warm")}
    """, "Local sources · reference.json, reference-rust.json, instrument.json and calendar-legacy.json. Amendments 31, 32, 35 and 50.")


def hypotheses():
    space = source("transfer")["early"]["groups"]["external"]
    near = source("bridge")["comparisons"]["full_vs_base"]
    h37 = source("contrast")["primary_vs_J1"]["all"]
    h45 = source("revision")["cities"]["main"]
    h49 = source("h49/verdict")["comparisons"]["directed_vs_local"]
    far = space["effects"]["full_vs_base"]
    data = [("H37 · Contrast", h37),("H41 · Update",near["mae"]["all"]),
            ("H43 · Transfer",far["mae"]),("H45 · Revisions",h45["mae"]["all"]),
            ("H49 · Neighbors",h49["mae"])]
    region = source("regional")
    l5 = source("paths")["interval"]["weather"]["all"]
    return page("Falsification tests  /  Open data","A gain that weakened at other stations",
        f"""<p class="intro">In the first six hours, separating a persistent temperature error from an error in the timing of a change helped. The effect weakened when the stations, period and starting forecast changed.</p>
        <h2>Relative reduction in mean absolute error</h2>
        {forest(data,-.50,.82,[-.4,-.2,0,.2,.4,.6,.8])}
        <p class="caption">Estimates and 95% intervals. Positive values favor the hypothesis. Each row uses its own baseline and population. Compare each estimate with zero.</p>
        <h2>Tests of the apparent gain</h2>
        <p><b>H41 and H43.</b> Compared with an update using five summaries, H41 improved MAE by {pct(near["mae"]["all"]["gain"],3)} and CRPS by {pct(near["crps"]["all"]["gain"],3)} across {fmt(near["mae"]["all"]["kept"],0)} pairs. In the geographic check, across {fmt(space["rows"],0)} pairs from {far["mae"]["stations"]} stations, the MAE gain was {ci(far["mae"],3)}. Several factors changed together, so the trial cannot isolate the reason for the loss.</p>
        <p><b>H37, H45 and H49.</b> Forecast contrasts failed to beat J1. Revisiting earlier runs increased error. Tracking wind-driven temperature changes also failed to beat local updates in the four test cities.</p>
        {note("The placebo reduced error too.",f"For regional highs and lows, we measured a gain of {pct(region['fit']['gain'])} alongside {pct(region['control']['gain'])} for the control. Unequal weights on daily paths worsened the interval score by {pct(-l5['gain'],2,False)}. We retained equal weights for all 200 paths.","warm")}
        """, "Local sources · contrast, bridge, transfer, revision, h49/verdict, regional and paths. Amendments 37–49. The local H41 result does not establish transferability.")

def shapes():
    # Example law from the registered synthetic study. No fitted curve.
    grid = []
    paths = []
    xy = lambda u, p: (43 + u*376, 189 - p*159)
    for q in [0, .25, .5, .75, 1]:
        x, y = xy(q, q)
        grid.append(f'<path d="M43 {y} H419 M{x} 30 V189" stroke="#cedcdf" stroke-width="1"/>')
        grid.append(f'<text x="{x}" y="207" text-anchor="middle">{fmt(100*q,0)}%</text><text x="36" y="{y+4}" text-anchor="end">{fmt(100*q,0)}%</text>')
    for j,(name,z,color) in enumerate([("Positive signal",.6,GREEN),("No correction",0,SKY),("Reversed signal",-.6,ORANGE)]):
        x, y = xy(.5, .5+.5*z)
        line = 47+j*53
        paths.append(f'<path d="M43 189 L{x} {y} L419 30" stroke="{color}" stroke-width="3.1" fill="none"/>'
                     f'<circle cx="{x}" cy="{y}" r="4.7" fill="{color}"/><path d="M459 {line} h24" stroke="{color}" stroke-width="3"/>'
                     f'<text x="492" y="{line+4}" font-size="13.5" fill="{color}" font-weight="bold">{name}</text>'
                     f'<text x="492" y="{line+22}">At the center, {50+round(50*z)}% of the mass</text>')
    return f"""<svg viewBox="0 0 700 237" width="700" height="237" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Simulated cumulative probabilities for positive, neutral and negative signals">
    <g font-family="Noto Sans" font-size="11.5" fill="{NAVY}"><text x="42" y="14" font-weight="bold">Adjusted probability</text>
    {''.join(grid)}{''.join(paths)}
    <text x="233" y="230" text-anchor="middle">Initial probability</text>
    </g></svg>"""


def method():
    return page("Model design  /  H51","What can we learn from forecast disagreement?",
    f"""<p class="intro">A network forecasting 20 °C and trees forecasting 22 °C disagree by the same amount as in the reverse case. H51 tests whether knowing which model predicted warmer weather helps correct probabilities.</p>
    <h2>One distribution per station, hour and lead</h2>
    <p>We start from a logistic distribution whose center and standard deviation are known at issue time. We divide the probability scale into 20 bins of 5% each. For each of the 26 inputs, the model learns how to change these bins. Any probability an input adds to one bin must come from another.</p>
    {shapes()}
    <p class="caption">Synthetic example. Depending on the signal direction, the former median now has a cumulative probability of 80% or 20%. Assigning 80% to temperatures at or below the old center shifts the median lower.</p>
    <div class="eq">dⱼ(x) = 1 + Σₖ xₖ Aₖⱼ &nbsp; · &nbsp; Σⱼ Aₖⱼ = 0 &nbsp; · &nbsp; Σₖ maxⱼ |Aₖⱼ| ≤ 0.9</div>
    <p>With inputs between −1 and 1, each multiplier d stays between 0.1 and 1.9. Probabilities sum to 100% and quantiles stay ordered. The corrected median can move at most about 0.568 standard deviations. A larger structural error at the center calls for a different hypothesis.</p>
    {note("How training works.", "The library summarizes training through products of features and errors. It minimizes penalized CRPS by selecting a profile with ten positive and ten negative cells at each step. The quadratic loss curve determines the step size. Training uses only the Rust standard library.")}
    ""","Local specifications · flux.md and flux-freeze.md. The literature review covers prior work on recalibration and convex optimization. The novelty of this combination remains an open question.")


def simulation():
    k = source("h51-demo/known")
    assert k["pass"]
    profiles = k["by_n"]
    signal = profiles["65536"]["signal"]["independent"]
    reverse = profiles["65536"]["reversal"]["independent"]
    base = profiles["65536"]["null"]["independent"]
    crps = 100*(1-signal["crps"]/signal["base_crps"])
    mae = 100*(1-signal["mae"]/signal["base_mae"])
    rows=[]
    for n in (1024,8192,65536):
        s=profiles[str(n)]["signal"]["independent"]
        rows.append([fmt(n,0),fmt(s["crps"],6),fmt(s["mae"],6),pct(100*s["p80"],2,False),pct(100*s["p95"],2,False)])
    table1=table(["Examples","Excess CRPS","Excess MAE","80% interval","95% interval"],rows)
    return page("Falsification test  /  Known distribution","When learning the right pattern leads to errors",
        f"""<p class="intro">We designed a problem with a known distribution. One input carries a useful signal, one is an intercept and 24 are distractors. We can measure how much the fit has yet to learn.</p>
        {big([(pct(crps,3,False),"of excess CRPS removed"),(pct(mae,3,False),"of excess MAE removed"),("26","inputs in the synthetic test")])}
        <h2>With a stable mechanism</h2>
        {table1}
        <p class="caption">Each row increases the training sample size. The test uses distinct inputs and integrates error under the known distribution. Losses are in synthetic units.</p>
        <p>Even the ideal forecast makes errors because outcomes are random. Excess loss is the amount above this unavoidable level. The highlighted percentages measure the share removed with 65,536 examples. They do not measure weather forecast accuracy.</p>
        <h2>Removing or reversing the signal</h2>
        <p><b>No signal.</b> The initial forecast already matched the true distribution. Even with 65,536 examples, adding the model cost {fmt(base["crps"],6)} in CRPS. This is the cost of fitting an unnecessary correction.</p>
        <p><b>Reversed signal.</b> Excess CRPS rose from {fmt(reverse["base_crps"],4)} to {fmt(reverse["crps"],4)} and coverage of the 80% interval fell to {pct(reverse['p80']*100,2,False)}.</p>
        {note("A mathematical warning.", "In a particular mixture of the fitted distribution and its reflection around the initial distribution, the expected CRPS gain vanishes at 25% reflection. The proof establishes a possible failure. It does not estimate the frequency of shifts in actual weather.", "warm")}
        """, "Local sources · h51-demo/known.json and shift.json. Amendments 51c and 51d. Proofs in FluxShift.lean. The test uses a distribution the algorithm can represent.")


def chronology():
    return page("Validation  /  Timing and separation","What information was available at issue time?",
        """<p class="intro">Training on a reading that had yet to arrive at issue time can make errors look smaller. We distinguish the forecast’s valid time, nominal issue time and receipt time.</p>
        <h2>Open comparison schedule</h2>"""
        +table(["UTC period","Role"],[
            ["Feb 1, 2024 – Jan 31, 2025","Initial history. The revised preparation estimates scales inside the permitted period."],
            ["Feb 1 – Sep 20, 2025","232 days to prepare local components in four consecutive 58-day blocks."],
            ["Sep 21–27, 2025","Seven days between fitting and evaluation."],
            ["Sep 28, 2025 – Jan 31, 2026","126 days, 18 weeks, 14 cities, three leads and 127,008 scheduled forecasts."],
            ["From Feb 1, 2026","Outside the study. The confirmation and final holdout periods remained sealed."]
        ],"text")+
        """<h2>Two distinct changes</h2>
        <p><b>Spatial preparation.</b> The historical version used 506 auxiliary stations. The revision separates stations by distance before estimating scales and measures coverage only on the initial dates. Of 618 original stations, 583 were more than 150 km from the cities and 492 entered the final set. The difference between fits reflects several changes in preparation.</p>
        <p><b>Training over time.</b> Leaving the evaluation block out of training still allows later data into the fit. To train the trees that guide the other components, the program now cuts the series before each block. Earlier executables remain frozen for historical comparisons. Later fixes need their own evaluation.</p>
        <p><b>Delays and local dates.</b> With a 24-hour delay, the entire previous day becomes available only at 23:00 UTC. On a 25-hour day, the second day of a bulletin may require an older forecast to respect the same cutoff.</p>"""+
        note("Key limitation.", "The archive records nominal forecast age. It cannot establish when each revision reached the computer. Operational conclusions require verified receipts.", "warm"),
        "Local specifications · separation.md, separation-trial.md, window-clock.md, forward.md, diaries.md and scoring.md. The synthetic timing tests use no held-out observations.")

def scientific(x):
    m,e = f"{x:.2e}".split("e")
    return fmt(float(m),2) + " × 10<sup>" + str(int(e)).replace("-","−")+"</sup>"


def numerical():
    a = source("normal-original")
    b = source("normal-repaired")
    assert not a["passes"] and b["passes"] and a["rows"]==b["rows"]==156001
    assert b["derivative_outside_unit"]==b["out_of_range"]==b["descending"]==0
    assert a["special"]==b["special"]==48
    entries = [(name,fmt(x[key],0),fmt(y[key],0)) for name,key,x,y in [
        ("Probability outside [0, 1]","out_of_range",a,b),
        ("Pairs in reverse order","descending",a,b),
        ("Derivative outside [−1, 1]","derivative_outside_unit",a,b)]]
    entries += [(name,scientific(a[key]),scientific(b[key])) for name,key in [
        ("Largest absolute probability error","max_error_cdf"),
        ("Largest absolute derivative error","max_error_derivative")]]
    return page("Corrections  /  Future training","When the calculation itself fails",
        f"""<p class="intro">In network training, a cumulative probability outside [0, 1] can move the mean more strongly than the formula allows. A test without weather data exposes this failure.</p>
        <h2>A grid from −39 to +39 standard deviations from the mean</h2>
        {table(["Normal curve test","Previous","Corrected"],entries)}
        <p class="caption">{fmt(a["rows"],0)} points spaced 0.0005 apart and {a["special"]} boundary cases. The reference uses the complementary error function. Counts refer to the grid. Its deliberate extremes do not represent real-world error frequencies.</p>
        <h2>Where the problem arises</h2>
        <p>In the left tail, the old calculation subtracted nearly equal numbers. The desired difference could be smaller than the approximation error. At {fmt(a["smallest_at"],3)} standard deviations, the probability reached {fmt(a["smallest_p"],9)}.</p>
        <p>The new version computes small probabilities directly using a 112-level continued fraction. Near the center, it sums positive terms. Both branches use 64-bit arithmetic. A distinct training ID prevents mixing weights.</p>
        <h2>Scope of the proof</h2>
        <p>The derivative with respect to the mean is 1 − 2p. Its magnitude is at most 1 exactly when p is a valid probability. Over the reals, Lean bounded truncation error by 10⁻¹⁷ at the center and 1.2 × 10⁻¹⁷ times the density in the tail. Density evaluation and floating-point rounding still need testing.</p>
        {note("Forecast impact.", "Historical trials retain the frozen weights and executables. A numerical fix alone establishes no measured reduction in temperature error.")}
        ""","Local sources · normal-original.json and normal-repaired.json. Amendment 51o. The H51 logistic model and Gaussian network training use different rules.")


def independent_audit():
    def err(a,b,t):
        return abs(a-t)-abs(b-t)
    q = [(19,21),(21,19),(22,21.9)]
    readings = [19.5,20,20.5]
    gains = [[err(a,b,t) for t in readings] for a,b in q]
    sums = list(map(sum,zip(*gains)))
    artificial = sum(map(min,gains))
    assert max(abs(v-.1) for v in sums)<1e-12 and abs(artificial+1.9)<1e-12
    rows = []
    for lead,(a,b),v in zip([72,48,24],q,gains):
        rows.append([f"{lead} h",fmt(a,1),fmt(b,1)]+[fmt(x,1,True) for x in v])
    rows.append(["Total","—","—"]+[fmt(x,1,True) for x in sums])
    return page("Independent verification  /  Synthetic example","One thermometer for three leads",
        f"""<p class="intro">Suppose a station reports 20 °C and the actual temperature could range from 19.5 to 20.5 °C. If three forecasts share the same valid time, what advantage did the candidate have?</p>
        <h2>Absolute error advantage for each possible reading</h2>
        {table(["Lead","Baseline","Candidate","At 19.5 °C","At 20 °C","At 20.5 °C"],rows)}
        <p class="caption">The first two temperature columns show forecasts in °C. The last three show baseline minus candidate absolute error in °C. Positive values favor the candidate.</p>
        <p>The first two rows cancel throughout the interval. The third saves 0.1 °C. The total advantage is therefore +0.1 °C for any admissible reading, or +0.033 °C per lead.</p>
        {note("An error that reverses the verdict.", "Choosing the least favorable reading for each row yields −1.9 °C in total. That requires the same station to record 19.5 °C and 20.5 °C simultaneously.","warm")}
        <h2>How to evaluate forecasts without loading the model</h2>
        <p>The program <b>forecast-audit</b> accepts an external schedule, two forecast tables and one observation table. It requires a forecast for every scheduled row and rejects unordered quantiles or information received after issue time.</p>
        <p>Each program supplies five quantiles. The evaluator compares medians, hits, bias and coverage. The weighted interval score (WIS) accounts for widths and miss distances. The evaluator computes the extremes of the advantage for each thermometer before summing.</p>
        <p>WIS is useful when only a few quantiles are available. The primary H51 evaluation still uses CRPS to assess the full distribution.</p>
        """, "Amendment 51p. Example verified in tests/contract.rs in forecast-audit. The evaluator supplies the schedule and receipt timestamps.")


def test_log(name):
    p=R35/(name+".log")
    d=p.read_bytes()
    DATA[str(p.relative_to(ROOT))]=hashlib.sha256(d).hexdigest()
    return d.decode()


def timing():
    log=test_log("forward-refresh")
    n, kept, first, changed = map(int,re.search(
        r"synthetic (\d+) rows, protected (\d+) forecasts including (\d+) first, (\d+) later forecasts changed",log).groups())
    assert (n,kept,first,changed)==(8064,2127,42,5937) and kept+changed==n
    return page("Falsification test  /  Chronology","Did the future change the past?",
        f"""<p class="intro">We built 14 synthetic series. After issuing forecasts, we lowered every temperature observation by 30 °C starting at the first verification time. We then repeated the simulation.</p>
        {big([("0",f"changes among {fmt(kept,0)} forecasts issued before the first altered reading became available"),(fmt(changed,0), "forecasts changed after the new information arrived"),("42 of 42","city and lead combinations responded after receipt")])}
        <h2>What the test covered</h2>
        <p>The Rust program received 36 initial days, 232 days for fitting, seven for separation and eight for evaluation. We used synthetic network weights, trained the trees and local corrections and evaluated {fmt(n,0)} temperature forecasts at three leads.</p>
        <p>Any change before the earliest possible receipt would indicate leakage. No changes at all could mean we altered an input the model ignores. The later response serves as a positive control.</p>
        <h2>What could still mislead a comparison?</h2>
        {table(["Risk","Safeguard and limitation"],[
        ["Training on later data","Physically truncate the history before each block, including scale estimation and tree splits."],
        ["No forecast on a difficult day","Fix dates by station and issue time. Count omissions even when they prevent scoring and flag incomplete coverage."],
        ["Revised archive","Save each input and its arrival time. Nominal age alone cannot prove availability."],
        ["Version selection","Keep the original decision rule and log failures. A period explored repeatedly remains exploratory."],
        ],"text mini")}
        {note("Scope.", "This test covers the temperature path in the simulator. It cannot authenticate old files or establish operational gains.","warm")}""",
        "Amendments 51i–51o. Local record forward-refresh.log, recipe 4. Full test in tests/forward.rs, revised after omissions surfaced in daily evaluation.")


def missing_sensors():
    z=source("missing-legacy")["v3"]
    audit=source("missing-legacy-audit")
    assert audit["worst"]<1e-9
    groups=[("14 cities",z["all"]),("Brazil",z["br"]),("São José dos Campos",z["by_city"]["sao_jose_dos_campos"])]
    rows=[]
    for name,v in groups:
        assert v["low"]<=v["high"]
        assert v["stressed_low"]<=v["low"] and v["high"]<=v["stressed_high"]
        rows.append([name,fmt(v["hours"]-v["observed"],0),fmt(v["gain"],4,True),fmt(v["low"],4,True),fmt(v["high"],4,True)])
    assert z["all"]["low"]>0 and z["br"]["low"]>0 and groups[2][1]["low"]<0<groups[2][1]["high"]
    return page("Validation  /  Partial identification","What could missing readings change?",
        f"""<p class="intro">In the historical J1 versus V3 comparison, the overall gain stays positive for every possible temperature at the missing hours. In São José dos Campos, the same evidence allows either a win or a loss.</p>
        <h2>Mean reduction in absolute error with J1 in °C</h2>
        {table(["Region or city","Missing","Observed","Minimum","Maximum"],rows)}
        <p class="caption">Full 52-week period. Each missing station-hour has three forecasts. Observed results use measured hours in each city. The extremes use the entire schedule with equal city weights. These identification bounds carry no assigned probability.</p>
        <h2>How can we bound the difference without inventing temperatures?</h2>
        <p>If one model predicts 20 °C and the other 22 °C, either error can be very large. The absolute errors differ by at most 2 °C. Outside the range of the two forecasts, the errors grow together.</p>
        <p>With three leads, the difference is piecewise linear between the six forecasts. Evaluating the sum at those six points is sufficient. Each thermometer then has one reading per scenario. An independent test checked changes in slope. All {fmt(audit["checks"],0)} checks agreed to within {scientific(audit["worst"])} °C.</p>
        <h2>What would overturn the overall conclusion?</h2>
        <p>If we also allow each observed reading to move up to 0.5 °C in the worst direction, the overall lower bound falls to {fmt(z["all"]["stressed_low"],4)} °C. In that scenario, the sign is no longer guaranteed.</p>
        {note("Interpretation.", "This analysis holds issued forecasts fixed. Readings received before training or fed into memory could change the forecasts themselves.","warm")}""",
        "Amendments 51q and 51q.1. Local files missing-legacy.json and missing-legacy-audit.json. Diagnostic after selecting J1. Motivated by Horowitz and Manski.")


def tail_stability():
    a=source("numeric-030/review")
    b=source("numeric-040b/review")
    assert a["digits"]==b["digits"]==390 and b["failures"]==0
    tests=[]
    for key,title in [("G_mass","Grid intervals"),("G_exceed","Grid exceedances"),
                      ("A_mass","Adjacent machine numbers"),("K_mass","Knot neighborhoods")]:
        v,w=a["grid"][key],b["grid"][key]
        assert v["n"]==w["n"] and w["zeros_normal"]==0
        tests.append([title,fmt(v["n"],0),fmt(v["zeros_normal"],0),fmt(w["zeros_normal"],0)])
    sample=next(row for row in a["examples"] if row[2:4]==[40.,41.])
    assert sample[4]==0
    return page("Numerical stability  /  Rare events","When zero indicates lost precision",
        f"""<p class="intro">For a logistic pilot with center zero and unit scale, the probability of an outcome between 40 and 41 is {scientific(sample[5])}. Both cumulative probabilities round to one in 64-bit arithmetic. Subtraction returns zero.</p>
        <h2>How many spurious zeros appeared?</h2>
        {table(["Synthetic test","Queries","Version 0.3","Version 0.4"],tests)}
        <p class="caption">We count zeros for probabilities within the normal range of 64-bit numbers. Row totals also include tests near representation limits. The tests span five profiles, two directions and repeated cases at the same boundary. These are dependent numerical tests.</p>
        <h2>A mathematical warning</h2>
        <p>Every interval of positive width has positive mass in the model. Yet beyond 38.072 logistic scales above the original center, the exact cumulative probability rounds to one for every admissible profile. That is about 21 standard deviations. Narrow intervals lose precision to subtraction much sooner.</p>
        <p>The library reflects the curve to compute exceedance probabilities. For an interval, it computes mass under the initial distribution and accounts for the slope of each segment. At a boundary, the model bounds the error from locating the cut at 1.8 times the uncertainty on the probability axis.</p>
        <h2>How much error remains?</h2>
        <p>On the main grid, the largest absolute difference in mass was {scientific(b["grid"]["G_mass"]["absolute"])} relative to a 390-digit decimal calculation. Across {fmt(b["inverse_cases"],0)} inverse queries down to 10⁻³⁰⁰, the maximum relative error was {scientific(b["maximum_inverse_relative"])}.</p>
        {note("Limits on use.", "The calculation can be correct for an unsuitable distribution. This study’s weather data cannot establish calibration at such small probabilities.", "warn")}
        """, "Amendment 51r. Calculation in distribution.rs, proof over the reals in FluxTail.lean and independent grids in numeric-030/review.json and numeric-040b/review.json.")


def sequence():
    q=source("seq-check1/review")
    p=q["best_case_days"]
    count=sum(a["forecasts_each"] for a in q["examples"])
    assert (count,q["all_prefixes"],q["negative"])==(43272,151,25)
    return page("Future protocol  /  Synthetic examples","The cost of checking scores daily",
        f"""<p class="intro">A choice made after seeing the scores remains exploratory. For a future comparison we can set the model pair and question before the first forecast and monitor completed days.</p>
        <h2>When can the last reading arrive?</h2>
        {table(["Sunday","Monday","Tuesday","Wednesday","Thursday","Friday"],[
            ["3 days earlier","2 days earlier","1 day earlier","Target day","Close readings","Compute balance"]
        ])}
        <p>With a 24-hour wait for Wednesday’s last reading, the balance becomes available Friday at 00:00 UTC. In the best case, ignoring the delay would move the conclusion forward by {p["0"]-q["three_day_wrong_at_four"]} days.</p>
        <h2>How long would the best case take?</h2>
        {table(["Planned questions","Error budget per question","First positive bound"],
                        [[fmt(2**k,0),pct(5/(2**k),3,False),str(p[str(k)])+" full days"] for k in [0,1,2,3]])}
        <p class="caption">Total one-sided error budget of 5%. Fixed bet of 1/2. This is a theoretical minimum for this construction. Small gains may never produce a positive bound.</p>
        <h2>What does the balance measure?</h2>
        <p>Each reading takes the worst permitted value across all three leads. A missing reading can take any temperature. We divide the daily reduction in absolute error by the larger of forecast disagreement and a fixed floor.</p>
        <p>We estimate a lower bound on the sum of expected gains at the first issue time for each day. Normalization can reverse the MAE ranking. Check errors in degrees as well.</p>
        {note("Independent check.",f"Across {fmt(count,0)} synthetic pairs, all {q['all_prefixes']} daily totals matched rational arithmetic. The verifier rejected all {q['negative']} tampered files. Neither historical model underwent this test.")}
        ""","Amendment 51s. Synthetic data from seq-check1/review.json. Package forecast-audit 0.2, Evidence.lean and Sequential.lean.")


def labels():
    return label_bands("h51-demo/label-check", R35, False)


def learned_labels():
    return label_bands("h51/label-check", R48, True)


def label_bands(name, root, actual):
    q=source(name,root)
    a,b=q["cases"]
    assert q["mode"] == ("separated" if actual else "simulated")
    assert q["max_normalized_error"]<1e-8 and [a["extra"],b["extra"]]==[0,1]
    rows=[]
    for i,label in enumerate(["No revisions","One, up to 0.5 °C","24, up to 0.5 °C","One, unrestricted","24, unrestricted"]):
        x,y=[(c["stress"][i-1] if i else c["base"])["all"] for c in (a,b)]
        assert x["n"]+y["n"]==q["n"]
        rows.append([label,pct(100*x["direction"],2,False),pct(100*y["direction"],2,False),
                     fmt(x["width_median"],3),fmt(x["width_p95"],3),fmt(x["width_max"],3)])
    intro=f"""<p class="intro">If the provider corrects a training reading, will the median remain on the same side of the initial forecast? We count one correction per station-hour even if it affects all three leads.</p>
        <h2>Guaranteed direction and width of the median range</h2>
        {table(["Revisions","Nominal","Delay","Median","P95","Max."],rows)}
        <p class="caption">Percentages show how many forecasts preserve the correction direction for every admissible optimum. The last three columns give widths in °C under nominal delays. The longer delay adds an hour for the faster service. We used {fmt(q['groups'],0)} training readings and {fmt(q['n'],0)} forecasts across both grids.</p>"""
    if actual:
        detail=f"""<h2>How to interpret a wide range</h2>
        <p>This interval includes both revision effects and optimizer stopping error. If it crosses the initial center, even the sign of the adjustment is uncertain. The bound can be conservative. The worst-case readings may be far apart in time.</p>
        <p>The revision terms come from the model itself. With pilots and all other inputs fixed, the reading changes only the linear term in the final fit. We compute the worst direction per reading before selecting the largest contributions.</p>
        {note("Interpretation limits.","A revision could also affect networks, memory and future inputs. Those paths require a fresh reconstruction. A stable direction can still be wrong.")}"""
    else:
        detail=f"""<h2>A misleading bound for a shared reading</h2>
        <p>We built a case where the energy of the weight change was 1.255. Treating one reading as three separate rows implied an upper bound of 0.832. The thermometer-level bound of 2.495 covered the actual change.</p>
        <p>Across 15 refits with known corrections, all 5,040 probability and quantile comparisons fell within bounds. We included the optimization error of the second interrupted fit.</p>
        {note("Why zero matters.","If the direction is uncertain, the bound allows a reversal. It tells us neither how often this happens nor whether the forecast was accurate.")}"""
    scope="Study stations" if actual else "Simulation"
    return page("Training revisions  /  "+scope,"What if the thermometer reading changes later?",intro+detail,
        "Amendment 51t. "+name+".json. FluxLabels.lean and tests in probability-flux 0.5. Fixed inputs, schedules and pilots. Real arithmetic bounds evaluated in floating point.")


def native_result():
    q=source("native")
    b=q["hourly"]
    z=b["comparisons"]
    check=source("schedule-native")
    assert b["checked"]==648 and b["maximum_error"]<1e-10
    assert check["verified"]>=3000 and check["max_error"]<1e-10
    assert b["paired"]==124971 and b["rows"]==127008
    assert not b["release"]
    def row(k,name):
        levels=[v["scores"] for v in b["performance"][k]["all"]]
        return [name]+[fmt(v["mae"],3) for v in levels[1:]+levels[:1]]+[pct(100*levels[0]["within_one"],2,False)]
    def compare(k,label):
        v=z[k]
        return [label,ci(v["all"]),ci(v["br"]),str(v["all"]["better_weeks"])+"/18"]
    weights=" · ".join(pct(x*100,1,False) for x in q["tree_weight"])
    return page("Rust replication  /  14 cities","J1 remains the hardest baseline to beat",
        f"""<p class="intro">The blend with native trees reduces error relative to V3 in every city. It beats J1 in only four. The mean difference is small and the interval includes both signs.</p>
        <h2>Mean absolute error in °C and hits within 1 °C</h2>
        {table(["System","1 day","2 days","3 days","Mean","Hits"],[row(k,n) for k,n in [("v3","V3"),("J1","J1"),("trees","Trees"),("own","Network and memory"),("published","Rust blend")]])}
        <p class="caption">September 28, 2025 through January 31, 2026 UTC. Cities carry equal weight. The blend assigned tree weights of {weights}, in lead order.</p>
        <h2>How much did the blend reduce error?</h2>
        {table(["Baseline","14 cities","Brazil","Weeks with gains"],[compare("v3__published","V3"),compare("J1__published","J1"),compare("own__published","Without trees")])}
        <p class="caption">Mean relative gains across cities and 95% interval by weekly blocks. The average percentage can differ from the percentage computed from mean errors.</p>
        {note("Same hours.",f"Of {fmt(b['rows'],0)} requested forecasts, {fmt(b['rows']-b['paired'],0)} lacked a matching reading. No system skipped a forecast. Rust and Python agreed on {fmt(b['checked'],0)} values and {fmt(check['verified'],0)} schedule checks.")}
        ""","H35. Sources include native.json, schedule-native.json and paired-trial.json. Earlier work influenced the choice of J1. Historical timing simulation without proof of receipt.")


def native_stress():
    q=source("native")
    s=q["intervals"]
    a=s["published"]["normal"]
    b=s["delayed"]
    h=s["lag"]["mae"]["all"]
    x=q["extremes"]
    def day(k,label):
        m=x["max"][k]["all"]
        l=x["min"][k]["all"]
        assert m["counts"]["sao_jose_dos_campos"]%3==0
        return [label,fmt(m["pairs"],0),fmt(m["counts"]["sao_jose_dos_campos"]/3,0),
                fmt(m["all"]["mae"]["point"],3),fmt(l["all"]["mae"]["point"],3)]
    missed=source("missing-native")["v3"]["all"]
    return page("Rust replication  /  Sensitivity tests","What changes when data arrive late?",
        f"""<p class="intro">Waiting one hour for airport bulletins and 24 hours for the slower service in the reconstruction increases error by {pct(-h["gain"],2,False)}. The loss appears in all 18 weeks.</p>
        {table(["Data arrival","Error in °C","Within 1 °C","CRPS in °C","80% interval"],[[label,fmt(v["mae"],4),pct(100*v["within_one"],2,False),fmt(v["crps"],4),pct(100*w["coverage"],2,False)] for label,v,w in [("Historical",a,s["published"]["declared_80"]),("With delay",b,b["p80"])]])}
        <p class="caption">Lower CRPS indicates a better distribution forecast. The last column measures calibrated interval coverage. The delays are working assumptions. Only receipt records can establish actual arrival times.</p>
        <h2>Which days count toward highs and lows?</h2>
        {table(["Required readings","Pairs","Days in SJC","High","Low"],[day("reported","17 or more"),day("p90","90% or more"),day("complete","All")])}
        <p class="caption">Errors in °C. Each pair represents one station, day and lead. There are three leads per day. Completeness changes the sample. In São José dos Campos, one complete day ends up representing the entire station.</p>
        <h2>What about missing readings?</h2>
        <p>With each forecast fixed, even allowing any temperature for missing hours, the hourly advantage over V3 lies between {fmt(missed['low'],4)} and {fmt(missed['high'],4)} °C on the full schedule.</p>
        {note("Limits of robustness.",f"If observed readings can also be off by up to 0.5 °C in the worst joint direction, the lower bound falls to {fmt(missed['stressed_low'],4)} °C. The gain is no longer guaranteed.")}
        ""","H35. Sources include native.json, missing-native.json and missing-native-audit.json. The 679 missing hourly readings correspond to 2,037 forecasts without observations.")


def attr_simulation():
    return attribution("h51-demo", R35, False)


def attr_weather():
    return attribution("h51", R48, True)


def attribution(folder,root,weather):
    med=source(folder+"/parts-forecast",root)
    loss=source(folder+"/parts-score",root)
    assert med["mode"]==loss["mode"]==("separated" if weather else "simulated")
    assert med["features"]==loss["features"] and len(med["features"])==26
    assert all(max(v["max_error"])<1e-8 for obj in (med,loss) for v in obj["results"])
    assert all(i["n"]>=j["n"] for i,j in zip(med["results"],loss["results"]))
    curves=[r["all"] for r in med["results"]]
    errors=[r["all"] for r in loss["results"]]
    names=[("level","Level and lead"),("environment","Spread, data and physics"),("magnitude","Deviation magnitude"),
           ("signed","Signed deviations"),("total","Total adjustment")]
    rows=[[label,fmt(curves[0][k]["mean"],4,True),fmt(curves[0][k]["mean_abs"],4),
            fmt(errors[0][k]["mean"],5,True),fmt(errors[1][k]["mean"],5,True)] for k,label in names]
    total=curves[0]["total"]
    count=sum(v["n"] for v in med["results"])
    lcount=sum(v["n"] for v in loss["results"])
    area="Study stations" if weather else "Synthetic data"
    signed=curves[0]["signed"]
    text=f"""<p class="intro">How far did each input move the median? Once the reading arrived, how did the same term contribute to distribution error? The baseline here is the logistic pilot with all profiles set to zero.</p>
        <h2>Breaking down the correction in °C</h2>
        {table(["All leads","Mean","Magnitude","Δ CRPS","With delay"],rows)}
        <p class="caption">The first two numeric columns show the mean median shift and mean absolute shift under primary timing. The last two show the change in CRPS under each schedule. A negative change in loss means improvement.</p>
        <h2>Where contributions cancel</h2>
        <p>The sum of the magnitudes of all 26 contributions averaged {fmt(total['gross'],4)} °C. Summing the contributions for each forecast before taking the absolute value yielded a shift of {fmt(total['mean_abs'],4)} °C. Signed deviations and their interactions moved the median by {fmt(signed['mean_abs'],4)} °C in absolute terms.</p>
        <p>We weighted stations equally. We verified {fmt(count,0)} median decompositions and {fmt(lcount,0)} loss decompositions across both grids. A second calculation allocated CRPS interactions by adding each variable first and last while holding weights fixed.</p>
        {note("How to challenge this result.","Identical inputs can trade contributions without changing any forecast. Evidence about signal value comes from experimental controls and the fit without signed variables. The contribution column alone cannot establish a physical cause.")}
        """
    return page("Fit decomposition  /  "+area,"How do inputs share the adjustment?",text,
        f"Amendment 51u. {folder}/parts-forecast.json and parts-score.json. FluxParts.lean and probability-flux 0.6. The forecast version remains frozen.")


def preparation():
    q=source("separation-audit")
    s=q["selection"]
    assert q["sha256"]=="aba9175a91c4ee5ac4ddfdd29fa2d268b629bf15f11c23ff59376714fe4515db"
    assert s["prefix_selection"]==s["old"]-len(s["excluded"])+len(s["included"])
    assert q["features"]==59*q["slots"] and max(q["max_thousandths"].values())==1
    assert q["clipped"]==0 and q["max_label_error"]<.0011
    assert abs(q["independent_sd"]-q["sd_unit"])<1e-10
    return page("Preparation  /  Preventing leakage","Which stations can train the networks?",
        f"""<p class="intro">Selecting a station because it will operate reliably next year already uses future information. Even an excluded station can affect the forecast if it contributed to the mean used to transform inputs.</p>
        {big([(fmt(s["prefix_selection"],0),"stations after distance and coverage filters"),(fmt(s["min_separation_km"],2)+" km","distance from the cities to the nearest auxiliary station"),(fmt(q["mask"],0),"training examples with available outcomes")])}
        <h2>Reconstruction from the original stations</h2>
        {table(["Operation","Safeguard at each step"],[
            ["Distance",f"Start with {s['original']} stations. Keep the {s['far']} more than 150 km from all 14 cities."],
            ["Coverage","Require at least half of the temperatures from February 1, 2024 through January 22, 2025. Ignore indicators computed over both years."],
            ["Scale",f"Estimate input moments only for those dates and stations. The response scale uses {fmt(q['prefix'],0)} exemplos."],
            ["Cleaning","Allow at least 48 hours for errors used as inputs. The repeated-reading filter can look ahead up to 17 hours."],
            ["Cutoff","Retain data only through September 18, 2025. Omit two additional days of outcomes at each fitting boundary."],
        ],"text mini")}
        <p>Relative to the {s["old"]} replication stations, we added {len(s["included"])} and removed {len(s["excluded"])}. The sampling phase on the three-hour grid, handling of missing data and wind and rain representations also changed.</p>
        <h2>Check against a second implementation</h2>
        <p>The programs agreed on which stations, hours and outcomes to include. Of {fmt(q["features"],0)} input values, {fmt(q["shifted"],0)} differed by one unit in the last stored digit, equivalent to 0.001 on the training scale. The largest absolute difference in the standardized response was {fmt(q["max_label_error"],7)}.</p>
        {note("Remaining uncertainty.","We do not know how the 618 stations were selected or when the first versions of the zero- to six-hour forecasts arrived. Those short forecasts support auxiliary training. The one- to three-day comparison uses a different schedule.","warm")}
        ""","Amendments 47 and 48. Checks in examples/prepare_pool.rs and separation_review.py. Local source separation-audit.json. No individual filter can account for the new training result on this evidence alone.")


def tests_in(log):
    values=re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored",log)
    assert values and all(b=="0" for a,b,c in values) and "test result: FAILED" not in log
    return [sum(int(v[i]) for v in values) for i in (0,2)]


def engineering():
    versions=source("versions")
    old,kit=[versions[key]["metrics"] for key in ("0.1.0","0.6.0")]
    assert old==kit and kit["different"]==0 and kit["models"]==5
    log=test_log("all-rust6")
    lean=test_log("current-lean-train")
    infer=test_log("current-lean-infer")
    dist=test_log("isolation-060")
    counts=[]
    for stage,desc,extras in [("TRAIN","Training",lean+test_log("current-forward")),
                              ("EXAMPLES","Examples",None),("INFERENCE","Inference",infer)]:
        passed,skipped=tests_in(log.split("### "+stage+"\n")[1].split("### ")[0])
        other=tests_in(extras) if extras else [0,0]
        assert other==[skipped,0] and "### SUCCESS" in log
        counts.append([desc,str(passed),str(skipped),str(passed+skipped)])
    assert [r[1:] for r in counts]==[["360","4","364"],["31","0","31"],["279","3","282"]]
    assert "protected 2127 forecasts including 42 first, 5937 later forecasts changed" in test_log("current-forward")
    def total(q):
        return tuple(map(int,re.search(r"Axiom audit passed for (\d+) theorem declarations in (\d+) modules",q).groups()))
    nt,nm=total(test_log("formal-55a"))
    sf,sm=total(dist)
    assert (nt,nm,sf,sm)==(1124,55,169,11)
    assert "probability-flux-0.6.0.tar.gz: OK" in dist and "forecast-audit-0.2.0.tar.gz: OK" in dist
    ref=[]
    for q in [lean,infer]:
        ref.append([float(re.search(r"1296 rational ranks, largest absolute difference ([\deE+.-]+)",q)[1]),
                    float(re.search(r"300 histories, largest relative difference ([\deE+.-]+)",q)[1])])
    assert max(max(row) for row in ref)<1e-12
    return page("Engineering  /  Reproduction and limitations","How to verify the library in a separate directory",
        f"""<p class="intro">A Rust client can use the package independently of the weather repository. The evaluator has a separate package, so users can swap estimators while keeping the comparison rules fixed.</p>
        <h2>Two local archives without station data</h2>
        <p><b>probability-flux 0.6.0.</b> Accepts the initial center and spread, bounded inputs and reference times. Learns correction weights. Provides medians, probabilities, explanations and sensitivity estimates. In a synthetic test, the original code and the package reproduced all five fits and the {fmt(kit['fields'],0)} numeric fields of {fmt(kit['forecasts'],0)} forecasts.</p>
        <p><b>forecast-audit 0.2.0.</b> Checks forecasts against a fixed schedule, measures errors and scores distributions using quantiles. An isolated installation rebuilt both packages with Cargo offline and tested communication between them.</p>
        <h2>Current test suite including the issue schedule</h2>
        {table(["Configuration","Regular suite","Separate runs","Total"],counts)}
        <p class="caption">Separate tests require Lean or a long simulation. Several tests run in both configurations. Summing rows would double-count cases.</p>
        <h2>What formal verification adds</h2>
        <p>The axiom audit examined {fmt(nt,0)} theorem declarations in {nm} modules. The standalone estimator includes a subset of {sf} declarations in {sm} modules. The rational reference in Lean checked 1,296 distribution calculations and 300 memory histories in each configuration. Differences stayed below 10⁻¹² in absolute terms for distributions and relative terms for memory.</p>
        {note("Scope of the proof.","Guarantees depend on each theorem’s assumptions. Numerical checks cover finite inputs. Correctness of the compiled program and future weather performance remain separate questions.")}
        ""","Local records all-rust6, formal-55a, current-lean-train, current-lean-infer, current-forward and isolation-060. Reproduction in research/README.md and formal/README.md. Packages in data/cache/packages/en-US.")


def collective():
    simulated=source("verdict-51/synthetic")
    assert simulated["mode"]=="synthetic" and simulated["scheduled"]==127008
    assert simulated["reference"]["checks"]==4002 and simulated["cell_and_student"]["max_error"]<1e-8
    trial=test_log("gate-roundtrip1")
    assert "roundtrip 5461344 fields" in trial and "'checks': 40, 'max_error': 0.0" in trial
    return page("Decision  /  Formal counterexamples","Did both metrics improve in the same places?",
        f"""<p class="intro">A forecast can improve the central estimate and worsen the uncertainty interval. Both measures must improve together in the same cities and weeks.</p>
        <h2>What separate counts miss</h2>
        {table(["All leads","MAE wins","CRPS wins","Minimum overlap","Required"],[
            ["14 cities","10","10","6","10"],
            ["18 weeks","12","12","6","12"],
        ])}
        <p>Suppose absolute error fell in cities 1–10 and distribution error fell in cities 5–14. Only cities 5–10 appear on both lists. Each minimum can be met separately while the joint requirement fails. Lean verified the examples and bounds in the table.</p>
        <h2>Changing the denominator can reverse the sign</h2>
        {table(["Synthetic case","Baseline","Candidate","Relative gain"],[
            ["City A","0.50 °C","0.45 °C","+10.00%"],
            ["City B","1.50 °C","1.58 °C","−5.33%"],
            ["Mean gain","—","—","+2.33%"],
            ["Reduction in mean error","1.00 °C","1.015 °C","−1.50%"]
        ])}
        <p>With equal numbers of readings in the two cities, the average percentage gain favors the candidate. The reduction computed from the two mean errors favors the baseline. The study chose the first definition before comparison.</p>
        {note("Independent check.",f"Rust and Python agreed on all 40 requirements in a synthetic schedule with {fmt(simulated['paired_rows'],0)} valid comparisons. The reader rejected six deliberate errors. Rust recomputes the losses for Gaussian baselines and reuses the individual H51 CRPS values checked by integration.")}
        ""","JointDecision.lean, amendment 51v and tests in verdict.rs and test_verdict.py. These synthetic values illustrate possible decision errors.")


def fit_profile():
    import struct
    info=source("h51/fit",R48)["full"]
    audit=source("h51/audit-fit",R48)
    model=R48/"h51/full.flux"
    payload=model.read_bytes()
    identity=hashlib.sha256(payload).hexdigest()
    DATA[str(model.relative_to(ROOT))]=identity
    assert identity==audit["models"]["full"]["sha256"]
    tag,clock,j,k,n,cut=struct.unpack_from("<8sBBBQq",payload)
    assert (tag,clock,j,k,n,cut)==(b"PRBFLX01",1,20,26,audit["eligible"],488472)
    cursor=27
    rows=[]
    names=variable_names()
    budget=0.
    for name in info["schema"]:
        size=payload[cursor]
        assert name==payload[cursor+1:cursor+1+size].decode()
        cursor+=1+size
        profile=struct.unpack_from("<20d",payload,cursor)
        cursor+=160
        if not any(profile):continue
        budget+=max(map(abs,profile))
        # Each of the 20 cells had probability 0.05 before adjustment.
        contributions=[5*math.fsum(profile[i:i+5]) for i in range(0,20,5)]
        assert abs(sum(contributions))<1e-10
        def item(v):
            color=GREEN if v>0 else ORANGE
            return f'<span style="color:{color}">{fmt(v,2,True)}</span>'
        rows.append([names[name]]+[item(x) for x in contributions])
        if name=="aifs":aifs=contributions
    assert cursor==len(payload) and abs(budget-info["budget"])<1e-10 and len(rows)==info["active"]
    gap=info["gap"]
    return page("Fit  /  Training weather data","Where did the learned weights move probability?",
        f"""<p class="intro">Each input moves probability among four temperature ranges. Each row sums to zero before rounding.</p>
        {big([(fmt(n,0),"training examples over 232 days"),(f"{len(rows)} of {k}","inputs with active weights"),(fmt(len(payload),0)+" bytes","in the final correction file")])}
        <h2>Change in percentage points per unit of input</h2>
        {table(["Transformed input","Coldest 25%","25–50%","50–75%","Warmest 25%"],rows,"mini")}
        <p class="caption">Each range starts with 25% probability. Deviations for trees and the global mean use the local forecast as a reference. In practice these terms change together.</p>
        <p><b>Example.</b> An isolated one-unit increase in the normalized AIFS deviation would change the probability of the warmest range by {fmt(aifs[-1],2,True)} points and the coldest by {fmt(aifs[0],2,True)}. The observed contribution depends on the forecast.</p>
        {note("Training reached the planned limit.",f"Training CRPS fell from {fmt(info['initial'],5)} to {fmt(info['crps'],5)} °C. After {info['steps']} steps, the estimated upper bound on the distance to the minimum penalized loss was {fmt(gap,6)} °C. Only subsequent days can reveal whether the fit transfers.")}
        ""","Local sources in h51/full.flux, fit.json and audit-fit.json. The weight file requires initial forecasts and transformed inputs.")


def separated_result():
    q=source("comparison",R48)
    assert not q["release"] and all(q["invariants"].values())
    n=q["hourly"]
    a=q["comparisons"]
    c=n["comparisons"]
    old=source("native")
    assert n["rows"]==127008 and n["paired"]==124971
    assert n["maximum_error"]<1e-10 and q["scheduled"]["max_error"]<1e-10
    assert q["scheduled"]["verified"]>0
    rows=[]
    for key,name in [("network","Raw network"),("own","With memory"),("published","With trees")]:
        v=a[key]["overall"]
        assert v["missing"]==0
        rows.append([name,fmt(v["original"]["mae"],4),fmt(v["corrected"]["mae"],4),ci(v["mae"]["all"],3),ci(v["crps"]["all"],3)])
    scores=a["published"]["overall"]
    mae=scores["mae"]["all"]
    margin=("The interval rules out a loss of 0.50% or more." if a["published"]["no_material_loss_in_interval"]
            else "The interval allows a loss of at least 0.50%.")
    comp=[]
    for label,ref in [("V3","v3"),("J1","J1"),("Without trees","own")]:
        v=c[ref+"__published"]
        comp.append([label,ci(v["all"]),ci(v["br"]),str(v["all"]["better_cities"])+"/14",str(v["all"]["better_weeks"])+"/18"])
    assert abs(old["hourly"]["performance"]["published"]["all"][0]["scores"]["mae"]-scores["original"]["mae"])<1e-7
    return page("H48  /  Geographic and temporal separation","How much did separating training data change?",
        f"""<p class="intro">The same seeds generated six new networks. Training used 492 auxiliary stations with selection and scales based on past data. The evaluation kept the same hours and cities.</p>
        <h2>H48 versus the H35 replication</h2>
        {table(["Stage","Before · °C","After · °C","MAE gain","CRPS gain"],rows,"mini")}
        <p class="caption">The first two numeric columns give mean absolute error. Each gain averages 14 relative reductions by city. Brackets show 95% intervals from 18 weekly blocks. CRPS uses the Gaussian approximation for each forecast.</p>
        <p>The blend changed by {pct(mae["gain"],3)} in MAE. {margin} Station selection, scaling and cleaning changed together. One comparison measures their combined effect.</p>
        <h2>How H48 performed against the baselines</h2>
        {table(["Baseline","MAE gain","Brazil","Cities","Weeks"],comp)}
        <p class="caption">The last two columns count where error fell. Labels and data availability follow the historical reconstruction. The next section tests bulletin delays.</p>
        {note("Control preserved.",f"Standalone trees, historical block forecasts and rain and storm series stayed identical. Rust and Python agreed on {fmt(q['scheduled']['verified'],0)} joint schedule checks.")}
        ""","Amendment 48. Files comparison.json and paired-both.json in r48. The experiment evaluates repaired preparation in frozen code. The original list of 618 stations remains a limitation.")


def separated_scale():
    q=source("comparison",R48)
    a=q["comparisons"]["published"]
    s=q["intervals"]
    e=q["extremes"]
    g=s["lag"]["mae"]["all"]
    n=q["seeds"]["final"]
    se=[n["scores"]["last"+str(i)]["mae"] for i in range(1,4)]
    rows=[]
    for i,v in enumerate(a["leads"]+[a["overall"]]):
        b=v["corrected"]
        rows.append([["24 h","48 h","72 h","All leads"][i],fmt(b["mae"],4),fmt(b["rmse"],3),fmt(b["bias"],3,True),
                     pct(100*b["within_one"],2,False),fmt(b["crps"],4)])
    delay=s["delayed"]
    day=[]
    for key,desc in [("reported","17 or more readings"),("p90","At least 90%"),("complete","All hours")]:
        hi,lo=[e[k][key]["all"] for k in ("max","min")]
        assert hi["pairs"]==lo["pairs"]
        day.append([desc,fmt(hi["pairs"],0),fmt(hi["counts"]["sao_jose_dos_campos"]/3,0),fmt(hi["all"]["mae"]["point"],3),fmt(lo["all"]["mae"]["point"],3)])
    return page("H48  /  Accuracy and sensitivity","The baseline before correction",
        f"""<p class="intro">Evaluating the new estimator requires a baseline that can use the same bulletins at the same time. First we measured what happens when this information arrives late.</p>
        <h2>H48 under historical timing</h2>
        {table(["Lead","MAE","RMSE","Bias","Within 1 °C","CRPS"],rows)}
        <p class="caption">Values in °C except for hit rates. Positive bias indicates forecasts that are too warm. Root mean squared error (RMSE) gives greater weight to large misses.</p>
        <p>The three standalone networks without event memory or trees had MAEs of {", ".join(fmt(v,4) for v in se)} °C. Averaging the three forecasts yielded {fmt(n["scores"]["last0"]["mae"],4)} °C.</p>
        {note("Waiting for bulletins.",f"Waiting one hour for METAR and 24 hours for the slower source brings MAE to {fmt(delay['mae'],4)} °C and CRPS to {fmt(delay['crps'],4)} °C. The MAE gain relative to historical timing is {ci(g,3)}. This delayed version is the H51 baseline.")}
        <h2>Extremes by local day</h2>
        {table(["Criterion","Pairs","Days in SJC","High · °C","Low · °C"],day)}
        <p class="caption">The last columns show MAE. Each day has three leads. SJC stands for São José dos Campos. Changes in the sample prevent attributing row differences to the model.</p>
        ""","Amendment 48. Data from comparison.json, seeds.csv and lagged.csv. The delays are prespecified scenarios. Verifying timing requires receipt records.")


def open_result():
    v=source("h51/verdict",R48)
    second=source("h51/verdict-second",R48)
    d=v["decision_gate"]
    assert second["mode"]=="separated" and second["scheduled"]==127008 and second["paired_rows"]==124971
    assert second["decision"]["verdict"]==d["verdict"] and sorted(d["failed"])==second["decision"]["failed"]
    assert second["decision"]["criteria"]==40 and not d["release"] and not second["decision"]["release"]
    assert sum(len(group) for group in d["checks"].values())==40
    return v


def actual_loss():
    v=open_result()
    q=v["primary"]
    u=v["metrics"]
    gate=v["decision_gate"]
    full=u["full"]
    base=u["lagged"]
    rows=[]
    for i,label in enumerate(["14 cities","Brazil","24 h","48 h","72 h","Extra delay"]):
        def pick(p):
            if i==5:return v["delayed"][p]["all"]
            return q[p][("all","br")[i]] if i<2 else q[p]["lead"][i-2]["all"]
        rows.append([label,ci(pick("mae"),3),ci(pick("crps"),3)])
    test=[]
    for k in ("mae","crps"):
        a=q[k]["all"]
        assert a["valid_draws"]==4096 and a["kept"]==124971
        test.append([k.upper(),fmt(base[k],5),fmt(full[k],5),
            str(a["better_cities"])+"/14",str(a["better_weeks"])+"/18",
            f'[{fmt(a["bootstrap"][0],3)} to {fmt(a["bootstrap"][1],3)}]'])
    return page("H51  /  Performance after fitting","Did the gain last through the next 126 days?",
        f"""<p class="intro">H51 received the same forecasts and waited as long for bulletins as the H48 baseline. We held correction weights fixed and compared both forecasts in 124,971 cases with readings.</p>
        <h2>Absolute error and distribution error in °C</h2>
        {table(["Loss","H48","H51","Cities","Weeks","Bootstrap CI · %"],test,"mini")}
        <p class="caption">MAE measures the mean absolute error of the predicted median. CRPS evaluates probabilities over the entire temperature range. Lower values are better. Counts indicate where H51 reduced loss. The last interval uses 4,096 bootstrap samples of 18 complete weeks, keeping cities together.</p>
        <h2>Relative reduction and 95% interval using weekly blocks</h2>
        {table(["Subset","MAE gain","CRPS gain"],rows)}
        <p class="caption">Positive values favor H51. The t intervals use weekly blocks. Each location has equal weight. Averaging city gains can give a different result from taking the ratio of mean errors. The extra-delay test allows two hours for METAR and keeps the other source at 24 hours.</p>
        {note("Prespecified criterion.",f"Both losses had to fall by at least 0.50% and improve in the same 10 cities and 12 weeks. The overlap was {gate['both_cities']} cities and {gate['both_weeks']} weeks. The largest one-sided p-value was {fmt(gate['p_joint'],5)} against a limit of 0.01.")}
        ""","Amendments 51 and 51v. Sources in r48/h51/verdict.json and verdict-second.json. The intervals are exploratory. Selection across earlier experiments limits interpretation.")


def actual_controls():
    v=open_result()
    r=v["comparisons"]
    q=v["metrics"]
    rows=[]
    for k,label in [("v3","Historical V3"),("J1","Historical J1"),("lagged","Delayed H48"),("pilot","Gaussian pilot"),
                    ("logistic","Logistic pilot"),("static","Lead and level only"),("magnitude","Unsigned deviations")]:
        x=q[k]
        c=r[k] if k!="lagged" else v["primary"]
        has="crps" in c
        rows.append([label,fmt(x["mae"],5),fmt(x["crps"],5) if has else "—",
                     pct(c["mae"]["all"]["gain"],3),pct(c["crps"]["all"]["gain"],3) if has else "—"])
    x=q["full"]
    rows.append(["Full H51",fmt(x["mae"],5),fmt(x["crps"],5),"—","—"])
    placebo=[]
    for k,label in [("placebo_old","Shifted inputs"),("placebo_residual","Permuted residuals")]:
        placebo.append([label]+[ci(v[k][p]["all"],3) for p in ("mae","crps")])
    both=v["primary"]
    lost=[]
    for field,name in [("delete_city","One city"),("delete_week","One week")]:
        def spread(k):
            a=both[k][field]
            return f'{pct(min(a),3)} to {pct(max(a),3)}'
        lost.append([name,spread("mae"),spread("crps")])
    return page("H51  /  Negative controls and stability","What did the correction add?",
        f"""<p class="intro">A gain attributed to learning must exceed what we could achieve by changing the distribution family or refitting a constant for each lead.</p>
        {table(["Baseline","MAE · °C","CRPS · °C","H51 · MAE","H51 · CRPS"],rows,"mini")}
        <p class="caption">The last two columns show the gain of H51 against each row’s baseline. We evaluated only point forecasts for V3 and J1. The Gaussian pilot uses the pilot center and the same initial scale as the logistic version.</p>
        <h2>Did the control also improve?</h2>
        {table(["Control","MAE gain","CRPS gain"],placebo)}
        <p class="caption">The first control competes against the lead-and-level fit. The second competes against the logistic pilot. Positive values favor the control. The rule required neither control to improve either metric.</p>
        <h2>What changes if we remove an entire group?</h2>
        {table(["Omitted group","MAE gain range","CRPS gain range"],lost)}
        <p>We removed each group once with fixed weights. Each range gives the extremes of the comparison with H48. This measures influence on the score. How sensitive the fit is to new data remains a separate question.</p>
        ""","Amendments 51, 51a and 51h. Source in r48/h51/verdict.json. The protocol rules out substituting a control for the designated estimator.")


def actual_calibration():
    v=open_result()
    data=v["metrics"]
    point=[]
    bands=[]
    for k,name in [("lagged","H48"),("full","H51")]:
        s=data[k]
        point.append([name,fmt(s["rmse"],4),pct(s["within_one"]*100,3,False),fmt(s["bias"],4,True),
                      fmt(s["max_too_warm"],2,True),fmt(-s["max_too_cold"],2,True)])
        for percent in [80,95]:
            a=s["p"+str(percent)]
            bands.append([name+" · "+str(percent)+"%",pct(a["coverage"]*100,2,False),fmt(a["width"],3),
                          pct(a["low"]*100,2,False),pct(a["high"]*100,2,False),fmt(a["score"],4)])
    rows=[]
    for key,label in [("cold","Colder than baseline"),("warm","Warmer than baseline"),("own_hit","Within 1 °C of own forecast")]:
        a,b=[data[k][key] for k in ("lagged","full")]
        rows.append([label,fmt(a["brier"],5),fmt(b["brier"],5),pct(100*a["absolute_gap"],2,False),pct(100*b["absolute_gap"],2,False)])
    calibrated=v["native_calibrated"]
    return page("H51  /  Calibration, hits and tails","Are the intervals reliable?",
        f"""<p class="intro">A wider interval can cover more readings. The criterion therefore accounts for coverage, width and the cost of missing an observation.</p>
        {table(["Model","RMSE","Within 1 °C","Bias","Too warm","Too cold"],point,"mini")}
        <p class="caption">All measures except the hit rate are in °C. The last two columns show the largest errors in each direction across all available cases.</p>
        <h2>Central intervals and misses on each side</h2>
        {table(["Interval","Coverage","Width","Below","Above","Score"],bands)}
        <p class="caption">Width and score in °C. Lower scores are better. Below and above refer to the reading. The H51 decision rule uses a Gaussian baseline. Separately, the calibrated 80% interval from H48 covered {pct(100*calibrated["coverage"],2,False)} of cases.</p>
        <h2>When the forecast gives a probability</h2>
        {table(["Event","Brier H48","Brier H51","H48 gap","H51 gap"],rows,"mini")}
        <p>The first row tracks readings more than 1 °C below the H48 forecast. The second tracks readings more than 1 °C above it. The third uses a different event for each model and provides an individual diagnostic.</p>
        <p class="caption">The Brier score averages squared probability errors. The gap compares predicted probabilities with observed frequencies in probability bins. Each case with a reading counts once in this table.</p>
        ""","Source in r48/h51/verdict.json. Coverage failures and error concentration require new measurements on independent data.")


def issue_calendar():
    log=test_log("issue-calendar1")
    theorem=test_log("formal-50c")
    assert tests_in(log)==[28,0] and "Axiom audit passed" in theorem and "Formal.IssueHours checked" in theorem
    assert "test same_count_with_one_replacement_cannot_look_complete ... ok" in log
    assert "test independent_wall_calendar_covers_empty_directory_and_all_phases ... ok" in log
    table1=table(["Synthetic set","Files","Hours covered","Pairs per city","MAE in °C"],[
        ["Full schedule","8","8 of 8","108",fmt(7*24/108,3)],
        ["Time replaced","8","7 of 8","84",fmt(0,3)],
    ],"mini")
    return page("Operational checks  /  Synthetic trial","The day error dropped to zero",
        f"""<p class="intro">A service can improve its apparent average simply by skipping the hardest hours. Counting existing files misses this failure.</p>
        <h2>A late replacement for a missing forecast</h2>
        <p>We created eight runs three hours apart. Only the first missed, by 7 °C in each of the 24 forecast hours. All later runs hit every observed hour. We dropped the first run and added an off-schedule one.</p>
        {table1}
        <p class="caption">Synthetic February 29 example. Each bulletin forecasts the next 24 hours. Fewer readings are available for later runs at the cutoff. We count each forecast and issue time even when two forecasts target the same reading.</p>
        <h2>Coverage criterion</h2>
        <p>The Rust routine generates the issue schedule before checking files. A 30-day window has 240 issue times in 720 complete UTC hours. One missing issue makes coverage partial. An off-schedule forecast or one from another generation cannot fill the gap.</p>
        <p>The check reports how many runs were present and which hours were absent. A model change can also leave a window incomplete. Files from an earlier generation stay separate.</p>
        {note("Mathematical limit.", "With only nonnegativity assumed, one hidden error can exceed any finite bound without changing any known loss. A physical ceiling or bounded loss permits tighter limits.")}
        <p>Lean verified the conditions. Rust passed 28 tests of scheduling, storage, metrics and display, including an empty schedule for all 24 starting hours. The provider’s clock still needs external evidence.</p>
        ""","Amendment 51w, formal/Formal/IssueHours.lean and tests/issue_calendar.rs. Local code for future monitoring. This synthetic case does not measure missing production runs.")


def actual_stability():
    v=open_result()
    a=v["physical_limits"]
    f=source("h51/fit-band",R48)
    e=source("h51/envelope",R48)
    assert f["mode"]==e["mode"]=="separated" and len(f["cases"])==2
    assert a["maximum_fraction_used"]<=1+1e-9 and f["cases"][0]["all"]["n"]==127008
    rows=[]
    for case,label in zip(f["cases"],["1 h delay","2 h delay"]):
        u=case["all"]
        assert u["down"]+u["up"]+u["unresolved"]==u["n"]
        rows.append([label,pct(100*u["direction"],2,False),fmt(u["unresolved"],0),
                     fmt(u["width_median"],4),fmt(u["width_p95"],4),fmt(u["width_max"],4)])
    box=e["metrics"]["median"]
    return page("H51  /  Mathematical limits","When the correction cannot reach the observation",
        f"""<p class="intro">Even before seeing the temperature, we know how far the median can move. The maximum distance from the initial center is {fmt(a['median_limit_sd'],4)} times the initial standard deviation.</p>
        {big([(fmt(a["mean_radius"],3)+" °C","mean allowed radius"),(fmt(a["mean_movement"],3)+" °C","mean absolute shift"),(pct(100*a["outside"],1,False),"readings out of reach")])}
        <p>Even choosing the best possible median after seeing each reading, a model subject to this constraint would have an MAE of at least {fmt(a["lower_mae"],4)} °C. In {pct(100*a["cannot_match_reference"],2,False)} of cases, the smallest possible error already exceeds the H48 error. These bounds depend on the starting forecast and may be optimistic.</p>
        <h2>Uncertainty from stopping after 512 steps</h2>
        {table(["METAR","Stable sign","Uncertain","Median","P95","Largest"],rows,"mini")}
        <p class="caption">The range contains medians compatible with the optimum of the same penalized objective. The stable sign column counts corrections that retain their direction throughout. The last three columns show widths in °C. A wide range can reflect a conservative bound.</p>
        <h2>Inputs can change too</h2>
        <p>Changing only the delay shifted the median by an average absolute amount of {fmt(box["two_inputs"]["mean"],4)} °C. Allowing each input to vary independently between the two versions produced a mean width of {fmt(box["whole_box"]["mean"],4)} °C. The largest was {fmt(box["whole_box"]["maximum"],4)} °C.</p>
        {note("Two kinds of uncertainty.", "The first analysis varies the fit with inputs fixed. The second fixes weights and varies inputs, including combinations that may never occur in the atmosphere. Neither provides a prediction interval for a temperature reading.")}
        ""","See r48/h51/fit-band.json, envelope.json and verdict.json. We computed stability ranges before joining verification readings.")


def actual_thresholds():
    q=source("h51/decision-audit",R48)
    a=q["regions"]["all"]
    b=q["regions"]["br"]
    assert a["cells"]==210 and b["cells"]==60 and q["largest"]<1e-9
    lines=[]
    for r,name in [(a,"14 cities"),(b,"Brazil")]:
        for k in ("mae","wis"):
            v=r[k]
            lines.append([name,k.upper()]+[fmt(z,5,True) for z in v["worst"]])
    rows=[]
    for k,name in enumerate(["2.5%","10%","50%","90%","97.5%"]):
        rows.append([name,f'{a["adverse_by_level"][k]} of 42',f'{b["adverse_by_level"][k]} of 12'])
    return page("H51  /  Threshold decisions","Who loses at each threshold?",
        f"""<p class="intro">Decisions about heat above 30 °C depend on errors near that threshold. We tested every decision change in the available forecasts.</p>
        <h2>How many combinations had at least one worse range?</h2>
        {table(["Quantile","14 cities","Brazil"],rows,"mini")}
        <p>Across {a["adverse"]} of {a["cells"]} city, lead and quantile combinations, H51 had higher loss on some temperature interval. Even a narrow interval counts. This frequency describes the sample and cannot estimate risk for a particular user.</p>
        <h2>Minimum gain in °C under different priorities</h2>
        {table(["Region","Loss","1×","1.25×","2×","5×"],lines,"mini")}
        <p class="caption">The first scenario weights all thresholds equally. In the others, temperatures where H51 loses can carry up to the stated multiple. Preferences vary by location, lead and quantile but stay fixed across days. Negative values favor H48.</p>
        <p>WIS combines median error with widths and penalties for the 80% and 95% intervals. It summarizes five forecast quantiles. The primary CRPS test considers the entire distribution.</p>
        {note("Using the diagnostic.","Actual thresholds and costs must be chosen before evaluation. Selecting the most favorable range after seeing the data would invalidate the interpretation.")}
        ""","Amendment 51j. Data and counterexamples in r48/h51/decision-profile.json, checked in decision-audit.json. The threshold analysis supplements the registered H51 criterion.")


def actual_absences():
    q=source("h51/missing-flux",R48)
    d=source("h51/gap-check",R48)
    assert d["rows"]==679
    rows=[]
    for key,k in [("all","14 cities"),("br","Brazil")]:
        a=q["lagged"][key]
        b=d[key]
        for metric,s in [("MAE",a),("CRPS",b)]:
            assert s["low"]<=s["high"]
            rows.append([k,metric]+[fmt(s[x],5,True) for x in ("gain","low","high")])
    return page("H51  /  Sensitivity to missing data","How much could the 679 missing readings change?",
        f"""<p class="intro">We hold every forecast fixed. Each missing reading can take any value in °C. The same value must apply to all three leads targeting that hour.</p>
        <h2>H51 gain in °C over delayed H48</h2>
        {table(["Region","Loss","Observed","Worst bound","Best bound"],rows,"mini")}
        <p class="caption">The first numeric column uses only available pairs. The last two use the full schedule. Positive values favor H51. These are deterministic bounds under the stated assumptions. They carry no confidence level.</p>
        <h2>Why can we bound the difference?</h2>
        <p>If the models forecast 20 and 21 °C, either error could be enormous when a reading is missing. Yet the absolute errors differ by at most 1 °C. Sharing one reading across three leads imposes further constraints.</p>
        <p>For the full distribution, we bounded the CRPS difference on each segment and in both tails. An independent check tested {fmt(d["checked"],0)} values, compared integrals and verified that the constructed scenarios stayed inside the bounds.</p>
        <h2>What if the available readings changed as well?</h2>
        <p>Allowing simultaneous revisions of up to 0.5 °C per available reading in the worst direction brings the full-schedule lower bound for MAE gain to {fmt(q["lagged"]["all"]["stressed_low"],5,True)} °C. This radius is a stress assumption.</p>
        {note("What stayed fixed.","A revised reading can affect model memory and training as well as the score. Here we change only the measurement used to score forecasts.")}
        ""","Amendments 51q and 51q.1. Sources in r48/h51/missing-flux.json and gap-check.json. A second program checked the floating-point tail bounds.")


def decision():
    v=open_result()
    m=v["metrics"]
    d=v["decision_gate"]
    a=v["primary"]
    w=source("comparison",R48)
    f=source("h51/fit",R48)["full"]
    before=w["comparisons"]["published"]["overall"]["corrected"]
    historical=w["hourly"]["comparisons"]
    success=sum(sum(z.values()) for z in d["checks"].values())
    assert success==8 and d["both_weeks"]==3 and d["both_cities"]==5
    assert a["mae"]["all"]["gain"]<0 and a["crps"]["all"]["gain"]<0
    assert m["J1"]["mae"]<before["mae"]<m["lagged"]["mae"]<m["full"]["mae"]<m["v3"]["mae"]
    rows=[]
    for name,x,role in [("V3",m["v3"],"Historical tree model"),
                        ("J1",m["J1"],"Network and event memory blended with V3"),
                        ("H48",before,"Separate training stations and periods"),
                        ("Delayed H48",m["lagged"],"Direct baseline with bulletin delays"),
                        ("H51",m["full"],"New distribution under the same delay")]:
        rows.append([name,fmt(x["mae"],5),pct(100*x["within_one"],2,False),role])
    return page("Hourly temperature  /  Research decision",
        "H51 lost to the baseline",
        f"""<p class="intro">The new correction learned from 232 training days. Over the 126 days after the one-week gap, it increased both temperature and distribution error. Keep H51 in research and leave the held-out data sealed.</p>
        {big([(str(success)+" of 40","criteria met by H51"), (pct(a["mae"]["all"]["gain"],3),"gain in median accuracy"), (pct(a["crps"]["all"]["gain"],3),"gain in probabilistic score")])}
        <h2>Matched readings across 14 cities and three leads</h2>
        {table(["Version","MAE · °C","Within 1 °C","Role in the comparison"],rows,"role mini")}
        <p class="caption">From September 28, 2025 through January 31, 2026 UTC, we had {fmt(a["mae"]["all"]["kept"],0)} observed pairs. MAE is mean absolute error. Both gains above compare H51 with delayed H48. Negative values indicate deterioration.</p>
        <p><b>Verified improvement.</b> After improving training data separation, H48 reduced MAE relative to V3 by {pct(historical["v3__published"]["all"]["gain"],2,False)} under historical timing. J1 still has the lowest observed MAE and was selected after earlier tests. The evidence does not support declaring a new winner.</p>
        <p><b>Where H51 improved.</b> The 95% interval covered {pct(100*m["full"]["p95"]["coverage"],2,False)} of cases and scored better. The 80% interval came closer to nominal coverage, but width and miss penalties increased.</p>
        {note("Next decision.",f"Keep the Rust package, proofs and controls. Under the verified assumptions, training beyond {fmt(f['steps'],0)} steps to the minimum of the same loss would still fail the test. A new hypothesis requires an independent window and arrival records for each input.","warm")}
        ""","Local exploratory study. Sections 2–15 cover the verdict and possible causes, 16–35 the baselines and tests, 36–39 weak signals and 40–42 reproduction and next steps. No weights were submitted. The holdout stayed sealed.")


def decision_grid():
    import runpy
    panel=Path(__file__).with_name("painel.py").resolve()
    DATA[str(panel.relative_to(ROOT))]=hashlib.sha256(panel.read_bytes()).hexdigest()
    words=runpy.run_path(str(panel))["TRANSLATE"]
    d=open_result()["decision_gate"]
    c=d["checks"]
    assert list(c["mae"])==list(c["crps"]) and set(words)==(set(c["mae"])|set(c["joint"]))
    def mark(key,item):
        passed=c[key][item]
        assert passed==((key+"."+item) not in d["failed"])
        return '<span class="good">Passed</span>' if passed else '<span class="miss">Failed</span>'
    main=[[words[k],mark("mae",k),mark("crps",k)] for k in c["mae"]]
    both=[[words[k],mark("joint",k)] for k in c["joint"]]
    assert 2*len(main)+len(both)==40 and len(set(d["failed"]))==32
    return page("H51  /  Rules registered before results",
        "Which eight criteria did H51 meet?",
        f"""<p>Every condition was necessary. The order and thresholds match the evaluation. Each row of the first table represents two decisions.</p>
        {table(["Condition for each metric","MAE","CRPS"],main,"grid")}
        {table(["Joint or additional condition","Result"],both,"grid")}
        <p class="caption">We expected both placebos to lose or tie against their controls. Even with permuted residuals, CRPS improved slightly over the logistic pilot. That control failed.</p>
        ""","Amendments 51 and 51v. A separate verifier read the results without fitting the model. Both implementations found the same 32 failures. No partial combination permits promotion.")


def stopping():
    q=source("h51/stopping",R48)
    v=open_result()
    d=q["comparison"]
    assert q["mode"]=="separated" and q["certificates"]==112 and not q["release"]
    assert q["max_error_pp"]<q["expansion_pp"] and q["expansion_pp"]==1e-6
    items=[]
    for k,label in [("all","14 cities"),("br","Brazil"),("24h","24 h"),("48h","48 h"),("72h","72 h")]:
        u=d[k]
        assert u["low"]<=u["stopped"]<=u["high"]
        ok=u["high"]<u["threshold"]
        assert (u["reading"]=="excludes")==ok and ok==(k!="br")
        items.append([label,pct(u["stopped"],3),pct(u["low"],3),pct(u["high"],3),
                      "Ruled out" if ok else "Uncertain"])
    assert abs(d["all"]["stopped"]-v["primary"]["crps"]["all"]["gain"])<1e-8
    return page("H51  /  Optimization limit  /  51x",
        "Would more compute have helped?",
        f"""<p class="intro">Training stopped at the planned 512 steps. Under the stated assumptions, even the exact minimum of the same training objective would trail H48 on average across the 14 cities.</p>
        <h2>What an exact fit could still achieve</h2>
        {table(["Subset","Current gain","Lower¹","Upper¹","Target"],items,"mini")}
        <p class="caption">¹ Conservative bounds on CRPS gain relative to H48. The target was at least +0.50% overall and strictly positive gain in each subset. The range bounds the effect of optimization in this sample. It has no confidence level.</p>
        <h2>How to bound a solution we did not compute</h2>
        <p>Training and evaluation sum quadratic losses in probability changes. Close to the training minimum, curvature limits the remaining distance in each direction. A single weight change must apply across all cities and hours.</p>
        <p>The stored fit has a training gap of {fmt(q['delta'],7)} °C. For each subset, we combine optimality with that gap. Completing the square bounds score changes in both directions. We retain the tightest valid bound on each side.</p>
        <p>Rust and Python agreed on {q['certificates']} bounds. Another {q['skipped']} combinations failed the numerical curvature requirement. The largest difference was {scientific(q['max_error_pp'])} percentage points. We widened each side by 0.000001 point.</p>
        {note("Scope of the guarantee.","Lean proves the inequality over the reals under explicit curvature and optimality conditions. A separate numerical calculation checked the floating-point factorization. Changing the loss, signals or population changes the question.")}
        ""","Amendment 51x. Sources in stop-impact.md, Formal/StopImpact.lean and h51/stopping.json. We computed these bounds after the decisions without generating new weights or forecasts.")


def transfer_cost():
    c=source("h51/cost",R48)
    s=c["stages"]
    a,b=s["train"],s["open"]
    t=c["mean_ratio"]
    assert c["mode"]=="separated" and c["post_hoc"] and not c["release"]
    assert c["weights"]==source("h51/stopping",R48)["model"]
    assert t["ceiling_check"]<1e-6 and c["max_error"]<1e-8
    assert t["gain_percent"]<=t["ceiling_percent"]<0
    data=[]
    aux=[]
    for period,p in [("Training",a),("Evaluation",b)]:
        assert p["stations"]==14 and p["linear"]<0 and p["quadratic"]>0
        assert abs(p["linear"]+p["quadratic"]+p["base"]-p["score"])<1e-8
        data.append([period]+[fmt(p[z],6,z in ("linear","quadratic","net")) for z in ("base","linear","quadratic","net","score")])
        aux.append([period,pct(100*p["coverage"],2,False),fmt(p["magnitude"],4),fmt(p["all"],4),fmt(p["available"],4),fmt(p["parts"]["aifs"]["net"],6,True)])
    assert a["net"]<0<b["net"] and b["parts"]["aifs"]["net"]>b["net"]
    return page("H51  /  Post-rejection diagnostic  /  51y",
        "Was the correction too strong?",
        f"""<p class="intro">The average direction still helped at the start of the move. The association with error weakened between periods while the cost of moving probability barely changed.</p>
        <h2>Components of the CRPS change in °C</h2>
        {table(["Period","Baseline","Association L","Cost Q","Change","H51"],data,"mini")}
        <p>The baseline is the uncorrected logistic distribution. The linear term L helps when negative. The cost Q integrates the squared change in cumulative probability. The sum L + Q reduces training error and increases evaluation error.</p>
        <h2>What happened to the AIFS contrast?</h2>
        {table(["Period","Availability","Magnitude","Correlation","When present","Share · °C"],aux,"mini")}
        <p class="caption">The contrast is the normalized difference between AIFS and the model mean. Magnitude is its mean absolute value. We correlated the contrast with the observation minus the baseline center, first using zero for missing AIFS inputs and then using only available cases. Cities have equal weight.</p>
        <p>The AIFS contribution reversed. During evaluation it exceeded the total deterioration because the other contributions jointly offset part of the cost. Correlated inputs share effects. This calculation cannot estimate the effect of removing AIFS.</p>
        <h2>Would proportional shrinkage be enough?</h2>
        <p>Divide each contribution by its city’s H48 CRPS before averaging. For a common factor t, the loss ratio is B + tL + t²Q. For t ≥ 0 and Q &gt; 0, its minimum is bounded below by B − max(−L, 0)² / (4Q).</p>
        {note("Gain ceiling.",f"Even this favorable calculation caps the gain at {pct(t['ceiling_percent'],4)} relative to H48. The target was +0.50%. We neither chose a factor nor produced a second forecast.","warm")}
        ""","Exploratory diagnostic 51y. Sources in transfer-cost.md, Formal/TransferCost.lean and h51/cost.json. Known results motivated this analysis. All 40 decisions stand.")


def variable_names():
    return {
        "constant":"Common adjustment","lead":"Lead","lead2":"Lead squared",
        "uncertainty":"Local uncertainty","dispersion":"Relative spread","incomplete":"Missing models",
        "stretch":"Scale change","cloud":"Clouds","shortwave":"Radiation","calm":"Light wind",
        "dry":"Air dryness","missing_physics":"Missing physical data",
        "abs_teacher":"Tree magnitude","abs_members":"Global magnitude","abs_analog":"Memory magnitude",
        "teacher":"Tree deviation","members":"Global deviation","analog":"Memory deviation",
        "skew":"Global skewness","aifs":"AIFS minus mean",
        "teacher_lead":"Trees × lead","teacher_dispersion":"Trees × spread",
        "teacher_cloud":"Trees × clouds","teacher_shortwave":"Trees × radiation",
        "members_dry":"Global × dryness","analog_calm":"Memory × light wind"}


def details_table(transfer):
    med=source("h51/parts-forecast",R48)
    scores=source("h51/parts-score",R48)
    costs=source("h51/cost",R48)["stages"]
    names=variable_names()
    assert list(names)==med["features"]==scores["features"]
    for stage in costs.values():
        assert set(stage["parts"])==set(names)
        for key in ("linear","quadratic","net"):
            assert abs(math.fsum(q[key] for q in stage["parts"].values())-stage[key])<1e-8
    for domain in (med,scores):
        for q in domain["results"]:
            assert abs(math.fsum(q["all"][k]["mean"] for k in names)-q["all"]["total"]["mean"])<1e-8
    def numeric(v):
        # Display one millionth of a degree, with a quiet zero for inactive profiles.
        return "0" if abs(v)<5e-7 else fmt(v*1e6,0,True)
    def values(k):
        if transfer:
            for period in ["train","open"]:
                s=costs[period]
                x=s if k=="total" else s["parts"][k]
                if period=="open":
                    assert abs(x["net"]-scores["results"][0]["all"][k]["mean"])<1e-8
                yield from (x["linear"],x["quadratic"],x["net"])
        else:
            for a,b in zip(med["results"],scores["results"]):
                x=a["all"][k]
                yield from (x["mean"],x["mean_abs"],b["all"][k]["mean"])
    cells=[]
    for i,(k,name) in enumerate([*names.items(),("total","Total")]):
        vector=list(values(k))
        assert len(vector)==6
        kind="start" if i in (3,12,15) else "total" if k=="total" else "muted" if not any(vector) else ""
        cells.append(f'<tr class="{kind}"><td>{name}</td>'+''.join(f"<td>{numeric(x)}</td>" for x in vector)+"</tr>")
    labels=(["Train L","Train Q","Train Δ","Eval. L","Eval. Q","Eval. Δ"] if transfer else
            ["Med. 1","Abs. 1","CRPS 1","Med. 2","Abs. 2","CRPS 2"])
    head="<thead><tr><th>Input</th>"+"".join(f"<th>{k}</th>" for k in labels)+"</tr></thead>"
    return '<table class="grid attribution">'+head+"<tbody>"+"".join(cells)+"</tbody></table>"


def detail_forecast():
    return page("H51  /  All 26 inputs  /  51u","What changed in each forecast?",
        f"""<p>Averages in <b>millionths of a degree</b> to show the smallest contributions. The first schedule waits one hour for METAR and the second waits two. Oslo keeps a 24-hour delay in both.</p>
        {details_table(False)}
        <p class="caption">Med. is the mean median shift and Abs. is the mean absolute contribution. For the total, take the absolute value after adding. The CRPS column measures loss change relative to the logistic pilot. Negative values favor H51. Rounding can produce a zero.</p>
        <p class="caption">Each schedule includes 127,008 median forecasts and 124,971 CRPS pairs. Divide by 1,000,000 to convert to °C. For example, +1,362 represents +0.001362 °C.</p>
        ""","Input order frozen in 51a. Averages within cities, then across cities. Sources in h51/parts-forecast.json and parts-score.json. Absolute values are nonadditive.")


def detail_cost():
    return page("H51  /  All 26 inputs  /  51y","How did each contribution transfer?",
        f"""<p>Association L, allocated cost Q and sum Δ in <b>millionths of a degree</b>. The first three numeric columns cover training. The last three repeat the calculation for evaluation. We used the same weights and first delay schedule.</p>
        {details_table(True)}
        <p class="caption">Negative Δ indicates a reduction in CRPS relative to the logistic pilot. The linear term measures association. Each quadratic interaction is split equally between its terms.</p>
        <p class="caption">Total cost is nonnegative. Cross effects can make one contribution negative. Rounding follows summation.</p>
        ""","Diagnostic after rejection. Sources in h51/cost.json and parts-score.json. Direct checks using the cumulative curve in Rust and quadratic forms in Python.")


def continuation():
    data=source("h51/cost",R48)
    t=data["mean_ratio"]
    assert t["ceiling_percent"]<0
    return page("Next steps  /  What warrants an independent test",
        "What would make the correction trustworthy?",
        f"""<p class="intro">We still need a stable way to predict baseline error. Repeated decisions on the same period give us a reason to demand fresh evidence before changing the architecture.</p>
        <h2>A question for the next period</h2>
        <p>Can differences between H51 and H48 forecasts at issue time identify when H48 is overconfident? Keep the H48 median and first measure the value of adjusting uncertainty alone. Compare with a fixed change of the same size and the best available calibration.</p>
        {table(["Before evaluation","How to challenge the hypothesis"],[
            ["Identify the forecast","Record global model edition, first receipt, valid time and file version available at each issue time."],
            ["Fix the comparisons","Register one candidate, the baseline, leads, both scores and failure costs before seeing outcomes."],
            ["Protect the schedule","Log expected issue times in advance. Reject a win that depends on excluding a difficult hour, file or city."],
            ["Check stability","Measure the cost of delays, outages and subsequent revisions. Keep the negative controls."],
            ["Decide once","Reserve genuinely new data. Account for selection and repeated analysis. Record rejections too."],
        ],"text mini")}
        <h2>What remains useful</h2>
        <p>The Rust library learns corrections under mathematical validity constraints, redistributes probability and supports sensitivity analysis. The audit library recomputes scores independently of the estimator code. Future hypotheses can test both.</p>
        {note("Stopping point.","H51 was the last architecture the protocol allowed in this window. Confirmation and final holdout periods remain separate. This research proposal still needs a confirmatory protocol.")}
        ""","Local references in RESULTADOS.md and REPRODUCAO.md. Retrospective study with nominal delays. Any operational conclusion requires checking actual receipt and failure logs.")


def synthetic_table(x,keys,weight):
    assert x["mode"]=="designed_example" and not x["release"] and not x["previous_weather_used"]
    u=x["forecast_outcomes"]
    rows=[]
    for k,desc in keys:
        r=u[k]
        rows.append([desc,fmt(r["mae"],4),fmt(r["crps"],6),pct(100*r["within_one"],2,False),
            pct(100*r[weight],2,False),pct(100*(1-r["crps"]/u["unchanged"]["crps"]),3)])
    return table(["Policy","MAE","CRPS","Within 1 °C","Mean weight","CRPS gain"],rows,"mini")


def signal_direction():
    x=source("information-value/audit")
    t=x["thresholds"]
    a=x["forecast_outcomes"]
    y=a["weak_signal"]
    assert x["tables"]==941 and t["half_both"]["hits"]==519
    assert y["worst"]==a["unchanged"]["worst"] and y["mean_weight"]==a["same_mean"]["mean_weight"]
    keys=[("unchanged","Baseline"),("always_full","Second forecaster"),("always_small","Always 10%"),
          ("same_mean","Fixed mean weight"),("uniform_exact","Random 994"),("weak_signal","Selective"),("reversal","Reversed direction")]
    return page("User hypothesis  /  Synthetic example I  /  No weather data",
        "Can a weak forecast help?",
        f"""<p class="intro">Yes, if information available at issue time identifies when intervention pays off. We constructed this example to demonstrate that possibility. None of these values measure H48 or H51.</p>
        <p>There are 2,000 cases with two outcomes, 20 or 22 °C. The baseline assigns a 47% chance to warmth and a second forecaster assigns 87%. An indicator correctly identifies 55% of each class. Only when it indicates warmth do we give the second forecaster 10% weight. The probability rises to 51% and the median shifts from 20 to 22 °C.</p>
        {synthetic_table(x,keys,"mean_weight")}
        <p class="caption">Errors in °C. The random control gives the exact expectation for choosing the same number of hours at random. The reversed group retains 994 interventions with 45% accuracy.</p>
        <p>The signal corrects {fmt(y["rescued"]*x["total"],0)} temperatures and introduces {fmt(y["harmed"]*x["total"],0)} errors. MAE falls by {pct(x["gains"]["mae"],3,False)} and CRPS falls by {pct(x["gains"]["crps"],3,False)}. The worst median error remains {fmt(y["worst"],0)} °C. The required 0.50% gain on both metrics would remain out of reach with this indicator.</p>
        <h2>What does the second forecaster contribute?</h2>
        <p>The number of correct warm calls among 994 alerts determines the result. Across {x["tables"]} possible tables, {t["beats_base_crps"]["hits"]} hits suffice to reduce CRPS, {t["beats_base_mae"]["hits"]} for MAE and {t["half_both"]["hits"]} for a 0.50% gain on both.</p>
        {note("Counterexample.","The second forecast is constant. Adding four probability points on an alert gives the same result. This establishes the selector’s value in this population but leaves the second forecaster’s independent value unproven.","warm")}
        ""","Note I. Sources in signal_value.rs and audit_signal.py. Counts and rules in informacao.md. See the Temperature too tab in Sinais.html.")


def signal_confidence():
    x=source("information-value/confidence")
    a=x["forecast_outcomes"]
    b=a["unchanged"]
    n=a["notice"]
    assert x["distributions"]==427 and n["changed_point"]==0 and b["mae"]==n["mae"]
    keys=[("unchanged","Baseline"),("neutral","Neutral"),("always_small","Always reduce"),
      ("same_mean","Fixed mean weight"),("uniform_exact","Random half"),("notice","Alerts only"),("opposite","No alert only")]
    return page("User hypothesis  /  Synthetic example II  /  No weather data",
        "An alert that predicts neither heat nor cold",
        f"""<p class="intro">The alert cannot distinguish temperatures. It identifies when an existing forecast deserves less confidence. Every median stays the same.</p>
        <p>Across 400 cases, the baseline picks one side and assigns it a 70% chance. It is right 70% of the time for both warm and cold calls. Splitting each side equally, accuracy is 65% with an alert and 75% without. Half the cases in each alert group are warm.</p>
        <h2>What changes when confidence falls only on alerts?</h2>
        {synthetic_table(x,keys,"mean_neutral_weight")}
        <p class="caption">Errors in °C. The neutral forecast assigns 50% to each side. Blending in 25% of it reduces confidence from 70% to 65%. When alerts cover half the hours, the mean weight is 12.5%.</p>
        <p>The conditional correction improves CRPS by {pct(x["crps_gain"],3,False)}. Spreading the same mean reduction across every hour worsens the score. Under the selective rule, temperature accuracy and worst median error match the baseline.</p>
        <h2>How much information is enough?</h2>
        <p>Here d measures baseline overconfidence on alerts and t is the reduction we apply. With probabilities expressed as fractions, the mean absolute gain in °C is t × (2d − t). A five-percentage-point reduction requires d above 2.5 points.</p>
        {note("The signal can be right and the response wrong.","With just two points of overconfidence, a five-point correction increases loss. The threshold depends on the design, variable and decision.")}
        ""","Note II. Sources in confidence_value.rs, audit_confidence.py and SignalRisk.lean. The rational check covers 61 intensities and seven rules. See the Confidence only tab in Sinais.html.")


def signal_account():
    q=source("h51/cost",R48)["mean_ratio"]
    v=source("information-value/audit")
    required=.5-q["ceiling_percent"]
    assert required>.5
    return page("User hypothesis  /  Information and intensity",
        "Did better timing produce the gain?",
        f"""<p class="intro">A policy can beat a poor correction simply by applying it less. To measure information, we separate the effect of shrinking the adjustment from the effect of selecting when to apply it.</p>
        <h2>A control matched for intervention size</h2>
        <p>Fix two distributions. At each hour i, a weight w between zero and one determines the mixture. The CRPS change costs L × w + Q × w². Cost Q integrates the squared difference between the cumulative distributions using the evaluation weights. It is measurable before the reading. The linear term L requires the observation.</p>
        <p>Use the Q-weighted mean of w as the constant control c. The exact selection gain relative to this control is</p>
        <div class="eq">Σ [−L × (w − c)] − Σ [Q × (w − c)²]</div>
        <p>The first sum measures useful association. The second measures the cost of varying the intervention. Selection adds value only when the first exceeds the second. If Q is zero at every hour, the distributions coincide and there is no premium to estimate.</p>
        <p>In the synthetic example from Note I, these sums in °C are {fmt(v["information"],7)} and {fmt(v["variation"],7)}. We use c as a descriptive control. An operational competitor must set its rule using past data alone.</p>
        <h2>What the published data require of a new idea</h2>
        {big([(fmt(-q["ceiling_percent"],4)+" pp","to tie H48"),(fmt(required,4)+" pp","to reach the 0.50% target"),("0","new attempts in this period")])}
        {note("Scope of the calculation.","These are minimum additional gains over the constant control, in percentage points, for the same logistic baseline and direction as 51y. They do not apply to changing only the scale of H48 or directly mixing H48 and H51.")}
        ""","Source in h51/cost.json and proof in SignalValue.lean. The bound uses only the 51y aggregate calculation. We selected no hours and evaluated no new forecasts in this period.")


def signal_scale():
    t=source("information-value/scale")
    assert t["mode"]=="analytic_artificial_grid" and t["max_grid_error"]<1e-8 and t["max_integral_error"]<1e-8
    rows=[]
    for x in t["examples"]:
        assert x["old"]==1 and x["new"]==1.25 and x["lower"]-1e-12<=x["gain"]<=x["upper"]+1e-12
        rows.append([fmt(x["error"]),fmt(x["label_base"],5,True),fmt(x["lower"],5,True),fmt(x["gain"],5,True),fmt(x["upper"],5,True)])
    return page("User hypothesis  /  Bounds in degrees  /  No weather data",
        "How much can reducing confidence cost?",
        f"""<p class="intro">Before seeing the reading, we can bound the loss from widening the working Gaussian distribution of H48. The central forecast and its absolute error stay fixed.</p>
        <h2>What we know before the reading</h2>
        <p>If the standard deviation rises from s to t, with 0 &lt; s ≤ t, CRPS can worsen by at most (√2 − 1) × (t − s) / √π. The greatest deterioration occurs when the reading equals the median. For a 0.10 °C increase in standard deviation, the bound is {fmt(.1*t["harm"],5)} °C.</p>
        <h2>What the alert should anticipate</h2>
        <p>Once the reading arrives, compute U(e,s) = 1/√π − 2φ(e/s), where e is the error and φ is the standard normal density. The CRPS gain lies between (t − s) U(e,t) and (t − s) U(e,s). Positive U at the initial scale indicates a locally favorable direction. The sign changes when |e| exceeds {fmt(t["edge"],4)} times s.</p>
        <h2>Synthetic trial increasing standard deviation from 1.00 to 1.25 °C</h2>
        {table(["Error · °C","Initial U","Lower · °C","Gain · °C","Upper · °C"],rows,"mini")}
        <p class="caption">With a 0.85 °C error, a slight widening helps. A 0.25 °C increase already raises the loss. The alert must predict the benefit of the actual planned change.</p>
        {note("Independent control.",f"Lean verified the bound over the reals. Across {fmt(t['rows'],0)} scenarios and {t['direct_integrations']} independent numerical integrations, the largest discrepancy was {scientific(max(t['max_integral_error'],t['max_grid_error']))} °C. The example uses 0.234 as a conservative constant.")}
        ""","Note III. ScaleWarning.lean, scale_warning.rs and audit_scale.py. The bound applies to Gaussian CRPS with a fixed median. It guarantees neither coverage, population robustness nor MAE improvement.")


def sources():
    return page("References  /  Reading and reproduction","How to verify or challenge the results",
    f"""<h2>Evidence from the literature</h2>
    <p><b>Meteorology.</b> {toc_link('https://journals.ametsoc.org/view/journals/mwre/133/5/mwr2904.1.xml','Gneiting et al.')} studied probabilistic correction through ensemble regression. {toc_link('https://arxiv.org/abs/2402.00555','Jobst, Möller and Groß')} studied temporal dependence. Their work motivates measuring the spread and memory remaining in forecast errors.</p>
    <p><b>Physics.</b> The work of {toc_link('https://staff.cgd.ucar.edu/trenbert/trenberth.papers/i1520-0442-012-08-2451.pdf','Dai, Trenberth and Karl')} relates the daily temperature cycle to clouds and moisture. We use forecasts of wind, cloud cover and radiation as indicators of mixing. One station cannot observe the entire surface energy balance.</p>
    <p><b>Mathematics.</b> Distribution transformations draw on work by {toc_link('https://arxiv.org/abs/1201.5786','Hothorn et al.')} and {toc_link('https://arxiv.org/abs/2205.14568','Dey et al.')} The conditional gradient method belongs to the family analyzed by {toc_link('https://proceedings.mlr.press/v28/jaggi13.html','Jaggi')}. Our combination defines its own constraints, functions, training procedure and tests. We have yet to establish its novelty across the literature.</p>
    <p><b>Validation.</b> {toc_link('https://www.jmlr.org/papers/v11/cawley10a.html','Cawley and Talbot')} discuss overfitting in the selection process itself. {toc_link('https://arxiv.org/abs/1503.08195','Ehm et al.')} motivate threshold-based decision comparisons. The {toc_link('https://open-meteo.com/en/docs/previous-runs-api','weather archive documentation')} describes the nominal lead convention.</p>
    <h2>Where to audit the project</h2>"""+
    table(["File or directory","What to check"],[
        ["crates/probability-flux/","Training rule, weight format, usage example, synthetic trials and stability diagnostic."],
        ["crates/forecast-audit/","Five-quantile verifier with one reading shared across leads."],
        ["formal/README.md","Lean theorems, preconditions, counterexamples and limits of verification."],
        ["research/README.md","Data isolation, executable versions, reproduction, local artifacts and independent audit."],
        ["research/2026-12-29/","Hypotheses, papers, controls, decision rules and the code behind this report."],
    ],"text mini")+
    """<p>The private guide to winning models informed validation. The fontes.json file records SHA-256 digests for the local table sources.</p>""",
    "Selected linked sources. See LITERATURA.md for the targeted review and reasons for exclusion. The project produced the performance measurements.")


def build(destination, sheets, pdf=True):
    if not __debug__:
        raise RuntimeError("run with checks enabled")
    name = "RustWeatherML"
    style = Path(__file__).with_suffix(".css").read_text()
    parts = [fn() for fn in sheets]
    links = []
    chapters = []
    for i, piece in enumerate(parts, 1):
        title = re.search(r"<h1>(.*?)</h1>", piece).group(1)
        links.append(f'<a href="#p{i}">{i:02d} &nbsp; {title}</a>')
        piece = piece.replace("<section>", f'<section id="p{i}">', 1)
        chapters.append(piece.replace('class="rubric">', f'class="rubric">{i:02d} &nbsp; / &nbsp; ', 1))
    front = """<header class="cover" data-running="RustWeatherML · Hourly temperature forecasts · December 29, 2026">
      <div class="series">Technical and executive report</div>
      <h1>Forecasting across 14 cities<br> What the H51 trial showed</h1>
    </header><nav class="contents"><h1>Contents</h1>"""
    body = front + "".join(links) + "</nav>" + "\n".join(chapters)
    assert body.count("<section")==len(sheets)
    document = f"""<!doctype html><html lang="en-US"><head><meta charset="utf-8"/>
    <meta name="viewport" content="width=device-width,initial-scale=1"/>
    <title>RustWeatherML | Correcting temperature forecasts</title>
    <style>{style}</style></head><body>{body}</body></html>"""
    dest = Path(destination)
    dest.mkdir(exist_ok=False, parents=True, mode=0o700)
    (dest/(name+".html")).write_text(document)
    if pdf:
        from weasyprint import HTML
        result = HTML(string=document).render()
        print("pages",len(result.pages),"expected",len(parts)+2)
        result.write_pdf(dest/(name+".pdf"))
        for i,p in enumerate(result.pages):
            names = [(t[1],round(t[2][1])) for t in p.bookmarks if t[0]==1]
            print(i+1,names)
        if len(result.pages) != len(parts)+2:
            raise RuntimeError("Check pagination")
    for key in [Path(__file__),Path(__file__).with_suffix(".css")]+list(dest.glob(name+".*")):
        rel=key.name if key.parent==dest else str(key.relative_to(ROOT))
        DATA[rel]=hashlib.sha256(key.read_bytes()).hexdigest()
    (dest/"fontes.json").write_text(json.dumps(DATA,indent=2,sort_keys=True,ensure_ascii=False)+"\n")


if __name__ == "__main__":
    # Pin font subset timestamps to the edition date for reproducible builds.
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1798502400")
    if sys.argv[1] == "draft":
        build(sys.argv[2], [legacy,native_result,native_stress,hypotheses,method,fit_profile,simulation,chronology,preparation,timing,numerical,tail_stability,independent_audit,missing_sensors,labels,attr_simulation,sequence,collective,engineering,sources])
    elif sys.argv[1] == "separated":
        build(sys.argv[2], [separated_result,separated_scale,legacy,native_result,native_stress,hypotheses,method,fit_profile,simulation,chronology,preparation,timing,numerical,tail_stability,independent_audit,missing_sensors,issue_calendar,labels,attr_simulation,sequence,collective,engineering,sources])
    elif sys.argv[1] == "final":
        build(sys.argv[2], [decision,actual_loss,decision_grid,actual_controls,actual_calibration,actual_absences,actual_thresholds,stopping,transfer_cost,attr_weather,fit_profile,detail_forecast,detail_cost,actual_stability,learned_labels,separated_result,separated_scale,legacy,native_result,native_stress,hypotheses,method,simulation,chronology,preparation,timing,numerical,tail_stability,independent_audit,missing_sensors,issue_calendar,labels,attr_simulation,sequence,collective,signal_direction,signal_confidence,signal_account,signal_scale,engineering,continuation,sources])
    else:
        raise ValueError("invalid edition")
