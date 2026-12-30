"""Exercise H51 scoring with a constructed panel before evaluating the weather.

Two simulated series are copied to fill the scoring interface. This is a
software test. Repetition would invalidate statistical inference on this panel.
All outputs go to data/cache/r35/h51-demo, including instrument inputs.
"""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from flux_audit import Panel, TEST, HOURS, ARMS, check_features
from flux_review import (BASE,COLS,check,calendar,cards,rules,series,physical_limits,
                         delta,breakdown,verify_totals,immutable_json,TIMES)
import instrument


def challenge():
    panel=Panel("simulated")
    root=panel.path
    # These synthetic rows have the correct dimensions but no actual station data.
    ids=np.arange(14)%2
    data=panel.forecasts(0)[ids]
    obs=panel.targets(HOURS)[ids, TEST:]
    y=np.broadcast_to(obs[...,None],data.shape[:3])
    labels=panel.scores(0)[ids]
    x=panel.inputs(HOURS,0)[ids,TEST:]
    means={name:data[...,j,0] for j,name in enumerate(ARMS)}
    assert np.array_equal(means["logistic"],x[...,21])
    p=means["logistic"]
    means.update(pilot=p,lagged=p-0.15,J1=p+0.25,v3=p+0.5)
    sd=dict(pilot=x[...,22],lagged=x[...,22]+.1)
    instrument.DEST=root
    values=(TIMES,obs,means["lagged"],means["full"])
    if sys.argv[1]=="write":
        series(root/"point.csv",y,means)
        instrument.summarize("instrument",values,"write")
        for j in range(23,49):
            bad=x[0,:12].copy()
            bad[0,0,j]+=.001
            try:
                check_features(bad)
            except AssertionError:
                continue
            raise AssertionError(f"missed corrupt column {j}")
        print("detected 26 planted input faults")
        return
    assert sys.argv[1]=="check"
    metrics,losses=cards(y,means,sd,data,labels)
    report=dict(metrics=metrics,primary=breakdown(losses,"lagged","full"),
                limits=physical_limits(y,means,sd),
                placebo_old=delta(losses,"static","old"),
                placebo_residual=delta(losses,"logistic","residual"),
                delayed=delta(losses,"lagged","full"))
    report["comparisons"]={k:delta(losses,k,"full",("mae",) if k in ("J1","v3") else ("mae","crps"))
                           for k in ["pilot","logistic","static","magnitude","v3","J1"]}
    report["instrument"]=instrument.summarize("instrument",values,"check")
    cal=json.loads((root/"calendar.json").read_text())
    report["calendar"]={k:calendar(obs,means[k],means["full"],cal[k],precision="f8") for k in BASE}
    report["schedule"]=check(root/"paired.json",obs,{k:means[k] for k in COLS},BASE,precision="f8")
    verify_totals(report,means,y,root/"paired.json")
    outcome=rules(report)
    assert not outcome["release"]
    # One omitted prediction must veto a claim even when the averages pass.
    report["schedule"]["scheduled"]["lagged__full"]["complete"]=False
    assert "joint.complete" in rules(report)["failed"]
    immutable_json(root/"software-test.json",dict(
        simulated=True,detected_feature_faults=26,omission_veto=True,number_of_checks=report["schedule"]["verified"],
        calendar_verified=list(report["calendar"]),max_pairing_error=report["max_pairing_error"],
        max_schedule_error=report["schedule"]["max_error"],thermometer_error=report["instrument"]["error"]))
    print("synthetic test only",report["max_pairing_error"],report["schedule"]["verified"])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("checks disabled")
    challenge()
