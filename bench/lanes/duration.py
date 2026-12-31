#!/usr/bin/env python3
"""Forecast 241-token layer time from 64-token samples. Keep the page-only gap model separate."""
from argparse import ArgumentParser
import csv
from decimal import Decimal as D
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"onepass"))
from bounds import as_csv
from replay import check

LANES = ROOT/"results/20261230-lanes"
SHORT = ROOT/"results/20261230-onepass"
CUT = ROOT/"results/20261230-handoff"
PAIRS = (("pair-A", "pair-B", "early-E"), ("reverse-A", "reverse-B", "late-E"))


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def visits(n):
    return n*(n+1)//2


def slope(observations):
    """OLS with intercept. One unit is a query and one visible position across all 24 layers."""
    n = len(observations)
    sx = sum(x for x, _ in observations)
    sy = sum(y for _, y in observations)
    xx = sum(x*x for x, _ in observations)
    xy = sum(x*y for x, y in observations)
    check(n*xx > sx*sx, "need different lengths")
    return (n*xy - sx*sy)/(n*xx - sx*sx)


def projection(t, scalar, beta, n):
    groups, tail = divmod(n, 4)
    linear = t*groups/16 + scalar*tail/64
    extra = visits(n) - D(n)*visits(64)/64
    return linear, extra*beta


def forecast():
    # These are the only calibration files. Neither contains a 241-token request.
    batches = read(SHORT/"phases.csv")
    story = read(LANES/"story.csv")
    times = {r["run"]:D(r["body_s"]) for r in story}
    check(len(times)==len(story)==7, "short requests")
    fit, rows = [], []
    for order,(a,b,e) in enumerate(PAIRS, 1):
        series = [p for p in batches if p["run"]==a and p["phase"]=="prefill"]
        check([int(p["pos"]) for p in series]==list(range(0,64,8)) and
              all(p["inputs"]=="8" for p in series), "eight-token batches")
        sample = []
        for s in series[1:-1]:
            # Omit the first fill and the final classifier. Do not subtract overlapping worker time.
            pos = int(s["pos"])
            check(D(s["vocab_s"])==0, "vocabulary time in middle batch")
            pairs = visits(pos+8)-visits(pos)
            y = D(s["body_s"]) - D(s["matvec_s"]) - D(s["wait_s"])
            sample.append((pairs,y))
            fit.append(dict(reference=a,pos=pos,pairs=pairs,body_s=s["body_s"],
                            matvec_s=s["matvec_s"],wait_s=s["wait_s"],remaining_s=y))
        beta = slope(sample)
        for engine, ref in (("B",b),("E",e)):
            linear, extra = projection(times[ref],times["control-C"],beta,241)
            rows.append(dict(order=order,engine=engine,baseline=ref,fit_reference=a,
                             body64_s=times[ref],scalar64_s=times["control-C"],
                             seconds_per_pair=f"{beta:.12f}",linear_s=f"{linear:.6f}",
                             additional_s=f"{extra:.6f}",predicted_s=f"{linear+extra:.6f}"))
    return fit, rows


def observed(path):
    rows = read(path)
    check([(p["phase"],p["pos"]) for p in rows]==[("prefill","0"),("decode","241"),("decode","242")]
          and rows[0]["input"]=="241","long request shape")
    return D(rows[0]["body_s"])


def compare(rows):
    values = {"B":observed(CUT/"phases.csv"), "E":observed(LANES/"long-phases.csv")}
    for row in rows:
        actual = values[row["engine"]]
        linear, pred = D(row["linear_s"]), D(row["predicted_s"])
        yield dict(order=row["order"],engine=row["engine"],observed_s=actual,
                   linear_s=linear,predicted_s=pred,observed_minus_linear_s=actual-linear,
                   observed_minus_predicted_s=actual-pred,
                   linear_abs_pct=f"{abs(actual-linear)*100/actual:.6f}",
                   predicted_abs_pct=f"{abs(actual-pred)*100/actual:.6f}")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--forecast",action="store_true",help="read only the short calibration tables")
    cli.add_argument("--emit",action="store_true",help="write missing tables without replacing existing data")
    opt = cli.parse_args()
    fit, projection_rows = forecast()
    tables = {"duration-fit.csv":fit,"duration-forecast.csv":projection_rows}
    if not opt.forecast:
        tables["duration-error.csv"] = list(compare(projection_rows))
    for name,rows in tables.items():
        encoded = as_csv(rows).encode()
        file = LANES/name
        if opt.emit and not file.exists():
            with file.open("xb") as f:
                f.write(encoded)
        check(file.read_bytes()==encoded, "different table "+name)
    print("Verified 12 calibration batches and four projections." if opt.forecast else
          "Verified the 241-token layer estimates and residuals against both board runs.")


if __name__=="__main__":
    main()
