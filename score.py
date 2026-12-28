import os, json
import requests
import pandas as pd

DATA_DIR = os.environ.get("DATA_DIR", "data")
EDGE, MIN_LEFT, MAX_SPREAD, PMIN, PMAX = 0.08, 20, 0.04, 0.10, 0.90
# FORWARD TEST, fixed in advance. Do not edit these after the start time.
FWD_START = os.environ.get("FWD_START", "2026-12-28 14:00:00+00:00")
GAP_MIN, MIN_WINDOWS, MAX_WINDOWS = 0.08, 40, 60
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


def load():
    parts = []
    for name in ["colab_log.csv", "log.csv"]:
        p = os.path.join(DATA_DIR, name)
        if os.path.exists(p):
            try:
                d = pd.read_csv(p)
                parts.append(d)
                say("read", name, len(d), "rows")
            except Exception as e:
                say("could not read", name, str(e)[:60])
    if not parts:
        return None
    log = pd.concat(parts, ignore_index=True)
    for c in ["time_utc", "start", "end"]:
        log[c] = pd.to_datetime(log[c], utc=True)
    log = log.dropna(subset=["bid_up", "ask_up", "model_p_up"])
    return log.sort_values("time_utc").reset_index(drop=True)


def px_at(dt):
    k = requests.get("https://data-api.binance.vision/api/v3/klines",
                     params={"symbol": "BTCUSDT", "interval": "1m",
                             "startTime": int(dt.timestamp() * 1000),
                             "limit": 1}, timeout=30).json()
    return (float(k[0][1]) + float(k[0][4])) / 2


def fee_rate(s):
    try:
        return float(json.loads(s)["rate"])
    except Exception:
        return 0.01


def main():
    log = load()
    now = pd.Timestamp.now(tz="UTC")
    if log is None or log.empty:
        say("no data")
        return
    say("rows:", len(log), "| snapshots:", log["time_utc"].nunique(),
        "| from", log["time_utc"].min().strftime("%m-%d %H:%M"),
        "to", log["time_utc"].max().strftime("%m-%d %H:%M"), "UTC")
    ref = {}
    for _, r in log.iterrows():
        ref.setdefault((r["kind"], r["start"]), r["S_ref"])
    cache = {}

    def end_price(kind, end):
        if (kind, end) in ref:
            return ref[(kind, end)]
        if end > now:
            return None
        if end not in cache:
            try:
                cache[end] = px_at(end)
            except Exception:
                cache[end] = None
        return cache[end]

    seen, rows = set(), []
    for _, r in log.iterrows():
        key = (r["market"], r["end"])
        if key in seen or r["mins_left"] < MIN_LEFT:
            continue
        bid, ask, p = float(r["bid_up"]), float(r["ask_up"]), float(r["model_p_up"])
        if bid - p >= EDGE:
            side, price, edge = "No", 1 - bid, bid - p
        elif p - ask >= EDGE:
            side, price, edge = "Up", ask, p - ask
        else:
            continue
        seen.add(key)
        why = ""
        if ask - bid > MAX_SPREAD:
            why = "spread"
        elif not (PMIN <= price <= PMAX):
            why = "price"
        e = end_price(r["kind"], r["end"])
        up = None if e is None else int(e >= r["S_ref"])
        pnl = None
        if up is not None:
            win = (up == 1) if side == "Up" else (up == 0)
            pnl = (1 - price if win else -price) - fee_rate(r.get("fee")) * price * (1 - price)
        rows.append({"entry": r["time_utc"].strftime("%m-%d %H:%M"),
                     "kind": r["kind"], "ends": r["end"].strftime("%m-%d %H:%M"),
                     "side": side, "price": round(price, 2), "edge": round(edge, 3),
                     "blocked": why,
                     "result": "" if up is None else ("Up" if up else "Down"),
                     "pnl": None if pnl is None else round(pnl, 3)})
    out = pd.DataFrame(rows)
    if out.empty:
        say("no signals yet")
    else:
        out.to_csv(os.path.join(DATA_DIR, "paper_trades.csv"), index=False)
        say(out.to_string(index=False))
        ok = out[out["blocked"] == ""]
        done = ok.dropna(subset=["pnl"])
        say("")
        say("Allowed trades:", len(ok), "| settled:", len(done),
            "| wins:", int((done["pnl"] > 0).sum()),
            "| losses:", int((done["pnl"] <= 0).sum()),
            "| pending:", len(ok) - len(done))
        say("Profit per 1 share each, after fees:", round(done["pnl"].sum(), 3),
            "| staked:", round(done["price"].sum(), 2))
        for k, g in done.groupby("kind"):
            say(" ", k, "- trades:", len(g), "wins:", int((g["pnl"] > 0).sum()),
                "pnl:", round(g["pnl"].sum(), 3))
        for s, g in done.groupby("side"):
            say(" ", s, "- trades:", len(g), "wins:", int((g["pnl"] > 0).sum()),
                "pnl:", round(g["pnl"].sum(), 3))
        bl = out[out["blocked"] != ""]
        if len(done):
            say("")
            say("By entry price (allowed, settled):")
            bins = [0, 0.40, 0.60, 1.01]
            names = ["under 0.40", "0.40-0.60", "over 0.60"]
            grp = pd.cut(done["price"], bins, labels=names, right=False)
            for nm in names:
                g = done[grp == nm]
                if len(g):
                    say(" ", nm, "- trades:", len(g), "wins:", int((g["pnl"] > 0).sum()),
                        "avg price:", round(g["price"].mean(), 2),
                        "pnl:", round(g["pnl"].sum(), 3))
            n = len(done)
            wins = int((done["pnl"] > 0).sum())
            exp = float(done["price"].sum())
            sd = float((done["price"] * (1 - done["price"])).sum() ** 0.5)
            say("")
            say("Wins:", wins, "of", n, "| wins implied by prices paid:", round(exp, 2))
            say("Excess wins:", round(wins - exp, 2), "=", round((wins - exp) / sd, 2),
                "standard deviations (about 2 or more takes many trades)")
        if len(bl):
            say("")
            say("Blocked by rules, NOT counted above:", len(bl))
            bd = bl.dropna(subset=["pnl"])
            for why, g in bl.groupby("blocked"):
                gs = g.dropna(subset=["pnl"])
                say(" ", why, "- trades:", len(g), "settled:", len(gs),
                    "wins:", int((gs["pnl"] > 0).sum()),
                    "would-be pnl:", round(gs["pnl"].sum(), 3))

    try:
        lg = log[log["mins_left"] >= MIN_LEFT].copy()
        lg["bid_up"] = lg["bid_up"].astype(float)
        lg["ask_up"] = lg["ask_up"].astype(float)
        lg["model_p_up"] = lg["model_p_up"].astype(float)
        lg = lg[(lg["ask_up"] - lg["bid_up"]) <= 0.10]
        lg["mkt"] = (lg["bid_up"] + lg["ask_up"]) / 2
        res = {}
        for (kd, en), g in lg.groupby(["kind", "end"]):
            ep = end_price(kd, en)
            if ep is not None:
                res[(kd, en)] = int(ep >= g["S_ref"].iloc[0])
        lg["up"] = [res.get((k, e)) for k, e in zip(lg["kind"], lg["end"])]
        lg = lg.dropna(subset=["up"])
        if len(lg) > 0:
            lg["me"] = (lg["model_p_up"] - lg["up"]) ** 2
            lg["ke"] = (lg["mkt"] - lg["up"]) ** 2
            lg["gap"] = lg["model_p_up"] - lg["mkt"]
            say("")
            say("MODEL vs MARKET (all snapshots with 20+ min left, settled windows)")
            say("Brier score: lower = closer to what happened. 'better' = model beat market.")
            wd = lg.assign(d=lg["ke"] - lg["me"]).groupby(["kind", "end"])["d"].mean()
            for label, sub in [("all", wd)] + [(k, wd.xs(k, level=0)) for k in sorted(lg["kind"].unique())]:
                n = len(sub)
                if n == 0:
                    continue
                part = lg if label == "all" else lg[lg["kind"] == label]
                m = float(sub.mean())
                se = float(sub.std() / n ** 0.5) if n > 1 else 0.0
                z = m / se if se > 0 else 0.0
                say(" ", label, "- windows:", n, "| model:", round(part["me"].mean(), 4),
                    "| market:", round(part["ke"].mean(), 4),
                    "| model better by:", round(m, 4), "(z =", round(z, 2), ")")
            say("When model and market disagree (gap = model minus market price of Up):")
            edges = [-1, -0.08, -0.03, 0.03, 0.08, 1]
            names = ["model 8c+ below", "model 3-8c below", "within 3c",
                     "model 3-8c above", "model 8c+ above"]
            lg["bk"] = pd.cut(lg["gap"], edges, labels=names)
            for nm in names:
                g = lg[lg["bk"] == nm]
                if len(g):
                    say(" ", nm, "- rows:", len(g), "windows:",
                        g.groupby(["kind", "end"]).ngroups,
                        "| model says:", round(g["model_p_up"].mean(), 3),
                        "| market says:", round(g["mkt"].mean(), 3),
                        "| actual Up rate:", round(g["up"].mean(), 3))
            say("(rows overlap within a window, so windows are the real sample size)")

            say("")
            say("FORWARD TEST (set in advance): when the model is 8c+ ABOVE the market,")
            say("is it closer to reality than the market? Only snapshots after", FWD_START[:16], "UTC count.")
            fw = lg[(lg["time_utc"] >= pd.Timestamp(FWD_START)) & (lg["gap"] >= GAP_MIN)]
            if len(fw) == 0:
                say("  no qualifying snapshots yet")
            else:
                wf = fw.groupby(["kind", "end"]).agg(
                    model=("model_p_up", "mean"), mkt=("mkt", "mean"),
                    up=("up", "mean"), me=("me", "mean"), ke=("ke", "mean"))
                nf = len(wf)
                df_ = wf["ke"] - wf["me"]
                mf = float(df_.mean())
                sef = float(df_.std() / nf ** 0.5) if nf > 1 else 0.0
                zf = mf / sef if sef > 0 else 0.0
                say("  windows:", nf, "| needed:", MIN_WINDOWS, "(extend once to", MAX_WINDOWS, "if unclear)")
                say("  model says:", round(wf["model"].mean(), 3),
                    "| market says:", round(wf["mkt"].mean(), 3),
                    "| actual Up rate:", round(wf["up"].mean(), 3))
                say("  model beats market by:", round(mf, 4), "(z =", round(zf, 2), ")")
                if nf < MIN_WINDOWS:
                    verdict = "COLLECTING DATA (no verdict before " + str(MIN_WINDOWS) + " windows)"
                elif nf < MAX_WINDOWS:
                    if zf >= 2:
                        verdict = "PASSED at checkpoint (z >= 2)"
                    elif zf < 1:
                        verdict = "FAILED at checkpoint (z < 1): drop this idea"
                    else:
                        verdict = "UNCLEAR: continue to " + str(MAX_WINDOWS) + " windows, then pass only if z >= 2"
                else:
                    verdict = "PASSED (z >= 2)" if zf >= 2 else "FAILED: drop this idea"
                say("  VERDICT:", verdict)
            fb = lg[(lg["time_utc"] >= pd.Timestamp(FWD_START)) & (lg["gap"] <= -GAP_MIN)]
            if len(fb) > 0:
                wb = fb.groupby(["kind", "end"]).agg(
                    model=("model_p_up", "mean"), mkt=("mkt", "mean"), up=("up", "mean"))
                say("  (for information only, not part of the test) model 8c+ BELOW market: windows:",
                    len(wb), "| model:", round(wb["model"].mean(), 3),
                    "| market:", round(wb["mkt"].mean(), 3),
                    "| actual Up rate:", round(wb["up"].mean(), 3))

            sp = os.path.join(DATA_DIR, "log_shadow.csv")
            if os.path.exists(sp):
                sh = pd.read_csv(sp)
                sh["time_utc"] = pd.to_datetime(sh["time_utc"], utc=True)
                sh["end"] = pd.to_datetime(sh["end"], utc=True)
                tg = lg.merge(sh[["time_utc", "kind", "end", "tree_p_up"]],
                              on=["time_utc", "kind", "end"], how="inner")
                if len(tg) > 0:
                    tg["tre"] = (tg["tree_p_up"].astype(float) - tg["up"]) ** 2
                    say("")
                    say("SHADOW TEST: binomial tree vs main model vs market (same snapshots)")
                    nwin = tg.groupby(["kind", "end"]).ngroups
                    say("  windows:", nwin, "of 60 needed | rows:", len(tg))
                    say("  Brier - tree:", round(tg["tre"].mean(), 4),
                        "| main:", round(tg["me"].mean(), 4),
                        "| market:", round(tg["ke"].mean(), 4))

                    def paired(a, b, label):
                        d = (tg[a] - tg[b]).groupby([tg["kind"], tg["end"]]).mean()
                        k = len(d)
                        m = float(d.mean())
                        se = float(d.std() / k ** 0.5) if k > 1 else 0.0
                        z = m / se if se > 0 else 0.0
                        say(" ", label, round(m, 4), "(z =", round(z, 2), ")")

                    paired("ke", "tre", "tree beats market by:")
                    paired("me", "tre", "tree beats main model by:")
                    paired("ke", "me", "main model beats market by:")
                    say("  (a negative number means the first one is worse)")

                    def replay(col):
                        seen2, out2 = set(), []
                        for _, r in tg.sort_values("time_utc").iterrows():
                            key = (r["kind"], r["end"])
                            if key in seen2:
                                continue
                            bid, ask, p = float(r["bid_up"]), float(r["ask_up"]), float(r[col])
                            if bid - p >= EDGE:
                                side, price = "No", 1 - bid
                            elif p - ask >= EDGE:
                                side, price = "Up", ask
                            else:
                                continue
                            seen2.add(key)
                            if ask - bid > MAX_SPREAD or not (PMIN <= price <= PMAX):
                                continue
                            win = (r["up"] == 1) if side == "Up" else (r["up"] == 0)
                            pnl = (1 - price if win else -price) - fee_rate(r.get("fee")) * price * (1 - price)
                            out2.append({"entry": r["time_utc"].strftime("%m-%d %H:%M"),
                                         "kind": r["kind"],
                                         "ends": r["end"].strftime("%m-%d %H:%M"),
                                         "side": side, "price": round(price, 2),
                                         "result": "Up" if r["up"] == 1 else "Down",
                                         "pnl": round(pnl, 3)})
                        return out2

                    say("")
                    say("PAPER TRADES on the same snapshots, same 8c rule (settled only):")
                    for label, col in (("main model", "model_p_up"), ("tree", "tree_p_up")):
                        t2 = replay(col)
                        if t2:
                            t2df = pd.DataFrame(t2)
                            say(" ", label, "- trades:", len(t2df),
                                "wins:", int((t2df["pnl"] > 0).sum()),
                                "pnl per share:", round(t2df["pnl"].sum(), 3),
                                "staked:", round(t2df["price"].sum(), 2))
                            say(t2df.tail(15).to_string(index=False))
                        else:
                            say(" ", label, "- no trades yet")
    except Exception as e:
        say("model-vs-market section failed:", str(e)[:80])

    say("as of", now.strftime("%Y-%m-%d %H:%M"), "UTC")
    with open(os.path.join(DATA_DIR, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


try:
    main()
except Exception as e:
    print("score failed:", e)