import os, json, math, time
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

B = "https://data-api.binance.vision/api/v3"
GAMMA = "https://gamma-api.polymarket.com"
ET = ZoneInfo("America/New_York")
DATA = "data/btc_returns.csv"
OUT = "data/log.csv"
SHADOW = "data/log_shadow.csv"
lam = 0.94
os.makedirs("data", exist_ok=True)


def download():
    end = int(time.time() * 1000)
    start = end - 365 * 86400 * 1000
    rows = []
    while start < end:
        r = requests.get(B + "/klines", params={
            "symbol": "BTCUSDT", "interval": "15m",
            "startTime": start, "limit": 1000}, timeout=30)
        r.raise_for_status()
        d = r.json()
        if not d:
            break
        rows.extend(d)
        start = d[-1][0] + 1
        time.sleep(0.2)
    df = pd.DataFrame({
        "time": pd.to_datetime([x[0] for x in rows], unit="ms"),
        "close": [float(x[4]) for x in rows]})
    df["ret"] = np.log(df["close"] / df["close"].shift(1))
    df = df.dropna()
    df.to_csv(DATA, index=False)
    return df


if os.path.exists(DATA):
    df = pd.read_csv(DATA)
else:
    df = download()

r = df["ret"].values
n = len(r)
var = np.zeros(n)
var[0] = r[:100].var()
for t in range(1, n):
    var[t] = lam * var[t - 1] + (1 - lam) * r[t - 1] ** 2
vol = np.sqrt(var)
L = np.concatenate([[0], np.cumsum(r)])
pools = {}


def pool(h):
    if h not in pools:
        idx = np.arange(100, n - h)
        z = (L[idx + h] - L[idx]) / (vol[idx] * np.sqrt(h))
        pools[h] = np.sort(z)
    return pools[h]


def model_p_up(S_ref, S_now, mins_left, vol_now):
    h = max(1, round(mins_left / 15))
    z = pool(h)
    steps = max(mins_left / 15, 0.01)
    need = np.log(S_ref / S_now) / (vol_now * np.sqrt(steps))
    p = 1 - np.searchsorted(z, need) / len(z)
    return float(min(max(p, 0.001), 0.999))


def tree_p_up(S_ref, S_now, mins_left, vol_now, n_steps=201):
    # SHADOW MODEL: binomial tree. Same volatility as the main model,
    # but fixed up/down steps (which behaves like a bell curve).
    steps15 = max(mins_left / 15, 0.01)
    sig = vol_now * math.sqrt(steps15 / n_steps)
    u = math.exp(sig)
    d = 1.0 / u
    p = (1 - d) / (u - d)
    x = math.log(S_ref / S_now) / sig
    total = 0.0
    for k in range(n_steps + 1):
        j = 2 * k - n_steps
        frac = min(1.0, max(0.0, (j + 1 - x) / 2.0))
        if frac > 0:
            total += math.comb(n_steps, k) * p ** k * (1 - p) ** (n_steps - k) * frac
    return float(min(max(total, 0.001), 0.999))


def hr(h):
    ap = "AM" if h % 24 < 12 else "PM"
    return str((h % 12) or 12) + ":00" + ap


def targets(now):
    ne = now.astimezone(ET)
    ed = ne.replace(hour=12, minute=0, second=0, microsecond=0)
    if ed <= ne:
        ed += timedelta(days=1)
    t1 = ("Bitcoin Up or Down on " + ed.strftime("%B")
          + " " + str(ed.day) + "?")
    daily = ("daily", t1, ed - timedelta(days=1), ed)
    sh = (ne.hour // 4) * 4
    s4 = ne.replace(hour=sh, minute=0, second=0, microsecond=0)
    t2 = ("Bitcoin Up or Down - " + s4.strftime("%B") + " "
          + str(s4.day) + ", " + hr(sh) + "-" + hr(sh + 4) + " ET")
    four = ("4h", t2, s4, s4 + timedelta(hours=4))
    return [daily, four]


def find(title, end_utc):
    ev = requests.get(GAMMA + "/public-search", params={
        "q": title, "limit_per_type": 20,
        "events_status": "active"}, timeout=30).json().get("events", [])
    want = end_utc.strftime("%Y-%m-%dT%H")
    for e in ev:
        for m in e.get("markets", []):
            ok = m.get("question") == title
            if ok and (m.get("endDate") or "").startswith(want):
                return m
    return None


def price_at(dt):
    k = requests.get(B + "/klines", params={
        "symbol": "BTCUSDT", "interval": "1m",
        "startTime": int(dt.timestamp()) * 1000, "limit": 1},
        timeout=30).json()
    return (float(k[0][1]) + float(k[0][4])) / 2


now = datetime.now(timezone.utc)
S_now = float(requests.get(B + "/ticker/price",
              params={"symbol": "BTCUSDT"}, timeout=30).json()["price"])
rec = requests.get(B + "/klines", params={
    "symbol": "BTCUSDT", "interval": "15m", "limit": 1000},
    timeout=30).json()
c = np.array([float(x[4]) for x in rec])
rr = np.diff(np.log(c))
v = rr[:100].var()
for x in rr:
    v = lam * v + (1 - lam) * x ** 2
vol_now = np.sqrt(v)

for kind, title, start, end in targets(now):
    try:
        su = start.astimezone(timezone.utc)
        eu = end.astimezone(timezone.utc)
        ml = (eu - now).total_seconds() / 60
        if ml <= 0:
            continue
        S_ref = price_at(su)
        p = model_p_up(S_ref, S_now, ml, vol_now)
        m = find(title, eu)
        if not m:
            print("not found:", title)
            continue
        row = {
            "time_utc": now.isoformat(timespec="seconds"),
            "kind": kind, "market": title,
            "start": su.isoformat(), "end": eu.isoformat(),
            "S_ref": S_ref, "S_now": S_now,
            "mins_left": round(ml), "model_p_up": round(p, 4),
            "bid_up": m.get("bestBid"), "ask_up": m.get("bestAsk"),
            "outcomes": m.get("outcomes"),
            "fee": json.dumps(m.get("feeSchedule"))}
        head = not os.path.exists(OUT)
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=head,
                                   index=False)
        print(kind, "model:", row["model_p_up"],
              "bid/ask:", row["bid_up"], "/", row["ask_up"],
              "left:", row["mins_left"])
        try:
            pt = tree_p_up(S_ref, S_now, ml, vol_now)
            srow = {"time_utc": row["time_utc"], "kind": kind,
                    "end": row["end"], "tree_p_up": round(pt, 4)}
            shead = not os.path.exists(SHADOW)
            pd.DataFrame([srow]).to_csv(SHADOW, mode="a", header=shead,
                                        index=False)
        except Exception as e2:
            print("shadow skipped:", e2)
    except Exception as e:
        print(kind, "skipped:", e)