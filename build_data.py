#!/usr/bin/env python3
"""NFL Stats Tracker data pipeline. Downloads free nflverse data and writes data.json.
Usage: python3 build_data.py [season] [outdir]"""
import sys, os, json, datetime, urllib.request
import pandas as pd, numpy as np

SEASON = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(OUT, "raw"); os.makedirs(RAW, exist_ok=True)
B = "https://github.com/nflverse/nflverse-data/releases/download"
FILES = {
    "pw": f"{B}/stats_player/stats_player_week_{SEASON}.parquet",
    "pbp": f"{B}/pbp/play_by_play_{SEASON}.parquet",
    "ros": f"{B}/rosters/roster_{SEASON}.parquet",
    "inj": f"{B}/injuries/injuries_{SEASON}.parquet",
    "games": "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv",
}
paths = {}
for k, u in FILES.items():
    p = os.path.join(RAW, os.path.basename(u)); paths[k] = p
    try: urllib.request.urlretrieve(u, p)
    except Exception as e:
        if k == "inj": paths[k] = None; print("injury report not available:", e)
        else: raise

pw = pd.read_parquet(paths["pw"]); pw = pw[pw.season_type == "REG"]
pbp = pd.read_parquet(paths["pbp"]); pbp = pbp[pbp.season_type == "REG"]
ros = pd.read_parquet(paths["ros"])
games = pd.read_csv(paths["games"]); games = games[(games.season == SEASON) & (games.game_type == "REG")]

def r(x, n=1):
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)): return None
        return round(float(x), n)
    except Exception: return None

last_week = int(pw.week.max())
unplayed = games[games.result.isna()]
# upcoming week = first week where most games are still unplayed
next_week = None
for wk_, gg in games.groupby("week"):
    if gg.result.isna().sum() > len(gg) / 2: next_week = int(wk_); break

# ---------------- players ----------------
F = ["completions","attempts","passing_yards","passing_tds","passing_interceptions","sacks_suffered",
     "carries","rushing_yards","rushing_tds","receptions","targets","receiving_yards","receiving_tds",
     "receiving_yards_after_catch","def_tackles_solo","def_tackle_assists","def_tackles_for_loss","def_sacks",
     "def_qb_hits","def_interceptions","def_pass_defended","def_fumbles_forced","def_tds"]
KEYS = ["cmp","att","pyd","ptd","int","sk","car","ryd","rtd","rec","tgt","recyd","rectd","yac",
        "tkl","ast","tfl","sacks","qbh","dint","pd","ff","dtd"]
pw[F] = pw[F].fillna(0)
# ---- data checks: only finished games, and no impossible stat lines ----
played_ids = set(games[games.result.notna()].game_id)
before = len(pw); pw = pw[pw.game_id.isin(played_ids)]
if len(pw) < before: print(f"data check: dropped {before - len(pw)} rows from games not yet played")
_rc = pbp[(pbp.complete_pass == 1) & pbp.receiver_player_id.notna()].groupby(["receiver_player_id", "week"]).agg(
    _rec=("complete_pass", "size"), _recyd=("receiving_yards", "sum"), _yac=("yards_after_catch", "sum"))
_ru = pbp[(pbp.rush_attempt == 1) & pbp.rusher_player_id.notna()].groupby(["rusher_player_id", "week"]).agg(
    _car=("rush_attempt", "size"), _ryd=("rushing_yards", "sum"))
_rc.index.names = _ru.index.names = ["player_id", "week"]
pw = pw.join(_rc, on=["player_id", "week"]).join(_ru, on=["player_id", "week"])
for c_ in ("_rec", "_recyd", "_yac", "_car", "_ryd"): pw[c_] = pw[c_].fillna(0)
bad_rec = (pw.receptions == 0) & (pw.receiving_yards != 0) | (pw.receptions > pw.targets)
bad_run = (pw.carries == 0) & (pw.rushing_yards != 0)
pw.loc[bad_rec, "receptions"] = pw.loc[bad_rec, "_rec"]; pw.loc[bad_rec, "receiving_yards"] = pw.loc[bad_rec, "_recyd"]
pw.loc[bad_rec, "receiving_yards_after_catch"] = pw.loc[bad_rec, "_yac"]
pw.loc[bad_rec & (pw.receptions == 0), "receiving_tds"] = 0
pw.loc[bad_run, "carries"] = pw.loc[bad_run, "_car"]; pw.loc[bad_run, "rushing_yards"] = pw.loc[bad_run, "_ryd"]
if bad_rec.sum() or bad_run.sum(): print(f"data check: fixed {int(bad_rec.sum() + bad_run.sum())} impossible stat lines using play-by-play")
pw = pw.drop(columns=["_rec", "_recyd", "_yac", "_car", "_ryd"])
pw = pw[(pw[F].abs().sum(axis=1) > 0)]
latest = pw.sort_values("week").groupby("player_id").tail(1).set_index("player_id")
rosinfo = ros.sort_values("week").groupby("gsis_id").tail(1).set_index("gsis_id")

# play-by-play derived strengths
pas = pbp[(pbp.pass_attempt == 1) & (pbp.sack != 1) & pbp.air_yards.notna()].copy()
pas["depth"] = np.where(pas.air_yards >= 20, "deep", np.where(pas.air_yards >= 10, "mid", "short"))
run = pbp[(pbp.rush_attempt == 1) & (pbp.qb_scramble != 1)].copy()

def share(s):
    c = s.value_counts(normalize=True); return {k: r(v * 100, 0) for k, v in c.items()}

recv = {}
for pid, g in pas[pas.receiver_player_id.notna()].groupby("receiver_player_id"):
    if len(g) < 5: continue
    comp = g[g.complete_pass == 1]
    deep = g[g.depth == "deep"]
    recv[pid] = {
        "n": len(g), "adot": r(g.air_yards.mean()),
        "depth": share(g.depth), "side": share(g.pass_location.dropna()),
        "catch": r(g.complete_pass.mean() * 100, 0),
        "yac": r(comp.yards_after_catch.mean()) if len(comp) else None,
        "deepCatch": r(deep.complete_pass.mean() * 100, 0) if len(deep) >= 3 else None,
        "epa": r(g.epa.mean(), 2),
    }
rush = {}
for pid, g in run[run.rusher_player_id.notna()].groupby("rusher_player_id"):
    if len(g) < 10: continue
    gap = g.run_gap.fillna("middle"); loc = g.run_location.fillna("middle")
    zone = np.where(gap == "end", "outside", np.where(gap == "tackle", "tackle", "inside"))
    rush[pid] = {"n": len(g), "side": share(loc), "zone": share(pd.Series(zone)),
                 "ypc": r(g.yards_gained.mean()), "explosive": r((g.yards_gained >= 10).mean() * 100, 0),
                 "stuff": r((g.yards_gained <= 0).mean() * 100, 0), "epa": r(g.epa.mean(), 2)}
qbs = {}
for pid, g in pas[pas.passer_player_id.notna()].groupby("passer_player_id"):
    if len(g) < 30: continue
    dz = {}
    for d, gg in g.groupby("depth"):
        dz[d] = {"pct": r(len(gg) / len(g) * 100, 0), "cmp": r(gg.complete_pass.mean() * 100, 0), "epa": r(gg.epa.mean(), 2)}
    qbs[pid] = {"n": len(g), "adot": r(g.air_yards.mean()), "depth": dz, "side": share(g.pass_location.dropna()),
                "epa": r(g.epa.mean(), 2)}

players = []
for pid, g in pw.groupby("player_id"):
    L = latest.loc[pid]
    tot = g[F].sum()
    weeks = [[int(w.week), w.opponent_team] + [r(w[f], 1) for f in F] for _, w in g.sort_values("week").iterrows()]
    ri = rosinfo.loc[pid] if pid in rosinfo.index else None
    p = {"id": pid, "name": L.player_display_name, "pos": L.position, "grp": L.position_group, "team": L.team,
         "gp": int(g.week.nunique()), "tot": {k: r(tot[f], 1) for k, f in zip(KEYS, F)}, "wk": weeks}
    if ri is not None:
        p["num"] = None if pd.isna(ri.jersey_number) else int(ri.jersey_number)
        p["ht"] = None if pd.isna(ri.height) else int(ri.height)
        p["wt"] = None if pd.isna(ri.weight) else int(ri.weight)
        p["col"] = None if pd.isna(ri.college) else ri.college
        p["exp"] = None if pd.isna(ri.years_exp) else int(ri.years_exp)
    epa = g[["passing_epa","rushing_epa","receiving_epa"]].fillna(0).sum()
    p["epa"] = {"pass": r(epa.passing_epa), "rush": r(epa.rushing_epa), "rec": r(epa.receiving_epa)}
    if pid in recv: p["recv"] = recv[pid]
    if pid in rush: p["rush"] = rush[pid]
    if pid in qbs: p["qb"] = qbs[pid]
    players.append(p)

# ---------------- teams ----------------
plays = pbp[(pbp.play_type.isin(["pass", "run"])) & pbp.epa.notna()]
TEAMS = sorted(plays.posteam.dropna().unique())
# receiver position for defense-vs-position
pos_map = rosinfo["position"].to_dict()
pas["rpos"] = pas.receiver_player_id.map(pos_map)

def lg_rank(d, key, asc):
    vals = sorted([(v[key], t) for t, v in d.items() if v[key] is not None], reverse=not asc)
    for i, (_, t) in enumerate(vals): d[t][key + "_rk"] = i + 1

done = games[games.result.notna()]
teams = {}
for t in TEAMS:
    o = plays[plays.posteam == t]; d = plays[plays.defteam == t]
    op, dp = o[o.play_type == "pass"], d[d.play_type == "pass"]
    orn, drn = o[o.play_type == "run"], d[d.play_type == "run"]
    hg = done[done.home_team == t]; ag = done[done.away_team == t]
    pf = hg.home_score.sum() + ag.away_score.sum(); pa = hg.away_score.sum() + ag.home_score.sum()
    w = (hg.result > 0).sum() + (ag.result < 0).sum(); l = (hg.result < 0).sum() + (ag.result > 0).sum()
    tie = (hg.result == 0).sum() + (ag.result == 0).sum(); gp = len(hg) + len(ag)
    tp = pas[pas.defteam == t]
    dz = {}
    for z in ["short", "mid", "deep"]:
        gg = tp[tp.depth == z]
        dz[z] = {"n": len(gg), "epa": r(gg.epa.mean(), 3), "ypa": r(gg.yards_gained.mean()), "cmp": r(gg.complete_pass.mean() * 100, 0)}
    ds = {}
    for z in ["left", "middle", "right"]:
        gg = tp[tp.pass_location == z]
        ds[z] = {"n": len(gg), "epa": r(gg.epa.mean(), 3), "ypa": r(gg.yards_gained.mean())}
    dpos = {}
    for z in ["WR", "TE", "RB"]:
        gg = tp[tp.rpos == z]
        dpos[z] = {"n": len(gg), "epa": r(gg.epa.mean(), 3), "ypt": r(gg.yards_gained.mean())}
    rr = drn.copy(); gap = rr.run_gap.fillna("middle")
    rr["zone"] = np.where(gap == "end", "outside", np.where(gap == "tackle", "tackle", "inside"))
    drz = {z: {"n": int((rr.zone == z).sum()), "epa": r(rr[rr.zone == z].epa.mean(), 3), "ypc": r(rr[rr.zone == z].yards_gained.mean())}
           for z in ["inside", "tackle", "outside"]}
    teams[t] = {
        "team": t, "w": int(w), "l": int(l), "t": int(tie), "gp": int(gp), "pf": int(pf), "pa": int(pa),
        "off": r(o.epa.mean(), 3), "def": r(d.epa.mean(), 3),
        "passOff": r(op.epa.mean(), 3), "rushOff": r(orn.epa.mean(), 3),
        "passDef": r(dp.epa.mean(), 3), "rushDef": r(drn.epa.mean(), 3),
        "offYpp": r(o.yards_gained.mean()), "defYpp": r(d.yards_gained.mean()),
        "passYpg": r(op.yards_gained.sum() / max(gp, 1)), "rushYpg": r(orn.yards_gained.sum() / max(gp, 1)),
        "passYpgA": r(dp.yards_gained.sum() / max(gp, 1)), "rushYpgA": r(drn.yards_gained.sum() / max(gp, 1)),
        "offSucc": r(o.success.mean() * 100, 1), "defSucc": r(d.success.mean() * 100, 1),
        "sacks": int(d.sack.fillna(0).sum()), "takeaways": int(d.interception.fillna(0).sum() + d.fumble_lost.fillna(0).sum()),
        "giveaways": int(o.interception.fillna(0).sum() + o.fumble_lost.fillna(0).sum()),
        "dDepth": dz, "dSide": ds, "dPos": dpos, "dRun": drz,
    }
for t, v in teams.items():
    v["net"] = r((v["off"] or 0) - (v["def"] or 0), 3)
    v["pdpg"] = r((v["pf"] - v["pa"]) / max(v["gp"], 1))
    wp = (v["w"] + 0.5 * v["t"]) / max(v["gp"], 1)
    # power score: efficiency (60%), point diff (25%), record (15%), on z-scales
    v["_wp"] = wp
nets = np.array([v["net"] for v in teams.values()]); pds = np.array([v["pdpg"] for v in teams.values()]); wps = np.array([v["_wp"] for v in teams.values()])
z = lambda a, x: (x - a.mean()) / (a.std() or 1)
for v in teams.values():
    v["power"] = r(50 + 10 * (0.6 * z(nets, v["net"]) + 0.25 * z(pds, v["pdpg"]) + 0.15 * z(wps, v["_wp"])), 1)
    del v["_wp"]
for k, asc in [("power", False), ("off", False), ("def", True), ("passOff", False), ("rushOff", False),
               ("passDef", True), ("rushDef", True), ("net", False)]:
    lg_rank(teams, k, asc)

# league baselines for matchup math
lg = {"depth": {zn: pas[pas.depth == zn].epa.mean() for zn in ["short", "mid", "deep"]},
      "side": {zn: pas[pas.pass_location == zn].epa.mean() for zn in ["left", "middle", "right"]},
      "pos": {zn: pas[pas.rpos == zn].epa.mean() for zn in ["WR", "TE", "RB"]}}
rr = run.copy(); gap = rr.run_gap.fillna("middle")
rr["zone"] = np.where(gap == "end", "outside", np.where(gap == "tackle", "tackle", "inside"))
lg["run"] = {zn: rr[rr.zone == zn].epa.mean() for zn in ["inside", "tackle", "outside"]}
# rank each defense within zones (1 = best defense)
for cat, key in [("depth", "dDepth"), ("side", "dSide"), ("pos", "dPos"), ("run", "dRun")]:
    zones = list(lg[cat].keys())
    for zn in zones:
        vals = sorted([(teams[t][key][zn]["epa"], t) for t in teams if teams[t][key][zn]["epa"] is not None])
        for i, (_, t) in enumerate(vals): teams[t][key][zn]["rk"] = i + 1

# ---------------- matchups for next week ----------------
LBL = {"short": "short", "mid": "intermediate", "deep": "deep",
       "left": "left side", "middle": "middle", "right": "right side",
       "inside": "inside runs", "tackle": "off-tackle runs", "outside": "outside runs"}
matchups = []; sched = []
if next_week:
    # every unplayed game up to and including next week (e.g. tonight's MNF + next week)
    wk = games[games.result.isna() & (games.week <= next_week)].sort_values(["gameday", "gametime"])
    opp = {}; gweek = {}
    for _, gm in wk.iterrows():
        sched.append({"away": gm.away_team, "home": gm.home_team, "day": gm.gameday, "time": gm.gametime, "week": int(gm.week),
                      "weekday": gm.weekday, "roof": None if pd.isna(gm.roof) else gm.roof, "neutral": gm.location == "Neutral",
                      "stadium": None if pd.isna(gm.stadium) else gm.stadium})
        for a_, b_ in ((gm.home_team, gm.away_team), (gm.away_team, gm.home_team)):
            if a_ not in opp: opp[a_] = b_; gweek[a_] = int(gm.week)  # a team's next game comes first
    pbyid = {p["id"]: p for p in players}
    for p in players:
        o = opp.get(p["team"])
        if not o or o not in teams: continue
        D = teams[o]; notes = []; edge = 0.0
        if "recv" in p and p["recv"]["n"] >= 15 and p["pos"] in ("WR", "TE", "RB"):
            R = p["recv"]
            for zn in ["short", "mid", "deep"]:
                sh = (R["depth"].get(zn) or 0) / 100; dv = D["dDepth"][zn]
                if dv["epa"] is None: continue
                diff = dv["epa"] - lg["depth"][zn]; edge += sh * diff
                if sh >= 0.25 and dv["rk"] >= 24: notes.append(f"+ {int(sh*100)}% of targets {LBL[zn]} · {o} #{dv['rk']} vs {LBL[zn]} passes")
                if sh >= 0.25 and dv["rk"] <= 8: notes.append(f"− {int(sh*100)}% of targets {LBL[zn]} · {o} #{dv['rk']} vs {LBL[zn]} passes")
            for zn in ["left", "middle", "right"]:
                sh = (R["side"].get(zn) or 0) / 100; dv = D["dSide"][zn]
                if dv["epa"] is None: continue
                edge += 0.5 * sh * (dv["epa"] - lg["side"][zn])
                if sh >= 0.4 and dv["rk"] >= 26: notes.append(f"+ {int(sh*100)}% of targets to the {LBL[zn]} · {o} #{dv['rk']} there")
            dv = D["dPos"].get(p["pos"])
            if dv and dv.get("epa") is not None:
                edge += 0.5 * (dv["epa"] - lg["pos"][p["pos"]])
                if dv["rk"] >= 26: notes.append(f"+ {o} #{dv['rk']} vs {p['pos']}s")
                if dv["rk"] <= 5: notes.append(f"− {o} #{dv['rk']} vs {p['pos']}s")
            kind = "rec"
        elif "rush" in p and p["rush"]["n"] >= 30:
            R = p["rush"]
            for zn in ["inside", "tackle", "outside"]:
                sh = (R["zone"].get(zn) or 0) / 100; dv = D["dRun"][zn]
                if dv["epa"] is None: continue
                edge += sh * (dv["epa"] - lg["run"][zn])
                if sh >= 0.3 and dv["rk"] >= 24: notes.append(f"+ {int(sh*100)}% {LBL[zn]} · {o} #{dv['rk']} vs them")
                if sh >= 0.3 and dv["rk"] <= 8: notes.append(f"− {int(sh*100)}% {LBL[zn]} · {o} #{dv['rk']} vs them")
            kind = "rush"
        elif "qb" in p and p["qb"]["n"] >= 80:
            Q = p["qb"]
            for zn in ["short", "mid", "deep"]:
                sh = ((Q["depth"].get(zn) or {}).get("pct") or 0) / 100; dv = D["dDepth"][zn]
                if dv["epa"] is None: continue
                edge += sh * (dv["epa"] - lg["depth"][zn])
                if zn == "deep" and sh >= 0.12 and dv["rk"] >= 24: notes.append(f"+ Throws deep {int(sh*100)}% · {o} #{dv['rk']} vs deep passes")
                if zn == "deep" and sh >= 0.12 and dv["rk"] <= 8: notes.append(f"− Throws deep {int(sh*100)}% · {o} #{dv['rk']} vs deep passes")
            if D["passDef_rk"] >= 26: notes.append(f"+ {o} has the #{D['passDef_rk']} pass defense")
            if D["passDef_rk"] <= 5: notes.append(f"− {o} has the #{D['passDef_rk']} pass defense")
            kind = "qb"
        else:
            continue
        matchups.append({"id": p["id"], "name": p["name"], "pos": p["pos"], "team": p["team"], "opp": o,
                         "kind": kind, "edge": r(edge * 100, 1), "notes": notes})
    matchups.sort(key=lambda m: -(m["edge"] or 0))



# ---------------- injuries & weather ----------------
import urllib.parse
# injury report: the official game-status list for each team's upcoming game week
inj = {}
if paths.get("inj"):
    try:
        ij = pd.read_parquet(paths["inj"]); ij = ij[ij.season_type == "REG"] if "season_type" in ij else ij
        for _, x in ij.iterrows():
            t_ = x.team
            if gweek.get(t_) != int(x.week): continue  # only the report for the team's next game
            st_ = None if pd.isna(x.report_status) else str(x.report_status)
            inj[x.gsis_id] = {"status": st_, "injury": None if pd.isna(x.report_primary_injury) else str(x.report_primary_injury),
                              "practice": None if pd.isna(x.practice_status) else str(x.practice_status)}
    except Exception as e: print("injury parse failed:", e)
# roster status (injured reserve, practice squad, cut, etc.) from the latest weekly roster
ros_status = ros.sort_values("week").groupby("gsis_id").tail(1).set_index("gsis_id")["status"].to_dict()
def avail(pid):
    """returns ('out'|'doubt'|'q'|'ok', label)"""
    rs = ros_status.get(pid)
    if rs in ("RES", "CUT", "RET", "DEV", "EXE", "INA", "SUS"):
        return "out", {"RES": "Injured reserve", "DEV": "Practice squad", "CUT": "Released", "RET": "Retired", "SUS": "Suspended"}.get(rs, "Inactive")
    i_ = inj.get(pid)
    if i_ and i_["status"]:
        s_ = i_["status"].lower(); lab_ = i_["status"] + (f" ({i_['injury']})" if i_["injury"] else "")
        if s_.startswith("out"): return "out", lab_
        if s_.startswith("doubt"): return "doubt", lab_
        if s_.startswith("quest"): return "q", lab_
    return "ok", None

# weather for outdoor games (Open-Meteo, free, no key). Retractable roofs are treated as covered in bad weather.
STAD = {"ARI": (33.5276, -112.2626), "ATL": (33.7554, -84.4008), "BAL": (39.2780, -76.6227), "BUF": (42.7738, -78.7870),
        "CAR": (35.2258, -80.8528), "CHI": (41.8623, -87.6167), "CIN": (39.0955, -84.5161), "CLE": (41.5061, -81.6995),
        "DAL": (32.7473, -97.0945), "DEN": (39.7439, -105.0201), "DET": (42.3400, -83.0456), "GB": (44.5013, -88.0622),
        "HOU": (29.6847, -95.4107), "IND": (39.7601, -86.1639), "JAX": (30.3239, -81.6373), "KC": (39.0489, -94.4839),
        "LA": (33.9535, -118.3392), "LAC": (33.9535, -118.3392), "LV": (36.0909, -115.1833), "MIA": (25.9580, -80.2389),
        "MIN": (44.9737, -93.2575), "NE": (42.0909, -71.2643), "NO": (29.9511, -90.0812), "NYG": (40.8135, -74.0745),
        "NYJ": (40.8135, -74.0745), "PHI": (39.9008, -75.1675), "PIT": (40.4468, -80.0158), "SF": (37.4030, -121.9700),
        "SEA": (47.5952, -122.3316), "TB": (27.9759, -82.5033), "TEN": (36.1665, -86.7713), "WAS": (38.9078, -76.8645)}
COVERED = {"ARI", "ATL", "DAL", "DET", "HOU", "IND", "LA", "LAC", "LV", "MIN", "NO"}
def get_weather(g_):
    h_ = g_["home"]
    if g_.get("roof") in ("dome", "closed") or (g_.get("roof") is None and h_ in COVERED and not g_.get("neutral")):
        return {"indoor": True, "text": "Indoors (roof)"}
    if g_.get("neutral") or h_ not in STAD: return {"indoor": None, "text": "Neutral site, weather not checked"}
    try:
        lat, lon = STAD[h_]
        q = urllib.parse.urlencode({"latitude": lat, "longitude": lon, "hourly": "temperature_2m,apparent_temperature,precipitation,precipitation_probability,rain,snowfall,wind_speed_10m,wind_gusts_10m,weather_code,visibility,relative_humidity_2m",
                                    "temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "precipitation_unit": "inch",
                                    "timezone": "America/New_York", "start_date": g_["day"], "end_date": g_["day"]})
        with urllib.request.urlopen("https://api.open-meteo.com/v1/forecast?" + q, timeout=20) as resp: w = json.load(resp)["hourly"]
        hr = int(str(g_["time"]).split(":")[0]); idx = [i for i, t in enumerate(w["time"]) if hr <= int(t[11:13]) <= hr + 3]
        if not idx: return {"indoor": False, "text": "Forecast not available yet"}
        avg = lambda k: float(np.mean([w[k][i] or 0 for i in idx])); mx = lambda k: float(max(w[k][i] or 0 for i in idx))
        codes = [int(w["weather_code"][i] or 0) for i in idx]; worst = max(codes)
        COND = {0: "Clear", 1: "Mostly clear", 2: "Partly cloudy", 3: "Cloudy", 45: "Fog", 48: "Freezing fog", 51: "Light drizzle", 53: "Drizzle",
                55: "Heavy drizzle", 56: "Freezing drizzle", 57: "Freezing drizzle", 61: "Light rain", 63: "Rain", 65: "Heavy rain", 66: "Freezing rain",
                67: "Freezing rain", 71: "Light snow", 73: "Snow", 75: "Heavy snow", 77: "Snow grains", 80: "Rain showers", 81: "Rain showers",
                82: "Heavy showers", 85: "Snow showers", 86: "Heavy snow showers", 95: "Thunderstorms", 96: "Thunderstorms with hail", 99: "Thunderstorms with hail"}
        return {"indoor": False, "temp": round(avg("temperature_2m")), "feels": round(avg("apparent_temperature")), "wind": round(avg("wind_speed_10m")),
                "gust": round(mx("wind_gusts_10m")), "rainPct": round(mx("precipitation_probability")),
                "precip": round(sum(w["precipitation"][i] or 0 for i in idx), 2), "rain": round(sum(w["rain"][i] or 0 for i in idx), 2),
                "snow": round(sum(w["snowfall"][i] or 0 for i in idx), 1), "code": worst, "cond": COND.get(worst, "Mixed"),
                "vis": round(min(w["visibility"][i] or 99999 for i in idx)), "hum": round(avg("relative_humidity_2m"))}
    except Exception as e:
        print("weather failed", g_["away"], g_["home"], e); return {"indoor": None, "text": "Forecast unavailable"}
def wx_effect(w, home=None):
    """multipliers for passing / rushing stats, point change for the game total, and plain-English notes.
    Looks at wind, gusts, rain, snow, freezing precipitation, thunderstorms, fog, cold, wind chill, heat and altitude."""
    pf, rf, pts, notes = 1.0, 1.0, 0.0, []
    if home == "DEN": pts += 0.5; notes.append("Mile-high altitude helps kickers and tires defenses")
    if not w or w.get("temp") is None: return {"pass": pf, "rush": rf, "pts": pts, "notes": notes}
    code = w.get("code", 0); feels = w.get("feels", w["temp"]); rain_in = w.get("rain", w["precip"]); snow = w["snow"]; likely = w["rainPct"] >= 40
    # wind (gusts count too)
    wind = max(w["wind"], w["gust"] * 0.6)
    if wind >= 25: pf *= 0.80; pts -= 7; notes.append(f"Very strong wind ({w['wind']} mph, gusts {w['gust']}): deep passing and field goals suffer a lot")
    elif wind >= 20: pf *= 0.86; pts -= 5; notes.append(f"Strong wind ({w['wind']} mph, gusts {w['gust']}) hurts passing and kicking")
    elif wind >= 15: pf *= 0.92; pts -= 3; notes.append(f"Windy ({w['wind']} mph, gusts {w['gust']}) cuts into passing")
    elif wind >= 11: pf *= 0.97; pts -= 1; notes.append(f"Breezy ({w['wind']} mph, gusts {w['gust']})")
    # snow
    if snow >= 1.0: pf *= 0.86; rf *= 1.04; pts -= 5; notes.append(f"Heavy snow ({snow} in): slick field and poor footing, teams run more")
    elif snow >= 0.3: pf *= 0.92; rf *= 1.03; pts -= 3; notes.append(f"Snow ({snow} in) favors the run game")
    elif snow >= 0.1 or code in (71, 77, 85): pf *= 0.96; pts -= 1.5; notes.append(f"Light snow possible ({snow} in)")
    # rain / freezing rain (only when it's actually likely)
    if code in (56, 57, 66, 67): pf *= 0.90; rf *= 1.02; pts -= 4; notes.append("Freezing rain: icy ball and field, more fumbles")
    elif likely and rain_in >= 0.4: pf *= 0.90; rf *= 1.03; pts -= 4; notes.append(f"Heavy rain ({rain_in} in, {w['rainPct']}% chance): wet ball, more drops and fumbles")
    elif likely and rain_in >= 0.15: pf *= 0.94; rf *= 1.02; pts -= 2.5; notes.append(f"Steady rain ({rain_in} in, {w['rainPct']}% chance) makes passing sloppier")
    elif likely and rain_in >= 0.03: pf *= 0.97; pts -= 1; notes.append(f"Light rain ({rain_in} in, {w['rainPct']}% chance)")
    # thunderstorms (possible lightning delays) and fog
    if code >= 95: pf *= 0.96; pts -= 1.5; notes.append("Thunderstorms: possible lightning delay and gusty rain")
    if code in (45, 48) or w.get("vis", 99999) < 1000: pf *= 0.95; pts -= 1; notes.append("Fog: low visibility hurts deep passes")
    # cold / wind chill and heat
    if feels <= 5: pf *= 0.94; pts -= 3; notes.append(f"Bitter cold (feels like {feels}°F): hard to grip and catch")
    elif feels <= 20: pf *= 0.97; pts -= 1.5; notes.append(f"Very cold (feels like {feels}°F)")
    elif feels <= 32: pts -= 0.5; notes.append(f"Cold (feels like {feels}°F)")
    if w["temp"] >= 90: rf *= 0.98; pts -= 0.5; notes.append(f"Hot ({w['temp']}°F, {w.get('hum', 0)}% humidity): players tire late")
    return {"pass": pf, "rush": rf, "pts": pts, "notes": notes}
weather = {}; wxe = {}
for g_ in sched:
    key = g_["away"] + "@" + g_["home"]; w = get_weather(g_); weather[key] = w
    e_ = wx_effect(w if not w.get("indoor") else None, g_["home"] if not g_.get("neutral") else None)
    g_["wx"] = w
    for t_ in (g_["away"], g_["home"]):
        if t_ not in wxe and opp.get(t_) in (g_["away"], g_["home"]): wxe[t_] = e_
PASS_STATS = {"pyd", "ptd", "rec", "recyd", "rectd", "tgt", "int"}
RUSH_STATS = {"ryd", "car", "rtd", "qbryd"}
def wx_mult(team, stat):
    e_ = wxe.get(team)
    if not e_: return 1.0
    return e_["pass"] if stat in PASS_STATS else e_["rush"] if stat in RUSH_STATS else (e_["pass"] + e_["rush"]) / 2


# ---------------- injury ripple effects (teammates & opponents) ----------------
recent_wk = pw[pw.week >= pw.week.max() - 3]
use = recent_wk.groupby(["team", "player_id"])[["targets", "carries", "attempts"]].mean().reset_index()
played_recent = set(pw[pw.week >= pw.week.max() - 1].player_id)
ripple = {}  # team -> dict
for t_, U in use.groupby("team"):
    U = U[U.player_id.isin(played_recent)]
    out_ids = [p_ for p_ in U.player_id if avail(p_)[0] in ("out", "doubt")]
    act = U[~U.player_id.isin(out_ids)]; gone = U[U.player_id.isin(out_ids)]
    isrb = lambda df: df[df.player_id.map(lambda i: latest.loc[i].position_group if i in latest.index else "") == "RB"]
    vt, vc = float(gone.targets.sum()), float(isrb(gone).carries.sum())
    at, ac = float(act.targets.sum()) or 1.0, float(isrb(act).carries.sum()) or 1.0
    qb_out = None
    qbs_t = U[U.attempts > 10].sort_values("attempts", ascending=False)
    if len(qbs_t) and qbs_t.iloc[0].player_id in out_ids: qb_out = qbs_t.iloc[0].player_id
    names = lambda ids, col: ", ".join(latest.loc[i].player_display_name for i in ids if i in latest.index and float(U[U.player_id == i][col].iloc[0]) >= 3)
    ripple[t_] = {"tg": min(1.3, 1 + vt / at), "cr": min(1.3, 1 + vc / ac), "qb_out": qb_out,
                  "tg_names": names([i for i in out_ids if i not in ([qb_out] if qb_out else [])], "targets"), "cr_names": names([i for i in out_ids if i in latest.index and latest.loc[i].position_group == "RB"], "carries"), "vt": vt, "vc": vc}
# opponent's top coverage defender out?
cov_out = {}
for t_ in TEAMS:
    dbs_ = [p for p in players if p["team"] == t_ and p["grp"] == "DB" and p["id"] in played_recent]
    dbs_.sort(key=lambda p: -(p["tot"]["dint"] * 3 + p["tot"]["pd"]))
    o_ = [p["name"] for p in dbs_[:2] if avail(p["id"])[0] in ("out", "doubt")]
    if o_: cov_out[t_] = o_
def inj_mult(team, opp_, pos, stat):
    """multiplier + plain-English notes from injuries on his team and the opponent"""
    R_ = ripple.get(team); m, notes = 1.0, []
    if R_:
        if stat in ("rec", "recyd", "rectd", "tgt") and R_["tg"] > 1.03 and R_["tg_names"]:
            m *= 1 + (R_["tg"] - 1) * 0.8; notes.append(f"More targets available: {R_['tg_names']} out ({R_['vt']:.0f} targets/game to replace)")
        if stat in ("ryd", "car", "rtd") and pos == "RB" and R_["cr"] > 1.03 and R_["cr_names"]:
            m *= 1 + (R_["cr"] - 1) * 0.8; notes.append(f"More carries available: {R_['cr_names']} out ({R_['vc']:.0f} carries/game to replace)")
        if R_["qb_out"] and pos in ("WR", "TE", "RB") and stat in ("rec", "recyd", "rectd", "tgt"):
            m *= 0.9; notes.append(f"Backup QB likely: {latest.loc[R_['qb_out']].player_display_name} is out")
    if opp_ in cov_out and stat in ("rec", "recyd", "rectd", "pyd", "ptd"):
        m *= 1.04; notes.append(f"{opp_} missing top cover man: {', '.join(cov_out[opp_])}")
    return m, notes

from math import erf, sqrt, exp
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
# ---------------- game totals ----------------
totals = []
if next_week and len(done):
    def team_games(t):
        rows = []
        for _, gm in done.sort_values(["week"]).iterrows():
            if gm.home_team == t: rows.append((gm.home_score, gm.away_score))
            elif gm.away_team == t: rows.append((gm.away_score, gm.home_score))
        return rows
    lg_ppg = float(np.mean([v for _, gm in done.iterrows() for v in (gm.home_score, gm.away_score)]))
    lg_off = float(np.mean([teams[t]["off"] for t in teams])); lg_def = float(np.mean([teams[t]["def"] for t in teams]))
    ppl = plays.groupby(["posteam", "game_id"]).size().groupby("posteam").mean().to_dict()
    lg_pace = float(np.mean(list(ppl.values())))
    form = {}
    for t in teams:
        tg = team_games(t)
        pf = np.array([a for a, b in tg], float); pa = np.array([b for a, b in tg], float)
        form[t] = {"pf": 0.65 * pf.mean() + 0.35 * pf[-3:].mean(), "pa": 0.65 * pa.mean() + 0.35 * pa[-3:].mean(),
                   "pf_s": pf.mean(), "pa_s": pa.mean(), "pf3": pf[-3:].mean(), "tot": (pf + pa)}
    def team_pts(a, b, home):
        A, Bt = teams[a], teams[b]
        base = 0.5 * (form[a]["pf"] + form[b]["pa"])
        epa_pts = lg_ppg + 30 * ((A["off"] - lg_off) + (Bt["def"] - lg_def))
        pace = ((ppl.get(a, lg_pace) + ppl.get(b, lg_pace)) / 2) / lg_pace
        p = (0.6 * base + 0.4 * epa_pts) * (1 + 0.5 * (pace - 1)) + (1.0 if home else -0.5)
        return max(9.0, min(40.0, p))
    SD = 13.5
    for g_ in sched:
        a, h = g_["away"], g_["home"]
        if a not in teams or h not in teams: continue
        pa_, ph_ = team_pts(a, h, False), team_pts(h, a, True)
        e_ = wxe.get(h) or {"pts": 0, "notes": []}
        pa_ += e_["pts"] / 2; ph_ += e_["pts"] / 2
        inj_notes = []
        # only count players who were playing recently (a long-term absence is already in the team's recent scoring)
        recent_ = set(pw[pw.week >= pw.week.max() - 1].player_id)
        for t_, side in ((a, "a"), (h, "h")):
            tp_ = [p for p in players if p["team"] == t_]
            qbs_ = sorted([p for p in tp_ if p["grp"] == "QB"], key=lambda p: -p["tot"]["att"])
            qbs_ = [p for p in qbs_ if p["id"] in recent_][:1]
            if qbs_ and avail(qbs_[0]["id"])[0] in ("out", "doubt"):
                if side == "a": pa_ -= 3.5
                else: ph_ -= 3.5
                inj_notes.append(f"{t_} starting QB {qbs_[0]['name']} is {avail(qbs_[0]['id'])[1]}, which lowers {t_}'s scoring")
            key_ = sorted([p for p in tp_ if p["grp"] in ("RB", "WR", "TE")], key=lambda p: -(p["tot"]["ryd"] + p["tot"]["recyd"]))[:4]
            outs_ = [p["name"] for p in key_ if p["id"] in recent_ and avail(p["id"])[0] in ("out", "doubt")]
            if outs_:
                if side == "a": pa_ -= 1.0 * len(outs_)
                else: ph_ -= 1.0 * len(outs_)
                inj_notes.append(f"{t_} missing: " + ", ".join(outs_))
        tot = pa_ + ph_; line = round(tot * 2) / 2
        over_l = np.floor(tot - 5) + 0.5; under_l = np.ceil(tot + 5) - 0.5
        p_over = 1 - Phi((over_l - tot) / SD); p_under = Phi((under_l - tot) / SD)
        hist = np.concatenate([form[a]["tot"], form[h]["tot"]])
        A, H = teams[a], teams[h]
        rs = [f"{a} scores {form[a]['pf_s']:.1f}/game (last 3: {form[a]['pf3']:.1f}); {h} allows {form[h]['pa_s']:.1f}",
              f"{h} scores {form[h]['pf_s']:.1f}/game (last 3: {form[h]['pf3']:.1f}); {a} allows {form[a]['pa_s']:.1f}",
              f"Offense ranks: {a} #{A['off_rk']}, {h} #{H['off_rk']} · Defense ranks: {a} #{A['def_rk']}, {h} #{H['def_rk']}",
              f"Their games average {hist.mean():.1f} total points; {int((hist > line).sum())} of {len(hist)} went over {line:g}"]
        pace_ = ((ppl.get(a, lg_pace) + ppl.get(h, lg_pace)) / 2)
        if pace_ > lg_pace * 1.03: rs.append(f"Fast pace: {pace_:.0f} plays per team per game (league {lg_pace:.0f})")
        elif pace_ < lg_pace * 0.97: rs.append(f"Slow pace: {pace_:.0f} plays per team per game (league {lg_pace:.0f})")
        if A["def_rk"] <= 8 and H["def_rk"] <= 8: rs.append("Two top-8 defenses, which leans under")
        if A["off_rk"] <= 8 and H["off_rk"] <= 8: rs.append("Two top-8 offenses, which leans over")
        rs = inj_notes + [("Weather: " + n_) for n_ in e_["notes"]] + rs
        totals.append({"away": a, "home": h, "week": g_.get("week"), "day": g_["day"], "time": g_["time"], "weekday": g_.get("weekday"), "wx": g_.get("wx"), "awayPts": r(pa_), "homePts": r(ph_),
                       "total": r(tot), "line": line, "spread": r(ph_ - pa_), "range": [int(round(tot - 0.67 * SD)), int(round(tot + 0.67 * SD))],
                       "over": {"line": float(over_l), "prob": r(p_over * 100, 0)}, "under": {"line": float(under_l), "prob": r(p_under * 100, 0)},
                       "reasons": rs})


# ---------------- game script (projected spread & team points) ----------------
team_spread = {}; team_pts_proj = {}
for t_ in totals:
    team_spread.setdefault(t_["away"], t_["awayPts"] - t_["homePts"]); team_spread.setdefault(t_["home"], t_["homePts"] - t_["awayPts"])
    team_pts_proj.setdefault(t_["away"], t_["awayPts"]); team_pts_proj.setdefault(t_["home"], t_["homePts"])
PASSV = {"pyd", "ptd", "rec", "recyd", "rectd", "tgt", "int"}; RUSHV = {"ryd", "car", "rtd", "qbryd"}; TDS = {"ptd", "rtd", "rectd", "anytd"}
def gs_mult(team, stat):
    sp = max(-14.0, min(14.0, team_spread.get(team, 0.0))); m = 1.0; notes = []
    if stat in RUSHV: m *= 1 + 0.006 * sp
    elif stat in PASSV: m *= 1 - 0.003 * sp if sp > 0 else 1 + 0.005 * -sp
    if stat in TDS and team in form and form[team]["pf_s"] > 0:
        m *= 1 + 0.5 * (team_pts_proj.get(team, form[team]["pf_s"]) / form[team]["pf_s"] - 1)
    if sp >= 6 and stat in (RUSHV | PASSV) - TDS: notes.append(f"Game script: {team} favored by {sp:.0f}, expect more running late")
    elif sp <= -6 and stat in (RUSHV | PASSV) - TDS: notes.append(f"Game script: {team} underdog by {-sp:.0f}, expect more passing to catch up")
    return m, notes

# ---------------- snap counts (role growing or shrinking) ----------------
snap = {}
try:
    sp_ = os.path.join(RAW, f"snap_counts_{SEASON}.parquet")
    urllib.request.urlretrieve(f"{B}/snap_counts/snap_counts_{SEASON}.parquet", sp_)
    sc = pd.read_parquet(sp_); sc = sc[sc.game_type == "REG"]
    pfr2gsis = ros.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id")["gsis_id"].to_dict()
    sc["gsis"] = sc.pfr_player_id.map(pfr2gsis)
    for gid_, g in sc[sc.gsis.notna() & (sc.offense_snaps > 0)].groupby("gsis"):
        g = g.sort_values("week"); v = g.offense_pct.astype(float).values
        snap[gid_] = {"season": float(v.mean()), "last3": float(v[-3:].mean()), "wk": [[int(w), round(float(x) * 100)] for w, x in zip(g.week, v)]}
except Exception as e: print("snap counts unavailable:", e)
VOL = {"rec", "recyd", "rectd", "tgt", "ryd", "car", "rtd", "anytd", "qbryd"}
def snap_mult(pid, stat):
    S_ = snap.get(pid)
    if not S_ or stat not in VOL or S_["season"] < 0.05 or len(S_["wk"]) < 4: return 1.0, []
    d = S_["last3"] - S_["season"]
    if abs(d) < 0.08: return 1.0, []
    m = max(0.85, min(1.2, (S_["last3"] / S_["season"]) ** 0.6))
    word = "rising" if d > 0 else "falling"
    return m, [f"Snap share {word}: {S_['last3']*100:.0f}% last 3 games vs {S_['season']*100:.0f}% on the season"]
for p in players:
    if p["id"] in snap: p["snap"] = {"s": round(snap[p["id"]]["season"] * 100), "l3": round(snap[p["id"]]["last3"] * 100), "wk": snap[p["id"]]["wk"]}

# ---------------- play style: blitz, play calls, target areas ----------------
# Shown as notes only. In a walk-forward test (fit on 2025, checked on 2026) none of these made the projections
# reliably more accurate, so they never touch proj or prob.
# Blitz, box and play-call charting: FTN Data via nflverse (CC-BY-SA 4.0), this season, about two days after each game.
# Target areas (depth x side) come from this season's play-by-play. They are not routes: no free source publishes
# route types or man/zone during the season, so nothing here may be labeled a route.
def fetch(name, url):
    p_ = os.path.join(RAW, name)
    urllib.request.urlretrieve(url, p_)
    return pd.read_parquet(p_)
def ranks(d):
    """1 = highest rate in the league"""
    return {t: i + 1 for i, (t, _) in enumerate(sorted(d.items(), key=lambda x: -x[1]))}
STYLE_MIN = 100  # plays needed before a team's rate means anything
style = {}
try:
    ftn = fetch(f"ftn_charting_{SEASON}.parquet", f"{B}/ftn_charting/ftn_charting_{SEASON}.parquet").drop(columns=["season", "week"])
    ch = pbp.merge(ftn, left_on=["game_id", "play_id"], right_on=["nflverse_game_id", "nflverse_play_id"])
    db_ = ch[(ch.qb_dropback == 1) & ch.n_blitzers.notna()].copy(); ru_ = ch[(ch.rush_attempt == 1) & (ch.qb_scramble != 1) & ch.n_defense_box.notna()].copy()
    sn_ = ch[ch.play_type.isin(["pass", "run"])].copy()
    db_["blitz"] = db_.n_blitzers > 0; ru_["box"] = ru_.n_defense_box >= 8
    for k, df, by, col in (("blitz", db_, "defteam", "blitz"), ("box", ru_, "defteam", "box"), ("pa", db_, "posteam", "is_play_action"),
                           ("screen", db_, "posteam", "is_screen_pass"), ("motion", sn_, "posteam", "is_motion"), ("rpo", sn_, "posteam", "is_rpo"),
                           ("nohud", sn_, "posteam", "is_no_huddle")):
        g_ = df.assign(_v=df[col].astype(float)).groupby(by)._v.agg(["mean", "size"])
        rate_ = g_[g_["size"] >= STYLE_MIN]["mean"].to_dict(); rk_ = ranks(rate_)
        for t in rate_: style.setdefault(t, {})[k] = {"pct": r(rate_[t] * 100, 0), "rk": rk_[t]}
except Exception as e: print("play charting unavailable:", e)
AREAS = {f"{d} {s_}": f"{lab} {s_}" for d, lab in (("short", "short"), ("mid", "medium"), ("deep", "deep")) for s_ in ("left", "middle", "right")}
AREA_MIN = 15  # throws a defense must have faced in an area before it is ranked
ar_ = pas[pas.receiver_player_id.notna() & pas.pass_location.isin(["left", "middle", "right"])].copy()
ar_["area"] = ar_.depth + " " + ar_.pass_location
areas = {}; area_def = {}
for pid, g in ar_.groupby("receiver_player_id"):
    if len(g) >= 20: areas[pid] = [[k, r(v * 100, 0)] for k, v in g.area.value_counts(normalize=True).head(2).items()]
for an_, g in ar_.groupby("area"):
    a_ = g.groupby("defteam").yards_gained.agg(["mean", "size"]); a_ = a_[a_["size"] >= AREA_MIN]
    if len(a_) < 24: continue  # too few teams to rank
    for i, (t, v) in enumerate(a_["mean"].sort_values().items()):
        area_def.setdefault(t, {})[an_] = {"n": int(a_["size"][t]), "ypt": r(v), "rk": i + 1, "of": len(a_)}
def nth(rk, n):
    """1 -> 'most in the NFL', 3 -> '3rd most', last -> 'fewest in the NFL'"""
    lo = n - rk + 1; k = min(rk, lo); word = "most" if rk <= lo else "fewest"
    if k == 1: return f"{word} in the NFL"
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')} {word}"
STYLE_N = {k: sum(1 for v in style.values() if k in v) for k in ("blitz", "box", "pa", "screen")}
def area_note(pid, opp_):
    """how the opponent defends this receiver's top target areas, naming the one where it stands out most"""
    L_ = [(k, area_def[opp_][k]) for k, _ in areas[pid] if k in area_def.get(opp_, {})]
    if not L_: return None
    out_ = lambda v: min(v["rk"], v["of"] - v["rk"] + 1)
    k, v = min(L_, key=lambda x: out_(x[1])); i = out_(v)
    if i > 8: return f"{opp_} is about average at defending those areas"
    good = v["rk"] <= v["of"] / 2; word = "best" if good else "worst"
    place = word if i == 1 else f"{i}{ {2: 'nd', 3: 'rd'}.get(i, 'th')} {word}"
    return f"{opp_} is {'tough' if good else 'weak'} against {AREAS[k]} throws: {v['ypt']} yards per target, {place} in the NFL"
def style_notes(pid, pos, team, opp_, stat):
    """matchup notes: where a receiver is targeted and how the opponent defends it, then whatever is most unusual about this matchup"""
    out_ = []; cap = 2
    if stat in ("rec", "recyd") or (stat == "anytd" and pos != "RB"):
        if pid in areas:
            out_.append("Targeted most: " + ", ".join(f"{AREAS[k]} {int(v)}%" for k, v in areas[pid]))
            an_ = area_note(pid, opp_)
            if an_: out_.append(an_); cap = 3
        want = [("blitz", opp_), ("screen", team)]
    elif stat in ("pyd", "ptd"): want = [("blitz", opp_), ("pa", team)]
    elif stat == "qbryd": want = [("blitz", opp_)]
    else: want = [("box", opp_)]
    TXT = {"blitz": "{t} blitzes on {p}% of dropbacks, {n}", "screen": "{t} throws screens on {p}% of dropbacks, {n}", "pa": "{t} uses play action on {p}% of dropbacks, {n}",
           "box": "{t} puts 8+ defenders in the box on {p}% of runs, {n}"}
    c_ = []
    for k, t in want:
        v = style.get(t, {}).get(k)
        if v: c_.append((min(v["rk"], STYLE_N[k] - v["rk"] + 1), TXT[k].format(t=t, p=int(v["pct"]), n=nth(v["rk"], STYLE_N[k]))))
    c_.sort(key=lambda x: x[0])
    # always at least one note; more only when they stand out (top or bottom 8)
    for i, txt in c_:
        if len(out_) < cap and (not out_ or i <= 8): out_.append(txt)
    return ["Matchup: " + n_ for n_ in out_]

# ---------------- prop picks for next week ----------------
pw["anytd"] = pw.rushing_tds + pw.receiving_tds
PSTAT = {  # stat: (column, label, ladder, positions)
    "pyd": ("passing_yards", "Pass Yds", [200, 225, 250, 275, 300], ["QB"]),
    "ptd": ("passing_tds", "Pass TDs", [1, 2, 3], ["QB"]),
    "qbryd": ("rushing_yards", "Rush Yds", [20, 25, 30, 40, 50], ["QB"]),
    "ryd": ("rushing_yards", "Rush Yds", [40, 50, 60, 70, 80, 90, 100], ["RB"]),
    "car": ("carries", "Carries", [12, 14, 16, 18, 20], ["RB"]),
    "rec": ("receptions", "Receptions", [3, 4, 5, 6, 7, 8], ["RB", "WR", "TE"]),
    "recyd": ("receiving_yards", "Rec Yds", [30, 40, 50, 60, 70, 80, 90, 100], ["RB", "WR", "TE"]),
    "anytd": ("anytd", "Anytime TD", [1], ["RB", "WR", "TE"]),
}
# what each defense allows per game to each position group
allow = pw.groupby(["opponent_team", "position_group", "week"])[["passing_yards", "passing_tds", "rushing_yards", "carries",
        "receptions", "receiving_yards", "anytd"]].sum().groupby(["opponent_team", "position_group"]).mean()
lg_allow = allow.groupby("position_group").mean()
def allow_rank(pos, col, team):
    try: s_ = allow.xs(pos, level="position_group")[col].sort_values()
    except KeyError: return None
    return int(list(s_.index).index(team)) + 1 if team in s_.index else None
team_last = pw.groupby("team").week.max().to_dict()
props = []
if next_week:
    opp_of = {}; home_of = {}
    for g_ in sched:
        for a_, b_, h_ in ((g_["home"], g_["away"], True), (g_["away"], g_["home"], False)):
            if a_ not in opp_of: opp_of[a_] = b_; home_of[a_] = h_
    mu_by = {m["id"]: m for m in matchups}
    PL = {"QB": "QBs", "RB": "RBs", "WR": "WRs", "TE": "TEs"}
    for pid, g in pw.groupby("player_id"):
        L = latest.loc[pid]; pos = L.position_group; tm_ = L.team
        if pos not in ("QB", "RB", "WR", "TE") or tm_ not in opp_of: continue
        g = g[g.team == tm_].sort_values("week")
        if len(g) < 3 or g.week.max() != team_last.get(tm_): continue  # needs 3+ games and played team's last game
        if pos == "QB" and g.attempts.mean() < 15: continue
        av, avl = avail(pid)
        if av in ("out", "doubt"): continue
        o = opp_of[tm_]
        for sk, (col, lab, ladder, poss) in PSTAT.items():
            if pos not in poss: continue
            v = g[col].astype(float).values; n = len(v)
            mean = v.mean(); last3 = v[-3:].mean()
            if mean <= 0: continue
            base = 0.6 * mean + 0.4 * last3
            try: oa = allow.loc[(o, pos), col]; la = lg_allow.loc[pos, col]
            except KeyError: oa = la = None
            fac = 1.0
            if oa is not None and la: fac = max(0.82, min(1.18, 1 + 0.5 * (oa / la - 1)))
            im_, inotes = inj_mult(tm_, o, pos, sk if sk != "qbryd" else "ryd")
            gm_, gnotes = gs_mult(tm_, sk); sm_, snotes = snap_mult(pid, sk)
            proj = base * fac * wx_mult(tm_, sk) * im_ * gm_ * sm_
            if sk == "anytd":
                lam = proj; prob = 1 - exp(-lam); hits = int((v >= 1).sum()); T = 1
                if prob < 0.5: continue
                best = (T, prob, hits)
            else:
                sd = max(v.std(ddof=1) if n > 1 else 0, 0.3 * mean, 1.0)
                best = None
                for T in ladder:
                    if T < 0.7 * proj: continue  # skip trivial lines
                    pn = 1 - Phi((T - 0.5 - proj) / sd)
                    hits = int((v >= T).sum()); pe = (hits + 1) / (n + 2)
                    prob = 0.6 * pn + 0.4 * pe
                    prob = 0.5 + (prob - 0.5) * min(1.0, n / 6)
                    if prob >= 0.64: best = (T, prob, hits)
                if not best: continue
            T, prob, hits = best
            prob = min(prob, 0.88)
            if av == "q": prob -= 0.08
            if prob < 0.6: continue
            rk_ = allow_rank(pos, col, o)
            reasons = []
            unit = lab if "TD" in lab else lab.lower()
            if sk == "anytd":
                reasons.append(f"{int(v.sum())} total TDs in {n} games ({hits} of {n} games with a TD)")
            else:
                reasons.append(f"Averaging {mean:.1f} {unit}/game (last 3: {last3:.1f})")
                reasons.append(f"Hit {T}+ in {hits} of {n} games")
            if sk == "ryd": reasons.append(f"Getting {g.carries.mean():.1f} carries/game")
            if sk in ("rec", "recyd"):
                ts = g.target_share.dropna().mean() if "target_share" in g else None
                reasons.append(f"{g.targets.mean():.1f} targets/game" + (f" ({ts*100:.0f}% target share)" if ts and ts == ts else ""))
            if oa is not None and rk_:
                worst = rk_ >= 22; best_ = rk_ <= 10
                reasons.append(f"{o} allows {oa:.1f} {unit}/game to {PL[pos]} (#{rk_} of 32{', a weak spot' if worst else ', a tough spot' if best_ else ''})")
            T_o = teams.get(tm_, {}); T_d = teams.get(o, {})
            if sk in ("ryd", "car", "qbryd") and T_d.get("rushDef_rk"): reasons.append(f"{o} run defense ranks #{T_d['rushDef_rk']}; {tm_} run offense ranks #{T_o.get('rushOff_rk')}")
            if sk in ("pyd", "ptd", "rec", "recyd") and T_d.get("passDef_rk"): reasons.append(f"{o} pass defense ranks #{T_d['passDef_rk']}; {tm_} pass offense ranks #{T_o.get('passOff_rk')}")
            mu = mu_by.get(pid); risk = None
            if mu:
                pos_notes = [x[2:] for x in mu["notes"] if x.startswith("+")]
                neg_notes = [x[2:] for x in mu["notes"] if x.startswith("−")]
                if pos_notes: reasons.append(pos_notes[0])
                if neg_notes: risk = neg_notes[0]
            if risk is None and rk_ and rk_ <= 8: risk = f"{o} is one of the stingier defenses vs {PL[pos]}"
            if risk is None and last3 < 0.8 * mean: risk = f"Trending down lately ({last3:.1f} over the last 3)"
            e_ = wxe.get(tm_) or {}
            if e_.get("notes") and wx_mult(tm_, sk) != 1.0: reasons.append("Weather: " + "; ".join(e_["notes"]))
            reasons.extend("Injuries: " + n_ for n_ in inotes)
            reasons.extend(snotes + gnotes)
            reasons.extend(style_notes(pid, pos, tm_, o, sk))
            if av == "q": risk = f"Listed {avl}, may not play"
            props.append({"id": pid, "name": L.player_display_name, "pos": L.position, "team": tm_, "opp": o,
                          "home": home_of[tm_], "week": gweek.get(tm_), "inj": avl if av == "q" else None, "stat": sk, "label": lab, "line": T, "proj": r(proj, 1),
                          "prob": r(prob * 100, 0), "hits": hits, "n": n, "reasons": reasons, "risk": risk})
    # keep the best 2 props per player
    props.sort(key=lambda x: -x["prob"])
    seen = {}; kept = []
    for p_ in props:
        c_ = seen.get(p_["id"], 0)
        if c_ < 2: kept.append(p_); seen[p_["id"]] = c_ + 1
    props = kept

# ---------------- full projections for next week ----------------
projections = {}
if next_week:
    PCOLS = {"QB": [("pyd","passing_yards"),("ptd","passing_tds"),("int","passing_interceptions"),("car","carries"),("ryd","rushing_yards")],
             "RB": [("car","carries"),("ryd","rushing_yards"),("rtd","rushing_tds"),("tgt","targets"),("rec","receptions"),("recyd","receiving_yards"),("rectd","receiving_tds")],
             "WR": [("tgt","targets"),("rec","receptions"),("recyd","receiving_yards"),("rectd","receiving_tds"),("ryd","rushing_yards")],
             "TE": [("tgt","targets"),("rec","receptions"),("recyd","receiving_yards"),("rectd","receiving_tds")]}
    pinfo = {p["id"]: p for p in players}
    # defenders to watch on each team
    watch = {}
    for t in TEAMS:
        roster_ = [p for p in players if p["team"] == t]
        dbs = sorted([p for p in roster_ if p["grp"] == "DB"], key=lambda p: -(p["tot"]["dint"] * 3 + p["tot"]["pd"]))[:3]
        rush_ = sorted([p for p in roster_ if p["grp"] in ("DL", "LB")], key=lambda p: -(p["tot"]["sacks"] * 3 + p["tot"]["qbh"]))[:2]
        tack = sorted([p for p in roster_ if p["grp"] in ("LB", "DL")], key=lambda p: -(p["tot"]["tfl"] * 3 + p["tot"]["tkl"] + p["tot"]["ast"] * 0.5))[:2]
        fm = lambda p, kind: {"id": p["id"], "name": p["name"], "pos": p["pos"],
            "line": (f"{int(p['tot']['dint'])} INT · {int(p['tot']['pd'])} PD" if kind == "cov" else
                     f"{p['tot']['sacks']:g} sacks · {int(p['tot']['qbh'])} QB hits" if kind == "rush" else
                     f"{int(p['tot']['tkl'] + p['tot']['ast'])} tkl · {int(p['tot']['tfl'])} TFL")}
        watch[t] = {"cov": [fm(p, "cov") for p in dbs], "rush": [fm(p, "rush") for p in rush_], "run": [fm(p, "run") for p in tack]}
    mu_by = {m["id"]: m for m in matchups}
    for pid, g in pw.groupby("player_id"):
        L = latest.loc[pid]; pos = L.position_group; tm_ = L.team
        if pos not in PCOLS or tm_ not in opp_of: continue
        g = g[g.team == tm_].sort_values("week")
        if len(g) < 2 or g.week.max() != team_last.get(tm_): continue
        if pos == "QB" and g.attempts.mean() < 15: continue
        if pos != "QB" and (g.targets.mean() + g.carries.mean()) < 2.5: continue
        av, avl = avail(pid)
        if av in ("out", "doubt"): continue
        o = opp_of[tm_]; mu = mu_by.get(pid); edge = (mu or {}).get("edge") or 0
        zf = 1 + max(-0.12, min(0.12, edge / 400))  # strengths-vs-weaknesses tilt
        stats = {}
        for k, col in PCOLS[pos]:
            v = g[col].astype(float).values
            base = 0.6 * v.mean() + 0.4 * v[-3:].mean()
            if base < 0.05 and k in ("ryd", "car"): continue
            try: fac = max(0.82, min(1.18, 1 + 0.5 * (allow.loc[(o, pos), col] / lg_allow.loc[pos, col] - 1)))
            except Exception: fac = 1.0
            f2 = fac * (zf if k not in ("car", "tgt", "int") else 1 + (zf - 1) * 0.4)
            pj = base * max(0.75, min(1.25, f2)) * wx_mult(tm_, k) * inj_mult(tm_, o, pos, k)[0] * gs_mult(tm_, k)[0] * snap_mult(pid, k)[0]
            sd = max(v.std(ddof=1) if len(v) > 1 else 0, 0.3 * max(base, 0.01))
            stats[k] = [r(pj, 1), r(max(0, pj - 0.67 * sd), 0 if pj > 5 else 1), r(pj + 0.67 * sd, 0 if pj > 5 else 1)]
        # strengths & weaknesses
        P = pinfo.get(pid, {}); st = []; wk = []
        R = P.get("recv"); RU = P.get("rush"); Q = P.get("qb")
        if R and pos != "QB" and R["n"] >= 15:
            if (R["depth"].get("deep") or 0) >= 25: st.append(f"Deep threat: {int(R['depth']['deep'])}% of targets 20+ yards")
            if (R["depth"].get("short") or 0) >= 60: st.append(f"Short-area target: {int(R['depth']['short'])}% of targets under 10 yards")
            if (R.get("yac") or 0) >= 5.5: st.append(f"Yards after catch: {R['yac']} per catch")
            if (R.get("catch") or 0) >= 75: st.append(f"Sure hands: {int(R['catch'])}% catch rate")
            if (R.get("catch") or 100) < 58: wk.append(f"Low catch rate: {int(R['catch'])}%")
        if RU and pos in ("RB", "QB") and RU["n"] >= 20:
            z = max(RU["zone"], key=lambda k_: RU["zone"][k_] or 0)
            st.append(f"Runs mostly {({'inside':'inside','tackle':'off tackle','outside':'outside'})[z]} ({int(RU['zone'][z])}%)")
            if (RU.get("explosive") or 0) >= 14: st.append(f"Big-play runner: {int(RU['explosive'])}% of runs go 10+")
            if (RU.get("stuff") or 0) >= 22: wk.append(f"Gets stuffed on {int(RU['stuff'])}% of runs")
        if Q:
            dz = Q["depth"]
            if (dz.get("deep", {}).get("pct") or 0) >= 13: st.append(f"Throws deep {int(dz['deep']['pct'])}% of the time ({int(dz['deep'].get('cmp') or 0)}% complete)")
            if (dz.get("deep", {}).get("cmp") or 100) < 30: wk.append(f"Struggles deep: {int(dz['deep']['cmp'])}% complete on 20+ yd throws")
            if P["tot"]["int"] / max(P["gp"], 1) >= 1: wk.append(f"Turnover prone: {int(P['tot']['int'])} INTs")
            if P["tot"]["sk"] / max(P["gp"], 1) >= 3: wk.append(f"Sacked {P['tot']['sk'] / P['gp']:.1f} times a game")
        dw = [n[2:] for n in (mu or {}).get("notes", []) if n.startswith("+")]
        ds = [n[2:] for n in (mu or {}).get("notes", []) if n.startswith("−")]
        projections[pid] = {"opp": o, "home": home_of[tm_], "week": gweek.get(tm_), "inj": avl if av == "q" else None,
                            "wx": (wxe.get(tm_) or {}).get("notes", []),
                            "injn": sorted(set(n_ for k_ in ("tgt", "car") for n_ in inj_mult(tm_, o, pos, k_)[1])),
                            "role": sorted(set(n_ for k_ in ("rec", "ryd", "pyd") for n_ in snap_mult(pid, k_)[1] + gs_mult(tm_, k_)[1])), "edge": edge, "stats": stats,
                            "strengths": st[:4], "weaknesses": wk[:3], "oppWeak": dw[:4], "oppStrong": ds[:3],
                            "watch": watch.get(o, {}).get("run" if pos == "RB" else "rush" if pos == "QB" else "cov", [])}

# ---------------- track record: log picks before kickoff, grade them after ----------------
try:
    from zoneinfo import ZoneInfo; ET = ZoneInfo("America/New_York")
except Exception: ET = datetime.timezone(datetime.timedelta(hours=-5))
now_et = datetime.datetime.now(ET)
HIST = os.path.join(OUT, "history"); os.makedirs(HIST, exist_ok=True)
logp = os.path.join(HIST, f"picks_log_{SEASON}.json")
try: LOG = json.load(open(logp))
except Exception: LOG = {"props": {}, "totals": {}}
def kickoff(g_):
    try: return datetime.datetime.strptime(f"{g_['day']} {g_['time']}", "%Y-%m-%d %H:%M").replace(tzinfo=ET)
    except Exception: return None
game_of = {}
for g_ in sched:
    for t_ in (g_["away"], g_["home"]): game_of.setdefault(t_, g_)
started = lambda t_: (kickoff(game_of[t_]) or now_et) <= now_et if t_ in game_of else True
tier = lambda p_: "Lock" if p_ >= 78 else "Strong" if p_ >= 70 else "Lean"
# drop pending picks for games not started yet (they get re-logged fresh below)
for k_, e_ in list(LOG["props"].items()):
    if e_["status"] == "pending" and e_["team"] in game_of and e_["week"] == game_of[e_["team"]]["week"] and not started(e_["team"]): del LOG["props"][k_]
for p_ in props:
    if started(p_["team"]): continue
    k_ = f"{p_['week']}|{p_['id']}|{p_['stat']}"
    LOG["props"][k_] = {"id": p_["id"], "name": p_["name"], "pos": p_["pos"], "team": p_["team"], "opp": p_["opp"], "week": p_["week"],
                        "stat": p_["stat"], "label": p_["label"], "line": p_["line"], "prob": p_["prob"], "tier": tier(p_["prob"]), "status": "pending"}
for t_ in totals:
    if started(t_["home"]): continue
    LOG["totals"][f"{t_['week']}|{t_['away']}@{t_['home']}"] = {"away": t_["away"], "home": t_["home"], "week": t_["week"], "proj": t_["total"],
        "over": t_["over"], "under": t_["under"], "status": "pending"}
# grade
STATCOL = {"pyd": "passing_yards", "ptd": "passing_tds", "qbryd": "rushing_yards", "ryd": "rushing_yards", "car": "carries",
           "rec": "receptions", "recyd": "receiving_yards", "anytd": "anytd"}
pwk = pw.set_index(["player_id", "week"])
def team_done(team, week):
    g = games[(games.week == week) & ((games.home_team == team) | (games.away_team == team))]
    return len(g) and g.result.notna().all()
for e_ in LOG["props"].values():
    if e_["status"] != "pending" or e_["week"] > last_week: continue
    if (e_["id"], e_["week"]) in pwk.index:
        row = pwk.loc[(e_["id"], e_["week"])]
        if isinstance(row, pd.DataFrame): row = row.iloc[0]
        act = float(row[STATCOL[e_["stat"]]]); e_["actual"] = act; e_["status"] = "hit" if act >= e_["line"] else "miss"
    elif team_done(e_["team"], e_["week"]): e_["status"] = "void"
for e_ in LOG["totals"].values():
    if e_["status"] != "pending": continue
    g = games[(games.week == e_["week"]) & (games.home_team == e_["home"]) & (games.away_team == e_["away"])]
    if len(g) and pd.notna(g.iloc[0].result):
        act = float(g.iloc[0].home_score + g.iloc[0].away_score); e_["actual"] = act; e_["status"] = "done"
        e_["overHit"] = act > e_["over"]["line"]; e_["underHit"] = act < e_["under"]["line"]; e_["err"] = round(abs(act - e_["proj"]), 1)
json.dump(LOG, open(logp, "w"), separators=(",", ":"))
graded = [e_ for e_ in LOG["props"].values() if e_["status"] in ("hit", "miss")]
def rate(L):
    h_ = sum(1 for e_ in L if e_["status"] == "hit"); return {"n": len(L), "hit": h_, "pct": round(100 * h_ / len(L)) if L else None}
tdone = [e_ for e_ in LOG["totals"].values() if e_["status"] == "done"]
record = {"overall": rate(graded), "tiers": {t_: rate([e_ for e_ in graded if e_["tier"] == t_]) for t_ in ("Lock", "Strong", "Lean")},
          "stats": {lab_: rate([e_ for e_ in graded if e_["label"] == lab_]) for lab_ in sorted(set(e_["label"] for e_ in graded))},
          "weeks": {str(w_): rate([e_ for e_ in graded if e_["week"] == w_]) for w_ in sorted(set(e_["week"] for e_ in graded))},
          "totals": {"n": len(tdone), "overHit": sum(e_["overHit"] for e_ in tdone), "underHit": sum(e_["underHit"] for e_ in tdone),
                     "avgErr": round(float(np.mean([e_["err"] for e_ in tdone])), 1) if tdone else None},
          "recent": sorted(graded, key=lambda e_: (-e_["week"], -e_["prob"]))[:40],
          "pending": sum(1 for e_ in LOG["props"].values() if e_["status"] == "pending")}

injury_map = {}
for p in players:
    a_, l_ = avail(p["id"])
    if a_ != "ok" and p["team"] in opp_of: injury_map[p["id"]] = {"s": a_, "l": l_, "pr": (inj.get(p["id"]) or {}).get("practice")}

out = {"season": SEASON, "lastWeek": last_week, "nextWeek": next_week,
       "updated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
       "keys": KEYS, "players": players, "teams": teams, "matchups": matchups, "schedule": sched, "props": props, "proj": projections, "totals": totals, "inj": injury_map, "record": record, "style": style, "areaDef": area_def,
       "lg": {c: {k: r(v, 3) for k, v in d.items()} for c, d in lg.items()}}
js = json.dumps(out, separators=(",", ":"), allow_nan=False, default=str)
with open(os.path.join(OUT, "data.json"), "w") as f: f.write(js)
print(f"players={len(players)} teams={len(teams)} matchups={len(matchups)} lastWeek={last_week} nextWeek={next_week} bytes={len(js)}")

# embed data into index.html (if present) so the page needs no separate fetch
import re
ip = os.path.join(OUT, "index.html")
if os.path.exists(ip):
    html = open(ip, encoding="utf-8").read()
    safe = js.replace("</", "<\\/")
    html, n = re.subn(r'(<script id="gl-data" type="application/json">)(.*?)(</script>)', lambda m: m.group(1) + safe + m.group(3), html, count=1, flags=re.S)
    open(ip, "w", encoding="utf-8").write(html)
    print("embedded data into index.html" if n else "WARNING: gl-data tag not found in index.html")
