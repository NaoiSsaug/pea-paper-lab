from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

# ==============================================================================
# BACKTEST HISTORIQUE 10 ANS PEA (2016-2026) — V2.0 CŒUR-SATELLITE TRYHARD SAFE
#   Architecture anti-overtrading & anti-vente panique :
#     1. Poche Cœur ETF (~65-70 % cible : MSCI World, S&P 500, Nasdaq-100, Europe)
#        -> ZÉRO stop-loss MM200 : on ne vend jamais un ETF indiciel au fond d'un krach.
#        -> Renforts Vautour sur replis S2 / RSI <= 38 / sous MM200.
#        -> Rééquilibrage uniquement si dépassement plafond + 5 pts (cooldown 40j).
#     2. Poche Satellite Actions & ETF Satellites (~25-30 % max)
#        -> Bouclier MM200 confirmé (< -4 % pendant >= 5 séances, ou < -8 %).
#        -> Prise de profit disciplinée : RSI >= 76 & latent >= +15 % (cooldown 25j).
#        -> Cooldown 15 séances entre deux achats sur un même titre.
#     3. Bouclier Cash tactique : ~5 % réservé en calme, débloqué en mode Vautour.
#   Frais réels Crédit Agricole Bourse Intégral + TTF historique (0,2 / 0,3 / 0,4 %).
# ==============================================================================
VERSION = "BACKTEST-10Y-V2.0 (Cœur-Satellite)"
PARIS = ZoneInfo("Europe/Paris")

DATA_DIR = "data"
BACKTEST_FILE = os.path.join(DATA_DIR, "backtest_10y.json")

START_DOWNLOAD = "2014-10-01"       # Warmup MM200 avant le 04/01/2016
START_BACKTEST = "2016-01-04"
CAPITAL_INITIAL = 150000.0
VIX_SEUIL_SAFE = 22.0

# Poche Cœur ETF (plafond cumulé 72 %) vs Satellite (plafond cumulé 30 %)
PLAFOND_POCHE_COEUR_PCT = 72.0
PLAFOND_POCHE_SAT_PCT = 30.0
RESERVE_CASH_CALME_PCT = 5.0        # 5 % gardés en munitions Vautour quand VIX < 22

# Plafonds individuels & tranches (optimisés anti-overtrading)
ETF_COEUR_CFG = {
    "CW8.PA":   (5000.0, 35.0),     # Cœur MSCI World (proxy WPEA.PA)
    "PE500.PA": (4500.0, 20.0),     # Cœur S&P 500 (proxy ESE.PA)
    "PUST.PA":  (3500.0, 15.0),     # Cœur Nasdaq-100
    "ETZ.PA":   (3000.0,  8.0),     # Cœur Europe Stoxx 600
    "C40.PA":   (2500.0,  7.0),     # Cœur CAC 40
}
ETF_SAT = {"PAEEM.PA", "PTPXE.PA", "RS2K.PA"}
ETF_COEUR = set(ETF_COEUR_CFG.keys())
ETF_ALL = ETF_COEUR | ETF_SAT
ACTIONS_VOL = {"STLAP.PA", "STMPA.PA", "NEX.PA"}

BUDGET_ETF_SAT = 2500.0
PLAFOND_ETF_SAT = 6.0
BUDGET_ACTION = 3000.0
PLAFOND_ACTION = 8.0
BUDGET_ACTION_VOL = 1500.0
PLAFOND_ACTION_VOL = 4.0

# Garde-fous anti-overtrading (en séances de bourse)
COOLDOWN_ACHAT_ETF = 10
COOLDOWN_ACHAT_SAT = 15
COOLDOWN_ALLEG_ETF = 40
COOLDOWN_ALLEG_SAT = 25
MAX_ORDRES_ACHAT = 5

BENCH_WORLD = "CW8.PA"
BENCH_CAC = "C40.PA"

ACTIONS_TTF_FR = {
    "AI.PA", "MC.PA", "OR.PA", "RMS.PA", "SAN.PA", "TTE.PA", "DG.PA", "HO.PA",
    "BNP.PA", "ACA.PA", "CS.PA", "ENGI.PA", "SGO.PA", "BN.PA", "CAP.PA",
    "ORA.PA", "CA.PA", "SCR.PA", "ML.PA", "AC.PA", "NEX.PA", "SPIE.PA",
    "BVI.PA", "SW.PA", "VIE.PA", "FDJU.PA",
}

NOMS = {
    "CW8.PA": "Amundi MSCI World", "PE500.PA": "Amundi S&P 500",
    "PUST.PA": "Amundi Nasdaq-100", "C40.PA": "Amundi CAC 40",
    "ETZ.PA": "BNP Stoxx 600", "PAEEM.PA": "Amundi Emergents",
    "PTPXE.PA": "Amundi Topix JP", "RS2K.PA": "Amundi Russell 2000",
    "AI.PA": "Air Liquide", "AIR.PA": "Airbus", "MC.PA": "LVMH",
    "OR.PA": "L'Oréal", "RMS.PA": "Hermès", "SAN.PA": "Sanofi",
    "TTE.PA": "TotalEnergies", "DG.PA": "Vinci", "HO.PA": "Thales",
    "BNP.PA": "BNP Paribas", "ACA.PA": "Crédit Agricole", "CS.PA": "AXA",
    "ENGI.PA": "Engie", "SGO.PA": "Saint-Gobain", "BN.PA": "Danone",
    "CAP.PA": "Capgemini", "STMPA.PA": "STMicroelectronics",
    "STLAP.PA": "Stellantis", "ORA.PA": "Orange", "CA.PA": "Carrefour",
    "SCR.PA": "SCOR", "ML.PA": "Michelin", "AC.PA": "Accor",
    "NEX.PA": "Nexans", "SPIE.PA": "Spie", "BVI.PA": "Bureau Veritas",
    "SW.PA": "Sodexo", "VIE.PA": "Veolia", "FDJU.PA": "FDJ United",
}

UNIVERS_BT = [
    "CW8.PA", "PE500.PA", "PUST.PA", "ETZ.PA", "C40.PA", "PAEEM.PA", "PTPXE.PA",
    "AI.PA", "AIR.PA", "MC.PA", "OR.PA", "RMS.PA", "SAN.PA", "TTE.PA",
    "DG.PA", "HO.PA", "BNP.PA", "ACA.PA", "CS.PA", "ENGI.PA", "SGO.PA",
    "BN.PA", "CAP.PA", "STMPA.PA", "STLAP.PA", "ORA.PA", "CA.PA",
    "SCR.PA", "ML.PA", "AC.PA", "NEX.PA", "SPIE.PA", "BVI.PA", "SW.PA",
    "VIE.PA", "FDJU.PA",
]


def frais_ca(montant: float) -> float:
    if montant <= 0:
        return 0.0
    taux = 0.0048 if montant <= 500.0 else (0.0018 if montant <= 1000.0 else 0.0012)
    return round(min(montant * taux, montant * 0.005), 2)


def ttf_histo(ticker: str, sens: str, montant: float, d: date) -> float:
    if sens != "ACHAT" or ticker not in ACTIONS_TTF_FR or montant <= 0:
        return 0.0
    if d >= date(2025, 4, 1):
        taux = 0.004
    elif d >= date(2017, 1, 1):
        taux = 0.003
    else:
        taux = 0.002
    return round(montant * taux, 2)


def profil_actif(tk: str) -> tuple[float, float]:
    if tk in ETF_COEUR_CFG:
        return ETF_COEUR_CFG[tk]
    if tk in ETF_SAT:
        return BUDGET_ETF_SAT, PLAFOND_ETF_SAT
    if tk in ACTIONS_VOL:
        return BUDGET_ACTION_VOL, PLAFOND_ACTION_VOL
    return BUDGET_ACTION, PLAFOND_ACTION


def telecharger_serie_10y(ticker: str) -> pd.DataFrame | None:
    for essai in (1, 2):
        try:
            df = yf.Ticker(ticker).history(start=START_DOWNLOAD, interval="1d", auto_adjust=True)
            if df is not None and not df.empty and "Close" in df.columns:
                df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
                df = df[df["Close"] > 0]
                if df.index.tz is not None:
                    df.index = df.index.tz_localize(None)
                df.index = df.index.normalize()
                df = df[~df.index.duplicated(keep="last")]
                if len(df) >= 250:
                    return df
        except Exception as e:
            print(f"⚠ [BT Yahoo {ticker} essai {essai}/2] {e}")
        if essai == 1:
            time.sleep(1.0)
    return None


def precalculer_indicateurs_vect(df: pd.DataFrame) -> pd.DataFrame:
    """Précalcule de manière strictement causale tous les indicateurs techniques sur la série."""
    out = pd.DataFrame(index=df.index)
    c = df["Close"].astype(float)
    o = df["Open"].astype(float)
    h = df["High"].astype(float)
    l = df["Low"].astype(float)

    out["Open"] = o
    out["High"] = h
    out["Low"] = l
    out["Close"] = c

    mm20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    out["BB_Low"] = mm20 - 2.0 * std20
    out["MM200"] = c.rolling(200).mean()
    out["Ecart_MM200"] = (c / out["MM200"] - 1.0) * 100.0

    sous = (c < out["MM200"]).fillna(False).to_numpy()
    streaks = np.zeros(len(sous), dtype=np.int32)
    run = 0
    for i, val in enumerate(sous):
        run = run + 1 if val else 0
        streaks[i] = run
    out["Jours_Sous_MM200"] = streaks

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    out["RSI"] = (100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))).fillna(50.0)

    h60 = h.rolling(60).max()
    l60 = l.rolling(60).min()
    out["Fibo618"] = h60 - 0.618 * (h60 - l60)

    iso = df.index.isocalendar()
    wk_key = iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)
    wk_agg = pd.DataFrame({"High": h, "Low": l, "Close": c, "wk": wk_key}).groupby("wk", sort=False).agg(
        H=("High", "max"), L=("Low", "min"), C=("Close", "last")
    )
    wk_prev = wk_agg.shift(1)
    piv = (wk_prev["H"] + wk_prev["L"] + wk_prev["C"]) / 3.0
    s1 = 2.0 * piv - wk_prev["H"]
    r1 = 2.0 * piv - wk_prev["L"]
    s2 = piv - (wk_prev["H"] - wk_prev["L"])

    out["Pivot"] = wk_key.map(piv)
    out["S1"] = wk_key.map(s1)
    out["S2"] = wk_key.map(s2)
    out["R1"] = wk_key.map(r1)
    return out


def calculer_metriques_fenetre(
    df_eq: pd.DataFrame,
    trades_all: list[dict],
    start_iso: str,
    end_iso: str,
    label: str,
    max_points: int = 260,
) -> dict | None:
    sub = df_eq[(df_eq["date"] >= start_iso) & (df_eq["date"] <= end_iso)].copy()
    if len(sub) < 10:
        return None

    b0 = float(sub["bot_eur"].iloc[0])
    w0 = float(sub["world_eur"].iloc[0])
    c0 = float(sub["cac_eur"].iloc[0])
    if b0 <= 0 or w0 <= 0 or c0 <= 0:
        return None

    sub["bot_base"] = sub["bot_eur"] / b0 * CAPITAL_INITIAL
    sub["world_base"] = sub["world_eur"] / w0 * CAPITAL_INITIAL
    sub["cac_base"] = sub["cac_eur"] / c0 * CAPITAL_INITIAL

    def _stats(col: str) -> dict:
        s = sub[col].astype(float).to_numpy()
        ret_tot = (s[-1] / s[0] - 1.0) * 100.0
        n_days = max(1, len(s) - 1)
        years = max(1.0 / 252.0, n_days / 252.0)
        cagr = ((s[-1] / s[0]) ** (1.0 / years) - 1.0) * 100.0 if years >= 0.5 else ret_tot
        daily_r = np.diff(s) / s[:-1]
        vol = float(np.std(daily_r) * math.sqrt(252.0) * 100.0) if len(daily_r) > 2 else 0.0
        peaks = np.maximum.accumulate(s)
        dd_arr = (s / peaks - 1.0) * 100.0
        max_dd = float(np.min(dd_arr))
        sharpe = ((float(np.mean(daily_r)) * 252.0 - 0.02) / (vol / 100.0)) if vol > 1e-6 else 0.0
        calmar = (cagr / abs(max_dd)) if abs(max_dd) > 0.5 else 0.0
        return {
            "final_eur": round(float(s[-1]), 2),
            "return_pct": round(float(ret_tot), 2),
            "cagr_pct": round(float(cagr), 2),
            "max_dd_pct": round(float(max_dd), 2),
            "vol_pct": round(float(vol), 2),
            "sharpe": round(float(sharpe), 2),
            "calmar": round(float(calmar), 2),
            "_dd": dd_arr,
        }

    st_bot = _stats("bot_base")
    st_world = _stats("world_base")
    st_cac = _stats("cac_base")

    sub["dd_bot"] = st_bot.pop("_dd")
    sub["dd_world"] = st_world.pop("_dd")
    sub["dd_cac"] = st_cac.pop("_dd")

    t_sub = [t for t in trades_all if start_iso <= t["date"] <= end_iso]
    closed = [t for t in t_sub if t["sens"] == "VENTE" and t.get("pnl_eur") is not None]
    wins = sum(1 for t in closed if t["pnl_eur"] > 0)
    win_rate = round(wins / len(closed) * 100.0, 1) if closed else None
    fees_sum = round(sum(float(t.get("frais", 0.0)) + float(t.get("ttf", 0.0)) for t in t_sub), 2)
    avg_cash = round(float(sub["cash_pct"].mean()), 1)
    avg_coeur = round(float(sub["coeur_pct"].mean()), 1)

    step = max(1, len(sub) // max_points)
    idx_keep = list(range(0, len(sub), step))
    if idx_keep[-1] != len(sub) - 1:
        idx_keep.append(len(sub) - 1)
    sub_ds = sub.iloc[idx_keep]

    series = [
        {
            "date": row["date"],
            "bot_eur": round(float(row["bot_base"]), 0),
            "world_eur": round(float(row["world_base"]), 0),
            "cac_eur": round(float(row["cac_base"]), 0),
            "dd_bot": round(float(row["dd_bot"]), 2),
            "dd_world": round(float(row["dd_world"]), 2),
            "dd_cac": round(float(row["dd_cac"]), 2),
            "cash_pct": round(float(row["cash_pct"]), 1),
            "vix": round(float(row["vix"]), 1) if np.isfinite(row["vix"]) else None,
        }
        for _, row in sub_ds.iterrows()
    ]

    notable = sorted(closed, key=lambda x: abs(float(x.get("pnl_eur", 0.0))), reverse=True)[:12]
    if len(notable) < 8:
        notable = list(reversed(t_sub[-15:]))

    return {
        "label": label,
        "start_date": str(sub["date"].iloc[0]),
        "end_date": str(sub["date"].iloc[-1]),
        "nb_sessions": int(len(sub)),
        "bot": {
            **st_bot,
            "avg_cash_pct": avg_cash,
            "avg_coeur_pct": avg_coeur,
            "nb_trades": len(t_sub),
            "win_rate_pct": win_rate,
            "total_costs_eur": fees_sum,
        },
        "world": st_world,
        "cac": st_cac,
        "series": series,
        "notable_trades": notable[:15],
    }


def executer_backtest_10y() -> int:
    now = datetime.now(PARIS)
    print(f"📊 Backtest Historique 10 ans PEA ({VERSION}) — {now:%d/%m/%Y %H:%M} (Paris)")

    df_vix = telecharger_serie_10y("^VIX")
    vix_map = df_vix["Close"].to_dict() if df_vix is not None else {}

    data_ind: dict[str, pd.DataFrame] = {}
    for tk in UNIVERS_BT:
        df = telecharger_serie_10y(tk)
        if df is not None:
            data_ind[tk] = precalculer_indicateurs_vect(df)
        time.sleep(0.10)

    if BENCH_WORLD not in data_ind or BENCH_CAC not in data_ind:
        print("❌ Benchmarks historiques indisponibles.")
        return 1

    cal_dates = [d for d in data_ind[BENCH_WORLD].index if d >= pd.Timestamp(START_BACKTEST)]
    if len(cal_dates) < 100:
        print("❌ Calendrier historique insuffisant.")
        return 1

    fast_data: dict[str, dict[pd.Timestamp, tuple]] = {}
    for tk, dfi in data_ind.items():
        cols = ["Open", "High", "Low", "Close", "MM200", "Ecart_MM200", "Jours_Sous_MM200", "RSI", "BB_Low", "Fibo618", "Pivot", "S1", "S2", "R1"]
        fast_data[tk] = {ts: row for ts, row in zip(dfi.index, dfi[cols].itertuples(index=False, name=None))}

    cash = CAPITAL_INITIAL
    positions: dict[str, dict] = {}
    pending_orders: list[dict] = []
    trades: list[dict] = []
    eq_rows: list[dict] = []

    # Mémoire anti-overtrading (index de séance du dernier achat / allègement par ticker)
    last_buy_idx: dict[str, int] = {}
    last_trim_idx: dict[str, int] = {}

    last_prices: dict[str, float] = {}
    last_vix = 18.0
    world0 = fast_data[BENCH_WORLD][cal_dates[0]][3]
    cac0 = fast_data[BENCH_CAC].get(cal_dates[0], (0, 0, 0, None))[3]
    if not cac0:
        cac0 = float(data_ind[BENCH_CAC]["Close"].iloc[0])

    for day_idx, ts in enumerate(cal_dates):
        d_cur = ts.date()
        d_iso = d_cur.isoformat()
        if ts in vix_map and np.isfinite(vix_map[ts]):
            last_vix = float(vix_map[ts])
        mode_safe_s2 = last_vix >= VIX_SEUIL_SAFE

        # 1. Exécution des ordres limites posés la veille sur la bougie OHLC d'aujourd'hui
        for o in pending_orders:
            if o["exp"] < d_cur:
                continue
            tk = o["ticker"]
            row = fast_data.get(tk, {}).get(ts)
            if row is None:
                continue
            op, hi, lo, cl = row[0], row[1], row[2], row[3]
            lim = o["prix_limite"]
            qte = o["qte"]
            fill = None

            if o["sens"] == "ACHAT":
                if op <= lim:
                    fill = op
                elif lo <= lim:
                    fill = lim
            else:
                if op >= lim:
                    fill = op
                elif hi >= lim:
                    fill = lim

            if fill is None:
                continue

            if o["sens"] == "ACHAT":
                brut = qte * fill
                fee = frais_ca(brut)
                ttf = ttf_histo(tk, "ACHAT", brut, d_cur)
                tot = brut + fee + ttf
                while qte > 0 and tot > cash + 1e-6:
                    qte -= 1
                    brut = qte * fill
                    fee = frais_ca(brut)
                    ttf = ttf_histo(tk, "ACHAT", brut, d_cur)
                    tot = brut + fee + ttf
                if qte <= 0:
                    continue
                cash -= tot
                pos = positions.get(tk)
                if pos:
                    nq = pos["qte"] + qte
                    npru = (pos["qte"] * pos["pru"] + tot) / nq
                    positions[tk] = {"qte": nq, "pru": npru}
                else:
                    positions[tk] = {"qte": qte, "pru": tot / qte}
                last_buy_idx[tk] = day_idx
                trades.append({
                    "date": d_iso, "sens": "ACHAT", "ticker": tk, "nom": NOMS.get(tk, tk),
                    "qte": qte, "prix": round(fill, 3), "frais": fee, "ttf": ttf,
                    "pnl_eur": None, "motif": o["motif"],
                })
            else:
                pos = positions.get(tk)
                if not pos or pos["qte"] <= 0:
                    continue
                qte = min(qte, pos["qte"])
                brut = qte * fill
                fee = frais_ca(brut)
                net = brut - fee
                pnl = round(net - qte * pos["pru"], 2)
                cash += net
                pos["qte"] -= qte
                if pos["qte"] <= 0:
                    positions.pop(tk, None)
                else:
                    last_trim_idx[tk] = day_idx
                trades.append({
                    "date": d_iso, "sens": "VENTE", "ticker": tk, "nom": NOMS.get(tk, tk),
                    "qte": qte, "prix": round(fill, 3), "frais": fee, "ttf": 0.0,
                    "pnl_eur": pnl, "motif": o["motif"],
                })

        for tk in fast_data:
            row = fast_data[tk].get(ts)
            if row is not None:
                last_prices[tk] = row[3]

        # 2. Valorisation fin de séance
        valo_coeur = sum(p["qte"] * last_prices.get(tk, p["pru"]) for tk, p in positions.items() if tk in ETF_COEUR)
        valo_sat = sum(p["qte"] * last_prices.get(tk, p["pru"]) for tk, p in positions.items() if tk not in ETF_COEUR)
        total_pea = cash + valo_coeur + valo_sat
        world_px = last_prices.get(BENCH_WORLD, world0)
        cac_px = last_prices.get(BENCH_CAC, cac0)

        eq_rows.append({
            "date": d_iso,
            "bot_eur": total_pea,
            "world_eur": CAPITAL_INITIAL * (world_px / world0),
            "cac_eur": CAPITAL_INITIAL * (cac_px / cac0),
            "cash_pct": (cash / total_pea * 100.0) if total_pea > 0 else 100.0,
            "coeur_pct": (valo_coeur / total_pea * 100.0) if total_pea > 0 else 0.0,
            "vix": last_vix,
        })

        # 3. Génération des ordres limites pour t+1 (Stratégie Cœur-Satellite V2)
        next_orders: list[dict] = []
        exp_d = d_cur + timedelta(days=7)

        # --- A. VENTES / ALLÈGEMENTS ---
        for tk, pos in list(positions.items()):
            row = fast_data.get(tk, {}).get(ts)
            if row is None:
                continue
            _, _, _, cl, mm200, ecart_mm, j_sous, rsi, _, _, piv, s1, s2, r1 = row
            if not np.isfinite(mm200) or not np.isfinite(s1):
                continue
            qte = pos["qte"]
            pru = pos["pru"]
            valo = qte * cl
            poids = (valo / total_pea * 100.0) if total_pea > 0 else 0.0
            lat_pct = ((cl / pru - 1.0) * 100.0) if pru > 0 else 0.0
            _, plaf = profil_actif(tk)

            # 1) ETF CŒUR : ZÉRO stop MM200 ! Uniquement rééquilibrage si surpondération forte (+5 pts) + RSI >= 68
            if tk in ETF_COEUR:
                if (
                    poids > plaf + 5.0
                    and rsi >= 68.0
                    and (day_idx - last_trim_idx.get(tk, -999)) >= COOLDOWN_ALLEG_ETF
                ):
                    q_all = max(1, int(round(qte * 0.15)))
                    px_v = round(max(cl, r1 if np.isfinite(r1) else cl), 3 if cl < 10 else 2)
                    next_orders.append({
                        "sens": "VENTE", "ticker": tk, "qte": q_all, "prix_limite": px_v,
                        "exp": exp_d, "motif": f"Rééquilibrage ETF Cœur ({poids:.1f}% > {plaf:.0f}%)",
                    })
                continue

            # 2) SATELLITE (Actions & ETF Satellites) : Bouclier MM200 confirmé (anti-whipsaw)
            if (ecart_mm < -4.0 and j_sous >= 5) or (ecart_mm <= -8.0 and j_sous >= 2):
                if ecart_mm <= -8.0:
                    px_v = round(cl * 0.998, 3 if cl < 10 else 2)
                    mot = f"Bouclier MM200 ({ecart_mm:+.1f}%)"
                else:
                    pals = [lv for lv in (s1, piv, r1) if np.isfinite(lv) and lv > cl * 1.003]
                    px_v = round(pals[0] if pals else cl * 1.008, 3 if cl < 10 else 2)
                    mot = f"Arbitrage MM200 ({ecart_mm:+.1f}%, {j_sous}j)"
                next_orders.append({
                    "sens": "VENTE", "ticker": tk, "qte": qte, "prix_limite": px_v,
                    "exp": exp_d, "motif": mot,
                })
                continue

            # 3) Prise de profit disciplinée sur Satellite (laisse courir les gagnants : >= +15 % & RSI >= 76)
            if (day_idx - last_trim_idx.get(tk, -999)) >= COOLDOWN_ALLEG_SAT:
                surpond = poids > plaf + 3.0
                if (rsi >= 76.0 and lat_pct >= 15.0) or (surpond and np.isfinite(r1) and cl >= r1 * 0.99):
                    q_all = max(1, int(round(qte * 0.25)))
                    px_v = round(max(cl, r1 if np.isfinite(r1) else cl), 3 if cl < 10 else 2)
                    mot = f"Allègement surpond. ({poids:.1f}%)" if surpond else f"Prise profit RSI {rsi:.0f} ({lat_pct:+.0f}%)"
                    next_orders.append({
                        "sens": "VENTE", "ticker": tk, "qte": q_all, "prix_limite": px_v,
                        "exp": exp_d, "motif": mot,
                    })

        # --- B. ACHATS CŒUR-SATELLITE ---
        cands = []
        poids_coeur = (valo_coeur / total_pea * 100.0) if total_pea > 0 else 0.0
        poids_sat = (valo_sat / total_pea * 100.0) if total_pea > 0 else 0.0
        cash_pct_now = (cash / total_pea * 100.0) if total_pea > 0 else 100.0

        for tk in UNIVERS_BT:
            row = fast_data.get(tk, {}).get(ts)
            if row is None:
                continue
            _, _, _, cl, mm200, ecart_mm, _, rsi, bb_lo, f618, _, s1, s2, _ = row
            if not (np.isfinite(mm200) and np.isfinite(s1) and np.isfinite(s2)):
                continue

            bud, plaf = profil_actif(tk)
            pos = positions.get(tk)
            valo_act = (pos["qte"] * cl) if pos else 0.0
            poids_act = (valo_act / total_pea * 100.0) if total_pea > 0 else 0.0
            if poids_act >= plaf - 0.5:
                continue

            if tk in ETF_COEUR:
                if poids_coeur >= PLAFOND_POCHE_COEUR_PCT:
                    continue
                if (day_idx - last_buy_idx.get(tk, -999)) < COOLDOWN_ACHAT_ETF:
                    continue

                # Mode Vautour sur ETF Cœur (renfort sur krach / sous MM200 / RSI bas)
                vautour_etf = (rsi <= 38.0) or (ecart_mm < 0 and rsi <= 45.0) or (mode_safe_s2 and cl <= s2 * 1.015)
                # Construction / déploiement régulier du Cœur si sous-investi
                besoin_coeur = (poids_coeur < 62.0 and cash_pct_now > 12.0 and rsi < 66.0)
                appui_s1 = (ecart_mm > 0 and s1 * 0.985 <= cl <= s1 * 1.012 and rsi < 62.0)

                if not (vautour_etf or besoin_coeur or appui_s1):
                    continue

                if vautour_etf:
                    niv = "S2" if (s2 < cl * 0.995) else "S1"
                    piv_b = s2 if niv == "S2" else s1
                    # Bonus +40 % sur la tranche en mode Vautour !
                    bud_eff_cand = bud * 1.40
                    mot = f"Vautour ETF Cœur ({niv}, RSI {rsi:.0f})"
                    prio = 0
                elif besoin_coeur:
                    niv = "S2" if mode_safe_s2 else "S1"
                    piv_b = s2 if niv == "S2" else s1
                    bud_eff_cand = bud * (1.5 if cash_pct_now > 40.0 else 1.0)
                    mot = f"Construction Cœur ETF ({niv})"
                    prio = 1
                else:
                    niv = "S2" if mode_safe_s2 else "S1"
                    piv_b = s2 if niv == "S2" else s1
                    bud_eff_cand = bud
                    mot = f"Renfort Cœur ETF ({niv})"
                    prio = 2

                marge = 0.004 if piv_b < 10.0 else 0.01
                px_l = round(min(cl, piv_b + marge), 3 if piv_b < 10 else 2)
                if px_l <= 0:
                    continue
                cands.append((prio, 0, rsi, tk, px_l, bud_eff_cand, plaf, valo_act, mot, vautour_etf))
            else:
                # Poche Satellite : strictement > MM200 + cooldown anti-overtrading
                if poids_sat >= PLAFOND_POCHE_SAT_PCT or ecart_mm <= 0:
                    continue
                if (day_idx - last_buy_idx.get(tk, -999)) < COOLDOWN_ACHAT_SAT:
                    continue

                sniper = bool(np.isfinite(f618) and np.isfinite(bb_lo) and f618 > 0 and cl <= bb_lo * 1.005 and abs(cl - f618) / cl < 0.03 and rsi < 40.0)
                appui_s2 = (s2 * 0.985 <= cl <= s2 * 1.015) and rsi < 55.0
                appui_s1 = (not mode_safe_s2) and (s1 * 0.985 <= cl <= s1 * 1.010) and rsi < 58.0

                if not (sniper or appui_s2 or appui_s1):
                    continue

                niv = "S2" if (mode_safe_s2 or appui_s2) else "S1"
                piv_b = s2 if niv == "S2" else s1
                marge = 0.004 if piv_b < 10.0 else 0.01
                px_l = round(min(cl, piv_b + marge), 3 if piv_b < 10 else 2)
                if px_l <= 0:
                    continue

                mot = f"Sniper Satellite ({niv})" if sniper else f"Appui Satellite {niv} (RSI {rsi:.0f})"
                prio = 0 if sniper else 3
                cands.append((prio, 1, rsi, tk, px_l, bud, plaf, valo_act, mot, sniper))

        cands.sort(key=lambda x: (x[0], x[1], x[2]))
        reserve_calme = (RESERVE_CASH_CALME_PCT / 100.0) * total_pea if not mode_safe_s2 else 0.0
        cash_lib = cash
        nb_a = 0
        for _, _, _, tk, px_l, bud, plaf, valo_act, mot, is_vautour in cands:
            if nb_a >= MAX_ORDRES_ACHAT:
                break
            plancher_cash = 0.0 if is_vautour else reserve_calme
            dispo_pour_ordre = max(0.0, cash_lib - plancher_cash) * 0.99
            marge_p = max(0.0, (plaf / 100.0) * total_pea - valo_act)
            bud_e = min(bud, dispo_pour_ordre, marge_p)
            q = int(bud_e // px_l)
            if q < 1:
                continue
            cash_lib -= q * px_l * 1.006
            nb_a += 1
            next_orders.append({"sens": "ACHAT", "ticker": tk, "qte": q, "prix_limite": px_l, "exp": exp_d, "motif": mot})

        pending_orders = next_orders

    df_eq = pd.DataFrame(eq_rows)
    last_iso = str(df_eq["date"].iloc[-1])

    windows = {}
    for key, s_i, e_i, lbl in (
        ("10y", str(df_eq["date"].iloc[0]), last_iso, "10 ans complets (2016–2026)"),
        ("covid", "2020-01-02", "2020-12-31", "Krach éclair COVID (2020)"),
        ("bear2022", "2022-01-03", "2022-12-30", "Bear Market Taux & Inflation (2022)"),
        ("recent", "2025-01-02", last_iso, "Période récente (2025–2026)"),
    ):
        w_res = calculer_metriques_fenetre(df_eq, trades, s_i, e_i, lbl)
        if w_res is not None:
            windows[key] = w_res

    output = {
        "version": VERSION,
        "generated_at": now.isoformat(timespec="seconds"),
        "capital_initial": CAPITAL_INITIAL,
        "nb_actifs_charges": len(data_ind),
        "benchmarks": {"world": BENCH_WORLD, "cac": BENCH_CAC},
        "methodologie": {
            "architecture": "Cœur-Satellite Tryhard Safe V2 : ~65-70 % ETF Cœur conservés sans stop MM200 (renforts Vautour sur krachs/S2) + ~25-30 % Satellite Actions avec Bouclier MM200 confirmé (-4 % / 5j) et cooldowns anti-overtrading.",
            "frais_courtage": "Crédit Agricole Bourse Intégral PEA (0,48 % <= 500 €, 0,18 % 500–1 000 €, 0,12 % > 1 000 €, plafond légal 0,50 %)",
            "ttf_france": "0,2 % (2016), 0,3 % (2017–mars 2025), 0,4 % (depuis avril 2025) sur achats d'actions siège France uniquement (0 % ETF & ventes)",
            "dividendes": "Séries ajustées dividendes réinvestis (auto_adjust=True) appliquées à l'identique au Bot, au MSCI World et au CAC 40",
            "limites": [
                "Moteur technique + VIX + gestion Cœur-Satellite uniquement : les bilans fondamentaux 4 exercices (A/B/C/D) et les news historiques ne sont pas disponibles point-in-time sur 10 ans.",
                "Proxys ETF utilisés pour disposer de 10 ans complets : CW8.PA (MSCI World) et PE500.PA (S&P 500) au lieu de WPEA.PA (2024) et ESE.PA.",
                "Biais du survivant sur actions individuelles : l'univers reflète les valeurs PEA suivies en 2026 ; les sociétés sorties du CAC 40 entre 2016 et 2026 ne figurent pas dans la liste.",
                "Exécution réaliste sur bougie t+1 (Open si gap favorable, sinon limite si touchée), sans modélisation de carnet d'ordres illiquide."
            ],
        },
        "windows": windows,
    }

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(BACKTEST_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    w10 = windows.get("10y")
    if w10:
        print(
            f"✅ Backtest 10 ans V2 terminé ({w10['start_date']} -> {w10['end_date']}) : "
            f"Bot {w10['bot']['return_pct']:+.1f}% (DD {w10['bot']['max_dd_pct']:.1f}%, {w10['bot']['nb_trades']} trades, frais {w10['bot']['total_costs_eur']:.0f} €) | "
            f"World {w10['world']['return_pct']:+.1f}% (DD {w10['world']['max_dd_pct']:.1f}%) | "
            f"CAC {w10['cac']['return_pct']:+.1f}% (DD {w10['cac']['max_dd_pct']:.1f}%)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(executer_backtest_10y())
