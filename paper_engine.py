from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

# ==============================================================================
# 1. PEA PAPER LAB — MOTEUR LIVE 2027 (CŒUR-SATELLITE TRYHARD SAFE V2.0)
#    Capital fictif : 150 000 € · 0 secret requis · Données publiques Yahoo Finance
#    Aligné 100 % sur backtest_10y.py V2.0 :
#      - Poche Cœur ETF (~65-70 % : WPEA, ESE, PUST, ETZ, C40) -> ZÉRO stop MM200,
#        renforts Vautour sur replis S2 / RSI <= 38 / sous MM200, rééquilibrage rare
#      - Poche Satellite Actions & ETF Satellites (~25-30 % max) -> Bouclier MM200
#        confirmé (-4 % / 5j ou -8 %), filtre fondamental (D exclu, C demi-tranche),
#        tri Sniper > Pareto > Fusée > RSI, cooldowns anti-overtrading
#      - Frais réels Crédit Agricole Bourse Intégral + TTF 0,4 % (actions FR achat)
#      - Correctif V2.0 : récupération VIX fiabilisée (period=3mo, min_rows=5)
# ==============================================================================
VERSION = "PAPER-V2.0 (Cœur-Satellite V52)"
PARIS = ZoneInfo("Europe/Paris")

DATA_DIR = "data"
PORTFOLIO_FILE = os.path.join(DATA_DIR, "portfolio_live.json")
EQUITY_FILE = os.path.join(DATA_DIR, "equity_curve.json")
TRADES_FILE = os.path.join(DATA_DIR, "trades.json")
DASHBOARD_FILE = os.path.join(DATA_DIR, "dashboard_live.json")
FOND_CACHE_FILE = os.path.join(DATA_DIR, "cache_fundamentals.json")
MC_CACHE_FILE = os.path.join(DATA_DIR, "cache_pareto_mc.json")

CAPITAL_INITIAL = 150000.0
VIX_SEUIL_SAFE = 22.0

PLAFOND_POCHE_COEUR_PCT = 72.0
PLAFOND_POCHE_SAT_PCT = 30.0
RESERVE_CASH_CALME_PCT = 5.0

# Poche Cœur Live (WPEA remplace CW8, ESE remplace PE500)
ETF_COEUR_CFG = {
    "WPEA.PA": (5000.0, 35.0),
    "ESE.PA":  (4500.0, 20.0),
    "PUST.PA": (3500.0, 15.0),
    "ETZ.PA":  (3000.0,  8.0),
    "C40.PA":  (2500.0,  7.0),
}
ETF_COEUR = set(ETF_COEUR_CFG.keys())
ETF_SATELLITES = {"PAEEM.PA", "PTPXE.PA", "RS2K.PA"}
ETF_TICKERS = ETF_COEUR | ETF_SATELLITES | {"CW8.PA", "PE500.PA"}
ACTIONS_VOLATILES = {"STLAP.PA", "STMPA.PA", "NEX.PA"}

BUDGET_ETF_SAT = 2500.0
PLAFOND_ETF_SAT = 6.0
BUDGET_ACTION = 3000.0
PLAFOND_ACTION = 8.0
BUDGET_ACTION_VOL = 1500.0
PLAFOND_ACTION_VOL = 4.0

# Cooldowns anti-overtrading (en jours calendaires)
COOLDOWN_ACHAT_ETF_J = 14
COOLDOWN_ACHAT_SAT_J = 21
COOLDOWN_ALLEG_ETF_J = 55
COOLDOWN_ALLEG_SAT_J = 35

MAX_ORDRES_ACHAT_SIMULTANES = 5
VALIDITE_ORDRE_JOURS = 7

ACTIONS_TTF_FR = {
    "AI.PA", "MC.PA", "OR.PA", "RMS.PA", "SAN.PA", "TTE.PA", "DG.PA", "HO.PA",
    "BNP.PA", "ACA.PA", "CS.PA", "ENGI.PA", "SGO.PA", "BN.PA", "CAP.PA",
    "ORA.PA", "CA.PA", "SCR.PA", "ML.PA", "AC.PA", "NEX.PA", "SPIE.PA",
    "BVI.PA", "SW.PA", "VIE.PA", "FDJU.PA",
}

VOL_PROXY_MAP = {
    "WPEA.PA": "CW8.PA",
    "ESE.PA": "PE500.PA",
}

BENCHMARK_WORLD = "CW8.PA"
BENCHMARK_CAC = "C40.PA"

NOMS_VALEURS = {
    "WPEA.PA": "iShares MSCI World PEA", "CW8.PA": "Amundi MSCI World",
    "ESE.PA": "BNP S&P 500 PEA", "PE500.PA": "Amundi S&P 500",
    "PUST.PA": "Amundi Nasdaq-100", "ETZ.PA": "BNP Stoxx 600",
    "C40.PA": "Amundi CAC 40", "PAEEM.PA": "Amundi Emergents",
    "PTPXE.PA": "Amundi Topix Japon", "RS2K.PA": "Amundi Russell 2000",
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

UNIVERS_PEA = [
    "WPEA.PA", "CW8.PA", "ESE.PA", "PUST.PA", "ETZ.PA", "C40.PA",
    "PAEEM.PA", "PTPXE.PA", "RS2K.PA",
    "AI.PA", "AIR.PA", "MC.PA", "OR.PA", "RMS.PA", "SAN.PA",
    "TTE.PA", "DG.PA", "HO.PA", "BNP.PA", "ACA.PA", "CS.PA",
    "ENGI.PA", "SGO.PA", "BN.PA", "CAP.PA", "STMPA.PA", "STLAP.PA",
    "ORA.PA", "CA.PA", "SCR.PA", "ML.PA", "AC.PA", "NEX.PA",
    "SPIE.PA", "BVI.PA", "SW.PA", "VIE.PA", "FDJU.PA",
]


# ==============================================================================
# 2. FRAIS RÉELS CRÉDIT AGRICOLE (BOURSE INTÉGRAL) & TTF FRANÇAISE
# ==============================================================================
def calculer_courtage_ca_integral(montant_brut: float) -> float:
    if montant_brut <= 0:
        return 0.0
    taux = 0.0048 if montant_brut <= 500.0 else (0.0018 if montant_brut <= 1000.0 else 0.0012)
    return round(min(montant_brut * taux, montant_brut * 0.005), 2)


def calculer_ttf(ticker: str, sens: str, montant_brut: float, d_trade: date) -> float:
    if sens != "ACHAT" or ticker not in ACTIONS_TTF_FR or montant_brut <= 0:
        return 0.0
    if d_trade >= date(2025, 4, 1):
        taux = 0.004
    elif d_trade >= date(2017, 1, 1):
        taux = 0.003
    else:
        taux = 0.002
    return round(montant_brut * taux, 2)


def profil_risque(ticker: str) -> tuple[str, float, float]:
    if ticker in ETF_COEUR_CFG:
        bud, plaf = ETF_COEUR_CFG[ticker]
        return "ETF Cœur", bud, plaf
    if ticker in ETF_SATELLITES:
        return "ETF Satellite", BUDGET_ETF_SAT, PLAFOND_ETF_SAT
    if ticker in ACTIONS_VOLATILES:
        return "Action Volatile", BUDGET_ACTION_VOL, PLAFOND_ACTION_VOL
    return "Action", BUDGET_ACTION, PLAFOND_ACTION


def jours_depuis(date_str: str | None, date_ref: date) -> int:
    if not date_str:
        return 9999
    try:
        return (date_ref - date.fromisoformat(date_str)).days
    except ValueError:
        return 9999


# ==============================================================================
# 3. TÉLÉCHARGEMENT YAHOO FINANCE & VIX FIABILISÉ
# ==============================================================================
def telecharger_histo(
    ticker: str,
    period: str = "2y",
    auto_adjust: bool = False,
    min_rows: int = 30,
) -> pd.DataFrame | None:
    for essai in (1, 2):
        try:
            df = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=auto_adjust)
            if df is not None and not df.empty and "Close" in df.columns:
                df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
                df = df[df["Close"] > 0]
                if len(df) >= min_rows:
                    return df
        except Exception as e:
            print(f"⚠ [Yahoo {ticker} essai {essai}/2] {e}")
        if essai == 1:
            time.sleep(1.0)
    return None


def recuperer_vix() -> tuple[float | None, str]:
    df = telecharger_histo("^VIX", period="3mo", auto_adjust=False, min_rows=5)
    if df is None or df.empty:
        return None, "VIX indisponible"
    vix = float(df["Close"].iloc[-1])
    if vix >= 30:
        txt = "Peur extrême (Vautour / S2)"
    elif vix >= VIX_SEUIL_SAFE:
        txt = "Nervosité élevée (Mode S2)"
    elif vix >= 15:
        txt = "Marché tempéré (Mode S1)"
    else:
        txt = "Calme / Euphorie (Mode S1)"
    return round(vix, 2), txt


# ==============================================================================
# 4. INDICATEURS TECHNIQUES, FONDAMENTAUX HEBDO & PARETO MC MENSUEL
# ==============================================================================
def calculer_pivots_hebdo(df: pd.DataFrame) -> tuple[float, float, float, float, float]:
    iso = df.index.isocalendar()
    semaines = list(zip(iso["year"].to_numpy(), iso["week"].to_numpy()))
    sem_courante = semaines[-1]
    sem_prec = [w for w in dict.fromkeys(semaines) if w != sem_courante]
    if sem_prec:
        cible = sem_prec[-1]
        mask = np.array([w == cible for w in semaines], dtype=bool)
        sub = df.iloc[mask]
    else:
        sub = df.iloc[-6:-1]

    h_w = float(sub["High"].max())
    l_w = float(sub["Low"].min())
    c_w = float(sub["Close"].iloc[-1])
    pivot = (h_w + l_w + c_w) / 3.0
    s1 = 2.0 * pivot - h_w
    r1 = 2.0 * pivot - l_w
    s2 = pivot - (h_w - l_w)
    r2 = pivot + (h_w - l_w)
    return pivot, s1, r1, s2, r2


def calculer_indicateurs(df: pd.DataFrame) -> dict:
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)

    cours = float(close.iloc[-1])
    open_j = float(df["Open"].astype(float).iloc[-1])
    high_j = float(high.iloc[-1])
    low_j = float(low.iloc[-1])
    div_j = float(df["Dividends"].iloc[-1]) if "Dividends" in df.columns else 0.0
    prev_c = float(close.iloc[-2]) if len(close) >= 2 else cours
    var_j = ((cours / prev_c - 1.0) * 100.0) if prev_c > 0 else 0.0

    mm20 = close.rolling(20).mean()
    mm200 = close.rolling(200).mean()
    std20 = close.rolling(20).std()
    bb_low = mm20 - 2.0 * std20

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi_s = 100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))
    rsi = float(rsi_s.iloc[-1]) if np.isfinite(rsi_s.iloc[-1]) else 50.0

    mm200_val = float(mm200.iloc[-1]) if (len(mm200) >= 200 and np.isfinite(mm200.iloc[-1])) else cours
    ecart_mm200 = ((cours - mm200_val) / mm200_val * 100.0) if mm200_val > 0 else 0.0
    sous_mm = (close < mm200).fillna(False).to_numpy()
    jours_sous_mm200 = 0
    for v in reversed(sous_mm):
        if v:
            jours_sous_mm200 += 1
        else:
            break

    pivot, s1, r1, s2, r2 = calculer_pivots_hebdo(df)

    high60 = float(high.tail(60).max())
    low60 = float(low.tail(60).min())
    fibo618 = high60 - 0.618 * (high60 - low60)
    bb_low_val = float(bb_low.iloc[-1]) if np.isfinite(bb_low.iloc[-1]) else cours

    sniper = bool(
        fibo618 > 0
        and cours <= bb_low_val * 1.005
        and abs(cours - fibo618) / cours < 0.03
        and cours > mm200_val
        and rsi < 40.0
    )

    return {
        "bar_date": df.index[-1].date(),
        "open": open_j,
        "high": high_j,
        "low": low_j,
        "cours": cours,
        "div_today": max(0.0, div_j),
        "var_jour": round(var_j, 2),
        "mm200": round(mm200_val, 3),
        "ecart_mm200": round(ecart_mm200, 2),
        "jours_sous_mm200": jours_sous_mm200,
        "rsi": round(rsi, 1),
        "pivot": round(pivot, 3),
        "s1": round(s1, 3),
        "s2": round(s2, 3),
        "r1": round(r1, 3),
        "r2": round(r2, 3),
        "signal_sniper": sniper,
    }


def charger_ou_maj_fondamentaux(date_ref: date, force: bool = False) -> dict[str, dict]:
    if not force and os.path.exists(FOND_CACHE_FILE):
        try:
            d = json.load(open(FOND_CACHE_FILE, encoding="utf-8"))
            upd = date.fromisoformat(d.get("updated_date", "2000-01-01"))
            if (date_ref - upd).days < 7 and isinstance(d.get("entreprises"), dict):
                return d["entreprises"]
        except Exception:
            pass

    entreprises: dict[str, dict] = {}
    for tk in UNIVERS_PEA:
        if tk in ETF_TICKERS:
            continue
        score = 65
        try:
            info = yf.Ticker(tk).info or {}
            roe = info.get("returnOnEquity")
            op_m = info.get("operatingMargins")
            rev_g = info.get("revenueGrowth")
            fcf = info.get("freeCashflow")
            dte = info.get("debtToEquity")
            pe = info.get("forwardPE") or info.get("trailingPE")

            pts = 50
            if isinstance(roe, (int, float)):
                pts += 15 if roe >= 0.15 else (8 if roe >= 0.08 else (-10 if roe < 0 else 0))
            if isinstance(op_m, (int, float)):
                pts += 15 if op_m >= 0.15 else (7 if op_m >= 0.08 else (-12 if op_m < 0.02 else 0))
            if isinstance(rev_g, (int, float)):
                pts += 10 if rev_g >= 0.04 else (-10 if rev_g < -0.05 else 0)
            if isinstance(fcf, (int, float)):
                pts += 10 if fcf > 0 else -12
            if isinstance(dte, (int, float)):
                pts += 6 if dte < 80 else (-8 if dte > 200 else 0)
            if isinstance(pe, (int, float)) and pe > 0:
                pts += 4 if 8 <= pe <= 24 else (-5 if pe > 40 else 0)
            score = int(max(10, min(98, pts)))
        except Exception:
            score = 65

        if score >= 75:
            note, fact = "A", 1.0
        elif score >= 60:
            note, fact = "B", 1.0
        elif score >= 45:
            note, fact = "C", 0.5
        else:
            note, fact = "D", 0.0

        entreprises[tk] = {"note": note, "score": score, "facteur_tranche": fact}
        time.sleep(0.12)

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(FOND_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump({"updated_date": date_ref.isoformat(), "entreprises": entreprises}, f, ensure_ascii=False, indent=2)
    return entreprises


def _gpd_pwm_tail(log_rets: np.ndarray) -> tuple[float, float, float]:
    pertes = -log_rets[np.isfinite(log_rets)]
    if len(pertes) < 60:
        return 0.02, 0.0, 0.01
    u = float(np.percentile(pertes, 95.0))
    exces = np.sort(pertes[pertes > u] - u)
    k = len(exces)
    if k < 15 or float(np.mean(exces)) <= 1e-8:
        return u, 0.0, 0.01
    y_bar = float(np.mean(exces))
    ranks = (np.arange(1, k + 1, dtype=np.float64) - 0.35) / k
    t_pwm = float(np.mean((1.0 - ranks) * exces))
    denom = y_bar - 2.0 * t_pwm
    if denom <= 1e-10:
        return u, 0.0, y_bar
    xi = float(np.clip(2.0 - (y_bar / denom), -0.20, 0.42))
    sigma = float(max(1e-5, (2.0 * y_bar * t_pwm) / denom))
    return u, xi, sigma


def charger_ou_maj_mc_pareto(
    date_ref: date,
    fond_map: dict[str, dict],
    force: bool = False,
) -> dict[str, dict]:
    if not force and os.path.exists(MC_CACHE_FILE):
        try:
            d = json.load(open(MC_CACHE_FILE, encoding="utf-8"))
            upd = date.fromisoformat(d.get("updated_date", "2000-01-01"))
            if (date_ref - upd).days < 28 and isinstance(d.get("valeurs"), dict):
                return d["valeurs"]
        except Exception:
            pass

    valeurs: dict[str, dict] = {}
    proxy_dfs: dict[str, pd.DataFrame] = {}
    for p_tk in set(VOL_PROXY_MAP.values()):
        df_p = telecharger_histo(p_tk, period="10y", auto_adjust=True)
        if df_p is not None:
            proxy_dfs[p_tk] = df_p

    for tk in UNIVERS_PEA:
        df = proxy_dfs.get(tk)
        if df is None:
            df = telecharger_histo(tk, period="10y", auto_adjust=True)
        if df is None or len(df) < 60:
            continue
        cours = float(df["Close"].iloc[-1])
        p_tk = VOL_PROXY_MAP.get(tk)
        df_v = proxy_dfs.get(p_tk) if (p_tk and len(df) < 750 and p_tk in proxy_dfs) else df
        rets = np.diff(np.log(df_v["Close"].astype(float).to_numpy()))
        rets = rets[np.isfinite(rets)]
        if len(rets) < 40:
            continue

        vol_ann = float(np.std(rets) * np.sqrt(252.0) * 100.0)
        u, xi, sig = _gpd_pwm_tail(rets)

        rng = np.random.default_rng(sum(ord(c) for c in tk) + 2027)
        centered = rets - float(np.mean(rets))
        n_obs = len(centered)
        h, n_s = 60, 3000
        starts = rng.integers(0, n_obs, size=(n_s, h))
        is_new = rng.random((n_s, h)) < 0.2
        is_new[:, 0] = True
        idx = np.empty((n_s, h), dtype=np.int32)
        idx[:, 0] = starts[:, 0]
        for t in range(1, h):
            idx[:, t] = np.where(is_new[:, t], starts[:, t], (idx[:, t - 1] + 1) % n_obs)
        sim_r = centered[idx].copy()
        m_tail = (-sim_r) > u
        nt = int(np.sum(m_tail))
        if nt > 0:
            ur = rng.uniform(1e-6, 1.0 - 1e-6, size=nt)
            exc = (-sig * np.log(1.0 - ur)) if abs(xi) < 1e-4 else ((sig / xi) * ((1.0 - ur) ** (-xi) - 1.0))
            sim_r[m_tail] = -np.minimum(u + exc, 0.43)
        paths = np.exp(np.cumsum(sim_r, axis=1)) * cours
        mins = np.min(paths, axis=1)

        px_std = round(float(np.percentile(mins, 50.0)), 3)
        px_vaut = round(float(np.percentile(mins, 20.0)), 3)
        px_gpd = round(float(np.percentile(mins, 5.0)), 3)
        p95 = float(np.percentile(paths[:, -1], 95.0))
        p5 = float(np.percentile(paths[:, -1], 5.0))
        asym = round(max(0.0, (p95 / cours - 1.0)) / max(0.01, (1.0 - p5 / cours)), 2)

        est_etf = tk in ETF_TICKERS
        f_info = fond_map.get(tk) or {}
        f_note = "ETF" if est_etf else f_info.get("note", "B")
        q_par = 88.0 if tk in ETF_COEUR else (78.0 if tk in ETF_SATELLITES else float(f_info.get("score", 65)))
        elig = est_etf or (f_note in ("A", "B"))
        mm200_ok = bool(len(df) >= 200 and cours > float(df["Close"].rolling(200).mean().iloc[-1]))

        valeurs[tk] = {
            "vol_annuelle": round(vol_ann, 1),
            "qualite_pareto": round(q_par, 1),
            "gpd_xi": round(xi, 3),
            "px_std": px_std,
            "px_vautour": px_vaut,
            "px_krach_gpd": px_gpd,
            "asymetrie": asym,
            "eligible_achat": elig,
            "pareto_optimal": False,
            "est_fusee": bool(elig and mm200_ok and asym >= 1.25 and xi < 0.28),
        }
        time.sleep(0.08)

    eligs = [tk for tk, v in valeurs.items() if v["eligible_achat"]]
    for a in eligs:
        va = valeurs[a]
        dom = any(
            valeurs[b]["vol_annuelle"] <= va["vol_annuelle"]
            and valeurs[b]["qualite_pareto"] >= va["qualite_pareto"]
            and (valeurs[b]["vol_annuelle"] < va["vol_annuelle"] or valeurs[b]["qualite_pareto"] > va["qualite_pareto"])
            for b in eligs if b != a
        )
        va["pareto_optimal"] = not dom

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(MC_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump({"updated_date": date_ref.isoformat(), "valeurs": valeurs}, f, ensure_ascii=False, indent=2)
    return valeurs


# ==============================================================================
# 5. GESTION D'ÉTAT, EXÉCUTION RÉALISTE DES ORDRES & CŒUR-SATELLITE V2
# ==============================================================================
def creer_etat_initial(date_ref: date, px_world: float, px_cac: float) -> dict:
    return {
        "version": VERSION,
        "start_date": date_ref.isoformat(),
        "last_date": None,
        "capital_initial": CAPITAL_INITIAL,
        "cash": CAPITAL_INITIAL,
        "positions": {},
        "pending_orders": [],
        "last_buy_date": {},
        "last_trim_date": {},
        "total_fees": 0.0,
        "total_ttf": 0.0,
        "total_dividends": 0.0,
        "realized_pnl": 0.0,
        "nb_trades": 0,
        "nb_wins": 0,
        "nb_closed": 0,
        "bench_start": {
            "world_ticker": BENCHMARK_WORLD,
            "world_price": round(px_world, 4),
            "cac_ticker": BENCHMARK_CAC,
            "cac_price": round(px_cac, 4),
        },
    }


def charger_json(path: str, defaut):
    if not os.path.exists(path):
        return defaut
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return defaut


def sauvegarder_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def executer_ordres_du_jour(
    state: dict,
    market: dict[str, dict],
    date_ref: date,
    trades: list[dict],
) -> None:
    state.setdefault("last_buy_date", {})
    state.setdefault("last_trim_date", {})
    restants = []
    for o in state.get("pending_orders", []):
        tk = o["ticker"]
        exp_str = o.get("expiration")
        if exp_str and date.fromisoformat(exp_str) < date_ref:
            continue

        m = market.get(tk)
        if not m or m.get("bar_date") != date_ref:
            restants.append(o)
            continue

        sens = o["sens"]
        lim = float(o["prix_limite"])
        qte = int(o["qte"])
        fill_price = None

        if sens == "ACHAT":
            if m["open"] <= lim:
                fill_price = m["open"]
            elif m["low"] <= lim:
                fill_price = lim
        else:
            if m["open"] >= lim:
                fill_price = m["open"]
            elif m["high"] >= lim:
                fill_price = lim

        if fill_price is None:
            restants.append(o)
            continue

        if sens == "ACHAT":
            brut = qte * fill_price
            fee = calculer_courtage_ca_integral(brut)
            ttf = calculer_ttf(tk, "ACHAT", brut, date_ref)
            cout_total = brut + fee + ttf

            while qte > 0 and cout_total > state["cash"] + 1e-6:
                qte -= 1
                brut = qte * fill_price
                fee = calculer_courtage_ca_integral(brut)
                ttf = calculer_ttf(tk, "ACHAT", brut, date_ref)
                cout_total = brut + fee + ttf
            if qte <= 0:
                continue

            state["cash"] = round(state["cash"] - cout_total, 2)
            state["total_fees"] = round(state["total_fees"] + fee, 2)
            state["total_ttf"] = round(state["total_ttf"] + ttf, 2)
            state["nb_trades"] += 1
            state["last_buy_date"][tk] = date_ref.isoformat()

            pos = state["positions"].get(tk)
            if pos:
                q0, p0 = int(pos["qte"]), float(pos["pru"])
                new_q = q0 + qte
                new_pru = (q0 * p0 + cout_total) / new_q
                state["positions"][tk] = {"qte": new_q, "pru": round(new_pru, 4), "nom": NOMS_VALEURS.get(tk, tk)}
            else:
                state["positions"][tk] = {"qte": qte, "pru": round(cout_total / qte, 4), "nom": NOMS_VALEURS.get(tk, tk)}

            trades.append({
                "date": date_ref.isoformat(), "sens": "ACHAT", "ticker": tk,
                "nom": NOMS_VALEURS.get(tk, tk), "qte": qte, "prix": round(fill_price, 4),
                "brut": round(brut, 2), "frais": fee, "ttf": ttf,
                "net": round(-cout_total, 2), "pnl_eur": None, "motif": o.get("motif", "Ordre limite"),
            })
        else:
            pos = state["positions"].get(tk)
            if not pos or int(pos["qte"]) <= 0:
                continue
            qte = min(qte, int(pos["qte"]))
            brut = qte * fill_price
            fee = calculer_courtage_ca_integral(brut)
            net_recu = brut - fee
            pru = float(pos["pru"])
            pnl = round(net_recu - qte * pru, 2)

            state["cash"] = round(state["cash"] + net_recu, 2)
            state["total_fees"] = round(state["total_fees"] + fee, 2)
            state["realized_pnl"] = round(state["realized_pnl"] + pnl, 2)
            state["nb_trades"] += 1
            state["nb_closed"] += 1
            if pnl > 0:
                state["nb_wins"] += 1

            q_rest = int(pos["qte"]) - qte
            if q_rest <= 0:
                state["positions"].pop(tk, None)
            else:
                pos["qte"] = q_rest
                state["last_trim_date"][tk] = date_ref.isoformat()

            trades.append({
                "date": date_ref.isoformat(), "sens": "VENTE", "ticker": tk,
                "nom": NOMS_VALEURS.get(tk, tk), "qte": qte, "prix": round(fill_price, 4),
                "brut": round(brut, 2), "frais": fee, "ttf": 0.0,
                "net": round(net_recu, 2), "pnl_eur": pnl, "motif": o.get("motif", "Prise de profit / Arbitrage"),
            })

    state["pending_orders"] = restants


def crediter_dividendes_du_jour(state: dict, market: dict[str, dict], date_ref: date, trades: list[dict]) -> None:
    for tk, pos in state["positions"].items():
        m = market.get(tk)
        if not m or m.get("bar_date") != date_ref or m["div_today"] <= 0:
            continue
        qte = int(pos["qte"])
        montant = round(qte * m["div_today"], 2)
        if montant > 0:
            state["cash"] = round(state["cash"] + montant, 2)
            state["total_dividends"] = round(state["total_dividends"] + montant, 2)
            trades.append({
                "date": date_ref.isoformat(), "sens": "DIVIDENDE", "ticker": tk,
                "nom": NOMS_VALEURS.get(tk, tk), "qte": qte, "prix": round(m["div_today"], 4),
                "brut": montant, "frais": 0.0, "ttf": 0.0,
                "net": montant, "pnl_eur": montant, "motif": "Détachement dividende PEA",
            })


def generer_ordres_prochaine_seance(
    state: dict,
    market: dict[str, dict],
    fond_map: dict[str, dict],
    mc_map: dict[str, dict],
    vix_val: float | None,
    date_ref: date,
) -> list[dict]:
    """Stratégie Cœur-Satellite Tryhard Safe V2.0 (anti-overtrading & zéro stop MM200 sur ETF Cœur)."""
    state.setdefault("last_buy_date", {})
    state.setdefault("last_trim_date", {})
    mode_safe_s2 = bool(vix_val is not None and vix_val >= VIX_SEUIL_SAFE)

    valo_coeur = sum(int(p["qte"]) * market[tk]["cours"] for tk, p in state["positions"].items() if tk in market and tk in ETF_COEUR)
    valo_sat = sum(int(p["qte"]) * market[tk]["cours"] for tk, p in state["positions"].items() if tk in market and tk not in ETF_COEUR)
    total_pea = valo_coeur + valo_sat + state["cash"]
    if total_pea <= 0:
        return []

    poids_coeur = valo_coeur / total_pea * 100.0
    poids_sat = valo_sat / total_pea * 100.0
    cash_pct_now = state["cash"] / total_pea * 100.0

    exp_date = (date_ref + timedelta(days=VALIDITE_ORDRE_JOURS)).isoformat()
    nouveaux_ordres: list[dict] = []

    # 1. VENTES / ALLÈGEMENTS
    for tk, pos in state["positions"].items():
        m = market.get(tk)
        if not m:
            continue
        qte = int(pos["qte"])
        if qte <= 0:
            continue
        cours = m["cours"]
        pru = float(pos["pru"])
        poids = (qte * cours) / total_pea * 100.0
        lat_pct = ((cours / pru - 1.0) * 100.0) if pru > 0 else 0.0
        _, _, plafond_pct = profil_risque(tk)

        # ETF Cœur : ZÉRO stop MM200 ! Uniquement rééquilibrage si dépassement plafond + 5 pts & RSI >= 68
        if tk in ETF_COEUR:
            if (
                poids > plafond_pct + 5.0
                and m["rsi"] >= 68.0
                and jours_depuis(state["last_trim_date"].get(tk), date_ref) >= COOLDOWN_ALLEG_ETF_J
            ):
                q_all = max(1, int(round(qte * 0.15)))
                px_v = round(max(cours, m["r1"]), 3 if cours < 10 else 2)
                nouveaux_ordres.append({
                    "sens": "VENTE", "ticker": tk, "nom": NOMS_VALEURS.get(tk, tk),
                    "qte": q_all, "prix_limite": px_v, "montant": round(q_all * px_v, 2),
                    "expiration": exp_date, "motif": f"Rééquilibrage ETF Cœur ({poids:.1f}% > {plafond_pct:.0f}%)",
                })
            continue

        # Satellite : Bouclier MM200 confirmé (anti-whipsaw : < -4 % sur >= 5j ou < -8 %)
        if (m["ecart_mm200"] < -4.0 and m["jours_sous_mm200"] >= 5) or (m["ecart_mm200"] <= -8.0 and m["jours_sous_mm200"] >= 2):
            if m["ecart_mm200"] <= -8.0:
                px_v = round(cours * 0.998, 3 if cours < 10 else 2)
                motif_v = f"Bouclier MM200 ({m['ecart_mm200']:+.1f}%)"
            else:
                paliers = [lvl for lvl in (m["s1"], m["pivot"], m["r1"]) if lvl > cours * 1.003]
                px_v = round(paliers[0] if paliers else cours * 1.008, 3 if cours < 10 else 2)
                motif_v = f"Arbitrage MM200 ({m['ecart_mm200']:+.1f}%, {m['jours_sous_mm200']}j)"
            nouveaux_ordres.append({
                "sens": "VENTE", "ticker": tk, "nom": NOMS_VALEURS.get(tk, tk),
                "qte": qte, "prix_limite": px_v, "montant": round(qte * px_v, 2),
                "expiration": exp_date, "motif": motif_v,
            })
            continue

        # Prise de profit disciplinée sur Satellite (laisse courir : >= +15 % & RSI >= 76)
        if jours_depuis(state["last_trim_date"].get(tk), date_ref) >= COOLDOWN_ALLEG_SAT_J:
            surpond = poids > plafond_pct + 3.0
            if (m["rsi"] >= 76.0 and lat_pct >= 15.0) or (surpond and cours >= m["r1"] * 0.99):
                q_all = max(1, int(round(qte * 0.25)))
                px_v = round(max(cours, m["r1"]), 3 if cours < 10 else 2)
                motif_v = f"Allègement surpond. ({poids:.1f}%)" if surpond else f"Prise profit RSI {m['rsi']:.0f} ({lat_pct:+.0f}%)"
                nouveaux_ordres.append({
                    "sens": "VENTE", "ticker": tk, "nom": NOMS_VALEURS.get(tk, tk),
                    "qte": q_all, "prix_limite": px_v, "montant": round(q_all * px_v, 2),
                    "expiration": exp_date, "motif": motif_v,
                })

    # 2. ACHATS CŒUR-SATELLITE
    candidats = []
    for tk in UNIVERS_PEA:
        if tk not in market or tk == "CW8.PA":
            continue
        m = market[tk]
        cours = m["cours"]
        cat_lbl, bud_cible, plafond_pct = profil_risque(tk)
        pos = state["positions"].get(tk)
        valo_act = (int(pos["qte"]) * cours) if pos else 0.0
        poids_act = valo_act / total_pea * 100.0
        if poids_act >= plafond_pct - 0.5:
            continue

        mc = mc_map.get(tk) or {}
        if tk in ETF_COEUR:
            if poids_coeur >= PLAFOND_POCHE_COEUR_PCT:
                continue
            if jours_depuis(state["last_buy_date"].get(tk), date_ref) < COOLDOWN_ACHAT_ETF_J:
                continue

            vautour_etf = (m["rsi"] <= 38.0) or (m["ecart_mm200"] < 0 and m["rsi"] <= 45.0) or (mode_safe_s2 and cours <= m["s2"] * 1.015)
            besoin_coeur = (poids_coeur < 62.0 and cash_pct_now > 12.0 and m["rsi"] < 66.0)
            appui_s1 = (m["ecart_mm200"] > 0 and m["s1"] * 0.985 <= cours <= m["s1"] * 1.012 and m["rsi"] < 62.0)

            if not (vautour_etf or besoin_coeur or appui_s1):
                continue

            if vautour_etf:
                niv = "S2" if (m["s2"] < cours * 0.995) else "S1"
                piv_b = m["s2"] if niv == "S2" else m["s1"]
                bud_c = bud_cible * 1.40
                motif = f"Vautour ETF Cœur ({niv}, RSI {m['rsi']:.0f})"
                prio = 0
            elif besoin_coeur:
                niv = "S2" if mode_safe_s2 else "S1"
                piv_b = m["s2"] if niv == "S2" else m["s1"]
                bud_c = bud_cible * (1.5 if cash_pct_now > 40.0 else 1.0)
                motif = f"Construction Cœur ETF ({niv})"
                prio = 1
            else:
                niv = "S2" if mode_safe_s2 else "S1"
                piv_b = m["s2"] if niv == "S2" else m["s1"]
                bud_c = bud_cible
                motif = f"Renfort Cœur ETF ({niv})"
                prio = 2

            marge = 0.004 if piv_b < 10.0 else 0.01
            px_lim = round(min(cours, piv_b + marge), 3 if piv_b < 10.0 else 2)
            if px_lim <= 0:
                continue
            candidats.append({
                "prio": prio, "sniper": False, "pareto": bool(mc.get("pareto_optimal")),
                "fusee": bool(mc.get("est_fusee")), "rsi": m["rsi"], "ticker": tk,
                "prix_limite": px_lim, "bud_cible": round(bud_c, 2), "plafond_pct": plafond_pct,
                "valo_act": valo_act, "motif": motif, "niveau": niv, "is_vautour": vautour_etf,
            })
        else:
            if poids_sat >= PLAFOND_POCHE_SAT_PCT or m["ecart_mm200"] <= 0:
                continue
            if jours_depuis(state["last_buy_date"].get(tk), date_ref) < COOLDOWN_ACHAT_SAT_J:
                continue

            is_etf = tk in ETF_TICKERS
            f_info = fond_map.get(tk) or {}
            fact_f = 1.0 if is_etf else float(f_info.get("facteur_tranche", 1.0))
            if fact_f <= 0.0:
                continue

            sniper = m["signal_sniper"]
            appui_s2 = (m["s2"] * 0.985 <= cours <= m["s2"] * 1.015) and m["rsi"] < 55.0
            appui_s1 = (not mode_safe_s2) and (m["s1"] * 0.985 <= cours <= m["s1"] * 1.010) and m["rsi"] < 58.0
            if not (sniper or appui_s2 or appui_s1):
                continue

            niv = "S2" if (mode_safe_s2 or appui_s2) else "S1"
            piv_b = m["s2"] if niv == "S2" else m["s1"]
            marge = 0.004 if piv_b < 10.0 else 0.01
            px_lim = round(min(cours, piv_b + marge), 3 if piv_b < 10.0 else 2)
            if px_lim <= 0:
                continue

            motif = f"Sniper Satellite ({niv})" if sniper else f"Appui Satellite {niv} (RSI {m['rsi']:.0f})"
            candidats.append({
                "prio": 0 if sniper else 3, "sniper": sniper, "pareto": bool(mc.get("pareto_optimal")),
                "fusee": bool(mc.get("est_fusee")), "rsi": m["rsi"], "ticker": tk,
                "prix_limite": px_lim, "bud_cible": round(bud_cible * fact_f, 2), "plafond_pct": plafond_pct,
                "valo_act": valo_act, "motif": motif, "niveau": niv, "is_vautour": sniper,
            })

    candidats.sort(key=lambda c: (
        c["prio"],
        0 if c["pareto"] else 1,
        0 if c["fusee"] else 1,
        c["rsi"],
    ))

    reserve_calme = (RESERVE_CASH_CALME_PCT / 100.0) * total_pea if not mode_safe_s2 else 0.0
    cash_dispo = float(state["cash"])
    nb_achats = 0
    for c in candidats:
        if nb_achats >= MAX_ORDRES_ACHAT_SIMULTANES:
            break
        plancher_cash = 0.0 if c["is_vautour"] else reserve_calme
        dispo = max(0.0, cash_dispo - plancher_cash) * 0.99
        marge_plaf = max(0.0, (c["plafond_pct"] / 100.0) * total_pea - c["valo_act"])
        bud_eff = min(c["bud_cible"], dispo, marge_plaf)
        qte = int(bud_eff // c["prix_limite"])
        if qte < 1:
            continue
        montant = round(qte * c["prix_limite"], 2)
        cash_dispo -= montant * 1.006
        nb_achats += 1
        nouveaux_ordres.append({
            "sens": "ACHAT", "ticker": c["ticker"], "nom": NOMS_VALEURS.get(c["ticker"], c["ticker"]),
            "qte": qte, "prix_limite": c["prix_limite"], "montant": montant,
            "expiration": exp_date, "motif": c["motif"], "niveau": c["niveau"],
        })

    return nouveaux_ordres


def evaluer_proba_mc(prix: float, sens: str, mc: dict | None) -> str:
    if sens != "ACHAT" or not mc or prix <= 0:
        return ""
    s, v, g = float(mc.get("px_std") or 0), float(mc.get("px_vautour") or 0), float(mc.get("px_krach_gpd") or 0)
    if s <= 0 or v <= 0 or g <= 0:
        return ""
    if prix >= s:
        return "MC ≥50%"
    if prix >= (s + v) / 2.0:
        return "MC 30–50%"
    if prix >= v:
        return "MC ~20%"
    if prix >= g:
        return "MC 5–20%"
    return "MC <5%"


def run_paper_session(reset: bool = False, refresh_quant: bool = False) -> int:
    now = datetime.now(PARIS)
    print(f"🤖 PEA Paper Lab ({VERSION}) — {now:%d/%m/%Y %H:%M} (Paris)")

    vix_val, vix_txt = recuperer_vix()
    print(f"🌡 VIX récupéré : {vix_val} ({vix_txt})")

    market: dict[str, dict] = {}
    for tk in UNIVERS_PEA:
        df = telecharger_histo(tk, period="2y", auto_adjust=False)
        if df is not None:
            market[tk] = calculer_indicateurs(df)
        time.sleep(0.15)

    if BENCHMARK_WORLD not in market or BENCHMARK_CAC not in market:
        print("❌ Benchmarks indisponibles (Yahoo Finance).")
        return 1

    dates_bars = [m["bar_date"] for m in market.values()]
    # En cas d'égalité de fréquence, privilégier la date la plus récente
    date_ref = max(set(dates_bars), key=lambda d: (dates_bars.count(d), d))
    date_iso = date_ref.isoformat()

    os.makedirs(DATA_DIR, exist_ok=True)
    if reset or not os.path.exists(PORTFOLIO_FILE):
        state = creer_etat_initial(date_ref, market[BENCHMARK_WORLD]["cours"], market[BENCHMARK_CAC]["cours"])
        equity = []
        trades = []
        print(f"🆕 Portefeuille virtuel initialisé à {CAPITAL_INITIAL:,.2f} € ({date_iso}).")
    else:
        state = charger_json(PORTFOLIO_FILE, None)
        state.setdefault("last_buy_date", {})
        state.setdefault("last_trim_date", {})
        state["version"] = VERSION
        equity = charger_json(EQUITY_FILE, [])
        trades = charger_json(TRADES_FILE, [])

        # Auto-nettoyage des séances parasites antérieures à start_date (ex. bougie Yahoo 24/12 après départ le 28/12)
        start_iso = state.get("start_date")
        if start_iso:
            nb_avant = len(equity)
            equity = [e for e in equity if e.get("date", "") >= start_iso]
            if len(equity) < nb_avant:
                print(f"🧹 {nb_avant - len(equity)} séance(s) antérieure(s) à start_date ({start_iso}) supprimée(s).")

        # Reconstituer la vraie dernière séance enregistrée (>= start_date)
        dates_connues = [e.get("date") for e in equity if e.get("date")]
        if state.get("last_date") and (not start_iso or state["last_date"] >= start_iso):
            dates_connues.append(state["last_date"])
        last_valide = max(dates_connues) if dates_connues else None
        if last_valide and state.get("last_date") != last_valide:
            print(f"🔧 last_date restaurée : {state.get('last_date')} → {last_valide}")
            state["last_date"] = last_valide

        # Garde-fou anti-retour dans le passé (données Yahoo Finance périmées / jour férié)
        if (start_iso and date_iso < start_iso) or (last_valide and date_iso < last_valide):
            print(
                f"⚠ Données Yahoo périmées ({date_iso} < dernière séance {last_valide or start_iso}) "
                f"— séance ignorée pour ne pas corrompre l'historique."
            )
            sauvegarder_json(PORTFOLIO_FILE, state)
            sauvegarder_json(EQUITY_FILE, equity)
            return 0

    fond_map = charger_ou_maj_fondamentaux(date_ref, force=refresh_quant)
    mc_map = charger_ou_maj_mc_pareto(date_ref, fond_map, force=refresh_quant)

    deja_traite = (state.get("last_date") == date_iso)
    if not deja_traite:
        if state.get("last_date") is not None:
            executer_ordres_du_jour(state, market, date_ref, trades)
            crediter_dividendes_du_jour(state, market, date_ref, trades)
        state["pending_orders"] = generer_ordres_prochaine_seance(
            state, market, fond_map, mc_map, vix_val, date_ref,
        )
        state["last_date"] = date_iso
    else:
        # Si on met à jour vers V2.0 le même jour, on régénère proprement le carnet V2.0 si aucune position n'a changé
        state["pending_orders"] = generer_ordres_prochaine_seance(
            state, market, fond_map, mc_map, vix_val, date_ref,
        )
        print(f"ℹ Séance {date_iso} déjà enregistrée — carnet et tableau de bord rafraîchis en {VERSION}.")

    valo_titres = 0.0
    pos_rows = []
    for tk, pos in state["positions"].items():
        m = market.get(tk)
        if not m:
            continue
        qte = int(pos["qte"])
        pru = float(pos["pru"])
        cours = m["cours"]
        valo = round(qte * cours, 2)
        valo_titres += valo
        lat_eur = round((cours - pru) * qte, 2)
        lat_pct = round((cours / pru - 1.0) * 100.0, 2) if pru > 0 else 0.0
        mc = mc_map.get(tk) or {}
        f_i = fond_map.get(tk) or {}
        pos_rows.append({
            "ticker": tk, "nom": NOMS_VALEURS.get(tk, tk), "is_etf": tk in ETF_TICKERS,
            "is_coeur": tk in ETF_COEUR, "qte": qte,
            "pru": round(pru, 3 if pru < 10 else 2), "cours": round(cours, 3 if cours < 10 else 2),
            "var_jour": m["var_jour"], "valo": valo, "latent_eur": lat_eur, "latent_pct": lat_pct,
            "rsi": m["rsi"], "ecart_mm200": m["ecart_mm200"],
            "fond_note": ("CŒUR" if tk in ETF_COEUR else ("ETF" if tk in ETF_TICKERS else f_i.get("note", "—"))),
            "pareto": bool(mc.get("pareto_optimal")), "fusee": bool(mc.get("est_fusee")),
            "krach_gpd": bool(mc.get("eligible_achat") and mc.get("px_krach_gpd") and cours <= mc["px_krach_gpd"]),
        })

    total_pea = round(valo_titres + state["cash"], 2)
    for r in pos_rows:
        r["poids_pct"] = round(r["valo"] / total_pea * 100.0, 1) if total_pea > 0 else 0.0
    pos_rows.sort(key=lambda x: x["valo"], reverse=True)

    b_world0 = float(state["bench_start"]["world_price"])
    b_cac0 = float(state["bench_start"]["cac_price"])
    world_eur = round(CAPITAL_INITIAL * (market[BENCHMARK_WORLD]["cours"] / b_world0), 2)
    cac_eur = round(CAPITAL_INITIAL * (market[BENCHMARK_CAC]["cours"] / b_cac0), 2)

    bot_pct = round((total_pea / CAPITAL_INITIAL - 1.0) * 100.0, 2)
    world_pct = round((world_eur / CAPITAL_INITIAL - 1.0) * 100.0, 2)
    cac_pct = round((cac_eur / CAPITAL_INITIAL - 1.0) * 100.0, 2)
    cash_pct = round((state["cash"] / total_pea * 100.0), 1) if total_pea > 0 else 100.0

    point = {
        "date": date_iso, "bot_eur": total_pea, "bot_pct": bot_pct,
        "world_eur": world_eur, "world_pct": world_pct, "cac_eur": cac_eur, "cac_pct": cac_pct,
        "cash_pct": cash_pct, "vix": vix_val,
        "mode": "SAFE_S2" if (vix_val is not None and vix_val >= VIX_SEUIL_SAFE) else "STD_S1",
    }
    equity = [e for e in equity if e.get("date") != date_iso]
    equity.append(point)
    equity.sort(key=lambda e: e["date"])

    peak_bot, peak_w, peak_c = CAPITAL_INITIAL, CAPITAL_INITIAL, CAPITAL_INITIAL
    max_dd_bot = 0.0
    for e in equity:
        peak_bot = max(peak_bot, float(e["bot_eur"]))
        peak_w = max(peak_w, float(e["world_eur"]))
        peak_c = max(peak_c, float(e["cac_eur"]))
        e["dd_bot_pct"] = round((float(e["bot_eur"]) / peak_bot - 1.0) * 100.0, 2)
        e["dd_world_pct"] = round((float(e["world_eur"]) / peak_w - 1.0) * 100.0, 2)
        e["dd_cac_pct"] = round((float(e["cac_eur"]) / peak_c - 1.0) * 100.0, 2)
        max_dd_bot = min(max_dd_bot, e["dd_bot_pct"])

    cash_engage = round(sum(o["montant"] for o in state["pending_orders"] if o["sens"] == "ACHAT"), 2)
    cash_libre = round(max(0.0, state["cash"] - cash_engage), 2)

    orders_view = []
    for o in state["pending_orders"]:
        m = market.get(o["ticker"])
        cours = m["cours"] if m else 0.0
        ecart = round((o["prix_limite"] / cours - 1.0) * 100.0, 2) if cours > 0 else None
        mc = mc_map.get(o["ticker"]) or {}
        orders_view.append({
            **o, "cours": round(cours, 3 if cours < 10 else 2), "ecart_pct": ecart,
            "proba_mc": evaluer_proba_mc(o["prix_limite"], o["sens"], mc),
            "pareto": bool(mc.get("pareto_optimal")), "fusee": bool(mc.get("est_fusee")),
        })

    win_rate = round((state["nb_wins"] / state["nb_closed"] * 100.0), 1) if state["nb_closed"] > 0 else None
    dashboard = {
        "version": VERSION, "updated_at": now.isoformat(timespec="seconds"),
        "last_date": date_iso, "start_date": state["start_date"], "nb_sessions": len(equity),
        "kpi": {
            "capital_initial": CAPITAL_INITIAL, "total_pea": total_pea, "bot_pct": bot_pct,
            "world_eur": world_eur, "world_pct": world_pct, "cac_eur": cac_eur, "cac_pct": cac_pct,
            "alpha_world_pct": round(bot_pct - world_pct, 2), "alpha_cac_pct": round(bot_pct - cac_pct, 2),
            "cash": round(state["cash"], 2), "cash_pct": cash_pct,
            "cash_engage": cash_engage, "cash_libre": cash_libre, "max_dd_pct": round(max_dd_bot, 2),
            "total_fees": state["total_fees"], "total_ttf": state["total_ttf"],
            "total_dividends": state["total_dividends"], "realized_pnl": state["realized_pnl"],
            "nb_trades": state["nb_trades"], "win_rate_pct": win_rate,
            "vix": vix_val, "vix_txt": vix_txt,
            "mode_safe_s2": bool(vix_val is not None and vix_val >= VIX_SEUIL_SAFE),
        },
        "positions": pos_rows, "pending_orders": orders_view,
        "recent_trades": list(reversed(trades[-40:])), "equity_curve": equity,
    }

    sauvegarder_json(PORTFOLIO_FILE, state)
    sauvegarder_json(EQUITY_FILE, equity)
    sauvegarder_json(TRADES_FILE, trades)
    sauvegarder_json(DASHBOARD_FILE, dashboard)

    print(
        f"✅ Séance {date_iso} terminée ({VERSION}) : PEA Virtuel {total_pea:,.2f} € ({bot_pct:+.2f} %) | "
        f"VIX {vix_val} | {len(pos_rows)} positions | {len(orders_view)} ordres en carnet."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Moteur Paper Trading PEA 150 000 € (Cœur-Satellite V2.0)")
    parser.add_argument("--reset", action="store_true", help="Réinitialise le PEA virtuel à 150 000 €")
    parser.add_argument("--refresh-quant", action="store_true", help="Force le recalcul des caches Fondamentaux & Monte-Carlo/Pareto")
    args = parser.parse_args()
    return run_paper_session(reset=args.reset, refresh_quant=args.refresh_quant)


if __name__ == "__main__":
    sys.exit(main())
