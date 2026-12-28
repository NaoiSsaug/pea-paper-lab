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
# 1. PEA PAPER LAB — MOTEUR LIVE 2027 (TRYHARD SAFE V52 · 100 % AUTONOME)
#    Capital fictif : 150 000 € · 0 secret requis · Données publiques Yahoo Finance
#    Règles fidèles au bot PEA V52 :
#      - VIX >= 22 : bascule automatique en Mode Safe (ordres limites S2)
#      - Filtre tendance MM200 (zéro achat sous MM200), RSI, Sniper Fibo 61,8 %
#      - Plafonds de concentration : ETF Cœur 25 %, ETF Sat. 8 %, Actions 12 %, Vol. 5 %
#      - Frais réels Crédit Agricole Bourse Intégral + TTF française 0,4 % (achats FR)
#      - Cache hebdo Fondamentaux (A/B/C/D) + cache mensuel Monte-Carlo / Pareto GPD
#      - Benchmarks live simultanés : Buy & Hold MSCI World (CW8) et CAC 40 (C40)
# ==============================================================================
VERSION = "PAPER-V1.0 (Tryhard Safe V52)"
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

BUDGET_TRANCHE_ETF_COEUR = 3000.0
BUDGET_TRANCHE_ETF_SAT = 1500.0
BUDGET_TRANCHE_ACTION = 2000.0
BUDGET_TRANCHE_ACTION_VOL = 1000.0

PLAFOND_ETF_COEUR_PCT = 25.0
PLAFOND_ETF_SAT_PCT = 8.0
PLAFOND_ACTION_PCT = 12.0
PLAFOND_ACTION_VOL_PCT = 5.0

MAX_ORDRES_ACHAT_SIMULTANES = 8
VALIDITE_ORDRE_JOURS = 7

ETF_COEUR = {"WPEA.PA", "CW8.PA", "ESE.PA", "PE500.PA", "PUST.PA", "ETZ.PA", "C40.PA"}
ETF_SATELLITES = {"PAEEM.PA", "PTPXE.PA", "RS2K.PA"}
ETF_TICKERS = ETF_COEUR | ETF_SATELLITES
ACTIONS_VOLATILES = {"STLAP.PA", "STMPA.PA", "NEX.PA"}

# Actions françaises soumises à la TTF (siège en France, capi > 1 Md€)
# Exclues : ETF, ainsi que AIR.PA / STLAP.PA / STMPA.PA (siège Pays-Bas)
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
    # ETF Cœur & Satellites (WPEA pour le live + CW8/C40 comme benchmarks & cœur)
    "WPEA.PA", "CW8.PA", "ESE.PA", "PUST.PA", "ETZ.PA", "C40.PA",
    "PAEEM.PA", "PTPXE.PA", "RS2K.PA",
    # Actions PEA (CAC 40 & valeurs suivies)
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
    """
    Grille Crédit Agricole Bourse Intégral (PEA, plafonné légalement à 0,50 %) :
      - <= 500 €     : 0,48 %
      - 500 - 1000 € : 0,18 %
      - > 1 000 €    : 0,12 %
    """
    if montant_brut <= 0:
        return 0.0
    if montant_brut <= 500.0:
        taux = 0.0048
    elif montant_brut <= 1000.0:
        taux = 0.0018
    else:
        taux = 0.0012
    frais = min(montant_brut * taux, montant_brut * 0.005)
    return round(frais, 2)


def calculer_ttf(ticker: str, sens: str, montant_brut: float, d_trade: date) -> float:
    """TTF française à l'achat uniquement sur actions FR > 1 Md€ : 0,4 % depuis le 01/04/2025."""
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
    if ticker in ETF_COEUR:
        return "ETF Cœur", BUDGET_TRANCHE_ETF_COEUR, PLAFOND_ETF_COEUR_PCT
    if ticker in ETF_SATELLITES:
        return "ETF Satellite", BUDGET_TRANCHE_ETF_SAT, PLAFOND_ETF_SAT_PCT
    if ticker in ACTIONS_VOLATILES:
        return "Action Volatile", BUDGET_TRANCHE_ACTION_VOL, PLAFOND_ACTION_VOL_PCT
    return "Action", BUDGET_TRANCHE_ACTION, PLAFOND_ACTION_PCT


# ==============================================================================
# 3. CALENDRIER EURONEXT & TÉLÉCHARGEMENT YAHOO FINANCE
# ==============================================================================
def paques(annee: int) -> date:
    a = annee % 19
    b, c = divmod(annee, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mois, jour = divmod(h + l - 7 * m + 114, 31)
    return date(annee, mois, jour + 1)


def est_seance_euronext(d: date) -> bool:
    p = paques(d.year)
    feries = {
        date(d.year, 1, 1), p - timedelta(days=2), p + timedelta(days=1),
        date(d.year, 5, 1), date(d.year, 12, 25), date(d.year, 12, 26),
    }
    return d.weekday() < 5 and d not in feries


def telecharger_histo(ticker: str, period: str = "2y", auto_adjust: bool = False) -> pd.DataFrame | None:
    """Télécharge les bougies journalières OHLCV + Dividendes depuis Yahoo Finance."""
    for essai in (1, 2):
        try:
            df = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=auto_adjust)
            if df is not None and not df.empty and "Close" in df.columns:
                df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
                df = df[df["Close"] > 0]
                if len(df) >= 30:
                    return df
        except Exception as e:
            print(f"⚠ [Yahoo {ticker} essai {essai}/2] {e}")
        if essai == 1:
            time.sleep(1.0)
    return None


def recuperer_vix() -> tuple[float | None, str]:
    df = telecharger_histo("^VIX", period="1mo", auto_adjust=False)
    if df is None or df.empty:
        return None, "VIX indisponible"
    vix = float(df["Close"].iloc[-1])
    if vix >= 30:
        txt = "Peur extrême"
    elif vix >= VIX_SEUIL_SAFE:
        txt = "Nervosité élevée (Mode S2)"
    elif vix >= 15:
        txt = "Marché tempéré (Mode S1)"
    else:
        txt = "Calme / Euphorie (Mode S1)"
    return round(vix, 2), txt


# ==============================================================================
# 4. INDICATEURS TECHNIQUES (EXACTS V52), FONDAMENTAUX HEBDO & PARETO MC MENSUEL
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
    """Cache hebdomadaire léger de qualité fondamentale (A/B/C/D) pour le Paper Lab."""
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
    """Cache mensuel léger Monte-Carlo 10 ans + Pareto GPD + Frontière Pareto."""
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

        # Bootstrap stationnaire rapide (3 000 traj., horizon 60 j, drift neutre)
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
        maxs = np.max(paths, axis=1)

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

    # Frontière de Pareto (Min Vol, Max Qualité)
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
# 5. GESTION D'ÉTAT, EXÉCUTION RÉALISTE DES ORDRES & GÉNÉRATION DU CARNET
# ==============================================================================
def creer_etat_initial(date_ref: date, px_world: float, px_cac: float) -> dict:
    return {
        "version": VERSION,
        "start_date": date_ref.isoformat(),
        "last_date": None,
        "capital_initial": CAPITAL_INITIAL,
        "cash": CAPITAL_INITIAL,
        "positions": {},          # ticker -> {"qte": int, "pru": float, "nom": str}
        "pending_orders": [],     # list[dict]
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
    """
    Exécute de manière réaliste les ordres limites posés la veille sur la bougie du jour :
      - ACHAT : si Open <= limite -> exécuté à Open (gap baissier favorable) ;
                sinon si Low <= limite -> exécuté à limite.
      - VENTE : si Open >= limite -> exécuté à Open (gap haussier favorable) ;
                sinon si High >= limite -> exécuté à limite.
    Déduit courtage Crédit Agricole Intégral + TTF française.
    """
    restants = []
    for o in state.get("pending_orders", []):
        tk = o["ticker"]
        exp_str = o.get("expiration")
        if exp_str and date.fromisoformat(exp_str) < date_ref:
            continue  # Ordre expiré

        m = market.get(tk)
        if not m:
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

        # Exécution réelle sur le PEA virtuel
        if sens == "ACHAT":
            brut = qte * fill_price
            fee = calculer_courtage_ca_integral(brut)
            ttf = calculer_ttf(tk, "ACHAT", brut, date_ref)
            cout_total = brut + fee + ttf

            # Ajuste qte si léger décalage de cash libre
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

            pos = state["positions"].get(tk)
            if pos:
                q0, p0 = int(pos["qte"]), float(pos["pru"])
                new_q = q0 + qte
                new_pru = (q0 * p0 + cout_total) / new_q
                state["positions"][tk] = {"qte": new_q, "pru": round(new_pru, 4), "nom": NOMS_VALEURS.get(tk, tk)}
            else:
                state["positions"][tk] = {"qte": qte, "pru": round(cout_total / qte, 4), "nom": NOMS_VALEURS.get(tk, tk)}

            trades.append({
                "date": date_ref.isoformat(),
                "sens": "ACHAT",
                "ticker": tk,
                "nom": NOMS_VALEURS.get(tk, tk),
                "qte": qte,
                "prix": round(fill_price, 4),
                "brut": round(brut, 2),
                "frais": fee,
                "ttf": ttf,
                "net": round(-cout_total, 2),
                "pnl_eur": None,
                "motif": o.get("motif", "Ordre limite"),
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

            trades.append({
                "date": date_ref.isoformat(),
                "sens": "VENTE",
                "ticker": tk,
                "nom": NOMS_VALEURS.get(tk, tk),
                "qte": qte,
                "prix": round(fill_price, 4),
                "brut": round(brut, 2),
                "frais": fee,
                "ttf": 0.0,
                "net": round(net_recu, 2),
                "pnl_eur": pnl,
                "motif": o.get("motif", "Prise de profit / Arbitrage"),
            })

    state["pending_orders"] = restants


def crediter_dividendes_du_jour(state: dict, market: dict[str, dict], date_ref: date, trades: list[dict]) -> None:
    for tk, pos in state["positions"].items():
        m = market.get(tk)
        if not m or m["div_today"] <= 0:
            continue
        qte = int(pos["qte"])
        montant = round(qte * m["div_today"], 2)
        if montant > 0:
            state["cash"] = round(state["cash"] + montant, 2)
            state["total_dividends"] = round(state["total_dividends"] + montant, 2)
            trades.append({
                "date": date_ref.isoformat(),
                "sens": "DIVIDENDE",
                "ticker": tk,
                "nom": NOMS_VALEURS.get(tk, tk),
                "qte": qte,
                "prix": round(m["div_today"], 4),
                "brut": montant,
                "frais": 0.0,
                "ttf": 0.0,
                "net": montant,
                "pnl_eur": montant,
                "motif": "Détachement dividende PEA",
            })


def generer_ordres_prochaine_seance(
    state: dict,
    market: dict[str, dict],
    fond_map: dict[str, dict],
    mc_map: dict[str, dict],
    vix_val: float | None,
    date_ref: date,
) -> list[dict]:
    """
    Applique 100 % des règles Tryhard Safe V52 pour poser les ordres limites de la prochaine séance :
      - Ventes / Allègements sur positions détenues (cassure MM200 >= 3j ou RSI >= 70 / surpondération R1)
      - Achats S1 (ou S2 si VIX >= 22) sur ETF et actions A/B/C en tendance > MM200,
        triés par Sniper > Pareto > Fusée > RSI, dans la limite des plafonds et du cash libre.
    """
    mode_safe_s2 = bool(vix_val is not None and vix_val >= VIX_SEUIL_SAFE)
    valo_titres = sum(int(p["qte"]) * market[tk]["cours"] for tk, p in state["positions"].items() if tk in market)
    total_pea = valo_titres + state["cash"]
    if total_pea <= 0:
        return []

    exp_date = (date_ref + timedelta(days=VALIDITE_ORDRE_JOURS)).isoformat()
    nouveaux_ordres: list[dict] = []

    # 1. VENTES / ALLÈGEMENTS sur lignes détenues
    for tk, pos in state["positions"].items():
        m = market.get(tk)
        if not m:
            continue
        qte = int(pos["qte"])
        if qte <= 0:
            continue
        cours = m["cours"]
        valo = qte * cours
        poids = valo / total_pea * 100.0
        _, _, plafond_pct = profil_risque(tk)
        is_etf = tk in ETF_TICKERS

        # Cassure durable sous MM200 (>= 3 jours et -2 %) -> sortie sur rebond S1/P/R1 (ou cours si -6 %)
        if m["ecart_mm200"] < -2.0 and m["jours_sous_mm200"] >= 3:
            if m["ecart_mm200"] <= -6.0:
                px_v = round(cours * 0.998, 3 if cours < 10 else 2)
                motif_v = f"Stop tendance MM200 ({m['ecart_mm200']:+.1f} %, {m['jours_sous_mm200']}j)"
            else:
                paliers = [lvl for lvl in (m["s1"], m["pivot"], m["r1"]) if lvl > cours * 1.003]
                px_v = round(paliers[0] if paliers else cours * 1.01, 3 if cours < 10 else 2)
                motif_v = f"Arbitrage sous MM200 ({m['ecart_mm200']:+.1f} %, rebond)"
            nouveaux_ordres.append({
                "sens": "VENTE", "ticker": tk, "nom": NOMS_VALEURS.get(tk, tk),
                "qte": qte, "prix_limite": px_v, "montant": round(qte * px_v, 2),
                "expiration": exp_date, "motif": motif_v,
            })
            continue

        # Allègement 25 % si surchauffe RSI >= 70 (actions) ou surpondération > plafond proche R1
        surpond = poids > plafond_pct
        if (m["rsi"] >= 70.0 and not is_etf) or (surpond and cours >= m["r1"] * 0.99):
            q_all = max(1, int(round(qte * 0.25)))
            px_v = round(max(cours, m["r1"]), 3 if cours < 10 else 2)
            motif_v = f"Allègement 25 % ({'poids ' + str(round(poids,1)) + '%' if surpond else 'RSI ' + str(m['rsi'])})"
            nouveaux_ordres.append({
                "sens": "VENTE", "ticker": tk, "nom": NOMS_VALEURS.get(tk, tk),
                "qte": q_all, "prix_limite": px_v, "montant": round(q_all * px_v, 2),
                "expiration": exp_date, "motif": motif_v,
            })

    # 2. ACHATS S1 / S2 sur l'univers PEA (tendance saine > MM200, qualité != D)
    candidats = []
    for tk in UNIVERS_PEA:
        if tk not in market:
            continue
        # Évite de dupliquer CW8 et WPEA sur le même indice (privilégie WPEA.PA en live)
        if tk == "CW8.PA":
            continue
        m = market[tk]
        cours = m["cours"]
        if m["ecart_mm200"] <= 0:
            continue  # Verrou anti-couteau qui tombe

        is_etf = tk in ETF_TICKERS
        f_info = fond_map.get(tk) or {}
        fact_f = 1.0 if is_etf else float(f_info.get("facteur_tranche", 1.0))
        if fact_f <= 0.0:
            continue  # Note D bloquée à l'achat

        pos = state["positions"].get(tk)
        valo_act = (int(pos["qte"]) * cours) if pos else 0.0
        poids_act = valo_act / total_pea * 100.0
        cat_lbl, bud_cible, plafond_pct = profil_risque(tk)
        if poids_act >= plafond_pct - 0.3:
            continue

        rsi_cap = 62.0 if mode_safe_s2 else 68.0
        sniper = m["signal_sniper"]
        renfort_etf = is_etf and m["ecart_mm200"] <= 1.5 and m["rsi"] <= 42.0
        appui_s1 = (m["s1"] * 0.985 <= cours <= m["s1"] * 1.015) and m["rsi"] < rsi_cap
        appui_s2 = (m["s2"] * 0.985 <= cours <= m["s2"] * 1.02) and m["rsi"] < 65.0

        # Aussi : déploiement initial discipliné sur ETF Cœur si cash > 70 % du PEA
        deploiement_etf = is_etf and tk in ETF_COEUR and (state["cash"] / total_pea) > 0.70 and m["rsi"] < 65.0

        if not (sniper or renfort_etf or appui_s1 or appui_s2 or deploiement_etf):
            continue

        mc = mc_map.get(tk) or {}
        niv = "S2" if (mode_safe_s2 or appui_s2) else "S1"
        piv_brut = m["s2"] if niv == "S2" else m["s1"]
        marge = 0.004 if piv_brut < 10.0 else 0.01
        dec = 3 if piv_brut < 10.0 else 2
        px_lim = round(min(cours, piv_brut + marge), dec)
        if px_lim <= 0:
            continue

        if sniper:
            motif = f"Sniper Fibo 61,8 % ({niv})"
        elif renfort_etf:
            motif = f"Renfort ETF MM200 ({niv})"
        elif deploiement_etf and not (appui_s1 or appui_s2):
            motif = f"Déploiement ETF Cœur ({niv})"
        else:
            motif = f"Appui {niv} (RSI {m['rsi']:.0f})"

        candidats.append({
            "ticker": tk,
            "sniper": sniper,
            "pareto": bool(mc.get("pareto_optimal")),
            "fusee": bool(mc.get("est_fusee")),
            "rsi": m["rsi"],
            "prix_limite": px_lim,
            "bud_cible": round(bud_cible * fact_f, 2),
            "plafond_pct": plafond_pct,
            "valo_act": valo_act,
            "motif": motif,
            "niveau": niv,
            "cat_lbl": cat_lbl,
        })

    # Tri identique à main.py V52 : Sniper > Pareto > Fusée > RSI bas
    candidats.sort(key=lambda c: (
        0 if c["sniper"] else 1,
        0 if c["pareto"] else 1,
        0 if c["fusee"] else 1,
        c["rsi"],
    ))

    cash_dispo = float(state["cash"])
    nb_achats = 0
    for c in candidats:
        if nb_achats >= MAX_ORDRES_ACHAT_SIMULTANES:
            break
        marge_plaf = max(0.0, (c["plafond_pct"] / 100.0) * total_pea - c["valo_act"])
        # Garde une petite réserve de 1 % pour couvrir courtage + TTF
        bud_eff = min(c["bud_cible"], cash_dispo * 0.99, marge_plaf)
        qte = int(bud_eff // c["prix_limite"])
        if qte < 1:
            continue
        montant = round(qte * c["prix_limite"], 2)
        cash_dispo -= montant * 1.006
        nb_achats += 1
        nouveaux_ordres.append({
            "sens": "ACHAT",
            "ticker": c["ticker"],
            "nom": NOMS_VALEURS.get(c["ticker"], c["ticker"]),
            "qte": qte,
            "prix_limite": c["prix_limite"],
            "montant": montant,
            "expiration": exp_date,
            "motif": c["motif"],
            "niveau": c["niveau"],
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
    date_ref = max(set(dates_bars), key=dates_bars.count)
    date_iso = date_ref.isoformat()

    fond_map = charger_ou_maj_fondamentaux(date_ref, force=refresh_quant)
    mc_map = charger_ou_maj_mc_pareto(date_ref, fond_map, force=refresh_quant)

    os.makedirs(DATA_DIR, exist_ok=True)
    if reset or not os.path.exists(PORTFOLIO_FILE):
        state = creer_etat_initial(date_ref, market[BENCHMARK_WORLD]["cours"], market[BENCHMARK_CAC]["cours"])
        equity = []
        trades = []
        print(f"🆕 Portefeuille virtuel initialisé à {CAPITAL_INITIAL:,.2f} € ({date_iso}).")
    else:
        state = charger_json(PORTFOLIO_FILE, None)
        equity = charger_json(EQUITY_FILE, [])
        trades = charger_json(TRADES_FILE, [])

    deja_traite = (state.get("last_date") == date_iso)
    if not deja_traite:
        # 1. Exécute les ordres limites de la veille sur la bougie du jour
        if state.get("last_date") is not None:
            executer_ordres_du_jour(state, market, date_ref, trades)
            crediter_dividendes_du_jour(state, market, date_ref, trades)

        # 2. Pose les nouveaux ordres limites pour la séance suivante
        state["pending_orders"] = generer_ordres_prochaine_seance(
            state, market, fond_map, mc_map, vix_val, date_ref,
        )
        state["last_date"] = date_iso
    else:
        print(f"ℹ Séance {date_iso} déjà enregistrée — rafraîchissement du tableau de bord uniquement.")

    # 3. Valorisation & Benchmarks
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
            "ticker": tk,
            "nom": NOMS_VALEURS.get(tk, tk),
            "is_etf": tk in ETF_TICKERS,
            "qte": qte,
            "pru": round(pru, 3 if pru < 10 else 2),
            "cours": round(cours, 3 if cours < 10 else 2),
            "var_jour": m["var_jour"],
            "valo": valo,
            "latent_eur": lat_eur,
            "latent_pct": lat_pct,
            "rsi": m["rsi"],
            "ecart_mm200": m["ecart_mm200"],
            "fond_note": "ETF" if tk in ETF_TICKERS else f_i.get("note", "—"),
            "pareto": bool(mc.get("pareto_optimal")),
            "fusee": bool(mc.get("est_fusee")),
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

    # Mise à jour courbe d'équité (1 point par séance)
    point = {
        "date": date_iso,
        "bot_eur": total_pea,
        "bot_pct": bot_pct,
        "world_eur": world_eur,
        "world_pct": world_pct,
        "cac_eur": cac_eur,
        "cac_pct": cac_pct,
        "cash_pct": cash_pct,
        "vix": vix_val,
        "mode": "SAFE_S2" if (vix_val is not None and vix_val >= VIX_SEUIL_SAFE) else "STD_S1",
    }
    equity = [e for e in equity if e.get("date") != date_iso]
    equity.append(point)
    equity.sort(key=lambda e: e["date"])

    # Recalcule le drawdown courant & max sur l'historique live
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
            **o,
            "cours": round(cours, 3 if cours < 10 else 2),
            "ecart_pct": ecart,
            "proba_mc": evaluer_proba_mc(o["prix_limite"], o["sens"], mc),
            "pareto": bool(mc.get("pareto_optimal")),
            "fusee": bool(mc.get("est_fusee")),
        })

    win_rate = round((state["nb_wins"] / state["nb_closed"] * 100.0), 1) if state["nb_closed"] > 0 else None
    dashboard = {
        "version": VERSION,
        "updated_at": now.isoformat(timespec="seconds"),
        "last_date": date_iso,
        "start_date": state["start_date"],
        "nb_sessions": len(equity),
        "kpi": {
            "capital_initial": CAPITAL_INITIAL,
            "total_pea": total_pea,
            "bot_pct": bot_pct,
            "world_eur": world_eur,
            "world_pct": world_pct,
            "cac_eur": cac_eur,
            "cac_pct": cac_pct,
            "alpha_world_pct": round(bot_pct - world_pct, 2),
            "alpha_cac_pct": round(bot_pct - cac_pct, 2),
            "cash": round(state["cash"], 2),
            "cash_pct": cash_pct,
            "cash_engage": cash_engage,
            "cash_libre": cash_libre,
            "max_dd_pct": round(max_dd_bot, 2),
            "total_fees": state["total_fees"],
            "total_ttf": state["total_ttf"],
            "total_dividends": state["total_dividends"],
            "realized_pnl": state["realized_pnl"],
            "nb_trades": state["nb_trades"],
            "win_rate_pct": win_rate,
            "vix": vix_val,
            "vix_txt": vix_txt,
            "mode_safe_s2": bool(vix_val is not None and vix_val >= VIX_SEUIL_SAFE),
        },
        "positions": pos_rows,
        "pending_orders": orders_view,
        "recent_trades": list(reversed(trades[-40:])),
        "equity_curve": equity,
    }

    sauvegarder_json(PORTFOLIO_FILE, state)
    sauvegarder_json(EQUITY_FILE, equity)
    sauvegarder_json(TRADES_FILE, trades)
    sauvegarder_json(DASHBOARD_FILE, dashboard)

    print(
        f"✅ Séance {date_iso} terminée : PEA Virtuel {total_pea:,.2f} € ({bot_pct:+.2f} %) | "
        f"World {world_pct:+.2f} % | CAC {cac_pct:+.2f} % | "
        f"{len(pos_rows)} positions | {len(orders_view)} ordres en carnet."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Moteur Paper Trading PEA 150 000 € (Tryhard Safe V52)")
    parser.add_argument("--reset", action="store_true", help="Réinitialise le PEA virtuel à 150 000 €")
    parser.add_argument("--refresh-quant", action="store_true", help="Force le recalcul des caches Fondamentaux & Monte-Carlo/Pareto")
    args = parser.parse_args()
    return run_paper_session(reset=args.reset, refresh_quant=args.refresh_quant)


if __name__ == "__main__":
    sys.exit(main())
