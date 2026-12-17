import os
import sys
import json
import asyncio
from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(CURRENT_DIR, "static")
CHARTS_DIR = os.path.join(STATIC_DIR, "charts")
HISTORY_FILE = os.path.join(CURRENT_DIR, "history", "history.json")
ASSETS_FILE = os.path.join(CURRENT_DIR, "static", "assets.json")

os.makedirs(CHARTS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)

if not os.path.exists(HISTORY_FILE):
    with open(HISTORY_FILE, "w") as f:
        json.dump([], f)

from engine import run_full_analysis

app = FastAPI(title="Kronos AI + DayTrader Intelligence")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

def load_history():
    try:
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return []

def save_history_item(item):
    history = load_history()
    # Remove existing entry for same job or ticker to keep clean
    history = [h for h in history if h.get("job_id") != item.get("job_id")]
    history.insert(0, item)
    history = history[:60]
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)

@app.get("/", response_class=HTMLResponse)
async def get_index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>Kronos Dashboard initializing...</h1>"

@app.get("/api/assets")
async def get_assets():
    if os.path.exists(ASSETS_FILE):
        with open(ASSETS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def _score_asset(asset: dict, q_lower: str, words: list) -> Optional[int]:
    sym = asset.get("s", "").lower()
    base_sym = sym.split(".")[0].lstrip("^")
    name = asset.get("n", "").lower()
    meta = f"{asset.get('ex', '')} {asset.get('cat', '')}".lower()

    if base_sym == q_lower or sym == q_lower:
        return 0
    if base_sym.startswith(q_lower) or sym.startswith(q_lower):
        return 1
    if name.startswith(q_lower):
        return 2
    sym_name = f"{sym} {name}"
    if all(w in sym_name for w in words):
        return 3
    full_text = f"{sym_name} {meta}"
    if all(w in full_text for w in words):
        return 4
    return None

@app.get("/api/search")
async def search_market(q: str = Query(...)):
    clean_q = q.strip()
    if not clean_q:
        return []

    # 1. Local catalog matching with relevance ranking
    q_lower = clean_q.lower()
    words = q_lower.split()
    assets = []
    if os.path.exists(ASSETS_FILE):
        try:
            with open(ASSETS_FILE, "r", encoding="utf-8") as f:
                assets = json.load(f)
        except Exception:
            pass

    scored = []
    for a in assets:
        score = _score_asset(a, q_lower, words)
        if score is not None:
            scored.append((score, a.get("idx", 999999), a))

    scored.sort(key=lambda item: (item[0], item[1]))
    results = [item[2] for item in scored[:35]]
    strong_local_matches = sum(1 for item in scored if item[0] <= 3)

    # 2. Live online lookup via Yahoo Finance search if symbol/name matches are sparse
    if strong_local_matches < 5 and len(clean_q) >= 2:
        try:
            loop = asyncio.get_event_loop()
            def fetch_yahoo(query_str):
                import urllib.request, urllib.parse
                url = f"https://query1.finance.yahoo.com/v1/finance/search?q={urllib.parse.quote(query_str)}&quotesCount=8&newsCount=0"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=2.5) as resp:
                    if resp.status == 200:
                        return json.loads(resp.read().decode("utf-8"))
                return {}

            yahoo_data = await loop.run_in_executor(None, fetch_yahoo, clean_q)
            seen_syms = {r.get("s", "").upper() for r in results}
            for q_item in yahoo_data.get("quotes", []):
                sym = q_item.get("symbol")
                if not sym or sym.upper() in seen_syms:
                    continue
                name = q_item.get("shortname") or q_item.get("longname") or sym
                exch = q_item.get("exchange", "")
                ex_label = "Groww NSE" if exch in ["NSI", "NSE"] else ("Groww BSE" if exch in ["BSE", "BSI"] else exch)
                cat = "EQUITY" if q_item.get("quoteType") == "EQUITY" else q_item.get("quoteType", "EQUITY")
                new_item = {
                    "s": sym,
                    "n": name,
                    "cat": cat,
                    "ex": ex_label,
                    "idx": len(assets) + len(scored)
                }
                score = _score_asset(new_item, q_lower, words)
                scored.append((score if score is not None else 3, new_item["idx"], new_item))
                seen_syms.add(sym.upper())

            scored.sort(key=lambda item: (item[0], item[1]))
            results = [item[2] for item in scored[:35]]
        except Exception:
            pass

    return results[:35]

@app.get("/api/history")
async def get_history():
    return load_history()

@app.get("/api/history/{job_id}")
async def get_history_detail(job_id: str):
    history = load_history()
    for item in history:
        if item.get("job_id") == job_id:
            return item
    raise HTTPException(status_code=404, detail="Forecast not found")

class ForecastRequest(BaseModel):
    ticker: str
    timeframe: str = "daily"
    model: str = "small"
    capital: float = 100000.0
    risk_pct: float = 1.0
    paths: int = 10

@app.post("/api/forecast")
async def api_forecast(req: ForecastRequest):
    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            run_full_analysis,
            req.ticker.strip().upper(),
            req.timeframe,
            req.model,
            req.capital,
            req.risk_pct,
            req.paths,
            CHARTS_DIR
        )
        save_history_item(result)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/forecast/stream")
async def api_forecast_stream(
    ticker: str = Query(...),
    timeframe: str = Query("daily"),
    model: str = Query("small"),
    capital: float = Query(100000.0),
    risk_pct: float = Query(1.0),
    paths: int = Query(10)
):
    clean_ticker = ticker.strip().upper()
    
    async def event_generator():
        queue = asyncio.Queue()
        loop = asyncio.get_event_loop()

        def push_event(data_obj):
            loop.call_soon_threadsafe(queue.put_nowait, data_obj)

        def log_cb(msg):
            print(f"[{clean_ticker}] {msg}")
            push_event({"type": "log", "message": str(msg)})

        async def worker():
            try:
                log_cb(f"Starting pipeline for {clean_ticker}...")
                result = await loop.run_in_executor(
                    None,
                    run_full_analysis,
                    clean_ticker,
                    timeframe,
                    model,
                    capital,
                    risk_pct,
                    paths,
                    CHARTS_DIR,
                    log_cb
                )
                save_history_item(result)
                push_event({"type": "complete", "data": result})
            except Exception as e:
                push_event({"type": "error", "message": str(e)})
            finally:
                push_event(None)

        task = asyncio.create_task(worker())

        yield f"data: {json.dumps({'type': 'connected', 'ticker': clean_ticker})}\n\n"

        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=2.0)
                if item is None:
                    break
                yield f"data: {json.dumps(item)}\n\n"
            except asyncio.TimeoutError:
                if task.done():
                    break
                yield ": keep-alive\n\n"

    headers = {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache, no-transform",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no"
    }
    return StreamingResponse(event_generator(), headers=headers)

# Autonomous Trading & Groww Execution Endpoints
try:
    from auto_trader import AutoTrader
    auto_trader_engine = AutoTrader()
except Exception as e:
    auto_trader_engine = None

@app.get("/api/auto/status")
async def get_auto_status():
    if not auto_trader_engine:
        return {"status": "UNAVAILABLE"}
    auto_trader_engine._load_config()
    status_file = os.path.join(CURRENT_DIR, "history", "auto_status.json")
    last_status = {}
    if os.path.exists(status_file):
        try:
            with open(status_file, "r", encoding="utf-8") as f:
                last_status = json.load(f)
        except Exception:
            pass
            
    return {
        "enabled": auto_trader_engine.enabled,
        "dry_run": auto_trader_engine.dry_run,
        "has_groww_keys": bool(auto_trader_engine.auth.api_key or auto_trader_engine.auth.access_token),
        "capital": auto_trader_engine.capital,
        "risk_pct": auto_trader_engine.risk_pct,
        "min_expectancy": auto_trader_engine.min_expectancy,
        "min_target_pct": auto_trader_engine.min_target_pct,
        "max_trades_per_day": auto_trader_engine.max_trades_per_day,
        "trades_today": auto_trader_engine.get_today_trades_count(),
        "watchlist": auto_trader_engine.watchlist,
        "last_scan": last_status
    }

@app.get("/api/auto/trades")
async def get_auto_trades():
    if not auto_trader_engine:
        return []
    return auto_trader_engine.load_trades()

@app.post("/api/auto/scan")
async def trigger_auto_scan():
    if not auto_trader_engine:
        raise HTTPException(status_code=500, detail="AutoTrader engine not loaded")
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, auto_trader_engine.run_scan)
    return result

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8080, log_level="info")
