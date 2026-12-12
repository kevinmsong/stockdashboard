# stockdashboard

Streamlit stock terminal: major US indices, sector ETFs, ETF charts with technical indicators, fundamentals, and NewsAPI headlines tagged with TextBlob sentiment.

> For education only; not financial advice.

Status: prototype, single file (`stockdashboard.py`). A sibling FX terminal built on the same stack is [fxdashboard](https://github.com/kevinmsong/fxdashboard).

## Features

- Market overview for S&P 500, Dow Jones, Nasdaq, and Russell 2000 (Yahoo Finance via yfinance)
- Market breadth widgets: S&P 500 RSI (14), VIX, 10Y Treasury yield (`^TNX`)
- Sector performance treemap and rankings for the 11 SPDR sector ETFs (XLK, XLF, XLV, XLY, XLP, XLE, XLB, XLI, XLU, XLRE, XLC)
- ETF analysis for popular tickers (SPY, QQQ, DIA, IWM, VTI, VOO, VEA, VWO, AGG, GLD)
- Candlestick charts with EMA-20, Bollinger Bands (20, 2), volume, and RSI (14) with 30/50/70 guide lines (ta + Plotly)
- Fund metrics: market cap / assets, P/E, forward P/E, dividend yield, beta, 52-week change
- Market and ticker-related news via NewsAPI, with TextBlob sentiment labeling

## Data and how it works

- **All price data are 1-minute intraday bars for the current or most recent trading session.** Every price request uses `history(period='1d', interval='1m')` (VIX and the 10Y yield use `yf.download(..., period="1d", interval="1m")`). No chart or price widget uses daily or multi-day history.
- The percentage shown under each index is the change between the last two 1-minute closes, not the change from the previous day's close.
- Sector "Return" is the change from the first to the last 1-minute close of the session (an intraday move, not a daily return versus the prior close). Treemap tiles are sized by the absolute return and colored by the return on a red-to-green scale (relative to the other sectors; no fixed zero midpoint). The rankings table colors returns green if positive and red otherwise.
- The ETF chart plots candlesticks, EMA-20, Bollinger Bands, volume bars, and RSI, all computed on the 1-minute bars (so "EMA-20" is a 20-minute average). SMA-20 and MACD are computed in code but not plotted. The side panel shows the latest RSI, the last bar's volume, and "Volatility" (rolling 20-bar standard deviation of 1-minute returns).
- Fund metrics come from yfinance `Ticker.info`; fields Yahoo does not provide show as N/A.
- News: NewsAPI `get_everything` (English, newest first, 30 articles per request). Each headline plus description is scored with TextBlob polarity and tagged positive (> 0.1), negative (< -0.1), or neutral. In the news section, up to 5 articles with |polarity| > 0.2 are listed under "Market Analysis" and up to 10 others under "Latest Market News"; this split is by sentiment strength only.

## Requirements

See `requirements.txt` (pinned versions of streamlit, pandas, numpy, yfinance, plotly, textblob, newsapi-python, ta, python-dateutil, and pytz). It also pins scikit-learn, matplotlib, and seaborn, which the app does not import; you can skip them.

**Python version:** use Python 3.12 or earlier (3.10-3.12 recommended). The pinned numpy 1.26.0, pandas 2.2.0, scikit-learn 1.4.0, and matplotlib 3.8.0 have no wheels for Python 3.13 or later, so `pip install -r requirements.txt` on 3.13+ falls back to source builds and fails.

## Setup

1. Clone the repo and create a virtual environment with Python 3.12 (or 3.10/3.11).

```bash
# macOS / Linux
python3.12 -m venv .venv
source .venv/bin/activate
```

```powershell
# Windows (PowerShell)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Obtain a [NewsAPI](https://newsapi.org/) key and set it as the `NEWS_API_KEY` environment variable. The app reads that variable at startup and stops with an error if it is missing.

```bash
export NEWS_API_KEY=your_newsapi_key_here
```

```powershell
$env:NEWS_API_KEY = "your_newsapi_key_here"
```

You can copy `.env.example` to `.env`, put the key on the `NEWS_API_KEY=` line, and load it before launch (`set -a && source .env && set +a`). `.env` is gitignored — do not commit it.

## Usage

```bash
streamlit run stockdashboard.py
```

The UI opens in wide layout with market overview, sector performance, ETF analysis, and news sections.

## Limitations and known issues

- **NewsAPI limits.** Each page load makes up to two NewsAPI requests (general market news and news for the selected ETF). NewsAPI's free Developer plan has a daily request cap and is intended for development use only; see [NewsAPI pricing](https://newsapi.org/pricing). When requests fail, the news panels show an error or "No news articles available".
- **No caching.** None of the yfinance or NewsAPI calls are cached (`st.cache_data` is not used), so every Streamlit rerun, including choosing a different ETF, refetches 19 Yahoo Finance price series (plus a `Ticker.info` lookup for most of them) and both NewsAPI queries. This is slow and can hit Yahoo or NewsAPI rate limits.
- **Intraday only.** See "Data and how it works": the index change is a last-minute change and sector returns are intraday. Outside market hours yfinance typically returns the most recent session.
- **Empty-data crash.** When yfinance returns no rows for a symbol, `StockAnalyzer.get_market_data` returns one value but callers unpack two, which raises an error. In the market overview and ETF sections this is not caught, so a failed Yahoo request can stop the page.
- **News ages.** Article times from NewsAPI are UTC but are compared with local time, so "Xh ago" labels can be off by your UTC offset.
- Sentiment is TextBlob lexicon polarity on headline text; it is a rough tag, not a market signal.
- **Legacy pinned versions.** `requirements.txt` pins early-2024 releases (streamlit 1.31.0, pandas 2.2.0, numpy 1.26.0, yfinance 0.2.36). numpy 1.26.0, pandas 2.2.0, scikit-learn 1.4.0, and matplotlib 3.8.0 have no wheels for Python 3.13+, so the pinned set does not install on Python 3.13 or later. yfinance in particular depends on Yahoo's unofficial endpoints; if price requests come back empty, upgrading yfinance (`pip install -U yfinance`) may be needed.

## Notes

- Price and volume data come from Yahoo Finance (`yfinance`).
- Do not commit live NewsAPI keys; rotate any key that was previously hardcoded in source.

## License

Released under the [MIT License](LICENSE).
