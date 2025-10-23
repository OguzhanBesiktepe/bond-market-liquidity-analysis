# bond_liquidity_analysis.py
import os
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from sqlalchemy import create_engine, text
from datetime import date, timedelta

# ----------------------------
# Config: pick realistic bond ETFs across different categories
# ----------------------------
TICKERS = [
    # Core Bond ETFs
    "AGG",     # iShares Core U.S. Aggregate Bond ETF
    "BND",     # Vanguard Total Bond Market ETF
    "GOVT",    # iShares U.S. Treasury Bond ETF
    
    # Corporate Bonds
    "LQD",     # iShares iBoxx $ Investment Grade Corporate Bond ETF
    "VCIT",    # Vanguard Intermediate-Term Corporate Bond ETF
    "VCSH",    # Vanguard Short-Term Corporate Bond ETF
    
    # Treasury Bonds
    "TLT",     # iShares 20+ Year Treasury Bond ETF
    "IEF",     # iShares 7-10 Year Treasury Bond ETF
    "SHY",     # iShares 1-3 Year Treasury Bond ETF
    
    # International Bonds
    "BNDX",    # Vanguard Total International Bond ETF
    "EMB",     # iShares JP Morgan USD Emerging Markets Bond ETF

]  # Added most popular ETFs across different bond categories
END = date.today()
START = END - timedelta(days=365)  # last ~1 year

DB_PATH = "finance.db"
PRICES_TABLE = "prices"
RETURNS_TABLE = "returns"

# ----------------------------
# 1) Download real market data
# ----------------------------
print(f"Downloading prices for {TICKERS} from {START} to {END} ...")
raw = yf.download(TICKERS, start=START.isoformat(), end=END.isoformat(), group_by='ticker', auto_adjust=False, progress=False)

# Normalize into long format: one row per (Date, Ticker)
frames = []
for t in TICKERS:
    df = raw[t].copy()
    df["Ticker"] = t
    df = df.reset_index().rename(columns=str)  # ensure simple column names
    # Keep standard columns
    df = df[["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume", "Ticker"]]
    frames.append(df)

prices_df = pd.concat(frames, ignore_index=True).dropna(subset=["Close"])
prices_df["Date"] = pd.to_datetime(prices_df["Date"])

# ----------------------------
# 2) Save to SQLite
# ----------------------------
engine = create_engine(f"sqlite:///{DB_PATH}")
with engine.begin() as conn:
    prices_df.to_sql(PRICES_TABLE, conn, if_exists="replace", index=False)

print(f"✅ Saved {len(prices_df):,} rows to {DB_PATH}:{PRICES_TABLE}")

# ----------------------------
# 3) Example SQL queries (pure SQL in SQLite)
# ----------------------------
def run_sql(q: str) -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql(text(q), conn)

# a) Average close by ticker
avg_close = run_sql(f"""
SELECT Ticker, ROUND(AVG([Close]), 4) AS avg_close
FROM {PRICES_TABLE}
GROUP BY Ticker
ORDER BY avg_close DESC;
""")
print("\nAverage Close by Ticker (SQL):")
print(avg_close)

# b) Top 3 highest average volume (proxy for liquidity)
avg_volume = run_sql(f"""
SELECT Ticker, ROUND(AVG([Volume]), 0) AS avg_volume
FROM {PRICES_TABLE}
GROUP BY Ticker
ORDER BY avg_volume DESC
LIMIT 3;
""")
print("\nTop 3 by Avg Volume (SQL):")
print(avg_volume)

# c) Most recent close per ticker (sanity check)
latest_close = run_sql(f"""
WITH latest AS (
  SELECT Ticker, MAX(Date) AS max_date
  FROM {PRICES_TABLE}
  GROUP BY Ticker
)
SELECT p.Ticker, p.Date, p.[Close] AS last_close
FROM {PRICES_TABLE} p
JOIN latest l
  ON p.Ticker = l.Ticker AND p.Date = l.max_date
ORDER BY p.Ticker;
""")
print("\nLatest Close (SQL):")
print(latest_close)

# ----------------------------
# 4) Compute daily returns (pandas) and store to SQL
# ----------------------------
returns_df = (
    prices_df
    .sort_values(["Ticker", "Date"])
    .assign(Return=lambda d: d.groupby("Ticker")["Adj Close"].pct_change())
    .dropna(subset=["Return"])
    [["Date", "Ticker", "Return"]]
)
with engine.begin() as conn:
    returns_df.to_sql(RETURNS_TABLE, conn, if_exists="replace", index=False)
print(f"\n✅ Saved {len(returns_df):,} rows to {DB_PATH}:{RETURNS_TABLE}")

# Example: average absolute daily move (simple volatility proxy) via SQL
avg_abs_move = run_sql(f"""
SELECT Ticker, ROUND(AVG(ABS(Return))*100.0, 3) AS avg_abs_return_pct
FROM {RETURNS_TABLE}
GROUP BY Ticker
ORDER BY avg_abs_return_pct DESC;
""")
print("\nAvg Absolute Daily Return % (SQL):")
print(avg_abs_move)

# ----------------------------
# 5) Charts (matplotlib)
# ----------------------------
os.makedirs("charts", exist_ok=True)

# a) Price trend (Adj Close) for all tickers
pivot_prices = prices_df.pivot(index="Date", columns="Ticker", values="Adj Close").dropna(how="all")
plt.figure(figsize=(10, 5))
pivot_prices.plot(ax=plt.gca(), legend=True)
plt.title("Bond ETFs: Adjusted Close (last ~1 year)")
plt.xlabel("Date")
plt.ylabel("Adj Close")
plt.tight_layout()
plt.savefig("charts/bond_etf_adjclose.png", dpi=150)
plt.close()
print("📈 Saved charts/bond_etf_adjclose.png")

# b) Correlation heatmap of daily returns
pivot_returns = returns_df.pivot(index="Date", columns="Ticker", values="Return").dropna(how="any")
corr = pivot_returns.corr()

plt.figure(figsize=(6, 5))
im = plt.imshow(corr.values, interpolation="nearest")
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
plt.yticks(range(len(corr.index)), corr.index)
plt.colorbar(im, fraction=0.046, pad=0.04)
plt.title("Correlation of Daily Returns")
plt.tight_layout()
plt.savefig("charts/bond_etf_correlations.png", dpi=150)
plt.close()
print("📊 Saved charts/bond_etf_correlations.png")

# c) Bar chart of average daily trading volume
avg_volume_data = run_sql(f"""
    SELECT Ticker, ROUND(AVG([Volume])/1000000.0, 2) AS avg_volume_millions
    FROM {PRICES_TABLE}
    GROUP BY Ticker
    ORDER BY avg_volume_millions DESC;
""")

plt.figure(figsize=(12, 6))
bars = plt.bar(avg_volume_data['Ticker'], avg_volume_data['avg_volume_millions'])
plt.title('Average Daily Trading Volume by ETF')
plt.xlabel('ETF Ticker')
plt.ylabel('Average Daily Volume (Millions of Shares)')
plt.xticks(rotation=45, ha='right')

# Add value labels on top of each bar
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.1f}M',
             ha='center', va='bottom')

plt.tight_layout()
plt.savefig("charts/bond_etf_volume_bar.png", dpi=150)
plt.close()
print("📊 Saved charts/bond_etf_volume_bar.png")

# d) Pie chart of market share based on trading volume
total_volume_data = run_sql(f"""
    SELECT Ticker, ROUND(SUM([Volume])/1000000.0, 2) AS total_volume_millions
    FROM {PRICES_TABLE}
    GROUP BY Ticker
    ORDER BY total_volume_millions DESC;
""")

plt.figure(figsize=(10, 8))
plt.pie(total_volume_data['total_volume_millions'], 
        labels=total_volume_data['Ticker'],
        autopct='%1.1f%%',
        startangle=90)
plt.title('Market Share by Trading Volume')
plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle

plt.savefig("charts/bond_etf_volume_pie.png", dpi=150)
plt.close()
print("📊 Saved charts/bond_etf_volume_pie.png")

print("\nAll done! Explore:")
print(f"- Database: {DB_PATH} (tables: {PRICES_TABLE}, {RETURNS_TABLE})")
print("- Charts: charts/bond_etf_adjclose.png, charts/bond_etf_correlations.png")