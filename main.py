import argparse
import io
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
import cvxpy as cp
import matplotlib.pyplot as plt

try:
    import streamlit as st
    STREAMLIT_AVAILABLE = True
except ImportError:
    st = None
    STREAMLIT_AVAILABLE = False


RISK_FREE_RATE_DEFAULT = 0.03
YEARS_OF_DATA_DEFAULT = 3
DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]


# ---------- Utility helpers ----------

def clean_weights(weights, tol=1e-6):
    """
    Remove tiny numerical noise from weights so that -0.00% etc. don't appear.
    """
    w = np.array(weights, dtype=float)
    w[np.abs(w) < tol] = 0.0
    return w


# ---------- Data download / processing ----------

def download_price_data(tickers, years=3):
    """
    Download historical price data from Yahoo Finance.

    Uses auto_adjust=False so that 'Adj Close' is available
    (same behaviour as older yfinance versions, no FutureWarning).
    """
    end = datetime.today()
    start = end - timedelta(days=365 * years)

    # Explicitly set auto_adjust=False to avoid FutureWarning and get 'Adj Close'
    data = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False)

    # Try to get adjusted close; if not available, fall back to Close
    try:
        price_data = data["Adj Close"]
    except KeyError:
        price_data = data["Close"]
        print("Warning: 'Adj Close' not available, using 'Close' instead")

    # If only one ticker, yfinance may return a Series
    if isinstance(price_data, pd.Series):
        price_data = price_data.to_frame()

    # Drop rows with any missing values
    return price_data.dropna()


def compute_returns(price_df, assume_price_data=True):
    """
    From price or return data, compute:
      - returns DataFrame
      - annualised mean returns (mu)
      - annualised covariance matrix (cov)
      - list of tickers
    """
    if assume_price_data:
        # Log returns from prices
        returns = np.log(price_df / price_df.shift(1)).dropna()
    else:
        # Already returns
        returns = price_df.copy().dropna()

    mean_daily_returns = returns.mean()
    cov_daily_returns = returns.cov()

    # Annualise (252 trading days)
    mean_annual = mean_daily_returns * 252
    cov_annual = cov_daily_returns * 252

    return returns, mean_annual.values, cov_annual.values, list(returns.columns)


# ---------- Optimisation routines ----------

def max_sharpe_portfolio(mu, cov, rf):
    """
    Maximise excess return (mu - rf) subject to:
      - sum(w) = 1
      - w >= 0 (no short selling)
    Note: This is a simple linear formulation; Sharpe ratio is
    computed later via portfolio_stats.
    """
    n = len(mu)
    w = cp.Variable(n)
    excess_return = (mu - rf)

    constraints = [cp.sum(w) == 1, w >= 0]

    objective = cp.Maximize(excess_return @ w)
    problem = cp.Problem(objective, constraints)
    problem.solve()

    return w.value


def min_variance_portfolio(mu, cov):
    """
    Minimise portfolio variance subject to:
      - sum(w) = 1
      - w >= 0
    """
    n = len(mu)
    w = cp.Variable(n)

    risk = cp.quad_form(w, cov)
    constraints = [cp.sum(w) == 1, w >= 0]

    problem = cp.Problem(cp.Minimize(risk), constraints)
    problem.solve()

    return w.value


def efficient_frontier(mu, cov, num_points=50):
    """
    Compute efficient frontier (non-negative weights, fully invested).
    Returns:
      - frontier_risks (std dev)
      - frontier_returns
    """
    n = len(mu)
    w = cp.Variable(n)

    target_returns = np.linspace(mu.min(), mu.max(), num_points)
    frontier_returns = []
    frontier_risks = []

    for r_target in target_returns:
        constraints = [cp.sum(w) == 1, w >= 0, mu @ w >= r_target]
        risk = cp.quad_form(w, cov)
        problem = cp.Problem(cp.Minimize(risk), constraints)
        problem.solve()

        if w.value is not None:
            w_clean = clean_weights(w.value)
            var = float(w_clean.T @ cov @ w_clean)
            frontier_returns.append(float(mu @ w_clean))
            frontier_risks.append(np.sqrt(var))

    return np.array(frontier_risks), np.array(frontier_returns)


# ---------- Portfolio stats / printing / plotting ----------

def portfolio_stats(weights, mu, cov, rf):
    """
    Given weights, annualised mu, cov, and risk-free rate rf,
    return (expected return, volatility, Sharpe ratio).
    """
    w = clean_weights(weights)
    port_ret = float(w @ mu)
    port_var = float(w.T @ cov @ w)
    port_vol = np.sqrt(port_var)
    sharpe = (port_ret - rf) / port_vol if port_vol > 0 else np.nan
    return port_ret, port_vol, sharpe


def print_portfolio(weights, tickers, mu, cov, rf, title="Portfolio"):
    """
    Pretty-print portfolio weights and stats.
    """
    w_clean = clean_weights(weights)
    port_ret, port_vol, sharpe = portfolio_stats(w_clean, mu, cov, rf)

    print("\n===========================")
    print(title)
    print("===========================")
    for t, w in zip(tickers, w_clean):
        print(f"{t:6s}: {w*100:6.2f}%")

    print("\nStats (Annualised):")
    print(f"Expected Return : {port_ret*100:6.2f}%")
    print(f"Volatility      : {port_vol*100:6.2f}%")
    print(f"Sharpe Ratio    : {sharpe:6.2f}")
    print("===========================\n")


def plot_efficient_frontier(risks, rets, mu, cov, w_sharpe, w_min_var, show=True, save_path=None):
    w_sharpe_c = clean_weights(w_sharpe)
    w_min_var_c = clean_weights(w_min_var)

    ret_sharpe, vol_sharpe, _ = portfolio_stats(w_sharpe_c, mu, cov, 0)
    ret_min, vol_min, _ = portfolio_stats(w_min_var_c, mu, cov, 0)

    plt.figure(figsize=(8, 5))
    plt.scatter(risks, rets, label="Efficient Frontier", alpha=0.6)
    plt.scatter([vol_sharpe], [ret_sharpe], marker="*", s=200, label="Max Sharpe")
    plt.scatter([vol_min], [ret_min], marker="o", s=150, label="Min Variance")
    plt.xlabel("Volatility (Std Dev)")
    plt.ylabel("Expected Return")
    plt.title("Efficient Frontier")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    plt.close()


def generate_html_report(
    tickers,
    mu,
    cov,
    rf,
    w_sharpe,
    w_min_var,
    risks,
    rets,
    frontier_image_path=None,
):
    """
    Generate an HTML string summarising portfolio optimisation results.
    """
    w_sharpe_c = clean_weights(w_sharpe)
    w_min_var_c = clean_weights(w_min_var)

    ret_s, vol_s, sharpe_s = portfolio_stats(w_sharpe_c, mu, cov, rf)
    ret_m, vol_m, sharpe_m = portfolio_stats(w_min_var_c, mu, cov, rf)

    rows = []
    for t, ws, wm in zip(tickers, w_sharpe_c, w_min_var_c):
        rows.append(
            f"<tr><td>{t}</td><td>{ws*100:5.2f}%</td><td>{wm*100:5.2f}%</td></tr>"
        )
    table_html = "\n".join(rows)

    img_tag = (
        f'<img src="{frontier_image_path}" alt="Efficient Frontier" style="max-width:600px;">'
        if frontier_image_path
        else ""
    )

    html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Portfolio Optimisation Report</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 20px; }}
h1, h2 {{ color: #333; }}
table {{ border-collapse: collapse; width: 80%; margin-bottom: 20px; }}
th, td {{ border: 1px solid #999; padding: 8px; text-align: center; }}
th {{ background-color: #eee; }}
</style>
</head>
<body>
<h1>Portfolio Optimisation Report</h1>
<p><b>Generated on:</b> {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
<p><b>Risk-free rate:</b> {rf*100:.2f}%</p>

<h2>Weights Comparison</h2>
<table>
<tr><th>Ticker</th><th>Max Sharpe Weight</th><th>Min Variance Weight</th></tr>
{table_html}
</table>

<h2>Max Sharpe Portfolio</h2>
<ul>
<li>Expected Return: {ret_s*100:.2f}%</li>
<li>Volatility: {vol_s*100:.2f}%</li>
<li>Sharpe Ratio: {sharpe_s:.2f}</li>
</ul>

<h2>Min Variance Portfolio</h2>
<ul>
<li>Expected Return: {ret_m*100:.2f}%</li>
<li>Volatility: {vol_m*100:.2f}%</li>
<li>Sharpe Ratio: {sharpe_m:.2f}</li>
</ul>

<h2>Efficient Frontier</h2>
{img_tag}

</body>
</html>
"""
    return html


# ---------- CSV loading ----------

def load_data_from_csv(path):
    df = pd.read_csv(path)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")
    return df


# ---------- CLI runner ----------

def run_cli(
    tickers,
    years,
    rf,
    csv_path=None,
    assume_price_data=True,
    report_path=None,
    ef_image_path="efficient_frontier.png",
):
    # 1) Data
    if csv_path:
        price_df = load_data_from_csv(csv_path)
        print(f"Loaded data from CSV: {csv_path}, shape={price_df.shape}")
    else:
        print("Downloading price data...")
        price_df = download_price_data(tickers, years)
        print("Done. Got data of shape:", price_df.shape)

    # 2) Returns, mu, cov
    _, mu, cov, tickers_used = compute_returns(price_df, assume_price_data=assume_price_data)

    # 3) Optimisation
    print("Optimising for maximum Sharpe ratio...")
    w_sharpe = max_sharpe_portfolio(mu, cov, rf)
    print_portfolio(w_sharpe, tickers_used, mu, cov, rf, title="Max Sharpe Portfolio")

    print("Optimising for minimum variance...")
    w_min_var = min_variance_portfolio(mu, cov)
    print_portfolio(w_min_var, tickers_used, mu, cov, rf, title="Minimum Variance Portfolio")

    # 4) Efficient frontier
    print("Computing efficient frontier...")
    risks, rets = efficient_frontier(mu, cov, num_points=50)
    plot_efficient_frontier(
        risks, rets, mu, cov, w_sharpe, w_min_var, show=True, save_path=ef_image_path
    )

    # 5) HTML report
    if report_path:
        html = generate_html_report(
            tickers_used, mu, cov, rf, w_sharpe, w_min_var, risks, rets,
            frontier_image_path=ef_image_path
        )
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"HTML report saved to: {report_path}")


# ---------- Streamlit app ----------

def run_streamlit_app():
    if not STREAMLIT_AVAILABLE:
        st.error("Streamlit is not installed. Please install with: `pip install streamlit`")
        return

    st.set_page_config(
        page_title="Portfolio Optimiser",
        page_icon="📊",
        layout="wide"
    )
    
    st.title("📊 Online Portfolio Optimisation")
    st.write("Mean-variance (Markowitz) portfolio optimiser with efficient frontier.")

    # --- Controls ---
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.subheader("Settings")
        data_source = st.radio("Data Source", ["Yahoo Finance (online)", "Upload CSV"])
        rf = st.slider("Risk-free rate (annual)", 0.0, 0.10, RISK_FREE_RATE_DEFAULT, 0.005)
        years = st.slider("Years of historical data (Yahoo)", 1, 10, YEARS_OF_DATA_DEFAULT)

    # Initialize session state
    if "price_df" not in st.session_state:
        st.session_state.price_df = None
    if "data_loaded" not in st.session_state:
        st.session_state.data_loaded = False

    csv_assume_price = True

    with col2:
        if data_source == "Upload CSV":
            st.subheader("Upload CSV File")
            st.write("CSV should have: rows = dates, columns = assets. Optional 'Date' column.")
            csv_assume_price = (
                st.radio("CSV contains:", ["Prices", "Returns"]) == "Prices"
            )
            uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="csv_uploader")

            if uploaded is not None:
                price_df = pd.read_csv(uploaded)
                if "Date" in price_df.columns:
                    price_df["Date"] = pd.to_datetime(price_df["Date"])
                    price_df = price_df.set_index("Date")

                st.session_state.price_df = price_df
                st.session_state.data_loaded = True
                st.success(f"Loaded CSV: {price_df.shape[0]} rows x {price_df.shape[1]} assets")
                
                # Show data preview
                st.subheader("Data Preview")
                st.dataframe(price_df.head())
                
                # Show price chart
                st.subheader("Price Chart")
                st.line_chart(price_df)

        else:  # Yahoo Finance
            st.subheader("Yahoo Finance Data")
            tickers_str = st.text_input(
                "Enter tickers (comma separated)",
                ",".join(DEFAULT_TICKERS),
                key="tickers_input"
            )
            tickers = [t.strip().upper() for t in tickers_str.split(",") if t.strip()]

            if st.button("Download Data", key="download_btn"):
                with st.spinner("Downloading data from Yahoo Finance..."):
                    price_df = download_price_data(tickers, years)
                    st.session_state.price_df = price_df
                    st.session_state.data_loaded = True
                st.success(f"Downloaded data: {price_df.shape[0]} rows x {price_df.shape[1]} assets")
                
                # Show data preview
                st.subheader("Data Preview")
                st.dataframe(price_df.head())
                
                # Show price chart
                st.subheader("Price Chart")
                st.line_chart(price_df)

    # --- Optimisation section ---
    if st.session_state.data_loaded and st.session_state.price_df is not None:
        st.markdown("---")
        st.subheader("📈 Optimisation Results")
        
        price_df = st.session_state.price_df
        assume_price = csv_assume_price if data_source == "Upload CSV" else True

        _, mu, cov, tickers_used = compute_returns(price_df, assume_price_data=assume_price)

        # Calculate portfolios
        w_sharpe = max_sharpe_portfolio(mu, cov, rf)
        w_min_var = min_variance_portfolio(mu, cov)

        w_sharpe_c = clean_weights(w_sharpe)
        w_min_var_c = clean_weights(w_min_var)

        ret_s, vol_s, sharpe_s = portfolio_stats(w_sharpe_c, mu, cov, rf)
        ret_m, vol_m, sharpe_m = portfolio_stats(w_min_var_c, mu, cov, rf)

        # Display results in columns
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Max Sharpe Portfolio")
            weights_df_sharpe = pd.DataFrame({
                "Ticker": tickers_used,
                "Weight": [f"{w*100:.2f}%" for w in w_sharpe_c]
            })
            st.dataframe(weights_df_sharpe)
            
            st.metric("Expected Return", f"{ret_s*100:.2f}%")
            st.metric("Volatility", f"{vol_s*100:.2f}%")
            st.metric("Sharpe Ratio", f"{sharpe_s:.2f}")

        with col2:
            st.markdown("### 🎯 Min Variance Portfolio")
            weights_df_minvar = pd.DataFrame({
                "Ticker": tickers_used,
                "Weight": [f"{w*100:.2f}%" for w in w_min_var_c]
            })
            st.dataframe(weights_df_minvar)
            
            st.metric("Expected Return", f"{ret_m*100:.2f}%")
            st.metric("Volatility", f"{vol_m*100:.2f}%")
            st.metric("Sharpe Ratio", f"{sharpe_m:.2f}")

        # Efficient frontier plot
        st.markdown("---")
        st.subheader("📉 Efficient Frontier")
        
        with st.spinner("Calculating efficient frontier..."):
            risks, rets = efficient_frontier(mu, cov, num_points=50)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot efficient frontier
        ax.plot(risks, rets, 'b-', linewidth=2, label="Efficient Frontier")
        ax.fill_between(risks, rets, rets.min(), alpha=0.1, color='blue')
        
        # Plot individual assets
        asset_vols = np.sqrt(np.diag(cov))
        ax.scatter(asset_vols, mu, color='red', s=100, label="Individual Assets", zorder=5)
        
        # Plot optimal portfolios
        vol_sharpe = np.sqrt(w_sharpe_c.T @ cov @ w_sharpe_c)
        ret_sharpe = w_sharpe_c @ mu
        vol_min = np.sqrt(w_min_var_c.T @ cov @ w_min_var_c)
        ret_min = w_min_var_c @ mu
        
        ax.scatter([vol_sharpe], [ret_sharpe], marker="*", s=300, color='gold', label="Max Sharpe", zorder=10)
        ax.scatter([vol_min], [ret_min], marker="o", s=200, color='green', label="Min Variance", zorder=10)
        
        # Add labels for individual assets
        for i, ticker in enumerate(tickers_used):
            ax.annotate(ticker, (asset_vols[i], mu[i]), fontsize=9, alpha=0.7)
        
        ax.set_xlabel("Volatility (Annualised Std Dev)")
        ax.set_ylabel("Expected Return (Annualised)")
        ax.set_title("Efficient Frontier with Individual Assets")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        st.pyplot(fig)

        # HTML report download
        st.markdown("---")
        st.subheader("📄 Generate Report")
        
        if st.button("Generate HTML Report", key="report_btn"):
            with st.spinner("Generating report..."):
                # Create plot for report
                report_fig, report_ax = plt.subplots(figsize=(8, 5))
                report_ax.plot(risks, rets, 'b-', linewidth=2)
                report_ax.scatter([vol_sharpe], [ret_sharpe], marker="*", s=200, color='gold')
                report_ax.scatter([vol_min], [ret_min], marker="o", s=150, color='green')
                report_ax.set_xlabel("Volatility")
                report_ax.set_ylabel("Expected Return")
                report_ax.set_title("Efficient Frontier")
                report_ax.grid(True)
                report_ax.legend(["Efficient Frontier", "Max Sharpe", "Min Variance"])
                plt.tight_layout()
                
                # Save the figure temporarily
                import tempfile
                import os
                
                with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmp:
                    report_fig.savefig(tmp.name, dpi=150)
                    tmp_path = tmp.name
                
                html = generate_html_report(
                    tickers_used,
                    mu,
                    cov,
                    rf,
                    w_sharpe_c,
                    w_min_var_c,
                    risks,
                    rets,
                    frontier_image_path=tmp_path,
                )
                
                # Clean up
                plt.close(report_fig)
                os.unlink(tmp_path)
                
                buffer = io.StringIO(html)
                st.download_button(
                    label="📥 Download HTML Report",
                    data=buffer.getvalue(),
                    file_name="portfolio_report.html",
                    mime="text/html",
                )
                st.success("Report generated successfully!")


# ---------- Argument parsing / main ----------

def parse_args():
    parser = argparse.ArgumentParser(description="Online Portfolio Optimisation Project")

    parser.add_argument(
        "--tickers",
        type=str,
        default=",".join(DEFAULT_TICKERS),
        help="Comma separated list of tickers (used if no CSV).",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=YEARS_OF_DATA_DEFAULT,
        help="Years of historical data (Yahoo).",
    )
    parser.add_argument(
        "--rf",
        type=float,
        default=RISK_FREE_RATE_DEFAULT,
        help="Risk-free rate (annual, e.g. 0.03 for 3%%).",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path to CSV file with prices/returns.",
    )
    parser.add_argument(
        "--csv-is-returns",
        action="store_true",
        help="Set this flag if CSV contains returns instead of prices.",
    )
    parser.add_argument(
        "--report",
        type=str,
        default=None,
        help="Path to save HTML report (e.g. report.html).",
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run in CLI mode instead of Streamlit.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.cli:
        # Run in CLI mode
        tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]

        run_cli(
            tickers=tickers,
            years=args.years,
            rf=args.rf,
            csv_path=args.csv,
            assume_price_data=not args.csv_is_returns,
            report_path=args.report,
        )
    else:
        # Run Streamlit app
        run_streamlit_app()


if __name__ == "__main__":
    main()