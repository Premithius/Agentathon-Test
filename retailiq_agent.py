#!/usr/bin/env python3
"""
RetailIQ Autonomous Analytics Agent — CrewAI + Google Gemini
Usage: python retailiq_agent.py <path_to_csv>
 
Set your Google API key:
  export GOOGLE_API_KEY="your-key-here"
  OR create a .env file with: GOOGLE_API_KEY=your-key-here
"""
 
import sys, os, re, csv, json
from collections import defaultdict, Counter
from dotenv import load_dotenv
import pandas as pd

load_dotenv()
 
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
 
# ── CONFIG ────────────────────────────────────────────────────────────────────
TEAM_NAME   = "team-name"          # <-- change to your actual team name
OUTPUT_FILE = f"{TEAM_NAME}.txt"
 
# ── Gemini LLM via CrewAI ─────────────────────────────────────────────────────
gemini_llm = LLM(
    model="gemini-2.5-pro",
    api_key=os.environ.get("GOOGLE_API_KEY"),
)
 
# ── Shared state between tools ────────────────────────────────────────────────
_state = {"raw_rows": [], "cleaned_rows": [], "results": {}}
 
# ═══════════════════════════════════════════════════════════════════════════════
#  PURE ANALYSIS FUNCTIONS  (deterministic — no LLM involved in computation)
# ═══════════════════════════════════════════════════════════════════════════════
 
def _load_raw(path):
    """Load raw CSV into a DataFrame."""
    return pd.read_csv(path)

def _clean_data(df):
    """Clean the dataframe using pandas-based approach."""
    # Create a copy to avoid modifying original
    df = df.copy()
    
    # Ensure numeric conversion first
    df['quantity'] = pd.to_numeric(df['quantity'], errors='coerce')
    df['unit_price'] = pd.to_numeric(df['unit_price'], errors='coerce')
    
    # Handle discount_percent: remove '%' symbol and convert to numeric
    df['discount_percent'] = (
        df['discount_percent']
        .astype(str)
        .str.replace('%', '', regex=False)
    )
    df['discount_percent'] = pd.to_numeric(df['discount_percent'], errors='coerce')
    
    # Apply filtering conditions
    df = df[
        (df['quantity'].notna()) &
        (df['unit_price'].notna()) &
        (df['quantity'] > 0) &
        (df['unit_price'] >= 0) &
        (df['discount_percent'].between(0, 100))
    ]
    
    # Reset index
    df = df.reset_index(drop=True)
    
    return df

def _count_nulls(df_raw):
    """Count total null/empty cells in raw dataframe."""
    null_count = df_raw.isnull().sum().sum()
    empty_count = sum(1 for col in df_raw.columns for val in df_raw[col] 
                      if isinstance(val, str) and val.strip().lower() in ("", "nan", "none", "null", "na", "n/a"))
    return null_count + empty_count

def _count_dup_ids(df_raw):
    """Count duplicate order IDs in raw dataframe."""
    if 'order_id' not in df_raw.columns:
        return 0
    order_ids = df_raw['order_id'].astype(str).str.strip()
    counts = order_ids.value_counts()
    return (counts[counts > 1] - 1).sum()

def _count_qty_outliers(df_raw, thr=1000):
    """Count quantity outliers (> threshold) in raw dataframe."""
    if 'quantity' not in df_raw.columns:
        return 0
    qty = pd.to_numeric(df_raw['quantity'], errors='coerce')
    return (qty > thr).sum()

def _count_price_errors(df_raw):
    """Count price format errors in raw dataframe."""
    if 'unit_price' not in df_raw.columns:
        return 0
    price_errors = 0
    for val in df_raw['unit_price']:
        raw = str(val).strip()
        if raw.lower() in ("", "nan", "none", "null"):
            continue
        cleaned = re.sub(r"[£$€,\s]", "", raw)
        try:
            if float(cleaned) < 0:
                price_errors += 1
        except ValueError:
            price_errors += 1
    return price_errors

def _count_bad_discounts(df_raw):
    """Count invalid discount values in raw dataframe."""
    if 'discount_percent' not in df_raw.columns:
        return 0
    discount_errors = 0
    for val in df_raw['discount_percent']:
        raw = str(val).strip()
        if raw.lower() in ("", "nan", "none", "null"):
            continue
        # Remove % symbol
        cleaned = raw.replace('%', '')
        try:
            d = float(cleaned)
            if d < 0 or d > 100:
                discount_errors += 1
        except ValueError:
            discount_errors += 1
    return discount_errors

# ═══════════════════════════════════════════════════════════════════════════════
#  CREWAI TOOLS
# ═══════════════════════════════════════════════════════════════════════════════
 
@tool("load_and_clean_data")
def load_and_clean_data(csv_path: str) -> str:
    """Load the CSV at csv_path, clean it using pandas, store in shared state. Returns row counts."""
    df_raw = _load_raw(csv_path)
    df_cleaned = _clean_data(df_raw)
    
    # Store both raw and cleaned
    _state["raw_dataframe"] = df_raw
    _state["cleaned_dataframe"] = df_cleaned
    
    return json.dumps({
        "raw_rows": len(df_raw),
        "clean_rows": len(df_cleaned),
        "rows_removed": len(df_raw) - len(df_cleaned)
    })

 
@tool("compute_q1_revenue")
def compute_q1_revenue(dummy: str = "") -> str:
    """Compute total revenue per product category ranked highest to lowest.
    Revenue = quantity x unit_price x (1 - discount_percent/100)."""
    df = _state["cleaned_dataframe"]
    
    if df is None or len(df) == 0:
        return "No cleaned data available"
    
    # Ensure product_category column exists
    if 'product_category' not in df.columns:
        return "No product_category column found"
    
    # Calculate revenue
    df = df.copy()
    df['revenue'] = (df['quantity'] * df['unit_price'] * 
                     (1 - df['discount_percent'] / 100.0))
    
    # Group by category and sum
    revenue_by_cat = df.groupby('product_category')['revenue'].sum().sort_values(ascending=False)
    
    result = "; ".join(f"{cat}: ${val:,.2f}" for cat, val in revenue_by_cat.items())
    _state["results"]["Q1"] = result
    return result

 
@tool("compute_q2_delivery")
def compute_q2_delivery(dummy: str = "") -> str:
    """Compute average delivery time in days per customer region, ranked highest to lowest."""
    df = _state["cleaned_dataframe"]
    
    if df is None or len(df) == 0:
        return "Insufficient data"
    
    # Find delivery time column (could be 'delivery_days' or 'delivery_time_days')
    delivery_col = None
    for col in ['delivery_days', 'delivery_time_days', 'delivery_time']:
        if col in df.columns:
            delivery_col = col
            break
    
    if delivery_col is None:
        return "No delivery time column found"
    
    if 'customer_region' not in df.columns:
        return "No customer_region column found"
    
    # Calculate average delivery time per region
    avg_delivery = df.groupby('customer_region')[delivery_col].mean().sort_values(ascending=False)
    
    if len(avg_delivery) == 0:
        return "Insufficient delivery time data"
    
    result = "; ".join(f"{reg}: {avg:.2f} days" for reg, avg in avg_delivery.items())
    _state["results"]["Q2"] = result
    return result

 
@tool("compute_q3_data_quality")
def compute_q3_data_quality(dummy: str = "") -> str:
    """Count all data quality issues: duplicate order IDs, quantity outliers (>1000),
    price format errors, invalid discounts, total null cells."""
    df_raw = _state["raw_dataframe"]
    
    if df_raw is None or len(df_raw) == 0:
        return "No raw data available"
    
    d = _count_dup_ids(df_raw)
    q = _count_qty_outliers(df_raw)
    p = _count_price_errors(df_raw)
    i = _count_bad_discounts(df_raw)
    n = _count_nulls(df_raw)
    
    result = (f"Duplicate order IDs: {d}; Quantity outliers (>1000): {q}; "
              f"Price format errors: {p}; Invalid discounts: {i}; Total null cells: {n}")
    _state["results"]["Q3"] = result
    return result

 
RETURN_VALS = {"returned", "return", "1", "true", "yes", "refunded", "refund"}

@tool("compute_q4_return_rate")
def compute_q4_return_rate(dummy: str = "") -> str:
    """Compute return rate (%) per payment method ranked highest to lowest."""
    df = _state["cleaned_dataframe"]
    
    if df is None or len(df) == 0:
        return "No data available"
    
    if 'payment_method' not in df.columns:
        return "No payment_method column found"
    
    if 'return_status' not in df.columns:
        return "No return_status column found"
    
    # Count returns by payment method
    totals = df['payment_method'].value_counts()
    
    df = df.copy()
    df['is_returned'] = df['return_status'].astype(str).str.strip().str.lower().isin(RETURN_VALS)
    returns = df[df['is_returned']]['payment_method'].value_counts()
    
    # Calculate rates
    rates = {}
    for pm in totals.index:
        ret_count = returns.get(pm, 0)
        rate = (ret_count / totals[pm]) * 100 if totals[pm] > 0 else 0
        rates[pm] = rate
    
    # Sort by rate descending
    sorted_rates = sorted(rates.items(), key=lambda x: x[1], reverse=True)
    
    if not sorted_rates:
        return "No payment method data found"
    
    result = "; ".join(f"{pm}: {rate:.2f}%" for pm, rate in sorted_rates)
    _state["results"]["Q4"] = result
    return result

 
@tool("compute_q5_summary")
def compute_q5_summary(dummy: str = "") -> str:
    """Generate a 3-sentence executive summary of the business health."""
    df_cleaned = _state["cleaned_dataframe"]
    df_raw = _state["raw_dataframe"]
    
    if df_cleaned is None or len(df_cleaned) == 0:
        return "Insufficient data for summary"
    
    df = df_cleaned.copy()
    
    # Calculate key metrics
    df['revenue'] = (df['quantity'] * df['unit_price'] * 
                     (1 - df['discount_percent'] / 100.0))
    
    total_rev = df['revenue'].sum()
    total_ord = len(df)
    
    # Top category
    if 'product_category' in df.columns:
        rev_by_cat = df.groupby('product_category')['revenue'].sum()
        top_cat = rev_by_cat.idxmax() if len(rev_by_cat) > 0 else "N/A"
        top_pct = (rev_by_cat[top_cat] / total_rev * 100) if total_rev > 0 else 0
    else:
        top_cat = "N/A"
        top_pct = 0
    
    # Return rate
    if 'return_status' in df.columns:
        df['is_returned'] = df['return_status'].astype(str).str.strip().str.lower().isin(RETURN_VALS)
        ret_count = df['is_returned'].sum()
        rr = (ret_count / total_ord * 100) if total_ord > 0 else 0
    else:
        rr = 0
    
    # Data quality
    nulls = _count_nulls(df_raw)
    dupes = _count_dup_ids(df_raw)
    
    # Build 3 sentences
    s1 = (f"Total revenue across {total_ord:,} valid orders reached ${total_rev:,.2f}, "
          f"with {top_cat} as the top-performing category at {top_pct:.1f}% of revenue.")
    s2 = (f"The overall return rate stands at {rr:.1f}%, indicating a need to investigate "
          f"product quality and fulfilment performance across payment segments.")
    s3 = (f"Data integrity requires immediate attention — {nulls} null cells and "
          f"{dupes} duplicate order IDs were detected in the raw dataset, "
          f"which must be remediated to ensure accurate downstream reporting.")
    
    result = f"{s1} {s2} {s3}"
    _state["results"]["Q5"] = result
    return result

 
@tool("write_output_file")
def write_output_file(dummy: str = "") -> str:
    """Write the final answers to team-name.txt in the required Q1–Q5 format."""
    r = _state["results"]
    output = (
        f"Q1: {r.get('Q1', 'N/A')}\n"
        f"Q2: {r.get('Q2', 'N/A')}\n"
        f"Q3: {r.get('Q3', 'N/A')}\n"
        f"Q4: {r.get('Q4', 'N/A')}\n"
        f"Q5: {r.get('Q5', 'N/A')}\n"
    )
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(output)
    print("\n" + "=" * 70)
    print(output)
    print("=" * 70)
    return f"Successfully written to {OUTPUT_FILE}"

 
# ═══════════════════════════════════════════════════════════════════════════════
#  AGENTS
# ═══════════════════════════════════════════════════════════════════════════════
 
data_engineer = Agent(
    role="Data Engineer",
    goal="Load the CSV file, clean the data, and prepare it for analysis.",
    backstory=(
        "You are a meticulous data engineer specialising in e-commerce pipelines. "
        "You handle messy CSVs — nulls, bad formats, duplicates — and produce "
        "clean analysis-ready datasets."
    ),
    tools=[load_and_clean_data],
    llm=gemini_llm,
    verbose=True,
    allow_delegation=False,
)
 
analyst = Agent(
    role="Business Analyst",
    goal="Answer the four quantitative business questions Q1 through Q4.",
    backstory=(
        "You are a sharp business analyst at RetailIQ. You compute ranked revenue "
        "tables, delivery benchmarks, data quality audits, and return-rate breakdowns "
        "with precision."
    ),
    tools=[compute_q1_revenue, compute_q2_delivery,
           compute_q3_data_quality, compute_q4_return_rate],
    llm=gemini_llm,
    verbose=True,
    allow_delegation=False,
)
 
executive = Agent(
    role="Chief Strategy Officer",
    goal="Write a concise 3-sentence executive summary of the business health for Q5.",
    backstory=(
        "You are the CSO of RetailIQ. You synthesise quantitative findings into "
        "clear, actionable narratives for the board — always exactly 3 sentences."
    ),
    tools=[compute_q5_summary],
    llm=gemini_llm,
    verbose=True,
    allow_delegation=False,
)
 
reporter = Agent(
    role="Report Writer",
    goal=f"Write the final {OUTPUT_FILE} with all five answers in the required format.",
    backstory=(
        "You are the final-mile reporter at RetailIQ. You assemble computed answers "
        "for Q1–Q5 and write them to the output file in exactly the required format."
    ),
    tools=[write_output_file],
    llm=gemini_llm,
    verbose=True,
    allow_delegation=False,
)
 
# ═══════════════════════════════════════════════════════════════════════════════
#  TASKS
# ═══════════════════════════════════════════════════════════════════════════════
 
def build_tasks(csv_path: str):
    t1 = Task(
        description=(
            f"Call the load_and_clean_data tool with csv_path='{csv_path}'. "
            "Report back the number of raw rows and clean rows found."
        ),
        expected_output="Confirmation with raw row count and clean row count.",
        agent=data_engineer,
    )
 
    t2 = Task(
        description=(
            "The data is already loaded. Call all four compute tools:\n"
            "1. compute_q1_revenue — revenue per product category, ranked highest to lowest\n"
            "2. compute_q2_delivery — avg delivery days per region, ranked highest to lowest\n"
            "3. compute_q3_data_quality — five data quality issue counts\n"
            "4. compute_q4_return_rate — return rate % per payment method, ranked highest to lowest\n"
            "Report the result string from each tool."
        ),
        expected_output="The exact result strings for Q1, Q2, Q3, and Q4.",
        agent=analyst,
        context=[t1],
    )
 
    t3 = Task(
        description=(
            "Call the compute_q5_summary tool to generate the 3-sentence executive summary. "
            "Use the result exactly as returned by the tool — do not modify it."
        ),
        expected_output="Exactly 3 sentences summarising business health.",
        agent=executive,
        context=[t2],
    )
 
    t4 = Task(
        description=(
            f"Call the write_output_file tool to write {OUTPUT_FILE}. "
            "All five answers are already stored — just trigger the tool."
        ),
        expected_output=f"Confirmation that {OUTPUT_FILE} has been written successfully.",
        agent=reporter,
        context=[t3],
    )
 
    return [t1, t2, t3, t4]
 
# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════
 
def run_agent(csv_path: str):
    print(f"[RetailIQ] Starting CrewAI pipeline on: {csv_path}")
    tasks = build_tasks(csv_path)
    crew  = Crew(
        agents=[data_engineer, analyst, executive, reporter],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
    )
    crew.kickoff()
    print(f"\n[RetailIQ] ✅ Done! Output written to {OUTPUT_FILE}")
 
 
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python retailiq_agent.py <path_to_csv>")
        sys.exit(1)
    p = sys.argv[1]
    if not os.path.exists(p):
        print(f"ERROR: File not found: {p}")
        sys.exit(1)
    run_agent(p)
