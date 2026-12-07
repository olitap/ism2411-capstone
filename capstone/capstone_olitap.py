# # ISM2411 Capstone — IT Help Desk Tickets Analysis
# Author: Olivia Tapscott
# Date: December 2026

# Business Questions:
# 1. Which ticket categories take longest to resolve and miss deadlines most?
# 2. Which support channel has the highest client satisfaction?
# 3. Which day of the week is busiest, and what happened in the fall?
# 
#  AI Disclosure:
#   Used ChatGPT for Python syntax assistance and debugging.


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# # ── 1. LOAD ────────────────────────────────────────────────

DATA_FILE = "data/capstone_it_helpdesk.csv"

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe())

#below is a temporary inspection loop
#print("\nDuplicate rows:", df.duplicated().sum())

# Check unique values in text columns (adjust column names if they have spaces/capitals right now)
#for col in df.select_dtypes(include="object").columns:
#    print(f"\n--- {col} ---")
#    print(df[col].value_counts(dropna=False).head(15))



# ── 2. CLEAN ──────────────────────────────────────────────────

# Standardize column names to lowercase with underscores
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove exact duplicate rows
# Reason: duplicate ticket entries double-count volume and revenue
df = df.drop_duplicates()

# Drop rows missing opened_date and coerce unparseable text dates (like 'TBD')
# Reason: cannot analyze ticket volume over time without a valid open date
df = df.dropna(subset=["opened_date"])
df["opened_date"] = pd.to_datetime(df["opened_date"], errors="coerce")
df = df.dropna(subset=["opened_date"])

# Clean billed_amount: remove '$' and ',' and convert to float
# Reason: convert currency text to numbers; keep negatives since they represent SLA credits
df["billed_amount"] = df["billed_amount"].str.replace("$", "", regex=False)
df["billed_amount"] = df["billed_amount"].str.replace(",", "", regex=False).astype(float)

# Remove impossible placeholder values in resolution_hours
# Reason: 9999 hours (~416 days) is a system placeholder error that skews average resolution time
df = df[df["resolution_hours"] != 9999]

# Fill missing channel values with 'Unknown'
# Reason: preserve ticket revenue and resolution data even when intake channel wasn't logged
df["channel"] = df["channel"].fillna("Unknown")

# Standardize category text and fix misspellings ('Netwrok' and 'hard ware')
# Reason: ensure accurate grouping across all 8 true ticket categories
df["category"] = df["category"].str.strip().str.title()
df["category"] = df["category"].replace({
    "Netwrok": "Network",
    "Hard Ware": "Hardware"
})

# Note on satisfaction: 702 blanks are left as NaN because clients skipped the survey

print("\nClean shape:", df.shape)
print("\nClean categories:\n", df["category"].value_counts())
print("\nClean descriptive stats:\n", df.describe())




# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["day_of_week"] = df["opened_date"].dt.day_name()
df["month"] = df["opened_date"].dt.month
df["month_name"] = df["opened_date"].dt.strftime("%b")
df["missed_sla"] = df["billed_amount"] < 0

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nNet billed amount by client size:")
print(df.groupby("client_size")["billed_amount"].sum().sort_values(ascending=False))



# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question: Which ticket categories take longest to resolve and miss deadlines most?
cat_summary = df.groupby("category").agg(
    avg_hours=("resolution_hours", "mean"),
    miss_rate_pct=("missed_sla", lambda x: x.mean() * 100),
    net_revenue=("billed_amount", "sum")
).sort_values("avg_hours", ascending=False)
print("\n--- Q1: Category Resolution & SLA Summary ---")
print(cat_summary)

plt.figure(figsize=(10, 5))
sns.barplot(x=cat_summary.index, y=cat_summary["avg_hours"], hue=cat_summary.index, palette="Blues_d", legend=False)
plt.title("Average Ticket Resolution Time by Category")
plt.xlabel("Ticket Category")
plt.ylabel("Average Resolution Time (Hours)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("charts/q1_resolution_by_category.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Security tickets take longest at 29.2 hours on average and miss SLA deadlines 67.5% of the time, compared to Password Resets at 0.9 hours and 0.0% missed deadlines.



# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question: Which support channel has the highest client satisfaction?
channel_summary = df.groupby("channel").agg(
    ticket_count=("ticket_id", "count"),
    avg_satisfaction=("satisfaction", "mean")
).sort_values("avg_satisfaction", ascending=False)
print("\n--- Q2: Channel Satisfaction Summary ---")
print(channel_summary)

plt.figure(figsize=(8, 5))
sns.barplot(x=channel_summary.index, y=channel_summary["avg_satisfaction"], hue=channel_summary.index, palette="Greens_d", legend=False)
plt.title("Average Client Satisfaction Score by Support Channel")
plt.xlabel("Support Channel")
plt.ylabel("Average Satisfaction Score (1–5 Scale)")
plt.ylim(0, 5)
plt.tight_layout()
plt.savefig("charts/q2_satisfaction_by_channel.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Chat achieves the highest client satisfaction at 4.51/5 across 1,184 tickets, outperforming Phone (4.14/5 across 1,453 tickets) and Portal (4.12/5).



# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question: Which day of the week is busiest, and what happened in the fall?
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
daily_counts = df["day_of_week"].value_counts().reindex(day_order)
monthly_counts = df.groupby(["month", "month_name"])["ticket_id"].count().reset_index()

print("\n--- Q3A: Tickets by Day of Week ---")
print(daily_counts)
print("\n--- Q3B: Tickets by Month ---")
print(monthly_counts)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sns.barplot(x=daily_counts.index, y=daily_counts.values, hue=daily_counts.index, ax=axes[0], palette="Purples_d", legend=False)
axes[0].set_title("Ticket Volume by Day of Week")
axes[0].set_xlabel("Day of Week")
axes[0].set_ylabel("Number of Tickets")
axes[0].tick_params(axis="x", rotation=30)

sns.lineplot(data=monthly_counts, x="month_name", y="ticket_id", marker="o", ax=axes[1], color="darkorange", linewidth=2.5)
axes[1].set_title("Monthly Ticket Volume Trend (2025)")
axes[1].set_xlabel("Month")
axes[1].set_ylabel("Number of Tickets")

plt.tight_layout()
plt.savefig("charts/q3_weekly_and_monthly_volume.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Monday is the busiest day (1,043 tickets, 22% of weekly volume), and ticket volume surged 65% from August (338) to a fall peak in September (559) and October (506).

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")