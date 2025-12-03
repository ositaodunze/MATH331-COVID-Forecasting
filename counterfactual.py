#!/usr/bin/env python3
"""
Simple Counterfactual Analysis for Maryland
Builds on your existing SARIMA and change detection work
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = "data"
FIG_DIR = "figures"
STATE = "Maryland"

print("="*60)
print("COUNTERFACTUAL ANALYSIS - Maryland")
print("="*60)

# Load your data
df = pd.read_csv(f"{DATA_DIR}/{STATE}_dataset.csv", parse_dates=["Date"])
df = df.set_index("Date")
y = df["WeeklyCases"].fillna(0).astype(float)

print(f"\nLoaded {len(df)} weeks of Maryland data")

# Define interventions to analyze
interventions = {
    'Stay-at-Home': '2020-03-30',
    'Vaccination': '2020-12-14',
    'Reopening': '2021-05-15'
}

def analyze_intervention(data, date, weeks_after=12):
    """Simple counterfactual analysis"""
    date = pd.to_datetime(date)
    
    # Get data before and after intervention
    before = data[data.index < date]
    after = data[(data.index >= date) & (data.index < date + pd.DateOffset(weeks=weeks_after))]
    
    if len(before) < 10 or len(after) == 0:
        return None
    
    # Use last 20 weeks before intervention to train
    train = before[-20:] if len(before) > 20 else before
    
    try:
        # Fit SARIMA on pre-intervention data
        model = SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,1,52),
                       enforce_stationarity=False, enforce_invertibility=False)
        fit = model.fit(disp=False, maxiter=100)
        
        # Forecast what would have happened (counterfactual)
        forecast = fit.get_forecast(steps=len(after))
        counterfactual = forecast.predicted_mean
        conf_int = forecast.conf_int()
        
        # Calculate impact: counterfactual - actual
        impact = counterfactual.values - after.values
        total_impact = impact.sum()
        
        return {
            'before': train,
            'actual': after,
            'counterfactual': pd.Series(counterfactual.values, index=after.index),
            'conf_int': conf_int,
            'impact': total_impact,
            'date': date
        }
    except:
        return None

# Analyze each intervention
results = {}
for name, date in interventions.items():
    print(f"\nAnalyzing {name} ({date})...")
    result = analyze_intervention(y, date)
    if result:
        results[name] = result
        impact = result['impact']
        print(f"  Estimated impact: {impact:,.0f} cases {'avoided' if impact > 0 else 'excess'}")

# Create visualization
if results:
    fig, axes = plt.subplots(len(results), 1, figsize=(12, 4*len(results)))
    if len(results) == 1:
        axes = [axes]
    
    for idx, (name, r) in enumerate(results.items()):
        ax = axes[idx]
        
        # Plot everything
        ax.plot(r['before'].index, r['before'].values, 'gray', label='Pre-intervention', linewidth=2)
        ax.plot(r['actual'].index, r['actual'].values, 'b-o', label='Actual (with intervention)', linewidth=2)
        ax.plot(r['counterfactual'].index, r['counterfactual'].values, 'r--s', 
                label='Counterfactual (no intervention)', linewidth=2)
        ax.fill_between(r['actual'].index, r['conf_int'].iloc[:,0], r['conf_int'].iloc[:,1],
                       alpha=0.2, color='red')
        ax.axvline(r['date'], color='green', linestyle='--', linewidth=2, label='Intervention date')
        
        # Shade impact area
        if r['impact'] > 0:
            ax.fill_between(r['actual'].index, r['actual'].values, r['counterfactual'].values,
                           where=(r['counterfactual'].values > r['actual'].values),
                           alpha=0.3, color='green', label='Cases avoided')
        
        ax.set_title(f"{name}: Impact = {abs(r['impact']):,.0f} cases", fontsize=12, fontweight='bold')
        ax.set_ylabel('Weekly Cases')
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.xlabel('Date')
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/{STATE}_counterfactual.png", dpi=300)
    plt.close()
    
    print(f"\n✅ Saved figure: {FIG_DIR}/{STATE}_counterfactual.png")

# Save results
summary = []
for name, r in results.items():
    summary.append({
        'Intervention': name,
        'Date': r['date'].strftime('%Y-%m-%d'),
        'Weeks_Analyzed': len(r['actual']),
        'Total_Impact': r['impact']
    })

summary_df = pd.DataFrame(summary)
summary_df.to_csv(f"{DATA_DIR}/{STATE}_counterfactual_summary.csv", index=False)
print(f"✅ Saved summary: {DATA_DIR}/{STATE}_counterfactual_summary.csv")

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
for name, r in results.items():
    print(f"{name}: {abs(r['impact']):,.0f} cases {'avoided' if r['impact'] > 0 else 'excess'}")