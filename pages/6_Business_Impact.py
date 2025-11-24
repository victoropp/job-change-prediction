"""Page 6: Business Impact Calculator - ROI and cost-benefit analysis."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from utils.model_loader import load_metrics, load_threshold
from utils.styling import apply_custom_css, create_section_header, add_sidebar_branding, add_footer

# Page config
st.set_page_config(
    page_title="Business Impact - Victor Collins Oppon",
    page_icon="📈",
    layout="wide",
)

apply_custom_css()
add_sidebar_branding()

# Header
st.markdown(create_section_header("📈 Business Impact Calculator"), unsafe_allow_html=True)
st.markdown(
    """
    **Calculate ROI and business value**
    Translate ML metrics into financial outcomes and optimize retention strategies.
    """
)

st.markdown("---")

# Load model performance data
metrics_data = load_metrics()
threshold_data = load_threshold()

best_model = metrics_data.get("best_model", "xgboost")
model_metrics = metrics_data.get("metrics", {}).get(best_model, {})

precision = model_metrics.get("precision", 0.59)
recall = model_metrics.get("recall", 0.45)
optimal_threshold = threshold_data.get("optimal_threshold", 0.5)

# Business Parameters
st.markdown("### 💰 Business Parameters")

st.markdown(
    """
    Configure your organization's cost structure to calculate the financial impact of the attrition prediction model.
    """
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    cost_of_losing = st.number_input(
        "Cost of Losing an Employee ($)",
        min_value=0,
        max_value=500000,
        value=50000,
        step=5000,
        help="Average cost of employee turnover (recruiting, training, lost productivity)"
    )

with col2:
    cost_of_intervention = st.number_input(
        "Cost of Retention Intervention ($)",
        min_value=0,
        max_value=100000,
        value=5000,
        step=500,
        help="Average cost per retention effort (raise, bonus, training, etc.)"
    )

with col3:
    intervention_success_rate = st.slider(
        "Intervention Success Rate (%)",
        min_value=0,
        max_value=100,
        value=60,
        step=5,
        help="Percentage of interventions that successfully retain the employee"
    ) / 100

with col4:
    employee_base = st.number_input(
        "Employee Base Size",
        min_value=100,
        max_value=100000,
        value=10000,
        step=500,
        help="Total number of employees in the organization"
    )

# Calculate expected class distribution
attrition_rate = 0.25  # From dataset (25% leave)
n_leavers = int(employee_base * attrition_rate)
n_stayers = employee_base - n_leavers

st.markdown("---")

# Threshold Selection
st.markdown("### 🎯 Classification Threshold Optimization")

st.markdown(
    f"""
    The classification threshold determines when to flag an employee for retention intervention.
    **Current Optimal Threshold** (from model training): {optimal_threshold:.3f}
    """
)

selected_threshold = st.slider(
    "Select Classification Threshold:",
    min_value=0.0,
    max_value=1.0,
    value=float(optimal_threshold),
    step=0.01,
    help="Lower threshold = more employees flagged (higher recall, lower precision)"
)

st.markdown(
    f"""
    **Selected Threshold**: {selected_threshold:.3f}

    **Trade-off**:
    - **Lower threshold ({selected_threshold < 0.3})**: Catch more leavers (high recall) but waste budget on false positives (low precision)
    - **Higher threshold ({selected_threshold > 0.7})**: High confidence flags (high precision) but miss many leavers (low recall)
    - **Balanced ({0.3 <= selected_threshold <= 0.7})**: Trade-off between catching leavers and budget efficiency
    """
)

st.markdown("---")

# Calculate business impact
st.markdown("### 💵 Financial Impact Analysis")

# Estimate confusion matrix at selected threshold
# Note: In real implementation, we'd recalculate precision/recall at new threshold
# For now, we'll use a simplified model
if selected_threshold < optimal_threshold:
    # Lower threshold → higher recall, lower precision
    threshold_ratio = selected_threshold / optimal_threshold
    adjusted_recall = min(recall * (1 + (1 - threshold_ratio) * 0.5), 0.95)
    adjusted_precision = precision * threshold_ratio * 0.9
else:
    # Higher threshold → lower recall, higher precision
    threshold_ratio = selected_threshold / optimal_threshold
    adjusted_recall = recall * (2 - threshold_ratio)
    adjusted_precision = min(precision * (1 + (threshold_ratio - 1) * 0.3), 0.95)

# Confusion matrix estimates
true_positives = int(n_leavers * adjusted_recall)
false_negatives = n_leavers - true_positives
false_positives = int(true_positives / adjusted_precision - true_positives) if adjusted_precision > 0 else 0
true_negatives = n_stayers - false_positives

# Successful interventions
successful_interventions = int(true_positives * intervention_success_rate)
wasted_interventions = false_positives

# Financial calculations
# Savings from successful interventions
savings_from_retained = successful_interventions * cost_of_losing

# Costs
cost_of_interventions = (true_positives + false_positives) * cost_of_intervention
cost_of_missed_leavers = false_negatives * cost_of_losing

# Net benefit
net_benefit = savings_from_retained - cost_of_interventions - cost_of_missed_leavers

# Baseline (no model)
baseline_cost = n_leavers * cost_of_losing

# ROI
roi = ((net_benefit - (-baseline_cost)) / baseline_cost) * 100 if baseline_cost > 0 else 0
total_value = baseline_cost + net_benefit

# Display Results
col_a, col_b, col_c, col_d = st.columns(4)

with col_a:
    st.metric(
        "Employees Flagged",
        f"{true_positives + false_positives:,}",
        delta=f"{((true_positives + false_positives) / employee_base * 100):.1f}% of workforce"
    )

with col_b:
    st.metric(
        "Successful Retentions",
        f"{successful_interventions:,}",
        delta=f"{(successful_interventions / n_leavers * 100):.1f}% of leavers saved"
    )

with col_c:
    st.metric(
        "Total Savings",
        f"${savings_from_retained:,.0f}",
        delta="From retained employees"
    )

with col_d:
    st.metric(
        "Net Benefit",
        f"${net_benefit:,.0f}",
        delta=f"ROI: {roi:.1f}%",
        delta_color="normal" if net_benefit > 0 else "inverse"
    )

st.markdown("<br>", unsafe_allow_html=True)

# Detailed breakdown
col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 📊 Confusion Matrix Breakdown")
    conf_matrix_data = pd.DataFrame({
        "Actual Leave": [false_negatives, true_positives],
        "Actual Stay": [true_negatives, false_positives]
    }, index=["Predicted Stay", "Predicted Leave"])

    st.dataframe(conf_matrix_data.style.format("{:,}"), use_container_width=True)

    st.markdown(
        f"""
        **Interpretation**:
        - **True Positives** ({true_positives:,}): Correctly flagged leavers → Intervene and save {successful_interventions:,}
        - **False Positives** ({false_positives:,}): Incorrectly flagged stayers → Wasted interventions
        - **False Negatives** ({false_negatives:,}): Missed leavers → Lost to turnover
        - **True Negatives** ({true_negatives:,}): Correctly identified stayers → No action needed
        """
    )

with col2:
    st.markdown("#### 💰 Financial Breakdown")
    financial_data = {
        "Category": [
            "Baseline Cost (No Model)",
            "Savings from Retentions",
            "Cost of Interventions",
            "Cost of Missed Leavers",
            "Net Benefit",
            "Total Value Created"
        ],
        "Amount ($)": [
            f"-${baseline_cost:,.0f}",
            f"+${savings_from_retained:,.0f}",
            f"-${cost_of_interventions:,.0f}",
            f"-${cost_of_missed_leavers:,.0f}",
            f"${net_benefit:,.0f}",
            f"${total_value:,.0f}"
        ]
    }

    df_financial = pd.DataFrame(financial_data)
    st.dataframe(df_financial, use_container_width=True, hide_index=True)

st.markdown("---")

# Scenario Comparison
st.markdown("### 📊 Scenario Comparison")

st.markdown("Compare different threshold strategies and business assumptions:")

# Define scenarios
scenarios = {
    "No Model (Baseline)": {
        "threshold": None,
        "precision": 0,
        "recall": 0,
        "tp": 0,
        "fp": 0,
        "fn": n_leavers,
        "tn": n_stayers,
    },
    "Conservative (High Threshold)": {
        "threshold": 0.7,
        "precision": 0.75,
        "recall": 0.30,
        "tp": int(n_leavers * 0.30),
        "fp": int(n_leavers * 0.30 / 0.75 - n_leavers * 0.30),
        "fn": int(n_leavers * 0.70),
        "tn": 0,
    },
    "Balanced (Optimal Threshold)": {
        "threshold": optimal_threshold,
        "precision": precision,
        "recall": recall,
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
        "tn": true_negatives,
    },
    "Aggressive (Low Threshold)": {
        "threshold": 0.3,
        "precision": 0.40,
        "recall": 0.75,
        "tp": int(n_leavers * 0.75),
        "fp": int(n_leavers * 0.75 / 0.40 - n_leavers * 0.75),
        "fn": int(n_leavers * 0.25),
        "tn": 0,
    },
}

# Calculate financials for each scenario
scenario_results = []
for scenario_name, scenario_data in scenarios.items():
    if scenario_name == "No Model (Baseline)":
        scenario_net = -baseline_cost
        scenario_roi = 0
        scenario_interventions = 0
    else:
        tp = scenario_data["tp"]
        fp = scenario_data["fp"]
        fn = scenario_data["fn"]

        success = int(tp * intervention_success_rate)
        savings = success * cost_of_losing
        costs = (tp + fp) * cost_of_intervention
        missed = fn * cost_of_losing

        scenario_net = savings - costs - missed
        scenario_roi = ((scenario_net - (-baseline_cost)) / baseline_cost) * 100
        scenario_interventions = tp + fp

    scenario_results.append({
        "Scenario": scenario_name,
        "Threshold": f"{scenario_data['threshold']:.2f}" if scenario_data['threshold'] else "N/A",
        "Interventions": scenario_interventions,
        "Precision": f"{scenario_data['precision']:.2f}" if scenario_data['precision'] > 0 else "N/A",
        "Recall": f"{scenario_data['recall']:.2f}" if scenario_data['recall'] > 0 else "N/A",
        "Net Benefit ($)": f"${scenario_net:,.0f}",
        "ROI (%)": f"{scenario_roi:+.1f}%"
    })

# Recalculate for true negatives
for i, scenario_name in enumerate(scenarios.keys()):
    if scenario_name != "No Model (Baseline)":
        scenarios[scenario_name]["tn"] = n_stayers - scenarios[scenario_name]["fp"]

df_scenarios = pd.DataFrame(scenario_results)
st.dataframe(df_scenarios, use_container_width=True, hide_index=True)

# Visual comparison
st.markdown("#### Net Benefit by Scenario")
fig_scenarios = px.bar(
    df_scenarios,
    x="Scenario",
    y=[int(s.replace("$", "").replace(",", "")) for s in df_scenarios["Net Benefit ($)"]],
    labels={"y": "Net Benefit ($)", "x": "Scenario"},
    color=[int(s.replace("$", "").replace(",", "")) for s in df_scenarios["Net Benefit ($)"]],
    color_continuous_scale=["red", "yellow", "green"],
    template="plotly_dark",
)
fig_scenarios.update_layout(showlegend=False, height=400)
st.plotly_chart(fig_scenarios, use_container_width=True)

st.markdown("---")

# Cost Savings Analysis
st.markdown("### 💸 Cost Savings Analysis")

# Calculate costs for Default (0.5) vs Optimal
def calculate_scenario_cost(thresh):
    if thresh < optimal_threshold:
        ratio = thresh / optimal_threshold
        adj_recall = min(recall * (1 + (1 - ratio) * 0.5), 0.95)
        adj_precision = precision * ratio * 0.9
    else:
        ratio = thresh / optimal_threshold
        adj_recall = recall * (2 - ratio)
        adj_precision = min(precision * (1 + (ratio - 1) * 0.3), 0.95)
    
    tp = int(n_leavers * adj_recall)
    fp = int(tp / adj_precision - tp) if adj_precision > 0 else 0
    fn = n_leavers - tp
    
    # Cost = Intervention Cost + Missed Leaver Cost
    # Note: This is pure cost, not net benefit (which includes savings)
    # But for "Savings" calculation, we usually compare total business cost
    
    # Total Business Cost = (TP+FP)*Intervention_Cost + FN*Loss_Cost
    cost = (tp + fp) * cost_of_intervention + fn * cost_of_losing
    return cost

cost_default = calculate_scenario_cost(0.5)
cost_optimal = calculate_scenario_cost(optimal_threshold)
savings = cost_default - cost_optimal

col_sav1, col_sav2 = st.columns(2)

with col_sav1:
    st.metric(
        "Annual Cost Savings (vs 0.5 Threshold)",
        f"${savings:,.0f}",
        delta=f"{(savings / cost_default * 100):.1f}% reduction",
        delta_color="normal"
    )

with col_sav2:
    st.metric(
        "Projected Annual Savings",
        f"${savings:,.0f}",
        help="Savings achieved by switching from default 0.5 threshold to optimal threshold"
    )

# Visualizing the savings
fig_savings = go.Figure(go.Waterfall(
    name = "20", orientation = "v",
    measure = ["relative", "relative", "total"],
    x = ["Default Threshold Cost", "Savings", "Optimal Threshold Cost"],
    textposition = "outside",
    text = [f"${cost_default/1000:.0f}k", f"-${savings/1000:.0f}k", f"${cost_optimal/1000:.0f}k"],
    y = [cost_default, -savings, cost_optimal],
    connector = {"line":{"color":"rgb(63, 63, 63)"}},
))

fig_savings.update_layout(
    title = "Cost Reduction Waterfall",
    showlegend = False,
    height=400,
    template="plotly_dark"
)

st.plotly_chart(fig_savings, use_container_width=True)

st.markdown("---")

# Break-even Analysis
st.markdown("### 🎯 Break-Even Analysis")

st.markdown(
    """
    **When does the model provide positive ROI?**
    Understanding minimum requirements for the model to be financially viable.
    """
)

col_be1, col_be2 = st.columns(2)

with col_be1:
    st.markdown("#### Minimum Intervention Success Rate")
    # Break-even when: success * cost_of_losing >= interventions * cost_of_intervention + missed * cost_of_losing
    # Solve for success rate
    total_interventions = true_positives + false_positives
    if total_interventions > 0 and cost_of_losing > 0:
        breakeven_success_rate = (total_interventions * cost_of_intervention + false_negatives * cost_of_losing) / (true_positives * cost_of_losing)
        breakeven_success_rate = min(breakeven_success_rate, 1.0)

        st.metric(
            "Break-even Success Rate",
            f"{breakeven_success_rate * 100:.1f}%",
            delta=f"Current: {intervention_success_rate * 100:.0f}%",
            delta_color="normal" if intervention_success_rate > breakeven_success_rate else "inverse"
        )

        if intervention_success_rate > breakeven_success_rate:
            st.success("✅ Model is financially viable at current intervention success rate!")
        else:
            st.error(f"⚠️ Need to improve intervention success rate to >{breakeven_success_rate * 100:.1f}% for positive ROI")
    else:
        st.info("Not enough data for break-even analysis")

with col_be2:
    st.markdown("#### Maximum Acceptable Intervention Cost")
    # Break-even when: success * cost_of_losing >= interventions * X + missed * cost_of_losing
    # Solve for X (intervention cost)
    if total_interventions > 0:
        breakeven_intervention_cost = (successful_interventions * cost_of_losing - false_negatives * cost_of_losing) / total_interventions
        breakeven_intervention_cost = max(breakeven_intervention_cost, 0)

        st.metric(
            "Maximum Intervention Cost",
            f"${breakeven_intervention_cost:,.0f}",
            delta=f"Current: ${cost_of_intervention:,.0f}",
            delta_color="normal" if cost_of_intervention < breakeven_intervention_cost else "inverse"
        )

        if cost_of_intervention < breakeven_intervention_cost:
            st.success("✅ Current intervention cost is sustainable!")
        else:
            st.error(f"⚠️ Need to reduce intervention cost to <${breakeven_intervention_cost:,.0f} for positive ROI")
    else:
        st.info("Not enough data for break-even analysis")

st.markdown("---")

# Recommendations
st.markdown("### 💡 Strategic Recommendations")

if net_benefit > 0:
    st.success(
        f"""
        ✅ **Model Deployment Recommended**

        The attrition prediction model is projected to deliver **${net_benefit:,.0f}** in net benefit
        with an ROI of **{roi:.1f}%** at the selected threshold ({selected_threshold:.2f}).

        **Action Items**:
        1. ✅ Deploy model in production with threshold {selected_threshold:.2f}
        2. ✅ Allocate budget of **${cost_of_interventions:,.0f}** for {true_positives + false_positives:,} interventions
        3. ✅ Track intervention success rate (target: >{intervention_success_rate * 100:.0f}%)
        4. ✅ Monitor model performance quarterly and retrain as needed
        5. ✅ Focus retention efforts on high-SHAP value features (training, development opportunities)
        """
    )
else:
    st.warning(
        f"""
        ⚠️ **Model Requires Optimization**

        Current projection shows **${net_benefit:,.0f}** net benefit (negative).

        **Options to Improve**:
        1. 🎯 Adjust threshold to {optimal_threshold:.2f} (optimal F1)
        2. 💰 Reduce intervention cost from ${cost_of_intervention:,.0f} to <${breakeven_intervention_cost:,.0f}
        3. 📈 Improve intervention success rate to >{breakeven_success_rate * 100:.1f}%
        4. 🤖 Improve model performance (precision/recall) through feature engineering or better algorithms
        5. 🎓 Target interventions to highest-impact features (SHAP analysis)
        """
    )

# Footer
add_footer("Business Impact")
