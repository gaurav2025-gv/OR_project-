# OR_B_016 | Streamlit dashboard  ->  run with:  streamlit run app_streamlit.py
# Gaurav Singh, Gaurav Verma, Gayakvad Shrey Hemalkumar, Goripati Manish
import pandas as pd
import streamlit as st

from model import (UNIT_COST, HOLDING_COST, SHORTAGE_COST, BUDGET,
                   SHIP_COST, DEPOT_SUPPLY, CLUSTER_DEMAND,
                   load_demand_states, make_strategies, cost_matrix,
                   minimax, oddments_2x2, kkt_order_quantity, vam)

st.set_page_config(page_title="OR_B_016 - Robust PPE Inventory Policy", page_icon="🏥", layout="wide")

# Hide Streamlit header, GitHub icon, Share, and menu buttons
hide_streamlit_style = """
<style>
#MainMenu {visibility: hidden !important; display: none !important;}
header {visibility: hidden !important; display: none !important;}
header[data-testid="stHeader"] {visibility: hidden !important; display: none !important;}
[data-testid="stToolbar"] {visibility: hidden !important; display: none !important;}
div[data-testid="stDecoration"] {visibility: hidden !important; display: none !important;}
div[data-testid="stStatusWidget"] {visibility: hidden !important; display: none !important;}
.stAppDeployButton {display: none !important;}
div.stDeployButton {display: none !important;}
footer {visibility: hidden !important; display: none !important;}
button[title="View app in GitHub"] {display: none !important;}
a[href*="github.com"] {display: none !important;}
#manage-app-button {display: none !important;}
</style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

st.title("🏥 Robust (Min-Max) Medical Inventory Policy")
st.caption("Operations Research project OR_B_016 | Gaurav Singh (20253102) | Gaurav Verma (20253103) | "
           "Gayakvad Shrey (20253104) | Goripati Manish (20253105)")

# ---- Sidebar: the numbers you can change ----
st.sidebar.header("⚙️ Cost & Inventory Parameters")
c = st.sidebar.number_input("Unit Procurement Cost ($c):", value=UNIT_COST, min_value=0.1, step=0.1)
h = st.sidebar.number_input("Unit Holding Cost ($h):", value=HOLDING_COST, min_value=0.01, step=0.01, format="%.2f")
p = st.sidebar.number_input("Shortage Penalty Cost ($p):", value=SHORTAGE_COST, min_value=1.0, step=1.0)
budget = st.sidebar.number_input("Hospital Budget Limit ($B):", value=BUDGET, step=1000.0)

# ---- Model (used by every tab) ----
survey, D, D_labels = load_demand_states()
S = make_strategies(D)
S_names = ["S1: Lean Baseline", "S2: Buffer Stock", "S3: Wave Peak Stock", "S4: Robust Emergency Reserve"]
S_labels = [f"{name} ({qty:,} units)" for name, qty in zip(S_names, S)]
A = cost_matrix(S, D, c, h, p)
game = minimax(A)
best = game["best"]

# ---- Headline numbers ----
k1, k2, k3, k4 = st.columns(4)
k1.metric("Robust Minimax Strategy", f"S{best + 1}", f"{S[best]:,} units")
k2.metric("Worst-Case Loss Capped", f"${game['best_cost']:,.2f}",
          f"-${game['worst_case'][0] - game['best_cost']:,.2f} vs Lean", delta_color="normal")
k3.metric("Saddle Point Check", "Saddle Point Exists" if game["has_saddle_point"] else "No Saddle Point",
          "Pure Strategy" if game["has_saddle_point"] else "Mixed Strategy Needed")
k4.metric("Cost Convexity (Hessian)", "Strictly Convex", f"D1 = {h + p:.2f} > 0")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎲 1. Game Theory Minimax", "⚖️ 2. Oddments Method (2x2 game)", "📐 3. KKT Conditions",
    "🚚 4. Transportation (VAM)", "📊 5. Real Hospital Data"])

# ---- Tab 1: payoff matrix and minimax ----
with tab1:
    st.subheader("Game theory: decisions under uncertainty")
    st.write("We cannot predict the surge, so nature's demand is Player B (the opponent). "
             "The hospital (Player A) picks the stockpile whose **worst case** is smallest.")
    st.latex(r"\text{Minimax} = \min_i \left( \max_j a_{ij} \right)")

    table = pd.DataFrame(A, index=S_labels, columns=D_labels)
    table["Row Max (Worst-Case Loss)"] = game["worst_case"]
    table["Row Min"] = A.min(axis=1)
    st.dataframe(table.style.highlight_min(subset=["Row Max (Worst-Case Loss)"], color="#BBF7D0"))

    st.write(f"**Maximin Value (Max of Row Minima):** `${game['maximin']:,.2f}`")
    st.write(f"**Minimax Value (Min of Column Maxima):** `${game['minimax']:,.2f}`")
    st.success(f"🏆 **Optimal Robust Min-Max Decision:** Strategy **{S_labels[best]}** "
               f"with maximum worst-case cost capped at **${game['best_cost']:,.2f}**!")
    st.caption("Worst-case cost of each strategy (the minimax rule picks the lowest bar)")
    st.bar_chart(pd.Series(game["worst_case"], index=["S1 Lean", "S2 Buffer", "S3 Wave Peak", "S4 Reserve"]))

# ---- Tab 2: mixed strategy ----
with tab2:
    st.subheader("Mixed strategy for a 2x2 game (oddments method)")
    st.write("When there is no pure saddle point, we solve the 2x2 sub-game "
             "(S2 and S3 against surges D2 and D3) with oddments:")
    st.latex(r"P_1 = \frac{|c-d|}{|a-b| + |c-d|}, \quad P_2 = \frac{|a-b|}{|a-b| + |c-d|}, \quad "
             r"V = \frac{a|c-d| + c|a-b|}{|a-b| + |c-d|}")

    sub = A[1:3, 1:3]
    odd = oddments_2x2(sub)
    left, right = st.columns(2)
    left.write("**Reduced 2x2 payoff matrix:**")
    left.table(pd.DataFrame(sub, index=["Strategy S2", "Strategy S3"], columns=["Surge D2", "Surge D3"]))
    right.write("**Oddments:**")
    right.write(f"- Row 1: |c - d| = |{odd['c']} - {odd['d']}| = **{odd['row_oddments'][0]:.1f}**")
    right.write(f"- Row 2: |a - b| = |{odd['a']} - {odd['b']}| = **{odd['row_oddments'][1]:.1f}**")
    right.write(f"- Col 1: |b - d| = |{odd['b']} - {odd['d']}| = **{odd['col_oddments'][0]:.1f}**")
    right.write(f"- Col 2: |a - c| = |{odd['a']} - {odd['c']}| = **{odd['col_oddments'][1]:.1f}**")
    st.info(f"👉 **Optimal Probabilities (Hospital Strategy):** $P_1 = {odd['P1']}$, $P_2 = {odd['P2']}$")
    st.info(f"👉 **Game Value (Expected Cost V):** **${odd['value_of_game']:,.2f}**")

# ---- Tab 3: KKT ----
with tab3:
    st.subheader("Non-linear programming and KKT conditions")
    st.write(f"**Convexity test (Hessian minor):** $D_1 = f''(x) = h + p = {h + p:.2f} > 0$. "
             "The Hessian is positive definite, so the cost is **strictly convex** and has a global minimum.")
    st.latex(r"\min f(x) \;\; \text{s.t.} \;\; c\,x - B \le 0,\; x \ge 0 \qquad "
             r"L(x,\lambda) = f(x) + \lambda\,(c\,x - B)")

    kkt = kkt_order_quantity(D, c, h, p, budget)
    m1, m2, m3 = st.columns(3)
    m1.metric("Critical Fractile (p-c)/(p+h)", f"{kkt['critical_fractile']:.4f}")
    m2.metric("Optimal Order Quantity (x*)", f"{kkt['x']:,} units")
    m3.metric("Lagrange Multiplier (λ)", f"{kkt['lambda']}")
    st.info(f"📌 **KKT Case Outcome:** {kkt['case']}")

# ---- Tab 4: transportation ----
with tab4:
    st.subheader("Transportation model: Vogel's Approximation Method (VAM)")
    st.write("Each step finds the row or column with the biggest penalty (the gap between its two "
             "cheapest costs) and ships as much as possible on its cheapest cell.")
    depots = ["Central Depot 1", "Central Depot 2"]
    clusters = ["Hospital Cluster A", "Hospital Cluster B", "Hospital Cluster C"]
    ship, total = vam(SHIP_COST, DEPOT_SUPPLY, CLUSTER_DEMAND)
    left, right = st.columns(2)
    left.write("**Shipping cost per box, depot → cluster:**")
    left.table(pd.DataFrame(SHIP_COST, index=depots, columns=clusters))
    right.write("**VAM allocation (units shipped):**")
    right.table(pd.DataFrame(ship, index=depots, columns=clusters))
    st.success(f"🚚 **Total VAM Transportation Cost:** **${total:,.2f}**")

# ---- Tab 5: the real data ----
with tab5:
    st.subheader("Real hospital COVID-19 PPE protocols (from googledoc.png)")
    st.write("Crowdsourced from frontline physicians in New York, SF Bay Area, Toronto, Panama and more:")
    st.dataframe(survey)

st.caption("Operations Research Project OR_B_016 | Academic Year 2025-2026")
