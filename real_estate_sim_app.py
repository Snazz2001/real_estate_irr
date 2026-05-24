"""
Real Estate Investment Monte Carlo Simulator
Portable Streamlit App — run with: streamlit run real_estate_sim_app.py
Dependencies: pip install streamlit numpy numpy-financial pandas matplotlib
"""

import io
import numpy as np
import numpy_financial as npf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import streamlit as st

# 1. 设置 Mac 自带的高清中文字体（黑体）
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS'] 
# 2. 正常显示负号（防止蒙特卡洛模拟出现负收益率时负号变方块）
plt.rcParams['axes.unicode_minus'] = False

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="房产投资 Monte Carlo 模拟器",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0f1117;
    border-right: 1px solid #1e2130;
}
section[data-testid="stSidebar"] * {
    color: #c8cfe8 !important;
}
section[data-testid="stSidebar"] .stSlider > label,
section[data-testid="stSidebar"] .stNumberInput > label,
section[data-testid="stSidebar"] .stSelectbox > label {
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #6b7599 !important;
}
section[data-testid="stSidebar"] h3 {
    font-family: 'DM Serif Display', serif !important;
    color: #e8eaf6 !important;
    font-size: 1.05rem;
    margin-top: 1.4rem;
    padding-top: 0.8rem;
    border-top: 1px solid #1e2130;
}

/* Main area */
.main .block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

/* Title block */
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.6rem;
    color: #1a1f36;
    line-height: 1.1;
    margin-bottom: 0.2rem;
}
.hero-sub {
    font-size: 0.9rem;
    color: #6b7599;
    letter-spacing: 0.04em;
    margin-bottom: 2rem;
}

/* KPI cards */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 14px;
    margin-bottom: 2rem;
}
.kpi-card {
    background: #fff;
    border: 1px solid #e4e8f0;
    border-radius: 12px;
    padding: 18px 16px 14px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}
.kpi-label {
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #8892b0;
    margin-bottom: 6px;
}
.kpi-value {
    font-family: 'DM Serif Display', serif;
    font-size: 1.9rem;
    color: #1a1f36;
    line-height: 1;
}
.kpi-value.good  { color: #10b981; }
.kpi-value.warn  { color: #f59e0b; }
.kpi-value.bad   { color: #ef4444; }
.kpi-note {
    font-size: 0.72rem;
    color: #8892b0;
    margin-top: 4px;
}

/* Section headers */
.section-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.3rem;
    color: #1a1f36;
    margin-bottom: 0.8rem;
    padding-bottom: 6px;
    border-bottom: 2px solid #e4e8f0;
}

/* Quantile table */
.qt-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
}
.qt-table th {
    background: #f0f3fa;
    color: #4a5568;
    padding: 8px 12px;
    text-align: center;
    font-weight: 600;
    border: 1px solid #e2e8f0;
}
.qt-table td {
    padding: 8px 12px;
    text-align: center;
    border: 1px solid #e2e8f0;
    color: #1a202c;
}
.qt-table tr:nth-child(even) td { background: #f8fafc; }

/* Buttons */
div.stButton > button {
    background: #1a1f36;
    color: #fff;
    border: none;
    border-radius: 8px;
    padding: 0.5rem 1.4rem;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.85rem;
    letter-spacing: 0.04em;
    font-weight: 500;
    cursor: pointer;
    transition: background 0.2s;
}
div.stButton > button:hover { background: #2d3561; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar: Parameters ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏙️ 参数设置")

    st.markdown("### 📌 基础假设")
    purchase_price = st.number_input(
        "购房总价（AED / ¥）", min_value=500_000, max_value=50_000_000,
        value=2_000_000, step=100_000, format="%d"
    )
    down_payment_rate = st.slider(
        "首付比例 (%)", min_value=10, max_value=80, value=30, step=5
    ) / 100
    loan_term_years = st.slider(
        "贷款年限（年）", min_value=5, max_value=30, value=25, step=1
    )
    n_simulations = st.select_slider(
        "模拟次数", options=[1_000, 5_000, 10_000, 20_000], value=10_000
    )

    st.markdown("### 📈 房价年增长率")
    appreciation_mu = st.slider(
        "均值 (%)", min_value=0.0, max_value=15.0, value=5.5, step=0.5
    ) / 100
    appreciation_sigma = st.slider(
        "标准差 (%)", min_value=0.5, max_value=10.0, value=3.5, step=0.5
    ) / 100

    st.markdown("### 🏠 初始租金收益率（三角分布）")
    rent_min = st.slider("最小值 (%)", 1.0, 8.0, 4.5, 0.5) / 100
    rent_mode = st.slider("众数 (%)", 1.0, 12.0, 6.5, 0.5) / 100
    rent_max = st.slider("最大值 (%)", 2.0, 15.0, 8.5, 0.5) / 100

    st.markdown("### 🔒 年空置率（Beta 分布）")
    vacancy_alpha = st.slider("Alpha", 0.5, 10.0, 2.5, 0.5)
    vacancy_beta  = st.slider("Beta",  0.5, 20.0, 7.5, 0.5)
    st.caption(f"期望空置率 ≈ {vacancy_alpha/(vacancy_alpha+vacancy_beta):.1%}")

    st.markdown("### 💳 贷款利率（正态分布）")
    loan_rate_mu    = st.slider("均值 (%)",   1.0, 12.0, 4.5, 0.25) / 100
    loan_rate_sigma = st.slider("标准差 (%)", 0.1,  3.0, 0.7, 0.1)  / 100

    st.markdown("### 📅 持有年限（离散概率）")
    col_a, col_b = st.columns(2)
    with col_a:
        p5  = st.number_input("5年 (%)", 0, 100, 15, 5)
        p6  = st.number_input("6年 (%)", 0, 100, 25, 5)
        p7  = st.number_input("7年 (%)", 0, 100, 30, 5)
    with col_b:
        p8  = st.number_input("8年 (%)", 0, 100, 20, 5)
        p10 = st.number_input("10年 (%)", 0, 100, 10, 5)
    raw_probs = [p5, p6, p7, p8, p10]
    total_p   = sum(raw_probs)
    if total_p == 0:
        st.error("概率总和不能为 0")
        st.stop()
    holding_probs = [p / total_p for p in raw_probs]
    st.caption(f"归一化后: {[f'{p:.0%}' for p in holding_probs]}")

    st.markdown("### 🔧 维护 + 物业费率")
    maintenance_rate = st.slider(
        "年费率（占房价 %）", 0.5, 5.0, 1.5, 0.25
    ) / 100

    run_btn = st.button("▶ 运行模拟", use_container_width=True)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">房产投资 Monte Carlo 模拟器</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">基于随机参数的 IRR 分布分析 · 含贷款杠杆 · 迪拜 / 全球市场通用</div>',
    unsafe_allow_html=True
)

# ── Run simulation ────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def run_simulation(
    purchase_price, down_payment_rate, loan_term_years, n_simulations,
    appreciation_mu, appreciation_sigma,
    rent_min, rent_mode, rent_max,
    vacancy_alpha, vacancy_beta,
    loan_rate_mu, loan_rate_sigma,
    holding_probs, maintenance_rate, seed=42
):
    np.random.seed(seed)
    holding_years_options = [5, 6, 7, 8, 10]
    results = []

    for _ in range(n_simulations):
        app_rate   = np.random.normal(appreciation_mu, appreciation_sigma)
        rent_yield = np.random.triangular(rent_min, rent_mode, rent_max)
        vac_rate   = np.random.beta(vacancy_alpha, vacancy_beta)
        loan_rate  = np.random.normal(loan_rate_mu, loan_rate_sigma)
        hold_yrs   = np.random.choice(holding_years_options, p=holding_probs)

        down       = purchase_price * down_payment_rate
        loan_amt   = purchase_price - down

        monthly_r  = max(loan_rate, 1e-6) / 12
        months_    = loan_term_years * 12
        monthly_pmt = -npf.pmt(monthly_r, months_, loan_amt)
        annual_pmt  = monthly_pmt * 12

        cash_flows = [-down]
        cur_val    = purchase_price
        rem_loan   = loan_amt

        for yr in range(1, hold_yrs + 1):
            rent_income  = cur_val * rent_yield * (1 - vac_rate)
            maint_cost   = cur_val * maintenance_rate
            net_cf       = rent_income - maint_cost - annual_pmt
            cash_flows.append(net_cf)
            cur_val  *= (1 + app_rate)
            
            # ✅ 修复：标准的等额本息剩余本金精算
            remaining_years = loan_term_years - yr
            if remaining_years > 0:
                rem_loan = -npf.pv(monthly_r, remaining_years * 12, monthly_pmt)
            else:
                rem_loan = 0

        net_sale         = cur_val - max(rem_loan, 0)
        cash_flows[-1]  += net_sale

        try:
            irr = npf.irr(cash_flows)
            irr = -1.0 if np.isnan(irr) else irr
        except Exception:
            irr = -1.0

        results.append({
            "持有年限": hold_yrs,
            "房价增长率": round(app_rate, 5),
            "租金收益率": round(rent_yield, 5),
            "空置率": round(vac_rate, 5),
            "贷款利率": round(loan_rate, 5),
            "IRR": round(irr, 6),
            "初始投入（首付）": round(down, 0),
            "最终房产价值": round(cur_val, 0),
        })

    return pd.DataFrame(results)


with st.spinner("🎲 模拟中，请稍候…"):
    df = run_simulation(
        purchase_price, down_payment_rate, loan_term_years, n_simulations,
        appreciation_mu, appreciation_sigma,
        rent_min, rent_mode, rent_max,
        vacancy_alpha, vacancy_beta,
        loan_rate_mu, loan_rate_sigma,
        tuple(holding_probs), maintenance_rate,
    )

# ── KPI Cards ─────────────────────────────────────────────────────────────────
mean_irr   = df["IRR"].mean()
med_irr    = df["IRR"].median()
std_irr    = df["IRR"].std()
loss_prob  = (df["IRR"] < 0).mean()
great_prob = (df["IRR"] > 0.10).mean()

def irr_color(v):
    if v > 0.08: return "good"
    if v > 0.03: return "warn"
    return "bad"

kpi_html = f"""
<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-label">平均 IRR</div>
    <div class="kpi-value {irr_color(mean_irr)}">{mean_irr:.2%}</div>
    <div class="kpi-note">算术均值</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">中位数 IRR</div>
    <div class="kpi-value {irr_color(med_irr)}">{med_irr:.2%}</div>
    <div class="kpi-note">50th 分位</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">IRR 标准差</div>
    <div class="kpi-value">{std_irr:.2%}</div>
    <div class="kpi-note">收益波动性</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">亏损概率</div>
    <div class="kpi-value {'bad' if loss_prob > 0.15 else 'warn' if loss_prob > 0.05 else 'good'}">{loss_prob:.2%}</div>
    <div class="kpi-note">IRR &lt; 0</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">IRR &gt; 10%</div>
    <div class="kpi-value {'good' if great_prob > 0.4 else 'warn'}">{great_prob:.2%}</div>
    <div class="kpi-note">优秀收益概率</div>
  </div>
</div>
"""
st.markdown(kpi_html, unsafe_allow_html=True)

# ── Quantile Table ────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">分位数分析</div>', unsafe_allow_html=True)

quantiles = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
q_vals = df["IRR"].quantile(quantiles)
q_labels = ["5%", "10%", "25%", "50%（中位）", "75%", "90%", "95%"]

th_row = "".join(f"<th>{l}</th>" for l in q_labels)
td_row = "".join(f"<td>{v:.2%}</td>" for v in q_vals)

st.markdown(
    f'<table class="qt-table"><thead><tr>{th_row}</tr></thead>'
    f'<tbody><tr>{td_row}</tr></tbody></table>',
    unsafe_allow_html=True
)

st.markdown("<br>", unsafe_allow_html=True)

# ── Charts ────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">可视化分析</div>', unsafe_allow_html=True)

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.patch.set_facecolor("#f8fafc")

palette = {"hist": "#3b5bdb", "mean": "#e63946", "med": "#2ec4b6",
           "box": "#f4a261", "scatter": "#6c63ff", "bar": "#3b5bdb"}

# 1. IRR 分布直方图
ax1 = axes[0, 0]
ax1.set_facecolor("#ffffff")
ax1.hist(df["IRR"], bins=120, color=palette["hist"], alpha=0.85, edgecolor="none")
ax1.axvline(mean_irr, color=palette["mean"], lw=1.8, linestyle="--",
            label=f"均值 {mean_irr:.2%}")
ax1.axvline(med_irr,  color=palette["med"],  lw=1.8, linestyle=":",
            label=f"中位数 {med_irr:.2%}")
ax1.axvline(0, color="#adb5bd", lw=1.2, alpha=0.6)
ax1.set_title("IRR 分布直方图", fontsize=12, fontweight="bold", pad=8)
ax1.set_xlabel("内部收益率 (IRR)")
ax1.set_ylabel("模拟次数")
ax1.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
ax1.legend(fontsize=9)
ax1.spines[["top", "right"]].set_visible(False)

# 2. IRR 箱线图（按持有年限）
ax2 = axes[0, 1]
ax2.set_facecolor("#ffffff")
groups = [df[df["持有年限"] == y]["IRR"].values for y in [5, 6, 7, 8, 10]]
bp = ax2.boxplot(groups, labels=["5年", "6年", "7年", "8年", "10年"],
                 patch_artist=True, notch=False,
                 medianprops=dict(color=palette["mean"], lw=2))
colors_box = ["#dbe4ff", "#bac8ff", "#91a7ff", "#748ffc", "#5c7cfa"]
for patch, c in zip(bp["boxes"], colors_box):
    patch.set_facecolor(c)
ax2.set_title("IRR 分布（按持有年限）", fontsize=12, fontweight="bold", pad=8)
ax2.set_xlabel("持有年限")
ax2.set_ylabel("IRR")
ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
ax2.spines[["top", "right"]].set_visible(False)

# 3. 房价增长率 vs IRR 散点图
ax3 = axes[1, 0]
ax3.set_facecolor("#ffffff")
sample = df.sample(min(3000, len(df)), random_state=1)
sc = ax3.scatter(sample["房价增长率"], sample["IRR"],
                 c=sample["持有年限"], cmap="Blues",
                 alpha=0.35, s=8, linewidths=0)
ax3.axhline(0, color="#adb5bd", lw=1, alpha=0.7)
ax3.set_title("房价增长率 vs IRR（抽样3000）", fontsize=12, fontweight="bold", pad=8)
ax3.set_xlabel("房价年增长率")
ax3.set_ylabel("IRR")
ax3.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
ax3.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
cbar = fig.colorbar(sc, ax=ax3)
cbar.set_label("持有年限", fontsize=9)
ax3.spines[["top", "right"]].set_visible(False)

# 4. IRR 累积分布
ax4 = axes[1, 1]
ax4.set_facecolor("#ffffff")
irr_sorted = np.sort(df["IRR"].values)
cdf = np.arange(1, len(irr_sorted) + 1) / len(irr_sorted)
ax4.plot(irr_sorted, cdf, color=palette["hist"], lw=2)
ax4.axvline(0,        color=palette["mean"], lw=1.5, linestyle="--", alpha=0.8,
            label="IRR=0 盈亏平衡")
ax4.axvline(mean_irr, color=palette["med"],  lw=1.5, linestyle=":",  alpha=0.8,
            label=f"均值 {mean_irr:.2%}")
ax4.fill_between(irr_sorted, cdf,
                 where=irr_sorted < 0, alpha=0.12, color=palette["mean"])
ax4.set_title("IRR 累积概率分布 (CDF)", fontsize=12, fontweight="bold", pad=8)
ax4.set_xlabel("IRR")
ax4.set_ylabel("累积概率")
ax4.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
ax4.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
ax4.legend(fontsize=9)
ax4.spines[["top", "right"]].set_visible(False)

plt.tight_layout(pad=2.5)

# Display chart
st.pyplot(fig, use_container_width=True)
plt.close(fig)

# ── IRR by Holding Year — bar chart ──────────────────────────────────────────
st.markdown('<div class="section-title">各持有年限 — 平均 IRR 对比</div>', unsafe_allow_html=True)

fig2, ax = plt.subplots(figsize=(8, 3.5))
fig2.patch.set_facecolor("#f8fafc")
ax.set_facecolor("#ffffff")

by_year = df.groupby("持有年限")["IRR"].mean()
bar_colors = ["#5c7cfa" if v > 0 else "#ef4444" for v in by_year.values]
bars = ax.bar([f"{y}年" for y in by_year.index], by_year.values,
              color=bar_colors, alpha=0.85, width=0.55, edgecolor="none")
ax.axhline(0, color="#adb5bd", lw=1)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
for bar, val in zip(bars, by_year.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
            f"{val:.2%}", ha="center", va="bottom", fontsize=9, fontweight="600")
ax.set_title("各持有年限平均 IRR", fontsize=11, fontweight="bold")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(left=False)

plt.tight_layout()
st.pyplot(fig2, use_container_width=True)
plt.close(fig2)

# ── Data Table + Download ─────────────────────────────────────────────────────
st.markdown('<div class="section-title">模拟数据（前 500 行预览）</div>', unsafe_allow_html=True)

display_df = df.copy()
for col in ["IRR", "房价增长率", "租金收益率", "空置率", "贷款利率"]:
    display_df[col] = display_df[col].map("{:.2%}".format)
display_df["初始投入（首付）"] = display_df["初始投入（首付）"].map("{:,.0f}".format)
display_df["最终房产价值"]     = display_df["最终房产价值"].map("{:,.0f}".format)

st.dataframe(display_df.head(500), use_container_width=True, height=320)

# ── Download Buttons ──────────────────────────────────────────────────────────
col1, col2, col3 = st.columns([1, 1, 3])

with col1:
    csv_buf = io.BytesIO()
    df.to_csv(csv_buf, index=False, encoding="utf-8-sig")
    st.download_button(
        label="⬇ 下载 CSV",
        data=csv_buf.getvalue(),
        file_name="real_estate_mc_results.csv",
        mime="text/csv",
    )

with col2:
    img_buf = io.BytesIO()
    # Regenerate figure for download (already closed above)
    fig_dl, axes_dl = plt.subplots(2, 2, figsize=(14, 9))
    fig_dl.patch.set_facecolor("#f8fafc")
    ax1d, ax2d, ax3d, ax4d = axes_dl.flatten()

    ax1d.set_facecolor("#ffffff")
    ax1d.hist(df["IRR"], bins=120, color=palette["hist"], alpha=0.85, edgecolor="none")
    ax1d.axvline(mean_irr, color=palette["mean"], lw=1.8, linestyle="--", label=f"均值 {mean_irr:.2%}")
    ax1d.axvline(med_irr,  color=palette["med"],  lw=1.8, linestyle=":", label=f"中位数 {med_irr:.2%}")
    ax1d.set_title("IRR 分布直方图", fontsize=12, fontweight="bold")
    ax1d.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax1d.legend(fontsize=9); ax1d.spines[["top","right"]].set_visible(False)

    groups_dl = [df[df["持有年限"] == y]["IRR"].values for y in [5,6,7,8,10]]
    bp2 = ax2d.boxplot(groups_dl, labels=["5年","6年","7年","8年","10年"],
                       patch_artist=True, medianprops=dict(color=palette["mean"], lw=2))
    for patch, c in zip(bp2["boxes"], colors_box):
        patch.set_facecolor(c)
    ax2d.set_title("IRR 分布（按持有年限）", fontsize=12, fontweight="bold")
    ax2d.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax2d.spines[["top","right"]].set_visible(False)

    sc2 = ax3d.scatter(sample["房价增长率"], sample["IRR"],
                       c=sample["持有年限"], cmap="Blues", alpha=0.35, s=8)
    ax3d.set_title("房价增长率 vs IRR", fontsize=12, fontweight="bold")
    ax3d.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax3d.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax3d.spines[["top","right"]].set_visible(False)

    ax4d.plot(irr_sorted, cdf, color=palette["hist"], lw=2)
    ax4d.set_title("IRR 累积概率分布", fontsize=12, fontweight="bold")
    ax4d.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax4d.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax4d.spines[["top","right"]].set_visible(False)

    plt.tight_layout(pad=2.5)
    fig_dl.savefig(img_buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig_dl)

    st.download_button(
        label="⬇ 下载图表 PNG",
        data=img_buf.getvalue(),
        file_name="real_estate_mc_charts.png",
        mime="image/png",
    )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<small style='color:#8892b0'>本模拟仅供参考，不构成投资建议。"
    "结果基于随机参数假设，实际投资结果可能有较大差异。</small>",
    unsafe_allow_html=True
)
