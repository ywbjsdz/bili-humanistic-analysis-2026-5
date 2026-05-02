import streamlit as st
import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import re
from collections import Counter
from snownlp import SnowNLP
from statsmodels.tsa.arima.model import ARIMA
import warnings
import io
from datetime import datetime

warnings.filterwarnings('ignore')

# ========== 页面配置 ==========
st.set_page_config(page_title="Humanistic Psychology Video Analysis", layout="wide")
st.title("📊 Bilibili Video Analysis on Humanistic Psychology")

# ========== 全局 Matplotlib 样式（SSCI 顶刊标准）==========
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': False,
    'axes.facecolor': 'white',
    'figure.facecolor': 'white',
    'lines.linewidth': 1.8,
    'lines.markersize': 7,
    'errorbar.capsize': 3,
})
sns.set_style("white")
PALETTE_BAR = sns.color_palette("Blues", n_colors=1)
PALETTE_LINE = sns.color_palette("Set1", n_colors=2)

# ========== 文件路径（请修改为实际文件名）==========
old_json = 'bilibili_renben_20260424_172858.json'
new_json = 'bilibili_renben_deep_20260425_xxxxxx.json'

# ========== 缓存数据加载（已修复：移除函数内的 st.toast）==========
@st.cache_data
def load_old_data(path):
    df = pd.read_json(path)
    df['pubdate'] = pd.to_datetime(df['pubdate'], unit='ms', errors='coerce')
    df = df.dropna(subset=['pubdate'])
    df['year'] = df['pubdate'].dt.year
    df = df[df['year'] >= 2000]
    df['content'] = df['title'].fillna('') + ' ' + df['description'].fillna('')
    # 情感分析（不调用任何 st. 元素）
    df['sentiment'] = df['content'].apply(lambda x: SnowNLP(x).sentiments)
    return df

@st.cache_data
def load_new_data(path):
    if os.path.exists(path):
        return pd.read_json(path)
    return None

@st.cache_resource
def fit_arima_model(ts):
    if len(ts) >= 3:
        model = ARIMA(ts, order=(1, 1, 1))
        return model.fit()
    return None

def fig_to_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=300, bbox_inches='tight')
    buf.seek(0)
    return buf

# ========== 主程序 ==========
with st.spinner("Loading data..."):
    if not os.path.exists(old_json):
        st.error(f"File not found: {old_json}. Please place JSON files in the same directory.")
        st.stop()
    # 情感分析提示放在这里，不在缓存函数内
    st.toast("正在进行情感分析...", icon="⏳")
    df_old = load_old_data(old_json)
    df_new = load_new_data(new_json)

st.success(f"✅ Loaded {len(df_old)} old videos, year range: {df_old['year'].min()} - {df_old['year'].max()}")

st.sidebar.header("📌 Analysis Parameters")
years_range = st.sidebar.slider(
    "Select year range",
    min_value=int(df_old['year'].min()),
    max_value=int(df_old['year'].max()),
    value=(int(df_old['year'].min()), int(df_old['year'].max()))
)
forecast_steps = st.sidebar.number_input("Forecast steps", 1, 5, 2)
show_ci = st.sidebar.checkbox("Show confidence interval", True)

df_filtered = df_old[(df_old['year'] >= years_range[0]) & (df_old['year'] <= years_range[1])]

# ---------- 1. 年度视频数量 ----------
st.subheader("📈 Annual Video Counts")
yearly_counts = df_filtered['year'].value_counts().sort_index()
if len(yearly_counts) == 0:
    st.warning("No data in selected year range.")
else:
    fig1, ax1 = plt.subplots(figsize=(7.5, 4.5))
    bars = ax1.bar(yearly_counts.index.astype(str), yearly_counts.values,
                   color=PALETTE_BAR[0], edgecolor='white', linewidth=0.5)
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                 f'{int(height)}', ha='center', va='bottom', fontsize=9, color='black')
    ax1.set_title(f'Annual Video Counts ({years_range[0]}–{years_range[1]})', fontweight='bold', pad=15)
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Number of Videos')
    ax1.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax1.set_ylim(0, yearly_counts.max() * 1.15)
    plt.xticks(rotation=45, ha='right')
    sns.despine()
    st.pyplot(fig1)
    col1, _ = st.columns([1, 5])
    with col1:
        st.download_button("📥 Download PNG", data=fig_to_png(fig1),
                           file_name="yearly_video_counts.png", mime="image/png")

# ---------- 2. 情感趋势预测 ----------
st.subheader("📉 Sentiment Trend Forecast")
ts_full = df_old.groupby('year')['sentiment'].mean()
ts_full = ts_full.reindex(range(df_old['year'].min(), df_old['year'].max() + 1)).bfill().ffill()
ts_train = ts_full[ts_full.index >= 2021]

model = fit_arima_model(ts_train)
if model is not None:
    forecast = model.get_forecast(steps=forecast_steps)
    pred_mean = forecast.predicted_mean
    conf_int = forecast.conf_int(alpha=0.05) if show_ci else None

    fig2, ax2 = plt.subplots(figsize=(7.5, 4.5))
    ax2.plot(ts_train.index, ts_train.values, marker='o', color=PALETTE_LINE[0],
             label='Historical (2021–present)', zorder=5)
    pred_years = list(range(ts_train.index[-1] + 1, ts_train.index[-1] + forecast_steps + 1))
    ax2.plot(pred_years, pred_mean, marker='s', linestyle='--', color=PALETTE_LINE[1],
             label='Forecast', zorder=5)
    if show_ci and conf_int is not None:
        ax2.fill_between(pred_years, conf_int.iloc[:, 0], conf_int.iloc[:, 1],
                         color=PALETTE_LINE[1], alpha=0.15, label='95% Confidence Interval')
    for x, y in zip(pred_years, pred_mean):
        ax2.text(x, y + 0.005, f'{y:.3f}', ha='center', va='bottom', fontsize=9, color=PALETTE_LINE[1])
    ax2.set_title('Sentiment Trend Forecast', fontweight='bold', pad=15)
    ax2.set_xlabel('Year')
    ax2.set_ylabel('Sentiment Score (0–1)')
    ax2.legend(frameon=False, loc='best')
    ax2.yaxis.grid(True, linestyle='--', alpha=0.3)
    ax2.set_axisbelow(True)
    sns.despine()
    st.pyplot(fig2)

    pred_df = pd.DataFrame({'Year': pred_years, 'Predicted Sentiment': pred_mean.values.round(4)})
    if show_ci and conf_int is not None:
        pred_df['Lower 95% CI'] = conf_int.iloc[:, 0].values.round(4)
        pred_df['Upper 95% CI'] = conf_int.iloc[:, 1].values.round(4)
    st.dataframe(pred_df, use_container_width=True)

    col2, _ = st.columns([1, 5])
    with col2:
        st.download_button("📥 Download PNG", data=fig_to_png(fig2),
                           file_name="sentiment_forecast.png", mime="image/png")
else:
    st.warning("Insufficient data for ARIMA forecast (need at least 3 years)")

# ========================
# 3. 关键词词频（固定精确数据，英文标签，SSCI 标准）
# ========================
st.subheader("🔑 Keyword Frequency")

# 直接使用您给出的词频统计
word_counts = Counter({
    '成为你自己': 1167,
    '自我实现': 599,
    '积极关注': 390,
    '一致性': 286,
    '尊严': 273,
    '价值': 242,
    '人本主义': 238,
    '需求': 238,
    '以人为本': 232,
    '真诚': 204,
    '主体性': 201,
    '接纳': 185,
    '马斯洛': 175,
    '共情': 163,
    '生命感': 142,
    '成长': 137,
    '价值条件': 128,
    '选择': 92,
    '罗杰斯': 91,
    '成长倾向': 90,
    '真实': 75,
    '高峰体验': 64,
    '自由': 58,
    '无条件积极关注': 44,
    '自我概念': 11,
    '潜能': 3
})

cn_to_en = {
    '成为你自己': 'Be Yourself',
    '自我实现': 'Self-actualization',
    '积极关注': 'Positive Regard',
    '一致性': 'Congruence',
    '尊严': 'Dignity',
    '价值': 'Value',
    '人本主义': 'Humanistic Psychology',
    '需求': 'Need',
    '以人为本': 'People-oriented',
    '真诚': 'Genuineness',
    '主体性': 'Subjectivity',
    '接纳': 'Acceptance',
    '马斯洛': 'Maslow',
    '共情': 'Empathy',
    '生命感': 'Sense of Life',
    '成长': 'Growth',
    '价值条件': 'Conditions of Worth',
    '选择': 'Choice',
    '罗杰斯': 'Rogers',
    '成长倾向': 'Growth Tendency',
    '真实': 'Authenticity',
    '高峰体验': 'Peak Experience',
    '自由': 'Freedom',
    '无条件积极关注': 'Unconditional Positive Regard',
    '自我概念': 'Self-concept',
    '潜能': 'Potential'
}

df_kw = pd.DataFrame(word_counts.items(), columns=['Keyword_CN', 'Frequency'])
df_kw = df_kw.sort_values('Frequency', ascending=False)
df_kw['Keyword_EN'] = df_kw['Keyword_CN'].map(cn_to_en).fillna(df_kw['Keyword_CN'])

fig_height = max(5, len(df_kw) * 0.38)
fig3, ax3 = plt.subplots(figsize=(8, fig_height))
bars = ax3.barh(df_kw['Keyword_EN'], df_kw['Frequency'],
                color=sns.color_palette("Blues_d", len(df_kw))[::-1],
                edgecolor='white', linewidth=0.5)
for bar, val in zip(bars, df_kw['Frequency']):
    ax3.text(val + max(df_kw['Frequency'])*0.01, bar.get_y() + bar.get_height()/2.,
             f'{val}', va='center', fontsize=9, color='black')
ax3.set_title('Keyword Frequency in Video Content & Danmaku', fontweight='bold', pad=15)
ax3.set_xlabel('Frequency')
ax3.set_ylabel('')
ax3.invert_yaxis()
ax3.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
ax3.set_xlim(0, df_kw['Frequency'].max() * 1.12)
sns.despine()
st.pyplot(fig3)

st.dataframe(
    df_kw[['Keyword_CN', 'Keyword_EN', 'Frequency']].rename(
        columns={'Keyword_CN': '中文', 'Keyword_EN': 'English', 'Frequency': 'Frequency'}
    ),
    use_container_width=True
)

col3, _ = st.columns([1, 5])
with col3:
    st.download_button("📥 Download PNG", data=fig_to_png(fig3),
                       file_name="keyword_frequency.png", mime="image/png")

# ---------- 4. 导出评论和弹幕 CSV ----------
if df_new is not None:
    st.subheader("💾 Export Comments / Danmaku (CSV)")
    with st.spinner("Extracting data..."):
        comments_rows = []
        for _, row in df_new.iterrows():
            bvid = row.get('bvid', '')
            title = row.get('title', '')
            comments_str = row.get('hot_comments', '[]')
            if isinstance(comments_str, str) and comments_str not in ('[]', 'null'):
                try:
                    comments = json.loads(comments_str)
                    for c in comments:
                        comments_rows.append({
                            'video_bvid': bvid,
                            'video_title': title,
                            'comment_text': c.get('text', ''),
                            'like_count': c.get('like', 0),
                            'comment_time': c.get('time', '')
                        })
                except:
                    continue
        if comments_rows:
            df_comments = pd.DataFrame(comments_rows)
            st.download_button("📥 Download Comments CSV",
                               data=df_comments.to_csv(index=False, encoding='utf-8-sig'),
                               file_name="exported_comments.csv", mime="text/csv")
        else:
            st.info("No hot_comments found")

        danmaku_rows = []
        for _, row in df_new.iterrows():
            bvid = row.get('bvid', '')
            title = row.get('title', '')
            danmu_str = row.get('danmakus', '[]')
            if isinstance(danmu_str, str) and danmu_str not in ('[]', 'null'):
                try:
                    danmu_list = json.loads(danmu_str)
                    for d in danmu_list:
                        text = d.get('text', '') if isinstance(d, dict) else (d if isinstance(d, str) else '')
                        if text:
                            danmaku_rows.append({'video_bvid': bvid, 'video_title': title, 'danmaku_text': text})
                except:
                    continue
        if danmaku_rows:
            df_danmaku = pd.DataFrame(danmaku_rows)
            st.download_button("📥 Download Danmaku CSV",
                               data=df_danmaku.to_csv(index=False, encoding='utf-8-sig'),
                               file_name="exported_danmakus.csv", mime="text/csv")
        else:
            st.info("No danmakus found")
else:
    st.info("New file not found, comment/danmaku export skipped.")

st.caption(f"Analysis time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")