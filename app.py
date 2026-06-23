from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import io, base64, warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from scipy.stats import gaussian_kde

warnings.filterwarnings('ignore')

app = Flask(__name__)

# ── Palette ───────────────────────────────────────────────────────────────────
DARK_BG  = "#07090f"
CARD_BG  = "#0e1219"
SURFACE  = "#131924"
RAISED   = "#1a2333"
CYAN     = "#00d4ff"
GREEN    = "#1fd67c"
RED      = "#ff4565"
GOLD     = "#f5c842"
PURPLE   = "#a78bfa"
TEXT_HI  = "#c8d4e8"
TEXT_MID = "#7a8faa"
TEXT_LO  = "#3f5068"

TEAM_COLORS = {
    'Islamabad United':  '#e74c3c',
    'Karachi Kings':     '#0984e3',
    'Lahore Qalandars':  '#2ecc71',
    'Multan Sultans':    '#27ae60',
    'Peshawar Zalmi':    '#f1c40f',
    'Quetta Gladiators': '#8e44ad',
}

# ── Global state ──────────────────────────────────────────────────────────────
feature_columns  = []
numerical_cols   = ['target', 'wickets_left', 'runs_required', 'rrr',
                    'pressure_squared', 'balls_per_wicket']
scaler           = StandardScaler()
rf_model         = None
app_accuracies   = {}
graphs_base64    = {}
data_summary_html = ""
model_accuracy_text = "N/A"
auc_text         = "N/A"
f1_text          = "N/A"
cv_text          = "N/A"
train_rows       = 0
test_rows        = 0
model_init_error = None

team_logos = {
    'Islamabad United':  'https://ui-avatars.com/api/?name=IU&background=e74c3c&color=fff&rounded=true&bold=true&size=128',
    'Karachi Kings':     'https://ui-avatars.com/api/?name=KK&background=0984e3&color=fff&rounded=true&bold=true&size=128',
    'Lahore Qalandars':  'https://ui-avatars.com/api/?name=LQ&background=2ecc71&color=fff&rounded=true&bold=true&size=128',
    'Multan Sultans':    'https://ui-avatars.com/api/?name=MS&background=27ae60&color=fff&rounded=true&bold=true&size=128',
    'Peshawar Zalmi':    'https://ui-avatars.com/api/?name=PZ&background=f1c40f&color=000&rounded=true&bold=true&size=128',
    'Quetta Gladiators': 'https://ui-avatars.com/api/?name=QG&background=8e44ad&color=fff&rounded=true&bold=true&size=128',
}

# ── Chart helpers ─────────────────────────────────────────────────────────────
def set_dark_style(ax, fig, title="", xlabel="", ylabel=""):
    fig.patch.set_facecolor(CARD_BG)
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=TEXT_MID, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(TEXT_LO)
    ax.xaxis.label.set_color(TEXT_MID)
    ax.yaxis.label.set_color(TEXT_MID)
    ax.set_title(title, color=TEXT_HI, fontsize=11, fontweight='bold', pad=10)
    if xlabel: ax.set_xlabel(xlabel, fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(axis='y', color=TEXT_LO, alpha=0.25, linewidth=0.6, linestyle='--')
    ax.grid(axis='x', visible=False)

def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=130)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()

# ── Engine ────────────────────────────────────────────────────────────────────
def train_engine():
    global rf_model, scaler, feature_columns, app_accuracies
    global data_summary_html, model_accuracy_text, graphs_base64
    global auc_text, f1_text, cv_text, train_rows, test_rows
    global model_init_error

    try:
        df = pd.read_csv('PSL.csv')

        df['batting_team'] = df['batting_team'].astype(str).str.strip().str.title()
        df['winner']       = df['winner'].astype(str).str.strip().str.title()

        df['season'] = pd.to_numeric(df['season'], errors='coerce')
        if df['season'].isna().any():
            mode_season = df['season'].mode()
            fill_value  = mode_season[0] if len(mode_season) > 0 else 2020
            df['season'] = df['season'].fillna(fill_value)
        df['season'] = df['season'].astype(int)

        # ── Build chase rows ─────────────────────────────────────────────────
        chase_data = []
        for _, grp in df.groupby('match_id'):
            wt = str(grp['winner'].iloc[0]).strip()
            if wt in ('No Result', 'Tie', 'Abandoned', 'Nan', '', 'nan'):
                continue
            inn1, inn2 = grp[grp['inning'] == 1], grp[grp['inning'] == 2]
            if inn1.empty or inn2.empty:
                continue
            target = inn1['total_runs'].sum() + 1
            bat    = str(inn2['batting_team'].iloc[0]).strip()
            is_win = 1 if bat == wt else 0
            season = grp['season'].iloc[0]

            for ov in range(1, 21):
                od = inn2[inn2['over'] <= ov]
                if od.empty:
                    continue
                score, wkts = od['total_runs'].sum(), od['is_wicket'].sum()
                req, balls, wl = target - score, 120 - (ov * 6), 10 - wkts
                if balls <= 0 or req <= 0 or wl == 0:
                    continue
                rrr = (req / balls) * 6
                chase_data.append({
                    'batting_team':    bat,
                    'bowling_team':    str(inn2['bowling_team'].iloc[0]).strip(),
                    'season':          season,
                    'target':          target,
                    'wickets_left':    wl,
                    'runs_required':   req,
                    'rrr':             rrr,
                    'pressure_squared': (rrr / wl) ** 2,
                    'balls_per_wicket': balls / wl,
                    'over':            ov,
                    'chasing_team_won': is_win,
                })

        raw = pd.DataFrame(chase_data).dropna()
        if len(raw) == 0:
            raise ValueError("No valid chase data found in PSL.csv")

        data_summary_html = (
            raw[numerical_cols + ['chasing_team_won']]
            .describe().round(2)
            .to_html(classes='table')
        )

        # ── Charts ───────────────────────────────────────────────────────────
        graphs_base64 = {}
        _make_charts(raw)

        # ── Model ────────────────────────────────────────────────────────────
        final = pd.get_dummies(raw.drop('over', axis=1),
                               columns=['batting_team', 'bowling_team'],
                               drop_first=True)
        final = final.drop('season', axis=1, errors='ignore')
        final[numerical_cols] = scaler.fit_transform(final[numerical_cols])
        feature_columns = final.drop('chasing_team_won', axis=1).columns.tolist()

        X, y = final.drop('chasing_team_won', axis=1), final['chasing_team_won']
        Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.15, random_state=42)

        train_rows = len(Xt)
        test_rows  = len(Xv)

        rf_model = RandomForestRegressor(
            n_estimators=200, max_depth=12,
            min_samples_leaf=4, random_state=42, n_jobs=-1
        )
        rf_model.fit(Xt, yt)

        y_pred        = rf_model.predict(Xv)
        y_pred_binary = np.round(y_pred)

        rf_acc = accuracy_score(yv, y_pred_binary) * 100
        rf_auc = roc_auc_score(yv, y_pred) * 100
        rf_f1  = f1_score(yv, y_pred_binary) * 100

        # cross_val_score with 'accuracy' doesn't work on a Regressor;
        # compute 5-fold CV manually by rounding predictions to binary.
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_accs = []
        for tr_idx, val_idx in kf.split(X):
            _m = RandomForestRegressor(n_estimators=200, max_depth=12,
                                       min_samples_leaf=4, random_state=42, n_jobs=-1)
            _m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            _preds = np.round(_m.predict(X.iloc[val_idx]))
            cv_accs.append(accuracy_score(y.iloc[val_idx], _preds))
        cv_mean = np.mean(cv_accs) * 100

        model_accuracy_text = f"{rf_acc:.2f}%"
        auc_text            = f"{rf_auc:.2f}%"
        f1_text             = f"{rf_f1:.2f}%"
        cv_text             = f"{cv_mean:.2f}%"

        app_accuracies = {
            'CricEngine RF (Ours)':      round(rf_acc, 2),
            'PSL-Eye Neural Network':    82.00,
            'RF T20 Classifier (2024)':  84.06,
            'Logistic Regression (IPL)': 80.50,
        }

        graphs_base64['comp'] = _make_comparison_chart(app_accuracies)

    except FileNotFoundError:
        model_init_error = "PSL.csv not found. Place it in the same directory as app.py."
    except Exception as e:
        model_init_error = str(e)
        import traceback; traceback.print_exc()


def _make_charts(raw):
    """Generate all dark-themed analytics charts."""

    # 1. Target Score Distribution
    fig, ax = plt.subplots(figsize=(7, 3.6))
    n, bins, _ = ax.hist(raw['target'].unique(), bins=18,
                          color=CYAN, alpha=0.25, edgecolor='none')
    kde_x = np.linspace(raw['target'].min(), raw['target'].max(), 300)
    kde   = gaussian_kde(raw['target'])(kde_x)
    kde   = kde / kde.max() * n.max()
    ax.plot(kde_x, kde, color=CYAN, linewidth=2.5)
    ax.fill_between(kde_x, kde, alpha=0.12, color=CYAN)
    ax.axvline(raw['target'].mean(), color=GOLD, linewidth=1.5,
               linestyle='--', label=f"Mean: {raw['target'].mean():.0f}")
    set_dark_style(ax, fig, "Target Score Distribution", "First-Innings Total", "Frequency")
    ax.legend(facecolor=RAISED, edgecolor=TEXT_LO, labelcolor=TEXT_HI, fontsize=8)
    graphs_base64['dist'] = fig_to_b64(fig)

    # 2. Correlation Heatmap
    cols_corr = numerical_cols + ['chasing_team_won']
    corr = raw[cols_corr].corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    fig.patch.set_facecolor(CARD_BG)
    ax.set_facecolor(SURFACE)
    mask = np.zeros_like(corr, dtype=bool)
    mask[np.triu_indices_from(mask)] = True
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, center=0, annot=True,
                fmt=".2f", linewidths=0.5, linecolor=CARD_BG,
                ax=ax, annot_kws={"size": 8, "color": TEXT_HI},
                cbar_kws={"shrink": 0.75})
    ax.tick_params(colors=TEXT_MID, labelsize=8)
    ax.set_title("Feature Correlation Matrix", color=TEXT_HI,
                 fontsize=11, fontweight='bold', pad=10)
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color=TEXT_MID)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_MID)
    graphs_base64['heat'] = fig_to_b64(fig)

    # 3. Win / Loss Donut
    fig, ax = plt.subplots(figsize=(5, 5))
    fig.patch.set_facecolor(CARD_BG)
    ax.set_facecolor(CARD_BG)
    vc = raw['chasing_team_won'].value_counts()
    wedge_props = dict(width=0.52, edgecolor=CARD_BG, linewidth=3)
    wedges, texts, autotexts = ax.pie(
        vc, labels=['Win', 'Loss'], colors=[GREEN, RED],
        autopct='%1.1f%%', startangle=90,
        wedgeprops=wedge_props, pctdistance=0.75,
        textprops={'color': TEXT_HI, 'fontsize': 10})
    for at in autotexts:
        at.set_color('#000'); at.set_fontweight('bold'); at.set_fontsize(11)
    ax.set_title("Chase Outcomes", color=TEXT_HI, fontsize=11, fontweight='bold', pad=12)
    ax.text(0, 0, f"{vc.sum():,}\nchases",
            ha='center', va='center', color=TEXT_MID, fontsize=9)
    graphs_base64['pie'] = fig_to_b64(fig)

    # 4. Wickets vs Win Rate
    fig, ax = plt.subplots(figsize=(7, 3.6))
    wk_win = raw.groupby('wickets_left')['chasing_team_won'].mean() * 100
    colors  = [GREEN if v >= 50 else RED for v in wk_win.values]
    bars    = ax.bar(wk_win.index, wk_win.values, color=colors,
                     alpha=0.85, width=0.65, zorder=3)
    ax.axhline(50, color=GOLD, linewidth=1.4, linestyle='--', zorder=4)
    for bar, val in zip(bars, wk_win.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{val:.0f}%", ha='center', va='bottom',
                fontsize=8, color=TEXT_HI, fontweight='bold')
    set_dark_style(ax, fig, "Win Rate by Wickets in Hand", "Wickets Remaining", "Win %")
    ax.set_ylim(0, 105)
    graphs_base64['bar'] = fig_to_b64(fig)

    # 5. RRR Box-plot by Outcome
    fig, ax = plt.subplots(figsize=(6, 3.6))
    fig.patch.set_facecolor(CARD_BG)
    ax.set_facecolor(SURFACE)
    grps = [raw[raw['chasing_team_won'] == 0]['rrr'].clip(0, 20),
            raw[raw['chasing_team_won'] == 1]['rrr'].clip(0, 20)]
    bp = ax.boxplot(grps, patch_artist=True, widths=0.45,
                    medianprops=dict(color=GOLD, linewidth=2.2),
                    boxprops=dict(linewidth=0),
                    whiskerprops=dict(color=TEXT_MID, linewidth=1.2),
                    capprops=dict(color=TEXT_MID, linewidth=1.2),
                    flierprops=dict(marker='o', color=TEXT_LO, markersize=3, alpha=0.4))
    bp['boxes'][0].set_facecolor(RED);   bp['boxes'][0].set_alpha(0.65)
    bp['boxes'][1].set_facecolor(GREEN); bp['boxes'][1].set_alpha(0.65)
    ax.set_xticklabels(['Loss', 'Win'], color=TEXT_HI, fontsize=10)
    set_dark_style(ax, fig, "Required Run Rate — Win vs Loss", "Outcome", "RRR (runs/over)")
    patches = [mpatches.Patch(color=RED, alpha=0.7, label='Loss'),
               mpatches.Patch(color=GREEN, alpha=0.7, label='Win')]
    ax.legend(handles=patches, facecolor=RAISED, edgecolor=TEXT_LO,
              labelcolor=TEXT_HI, fontsize=8)
    graphs_base64['box'] = fig_to_b64(fig)

    # 6. Pressure² vs Win Probability
    fig, ax = plt.subplots(figsize=(7, 3.8))
    sample = raw.sample(min(2000, len(raw)), random_state=1)
    ax.scatter(sample['pressure_squared'].clip(0, 30),
               sample['chasing_team_won'],
               alpha=0.07, s=10, color=CYAN, zorder=2)
    bins_p  = np.linspace(0, 30, 25)
    bin_idx = np.digitize(raw['pressure_squared'].clip(0, 30), bins_p)
    bm      = raw.groupby(bin_idx)['chasing_team_won'].mean()
    bc      = [(bins_p[i - 1] + bins_p[min(i, len(bins_p) - 1)]) / 2 for i in bm.index]
    ax.plot(bc, bm.values, color=GOLD, linewidth=2.5, zorder=4, label='Smoothed trend')
    ax.axhline(0.5, color=RED, linewidth=1.2, linestyle='--', alpha=0.6)
    set_dark_style(ax, fig, "Pressure² vs Win Probability",
                   "Pressure² (RRR/Wickets)²", "P(Win)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
    ax.legend(facecolor=RAISED, edgecolor=TEXT_LO, labelcolor=TEXT_HI, fontsize=8)
    graphs_base64['pressure'] = fig_to_b64(fig)

    # 7. Win Rate by Over
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ov_win = raw.groupby('over')['chasing_team_won'].mean() * 100
    ax.plot(ov_win.index, ov_win.values, color=CYAN, linewidth=2.5, zorder=4)
    ax.fill_between(ov_win.index, ov_win.values, alpha=0.12, color=CYAN)
    ax.axhline(50, color=GOLD, linewidth=1.2, linestyle='--', alpha=0.7)
    for ov in [6, 10, 15]:
        v = ov_win.get(ov, None)
        if v:
            ax.axvline(ov, color=TEXT_LO, linewidth=0.8, linestyle=':')
            ax.text(ov + 0.2, v + 2, f"Ov {ov}", color=TEXT_MID, fontsize=7.5)
    set_dark_style(ax, fig, "Chase Win Rate — Over by Over", "Over", "Win %")
    ax.set_xticks(range(1, 21))
    ax.set_ylim(0, 100)
    graphs_base64['over_trend'] = fig_to_b64(fig)

    # 8. Team Win Rate When Chasing
    fig, ax = plt.subplots(figsize=(7, 3.8))
    team_wr  = (raw.groupby('batting_team')['chasing_team_won']
                .mean() * 100).sort_values(ascending=True)
    bar_cols = [TEAM_COLORS.get(t, CYAN) for t in team_wr.index]
    bars     = ax.barh(team_wr.index, team_wr.values, color=bar_cols,
                       alpha=0.85, height=0.6, zorder=3)
    for bar, val in zip(bars, team_wr.values):
        ax.text(val + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va='center', ha='left',
                fontsize=8.5, color=TEXT_HI, fontweight='bold')
    ax.axvline(50, color=GOLD, linewidth=1.2, linestyle='--')
    set_dark_style(ax, fig, "Team Win Rate When Chasing", "Win % as Chasing Team", "")
    ax.set_xlim(0, 75)
    ax.tick_params(axis='y', colors=TEXT_HI, labelsize=9)
    ax.grid(axis='x', color=TEXT_LO, alpha=0.25, linewidth=0.6, linestyle='--')
    ax.grid(axis='y', visible=False)
    graphs_base64['team_win'] = fig_to_b64(fig)

    # 9. RRR Distribution: Win vs Loss overlay
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for label, color, won in [('Win', GREEN, 1), ('Loss', RED, 0)]:
        subset = raw[raw['chasing_team_won'] == won]['rrr'].clip(0, 20)
        ax.hist(subset, bins=30, alpha=0.45, color=color,
                density=True, label=label, edgecolor='none')
        kde = gaussian_kde(subset)
        xs  = np.linspace(0, 20, 300)
        ax.plot(xs, kde(xs), color=color, linewidth=2)
    ax.axvline(8, color=GOLD, linewidth=1.3, linestyle='--', alpha=0.7,
               label='RRR = 8 (critical zone)')
    set_dark_style(ax, fig, "RRR Distribution — Win vs Loss",
                   "Required Run Rate", "Density")
    ax.legend(facecolor=RAISED, edgecolor=TEXT_LO, labelcolor=TEXT_HI, fontsize=8)
    graphs_base64['rrr_hist'] = fig_to_b64(fig)


def _make_comparison_chart(accs):
    fig, ax = plt.subplots(figsize=(6, 3))
    fig.patch.set_facecolor(CARD_BG)
    ax.set_facecolor(SURFACE)
    names    = list(accs.keys())
    vals     = list(accs.values())
    bar_cols = [GREEN, CYAN, GOLD, PURPLE]
    bars     = ax.barh(names, vals, color=bar_cols[:len(names)],
                       alpha=0.85, height=0.5, zorder=3)
    for bar, v in zip(bars, vals):
        ax.text(v + 0.2, bar.get_y() + bar.get_height() / 2,
                f"{v:.2f}%", va='center', ha='left',
                fontsize=9, color=TEXT_HI, fontweight='bold')
    ax.set_xlim(70, 100)
    ax.axvline(max(vals), color=GOLD, linewidth=1.2, linestyle='--', alpha=0.5)
    ax.tick_params(colors=TEXT_MID, labelsize=8)
    ax.tick_params(axis='y', colors=TEXT_HI)
    for spine in ax.spines.values():
        spine.set_edgecolor(TEXT_LO)
    ax.set_title("Model Accuracy Benchmarks", color=TEXT_HI,
                 fontsize=10, fontweight='bold', pad=8)
    ax.grid(axis='x', color=TEXT_LO, alpha=0.25, linestyle='--')
    ax.grid(axis='y', visible=False)
    return fig_to_b64(fig)


# ── Jinja helpers ─────────────────────────────────────────────────────────────
def cricket_svg(css_class="", size=48):
    s = size
    return f'''<svg class="{css_class} cric-svg" viewBox="0 0 100 100"
         width="{s}" height="{s}" fill="none" xmlns="http://www.w3.org/2000/svg">
  <circle cx="50" cy="50" r="46" stroke="#00d4ff" stroke-width="2"
          stroke-dasharray="8 4" opacity="0.4"/>
  <circle cx="50" cy="50" r="34" fill="url(#bg_{css_class})"/>
  <path d="M22 50 Q36 38 50 50 Q64 62 78 50" stroke="rgba(255,255,255,0.35)"
        stroke-width="2" fill="none" stroke-linecap="round"/>
  <path d="M50 22 Q62 36 50 50 Q38 64 50 78" stroke="rgba(255,255,255,0.35)"
        stroke-width="2" fill="none" stroke-linecap="round"/>
  <rect x="44" y="34" width="4" height="22" rx="2" fill="rgba(255,255,255,0.9)"/>
  <rect x="50" y="34" width="4" height="22" rx="2" fill="rgba(255,255,255,0.9)"/>
  <rect x="56" y="34" width="4" height="22" rx="2" fill="rgba(255,255,255,0.9)"/>
  <rect x="42" y="32" width="18" height="4" rx="2" fill="#f5c842"/>
  <path d="M64 60 L74 70 L70 74 L60 64 Z" fill="rgba(245,200,66,0.85)"/>
  <defs>
    <radialGradient id="bg_{css_class}" cx="35%" cy="35%" r="65%">
      <stop offset="0%" stop-color="#cc3333"/>
      <stop offset="100%" stop-color="#6b0000"/>
    </radialGradient>
  </defs>
</svg>'''

app.jinja_env.globals['_cricket_svg'] = cricket_svg

# ── Start up ──────────────────────────────────────────────────────────────────
train_engine()


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        try:
            f    = request.form
            bat  = f.get('bat_team')
            bowl = f.get('bowl_team')

            if bat == bowl:
                raise ValueError("Batting and Bowling teams must be different.")

            target = float(f.get('target'))
            score  = float(f.get('curr_score'))
            overs  = float(f.get('overs'))
            wkts   = int(f.get('wickets'))

            if not (1 <= target <= 400):
                raise ValueError("Target must be between 1 and 400.")
            if score < 0 or score >= target:
                raise ValueError("Current score must be ≥ 0 and less than target.")
            if not (0 <= overs <= 20):
                raise ValueError("Overs must be between 0 and 20.")
            if not (0 <= wkts <= 9):
                raise ValueError("Wickets lost must be 0–9.")

            int_overs = int(overs)
            ball_frac = round((overs % 1) * 10)
            if ball_frac > 5:
                raise ValueError("Ball decimal must be .0–.5 (0–5 balls bowled).")

            b_left = 120 - (int_overs * 6 + ball_frac)
            w_left = 10 - wkts
            r_req  = target - score

            if b_left <= 0:
                raise ValueError("No balls remaining — the match is over.")
            if r_req <= 0:
                raise ValueError("Target already reached.")

            rrr = (r_req / b_left) * 6

            in_df = pd.DataFrame([[0] * len(feature_columns)], columns=feature_columns)
            in_df[['target', 'wickets_left', 'runs_required', 'rrr',
                   'pressure_squared', 'balls_per_wicket']] = [
                [target, w_left, r_req, rrr, (rrr / w_left) ** 2, b_left / w_left]
            ]
            for c in [f'batting_team_{bat}', f'bowling_team_{bowl}']:
                if c in in_df.columns:
                    in_df[c] = 1

            in_df[numerical_cols] = scaler.transform(in_df[numerical_cols])
            p = float(rf_model.predict(in_df)[0])
            p = max(0.0, min(1.0, p))

            result = {
                'status':     'success',
                'bat_team':   bat,
                'bowl_team':  bowl,
                'win_prob':   round(p * 100, 1),
                'loss_prob':  round((1 - p) * 100, 1),
                'runs_req':   int(r_req),
                'balls_left': int(b_left),
                'rrr':        round(rrr, 2),
            }
        except Exception as e:
            result = {'status': 'error', 'msg': str(e)}

    return render_template('index.html',
                           result=result,
                           accuracies=app_accuracies,
                           graphs=graphs_base64,
                           summary_table=data_summary_html,
                           acc_text=model_accuracy_text,
                           auc_text=auc_text,
                           f1_text=f1_text,
                           cv_text=cv_text,
                           train_rows=train_rows,
                           test_rows=test_rows,
                           team_logos=team_logos,
                           model_init_error=model_init_error)


if __name__ == '__main__':
    app.run(debug=True, port=5000)