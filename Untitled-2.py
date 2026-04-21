import streamlit as st
import numpy as np
from scipy import signal
import plotly.graph_objects as go
import plotly.subplots as sp

# ══════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="LTI Systems Explorer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════════════════════
# GLOBAL STYLES
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=Space+Mono:wght@400;700&display=swap');

/* ── Reset & Base ── */
html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #080C14;
    color: #C8D0E0;
}
.main .block-container {
    padding: 2rem 2.8rem 3rem 2.8rem;
    max-width: 1500px;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1220 0%, #090D18 100%);
    border-right: 1px solid #1A2035;
}
[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

/* ── Page Title ── */
.page-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    background: linear-gradient(120deg, #00E5CC 0%, #5B8AF5 55%, #A78BFA 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
    margin-bottom: 0.2rem;
}
.page-sub {
    font-size: 0.88rem;
    color: #4A5568;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 1.8rem;
    font-weight: 500;
}

/* ── Sidebar Headings ── */
.sidebar-section-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #00E5CC;
    margin-bottom: 0.6rem;
    padding-bottom: 6px;
    border-bottom: 1px solid #1A2035;
}

/* ── Metric Cards ── */
.metric-card {
    background: #0D1422;
    border: 1px solid #1A2035;
    border-radius: 10px;
    padding: 12px 15px;
    margin-bottom: 8px;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: #2A3555; }
.metric-label {
    font-size: 0.65rem;
    color: #3D4F6E;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    font-weight: 700;
    font-family: 'Space Mono', monospace;
}
.metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 1.05rem;
    color: #E2E8F4;
    margin-top: 4px;
    font-weight: 400;
}
.metric-value-sm {
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    margin-top: 4px;
    font-weight: 400;
}

/* ── Stability Badges ── */
.badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-family: 'Space Mono', monospace;
}
.badge-stable   { background: #071A10; color: #00E5A0; border: 1px solid #0A4A28; }
.badge-unstable { background: #1A0707; color: #FF5B5B; border: 1px solid #4A1010; }
.badge-marginal { background: #1A1207; color: #F5A623; border: 1px solid #4A3010; }
.badge-critical { background: #071020; color: #5B8AF5; border: 1px solid #0A2060; }
.badge-over     { background: #071A10; color: #5BDDAA; border: 1px solid #0A4A28; }

/* ── Info Boxes ── */
.info-box {
    background: #080F1E;
    border: 1px solid #1A2A45;
    border-left: 3px solid #00E5CC;
    border-radius: 8px;
    padding: 11px 14px;
    font-size: 0.83rem;
    color: #7A9ABD;
    margin: 10px 0 16px 0;
    line-height: 1.6;
}
.info-box b { color: #A8C4E0; }

/* ── Tab Styling ── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: #0D1220;
    border-radius: 12px;
    padding: 5px 6px;
    gap: 3px;
    border: 1px solid #1A2035;
    margin-bottom: 1.5rem;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    border-radius: 8px;
    color: #3D5070;
    font-weight: 600;
    font-size: 0.85rem;
    padding: 9px 22px;
    transition: all 0.2s ease;
    font-family: 'Syne', sans-serif;
    letter-spacing: 0.01em;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: #131B30 !important;
    color: #00E5CC !important;
    box-shadow: 0 0 0 1px #1A3A50;
}

/* ── Sliders ── */
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background: #00E5CC !important;
    border-color: #00E5CC !important;
}

/* ── Selectbox ── */
[data-testid="stSelectbox"] > div > div {
    background: #0D1422 !important;
    border: 1px solid #1A2A40 !important;
    border-radius: 8px !important;
    color: #C8D0E0 !important;
    font-family: 'Syne', sans-serif !important;
}

/* ── Transfer Function Display ── */
.tf-box {
    background: #0A101E;
    border: 1px solid #1A2840;
    border-radius: 10px;
    padding: 14px 16px;
    margin: 10px 0;
    text-align: center;
}

/* ── Convolution operator symbol ── */
.conv-operator {
    text-align: center;
    font-size: 1.4rem;
    color: #2A3A55;
    padding: 4px 0;
    font-family: 'Space Mono', monospace;
    letter-spacing: 0.1em;
}

/* ── Section label above a chart ── */
.chart-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #3D5070;
    margin-bottom: 4px;
}

/* ── Pole value rows ── */
.pole-row {
    font-family: 'Space Mono', monospace;
    font-size: 0.82rem;
    padding: 6px 0;
    border-bottom: 1px solid #131B2E;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.pole-row:last-child { border-bottom: none; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# PALETTE (for Plotly)
# ══════════════════════════════════════════════════════════════
P = {
    'bg':       '#080C14',
    'panel':    '#0D1220',
    'border':   '#1A2035',
    'grid':     '#111828',
    'zero':     '#1E2A3E',
    'text':     '#C8D0E0',
    'muted':    '#3D5070',
    'muted2':   '#5A7090',
    'teal':     '#00E5CC',
    'blue':     '#5B8AF5',
    'purple':   '#A78BFA',
    'amber':    '#F5A623',
    'red':      '#FF5B5B',
    'green':    '#00E5A0',
    'pink':     '#F472B6',
}

def axis_style(title_text="", log=False):
    d = dict(
        title=dict(text=title_text, font=dict(color=P['muted2'], size=11, family='Syne')),
        tickfont=dict(color=P['muted'], size=10, family='Space Mono'),
        gridcolor=P['grid'], gridwidth=1,
        zeroline=True, zerolinecolor=P['zero'], zerolinewidth=1.5,
        showline=True, linecolor=P['border'], linewidth=1, mirror=True,
    )
    if log:
        d['type'] = 'log'
    return d

def base_layout(height=440):
    return dict(
        paper_bgcolor=P['panel'],
        plot_bgcolor=P['bg'],
        font=dict(family='Syne', color=P['muted2'], size=11),
        height=height,
        margin=dict(l=62, r=28, t=30, b=52),
        hovermode='x unified',
        hoverlabel=dict(
            bgcolor='#0D1830',
            bordercolor=P['border'],
            font=dict(color=P['text'], family='Space Mono', size=11),
        ),
        legend=dict(
            bgcolor='rgba(13,18,32,0.85)',
            bordercolor=P['border'], borderwidth=1,
            font=dict(color=P['muted2'], size=10, family='Syne'),
            itemsizing='constant',
        ),
    )

# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════
sb = st.sidebar

sb.markdown('<div class="sidebar-section-title">System Definition</div>', unsafe_allow_html=True)
sb.markdown('<p style="color:#3D5070;font-size:0.8rem;margin-bottom:1.2rem;">2nd-order standard form LTI system</p>', unsafe_allow_html=True)

zeta = sb.slider("Damping Ratio  ζ", 0.0, 2.0, 0.3, 0.05,
    help="ζ < 1: underdamped (oscillates)  ·  ζ = 1: critically damped  ·  ζ > 1: overdamped")
wn = sb.slider("Natural Frequency  ωₙ  (rad/s)", 0.5, 10.0, 2.0, 0.1,
    help="The system's natural oscillation frequency, in rad/s, if there were zero damping.")

# Compute system
num = [wn**2]
den = [1, 2*zeta*wn, wn**2]
sys_tf = signal.TransferFunction(num, den)
poles = sys_tf.poles

sb.markdown('<br>', unsafe_allow_html=True)
sb.markdown('<div class="sidebar-section-title">Transfer Function</div>', unsafe_allow_html=True)
sb.latex(rf"H(s) = \frac{{{wn**2:.3f}}}{{s^2 + {2*zeta*wn:.3f}s + {wn**2:.3f}}}")

sb.markdown('<br>', unsafe_allow_html=True)
sb.markdown('<div class="sidebar-section-title">System Properties</div>', unsafe_allow_html=True)

# Damping badge
if zeta < 0:
    dlabel, dclass = "Unstable", "badge-unstable"
elif zeta == 0:
    dlabel, dclass = "Marginally Stable", "badge-marginal"
elif 0 < zeta < 1:
    dlabel, dclass = "Underdamped", "badge-stable"
elif zeta == 1:
    dlabel, dclass = "Critically Damped", "badge-critical"
else:
    dlabel, dclass = "Overdamped", "badge-over"

sb.markdown(f"""
<div class="metric-card">
  <div class="metric-label">Damping Profile</div>
  <div style="margin-top:7px"><span class="badge {dclass}">{dlabel}</span></div>
</div>""", unsafe_allow_html=True)

# Poles
pole_html = ""
for i, p in enumerate(poles):
    sign = "+" if np.imag(p) >= 0 else "−"
    color = P['red'] if np.real(p) > 0.001 else P['green']
    pole_html += f'<div class="pole-row"><span style="color:{P["muted2"]}">p{i+1}</span><span style="color:{color}">s = {np.real(p):.3f} {sign} {abs(np.imag(p)):.3f}j</span></div>'

sb.markdown(f"""
<div class="metric-card">
  <div class="metric-label">Poles</div>
  <div style="margin-top:8px">{pole_html}</div>
</div>""", unsafe_allow_html=True)

# Derived metrics
if zeta < 1 and zeta > 0:
    wd = wn * np.sqrt(1 - zeta**2)
    overshoot = np.exp(-np.pi * zeta / np.sqrt(1 - zeta**2)) * 100
    t_peak = np.pi / wd
    sb.markdown(f"""
<div class="metric-card">
  <div class="metric-label">Damped Freq  ωd</div>
  <div class="metric-value">{wd:.3f} <span style="color:{P['muted']};font-size:0.8rem">rad/s</span></div>
</div>
<div class="metric-card">
  <div class="metric-label">Peak Overshoot</div>
  <div class="metric-value">{overshoot:.1f}<span style="color:{P['muted']};font-size:0.8rem">%</span></div>
</div>
<div class="metric-card">
  <div class="metric-label">Time to Peak</div>
  <div class="metric-value">{t_peak:.3f} <span style="color:{P['muted']};font-size:0.8rem">s</span></div>
</div>""", unsafe_allow_html=True)

sb.markdown(f"""
<div class="metric-card">
  <div class="metric-label">DC Gain  H(0)</div>
  <div class="metric-value">1.000</div>
</div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# MAIN AREA — HEADER
# ══════════════════════════════════════════════════════════════
st.markdown('<div class="page-title">LTI Systems Explorer</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">2nd-order Linear Time-Invariant System · Poles · Responses · Convolution</div>', unsafe_allow_html=True)

# Shared time axis
T_max = max(15, 10 / wn)
t = np.linspace(0, T_max, 1200)
dt = t[1] - t[0]

# ══════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "  📈  Time Domain  ",
    "  🎯  s-Plane  ",
    "  〰  Bode Plot  ",
    "  🔁  Convolution  ",
])

# ─────────────────────────────────────────
# TAB 1 — TIME DOMAIN
# ─────────────────────────────────────────
with tab1:
    _, y_step = signal.step(sys_tf, T=t)
    _, y_imp  = signal.impulse(sys_tf, T=t)

    # Settling time (2%)
    try:
        idx = np.where(np.abs(y_step - 1.0) > 0.02)[0]
        t_settle = t[idx[-1]] if len(idx) else 0.0
    except:
        t_settle = 0.0

    col_m, col_chart = st.columns([1, 4])

    with col_m:
        over_val = (np.exp(-np.pi * zeta / np.sqrt(max(1 - zeta**2, 1e-9))) * 100) if zeta < 1 else 0.0
        st.markdown(f"""
<div class="metric-card" style="margin-top:8px">
  <div class="metric-label">Peak Overshoot</div>
  <div class="metric-value">{over_val:.1f}<span style="color:{P['muted']};font-size:0.8rem">%</span></div>
</div>
<div class="metric-card">
  <div class="metric-label">Settling Time (2%)</div>
  <div class="metric-value">{t_settle:.2f}<span style="color:{P['muted']};font-size:0.8rem"> s</span></div>
</div>
<div class="metric-card">
  <div class="metric-label">ωₙ</div>
  <div class="metric-value">{wn:.2f}<span style="color:{P['muted']};font-size:0.8rem"> r/s</span></div>
</div>
<div class="metric-card">
  <div class="metric-label">ζ</div>
  <div class="metric-value">{zeta:.3f}</div>
</div>""", unsafe_allow_html=True)
        st.markdown("""<div class="info-box" style="margin-top:14px">
<b>Step response</b> — how the system rises to a new steady-state after a sudden input change.<br><br>
<b>Impulse response h(t)</b> — the system's unique fingerprint; all LTI behaviour is encoded here.
</div>""", unsafe_allow_html=True)

    with col_chart:
        fig = go.Figure()

        # Step response
        fig.add_trace(go.Scatter(
            x=t, y=y_step, name='Step  y(t)',
            line=dict(color=P['teal'], width=2.8),
            fill='tozeroy', fillcolor='rgba(0,229,204,0.05)',
            hovertemplate='<b>t</b> = %{x:.3f}s<br><b>y</b> = %{y:.4f}<extra>Step</extra>',
        ))

        # Steady state
        fig.add_hline(y=1.0, line_dash='dot', line_color=P['muted'],
                      line_width=1.2, opacity=0.6)
        fig.add_annotation(x=T_max*0.97, y=1.03, text='steady state',
                           font=dict(color=P['muted'], size=10, family='Space Mono'),
                           showarrow=False, xanchor='right')

        # 2% band
        fig.add_hrect(y0=0.98, y1=1.02, fillcolor='rgba(0,229,204,0.04)',
                      line_width=0, layer='below')

        # Impulse on secondary y
        fig.add_trace(go.Scatter(
            x=t, y=y_imp, name='Impulse  h(t)',
            line=dict(color=P['purple'], width=2, dash='dash'),
            yaxis='y2',
            hovertemplate='<b>t</b> = %{x:.3f}s<br><b>h</b> = %{y:.4f}<extra>Impulse</extra>',
        ))

        layout = base_layout(height=470)
        layout['xaxis'] = axis_style('Time  t  (s)')
        layout['yaxis'] = axis_style('Amplitude')
        layout['yaxis2'] = dict(
            title=dict(text='h(t)', font=dict(color=P['purple'], size=11, family='Syne')),
            tickfont=dict(color=P['purple'], size=10, family='Space Mono'),
            overlaying='y', side='right', showgrid=False,
            showline=True, linecolor=P['border'], zeroline=False, mirror=False,
        )
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────
# TAB 2 — S-PLANE
# ─────────────────────────────────────────
with tab2:
    col_m2, col_chart2 = st.columns([1, 4])
    stable = all(np.real(p) < 0 for p in poles)

    with col_m2:
        s_label = "Stable ✓" if stable else "Unstable ✗"
        s_class = "badge-stable" if stable else "badge-unstable"
        st.markdown(f"""
<div class="metric-card" style="margin-top:8px">
  <div class="metric-label">Verdict</div>
  <div style="margin-top:7px"><span class="badge {s_class}">{s_label}</span></div>
</div>""", unsafe_allow_html=True)

        for i, p in enumerate(poles):
            sign = "+" if np.imag(p) >= 0 else "−"
            c = P['red'] if np.real(p) > 0 else P['teal']
            st.markdown(f"""
<div class="metric-card">
  <div class="metric-label">Pole {i+1}</div>
  <div class="metric-value-sm" style="color:{c}">{np.real(p):.3f} {sign} {abs(np.imag(p)):.3f}j</div>
</div>""", unsafe_allow_html=True)

        st.markdown("""<div class="info-box" style="margin-top:14px">
<b>Left half-plane</b> → poles with negative real part → decaying, stable.<br><br>
<b>Right half-plane</b> → growing, unstable output.<br><br>
The further left, the faster the decay.
</div>""", unsafe_allow_html=True)

    with col_chart2:
        max_r = max(wn + 2, 5)
        fig2 = go.Figure()

        # Zone fills
        fig2.add_vrect(x0=0, x1=max_r,
                       fillcolor='rgba(255,91,91,0.05)', layer='below', line_width=0)
        fig2.add_vrect(x0=-max_r, x1=0,
                       fillcolor='rgba(0,229,160,0.04)', layer='below', line_width=0)

        # Zone text
        fig2.add_annotation(x=max_r*0.5,  y=max_r*0.88, text='UNSTABLE',
                            font=dict(color='rgba(255,91,91,0.2)', size=13, family='Space Mono'),
                            showarrow=False, xanchor='center')
        fig2.add_annotation(x=-max_r*0.5, y=max_r*0.88, text='STABLE',
                            font=dict(color='rgba(0,229,160,0.2)', size=13, family='Space Mono'),
                            showarrow=False, xanchor='center')

        # Unit circle
        theta = np.linspace(0, 2*np.pi, 300)
        fig2.add_trace(go.Scatter(
            x=np.cos(theta)*wn, y=np.sin(theta)*wn,
            mode='lines', name='ωₙ circle',
            line=dict(color='rgba(91,138,245,0.15)', width=1.2, dash='dot'),
            hoverinfo='skip',
        ))

        # Axes
        fig2.add_hline(y=0, line_width=1.2, line_color=P['zero'])
        fig2.add_vline(x=0, line_width=1.5, line_dash='dash', line_color='#2A3A55')

        # Pole scatter
        p_colors = [P['red'] if np.real(p) > 0 else P['teal'] for p in poles]
        fig2.add_trace(go.Scatter(
            x=np.real(poles), y=np.imag(poles),
            mode='markers',
            name='Poles',
            marker=dict(
                symbol='x-thin', size=20,
                color=p_colors,
                line=dict(width=3.5, color=p_colors),
            ),
            hovertemplate='<b>σ</b> = %{x:.3f}<br><b>ω</b> = %{y:.3f}<extra>Pole</extra>',
        ))

        # Pole labels
        for p in poles:
            sign = "+" if np.imag(p) >= 0 else ""
            fig2.add_annotation(
                x=np.real(p), y=np.imag(p),
                text=f'  {np.real(p):.2f}{sign}{np.imag(p):.2f}j',
                font=dict(color=P['muted2'], size=9, family='Space Mono'),
                showarrow=False, xanchor='left',
            )

        layout2 = base_layout(height=530)
        layout2['xaxis'] = axis_style('Real  σ')
        layout2['yaxis'] = axis_style('Imaginary  jω')
        layout2['xaxis']['range'] = [-max_r, max_r]
        layout2['yaxis']['range'] = [-max_r, max_r]
        layout2['yaxis']['scaleanchor'] = 'x'
        layout2['yaxis']['scaleratio'] = 1
        layout2['showlegend'] = False
        fig2.update_layout(**layout2)
        st.plotly_chart(fig2, use_container_width=True)


# ─────────────────────────────────────────
# TAB 3 — BODE
# ─────────────────────────────────────────
with tab3:
    w_bode, mag, phase = signal.bode(sys_tf)

    fig3 = sp.make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.1,
    )

    # Magnitude
    fig3.add_trace(go.Scatter(
        x=w_bode, y=mag, name='|H(jω)| dB',
        line=dict(color=P['blue'], width=2.6),
        fill='tozeroy', fillcolor='rgba(91,138,245,0.06)',
        hovertemplate='<b>ω</b> = %{x:.3f}<br><b>|H|</b> = %{y:.2f} dB<extra></extra>',
    ), row=1, col=1)

    # Phase
    fig3.add_trace(go.Scatter(
        x=w_bode, y=phase, name='∠H(jω) °',
        line=dict(color=P['purple'], width=2.6),
        hovertemplate='<b>ω</b> = %{x:.3f}<br><b>∠H</b> = %{y:.1f}°<extra></extra>',
    ), row=2, col=1)

    # Reference lines
    fig3.add_hline(y=-3,   row=1, col=1, line_dash='dot',
                   line_color=P['amber'],  line_width=1, opacity=0.6)
    fig3.add_hline(y=-180, row=2, col=1, line_dash='dot',
                   line_color=P['red'],    line_width=1, opacity=0.6)
    fig3.add_annotation(x=np.log10(w_bode[-1])*0.97, y=-3,
                        text='−3 dB', font=dict(color=P['amber'], size=9, family='Space Mono'),
                        showarrow=False, xanchor='right', row=1, col=1)
    fig3.add_annotation(x=np.log10(w_bode[-1])*0.97, y=-180,
                        text='−180°', font=dict(color=P['red'], size=9, family='Space Mono'),
                        showarrow=False, xanchor='right', row=2, col=1)

    ax = dict(gridcolor=P['grid'], gridwidth=1, showline=True, linecolor=P['border'],
              linewidth=1, tickfont=dict(color=P['muted'], size=10, family='Space Mono'),
              zeroline=False, mirror=True)

    fig3.update_xaxes(**ax, row=1, col=1)
    fig3.update_xaxes(**ax, type='log', title_text='Frequency  ω  (rad/s)',
                      title_font=dict(color=P['muted2'], size=11, family='Syne'),
                      row=2, col=1)
    fig3.update_yaxes(**ax, title_text='Magnitude  (dB)',
                      title_font=dict(color=P['muted2'], size=11, family='Syne'), row=1, col=1)
    fig3.update_yaxes(**ax, title_text='Phase  (degrees)',
                      title_font=dict(color=P['muted2'], size=11, family='Syne'), row=2, col=1)

    fig3.update_layout(
        paper_bgcolor=P['panel'], plot_bgcolor=P['bg'],
        font=dict(family='Syne', color=P['muted2'], size=11),
        height=560, margin=dict(l=68, r=30, t=30, b=55),
        hovermode='x unified',
        hoverlabel=dict(bgcolor='#0D1830', bordercolor=P['border'],
                        font=dict(color=P['text'], family='Space Mono', size=11)),
        legend=dict(bgcolor='rgba(13,18,32,0.85)', bordercolor=P['border'],
                    borderwidth=1, font=dict(color=P['muted2'], size=10, family='Syne')),
        showlegend=False,
    )
    st.plotly_chart(fig3, use_container_width=True)


# ─────────────────────────────────────────
# TAB 4 — CONVOLUTION
# ─────────────────────────────────────────
with tab4:
    st.markdown("""<div class="info-box">
<b>y(t) = x(t) ∗ h(t)</b> — The output of any LTI system is the convolution of the input x(t) with its impulse response h(t).
Every output value is a weighted sum of all past inputs, weighted by h(t). Change ζ and ωₙ in the sidebar to reshape h(t).
</div>""", unsafe_allow_html=True)

    col_ctrl, col_viz = st.columns([1, 4])

    with col_ctrl:
        input_type = st.selectbox(
            "Input Signal  x(t)",
            ["Unit Step", "Unit Impulse", "Ramp", "Sine Wave", "Square Wave"],
            help="Select the input to feed through the system."
        )

        if input_type == "Sine Wave":
            freq_in = st.slider("Sine Frequency  (rad/s)", 0.1, float(wn * 4), float(wn * 0.5), 0.05)
        else:
            freq_in = wn * 0.5

        st.markdown("""<div class="info-box" style="margin-top:14px">
<b>Row 1</b> — input x(t) you send in.<br><br>
<b>Row 2</b> — impulse response h(t), fixed by ζ and ωₙ.<br><br>
<b>Row 3</b> — output y(t) = x(t) ∗ h(t), computed numerically.
</div>""", unsafe_allow_html=True)

    with col_viz:
        # Build x(t)
        if input_type == "Unit Step":
            x = np.ones_like(t)
            x_label = "x(t)  =  u(t)  [unit step]"
            x_color, x_fill = P['amber'], 'rgba(245,166,35,0.07)'
        elif input_type == "Unit Impulse":
            x = np.zeros_like(t)
            x[0] = 1.0 / dt
            x_label = "x(t)  =  δ(t)  [unit impulse]"
            x_color, x_fill = P['amber'], 'rgba(245,166,35,0.07)'
        elif input_type == "Ramp":
            x = t.copy()
            x_label = "x(t)  =  t  [ramp]"
            x_color, x_fill = P['amber'], 'rgba(245,166,35,0.07)'
        elif input_type == "Sine Wave":
            x = np.sin(freq_in * t)
            x_label = f"x(t)  =  sin({freq_in:.2f}t)  [sine]"
            x_color, x_fill = P['amber'], 'rgba(245,166,35,0.07)'
        elif input_type == "Square Wave":
            x = signal.square(2 * np.pi * (wn / (2 * np.pi * 2)) * t)
            x_label = "x(t)  =  square wave"
            x_color, x_fill = P['amber'], 'rgba(245,166,35,0.07)'

        # h(t) and y(t)
        _, h = signal.impulse(sys_tf, T=t)
        y_out = np.convolve(x, h)[:len(t)] * dt

        # ── Three-row subplot
        fig4 = sp.make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.07,
            row_heights=[0.28, 0.28, 0.44],
        )

        # Colors & fills
        colors = [x_color, P['purple'], P['teal']]
        fills  = [x_fill, 'rgba(167,139,250,0.07)', 'rgba(0,229,204,0.07)']
        labels = [x_label, 'h(t)  [impulse response — system fingerprint]',
                  'y(t)  =  x(t) ∗ h(t)  [convolution output]']
        data   = [x, h, y_out]

        for i in range(3):
            fig4.add_trace(go.Scatter(
                x=t, y=data[i], name=labels[i],
                line=dict(color=colors[i], width=2.2),
                fill='tozeroy', fillcolor=fills[i],
                hovertemplate=f'<b>t</b> = %{{x:.3f}}s<br><b>val</b> = %{{y:.4f}}<extra>{labels[i][:4]}</extra>',
            ), row=i+1, col=1)

        # Subplot label annotations (left-aligned)
        label_cfg = [
            dict(text='① INPUT   x(t)', y_norm=0.97, color=x_color),
            dict(text='② SYSTEM   h(t)', y_norm=0.62, color=P['purple']),
            dict(text='③ OUTPUT   y(t) = x(t) ∗ h(t)', y_norm=0.27, color=P['teal']),
        ]
        for lc in label_cfg:
            fig4.add_annotation(
                x=0.01, y=lc['y_norm'],
                xref='paper', yref='paper',
                text=lc['text'],
                font=dict(color=lc['color'], size=9, family='Space Mono'),
                showarrow=False, xanchor='left', opacity=0.7,
            )

        # Axis styles for all rows
        ax4 = dict(gridcolor=P['grid'], gridwidth=1, showline=True,
                   linecolor=P['border'], linewidth=1, mirror=True,
                   tickfont=dict(color=P['muted'], size=9, family='Space Mono'),
                   zeroline=True, zerolinecolor=P['zero'], zerolinewidth=1)

        for r in range(1, 4):
            fig4.update_xaxes(**ax4, row=r, col=1)
            fig4.update_yaxes(**ax4, row=r, col=1)

        fig4.update_xaxes(
            title_text='Time  t  (s)',
            title_font=dict(color=P['muted2'], size=11, family='Syne'),
            row=3, col=1
        )

        fig4.update_layout(
            paper_bgcolor=P['panel'], plot_bgcolor=P['bg'],
            font=dict(family='Syne', color=P['muted2'], size=11),
            height=680, margin=dict(l=62, r=28, t=28, b=55),
            hovermode='x unified',
            hoverlabel=dict(bgcolor='#0D1830', bordercolor=P['border'],
                            font=dict(color=P['text'], family='Space Mono', size=11)),
            showlegend=False,
        )
        st.plotly_chart(fig4, use_container_width=True)
