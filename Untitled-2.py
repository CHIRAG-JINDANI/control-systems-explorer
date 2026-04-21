import streamlit as st
import numpy as np
from scipy import signal
import plotly.graph_objects as go
import plotly.subplots as sp

# ==========================================
# PAGE CONFIG & LAYOUT
# ==========================================
st.set_page_config(page_title="Control Systems Explorer", layout="wide", initial_sidebar_state="expanded")

# ==========================================
# LEFT PANEL: SYSTEM SETUP (Sidebar)
# ==========================================
st.sidebar.title("System Setup")
st.sidebar.markdown("Define your standard 2nd-order system parameters.")

# Sliders for Zeta and Wn
zeta = st.sidebar.slider("Damping Ratio (ζ)", min_value=0.0, max_value=2.0, value=0.2, step=0.05,
                         help="Controls how fast oscillations die out. <1 is underdamped, >1 is overdamped.")
wn = st.sidebar.slider("Natural Frequency (ωₙ)", min_value=0.5, max_value=10.0, value=2.0, step=0.1,
                       help="The frequency the system would oscillate at if there were no damping (rad/s).")

# Calculate coefficients
num = [wn**2]
den = [1, 2*zeta*wn, wn**2]
sys = signal.TransferFunction(num, den)

# Display Transfer Function dynamically
st.sidebar.markdown("### Transfer Function")
st.sidebar.latex(rf"H(s) = \frac{{{wn**2:.2f}}}{{s^2 + {2*zeta*wn:.2f}s + {wn**2:.2f}}}")

st.sidebar.markdown("---")
st.sidebar.markdown("### System Insights")

# Determine stability and damping type
if zeta < 0:
    damping_type = "Unstable"
    badge_color = "red"
elif zeta == 0:
    damping_type = "Marginally Stable"
    badge_color = "orange"
elif 0 < zeta < 1:
    damping_type = "Underdamped"
    badge_color = "blue"
elif zeta == 1:
    damping_type = "Critically Damped"
    badge_color = "green"
else:
    damping_type = "Overdamped"
    badge_color = "green"

st.sidebar.markdown(f"**Damping Profile:** :{badge_color}[{damping_type}]")

# Display Poles
poles = sys.poles
st.sidebar.markdown("**Poles:**")
for p in poles:
    st.sidebar.code(f"s = {np.real(p):.3f} {'+' if np.imag(p)>=0 else '-'} {abs(np.imag(p)):.3f}j")


# ==========================================
# CENTER CANVAS: MAIN VISUALIZATION
# ==========================================
st.title("Control Systems Explorer")
st.markdown("Explore the relationship between system parameters, pole locations, and time/frequency responses.")

tab1, tab2, tab3 = st.tabs(["Time Domain", "s-Plane (Pole Map)", "Frequency Domain (Bode)"])

with tab1:
    st.header("Step Response")
    # Generate step response data
    t, y = signal.step(sys, T=np.linspace(0, max(15, 10/wn), 500))
    
    fig_step = go.Figure()
    fig_step.add_trace(go.Scatter(x=t, y=y, mode='lines', name='Step Response', line=dict(color='#0078D7', width=3)))
    fig_step.add_trace(go.Scatter(x=[t[0], t[-1]], y=[1, 1], mode='lines', name='Target', line=dict(color='gray', dash='dash')))
    
    fig_step.update_layout(
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        template="plotly_white",
        hovermode="x unified"
    )
    st.plotly_chart(fig_step, width="stretch")

with tab2:
    st.header("Pole-Zero Map")
    fig_pz = go.Figure()
    
    # Shade Right-Half Plane (Danger Zone)
    fig_pz.add_vrect(x0=0, x1=max(5, max(np.real(poles))+2), fillcolor="red", opacity=0.1, layer="below", line_width=0)
    
    # Plot Poles
    fig_pz.add_trace(go.Scatter(
        x=np.real(poles), 
        y=np.imag(poles), 
        mode='markers', 
        name='Poles',
        marker=dict(symbol='x', size=15, color='red', line=dict(width=2))
    ))
    
    # Add axes
    fig_pz.add_hline(y=0, line_width=1, line_color="black")
    fig_pz.add_vline(x=0, line_width=2, line_dash="dash", line_color="black")
    
    # Dynamic axis limits to keep the plot looking clean
    max_range = max(wn + 1, 5)
    fig_pz.update_layout(
        xaxis_title="Real (σ)",
        yaxis_title="Imaginary (jω)",
        xaxis_range=[-max_range, max_range],
        yaxis_range=[-max_range, max_range],
        width=700,
        height=700,
        template="plotly_white",
        showlegend=False
    )
    # Force square aspect ratio so angles are accurate
    fig_pz.update_yaxes(scaleanchor="x", scaleratio=1)
    
    st.plotly_chart(fig_pz, width="stretch")
with tab3:
    st.header("Bode Plot")
    # Generate Bode data
    w, mag, phase = signal.bode(sys)
    
    # Create subplots (stacked)
    fig_bode = sp.make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1)
    
    # Magnitude Plot
    fig_bode.add_trace(go.Scatter(x=w, y=mag, mode='lines', name='Magnitude (dB)', line=dict(color='#0078D7')), row=1, col=1)
    # Phase Plot
    fig_bode.add_trace(go.Scatter(x=w, y=phase, mode='lines', name='Phase (deg)', line=dict(color='#E81123')), row=2, col=1)
    
    fig_bode.update_layout(
        template="plotly_white",
        height=600,
        hovermode="x unified"
    )
    
    fig_bode.update_xaxes(type="log", title_text="Frequency (rad/s)", row=2, col=1)
    fig_bode.update_yaxes(title_text="Magnitude (dB)", row=1, col=1)
    fig_bode.update_yaxes(title_text="Phase (Degrees)", row=2, col=1)
    
    st.plotly_chart(fig_bode, width="stretch")