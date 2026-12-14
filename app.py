import streamlit as st
import matplotlib.pyplot as plt
from fuzzy_controller import FuzzyRobotController
from simulator import simulate

st.set_page_config(page_title="Fuzzy Robot Navigation", page_icon="🤖", layout="wide")
st.title("🤖 Fuzzy Logic Controller — Autonomous Robot Navigation")
st.caption("Mamdani fuzzy inference • Centroid defuzzification • 2D obstacle avoidance")
with st.sidebar:
    st.header("Simulation settings")
    seed = st.number_input("Random seed", 1, 9999, 42)
    steps = st.slider("Maximum simulation steps", 100, 1200, 650, 50)
    movement = st.slider("Movement scale", 0.04, 0.16, 0.09, 0.01)
if st.button("▶ Run navigation simulation", type="primary") or "result" not in st.session_state:
    st.session_state.result = simulate(int(seed), steps, movement)
r = st.session_state.result
s = r["stats"]
a,b,c,d = st.columns(4)
a.metric("Status", s["status"]); b.metric("Steps", s["steps"])
c.metric("Minimum clearance", f'{s["min_clearance"]:.2f}')
d.metric("Distance to goal", f'{s["goal_distance"]:.2f}')
left,right = st.columns([1.4,1])
with left:
    st.subheader("Robot trajectory and obstacles")
    fig, ax = plt.subplots(figsize=(8,6))
    for ox,oy,rad in r["obstacles"]:
        ax.add_patch(plt.Circle((ox,oy),rad,color="tomato",alpha=.4))
    p=r["path"]; ax.plot(p[:,0],p[:,1],color="royalblue",label="Robot path")
    ax.scatter(*p[0],color="green",s=80,label="Start")
    ax.scatter(*r["goal"],color="gold",edgecolor="black",marker="*",s=220,label="Goal")
    ax.scatter(*p[-1],color="blue",marker="s",s=60,label="Final position")
    ax.set(xlim=(0,20),ylim=(0,20),xlabel="X position",ylabel="Y position")
    ax.set_aspect("equal"); ax.grid(alpha=.25); ax.legend()
    st.pyplot(fig); plt.close(fig)
with right:
    st.subheader("Steering and speed commands")
    f,ax=plt.subplots(figsize=(6,3)); ax.plot(r["steering"],label="Steering (degrees)")
    ax.set_xlabel("Step"); ax.grid(alpha=.25); ax.legend(); st.pyplot(f); plt.close(f)
    f,ax=plt.subplots(figsize=(6,3)); ax.plot(r["speed"],label="Speed (0–1)",color="darkorange")
    ax.set_xlabel("Step"); ax.grid(alpha=.25); ax.legend(); st.pyplot(f); plt.close(f)
st.subheader("Fuzzy controller design")
st.write("Inputs: obstacle distance, goal-relative angle and obstacle-relative bearing. Outputs: steering angle and speed. The controller uses triangular/trapezoidal membership functions, Mamdani min/max inference and centroid defuzzification.")
with st.expander("View 27-rule base"):
    st.dataframe(FuzzyRobotController().rule_table(),use_container_width=True)
st.info(s["message"])
st.caption("Educational 2D simulation only; not safety-certified for physical robots.")
