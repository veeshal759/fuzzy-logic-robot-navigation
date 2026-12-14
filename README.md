# Fuzzy Logic Controller for Autonomous Robot Navigation

A Streamlit application demonstrating a Mamdani fuzzy inference controller for a robot navigating a 2D environment with circular obstacles.

## Features
- Three fuzzy inputs: obstacle distance, goal-relative angle, obstacle-relative bearing.
- Two outputs: steering angle and speed command.
- Triangular and trapezoidal membership functions.
- 27 linguistic rule combinations (more than the required nine).
- Mamdani min/max inference and centroid defuzzification.
- 2D robot trajectory, obstacle map, steering and speed plots.
- Interactive simulation settings and rule-base inspection.

## Run locally (Windows)
```powershell
py -m venv .venv
.venv\\Scripts\\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Open the local URL printed by Streamlit, usually http://localhost:8501.

## Run tests
```powershell
python -m pytest -q
```

## Deploy on Streamlit Community Cloud
1. Upload the contents of this folder to a GitHub repository.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Click Create app, select your repository and `main` branch.
4. Set main file path to `app.py`.
5. Click Deploy. Dependencies are installed from `requirements.txt`.

## Controller design
Inputs are obstacle distance (Near/Medium/Far), goal-relative angle (Right/Center/Left), and obstacle-relative bearing (Right/Front/Left). Outputs are steering angle (Hard Right/Right/Straight/Left/Hard Left) and speed (Stop/Slow/Medium/Fast). Overlapping triangular and trapezoidal membership functions provide gradual transitions. The 27-rule base covers all combinations of input linguistic terms. Mamdani inference clips consequent membership functions by rule strength, aggregates them with maximum, and applies centroid defuzzification.

## Limitations
This is a simplified educational 2D simulation, not a validated navigation stack. Real robots require calibrated sensors, localization, collision checking, actuator constraints, fail-safe behavior and controlled testing.
