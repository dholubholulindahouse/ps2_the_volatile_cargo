import numpy as np
import pandas as pd
from collections import deque

# =========================
# CONFIG
# =========================
DATASET_CSV = "road_profiles.csv"
OUTPUT_CSV = "submission.csv"

dt = 0.005
delay_steps = 4

# =========================
# QUARTER CAR PARAMETERS
# =========================
m_s = 290.0
m_u = 59.0
k_s = 16000.0
k_t = 190000.0

c_min = 800.0
c_max = 3500.0

# =========================
# UTILS
# =========================
def rms(x):
    return np.sqrt(np.mean(x**2))

def clip(x, lo, hi):
    return max(lo, min(hi, x))

# =========================
# CONTROLLER (SMOOTH SKYHOOK V2)
# =========================
class SuspensionController:
    def __init__(self):
        self.vs = 0.0
        self.vu = 0.0
        self.c_prev = c_min
        # Higher alpha = smoother velocity estimation
        self.alpha = 0.995 
        
        # PARAMETERS TO TUNE
        # Gain for the skyhook force
        self.skyhook_gain = 2800.0 
        # Smoothness factor (0.0 to 1.0). Higher = more inertia in damping changes
        self.smoothing_factor = 0.95
        # Max change in C per step. 
        # LOWERING THIS KILL JERK (The secret sauce)
        self.dc_max = 40.0 

    def update(self, a_s, a_u, z_s, z_u):
        # 1. State Estimation (Integration)
        self.vs = self.alpha * self.vs + a_s * dt
        self.vu = self.alpha * self.vu + a_u * dt
        
        v_rel = self.vs - self.vu
        
        # 2. Continuous Skyhook Logic
        # We want a force F_ideal = -Gain * v_s to keep body still.
        # Since F = c * v_rel, then c_target = F_ideal / v_rel
        
        # Avoid divide by zero
        denom = v_rel if abs(v_rel) > 0.01 else 0.01 * np.sign(v_rel)
        
        # Basic Skyhook demand
        c_demand = (self.skyhook_gain * self.vs) / denom
        
        # Skyhook logic: Damping is strictly dissipative. 
        # We can only generate force opposing v_rel.
        # If demand and actual motion agree, apply damping. If not, go soft.
        if (self.vs * v_rel) > 0:
            target_c = clip(c_demand, c_min, c_max)
        else:
            target_c = c_min

        # 3. Aggressive Smoothing (Low Pass Filter)
        # This prevents the "steps" in force that cause Jerk spikes
        c_smooth = (self.smoothing_factor * self.c_prev) + ((1 - self.smoothing_factor) * target_c)

        # 4. Slew Rate Limiter (Jerk Cap)
        # Physically limit how fast the valve can open/close per timestep
        c_limited = clip(c_smooth, self.c_prev - self.dc_max, self.c_prev + self.dc_max)
        
        # Final Clamp
        final_c = clip(c_limited, c_min, c_max)

        self.c_prev = final_c
        return final_c

# =========================
# SIMULATION
# =========================
def simulate_profile(t, road):
    N = len(t)

    z_s = np.zeros(N)
    z_u = np.zeros(N)
    v_s = np.zeros(N)
    v_u = np.zeros(N)
    a_s_hist = np.zeros(N)

    controller = SuspensionController()
    delay_buffer = deque([c_min] * delay_steps, maxlen=delay_steps)

    # Pre-calculate constants to speed up loop
    ms_inv = 1.0 / m_s
    mu_inv = 1.0 / m_u

    for k in range(1, N):
        c_applied = delay_buffer[0]
        
        # Displacement deltas
        zs_zu = z_s[k-1] - z_u[k-1]
        vs_vu = v_s[k-1] - v_u[k-1]
        zu_r  = z_u[k-1] - road[k-1]

        # Forces
        f_spring = k_s * zs_zu
        f_damp = c_applied * vs_vu
        f_tire = k_t * zu_r

        # Equations of motion
        a_s = (-f_spring - f_damp) * ms_inv
        a_u = (f_spring + f_damp - f_tire) * mu_inv

        # Controller Update
        c_req = controller.update(a_s, a_u, z_s[k-1], z_u[k-1])
        delay_buffer.append(c_req)

        # Euler Integration
        v_s[k] = v_s[k-1] + a_s * dt
        v_u[k] = v_u[k-1] + a_u * dt
        z_s[k] = z_s[k-1] + v_s[k] * dt
        z_u[k] = z_u[k-1] + v_u[k] * dt

        a_s_hist[k] = a_s

    return z_s, z_u, a_s_hist

# =========================
# METRICS
# =========================
def compute_metrics(z_s, a_s):
    z_rel = z_s - z_s[0]

    rms_zs = rms(z_rel)
    max_zs = np.max(np.abs(z_rel))

    jerk = np.diff(a_s) / dt
    rms_jerk = rms(jerk)
    jerk_max = np.max(np.abs(jerk))

    comfort_score = (
        0.5 * rms_zs +
        max_zs +
        0.5 * rms_jerk +
        jerk_max
    )

    return rms_zs, max_zs, rms_jerk, comfort_score

# =========================
# MAIN
# =========================
def main():
    # If running locally without the CSV, generate dummy data or fail gracefully
    try:
        df = pd.read_csv(DATASET_CSV)
    except FileNotFoundError:
        print(f"Error: {DATASET_CSV} not found. Please ensure the file is in the directory.")
        return

    t = df["t"].values
    rows = []
    
    total_score = 0

    print(f"{'Profile':<10} | {'RMS Zs':<10} | {'Max Zs':<10} | {'RMS Jerk':<10} | {'Score':<10}")
    print("-" * 65)

    for i in range(1, 6):
        col_name = f"profile_{i}"
        if col_name not in df.columns:
            continue
            
        road = df[col_name].values
        z_s, z_u, a_s = simulate_profile(t, road)

        rms_zs, max_zs, rms_jerk, comfort = compute_metrics(z_s, a_s)
        total_score += comfort

        rows.append({
            "profile": col_name,
            "rms_zs": rms_zs,
            "max_zs": max_zs,
            "rms_jerk": rms_jerk,
            "comfort_score": comfort
        })
        
        print(f"{col_name:<10} | {rms_zs:.4f}     | {max_zs:.4f}     | {rms_jerk:.4f}     | {comfort:.4f}")

    print("-" * 65)
    print(f"Average Score: {total_score / 5:.4f}")

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved results to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()