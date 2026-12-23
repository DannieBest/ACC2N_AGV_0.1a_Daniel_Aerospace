"""
ACC2N_AGV_0.1a - Aerospace
IMU attitude estimation (heading, roll, pitch) and camera gimbal stabilisation.
Simulation only.

What this does, in order:
  1. Makes up how the vehicle tilts: a 15 degree ramp, a gravel patch, a 90 degree turn.
  2. Models the IMU (gyroscope + accelerometer + compass) at 100 Hz, with noise.
  3. Fuses the sensors (complementary filter) to estimate heading, roll and pitch.
  4. Uses that estimate to steer a 2-axis gimbal (pan + tilt) so the camera keeps
     pointing at the same spot in the world while the vehicle tilts.
  5. Repeats the run with the stabiliser OFF to show why it is needed.

Run in Google Colab or any computer with Python 3, numpy and matplotlib.
Plots and a CSV log are saved in a folder called "results_aerospace".

Angle conventions (all in degrees):
  Vehicle frame: x forward, y left, z up.
  pitch  + = nose up      roll + = left side up      heading + = turn left (anticlockwise)
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 1. NUMBERS FROM THE DATASHEET
# ----------------------------------------------------------------------
IMU_HZ = 100.0            # IMU output rate (I2C, heading/roll/pitch in degrees)
TILT_MIN = -30.0          # gimbal tilt range, degrees
TILT_MAX = 60.0
# pan: 360 degrees (full rotation, so no pan limit is applied)
SAFETY_TILT = 30.0        # vehicle must stop above this tilt
RAMP_ANGLE = 15.0         # arena ramp

# ----------------------------------------------------------------------
# 2. MY ASSUMPTIONS (state these in the report)
# ----------------------------------------------------------------------
GYRO_NOISE = 0.2          # deg/s   random noise on each gyro reading
GYRO_BIAS = 0.5           # deg/s   constant gyro offset (this is what causes drift)
ACC_NOISE_FLAT = 0.3      # deg     accelerometer tilt noise on a smooth floor
ACC_NOISE_GRAVEL = 2.0    # deg     extra noise on gravel (vibration, jolts)
MAG_NOISE = 2.0           # deg     compass heading noise (IMU gives heading)
ALPHA = 0.98              # complementary filter: 98 % gyro, 2 % accelerometer/compass

SIM_DT = 0.001            # s   simulation step (1 kHz)
IMU_EVERY = 10            # IMU sample every 10 steps = 100 Hz
AXIS_TAU = 0.05           # s   gimbal motor response time
RATE_MAX = 120.0          # deg/s  fastest the gimbal axes can move

# Gimbal PID (error in degrees, output is the wanted axis speed in deg/s)
KP = 80.0
KI = 12.0
KD = 2.0                  # rate damping (uses the axis speed)

# Where the camera should look, fixed in the world
WORLD_AZ = 20.0           # deg, direction on the ground (anticlockwise from world x)
WORLD_EL = 10.0           # deg, above the horizon

T_END = 40.0              # s


# ----------------------------------------------------------------------
# 3. HELPERS
# ----------------------------------------------------------------------
def smooth(t, t0, t1):
    """Goes smoothly from 0 to 1 between t0 and t1."""
    s = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    return s * s * (3 - 2 * s)


def wrap180(a):
    """Wrap an angle (degrees) into -180..+180."""
    return (a + 180.0) % 360.0 - 180.0


def rot(roll, pitch, yaw):
    """Rotation matrix: vehicle frame -> world frame (angles in degrees)."""
    r, p, y = np.radians([roll, pitch, yaw])
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])      # positive pitch = nose up
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def direction(az, el):
    """Unit vector for an azimuth and elevation (degrees)."""
    a, e = np.radians(az), np.radians(el)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


# ----------------------------------------------------------------------
# 4. HOW THE VEHICLE TILTS (the "truth")
# ----------------------------------------------------------------------
def vehicle_motion(t):
    """
    0 - 5 s    flat floor
    5 - 17 s   climbs the 15 degree ramp, then levels off at the top
    22 - 32 s  gravel patch: random-looking rocking in roll and pitch
    34 - 38 s  turns left by 90 degrees
    """
    ramp = RAMP_ANGLE * (smooth(t, 5, 8) - smooth(t, 14, 17))
    gravel_on = smooth(t, 22, 23) - smooth(t, 31, 32)
    roll = gravel_on * (3.0 * np.sin(2 * np.pi * 1.3 * t)
                        + 1.5 * np.sin(2 * np.pi * 2.7 * t + 1.0)
                        + 0.8 * np.sin(2 * np.pi * 4.1 * t + 2.0))
    pitch = ramp + gravel_on * (1.5 * np.sin(2 * np.pi * 1.7 * t + 0.5)
                                + 0.8 * np.sin(2 * np.pi * 3.3 * t))
    yaw = 90.0 * smooth(t, 34, 38)
    return roll, pitch, yaw, gravel_on


# ----------------------------------------------------------------------
# 5. THE IMU: sensors + sensor fusion
# ----------------------------------------------------------------------
def run_imu(t, roll, pitch, yaw, gravel_on, rng):
    """
    Gyroscope: measures turning speed. Smooth, but a small offset makes it drift.
    Accelerometer: senses gravity, so it gives roll and pitch with no drift, but is noisy.
    Compass: gives heading, noisy.
    Complementary filter: trust the gyro in the short term, correct slowly with the others.
    """
    idx = np.arange(0, len(t), IMU_EVERY)
    dt = IMU_EVERY * SIM_DT

    # turning speeds of the vehicle (small-angle approximation)
    roll_rate = np.gradient(roll, SIM_DT)[idx]
    pitch_rate = np.gradient(pitch, SIM_DT)[idx]
    yaw_rate = np.gradient(yaw, SIM_DT)[idx]

    n = len(idx)
    gyro_x = roll_rate + GYRO_BIAS + rng.normal(0, GYRO_NOISE, n)
    gyro_y = pitch_rate + GYRO_BIAS + rng.normal(0, GYRO_NOISE, n)
    gyro_z = yaw_rate + GYRO_BIAS + rng.normal(0, GYRO_NOISE, n)

    acc_sigma = ACC_NOISE_FLAT + (ACC_NOISE_GRAVEL - ACC_NOISE_FLAT) * gravel_on[idx]
    roll_acc = roll[idx] + rng.normal(0, 1, n) * acc_sigma
    pitch_acc = pitch[idx] + rng.normal(0, 1, n) * acc_sigma
    heading_mag = yaw[idx] + rng.normal(0, MAG_NOISE, n)

    roll_e = np.zeros(n)
    pitch_e = np.zeros(n)
    yaw_e = np.zeros(n)
    for k in range(1, n):
        roll_e[k] = ALPHA * (roll_e[k - 1] + gyro_x[k] * dt) + (1 - ALPHA) * roll_acc[k]
        pitch_e[k] = ALPHA * (pitch_e[k - 1] + gyro_y[k] * dt) + (1 - ALPHA) * pitch_acc[k]
        predicted = yaw_e[k - 1] + gyro_z[k] * dt
        yaw_e[k] = predicted + (1 - ALPHA) * wrap180(heading_mag[k] - predicted)

    return {"idx": idx, "roll": roll_e, "pitch": pitch_e, "yaw": yaw_e,
            "roll_acc": roll_acc, "pitch_acc": pitch_acc, "heading_mag": heading_mag}


# ----------------------------------------------------------------------
# 6. THE GIMBAL: turn the estimate into pan and tilt commands
# ----------------------------------------------------------------------
def pointing_command(roll, pitch, yaw, pan_now):
    """
    We want the camera to look along a fixed world direction.
    Rotate that direction into the vehicle frame using the (estimated) attitude,
    then read off the pan and tilt angles that point the camera that way.
    """
    u_world = direction(WORLD_AZ, WORLD_EL)
    u_body = rot(roll, pitch, yaw).T @ u_world
    pan = np.degrees(np.arctan2(u_body[1], u_body[0]))
    tilt = np.degrees(np.arcsin(np.clip(u_body[2], -1, 1)))
    pan = pan_now + wrap180(pan - pan_now)          # take the short way round
    tilt = float(np.clip(tilt, TILT_MIN, TILT_MAX))  # gimbal tilt range from the datasheet
    return pan, tilt


def run_gimbal(t, roll, pitch, yaw, est, stabilise=True):
    """Simulate the pan and tilt axes (motor + PID) and measure how well the camera points."""
    n = len(t)
    u_want = direction(WORLD_AZ, WORLD_EL)

    # start already pointing at the target (the vehicle starts level)
    pan, tilt = pointing_command(roll[0], pitch[0], yaw[0], 0.0)
    pan_hold, tilt_hold = pan, tilt                  # used when the stabiliser is OFF
    w_pan = w_tilt = 0.0                             # axis speeds, deg/s
    i_pan = i_tilt = 0.0                             # PID integrals
    cmd_pan, cmd_tilt = pan, tilt

    out = np.zeros((n, 5))   # pan, tilt, cmd_pan, cmd_tilt, pointing error
    for i in range(n):
        if stabilise:
            if i % IMU_EVERY == 0:
                k = i // IMU_EVERY
                cmd_pan, cmd_tilt = pointing_command(est["roll"][k], est["pitch"][k],
                                                     est["yaw"][k], pan)
            # PID on each axis: error -> wanted speed -> motor -> angle
            e_pan = cmd_pan - pan
            e_tilt = cmd_tilt - tilt
            i_pan = float(np.clip(i_pan + e_pan * SIM_DT, -20, 20))
            i_tilt = float(np.clip(i_tilt + e_tilt * SIM_DT, -20, 20))
            u_pan = float(np.clip(KP * e_pan + KI * i_pan - KD * w_pan, -RATE_MAX, RATE_MAX))
            u_tilt = float(np.clip(KP * e_tilt + KI * i_tilt - KD * w_tilt, -RATE_MAX, RATE_MAX))
            w_pan += (u_pan - w_pan) / AXIS_TAU * SIM_DT
            w_tilt += (u_tilt - w_tilt) / AXIS_TAU * SIM_DT
            pan += w_pan * SIM_DT
            tilt += w_tilt * SIM_DT
            if tilt <= TILT_MIN or tilt >= TILT_MAX:         # hard stops
                tilt = float(np.clip(tilt, TILT_MIN, TILT_MAX))
                w_tilt = 0.0
        else:
            pan, tilt = pan_hold, tilt_hold
            cmd_pan, cmd_tilt = pan_hold, tilt_hold

        # where is the camera really pointing, in the world?
        u_cam = rot(roll[i], pitch[i], yaw[i]) @ direction(pan, tilt)
        err = np.degrees(np.arccos(np.clip(u_cam @ u_want, -1, 1)))
        out[i] = (pan, tilt, cmd_pan, cmd_tilt, err)
    return out


# ----------------------------------------------------------------------
# 7. RESULTS: numbers, plots, csv
# ----------------------------------------------------------------------
PHASES = [("Ramp climb (5-20 s)", 5, 20),
          ("Gravel patch (22-32 s)", 22, 32),
          ("90 degree turn (34-38 s)", 34, 38),
          ("Whole run", 0, T_END)]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def print_results(t, roll, pitch, yaw, est, on, off):
    idx = est["idx"]
    print("\nIMU estimate error (estimate minus truth), RMS in degrees")
    for name, e, truth in (("roll", est["roll"], roll), ("pitch", est["pitch"], pitch),
                           ("heading", est["yaw"], yaw)):
        raw = {"roll": est["roll_acc"], "pitch": est["pitch_acc"], "heading": est["heading_mag"]}[name]
        print(f"  {name:8s} filtered {rms(e - truth[idx]):.2f}    raw sensor alone {rms(raw - truth[idx]):.2f}")

    print("\nCamera pointing error (degrees): stabiliser ON vs OFF")
    print(f"  {'phase':28s} {'ON rms':>8s} {'ON peak':>8s} {'OFF rms':>8s} {'OFF peak':>9s}")
    for name, a, b in PHASES:
        m = (t >= a) & (t <= b)
        print(f"  {name:28s} {rms(on[m, 4]):8.2f} {on[m, 4].max():8.2f} "
              f"{rms(off[m, 4]):8.2f} {off[m, 4].max():9.2f}")

    tilt_true = np.degrees(np.arccos(np.clip(
        np.array([rot(roll[i], pitch[i], yaw[i])[2, 2] for i in range(0, len(t), 100)]), -1, 1)))
    print(f"\nLargest vehicle tilt in the run: {tilt_true.max():.1f} deg (safety limit {SAFETY_TILT:.0f} deg)")
    print(f"Gimbal tilt range used: {on[:, 1].min():.1f} to {on[:, 1].max():.1f} deg "
          f"(allowed {TILT_MIN:.0f} to {TILT_MAX:.0f} deg)")
    need = WORLD_EL - SAFETY_TILT
    print(f"At the {SAFETY_TILT:.0f} deg safety tilt the gimbal needs about {need:.0f} deg tilt, "
          f"inside its range.")


def make_plots(t, roll, pitch, yaw, est, on, off, folder):
    idx = est["idx"]
    ti = t[idx]

    # Plot 1: how the vehicle tilts
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for a, y, name in zip(ax, (pitch, roll, yaw), ("Pitch (deg)", "Roll (deg)", "Heading (deg)")):
        a.plot(t, y, lw=1.2)
        a.set_ylabel(name)
        a.grid(alpha=0.3)
    ax[0].axvspan(5, 17, color="C1", alpha=0.12, label="15 deg ramp")
    ax[1].axvspan(22, 32, color="C2", alpha=0.12, label="gravel")
    ax[2].axvspan(34, 38, color="C3", alpha=0.12, label="turn")
    for a in ax:
        a.legend(loc="upper left", fontsize=8)
    ax[2].set_xlabel("time (s)")
    fig.suptitle("Test: how the vehicle moves (the disturbance)")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "plot1_vehicle_motion.png"), dpi=130)

    # Plot 2: IMU estimate against truth
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    items = (("Pitch (deg)", pitch, est["pitch_acc"], est["pitch"], "accelerometer alone"),
             ("Roll (deg)", roll, est["roll_acc"], est["roll"], "accelerometer alone"),
             ("Heading (deg)", yaw, est["heading_mag"], est["yaw"], "compass alone"))
    for a, (name, truth, raw, filt, rawname) in zip(ax, items):
        a.plot(ti, raw, color="0.75", lw=0.8, label=rawname)
        a.plot(t, truth, "k", lw=1.2, label="truth")
        a.plot(ti, filt, "C3", lw=1.2, label="IMU estimate (filtered)")
        a.set_ylabel(name)
        a.grid(alpha=0.3)
        a.legend(loc="upper left", fontsize=8, ncol=3)
    ax[2].set_xlabel("time (s)")
    fig.suptitle("IMU: the filter removes noise and follows the true angles")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "plot2_imu_estimate.png"), dpi=130)

    # Plot 3: gimbal axes
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax[0].plot(t, on[:, 2], "--", color="0.5", lw=1, label="pan command")
    ax[0].plot(t, on[:, 0], "C0", lw=1.2, label="pan actual")
    ax[0].set_ylabel("Pan (deg)")
    ax[1].plot(t, on[:, 3], "--", color="0.5", lw=1, label="tilt command")
    ax[1].plot(t, on[:, 1], "C1", lw=1.2, label="tilt actual")
    ax[1].axhline(TILT_MIN, color="r", lw=0.8, ls=":")
    ax[1].axhline(TILT_MAX, color="r", lw=0.8, ls=":", label="datasheet tilt limits")
    ax[1].set_ylabel("Tilt (deg)")
    ax[1].set_xlabel("time (s)")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(loc="upper right", fontsize=8)
    fig.suptitle("Gimbal: pan and tilt move opposite to the vehicle tilt")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "plot3_gimbal_axes.png"), dpi=130)

    # Plot 4: the main result
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(t, off[:, 4], "r", lw=1.2, label="stabiliser OFF")
    ax[0].plot(t, on[:, 4], "g", lw=1.2, label="stabiliser ON")
    ax[0].set_ylabel("Pointing error (deg)")
    ax[0].legend(loc="upper left")
    ax[1].plot(t, on[:, 4], "g", lw=1.2)
    ax[1].set_ylabel("Pointing error, ON only (deg)")
    ax[1].set_xlabel("time (s)")
    for a in ax:
        a.grid(alpha=0.3)
        a.axvspan(5, 17, color="C1", alpha=0.10)
        a.axvspan(22, 32, color="C2", alpha=0.10)
        a.axvspan(34, 38, color="C3", alpha=0.10)
    fig.suptitle("Camera pointing error: ramp (orange), gravel (green), turn (red)")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "plot4_pointing_error.png"), dpi=130)
    plt.show()


def save_csv(t, roll, pitch, yaw, est, on, off, folder):
    step = 10
    header = ["time_s", "roll_true", "pitch_true", "heading_true", "roll_est", "pitch_est",
              "heading_est", "pan_deg", "tilt_deg", "error_on_deg", "error_off_deg"]
    k = np.arange(0, len(t), step) // IMU_EVERY
    k = np.minimum(k, len(est["roll"]) - 1)
    with open(os.path.join(folder, "aerospace_log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for j, i in enumerate(range(0, len(t), step)):
            w.writerow([round(t[i], 3), round(roll[i], 3), round(pitch[i], 3), round(yaw[i], 3),
                        round(est["roll"][k[j]], 3), round(est["pitch"][k[j]], 3),
                        round(est["yaw"][k[j]], 3), round(on[i, 0], 3), round(on[i, 1], 3),
                        round(on[i, 4], 4), round(off[i, 4], 4)])


# ----------------------------------------------------------------------
# 8. RUN EVERYTHING
# ----------------------------------------------------------------------
if __name__ == "__main__":
    out = "results_aerospace"
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(7)          # same noise every run

    t = np.arange(0, T_END + SIM_DT / 2, SIM_DT)
    roll, pitch, yaw, gravel_on = vehicle_motion(t)

    est = run_imu(t, roll, pitch, yaw, gravel_on, rng)
    on = run_gimbal(t, roll, pitch, yaw, est, stabilise=True)
    off = run_gimbal(t, roll, pitch, yaw, est, stabilise=False)

    print_results(t, roll, pitch, yaw, est, on, off)
    save_csv(t, roll, pitch, yaw, est, on, off, out)
    make_plots(t, roll, pitch, yaw, est, on, off, out)
    print(f"\nDone. Plots and the CSV log are in the '{out}' folder.")
