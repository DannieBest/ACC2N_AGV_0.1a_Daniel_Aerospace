# ACC2N_AGV_0.1a_Daniel_Aerospace
IMU attitude estimation and camera gimbal stabilisation for the ACC2N 6x6 AGV (MATLAB/Octave simulation)

# ACC2N_AGV_0.1a - Aerospace

**Name:** David Daniel
**Department:** Aerospace Engineering

## What this project is
The IMU system and camera gimbal stabilisation for the ACC2N AGV, a 6x6 skid-steer vehicle.
The IMU measures the vehicle's heading, roll and pitch. A 2-axis gimbal (pan and tilt) uses that
estimate to keep the camera pointing at the same spot while the vehicle tilts.
Everything is simulated in software.

## How it works
1. **Vehicle motion:** the vehicle drives on a flat floor, climbs the 15 degree ramp (5 to 17 s),
   crosses a gravel patch (22 to 32 s) and turns left by 90 degrees (34 to 38 s).
2. **IMU model (100 Hz):** a gyroscope, an accelerometer and a compass, each with noise.
   The gyroscope also has a small constant offset, which makes it drift.
3. **Sensor fusion:** a complementary filter (98% gyroscope, 2% accelerometer and compass)
   estimates heading, roll and pitch.
4. **Gimbal control:** the wanted camera direction is rotated into the vehicle frame using the
   estimate, which gives the pan and tilt commands. A PID controller moves each axis.
   Tilt is limited to the datasheet range of -30 to +60 degrees.
5. **Comparison:** the same run is repeated with the stabiliser off.

## Results
Camera pointing error, stabiliser off against on:

| Phase | Off (RMS) | On (RMS) | On (peak) |
|---|---|---|---|
| 15 degree ramp climb | 10.46 deg | 0.48 deg | 0.82 deg |
| Gravel patch | 1.34 deg | 0.74 deg | 1.85 deg |
| 90 degree turn | 53.87 deg | 0.73 deg | 1.23 deg |

- The filtered IMU estimate is within about 0.3 degrees RMS of the true angles. The raw sensors alone were
  off by about 0.95 degrees (accelerometer) and 2.0 degrees (compass).
- The largest vehicle tilt was 15 degrees, against the 30 degree safety limit.
  The gimbal used -4.6 to +12.7 degrees of tilt, inside its allowed range.
- On gravel the improvement is smaller, because the vehicle rocks faster than the gimbal can follow
  and the sensor noise is higher there.

## Files
- `agv_aerospace_gimbal.py`: the simulation code
- `plot1_vehicle_motion.png`: how the vehicle tilts and turns
- `plot2_imu_estimate.png`: IMU estimate against the true angles
- `plot3_gimbal_axes.png`: gimbal pan and tilt, commands and actual angles
- `plot4_pointing_error.png`: camera pointing error, stabiliser on and off
- `aerospace_log.csv`: logged data from the run

## How to run
1. Open Google Colab (colab.research.google.com) and create a new notebook.
2. Paste the code into the first cell and click the play button.
3. Plots and the CSV log are saved in a folder called `results_aerospace`.

## Demo video
https://youtube.com/shorts/h37SbQEhAew?si=FKxrTZW89JaxaqT6

## Assumptions
- Sensor noise: gyroscope 0.2 deg/s, accelerometer 0.3 degrees (2.0 on gravel), compass 2.0 degrees.
- Constant gyroscope offset of 0.5 deg/s.
- The IMU includes a compass, since it outputs heading.
- Gimbal axis response time of 0.05 s and a maximum speed of 120 deg/s.
- The camera looks at a fixed point in the world (20 degrees to the left of the world x-axis, 10 degrees above the horizon).
- A pan and tilt gimbal holds the pointing direction but does not stop the image itself from rotating when the vehicle rolls.

## Software used
Python 3, NumPy, Matplotlib, Google Colab, GitHub.

## Sources
ACC2N_AGV_0.1a task brief and datasheet. The code was written with help from an AI assistant (Claude).
