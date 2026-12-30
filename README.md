# HIP 7743 b: code for a giant planet candidate

HIP 7743 (GJ 65.2) is an orange dwarf star 35 parsecs (115 light-years) away. Two public data sets, HARPS velocities and Gaia DR4 positions, show it moving as if a planet slightly heavier than Jupiter circles it every 4.3 years.

**This is an unconfirmed candidate.** Its entry is on Skydex: [skydex.org/hip-7743-b-candidate](https://skydex.org/hip-7743-b-candidate). This repository holds the code and results behind it.

![HARPS velocities of HIP 7743 with the fitted orbit](results/velocities.png)

## Result

From `results/fit_to_2025.csv`, using Gaia DR4 and 21 nights of HARPS:

| Quantity | Median | 5th to 95th percentile |
|---|---|---|
| Period | 4.32 years | 4.28 to 4.36 |
| Mass, for a star of 0.73 solar masses | 1.34 Jupiter masses | 1.17 to 1.52 |
| Orbit tilt | 68 degrees | 59 to 75 |
| Eccentricity | 0.15 | 0.10 to 0.25 |
| Velocity swing (half) | 29 m/s | 26 to 34 |
| Orbit size from velocities, divided by size from Gaia | 1.09 | 0.90 to 1.33 |

The last row should be 1 if the companion gives off almost no light, as a planet would. The mass range leaves out the uncertainty in the star's own mass, which is about 11%.

## Run it

You need Python 3.12 or newer, about 250 MB of disk and an internet connection.

```
pip install -r requirements.txt
./run_all.sh
```

The download took under two minutes when tested, and the rest just over a minute on four cores.

The fits and shuffles use random draws, so a few numbers here differ slightly from the Skydex page: the top of the tilt range is 75 degrees instead of 74, the top of the size ratio is 1.33 instead of 1.37, and the best Gaia shuffle is 68 instead of 85.

| Step | What it does |
|---|---|
| `download.py` | Gets the Gaia epoch astrometry, the HARPS-RVBank velocities and 16 HARPS spectra |
| `measure_velocities.py` | Measures the velocity in each spectrum from 2016 to 2025 |
| `fit_to_2021.py` | Fits Gaia and the 15 usable nights up to 2021, then tries to break the result |
| `predict.py` | Forecasts the velocity after 2021 from that fit |
| `fit_to_2025.py` | Fits all 21 nights. This gives the table above |
| `checks.py` | Scores the forecast against the newer velocities, and shuffles both data sets |
| `figure.py` | Draws the chart |

`orbit.py` holds the orbit model and data loading that the other scripts share.

## Checks

- **Forecast.** The fit to data up to 2021 predicted a fall in 2022, a return by 2024 and a high in 2025. The six newer velocities did that, but the 2022 dip was deeper than forecast. The mismatch has a chance probability of about 2%. A constant velocity fails badly: chi-square 176, against 14.5 for the forecast.
- **Shuffled Gaia data.** A circular orbit improves the fit by 205 in chi-square. The best of 1,500 shuffles gives 68. Repeating the whole test 60 times with new random draws gave a best shuffle between 63 and 93, still far below 205.
- **Shuffled HARPS data.** The improvement is 324, and the best of 300 shuffles gives 273. With only 21 nights and a free period, shuffled data can come fairly close, so HARPS alone is a weaker argument than the two data sets together.
- **Other velocities.** HARPS's own pipeline velocities give the same period range and nearly the same mass for the data up to 2021.
- **Leaving out seasons.** With Gaia included, dropping any one season up to 2021 keeps the period between 4.1 and 5.15 years.
- **Stellar activity.** None of the eight indicators tested explains the velocities. The closest is the line width, with a 5% chance of following the orbit by luck.

## Limits

- Everything rests on the same two data sets. New observations are the real test.
- 21 nights over 21 years is thin.
- Two velocities taken 13 days apart in 2025 differ by 17 m/s, more than their errors suggest.
- The star's own noise is an assumption: 3.5 m/s in the fit to 2021 and 4 m/s in the fit to 2025.
- The first HARPS spectrum (August 2004) is left out, because HARPS's own reduction of it is off by 42 km/s. [Avi Agola's re-analysis](https://skydex.org/hip-7743-b-candidate#followup-new-speeds-and-gaia-agree-on-the-planet) measured it with other code and found the same orbit with or without it.
- The star came out of a wider search of HARPS stars that Gaia sees accelerating. That search is not included here.
- The forecast was made before the newer velocities were read, but the record of that is in a private repository. What you can check here is that `predict.py` uses only data up to 2021.

HARPS spectra from August and September 2026 exist and become public in 2027. This orbit predicts velocities near its mean then, between -12 and 9 m/s.

## Data credits

- Based on data obtained from the ESO Science Archive Facility under programmes 072.C-0488, 090.C-0421, 091.C-0034, 196.C-1006, 0101.C-0379, 0102.C-0558, 0103.C-0432, 106.21R4 and 108.222V.
- [HARPS-RVBank](https://github.com/3fon3fonov/HARPS_RVBank) version 2: Trifonov et al. 2020; Perdelwitz et al. 2024.
- This work uses data from the European Space Agency mission Gaia, processed by the Gaia Data Processing and Analysis Consortium (DPAC).

## License

The code is under the [MIT license](LICENSE). The HARPS and Gaia data it downloads keep their own terms.
