# Thermocouple Time-Constant Lab

`thermocouple_tau` fits a first-order step response to a thermocouple log. It reports
the **time constant τ with a confidence interval** and the **convection coefficient h** that
τ implies, and runs a **Biot-number check** to confirm the lumped (first-order) model applies.

It reads the handheld logger's export format directly. The logs in
[`examples/`](examples/) are my own runs from **ME 345W Lab 2, Temperature Measurement
and Time Constant** ("Atmosphere to Ice Water" and "Atmosphere to Body"), and the outputs
below come from those files.

## The engineering

### First-order step response (Figliola & Beasley, ch. 3)

A sensor that stores heat in a single lumped mass and exchanges it by convection
obeys

    tau * dT/dt + T = T_f

For a step in the surroundings from `T_i` to `T_f` at time `t0`:

    T(t) = T_f + (T_i - T_f) * exp(-(t - t0) / tau)          for t >= t0

The **error fraction**

    Gamma(t) = (T - T_f) / (T_i - T_f) = exp(-(t - t0) / tau)

decays by a factor of e every τ. After 1, 2, 3 and 5 τ the sensor has covered
63.2 %, 86.5 %, 95.0 % and 99.3 % of the step.

### Three estimates of τ

| Method | What it does | Strengths / weaknesses |
|---|---|---|
| **Nonlinear least squares** (primary) | Fits `T_i, T_f, tau, t0` directly to the temperatures. `t0` is limited to the sample interval where the step occurs. 95 % CI = `tau ± t(0.975, n-p) * SE`, with `SE` from `s^2 (J^T J)^-1`. | Uses every sample with the right noise model (constant σ on T). Its CI holds only if the model is right. |
| **Linearised ln-fit** | `ln Gamma = a - t/tau`, a straight-line fit. `T_i` comes from the pre-step baseline and `T_f` from the settled tail. Weighted least squares with `w = (T - T_f)^2`, because `Var[ln Gamma] ≈ σ²/(T - T_f)²`. Stops once `T` reaches the noise band around `T_f`. | The classic lab-manual method. Easy to inspect visually. Sensitive to the `T_f` estimate. |
| **63.2 % check** | Time after `t0` for the reading to cover `1 - e^-1` of the step, interpolated linearly. | A quick sanity check. Its resolution is limited to ±½ sample interval. |

### From τ to h: lumped capacitance (Incropera ch. 5, §5.1–5.2)

An energy balance on the junction gives `tau = rho c V / (h A_s)`, so

    h = rho * c * V / (A_s * tau) = rho * c * L_c / tau,      L_c = V / A_s

* bead (sphere, diameter D): `L_c = D/6`
* wire or sheathed probe (long cylinder, ends neglected): `L_c = D/4`

The model is self-consistent only when the junction is nearly isothermal:

    Bi = h * L_c / k  <  0.1

Because `h ∝ 1/tau`, the τ interval maps to `[h(tau_high), h(tau_low)]`.

### Diagnostics (the warnings)

The tool reports when the numbers should not be trusted:

* **UNDERSAMPLED**: fewer than 5 samples within 3τ of the step. Aim for `dt ≤ tau/5`.
* **METHODS DISAGREE**: the ln-fit and NLS τ differ by more than 25 %. The response is
  probably not a single exponential.
* **SYSTEMATIC RESIDUALS**: the lag-1 autocorrelation of the NLS residuals is above 0.5.
  The model misses structure in the data, so the CI is too narrow.
* **NOT SETTLED**: the reading is still drifting at the end, so `T_f` and τ are biased.
* **t0 at a sample boundary**: the step time's uncertainty is not included in the CI.

## Install

Requires Python ≥ 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # numpy + scipy
uv sync --extra plot         # + matplotlib, for --plot
uv run --with pytest pytest -q
```

## Usage

```bash
# fit a log (logger .txt export, or a two-column time_s,temperature file)
uv run python -m thermocouple_tau fit LOGFILE [--diameter-mm D] [--shape sphere|cylinder]
                                     [--material NAME | --rho R --cp C --k K]
                                     [--confidence 0.95] [--fit-end SECONDS]
                                     [--json] [--plot fit.png]

# convert a known tau to h and Bi
uv run python -m thermocouple_tau lumped --tau 1 --diameter-mm 0.706 --material incropera-ex5.1

# list property presets
uv run python -m thermocouple_tau materials
```

From Python:

```python
from thermocouple_tau import load_log, analyse, lumped_analysis, MATERIALS

log = load_log("examples/TemperatureLog[3_52_03_PM][10_8_2026] - Atmosphere to Ice Water.txt")
a = analyse(log.time_s, log.temperature)
print(a.tau, a.nls.tau_ci, a.warnings)
r = lumped_analysis(a.tau, MATERIALS["type-k-approx"], "sphere", 1.5e-3, *a.nls.tau_ci)
print(r.h, r.biot, r.lumped_valid)
```

## Example run: Lab 2, Atmosphere to Ice Water

The bead diameter (1.5 mm) is an **assumed** value for illustration. Measure the probe
before quoting h.

```text
$ uv run python -m thermocouple_tau fit "examples/TemperatureLog[3_52_03_PM][10_8_2026] - Atmosphere to Ice Water.txt" --diameter-mm 1.5 --shape sphere --material type-k-approx
Thermocouple time-constant analysis: examples/TemperatureLog[3_52_03_PM][10_8_2026] - Atmosphere to Ice Water.txt
  samples: 82 over 82 s (median spacing 1 s), logger start 2026-10-08 15:52:03
  step: cooling, between t = 47 s and 48 s; reading noise sigma ~ 0.051 °F

Nonlinear least squares (primary), 95% CI:
  tau = 0.528 s  [0.439, 0.617] s   (SE 0.044 s, 41 dof)
  Ti  = 66.73 °F   Tf = 30.65 °F   t0 = 47.39 s
  rms residual 0.261 °F, lag-1 residual autocorrelation 0.61

Cross-checks:
  ln-linear fit:         tau =     1.1 s   [0.626, 4.48] s   (samples 47..51, Gamma 0.317..0.024)
  63.2% rise:            tau =   0.565 s   [0.0647, 1.06] s   (interval is +/- half the sample spacing (timing resolution), not statistical)

Lumped capacitance (sphere, D = 1.5 mm, material type-k-approx: rho=8700 kg/m3, c=450 J/kg-K, k=25 W/m-K):
  Lc = V/A = 0.25 mm
  h  = rho c Lc / tau = 1853 W/m2-K   [1.59e+03, 2.23e+03] (from tau CI only)
  Bi = h Lc / k = 0.0185   (OK, lumped model valid; limit 0.1)

Warnings:
  ! UNDERSAMPLED: only 1 sample(s) within 3*tau of the step (sample spacing 1 s, tau 0.528 s). tau is poorly resolved; log faster (aim for dt <= tau/5).
  ! METHODS DISAGREE: ln-linear tau differs from NLS tau by 108%. The response is probably not a single first-order exponential.
  ! SYSTEMATIC RESIDUALS: lag-1 autocorrelation 0.61. The model misses structure in the data, so the confidence interval is too narrow.
```

**Reading this result.** The probe covers 96 % of a 36 °F step within about 1.6 s of the step.
At the logger's 1 Hz rate, only one sample (42.0 °F) lands on the fast part of the
transient. The NLS and 63.2 % estimates agree: τ is about 0.5–0.6 s. The tool still says
plainly that a 1 Hz log cannot resolve this, and that the true τ could easily be outside
[0.44, 0.62] s. After the fast drop there is a slow 1.5 °F creep from 32 °F to 30.5 °F.
That is a second time scale, probably conduction along the probe stem or the bath settling,
and it pulls the ln-fit up to about 1.1 s. Also note that the settled reading (30.5 °F) is
1.5 °F below the ice point. That offset is inside the standard Type K tolerance (±2.2 °C)
but is worth recording.

The **Atmosphere to Body** run (`examples/…Atmosphere to Body.txt`) is even less
first-order. It jumps 11 °F in the first second, then creeps another 14 °F over about 45 s
as skin contact and body heat take over. The tool returns NLS τ = 2.69 s, ln-fit
6.21 s and 63.2 % rise 1.96 s, and flags both METHODS DISAGREE and SYSTEMATIC
RESIDUALS (lag-1 autocorrelation 0.82). That is the correct verdict: the body test
measures contact conduction into tissue, not a convective step.

The textbook check (Incropera Example 5.1: a 0.706 mm bead with ρ = 8500, c = 400,
k = 20, and τ = 1 s should give h = 400 W/m²·K and Bi = 2.35×10⁻³):

```text
$ uv run python -m thermocouple_tau lumped --tau 1 --diameter-mm 0.706 --material incropera-ex5.1
Lc = 0.1177 mm  h = 400.1 W/m2-K  Bi = 0.00235  lumped model valid
```

## Tests

`uv run --with pytest pytest -q` runs:

* **Textbook worked example**: Incropera Example 5.1. Junction diameter 0.706 mm,
  Bi = 2.35×10⁻³ and time to reach 199 °C = 5.2 s, each checked against the published
  answer. Also the Figliola & Beasley table of % response after 1–5 τ.
* Exact recovery on noise-free synthetic data, for heating and cooling steps.
* **CI coverage**: over 200 noisy synthetic records, the 95 % interval must contain the true τ
  90–99 % of the time.
* The diagnostics fire on undersampled, two-time-constant and unsettled records.
* Parser tests on the real logs: missing-second gaps, CRLF line endings, midnight rollover,
  malformed rows reported with their line numbers.
* CLI end-to-end, including `python -m thermocouple_tau` and JSON output.
  The plot test is skipped unless matplotlib is installed.

## Limitations

* **Single first-order model only.** Probes with a sheath, a stem or contact resistance
  are often two-time-constant. The tool detects this but does not fit it.
* **The CI is the linearised (asymptotic) interval.** It assumes independent Gaussian
  residuals. When SYSTEMATIC RESIDUALS fires, treat it as a lower bound on the true
  uncertainty. It also excludes timestamp quantisation (the logger only records whole
  seconds, so each time is uncertain by ±0.5 s).
* **An ideal step is assumed.** The time taken to plunge the probe is folded into τ. For
  τ below about 1 s this can be a large part of the result.
* **The ln-fit CI ignores the uncertainty in `T_f`.**
* **h covers only τ's uncertainty**, not the properties or the diameter. The `type-k-approx`
  properties are rough. Use measured or vendor values for anything you report.
* **h is an average** over the junction surface and over the transient. Bi is evaluated at
  the central h.
* Step detection assumes **one dominant step** per file. Crop multi-step logs first.

## Your turn

Four challenges, ordered from easiest to hardest, for extending this yourself.

1. **(Warm-up) Ice-point offset check.** Add `--expected-final 32` (in the log's units). It
   should report the sensor offset `Tf - expected` with a CI and flag it if it exceeds the
   Type K standard tolerance (±2.2 °C or ±0.75 %, whichever is larger). Test it on the
   ice-water log, which should show an offset of about -1.4 °F.
2. **(Core) Propagate property and diameter uncertainty into h.** Accept `--diameter-mm 1.5
   --u-diameter-mm 0.1` and relative uncertainties on ρ and c. Combine them with the τ
   interval using root-sum-square (Figliola & Beasley ch. 5, uncertainty analysis), and
   check your answer against a Monte Carlo simulation.
3. **(Stretch) Two-time-constant model.** Fit
   `T = T_f + (T_i - T_f) [a e^{-(t-t0)/tau1} + (1-a) e^{-(t-t0)/tau2}]`. Use an F-test or
   AIC to decide whether the extra parameters are justified, and apply it to the Body log.
   Does the systematic-residual warning go away? What physical process do τ₁ and τ₂
   represent?
4. **(Research) Predict h from correlations and close the loop.** For the ice-water plunge,
   estimate h from a sphere convection correlation (Churchill free convection, or Whitaker
   forced convection with an estimated plunge speed, both in Incropera ch. 7 and 9). Turn it
   into a predicted τ, then design a re-run of the lab (sampling rate, probe, procedure) that
   would test the prediction at the 10 % level. The UNDERSAMPLED warning gives you a
   starting point for the sampling rate.

## References

* R. S. Figliola & D. E. Beasley, *Theory and Design for Mechanical Measurements*, ch. 3
  (first-order systems, step response, error fraction, time constant).
* T. L. Bergman, A. S. Lavine, F. P. Incropera & D. P. DeWitt, *Fundamentals of Heat and
  Mass Transfer*, ch. 5 §5.1–5.2 (lumped capacitance, Biot number), Example 5.1, Table A.1.

## License

MIT © Robert Arowojolu. See [LICENSE](LICENSE).
