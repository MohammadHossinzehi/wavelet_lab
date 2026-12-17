# wavelet_lab

Discrete wavelet transforms built from first principles in NumPy. Nothing in here is a lookup table: the Daubechies and symlet filters are derived by spectral factorisation of the Daubechies polynomial, the CDF 9/7 pair is derived by splitting the roots of that same polynomial, and everything downstream (Mallat's pyramid, lifting, the stationary transform, wavelet packets, shrinkage denoising) is written against those derived filters. PyWavelets is used only as an optional test oracle.

## Why this exists

Wavelets sit underneath JPEG 2000, seismic and ECG processing, and a good chunk of modern denoising, yet most people only ever call `pywt.wavedec` and treat the filter coefficients as magic numbers. This project answers the questions a library hides:

* Where do the db4 coefficients actually come from, and why are there exactly 2N of them?
* What does "symmetric mode" do at the boundary, and why does it return more than N/2 coefficients per band?
* Why can JPEG 2000 compress losslessly with a wavelet when wavelets are real valued?
* Why does SureShrink pick a different threshold on every level, and how do you minimise SURE without trying every threshold?
* How can a search over hundreds of thousands of packet bases run in linear time?

Each answer is a small, tested module.

## What is in the box

| Module | What it does |
| --- | --- |
| `filters.py` | Daubechies dbN (N = 1..20) by spectral factorisation of P_N(y) = sum binom(N+k−1, k) y^k, with Newton polished roots. Symlets symN by exhaustive search over all root choices for the most linear phase. QMF highpass construction. |
| `transform.py` | Mallat DWT and inverse with `periodization` and half sample `symmetric` boundary modes, multilevel `wavedec`/`waverec`, separable 2D `dwt2`/`wavedec2`. Coefficient for coefficient identical to PyWavelets. |
| `lifting.py` | Reversible integer CDF 5/3 (the JPEG 2000 lossless transform) and CDF 9/7 in four lifting steps plus scaling, whole sample symmetric boundaries, any length. `cdf97_filters()` derives the 9/7 pair independently from the roots of P_4. |
| `swt.py` | Stationary (undecimated, a trous) transform as a Parseval tight frame, inverse by adjoint, exactly shift equivariant. |
| `packets.py` | Full wavelet packet tree, four additive cost functions, Coifman Wickerhauser best basis by bottom up dynamic programming, reconstruction from any admissible basis, and a brute force basis enumerator used as the test oracle. |
| `denoise.py` | Soft/hard shrinkage with MAD noise estimation: VisuShrink, hybrid SureShrink (O(n log n) exact SURE minimiser) and BayesShrink, optionally translation invariant via the SWT. |
| `signals.py` | The four Donoho Johnstone benchmark signals: blocks, bumps, heavisine, doppler. |

## Running it

Only NumPy is required. Python 3.9 or newer.

```bash
pip install -e ".[test]"        # or just: pip install numpy pytest
python -m pytest                # 341 tests, about a second

python -m wavelet_lab filters db4
python -m wavelet_lab denoise --signal doppler --method sure --ti
python -m wavelet_lab bench --trials 5
python -m wavelet_lab basis --signal doppler --depth 5
python -m wavelet_lab lossless --signal heavisine
```

Or use it as a library:

```python
import wavelet_lab as wl
from wavelet_lab.denoise import denoise
from wavelet_lab.signals import make

coeffs = wl.wavedec(x, "sym8", mode="symmetric", level=5)
x_back = wl.waverec(coeffs, "sym8", mode="symmetric")

clean, noisy = make("doppler", n=2048, snr=7)
estimate = denoise(noisy, "sym8", method="sure", translation_invariant=True)
```

## Results

`python -m wavelet_lab bench --trials 5` (n = 2048, signal SNR 7, unit noise, sym8, soft thresholding; output SNR in dB, higher is better):

```
signal      noisy      visu   visu+TI      sure   sure+TI     bayes  bayes+TI
blocks      19.11     18.71     19.83     23.67     24.43     24.92     25.46
bumps       17.62     16.49     18.15     23.14     24.32     22.28     22.86
heavisine   17.24     26.32     27.03     29.04     29.44     29.55     30.08
doppler     17.03     21.47     22.66     25.45     27.48     24.95     25.54
```

These line up with the literature: VisuShrink is the safe, over smoothing baseline (it actually loses SNR on blocks and bumps, whose sharp features it erases), adaptive per level thresholds gain 5 to 8 dB, and translation invariance adds another 0.5 to 2 dB by removing the pseudo Gibbs ringing that comes from the arbitrary alignment of the decimated grid.

Packets on the doppler chirp (`basis --depth 5`, Shannon cost): the best basis costs 3.2566, below the plain DWT basis (3.2864) and below every uniform level, and the signal reconstructs from it to 2e−15.

Lossless coding (`lossless`): five levels of integer CDF 5/3 take quantised heavisine from 5.92 to 1.10 bits per sample of first order entropy while reconstructing bit for bit.

## Design notes

**Deriving Daubechies filters.** An orthonormal lowpass with N vanishing moments must satisfy |H(w)|^2 = 2 cos^(2N)(w/2) P_N(sin^2(w/2)). Each root y of P_N corresponds to a reciprocal pair of z plane zeros through y = (2 − z − 1/z)/4. Keeping the zero inside the unit circle every time gives the minimum phase dbN filter. np.roots loses digits on the higher order polynomials, so every y root gets a few Newton steps on P_N before the z roots are formed. Result: db1 to db20 agree with the published tables to better than 1e−12.

**Symlets.** Choosing the other root of some pairs gives filters with the same magnitude response but different phase. All 2^k choices (k = number of real roots plus conjugate pairs) are scored by the RMS deviation of the unwrapped phase from its best straight line; mirror choices are skipped since they are time reversals. For N in {2, 3, 4, 5, 6, 8, 9, 11} this lands on exactly the published symlet. For the other orders the book used a slightly different asymmetry criterion and picked a different factorisation; the tests still verify those filters are orthonormal, have N vanishing moments and are no less linear than dbN. I left this as a documented difference rather than tuning the criterion to match a table.

**Boundary handling.** Periodization makes the DWT an orthogonal matrix (Parseval holds exactly, tested), which is what wavelet packets and shrinkage theory want. Symmetric extension costs a few extra coefficients but avoids wrap around artefacts. The indexing offsets were pinned down once against PyWavelets and are now enforced by tests on odd and even lengths, short signals and every supported filter length.

**Lifting.** The 9/7 lifting constants are the published Daubechies Sweldens values, but they are not trusted blindly: a test feeds unit impulses through the lifting code and checks that the resulting analysis rows equal, to 1e−12, the filters obtained independently by giving the complex root pair of P_4 to the 9 tap filter and the real root to the 7 tap one. The 5/3 transform uses floor divisions by shifts so integers map to integers and the inverse undoes every rounding exactly.

**SURE in O(n log n).** For soft thresholding SURE(t) = n − 2 #{|x_i| <= t} + sum min(x_i^2, t^2). Its minimum is attained at one of the |x_i|, and after sorting, all n candidate risks come from a single cumulative sum. A brute force O(n^2) implementation is kept in the module purely as the oracle the fast version is checked against, and a Monte Carlo test confirms SURE really is unbiased for the true risk.

**Best basis.** With an additive cost the optimal subtree decomposes: a node is kept if its own cost is no worse than the best cost of its two children. Tests compare the DP answer against all 677 admissible bases at depth 4 for four cost functions and three signals, and check that every one of the 26 bases at depth 3 reconstructs exactly and preserves energy.

## Testing

`python -m pytest` runs 341 tests. They fall into three groups:

* **Mathematical properties**: double shift orthonormality, vanishing moments, minimum phase, Parseval, tight frame energy, shift equivariance, polynomial annihilation, bit exact lossless round trips for every length from 2 to 49.
* **Oracles**: brute force SURE minimisation, exhaustive best basis enumeration, closed form db2 coefficients, independent spectral derivation of CDF 9/7.
* **Cross checks against PyWavelets** for dbN, symN, dwt/idwt/wavedec in both modes, dwt2, swt and bior4.4. These skip cleanly when PyWavelets is not installed, so the core suite needs nothing but NumPy.

## References

* I. Daubechies, *Ten Lectures on Wavelets*, SIAM 1992.
* S. Mallat, *A Wavelet Tour of Signal Processing*, 3rd ed., 2009.
* I. Daubechies and W. Sweldens, Factoring wavelet transforms into lifting steps, J. Fourier Anal. Appl. 1998.
* D. Donoho and I. Johnstone, Ideal spatial adaptation by wavelet shrinkage, Biometrika 1994; Adapting to unknown smoothness via wavelet shrinkage, JASA 1995.
* R. Coifman and M. V. Wickerhauser, Entropy based algorithms for best basis selection, IEEE Trans. Inf. Theory 1992.
* S. G. Chang, B. Yu and M. Vetterli, Adaptive wavelet thresholding for image denoising and compression, IEEE Trans. Image Proc. 2000.

## License

MIT
