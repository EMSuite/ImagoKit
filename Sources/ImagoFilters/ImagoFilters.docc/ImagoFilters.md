# ``ImagoFilters``

Filters for high-resolution TEM images, and the image filters, FFT filter, adaptive histogram equalisation, thresholds, peak
finding, denoising and strain mapping around them.

``HRTEMFilter`` implements the average background subtraction filter (ABSF) and the Wiener filter of R. Kilaas, J. Microsc.
190 (1998) 45–51, in the steps D. R. G. Mitchell's DigitalMicrograph script describes: an iterative estimate of the amorphous
background from the rotational average of the spectrum, two masks built from it, a Butterworth low-pass, and the masked
inverse transforms. The result carries every stage. The outputs have never been compared with DigitalMicrograph; the
kit's tests hold them to a float64 NumPy/SciPy reading of the same steps.

## Topics

### The HRTEM filters

- ``HRTEMFilter``
- ``HRTEMFilterError``

### Smoothing, band-pass filters and windows

SciPy's `gaussian_filter` and `uniform_filter`, scikit-image's `butterworth` and `difference_of_gaussians`, SciPy's
`get_window`.

- ``SeparableFilters``
- ``BoundaryMode``
- ``FilterError``
- ``BandpassFilters``
- ``WindowFunction``
- ``WindowType``

### FFT filter and adaptive histogram equalisation

kikuchipy 0.13.1's `EBSD.fft_filter` (a transfer function in the frequency domain, or a kernel correlated through the
padded FFT after Barnes et al. 2016), and scikit-image 0.26.0's `exposure.equalize_adapthist` (CLAHE, Zuiderveld 1994) with
kikuchipy's `EBSD.adaptive_histogram_equalization` around it, for one 8-bit or 16-bit image, in Float64.

- ``FFTFilter``
- ``FFTFilterError``
- ``AdaptiveHistogramEqualization``
- ``AdaptiveHistogramEqualizationError``

### Thresholding

scikit-image's global thresholds (Otsu, Li, Yen, triangle, mean, ISODATA), the local threshold and hysteresis.

- ``Thresholding``
- ``ThresholdPixels``
- ``ThresholdError``

### Peaks

scikit-image's `peak_local_max`, and the symmetry of a spectrum's peaks.

- ``PeakLocalMax``
- ``PeakCoordinate``
- ``PeakBorder``
- ``SpectrumSymmetry``

### Denoising

scikit-image's total-variation (Chambolle, Bregman) and non-local-means denoisers for 2D images, single-channel or
channel-last multichannel, float or integer.

- ``Denoise``
- ``DenoiseError``

### Strain

Geometric phase analysis (Hytch, Snoeck and Kilaas 1998) from two reflections. Checked on planted lattices
and on a simulated image whose atoms are known, not on a recorded one.

- ``GeometricPhaseAnalysis``
- ``GeometricPhaseAnalysisError``
