# Parity with the references' documented API

The checklist that makes "complete" a measured claim: one row per function or option group of the Python counterparts
a micrograph user reaches for, walked from the sources on disk (the pinned environment's site-packages: NumPy 2.5.4, SciPy
1.18.1, scikit-image 0.26.0; run 2026-10-21). States: **present** (ported, pinned, tested), **partial** (a subset, named),
**missing**. Priority: **study** (on Paul's path: the TEM study and the two apps' open kit asks), **useful**, **not planned**
(with the reason). The tolerance column is the one the counterpart's own test file uses for that function; the
scikit-image 0.26.0 wheel ships no test files, so there its functions are held to `assert_allclose` dtype defaults.
Numerics are never held stricter than that; readers, I/O, indices and metadata are exact.

**Totals: 97 rows of the Python counterparts: 40 present, 12 partial, 45 missing.** By priority: 43 study, 34 useful, 20 not planned. (At 0.12.0: 93 rows, 36 present, 12 partial, 45 missing; at 0.7.0: 87 rows, 27 present, 11 partial, 49 missing; at 0.6.0: 77 rows, 17 present, 13 partial, 47 missing; at 0.5.0: 32 rows, 17 present, 8 partial, 7 missing.) The kit-only rows at the end are not counted.


## NumPy 2.5.4, `numpy.fft`

| Function or option group | State | Kit symbol | Counterpart tolerance (source) | Priority | Notes |
|---|---|---|---|---|---|
| `fft2`, `ifft2` on a real or complex 2D array, any shape | present | `FFTSurface.fft2/ifft2`, `FFT2D`, `FFT2DDouble` | numpy/fft/tests/test_pocketfft.py: atol 1e-6 (rtol 1e-7) | study | exact N-point DFT for every length, Float32 and Float64; 81 pinned shape/axes/norm cases; Float64 lengths of prime factors 2, 3, 5, 7 not served by vDSP run on a mixed-radix plan (43 pinned lengths and 5 shapes, worst scaled difference 4e-14), Bluestein for the rest |
| `axes=` and `norm=` (backward, forward, ortho) on `fft2`/`ifft2` | present (0.6.0) | `FFTAxes`, `FFTNorm` | numpy/fft/tests/test_pocketfft.py: atol 1e-6 (rtol 1e-7) | study | axes are axis 0, axis 1 or both |
| `s=` (resize before transforming) on `fft2`/`ifft2` | missing |  | numpy/fft/tests/test_pocketfft.py: atol 1e-6 (rtol 1e-7) | useful | zero-pad or crop by the caller today |
| `rfft2`, `irfft2` (with `s`, `norm`) | present (0.8.0 real-input path) | `FFTSurface.rfft2/irfft2` | numpy/fft/tests/test_pocketfft.py: atol 1e-6 (rtol 1e-7) | study | real-input path (two real rows per complex transform; 0.72 ms Float64 at 512x512, NumPy 0.65); 24 + 16 pinned shape/norm cases incl. `s` truncation and padding; worst scaled difference 9e-14 (Float64), 1.4e-5 (Float32; the test holds it to 1e-5 of the array maximum) |
| `fftshift`, `ifftshift` (2D, `axes`) | present (0.6.0) | `FFTSurface.fftshift/ifftshift` | numpy/fft/tests/test_helper.py: assert_array_almost_equal (decimal 6) | study | any element type; exact |
| `fftfreq` | present | `FFT2D.fftfreq`, `PowerSpectrum.frequencies` | exact (NumPy: test_helper.py decimal 6) | study |  |
| `rfftfreq` | missing |  | numpy/fft/tests/test_helper.py: assert_array_almost_equal (decimal 6) | useful | one line |
| `fft`, `ifft` on a complex 1D array | partial | `FFT1D`, `FFT1DDouble` | numpy/fft/tests/test_pocketfft.py: atol 1e-6 (rtol 1e-7) | useful | radix-2 positive lengths only, no `axis=`, `n=`, `norm=`; the Double 1D runs on `vDSP_DFT_zop` |
| `rfft`, `irfft` (1D real; `n=`, `norm=`) | present (0.8.0) | `FFT1D.rfft/irfft`, `FFT1DDouble.rfft/irfft` (plan and static forms) | numpy/fft/tests/test_pocketfft.py: atol 1e-6 (rtol 1e-7) | useful | power-of-two lengths only (the 1D plans'); `n=` is the plan length (static forms take `n:`); 94 pinned cases, worst scaled difference 1.9e-14 (Float64), 6.8e-6 (Float32) |
| `hfft`, `ihfft` (1D Hermitian) | missing |  | numpy/fft/tests/test_pocketfft.py: atol 1e-6 (rtol 1e-7) | useful | ACOM (DiffractoKit) needs a 1D FFT of any length |
| `fftn`, `ifftn`, `rfftn`, `irfftn` (n-dimensional) | missing |  | numpy/fft/tests/test_pocketfft.py: atol 1e-6 (rtol 1e-7) | not planned | images are 2D; 3D/4D transforms belong to the consumers that need them |

## NumPy 2.5.4, other

| Function or option group | State | Kit symbol | Counterpart tolerance (source) | Priority | Notes |
|---|---|---|---|---|---|
| `histogram(a, bins=int, range=...)` on a float32 array | present | `IntensityHistogram.histogram` | exact counts (numpy/lib/tests/test_histograms.py) | study | array/string `bins`, `weights`, `density`, float64 input absent |
| the same on a uint8, uint16 or int16 image widened to float32 | present | `IntensityHistogram.histogram(stored:)`, `compute(stored:)` | exact counts, as the float32 row; equal bin for bin to the float32 route on the widened pixels (ImagoKit#85) | study | counted on the stored values, no widened copy |
| `hanning(n)` | present | `SpotMeasurement.hanning` | numpy/lib/tests/test_function_base.py: assert_almost_equal (decimal 7) | study |  |

## SciPy 1.18.1, `scipy.ndimage` filters

| Function or option group | State | Kit symbol | Counterpart tolerance (source) | Priority | Notes |
|---|---|---|---|---|---|
| `gaussian_filter` order 0: `sigma` per axis, `truncate`, `mode` (reflect, constant, nearest, mirror, wrap), `cval` | present (0.6.0) | `SeparableFilters.gaussianFilter` | scipy/ndimage/tests/test_filters.py: assert_array_almost_equal (decimal 6) | study | Float32/Float64 (intermediate rounded to the input dtype as SciPy does); `grid-constant`/`grid-wrap` are the same as `constant`/`wrap` in a filter; 140 pinned cases |
| `gaussian_filter` derivative `order` 1 to 4, `radius=`, `axes=` | missing |  | scipy/ndimage/tests/test_filters.py: assert_array_almost_equal (decimal 6) | useful | gradients for GPA and edge work |
| `gaussian_filter1d`, `uniform_filter1d`, `correlate1d`, `convolve1d` | missing |  | scipy/ndimage/tests/test_filters.py: assert_array_almost_equal (decimal 6) | useful | the 2D separable passes exist privately |
| `uniform_filter` (`size` per axis, five modes, `cval`) | present (0.6.0) | `SeparableFilters.uniformFilter` | scipy/ndimage/tests/test_filters.py: assert_array_almost_equal (decimal 6) | study | origin 0 only; running sum; 120 pinned cases |
| `median_filter`, `percentile_filter`, `rank_filter` | partial | `HRTEMFilter` step A1 | scipy/ndimage/tests/test_filters.py: assert_array_almost_equal (decimal 6) | useful | only 3x3 nearest inside the HRTEM filter; no public general-size or footprint call |
| `maximum_filter`, `minimum_filter` (+1d) | partial | `PeakLocalMax` (private window maximum) | scipy/ndimage/tests/test_filters.py: assert_array_almost_equal (decimal 6) | useful | square window or a `PeakFootprint`, nearest mode, inside `peak_local_max` only |
| `correlate`, `convolve` (n-dimensional kernels) | missing |  | scipy/ndimage/tests/test_filters.py: assert_array_almost_equal (decimal 6) | useful |  |
| `sobel`, `prewitt`, `laplace`, `gaussian_laplace`, `gaussian_gradient_magnitude`, `generic_laplace`, `generic_gradient_magnitude` | missing |  | scipy/ndimage/tests/test_filters.py: assert_array_almost_equal (decimal 6) | useful |  |
| `generic_filter`, `generic_filter1d`, `vectorized_filter` | missing |  | scipy/ndimage/tests/test_filters.py: assert_array_almost_equal (decimal 6) | not planned | arbitrary Python callbacks have no Swift counterpart |
| `fourier_gaussian`, `fourier_uniform`, `fourier_ellipsoid` | missing |  | scipy/ndimage/tests/test_fourier.py: assert_array_almost_equal (decimal 6) | useful | Fourier-domain filters |
| `fourier_shift` | partial | `ImageShift.fourierShift`, `fourierShiftWithResidual` | scipy/ndimage/tests/test_fourier.py: decimal 6 | study | real(ifft2(fourier_shift(fft2(x), s))) of a real 2D image; `n=` and `axis=` (real-FFT input) absent |

## SciPy 1.18.1, `scipy.ndimage` interpolation

| Function or option group | State | Kit symbol | Counterpart tolerance (source) | Priority | Notes |
|---|---|---|---|---|---|
| `shift`, order 0 and 1, seven modes, `cval` | present | `ImageShift.shift` | scipy/ndimage/tests/test_interpolation.py: assert_array_almost_equal (decimal 6) | study | 2D, one real channel; `output=` absent |
| `shift`, order 2 to 5 (B-spline, `prefilter=True`) | present (0.6.0; `constant` and `wrap` since the next minor) | `ImageShift.shift` with `ShiftOrder.quadratic…quintic` | scipy/ndimage/tests/test_interpolation.py: assert_array_almost_equal (decimal 6) | study | modes `grid-constant`, `nearest`, `reflect`, `mirror`, `grid-wrap` (500 pinned cases, held to decimal 6 = 1.5e-6 in both precisions since 0.6.1); `constant` and `wrap` (240 more pins: prefiltered and tap-folded as `mirror`, `constant` gives cval outside [0, n − 1], `wrap` maps the coordinate with period n − 1; no half-pixel shift of a 2-pixel axis, an exact float32 tie); `prefilter=False` absent; `zoom`/`rotate` still refuse `wrap` at spline orders |
| `map_coordinates` | partial | `LineProfile` (orders 0 to 5, five modes, line samples), `HRTEMFilter.radialProfile` | scipy/ndimage/tests/test_interpolation.py: assert_array_almost_equal (decimal 6) | useful | no public general coordinate array call |
| `affine_transform`, `geometric_transform` | missing |  | scipy/ndimage/tests/test_interpolation.py: assert_array_almost_equal (decimal 6) | useful |  |
| `zoom` (2D, `grid_mode`, orders 0 to 5, `prefilter=True`) | present (0.8.0) | `ImageResampling.zoom` | scipy/ndimage/tests/test_interpolation.py: assert_array_almost_equal (decimal 6) | study | modes `constant`, `grid-constant`, `nearest`, `reflect`, `mirror`, `grid-wrap` (`wrap` at orders 0 and 1 only); float32 pins held to 1.5e-6; `output=`, `prefilter=False`, complex and N-D missing |
| `rotate` (2D, `reshape`, orders 0 to 5) | present (0.8.0) | `ImageResampling.rotate` | scipy/ndimage/tests/test_interpolation.py: assert_array_almost_equal (decimal 6) | study | as `zoom`; the cosine and sine are Cephes' `cosdg`/`sindg` and the coordinates use fused multiply-add as SciPy's build does (an order-0 sample on an exact half pixel depends on it); `axes=`, N-D missing; 476 zoom and rotate cases pinned |
| `spline_filter`, `spline_filter1d` | partial | `LineProfile.SplineField` (package) | scipy/ndimage/tests/test_interpolation.py: assert_array_almost_equal (decimal 6) | useful | used by `profile_line` and spline shifts, not public |

## SciPy 1.18.1, `scipy.ndimage` measurements and morphology

| Function or option group | State | Kit symbol | Counterpart tolerance (source) | Priority | Notes |
|---|---|---|---|---|---|
| `label` (structure 4/8-connectivity) | present | `Segmentation.label` | scipy/ndimage/tests/test_measurements.py: assert_array_almost_equal / exact labels | study | 2D only |
| `sum`, `mean`, `standard_deviation`, `minimum`, `maximum`, `minimum_position`, `maximum_position`, `center_of_mass`, `find_objects` over a `LabelImage` (all objects at once, any same-sized image) | present (0.7.0) | `ObjectStatistics` | scipy/ndimage/tests/test_measurements.py: assert_array_almost_equal (decimal 6); positions and slices exact | study | 2D, labels 1...count; one pinned 64x64 image, 4 labels; ties for a position take the first row-major pixel |
| `variance`, `median`, `extrema`, `histogram`, `labeled_comprehension`, `value_indices`, an arbitrary `index=` list | missing |  | scipy/ndimage/tests/test_measurements.py: assert_array_almost_equal (decimal 6) | useful | `variance` is the square of `standardDeviation` |
| `binary_erosion`, `binary_dilation`, `binary_opening`, `binary_closing`, `binary_fill_holes`, `generate_binary_structure` (2D structures of odd size, `iterations` incl. until-stable, `border_value`; any rank for the structure) | present (0.7.0) | `BinaryMorphology`, `StructuringElement` | scipy/ndimage/tests/test_morphology.py: exact (boolean) | study | 13 planted masks (needles, ring, holes, noise) x cross and square, pinned against SciPy 1.18.1; `mask=`, `output=`, `origin=` and even structures are not ported |
| `binary_propagation`, `binary_hit_or_miss`, `iterate_structure` | missing |  | scipy/ndimage/tests/test_morphology.py: exact (boolean) | useful | no consumer yet |
| `grey_erosion`, `grey_dilation`, `grey_opening`, `grey_closing`, `morphological_gradient`, `morphological_laplace`, `white_tophat`, `black_tophat` | missing |  | scipy/ndimage/tests/test_morphology.py: exact (boolean) / decimal 6 | not planned | no consumer yet (`white_tophat` is a background tool; revisit with `rolling_ball`) |
| `distance_transform_edt` (2D, `sampling`, `return_indices`) | present (0.8.0) | `DistanceTransform.euclidean`, `euclideanWithIndices` | scipy/ndimage/tests/test_morphology.py: decimal 6 (held to 1e-12: exact squared distances); indices exact | study | an image with no background pixel is refused (SciPy returns distances to a point outside the image); `return_indices` is SciPy's Voronoi feature transform with its tie rule and the fused multiply-adds of the macOS arm64 build, which decide exact ties under a non-dyadic `sampling` (33 cases, `tools/edt-indices`, many ties); `return_distances=False`, `distances=`/`indices=` out arrays and N-D missing |
| `distance_transform_cdt`, `_bf`, `watershed_ift` | missing |  | scipy/ndimage/tests/test_morphology.py: exact (boolean) / decimal 6 | not planned | no consumer yet |

## scikit-image 0.26.0, `filters`

| Function or option group | State | Kit symbol | Counterpart tolerance (source) | Priority | Notes |
|---|---|---|---|---|---|
| `butterworth` (`cutoff_frequency_ratio`, `high_pass`, `order`, `squared_butterworth`, `npad`) | present (0.6.0) | `BandpassFilters.butterworth` | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | study | 0.26.0's `npad` default is 0, not 64; `cutoffFrequencyRatio` 0 is refused (scikit-image answers NaN); `channel_axis` as `channels:` (channel-last, each channel alone; 16 more pins); 120 pinned cases; on the real-input transform (`irfftn(mask * rfftn(x))` as scikit-image), the mask built on the half spectrum |
| `difference_of_gaussians` (`low_sigma`, `high_sigma`, `mode`, `cval`, `truncate`) | present (0.6.0) | `BandpassFilters.differenceOfGaussians` | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | study | `channel_axis` as `channels:` (channel-last, each channel alone; 9 pins); high < low refused |
| `window` (2D shape) | partial (0.6.0; all families since the next minor) | `Window.window2D`, `Window.window1D` | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32); the 1D windows of the 14 later families at scipy/signal/tests/test_windows.py per family (rtol 4 sqrt(eps) by default; barthann rtol and atol 1e-15, exponential rtol 1e-14, cosine and general_gaussian atol 1e-12, lanczos atol 1e-9, chebwin atol 1e-8, dpss atol 1e-7), their 2D windows at the f64 default widened by that tolerance | study | every `get_window` family: boxcar, hann, hamming, blackman, blackmanharris, nuttall, flattop, bartlett, tukey, gaussian, kaiser, triang, parzen, bohman, barthann, cosine, exponential, taylor, lanczos, kaiser_bessel_derived, general_cosine, general_gaussian, general_hamming, dpss (`norm='approximate'`, one window), chebwin; the name aliases and `_periodic` suffixes, other `warp_kwargs`, n-D shapes absent |
| `gaussian` (`sigma`, `mode='nearest'`, `truncate`) | present (0.6.0) | `SeparableFilters.gaussianFilter(mode: .nearest)` | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | study | same code as `ndimage.gaussian_filter`; `preserve_range`, `channel_axis` absent |
| `median`, `unsharp_mask` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful |  |
| `sobel`, `prewitt`, `scharr`, `farid`, `roberts` and their `_h`/`_v`/diagonal variants, `laplace` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful | gradient kernels |
| `threshold_otsu`, `_li`, `_yen`, `_triangle`, `_mean`, `_isodata`, `_local` (gaussian and mean), `apply_hysteresis_threshold` | present (0.7.0) | `Thresholding` | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32); integer images exact | study | 10 planted grey images (Float64, Float32, uint8, uint16, int16); the histogram follows NumPy's uniform-bin `histogram` and Float32 counts, the Float32 image computes in Float32; `_local` generic and median methods not ported |
| `threshold_minimum`, `_multiotsu`, `_niblack`, `_sauvola`, `try_all_threshold` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful | no consumer yet |
| `frangi`, `meijering`, `sato`, `hessian`, `gabor`, `gabor_kernel`, `rank`, `rank_order`, `correlate_sparse` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | not planned | ridge, texture and rank filters: no consumer |
| `wiener`, `LPIFilter2D`, `filter_forward`, `filter_inverse` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | not planned | the HRTEM Wiener filter is `HRTEMFilter`; these are generic deconvolution |

## scikit-image 0.26.0, `feature`

| Function or option group | State | Kit symbol | Counterpart tolerance (source) | Priority | Notes |
|---|---|---|---|---|---|
| `peak_local_max` (`min_distance`, `threshold_abs`, `threshold_rel`, `exclude_border`, `num_peaks`, `footprint`, `labels`, `num_peaks_per_label`, `p_norm`) | present (0.6.0; footprint and labels since the next minor) | `PeakLocalMax.find` | exact indices (integer output) | study | n-D absent; 166 pinned cases plus 198 with `footprint=` and `labels=` (`PeakFootprint`, `labels:`, `numPeaksPerLabel:`) plus 7 with ±infinite pixels (0.6.1), coordinates exact; a NaN pixel is refused (`FilterError.parameter("NaN pixel")`): scikit-image answers by its NaN comparisons, which depend on the threshold, and no study input holds NaN. Registered deviation |
| `corner_peaks` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful | built on `peak_local_max` |
| `match_template` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful | atom columns by template |
| `blob_dog`, `blob_log`, `blob_doh` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful | atom-column finding |
| `canny`, `corner_harris`, `corner_shi_tomasi`, `corner_foerstner`, `corner_kitchen_rosenfeld`, `corner_moravec`, `corner_fast`, `corner_orientations`, `corner_subpix` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | not planned | natural-image detectors |
| `hessian_matrix`, `hessian_matrix_det`, `hessian_matrix_eigvals`, `structure_tensor`, `structure_tensor_eigenvalues`, `shape_index` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | not planned |  |
| `ORB`, `SIFT`, `BRIEF`, `CENSURE`, `daisy`, `hog`, `local_binary_pattern`, `haar_like_feature`, `multiblock_lbp`, `fisher_vector`, `learn_gmm`, `Cascade`, `match_descriptors`, `graycomatrix`, `graycoprops`, `multiscale_basic_features`, `draw_*`, `plot_matched_features` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | not planned | descriptors and texture: no consumer |

## scikit-image 0.26.0, `measure`

| Function or option group | State | Kit symbol | Counterpart tolerance (source) | Priority | Notes |
|---|---|---|---|---|---|
| `profile_line` (`order` 0 to 5, five modes, `linewidth`, `reduce_func`, `cval`) | present | `LineProfile` | decimal 6; measured 3.9e-15 f64, 4.7e-7 f32 of image maximum | study | multichannel as `sample(channels:)` and `unreduced(channels:)` (one Micrograph per channel; 360 pins at assert_allclose dtype defaults); width below 1 and degenerate segments throw |
| `label` | present | `Segmentation.label` | exact | study | n-D absent |
| `regionprops`: area, bbox, centroid, inertia tensor and eigenvalues, `axis_major_length`, `axis_minor_length`, `orientation` | present | `Segmentation.objectMoments` | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | study | 8 properties, 2D |
| `regionprops`: `perimeter` (4), `perimeter_crofton` (4 directions), `eccentricity`, `solidity`, `equivalent_diameter_area`, `extent`, `euler_number`, `area_filled`, `area_convex`, `feret_diameter_max` | present (0.7.0) | `Segmentation.regionProperties` | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32); integers exact | study | 13 planted masks, 8- and 4-connected, 251 objects against the 0.26.0 checkout; Feret is the maximum caliper over the convex hull's contour vertices (the needle length), `axis_major_length` stays 4√λ1; the orientation of an untilted blob may land on the other side of ±π/2 (same axis) |
| `regionprops`: `intensity_mean/min/max/std`, `centroid_weighted` | present (0.7.0) | `RegionIntensity` via `regionProperties(_:intensity:)` | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | study | one 64x64 image, 4 labels |
| `regionprops_table` (CSV through the tidy results format) | present (0.7.0) | `RegionProperties.tidyRows/tidyEntries` | exact text | study | `regionprops_table` names (`bbox-0`, `centroid-1`); lengths in the caller's unit |
| `regionprops`: the remaining ~12 properties (`moments_*`, `inertia_tensor` as arrays, `image`, `image_convex`, 3D forms, `pixel_area` scaling) | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | not planned | no consumer; 3D is not in the kit |
| `centroid`, `inertia_tensor`, `inertia_tensor_eigvals`, `moments`, `moments_central`, `moments_normalized`, `moments_coords`, `moments_coords_central` | partial | `Segmentation.objectMoments` | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful | per labelled object only; no free functions on an array |
| `block_reduce` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful | binning |
| `find_contours`, `approximate_polygon`, `subdivide_polygon`, `points_in_poly`, `grid_points_in_poly`, `perimeter`, `perimeter_crofton`, `euler_number`, `moments_hu` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | not planned | no consumer |
| `CircleModel`, `EllipseModel`, `LineModelND`, `ransac` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | not planned | DiffractoKit fits ellipses to rings |
| `shannon_entropy`, `blur_effect`, `pearson_corr_coeff`, `manders_*`, `intersection_coeff`, `marching_cubes`, `mesh_surface_area` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | not planned |  |

## scikit-image 0.26.0, `registration`

| Function or option group | State | Kit symbol | Counterpart tolerance (source) | Priority | Notes |
|---|---|---|---|---|---|
| `phase_cross_correlation` (real space, `upsample_factor`, `normalization`) | present | `PhaseCorrelation.register` | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | study | integer upsample 1 to 1024 |
| `phase_cross_correlation` with `reference_mask`, `moving_mask`, `overlap_ratio` | present (0.6.0) | `PhaseCorrelation.registerMasked`, `maskedCorrelation` | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | study | returns the shift only (scikit-image's error and phase difference are NaN there); 24 pinned cases; exact-tie maxima are not reproducible across FFT lengths |
| `phase_cross_correlation` `space='fourier'`, `disambiguate=True` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful |  |
| `optical_flow_ilk`, `optical_flow_tvl1` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | not planned |  |
| the shifted stack's sum and mean (`np.sum(stack, axis=0)`, `np.mean`) | present | `AlignedSum.sum` | exact: NumPy 2.5.4 sums a float32 (N, H, W) stack frame by frame in float32, and `.float32` does the same (ImagoKit#79, `aFloat32StackIsSummedInFloat32AsNumPyDoes`); `.float64` sums in Double | study | `DriftSeries`' registration reference (the mean frame) accumulates in Double and rounds once: within float32 rounding of NumPy's float32 mean, more accurate, and left as is |

## scikit-image 0.26.0, `restoration`

| Function or option group | State | Kit symbol | Counterpart tolerance (source) | Priority | Notes |
|---|---|---|---|---|---|
| `denoise_tv_chambolle` (2D, one channel, `weight`, `eps`, `max_num_iter`) | present (0.8.0) | `Denoise.totalVariationChambolle` | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful | 144 pins; bit-identical in both dtypes (NumPy pairwise sums replayed so the stop test sees the same energies); no `channel_axis`, no nD, no integer images |
| `denoise_tv_bregman` (2D, one channel, `weight`, `max_num_iter`, `eps`, `isotropic`) | present (0.8.0) | `Denoise.totalVariationBregman` | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful | 108 pins; 1e-14 relative (f64), 2.7e-6 (f32); an axis of length 1 is refused (the compiled kernel reads outside the array there); no `channel_axis`, no integer images |
| `denoise_nl_means` (2D, one channel, `patch_size`, `patch_distance`, `h`, `fast_mode`, `sigma`) | present (0.8.0) | `Denoise.nonLocalMeans` | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful | 284 pins; bit-identical in both modes and dtypes; the weight is the compiled kernel's Schraudolph exp approximation; `patch_size` 1 is refused; no `channel_axis`, no 3D/4D, no `preserve_range`, no integer images |
| `denoise_bilateral`, `denoise_wavelet`, `denoise_invariant`, `calibrate_denoiser`, `cycle_spin`, `estimate_sigma` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful |  |
| `richardson_lucy`, `wiener`, `unsupervised_wiener` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful | deconvolution |
| `rolling_ball`, `ball_kernel`, `ellipsoid_kernel` (2D, Float64 and Float32) | present (0.8.0) | `RollingBall.background`, `ballKernel`, `ellipsoidKernel` | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | study | `nansafe` as `nanSafe:` (21 more pins, `tools/rolling-ball-nansafe`; without it NaN input is refused), N-D missing; pinned on 8 cases incl. a kernel larger than the image; the `kernel=` path converts the kernel to the image type before its infinity test, as scikit-image does, so a finite value that overflows Float32 drops the cell instead of making the pixel -inf (#47, 3 cases, `tools/rolling-ball-kernel-overflow`) |
| `inpaint_biharmonic`, `unwrap_phase` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | not planned |  |

## scikit-image 0.26.0, `transform`, `exposure`, `segmentation`, `morphology`

| Function or option group | State | Kit symbol | Counterpart tolerance (source) | Priority | Notes |
|---|---|---|---|---|---|
| `transform.rotate`, `rescale`, `resize`, `warp`, `warp_coords` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | study | study row 3 (`ndimage.zoom` and `rotate` first) |
| `transform.warp_polar`, `downscale_local_mean`, `resize_local_mean` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful | polar unwrap of diffraction rings |
| `transform.AffineTransform`, `EuclideanTransform`, `SimilarityTransform`, `ProjectiveTransform`, `PolynomialTransform`, `PiecewiseAffineTransform`, `ThinPlateSplineTransform`, `estimate_transform`, `matrix_transform`, `swirl` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | not planned | no consumer |
| `transform.hough_*`, `radon`, `iradon`, `iradon_sart`, `frt2`, `ifrt2`, `pyramid_*`, `integral_image`, `integrate`, `order_angles_golden_ratio` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | not planned |  |
| `exposure.rescale_intensity`, `adjust_gamma`, `adjust_log`, `adjust_sigmoid`, `equalize_hist`, `cumulative_distribution`, `match_histograms`, `is_low_contrast` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful | `DisplayNormalization` covers display only |
| `exposure.equalize_adapthist` (`kernel_size`, `clip_limit`, `nbins`) of a uint8 or uint16 image (Zuiderveld 1994) | present (next minor) | `AdaptiveHistogramEqualization.equalizedUnit`, `equalize` | exact (uint8): the integer steps reproduced and the mappings interpolated in float32 in scikit-image's order, as it computes them | study | moved from Electron Microscopy Studio (ImagoKit#106); 2¹⁴-level quantisation rounded half to even, reflect padding, the clip-limit redistribution of `clip_histogram`; `kernel_size` defaults to kikuchipy's `(columns / 4, rows / 4)` as (rows, columns), not scikit-image's 1/8; float images, `channel_axis` and N-D absent; 3 settings on 10 patterns (kikuchipy bundles `m2/clahe-*`) |
| `exposure.histogram` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | not planned |  |
| `segmentation.clear_border` | present (0.7.0) | `BinaryMorphology.clearBorder` | exact (mask) | study | 8-connected objects, `buffer_size` 0 and 2; the `mask=` and label-image forms are not ported |
| `segmentation.watershed` (2D, markers, `mask`, `connectivity` 1 and 2, `compactness`, `watershed_line`) | partial (0.8.0) | `Segmentation.watershed` (`compactness:`, `watershedLine:`), `Segmentation.markers` | scikit-image 0.26.0 ships no tests in its wheel: labels exact | study | pinned on 23 cases (smooth, integer-tied, masked, distance-transform markers; 12 tie-heavy stress cases check the heap order); `compactness` and `watershed_line` held (#46, `tools/watershed-compact`, labels exact, tie-heavy cases; the compact value is fused as the arm64 build computes it); `markers=None`/int, `offset` and N-D missing |
| `segmentation.expand_labels`, `relabel_sequential`, `find_boundaries`, `flood`, `flood_fill` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | useful |  |
| `segmentation.slic`, `felzenszwalb`, `quickshift`, `random_walker`, `chan_vese`, `active_contour`, level sets, `join_segmentations`, `mark_boundaries`, `inverse_gaussian_gradient` | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | not planned |  |
| `morphology.remove_small_objects`, `remove_small_holes` (`max_size`, `connectivity` 1 and 2; a boolean mask) | present (0.7.0) | `BinaryMorphology.removeSmallObjects/removeSmallHoles` | exact (mask) | study | `max_size=N` removes area <= N (the pre-0.26 `min_size=M` is `N = M - 1`) |
| `morphology.binary_erosion`, `_dilation`, `_opening`, `_closing` (the deprecated 0.26 forms, default footprint, `mode`) | present (0.7.0) | `BinaryMorphology.skimageErosion` etc. | exact (mask) | study | `mode='ignore'` (a true border for erosion, false for dilation), `min`, `max`; the footprint sequences are not ported |
| `morphology.disk`, `square`, `skeletonize`, `thin`, `medial_axis`, `convex_hull_image`, and the rest | missing |  | scikit-image 0.26.0 ships no tests in its wheel: assert_allclose dtype defaults (rtol 1e-7 f64, 1e-5 f32) | not planned | revisit with the next consumer |

## kikuchipy 0.13.1, `EBSD` filters of one pattern

Moved from Electron Microscopy Studio with their tests (ImagoKit#106; its `docs/parity.md` rows "Pattern filters", tolerances
unchanged). References: the bundles `m2/fft-filter-*` and `m2/clahe-*` under `Tests/ImagoFiltersTests/Fixtures/kikuchipy/`
(kikuchipy 0.13.1, scikit-image 0.26.0, SciPy 1.18.1) on a 3 x 3 cut of nickel patterns and on pattern (0, 0) of
`nickel_ebsd_large`, each carrying its input patterns and kikuchipy's own transfer function and kernels; tests in
`ImagoKitParityTests/Filters/FFTFilterAndCLAHETests.swift`. kikuchipy's FFTs run in float32 and its rescaling in float32
numba fastmath, so the float64 port agrees within one grey level where an upstream value lands on the other side of an
integer, and exactly where upstream's arithmetic is reproduced (CLAHE). The filters work on any image; nothing in them is
specific to a diffraction pattern. kikuchipy's own test files were not walked for these rows: the tolerances are the
measured bounds the app set (D-SEM-18's one-grey-level rule).

| Function or option group | State | Kit symbol | Counterpart tolerance (source) | Priority | Notes |
|---|---|---|---|---|---|
| `EBSD.fft_filter(function_domain="frequency", shift=)`, `pattern._pattern.fft_filter` | present (next minor) | `FFTFilter.frequencyFiltered`, `FFTFilter.rescaledValues` / `filter` with `.frequency` | values before the cast: the bundle's rtol 1e-5, atol 1e-3 grey levels (measured 7.4e-6 relative); uint8 within one grey level on at most 1 % of the pixels (measured 0.005 % of all 4125 nickel patterns with the guide's lowpass x highpass filter; nickel pattern (0, 0) on at most 0.2 %) | study | full complex FFT on `FFT2DDouble`, plans shared through `FFTSurface`'s plan cache; with `shift` the transfer function's centre (`shape // 2`) multiplies the zero frequency; rescaled from the image's own range to 0 ... `P.max` and truncated; uint8 and uint16, or a `Micrograph` of their stored values; float output types absent |
| `EBSD.fft_filter(function_domain="spatial")`, `filters.fft_barnes._fft_filter` (Barnes et al. 2016) | present (next minor) | `FFTFilter.spatialFiltered`, `FFTFilter.rescaledValues` / `filter` with `.spatial` | as the frequency row (measured 0.004 % of all patterns with the 5 x 5 Gaussian, at most 0.22 % of a pattern with the 3 x 4 asymmetric kernel) | study | correlation under nearest-edge reads; padded to image + kernel − 1 per axis, not SciPy's `next_fast_len` (the crop never reads the extra zeros); the asymmetric kernel pins the flip and the even-size offsets; kikuchipy's `Window` constructors (lowpass, highpass, Gaussian, ...) stay in the app: the caller passes the array |
| `EBSD.adaptive_histogram_equalization(kernel_size, clip_limit, nbins)` | present (next minor) | `AdaptiveHistogramEqualization.equalize` | exact (uint8) | study | scikit-image's `equalize_adapthist` (row above) then `rescale_intensity` to the type, truncated; default kernel `defaultKernel` |

## Not from a Python package

| Quantity | State | Truth |
|---|---|---|
| distance and angle between marks (anisotropic scales, Kahan cross product) | done (0.2.0) | `ImageMeasurement`: planted angles, closed forms and 100 NumPy float64 triples |
| display normalisation, log contrast, thumbnails, colour mapping | done (0.2.0) | `DisplayNormalization`, `Thumbnail`, `DisplayMapping`: Float32 asserted exact today against a NumPy reading of the definition (within the written tolerance); the log to the last Float32 bit |
| scale-bar numbers (1-2-5 length, unit ladder, text, drawn length) | done (0.2.0) | `ScaleBarMath`: exact on 250 random and 108 usual calibrations, plus the ladder grid across mantissa boundaries |
| square-region, bin and decade geometry, shown units and aspect | done (0.2.0) | `FFTRegion`, `SpectrumBin`, `RadialChartScale`, `FFTUnits`, `SpectrumShape`: exact against a transcribed definition on random cases |
| log-power spectrum display and its default window | done (0.2.0) | `SpectrumDisplay`: values to the last Float32 bit, window within a 2048th of the range of the (⌈n/2⌉)-th smallest value |
| the four display colour tables (viridis, inferno, gray, rdbu) | done (unreleased) | `Colormap`, `DisplayMapping.sampleRGB`: anchor tables, not matplotlib's maps (matplotlib is not in the pinned environment); bytes exact against a NumPy reading and an application's table bytes |
| radial-chart samples (drawable bins, nearest bin, decade marks) and the spot-mask defaults | done (unreleased) | `RadialChartScale.samples`, `nearest`, `powerAxisMarks`, `FFTMask`: bit for bit against a NumPy reading |
| CSV text: `%.17g` numbers, header values, cells, the radial-profile, spots and tidy results files | done (unreleased) | `CSVText`, `RadialProfileCSV`, `SpotsCSV`, `TidyResultsCSV`: byte for byte against an application's own writers on 46 seeded cases |
| Line-profile CSV text (`# key: value` header, `%.17g` rows) | done (0.5.0) | `ProfileCSV`: the lines and order of macTEM's former writer, byte for byte |
| areal number density with the Miles–Lantuéjoul edge weight, length and width summaries, `N_V = N_A / t` with σ propagated (`validation: "none"`) | done (0.7.0) | `ObjectStatistics.arealDensity`, `edgeWeight`, `numberDensity`: the closed forms of mac4DSTEM's former `PrecipitateStatistics.density` (same arithmetic order), and planted truth: the edge-corrected count of a box averages to exactly 1 over every placement; no calibration, no density; the weight W·H / ((W − bw − 1)(H − bh − 1)), bw the box width with `maxCol` exclusive, counts the placements that clear the border, which is what the edge rule keeps (W − bw + 1 would count placements that touch it and are excluded; `theEdgeCorrectedCountAveragesToOne`, ImagoKit#79) |
| particle size summary (total, counted, edge, small, median and mean length, mean width) | done (0.7.0) | `ObjectStatistics.sizeSummary`: macTEM's former `ParticleCompute.summary` rules |
| window applied to an image; the strict threshold mask and the fraction level | done (0.7.0) | `WindowFunction.apply`, `Thresholding.mask/level`: held to the closed forms written out in the tests (the product, the strict compare, low + fraction x range) |
| `peak_local_max` on a centrosymmetric spectrum: centre exclusion and one of each mirror pair | done (0.7.0) | `PeakLocalMax.find(symmetry:)` with `SpectrumSymmetry`: a kit extension (not a scikit-image option), equal to macTEM's former `FFTSpotFinder` pruning on 25 random spectra |
| axis as offset, scale, unit (RosettaSciIO convention) | done (0.2.0) | `value(at: 0) == offset`; round trip with `origin` |
| Å per pixel, Å⁻¹ per pixel (Å⁻¹, nm⁻¹, mrad), canonical unit spellings | done (0.2.0) | closed forms (1 nm = 10 Å, mrad = 1/(1000 λ) Å⁻¹); every spelling pinned to the transcribed consumer table |
| radial profile against physical \|q\| | done | a planted ring at known \|q\| |
| spot spacing d = 1/\|q\| and the angle between two spots | done | planted lattices, closed forms |
| masked inverse FFT (Bragg filter) | done | NumPy's `ifft2(ifftshift(fftshift(fft2(x)) · M))` and a planted two-lattice image |
| HRTEM ABSF and Wiener filters (Kilaas 1998, Mitchell's script) | done | a float64 NumPy/SciPy reading of the same steps; never compared with DigitalMicrograph |
| GPA strain (Hÿtch, Snoeck and Kilaas 1998) | done (0.8.0), checked on planted fields and on a simulated image with known atoms | `GeometricPhaseAnalysis` (see the GPA rows below) |
| objects of a micrograph above its noise: side, smoothing, limit and outline from the picture itself (noise limit: Worsley et al. 1992, J. Cereb. Blood Flow Metab. 12, 900; its t field, Worsley 1994, Adv. Appl. Probab. 26, 13; skewness by Cornish and Fisher 1938, Rev. Inst. Int. Stat. 5, 307) | done (unreleased) | `ObjectDetection.find`: a second writing on SciPy (`tools/noise-limits/reference.py`): choices exact, levels to float32 rtol 1e-5, masks to 2 of 25,600 pixels. How well it finds real particles: "Noise limits on public pictures" below |
| touching objects separated at a neck: distance-map watershed, basins joined again unless the neck is under 0.9 of the smaller half-width and 1.5 pixels narrower | done (unreleased) | `ObjectDetection.separate`: the same second writing, counts and areas exact; planted rectangles and needles stay whole, needles with an outline rough by 0.6 pixels in 113 of 120 |
| spots of a power spectrum above its noise (exponential law of a noise bin's power, Welch 1967, IEEE Trans. Audio Electroacoust. 15, 70; F law of a ratio of two means) | done (unreleased) | `SpectrumSpots.find`: the same second writing, places exact, numbers to rtol 1e-7; the F law to `scipy.stats.f.sf` |
| atom columns (Atomap, GPL-3.0) | present (next minor) | `ImagoColumns`, see the Atomap section |


## Atomap 0.4.2 (`ImagoColumns`)

Method: M. Nord, P. E. Vullum, I. MacLaren, T. Tybell and R. Holmestad, Adv. Struct. Chem. Imaging 3 (2017) 9. The reference is run
as its introduction tutorial runs it. Rows are not in the totals at the top, which count NumPy, SciPy, scikit-image and kikuchipy.

| Function or option group | State | Kit symbol | Counterpart tolerance (source) | Priority | Notes |
|---|---|---|---|---|---|
| `get_atom_positions` (`separation`, `threshold_rel`, `subtract_background`), `get_feature_separation` | present (next minor) | `ColumnFinder.find`, `subtractingBackground` | exact pixels and order | study | same columns in the same order on four public and two made-up images, at every separation from 2 to 30; with `subtract_background` too, but for one column of 335 on one image, a pixel aside, where 32-bit pixels tie; `pca`, `normalize_intensity` absent (see below) |
| a separation chosen by rule from `get_feature_separation`'s counts (no counterpart: Atomap's user reads the plot) | present (next minor), checked on planted lattices and against the tutorials' choices | `ColumnFinder.readSeparation`, `find(in:by:)` | the same columns as the tutorials' separation | study | see below |
| `Sublattice.find_nearest_neighbors` | present (next minor) | `ColumnNeighbours` | exact | study | |
| `refine_atom_positions_using_center_of_mass` | present (next minor) | `ColumnRefinement.centreOfMass` | test_fitting_accuracy.py: 1e-4 pixel; held to 1e-9 | study | measured 1.1e-13 pixel |
| `refine_atom_positions_using_2d_gaussian`, `fit_atom_positions_gaussian`, `Dumbbell_Lattice.refine_position_gaussian` | present (next minor) | `ColumnRefinement.gaussian` | position 1e-4 pixel, width 1e-3 relative (test_fitting_accuracy.py's tolerances; its 1e-7 pixel is for noise-free 64-bit images) | study | measured on the whole public images: median 4e-8, largest 3.9e-5 pixel (1007 columns), the same fits given up; places that hold only noise 1.7e-4 pixel |
| `get_model_image`, `remove_atoms_from_image_using_2d_gaussian` | present (next minor) | `ColumnModel` | the fit's | study | the tutorial's chain A, B, oxygen on the public bright-field image: median 1e-6, 6e-6 and 2e-5 pixel, largest 1.4e-5, 0.027 and 0.065 pixel; see the 32-bit note below |
| `construct_zone_axes`, `find_missing_atoms_from_zone_vector`, `get_atom_distance_list_from_zone_vector` | present (next minor) | `ColumnPlanes.directions`, `positionsBetween`, `columnDistances` | exact vectors and planes | study | `extend_outer_edges`, zone-axis names absent |
| `get_monolayer_distance_list_from_zone_vector` | present (next minor), registered deviation | `ColumnPlanes.planeDistances` | within Atomap's sampling, see below | study | exact distance; Atomap's is read off samples (see below) |
| `get_polarization_from_second_sublattice` | present (next minor) | `ColumnStrain.shifts` | 1e-9 pixel | study | the opposite sign: from the cell's middle to the column |
| strain and rotation from the positions (no counterpart in Atomap; peak pairs, Galindo et al., Ultramicroscopy 107 (2007) 1186) | present (next minor), checked on planted fields and on known atom places | `ColumnStrain.values` | a planted strained lattice: 1e-4; known atom places: see [Known strain](#known-strain) | study | GPA's conventions, Lagrangian |
| how well positions repeat; the mean of a value along each plane (no counterpart in Atomap) | present (next minor), checked on planted scatter only | `ColumnScatter.value`, `ColumnPlanes.means` | planted scatter: 8 % (sampling error of about 1700 values) | study | see below |
| `pca` denoising before finding, dumbbell pairing, Voronoi intensities, scan-distortion estimate, line profiles and maps | missing | | | useful | |

Known differences from Atomap:

- *The suggested separation.* The longest stretch of separations over which the number of columns stays within 3 % and the peaks left out are lower than the
  kept ones; without one the image is blurred by 1 to 4 pixels and tried again, then with a threshold halfway up the image's range. On the tutorials' film, its bright-field image and the
  made-up "fantasite" it finds the columns of the tutorials' own separation (1007, 1007, 1089). On the simulated Pt-Ni particle it gives 256 places where the tutorial's
  separation gives 414: the rest are ripples of the empty area around the particle, lower than a ten thousandth of the image's range, which `find(in:by:)` leaves out. On the SrTiO3 image and the film's cropped copy it finds both sublattices (1088 and 462) where the tutorials' larger
  separations find the stronger one (505 and 238). Planted square lattices at four angles, with columns 0.15 to 0.25 of the spacing wide, are found whole
  from 7 pixels between columns without noise, from 8 with noise of a tenth of a column's height and from 12 with noise of 0.4; closer or noisier ones give the right one or none, below 5 pixels
  at times a wrong one. Without columns Gaussian noise gives no suggestion, sparse counting noise does in up to one image of ten, a smooth texture (noise blurred by 5 pixels) in every second.
- *Scatter instead of the fit's error.* Atomap reports no uncertainty. On made-up images a fit's own standard error is right for noise independent from pixel to pixel (true
  error 0.8 to 1.0 of it) and 3 to 8 times too small for noise blurred over one or two pixels; the scatter about the neighbours' middle was
  within 5 % of the truth in both, also across a layer strained by 3 %. Jitter that moves whole rows of columns is seen only in part.
- *PCA.* The tutorial finds columns with `pca=True`, a randomised decomposition of the image. Without it Atomap and the kit find 1007 columns in the
  tutorial's image, with it Atomap finds 1009: three more and one less, all within 15 pixels of the image's edge.
- *Distance to the next plane.* Atomap extends the next plane by 40 steps at both ends and takes the nearest of about 100 samples per column, so its
  distance is too long: mostly by less than a tenth of a pixel beside a long plane, by several pixels beside a plane of three columns, and by
  133 pixels in the worst case seen (143 for 10, a plane of three on another side of the image). For planes below
  four columns its far end is also computed from its already extended near end.
  That can make the kit's value the longer one, by up to 0.13 pixel. So can a plane at 45 degrees, whose extension the two may fit over different
  axes: by up to 0.005 pixel.
- *Order in a plane.* Atomap lists a few planes from end to start (3 of 488 along the two longest steps of one public image) or out of order (1 of 488),
  because it sorts a plane by the distance to a column that need not be its end. In the kit every plane runs along the step.
- *Broken planes.* Along a long step, to columns that are only sometimes among the 15 nearest, planes are interrupted and can share columns, in both (on the
  public SrTiO3 image the fifth and sixth direction hold about three quarters of the steps). The shortest directions are complete.
- *32-bit images.* Atomap keeps 1 / intensity and what is left after a subtraction in 64 bit, the kit in 32. Of the tutorial's 957 B columns one moves
  by 0.027 pixel for it, and Atomap given the 32-bit image moves it to the same place: it stands on the edge between two tries of the fit. The next step starts from there: 8 of the 921
  oxygen columns differ by more than 0.001 pixel, the largest by 0.065.
- *Empty circle.* Where a circle holds nothing above its background Atomap reports a fit of volume 0; the kit marks it as failed. Where a circle's pixels
  are all 0 Atomap's centre of mass is NaN; in the kit the column stays.
- *Exact lattices.* On a simulated image several columns can be equally far, and which of them the 15 nearest hold is chance. The kit then takes none
  of them; Atomap's choice depends on the order of its search tree.
- *A fit after a failed one.* It starts from an estimated volume; Atomap starts from the volume 0 it stored if the column had been fitted before.
- *Clustering.* Atomap clusters a random 150 000 of the neighbour vectors when there are more; the kit takes all, so its answer does not vary.
- `rotation_enabled=False` and `centre_free=False` have no effect in Atomap 0.4.2, and the kit does not offer them.

## Geometric phase analysis (no upstream package)

| Function or option group | State | Kit symbol | Counterpart tolerance (source) | Priority | Notes |
|---|---|---|---|---|---|
| GPA strain from two reflections of a lattice image (Hytch, Snoeck and Kilaas 1998) | present (0.8.0), checked on planted fields and on a simulated image with known atoms | `GeometricPhaseAnalysis.analyze`, `findReflections` | the planted field of `tools/gpa/planted.py` (no upstream package): 2x the plain-numpy selfcheck error per case (uniform 9.8e-4, bump 3.12e-3, bump_oblique 2.97e-3, perfect 1e-6), floor 1e-6, interior only | study | Float64 CPU only; measured errors equal the numpy GPA's (4.89e-4, 1.56e-3, 1.48e-3, 2.5e-11 at size 128); also held to a published simulated image whose atoms are known, see [Known strain](#known-strain); no recorded image with known strain yet |

The undiffracted peak is taken out with the mask's own shape (next minor). The image's mean, and brightness that changes slowly, are no
fringes, but through a wide mask they read as strain: 1.0 % on both normal strains of the drawn cell below at a mask of 0.3 of the lattice
spacing; without the peak the error there is 0.02 %. Some of a varying brightness still reaches through: a hump ten times as bright as the
fringes, with a standard deviation of 2.5 lattice steps, now adds up to 0.8 % at 0.3, 4.8 % at 0.4 and 14 % at 0.5 (19.5 % and far more
before). At the default mask, 0.2, the cell's numbers do not change. A reference window counts the pixels whose fringes are at least a tenth
as strong as its 75th percentile (next minor), so vacuum with its noise does not set the strain while it fills less than three quarters of
the window, nor does a saturated pixel in a window well over 1 / sigma pixels wide (40 at a fringe of 8 pixels and the default mask); an
edge of the crystal in the window still does, by about 1.5 % in the test's half-empty image.

### Known strain

No public recorded image comes with a strain that was measured another way (searched 2026-11-24, ImagoKit#109, and 2026-12-29,
ImagoKit#115). The nearest is a simulation: E. Christiansen, I. G. Ringdalen, R. Bjørge, C. D. Marioara and R. Holmestad, "Simulated STEM
and HRTEM images of sheared β″ precipitates", Zenodo, 10.5281/zenodo.3694308, CC BY 4.0. It is a multislice (MULTEM, 200 kV) of a
precipitate in aluminium that molecular dynamics had relaxed, so the matrix is distorted by up to 4.7 % (strain up to 3.6 %), and its file
lists every atom. `tools/gpa/precipitate.py` takes from it the annular dark-field image (200 x 200 pixels of 0.162 Å), the places of all
1600 columns and the strain at 1262 aluminium columns, the affine map of their eight neighbours. `KnownStrainTests` and `KnownPlacesTests`
hold the kit to it, each at 1.4 to 1.6 times what was measured on 2026-12-29:

| What | Where | Columns | Root mean square error | Largest |
|---|---|---|---|---|
| `ColumnFinder`, `ColumnRefinement`: places in the published image | aluminium | 117 | 0.7 pm in x and y | |
| | silicon | 48 | 0.7 pm | |
| | magnesium | 60 | 1.3 pm | 4.1 pm of all, in the plane |
| `ColumnStrain` from the fitted places, against the known places by the same four neighbours | the matrix in the image | 30 | 0.23 % | 0.73 % |
| `ColumnStrain` from the known places, against the map of eight neighbours | from 10 Å from the precipitate | 1050 | 0.012 % | 0.13 % |
| | 3 to 10 Å | 212 | 0.51 % | 2.3 % |
| `GeometricPhaseAnalysis` on the cell drawn from the known places, 512 x 512 | from 10 Å | 902 | 0.006 % | 0.05 % |
| | 6 to 10 Å | 138 | 0.13 % | 0.57 % |
| | 3 to 6 Å | 74 | 0.56 % | 1.6 % |
| `GeometricPhaseAnalysis` on the published image | from 5 Å | 17 | 0.37 % | 0.72 % |
| | 2 to 5 Å | 8 | 0.89 % | 1.5 % |

All 225 columns that lie inside the image are found and none is found twice. The errors are those of the four components of the distortion:
for GPA the worst component, for `ColumnStrain` all four together. Beside the precipitate the strain changes from one column to the next,
and each method averages it over another area: GPA over about 1.6 Å (one sigma), four and eight neighbours over theirs.

## Noise limits on public pictures

Measured on 29 December 2026 with `tools/noise-limits/public.py`, which runs `reference.py` with the kit's defaults
(`ObjectDetection.Settings()`, then `separate`). The methods were worked out on other pictures of the same kinds. The pictures marked
*seen* were looked at while faults were repaired; the ones marked *new* were only counted, once for each version; the ones marked *last*
were first opened for this count, after the last change. Particles: hand outlines; a hit is an overlap (intersection over union) above
0.5, a false alarm has under half its pixels on any outlined particle.

| Pictures | Particles | Hits | Found | False | Side right / wrong / nothing found |
|---|---|---|---|---|---|
| Au 2.2 to 10 nm on carbon, HRTEM, 96 patches, new ([Zenodo 8201849](https://zenodo.org/records/8201849)) | 276 | 81 | 218 | 5 | 67 / 3 / 26 |
| the same, 96 other patches, seen | 273 | 79 | 197 | 22 | 66 / 10 / 20 |
| CdSe 5 nm on carbon, 24 patches, seen (same record) | 63 | 0 | 2 | 1 | 0 / 2 / 22 |
| TiO2, SEM, 4 pictures, new ([Zenodo 4563942](https://zenodo.org/records/4563942)) | 1,184 | 349 | 559 | 1 | 4 / 0 / 0 |
| the same, 4 other pictures, last | 877 | 270 | 428 | 4 | 4 / 0 / 0 |
| the same, 16 other pictures, seen | 1,585 | 613 | 932 | 11 | 16 / 0 / 0 |
| Noise alone, white and correlated, 60 pictures of 512 x 512 | 0 | 0 | 0 | 0 | nothing found in 60 |

ImageJ 1.54p on the *seen* pictures, three usual recipes on the 8-bit picture, each ending in IsoData, Watershed and Analyze Particles:
(1) nothing before them; (2) a Gaussian blur of 2 first; (3) that blur and a rolling ball of 50. The best of the three gave 1 hit and over
70,000 false finds on gold, 0 and over 18,000 on CdSe, and on TiO2 691 hits and 10 false (recipe 3).

- **The false-alarm rate.** At a stated 5 pictures in 100, 200 pictures of 128 x 128 of each kind of noise gave an object in: white 5,
  correlated 2, rounded to its standard deviation 3, clipped at its mean 0, Poisson with 1 count a pixel 1 and with 0.1 counts 0 (10 expected
  at most). The tests hold five of these kinds to it. It does not hold for strongly skewed, correlated noise: the speckle of a dark-field
  picture of an amorphous film gave objects in 100 of 100 pictures, the sum of three such pictures in 24, of ten in 2; counts of 0.02 a
  pixel, smoothed before, in 22 of 100.
- **An uneven background** (`unevenBackground`), noise alone, 200 pictures of 256 x 256 at a stated 5 in 100: an object in 8 when flat, 8 on a
  ramp of 5 noise units, 8 on a bowl 8 units deep, 7 and 9 on a lens's cos⁴ fall-off (corners 6 and 12 units lower). Offsets for each scan
  line as strong as the noise gave an object in 37 of 200 without levelling, about as many with it.
- **A background that goes up and down within the picture breaks the rate**, the more the larger the picture, because its coarsest scale (a
  sixteenth of the shorter side) does not follow it and wins with large, faint patches. Noise alone at a stated 1 in 100, a wave of ±5 noise
  units in any direction, by its period over the picture's side: pictures with an object, and the median share of the picture it covers there:

  | Picture | 0.4 | 0.55 | 0.75 | 1.0 | 1.4 | 2.0 |
  |---|---|---|---|---|---|---|
  | 256 x 256 | 40 of 40, 13 % | 1 of 40 | 1 of 40 | 1 of 40 | 0 of 40 | 0 of 40 |
  | 512 x 512 | 24 of 24, 17 % | 20 of 24, 5 % | 12 of 24, 2 % | 3 of 24 | 0 of 24 | 0 of 24 |
  | 1024 x 1024 | 8 of 8, 18 % | 8 of 8, 14 % | 8 of 8, 11 % | 1 of 8, 2 % | 0 of 8 | 0 of 8 |

  A hump 10 units high off the centre gave an object in 7 of 200 pictures at 256 x 256, 4 of 60 at 512 x 512 and 12 of 20 at 1024 x 1024; a
  step in 40 of 40. Few, weak objects are lost beside such patches: of four discs of radius 5 and height 3 in 512 x 512 on a wave of period
  200, none of 24 in six pictures (counted by the reviewer of ImagoKit#132). Many or higher ones win, and the patches do not appear.
- **Crowded pictures with `unevenBackground`:** up to 30 % of the area nothing was lost (discs of radius 6 to 12, height 3 and 4, 512 x 512);
  at 37 % 1,393 of 1,764 discs of radius 8 and height 3 were found and 1,751 at height 4, against all without the setting.
- **Precipitates:** no public picture with hand outlines was at hand; the shapes above are planted ones.
- **Weak phase contrast is not found.** CdSe at this dose has almost no mean contrast against carbon, only fringes: mostly nothing is
  reported. For the same reason about a quarter of the gold patches give nothing, and a gold particle is often outlined in part or in pieces.
- **A particle with a strong bright fringe** can be taken for a bright object (13 of 192 gold patches): give the side then.
- **Heavily overlapping particles** stay together; ImageJ's watershed separates slightly more of them and cuts long shapes.
- **Weaker objects are counted, not returned:** those under half the typical height (`Settings.leastHeight`, 0 returns them all) are in
  `Detection.weaker`. On the TiO2 pictures these are 20 to 250 wrinkles and scratches of the support a picture. **Where contrast follows
  thickness** (HAADF, mass-thickness contrast) a small sphere is a low one and is left out too: of 240 planted spheres with a spread of
  0.2, 0.3, 0.4 and 0.5 in ln(radius), 239, 229, 208 and 168 were returned, with `leastHeight` 0 all but 0 to 2: use that for a size
  distribution. **An outline at half height is a flat disc's edge, but lies at 0.87 of a sphere's radius:** the true mean radii of 10.0,
  10.1, 10.2 and 10.5 pixels read 8.7, 8.8, 9.0 and 9.2 with `leastHeight` 0, and 8.7, 9.0, 9.6 and 10.9 at the default.
- **A weaker particle near a stronger one** has its own outline from a gap of about 3 pixels on; in contact with one more than twice as
  high it counts as that one's edge. In 450 planted pairs both were found in 448 with `leastHeight` 0 (weaker discs of radius 5, 8 and 14,
  gaps of 3, 6 and 12 pixels, heights of 20 and 9, 20 and 5, 12 and 4, 6 and 2.5, 60 and 10 noise units).
- **A small group of small objects** can come back as one or in a few pieces. Sixteen discs of radius 4 with gaps of 5 pixels were counted
  right in 16 of 16 pictures at a height of 6 noise units, 9 at 5, 11 at 4 and 13 at 3; with the smoothing given as 1 or 2 in all.
- **Not covered:** a picture without any noise gives nil (threshold it), and from about 40 % of the area covered by objects on there is
  no background to measure. Discs four noise units high leave the noise read alone up to 30 %; two units high they raise it by 6 % at a tenth
  of the area, 17 % at a fifth, 39 % at 30 %, so weak objects are missed first.

Spots: 240 patches of 512 x 512 of the gold and CdSe pictures, no window. 279 spots lay on a ring of the metal's or the crystal's known
spacings (within 3 % or 2 bins, 3 to 11 % of the plane), 21 did not. The six strongest maxima by local contrast gave 572 and 868. Noise
alone, 200 pictures of 256 x 256 each at a stated 5 in 100: none with a spot for white, correlated and Poisson noise, with and without a
Hann window, and none on a ramp or a bowl of uneven illumination without a window.

- **The rings of an amorphous film** are background while they are wider than about 4 bins: rings of a lens with an axis ratio up to 1.1 gave
  no spot in 128 pictures at a stated 1 in 100; rings 4 bins wide at the spectrum's edge gave one in 7 of 24. At a stated 5 in
  100, 9 of 200 pictures with an axis ratio of 1.05 gave one without a window and 3 with a Hann window, against 10 expected at most.
- **Smoothed pictures, edges, line noise.** Take the transform before any smoothing: after a Gaussian of 3 pixels 5 of 40 pictures of
  noise gave a spot at a stated 1 in 100 with a Hann window. A straight edge across the picture gave one in 8 of 40
  without a window and in none with a Hann window. An offset for each scan line gave one in 1 of 40 or fewer.
- **A strong lattice** that does not fit the frame a whole number of times leaks along its rows and columns; each spot is read against
  them. A wave 1, 3 and 10 times as strong as the noise and half a bin off gave one spot and no other in all of 48 planted pictures, and
  columns of atoms at 20 to 10,000 counts no spot off their lattice in 18. Weak spots on a strong one's row or column drown in its streaks
  without a window: use one to see them.
- **At most 200 maxima** of each disc size are tried, the strongest first.
- **A spot's place** is the centre of mass of its power above the background: the wave's own bin in all of 96 planted pictures of waves.

## Known limits and decisions

Open work is in the [issues](https://github.com/EMSuite/ImagoKit/issues), including the ones closed as *not planned* and
parked for later (`label` speed #6, upsampled registration #7, FFT gaps #8, 1.0 naming #9, precipitation benchmarks #11).
Speed against Python is in `docs/benchmarks.md`.

- **`fft2` Float64 on the vDSP lengths** (2^n x {3, 5, 15}) is up to 1.12x NumPy (480²: 1.53 ms against 1.37); the remainder
  is the transposes around the vDSP calls. The kit keeps the vDSP path by design.
- **`PowerSpectrum`** transforms the real image with the real-input path (`rfft2`) and fills the other half by Hermitian
  symmetry (ImagoKit#94): two full-size arrays at the peak instead of four, and the spectrum is exactly centrosymmetric. It
  holds `power` alone; `magnitude` is its square root, computed when read. Within the NumPy `fft2` bands above. A handed-over
  image (`consume`, or a temporary) is freed after the row step, whose scratch is an eighth of the image, and
  `SpectrumDisplay.make` turns a handed-over spectrum's power into its values in place (ImagoKit#101): the same bits.
- **Naming before 1.0:** the newer surface takes `rows`/`columns`; `LabelImage`, `Micrograph` and the older morphology and
  segmentation API still say `width`/`height` (unified at 1.0, a break).
- **`BinaryMorphology`** refuses even structures and an all-false structure (SciPy shifts the origin and answers) and runs a
  per-pixel loop (fine at 512², slow for a 4096² mask).
- **`Thresholding.yen`** can differ from scikit-image on an image of more than 2^24 pixels whose last histogram bin is nearly
  empty (Float32 `P1` reaches 1 and NumPy's `argmax` returns the first NaN).
- **`regionProperties`** computes every property per object; use `objectMoments` alone for just the moments.
- **`zoom` and `rotate` with `wrap`** at spline orders 2 to 5 are refused by name; the shifts measured the rule (prefilter
  and taps as `mirror`, the coordinate mapped with period n − 1), the resampling coordinate path has not been checked against it.
- **Masked registration:** scikit-image's `xcorr == xcorr.max()` tie rule is reproducible only for a unique maximum; the
  kit's fast length is the next 7-smooth length, SciPy's also allows 11, so symmetric pairs decide on rounding noise.
- **Metal Float32 paths** (FFT, then the separable filters) are not written; the break-even at 2048² to 8192² is measured in
  the nightly review first.
