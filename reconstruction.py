"""
PROJECT 6: IMAGE RECONSTRUCTION FROM PROJECTIONS
CT phantom demo + real-image enhancement and simulated reconstruction.

Usage:
1. Put any JPG/PNG/BMP image in the input folder.
2. Keep reconstruction_old.py as your backup.
3. Run: py reconstruction.py

Important: For ordinary photographs, Radon/FBP/SART are a mathematical
simulation. They are not actual clinical CT reconstructions.
"""

import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt

from skimage.data import shepp_logan_phantom
from skimage.transform import resize, radon, iradon, iradon_sart
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity

INPUT_DIR = "input"
OUTPUT_DIR = "output"
IMAGE_SIZE = 256
NUM_ANGLES = 180
np.random.seed(42)

os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_image(filename, image):
    """Save an image scaled safely to an 8-bit grayscale PNG."""
    arr = np.asarray(image, dtype=np.float32)
    arr = np.nan_to_num(arr)
    if arr.max() > arr.min():
        arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX)
    else:
        arr = np.zeros_like(arr)
    cv2.imwrite(os.path.join(OUTPUT_DIR, filename), arr.astype(np.uint8))


def normalize01(image):
    image = np.asarray(image, dtype=np.float32)
    image = np.nan_to_num(image)
    low, high = float(image.min()), float(image.max())
    if high > low:
        image = (image - low) / (high - low)
    else:
        image = np.zeros_like(image)
    return np.clip(image, 0, 1)


def calculate_metrics(reference, result):
    """Calculate metrics on a shared [0, 1] scale without rescaling each image independently."""
    reference = np.asarray(reference, dtype=np.float32)
    result = np.asarray(result, dtype=np.float32)

    if reference.ndim == 3:
        reference = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    if result.ndim == 3:
        result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)

    if reference.shape != result.shape:
        result = cv2.resize(
            result, (reference.shape[1], reference.shape[0]),
            interpolation=cv2.INTER_AREA
        )

    # Inputs to this function are expected to be normalized images in [0, 1].
    # Clip rather than independently min-max normalizing each image.
    reference = np.clip(np.nan_to_num(reference), 0.0, 1.0)
    result = np.clip(np.nan_to_num(result), 0.0, 1.0)

    return (
        mean_squared_error(reference, result),
        peak_signal_noise_ratio(reference, result, data_range=1.0),
        structural_similarity(reference, result, data_range=1.0),
    )


def process_image(source_image, label, compare_metrics=True):
    """Apply noise, enhancement, restoration and simulated Radon reconstruction."""
    print(f"\nProcessing image: {label}")
    image = cv2.resize(source_image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    image = normalize01(image)

    # Noise models
    gaussian_noisy = np.clip(
        image + np.random.normal(0, 0.04, image.shape).astype(np.float32), 0, 1
    )
    salt_pepper = image.copy()
    random_values = np.random.random(image.shape)
    salt_pepper[random_values < 0.025] = 0
    salt_pepper[random_values > 0.975] = 1

    # Spatial filtering
    gaussian_filtered = cv2.GaussianBlur(gaussian_noisy, (5, 5), 1.2)
    median_filtered = cv2.medianBlur((salt_pepper * 255).astype(np.uint8), 5).astype(np.float32) / 255.0

    # Frequency-domain Gaussian low-pass filtering
    rows, cols = gaussian_noisy.shape
    fy = np.fft.fftfreq(rows).reshape(-1, 1)
    fx = np.fft.fftfreq(cols).reshape(1, -1)
    distance_squared = fx**2 + fy**2
    cutoff = 0.08
    low_pass = np.exp(-distance_squared / (2 * cutoff**2))
    frequency_filtered = normalize01(np.real(np.fft.ifft2(np.fft.fft2(gaussian_noisy) * low_pass)))

    # Simulated blur + noise degradation.
    # Use the same point-spread function (PSF) for degradation and restoration.
    # This avoids the severe artifacts caused by a mismatched blur model.
    kernel_1d = cv2.getGaussianKernel(5, 1.0).astype(np.float32)
    psf = kernel_1d @ kernel_1d.T

    rows, cols = image.shape
    padded_psf = np.zeros((rows, cols), dtype=np.float32)
    kh, kw = psf.shape
    padded_psf[:kh, :kw] = psf
    # Move the PSF centre to the origin before taking the FFT.
    padded_psf = np.roll(padded_psf, -(kh // 2), axis=0)
    padded_psf = np.roll(padded_psf, -(kw // 2), axis=1)
    otf = np.fft.fft2(padded_psf)

    # Simulate blur in the frequency domain using this exact PSF, then add noise.
    degraded_clean = np.real(np.fft.ifft2(np.fft.fft2(image) * otf))
    degraded = np.clip(
        degraded_clean + np.random.normal(0, 0.005, image.shape).astype(np.float32),
        0, 1
    )

    # Regularized inverse filtering and Wiener/MMSE-style filtering.
    degraded_fft = np.fft.fft2(degraded)
    power = np.abs(otf) ** 2
    eps = 1e-6

    # Regularized inverse filter: suppress unstable frequencies.
    inverse_restored = np.real(np.fft.ifft2(
        degraded_fft * np.conj(otf) / (power + 0.01 + eps)
    ))
    inverse_restored = np.clip(np.nan_to_num(inverse_restored), 0, 1)

    # Wiener/MMSE-style filter: stronger regularization for noisy frequencies.
    K = 0.005
    wiener_restored = np.real(np.fft.ifft2(
        degraded_fft * np.conj(otf) / (power + K + eps)
    ))
    wiener_restored = np.clip(np.nan_to_num(wiener_restored), 0, 1)

    # Simulated projection/reconstruction of this image.
    angles = np.linspace(0, 180, NUM_ANGLES, endpoint=False)
    sinogram = radon(image, theta=angles, circle=False)
    noisy_sinogram = sinogram + np.random.normal(
        0, 0.01 * max(float(sinogram.max()), 1e-6), sinogram.shape
    )
    noisy_sinogram = np.clip(noisy_sinogram, 0, None)
    simple_bp = normalize01(iradon(sinogram, theta=angles, filter_name=None, circle=False, output_size=IMAGE_SIZE))
    fbp = np.clip(iradon(sinogram, theta=angles, filter_name="ramp", circle=False, output_size=IMAGE_SIZE), 0, 1)
        
    sart = iradon_sart(
        sinogram,
        theta=angles,
        clip=(0, 1)
    )

    for _ in range(4):
        sart = iradon_sart(
            sinogram,
            theta=angles,
            image=sart,
            clip=(0, 1)
        )

    sart = np.clip(sart, 0, 1)

    noisy_fbp = np.clip(iradon(noisy_sinogram, theta=angles, filter_name="ramp", circle=False, output_size=IMAGE_SIZE), 0, 1)

    # Save every result in output/
    results = {
        f"{label}_original.png": image,
        f"{label}_gaussian_noise.png": gaussian_noisy,
        f"{label}_salt_pepper_noise.png": salt_pepper,
        f"{label}_gaussian_filtered.png": gaussian_filtered,
        f"{label}_median_filtered.png": median_filtered,
        f"{label}_frequency_filtered.png": frequency_filtered,
        f"{label}_degraded.png": degraded,
        f"{label}_inverse_restored.png": inverse_restored,
        f"{label}_wiener_mmse_restored.png": wiener_restored,
        f"{label}_sinogram.png": sinogram,
        f"{label}_noisy_sinogram.png": noisy_sinogram,
        f"{label}_simple_back_projection.png": simple_bp,
        f"{label}_filtered_back_projection.png": fbp,
        f"{label}_sart_reconstruction.png": sart,
        f"{label}_noisy_fbp_reconstruction.png": noisy_fbp,
    }
    for filename, result in results.items():
        save_image(filename, result)

    # Metric report. Metrics for the reconstruction are meaningful as a simulation
    # because the source image is known, not as a clinical measurement.
    methods = {
        "Gaussian noisy": gaussian_noisy,
        "Gaussian spatial filter": gaussian_filtered,
        "Median filter": median_filtered,
        "Frequency low-pass": frequency_filtered,
        "Degraded image": degraded,
        "Regularized inverse filter": inverse_restored,
        "Wiener/MMSE-style filter": wiener_restored,
        "Simple back projection": simple_bp,
        "Filtered back projection": fbp,
        "SART reconstruction": sart,
        "Noisy FBP reconstruction": noisy_fbp,
    }
    report_path = os.path.join(OUTPUT_DIR, f"{label}_metrics.txt")
    with open(report_path, "w", encoding="utf-8") as report:
        report.write(f"Image Processing and Reconstruction Results: {label}\n")
        report.write("MSE: lower is better; PSNR and SSIM: higher is generally better.\n")
        report.write("Method\tMSE\tPSNR (dB)\tSSIM\n")
        for method, result in methods.items():
            mse, psnr, ssim = calculate_metrics(image, result)
            report.write(f"{method}\t{mse:.6f}\t{psnr:.2f}\t{ssim:.4f}\n")
            print(f"{method:28s} MSE={mse:.6f} PSNR={psnr:.2f} dB SSIM={ssim:.4f}")

    # Comparison figure
    panels = [
        ("Original", image),
        ("Gaussian noise", gaussian_noisy),
        ("Salt & pepper", salt_pepper),
        ("Gaussian filter", gaussian_filtered),
        ("Median filter", median_filtered),
        ("Frequency filter", frequency_filtered),
        ("Degraded", degraded),
        ("Inverse restoration", inverse_restored),
        ("Wiener/MMSE", wiener_restored),
        ("Sinogram", sinogram),
        ("Simple BP", simple_bp),
        ("Filtered BP", fbp),
        ("SART", sart),
        ("Noisy FBP", noisy_fbp),
    ]
    fig, axes = plt.subplots(2, 7, figsize=(19, 7))
    for ax, (title, data) in zip(axes.ravel(), panels):
        ax.imshow(data, cmap="gray")
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    fig.suptitle(f"Image Enhancement and Simulated Projection Reconstruction: {label}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, f"{label}_comparison.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved comparison: output/{label}_comparison.png")
    print(f"Saved metrics: output/{label}_metrics.txt")



def save_color_image(filename, image):
    """Save a BGR/RGB image without converting it to grayscale."""
    path = os.path.join(OUTPUT_DIR, filename)
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    cv2.imwrite(path, arr)


def process_color_image(source_bgr, label):
    """Color-preserving enhancement for real photographs."""
    print(f"\nCOLOR ENHANCEMENT: {label}")
    # Keep original aspect ratio and cap size for reasonable processing time.
    h, w = source_bgr.shape[:2]
    max_dim = 1200
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        source_bgr = cv2.resize(
            source_bgr, (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA
        )
    original = source_bgr.copy()

    # Simulated noise (kept as separate demos, not applied to original output).
    rng = np.random.default_rng(42)
    gaussian_noise = rng.normal(0, 10, original.shape).astype(np.float32)
    noisy_gaussian = np.clip(original.astype(np.float32) + gaussian_noise, 0, 255).astype(np.uint8)

    salt_pepper = original.copy()
    random_map = rng.random(original.shape[:2])
    salt_pepper[random_map < 0.012] = (0, 0, 0)
    salt_pepper[random_map > 0.988] = (255, 255, 255)

    # Spatial denoising.
    gaussian_denoised = cv2.GaussianBlur(noisy_gaussian, (5, 5), 1.0)
    median_denoised = cv2.medianBlur(salt_pepper, 5)

    # Improve local contrast on luminance only, preserving colour hues.
    lab = cv2.cvtColor(original, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    contrast_enhanced = cv2.cvtColor(
        cv2.merge((enhanced_l, a_channel, b_channel)), cv2.COLOR_LAB2BGR
    )

    # Mild sharpening using unsharp masking.
    soft = cv2.GaussianBlur(contrast_enhanced, (0, 0), 1.2)
    sharpened = cv2.addWeighted(contrast_enhanced, 1.35, soft, -0.35, 0)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

    # Save individual colour results.
    color_results = {
        f"{label}_color_original.png": original,
        f"{label}_color_gaussian_noise.png": noisy_gaussian,
        f"{label}_color_salt_pepper_noise.png": salt_pepper,
        f"{label}_color_gaussian_denoised.png": gaussian_denoised,
        f"{label}_color_median_denoised.png": median_denoised,
        f"{label}_color_contrast_enhanced.png": contrast_enhanced,
        f"{label}_color_sharpened.png": sharpened,
    }
    for filename, result in color_results.items():
        save_color_image(filename, result)

    # Comparison montage (matplotlib expects RGB).
    panels = [
        ("Original colour", original),
        ("Gaussian noise", noisy_gaussian),
        ("Salt & pepper", salt_pepper),
        ("Gaussian denoise", gaussian_denoised),
        ("Median denoise", median_denoised),
        ("CLAHE contrast", contrast_enhanced),
        ("Enhanced + sharpened", sharpened),
    ]
    fig, axes = plt.subplots(1, 7, figsize=(21, 5))
    for ax, (title, bgr) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"Real Photograph: Colour Enhancement — {label}")
    fig.tight_layout()
    comparison_path = os.path.join(OUTPUT_DIR, f"{label}_color_comparison.png")
    fig.savefig(comparison_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Brief text report: the original is the reference; synthetic-noise
    # denoising metrics compare against the known original.
    def gray01(bgr):
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    report_path = os.path.join(OUTPUT_DIR, f"{label}_color_metrics.txt")
    with open(report_path, "w", encoding="utf-8") as report:
        report.write(f"Colour Image Enhancement Report: {label}\n")
        report.write("Synthetic-noise denoising metrics are measured against the original image.\n")
        report.write("Contrast enhancement/sharpening change the image intentionally; metrics alone do not determine visual quality.\n\n")
        report.write("Method\tMSE\tPSNR (dB)\tSSIM\n")
        for method, result in [
            ("Gaussian noisy", noisy_gaussian),
            ("Gaussian denoising", gaussian_denoised),
            ("Salt-and-pepper noisy", salt_pepper),
            ("Median denoising", median_denoised),
        ]:
            ref = gray01(original)
            res = gray01(result)
            mse, psnr, ssim = calculate_metrics(ref, res)
            report.write(f"{method}\t{mse:.6f}\t{psnr:.2f}\t{ssim:.4f}\n")
            print(f"{method:25s} MSE={mse:.6f} PSNR={psnr:.2f} dB SSIM={ssim:.4f}")

    print(f"Saved colour comparison: {comparison_path}")
    print(f"Saved colour metrics: {report_path}")


def main():
    print("=" * 66)
    print("PROJECT 6: CT PHANTOM + REAL IMAGE PROCESSING")
    print("=" * 66)

    # Keep CT phantom benchmark.
    phantom = resize(shepp_logan_phantom(), (IMAGE_SIZE, IMAGE_SIZE), anti_aliasing=True)
    process_image(phantom.astype(np.float32), "ct_phantom")

    # Process every user image in input/, except the generated phantom.
    patterns = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    candidates = []
    for pattern in patterns:
        candidates.extend(glob.glob(os.path.join(INPUT_DIR, pattern)))
    candidates = sorted({
        os.path.normpath(path) for path in candidates
        if os.path.basename(path).lower() != "ct_phantom.png"
    })

    if not candidates:
        print("\nNo real image found in input/. Add a JPG/PNG and run again.")
    else:
        print(f"\nFound {len(candidates)} user image(s).")
        for path in candidates:
            loaded_color = cv2.imread(path, cv2.IMREAD_COLOR)
            if loaded_color is None:
                print(f"Skipping unreadable file: {path}")
                continue
            label = os.path.splitext(os.path.basename(path))[0]
            label = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:40]
            label = label or "real_image"

            # New: preserve colour for enhancement outputs.
            process_color_image(loaded_color, label)

            # Existing grayscale projection/reconstruction pipeline is preserved.
            loaded_gray = cv2.cvtColor(loaded_color, cv2.COLOR_BGR2GRAY)
            process_image(loaded_gray.astype(np.float32) / 255.0, label)



    # Automatically display all generated comparison images
    comparison_files = sorted(
        glob.glob(os.path.join(OUTPUT_DIR, "*_comparison.png"))
    )

    for path in comparison_files:
        display_image = cv2.imread(path)

        if display_image is None:
            continue

        display_image = cv2.cvtColor(
            display_image, cv2.COLOR_BGR2RGB
        )

        plt.figure(figsize=(16, 8))
        plt.imshow(display_image)
        plt.title(os.path.basename(path))
        plt.axis("off")
        plt.tight_layout()

    plt.show()


    print("\nPROJECT COMPLETED. Check the output folder.")
    print("Reminder: reconstruction of a regular photo is simulated, not clinical CT.")


if __name__ == "__main__":
    main()
