import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


# =================================================
# IMAGE RECONSTRUCTION FROM PROJECTIONS
# =================================================

# Create output folder if it does not exist
os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)


# =================================================
# STEP 1: CREATE ORIGINAL TEST IMAGE
# =================================================

image = np.zeros((256, 256), dtype=np.uint8)

# White square
cv2.rectangle(
    image,
    (60, 60),
    (190, 190),
    255,
    -1
)

# Black circle inside the square
cv2.circle(
    image,
    (125, 125),
    40,
    0,
    -1
)

# Save original image
cv2.imwrite(
    "input/test_image.png",
    image
)


# =================================================
# STEP 2: DEFINE PROJECTION ANGLES
# =================================================

# More angles give better reconstruction
angles = np.arange(0, 180, 3)

projections = []

center = (
    image.shape[1] // 2,
    image.shape[0] // 2
)


# =================================================
# STEP 3: SIMULATE PROJECTIONS
# =================================================

for angle in angles:

    # Rotation matrix
    rotation_matrix = cv2.getRotationMatrix2D(
        center,
        float(angle),
        1.0
    )

    # Rotate image
    rotated_image = cv2.warpAffine(
        image,
        rotation_matrix,
        (
            image.shape[1],
            image.shape[0]
        ),
        flags=cv2.INTER_LINEAR
    )

    # Calculate projection
    projection = np.sum(
        rotated_image,
        axis=0
    )

    # Convert to float32
    projection = projection.astype(
        np.float32
    )

    projections.append(projection)


# Convert projections to NumPy array
projections = np.array(projections)


# =================================================
# STEP 4: DISPLAY PROJECTIONS
# =================================================

plt.figure(figsize=(12, 7))

selected_angles = [
    0, 30, 60, 90, 120, 150
]

for i, angle in enumerate(selected_angles):

    index = int(angle / 3)

    plt.subplot(2, 3, i + 1)

    plt.plot(
        projections[index]
    )

    plt.title(
        f"Projection at {angle}°"
    )

    plt.xlabel("Position")

    plt.ylabel("Intensity")

    plt.grid(True)


plt.tight_layout()

plt.savefig(
    "output/projections.png",
    dpi=300
)

plt.show()


# =================================================
# STEP 5: SIMPLE BACK PROJECTION
# =================================================

simple_reconstruction = np.zeros_like(
    image,
    dtype=np.float32
)


for angle, projection in zip(
    angles,
    projections
):

    # Convert 1D projection into 2D
    back_projected = np.tile(
        projection,
        (image.shape[0], 1)
    )

    # Rotate projection back
    rotation_matrix = cv2.getRotationMatrix2D(
        center,
        float(-angle),
        1.0
    )

    back_projected = cv2.warpAffine(
        back_projected,
        rotation_matrix,
        (
            image.shape[1],
            image.shape[0]
        ),
        flags=cv2.INTER_LINEAR
    )

    # Add projection
    simple_reconstruction += (
        back_projected
    )


# Normalize simple reconstruction
simple_reconstruction = cv2.normalize(
    simple_reconstruction,
    None,
    0,
    255,
    cv2.NORM_MINMAX
)

simple_reconstruction = (
    simple_reconstruction
    .astype(np.uint8)
)


# Save simple reconstruction
cv2.imwrite(
    "output/simple_back_projection.png",
    simple_reconstruction
)


# =================================================
# STEP 6: FILTER PROJECTIONS
# FILTERED BACK PROJECTION
# =================================================

# Number of detector samples
num_samples = projections.shape[1]

# Frequency values
frequencies = np.fft.fftfreq(
    num_samples
)

# Ramp filter
ramp_filter = np.abs(
    frequencies
).astype(np.float32)


filtered_projections = np.zeros_like(
    projections,
    dtype=np.float32
)


for i in range(
    len(projections)
):

    # Fourier transform
    projection_fft = np.fft.fft(
        projections[i]
    )

    # Apply ramp filter
    filtered_fft = (
        projection_fft *
        ramp_filter
    )

    # Inverse Fourier transform
    filtered_projection = np.fft.ifft(
        filtered_fft
    ).real

    filtered_projections[i] = (
        filtered_projection
    )


# =================================================
# STEP 7: FILTERED BACK PROJECTION
# =================================================

filtered_reconstruction = np.zeros_like(
    image,
    dtype=np.float32
)


for angle, projection in zip(
    angles,
    filtered_projections
):

    # Convert filtered projection to 2D
    back_projected = np.tile(
        projection,
        (image.shape[0], 1)
    ).astype(np.float32)

    # Rotate back
    rotation_matrix = cv2.getRotationMatrix2D(
        center,
        float(-angle),
        1.0
    )

    back_projected = cv2.warpAffine(
        back_projected,
        rotation_matrix,
        (
            image.shape[1],
            image.shape[0]
        ),
        flags=cv2.INTER_LINEAR
    )

    # Accumulate
    filtered_reconstruction += (
        back_projected
    )


# Normalize filtered reconstruction
filtered_reconstruction = cv2.normalize(
    filtered_reconstruction,
    None,
    0,
    255,
    cv2.NORM_MINMAX
)

filtered_reconstruction = (
    filtered_reconstruction
    .astype(np.uint8)
)


# Save final reconstructed image
cv2.imwrite(
    "output/reconstructed_image.png",
    filtered_reconstruction
)


# =================================================
# STEP 8: FINAL COMPARISON
# =================================================

plt.figure(figsize=(15, 5))


# Original
plt.subplot(1, 3, 1)

plt.imshow(
    image,
    cmap="gray"
)

plt.title(
    "Original Image"
)

plt.axis("off")


# Simple Back Projection
plt.subplot(1, 3, 2)

plt.imshow(
    simple_reconstruction,
    cmap="gray"
)

plt.title(
    "Simple Back Projection"
)

plt.axis("off")


# Filtered Back Projection
plt.subplot(1, 3, 3)

plt.imshow(
    filtered_reconstruction,
    cmap="gray"
)

plt.title(
    "Filtered Back Projection"
)

plt.axis("off")


plt.tight_layout()


# Save final comparison
plt.savefig(
    "output/final_comparison.png",
    dpi=300
)

plt.show()


# =================================================
# STEP 9: DISPLAY PROJECT INFORMATION
# =================================================

print("\n========================================")
print(" IMAGE RECONSTRUCTION PROJECT")
print("========================================")

print("Original image      : Created")
print("Number of projections:", len(angles))
print("Projection angles   : 0° to 177°")
print("Simple back-project : Completed")
print("Filtered back-project: Completed")

print("\nOutput files:")
print("1. output/projections.png")
print("2. output/simple_back_projection.png")
print("3. output/reconstructed_image.png")
print("4. output/final_comparison.png")

print("\nProject completed successfully!")
print("========================================")