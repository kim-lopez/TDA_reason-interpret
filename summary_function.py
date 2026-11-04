import ast
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from persim import wasserstein
import pandas as pd

import analysis_functions as topo
import contour_overlay as cont


def parse_diagrams(value):
        if isinstance(value, (list, tuple)):
            return [
                np.asarray(d, dtype=float).reshape(-1, 2)
                for d in value
            ]

        if not isinstance(value, str):
            raise ValueError(
                f"Unexpected diagrams value type: {type(value)}"
            )

        # Handle empty array cases explicitly
        if "array([], " in value or value.strip() == "[]" or "array([], dtype" in value:
            return [np.empty((0, 2), dtype=float)]

        # Clean out shape and dtype metadata so the regex can match cleanly
        cleaned_value = re.sub(r'shape\s*=\s*\([^)]+\)', '', value)
        cleaned_value = re.sub(r'dtype\s*=\s*[^,)]+', '', cleaned_value)

        # Match everything between the outer double brackets [[ ... ]]
        matches = re.findall(
            r"\[\[(.*?)\]\]",
            cleaned_value,
            flags=re.DOTALL,
        )

        if not matches:
            raise ValueError(
                "Could not parse diagrams from the CSV."
            )

        diagrams = []

        for match in matches:
            tokens = re.findall(
                r"[-+]?(?:\d+\.?\d*|\.\d+)"
                r"(?:[eE][-+]?\d+)?|[-+]?(?:inf|nan)\b",
                match,
                flags=re.IGNORECASE,
            )

            numbers = np.asarray(
                [float(token) for token in tokens],
                dtype=float,
            )

            if numbers.size % 2:
                raise ValueError(
                    "Odd number of birth/death coordinates."
                )

            diagrams.append(numbers.reshape(-1, 2))

        return diagrams

# def persistence_landscape_across_layers(
#     model,
#     dataset,
#     dim=0,
#     n=100,
#     rand=8,
#     num_steps=100,
#     landscape_order=1,
#     max_persistence=None,
#     figsize=(12, 6),
# ):
#     """
#     Plot persistence landscape-style heatmaps across layers.

#     Reads raw persistence diagrams from the CSV 'diagrams' column.
#     Uses the existing get_persistence() function unchanged.

#     Rows    = network layers
#     Columns = persistence-derived scale
#     Color   = mean k-th landscape-proxy value

#     Note: Because this representation uses lifetimes only, the
#     result is a landscape proxy, not the standard persistence
#     landscape constructed from birth/death coordinates.
#     """

#     last_layer = model[3]

#     correct_by_layer = []
#     incorrect_by_layer = []
#     all_persistence = []

#     # ----------------------------------------------------------
#     # Parse serialized diagram arrays from the CSV
#     # ----------------------------------------------------------

#     def parse_diagrams(value):
#         """
#         Parse serialized NumPy persistence diagrams from the CSV.
#         Returns a list of N x 2 arrays, one per homology dimension.
#         """

#         if isinstance(value, (list, tuple)):
#             return [
#                 np.asarray(d, dtype=float).reshape(-1, 2)
#                 for d in value
#             ]

#         if not isinstance(value, str):
#             raise ValueError(
#                 f"Unexpected diagrams value type: {type(value)}"
#             )

#         # Each diagram is represented as array([[birth, death], ...]).
#         # Extract the contents of each array(...) block.
#         matches = re.findall(
#             r"array\(\s*(\[\[.*?\]\])\s*(?:,\s*dtype\s*=\s*[^)]+)?\)",
#             value,
#             flags=re.DOTALL,
#         )

#         if not matches:
#             raise ValueError(
#                 "Could not find persistence diagram arrays in the "
#                 "serialized 'diagrams' value."
#             )

#         diagrams = []

#         for match in matches:
#             # Extract numeric values, including scientific notation,
#             # inf, and nan.
#             tokens = re.findall(
#                 r"[-+]?(?:\d+\.?\d*|\.\d+)"
#                 r"(?:[eE][-+]?\d+)?|[-+]?(?:inf|nan)\b",
#                 match,
#                 flags=re.IGNORECASE,
#             )

#             numbers = np.asarray(
#                 [float(token) for token in tokens],
#                 dtype=float,
#             )

#             if numbers.size % 2 != 0:
#                 raise ValueError(
#                     "Odd number of birth/death values in a diagram."
#                 )

#             diagrams.append(numbers.reshape(-1, 2))

#         return diagrams

#     # ----------------------------------------------------------
#     # Collect lifetimes for every sample and layer
#     # ----------------------------------------------------------

#     for layer in range(last_layer + 1):

#         correct_df, incorrect_df = topo.rand_sample(
#             model,
#             dataset,
#             rand=rand,
#             n=n,
#             layer=layer,
#         )

#         def extract_lifetimes(df):
#             samples = []

#             for value in df["diagrams"]:
#                 diagrams = parse_diagrams(value)

#                 if dim >= len(diagrams):
#                     persistence = np.array([], dtype=float)
#                 else:
#                     # Pass the selected raw diagram through your
#                     # existing get_persistence() implementation.
#                     persistence = cont.get_persistence(
#                         diagrams[dim]
#                     )

#                 persistence = np.asarray(
#                     persistence, dtype=float
#                 )

#                 persistence = persistence[
#                     np.isfinite(persistence)
#                     & (persistence > 0)
#                 ]

#                 samples.append(persistence)

#                 if len(persistence):
#                     all_persistence.append(persistence)

#             return samples

#         correct_by_layer.append(
#             extract_lifetimes(correct_df)
#         )

#         incorrect_by_layer.append(
#             extract_lifetimes(incorrect_df)
#         )

#     if not all_persistence:
#         raise ValueError(
#             f"No positive persistence values found for H{dim}."
#         )

#     all_values = np.concatenate(all_persistence)

#     if max_persistence is None:
#         max_persistence = float(all_values.max())

#     if max_persistence <= 0:
#         max_persistence = 1.0

#     grid = np.linspace(0, max_persistence, num_steps)

#     # ----------------------------------------------------------
#     # Construct landscape proxy from persistence lifetimes
#     # ----------------------------------------------------------

#     def compute_landscape(persistence):
#         if len(persistence) == 0:
#             return np.zeros(num_steps)

#         persistence = np.asarray(persistence, dtype=float)

#         # Approximate each lifetime p as a tent centered at p/2.
#         tents = np.maximum(
#             0.0,
#             persistence[:, None] / 2
#             - np.abs(
#                 grid[None, :] - persistence[:, None] / 2
#             ),
#         )

#         if landscape_order > len(tents):
#             return np.zeros(num_steps)

#         return np.sort(tents, axis=0)[-landscape_order, :]

#     # ----------------------------------------------------------
#     # Average curves across samples within each layer
#     # ----------------------------------------------------------

#     def make_matrix(by_layer):
#         matrix = np.zeros(
#             (last_layer + 1, num_steps),
#             dtype=float,
#         )

#         for layer, samples in enumerate(by_layer):
#             if samples:
#                 curves = [
#                     compute_landscape(p)
#                     for p in samples
#                 ]

#                 matrix[layer] = np.mean(curves, axis=0)

#         return matrix

#     correct_matrix = make_matrix(correct_by_layer)
#     incorrect_matrix = make_matrix(incorrect_by_layer)

#     # ----------------------------------------------------------
#     # Plot heatmaps
#     # ----------------------------------------------------------

#     fig, axes = plt.subplots(
#         1, 2,
#         figsize=figsize,
#         sharey=True,
#     )

#     extent = [
#         grid[0], grid[-1],
#         -0.5, last_layer + 0.5,
#     ]

#     im1 = axes[0].imshow(
#         correct_matrix,
#         aspect="auto",
#         origin="lower",
#         extent=extent,
#         cmap="Blues",
#         interpolation="nearest",
#     )

#     axes[0].set_title("Correct")
#     axes[0].set_xlabel("Persistence-derived scale")
#     axes[0].set_ylabel("Network layer")

#     fig.colorbar(
#         im1, ax=axes[0],
#         label="Mean landscape-proxy value",
#     )

#     im2 = axes[1].imshow(
#         incorrect_matrix,
#         aspect="auto",
#         origin="lower",
#         extent=extent,
#         cmap="Reds",
#         interpolation="nearest",
#     )

#     axes[1].set_title("Incorrect")
#     axes[1].set_xlabel("Persistence-derived scale")

#     fig.colorbar(
#         im2, ax=axes[1],
#         label="Mean landscape-proxy value",
#     )

#     for ax in axes:
#         ax.set_yticks(range(last_layer + 1))

#     fig.suptitle(
#         f"Persistence Landscape-Style Heatmap — H{dim}, "
#         f"Landscape Order {landscape_order}",
#         fontsize=14,
#     )

#     plt.tight_layout()
#     plt.show()

#     return {
#         "grid": grid,
#         "correct_matrix": correct_matrix,
#         "incorrect_matrix": incorrect_matrix,
#         "correct_persistence": correct_by_layer,
#         "incorrect_persistence": incorrect_by_layer,
#     }

# def persistence_landscape_across_layers(
#     model,
#     dataset,
#     dim=0,
#     n=100,
#     rand=8,
#     num_steps=50,
#     max_persistence=None,
#     figsize=(12, 6),
#     normalize=True,
#     mode=""
# ):
#     """
#     Plot persistence-length concentration heatmaps across layers.

#     X-axis = persistence length (death - birth)
#     Y-axis = network layer
#     Color  = number or proportion of persistence intervals
#              falling into each persistence-length bin.

#     Uses the existing get_persistence() function and the
#     serialized 'diagrams' column in each layer's CSV.

#     normalize=True:
#         Each layer's histogram is normalized to proportions.

#     normalize=False:
#         Shows raw interval counts per bin.
#     """

#     last_layer = model[3]

#     correct_by_layer = []
#     incorrect_by_layer = []
#     all_values = []

#     # ----------------------------------------------------------
#     # Parse serialized diagrams from the CSV
#     # ----------------------------------------------------------

#     # def parse_diagrams(value):
#     #     if isinstance(value, (list, tuple)):
#     #         return [
#     #             np.asarray(d, dtype=float).reshape(-1, 2)
#     #             for d in value
#     #         ]

#     #     if not isinstance(value, str):
#     #         raise ValueError(
#     #             f"Unexpected diagrams value type: {type(value)}"
#     #         )

#     #     matches = re.findall(
#     #         r"array\(\s*(\[\[.*?\]\])\s*"
#     #         r"(?:,\s*dtype\s*=\s*[^)]+)?\)",
#     #         value,
#     #         flags=re.DOTALL,
#     #     )

#     #     if not matches:
#     #         raise ValueError(
#     #             "Could not parse diagrams from the CSV."
#     #         )

#     #     diagrams = []

#     #     for match in matches:
#     #         tokens = re.findall(
#     #             r"[-+]?(?:\d+\.?\d*|\.\d+)"
#     #             r"(?:[eE][-+]?\d+)?|[-+]?(?:inf|nan)\b",
#     #             match,
#     #             flags=re.IGNORECASE,
#     #         )

#     #         numbers = np.asarray(
#     #             [float(token) for token in tokens],
#     #             dtype=float,
#     #         )

#     #         if numbers.size % 2:
#     #             raise ValueError(
#     #                 "Odd number of birth/death coordinates."
#     #             )

#     #         diagrams.append(numbers.reshape(-1, 2))

#     #     return diagrams
#     def parse_diagrams(value):
#         if isinstance(value, (list, tuple)):
#             return [
#                 np.asarray(d, dtype=float).reshape(-1, 2)
#                 for d in value
#             ]

#         if not isinstance(value, str):
#             raise ValueError(
#                 f"Unexpected diagrams value type: {type(value)}"
#             )

#         # Handle empty array cases explicitly
#         if "array([], " in value or value.strip() == "[]" or "array([], dtype" in value:
#             return [np.empty((0, 2), dtype=float)]

#         # Clean out shape and dtype metadata so the regex can match cleanly
#         cleaned_value = re.sub(r'shape\s*=\s*\([^)]+\)', '', value)
#         cleaned_value = re.sub(r'dtype\s*=\s*[^,)]+', '', cleaned_value)

#         # Match everything between the outer double brackets [[ ... ]]
#         matches = re.findall(
#             r"\[\[(.*?)\]\]",
#             cleaned_value,
#             flags=re.DOTALL,
#         )

#         if not matches:
#             raise ValueError(
#                 "Could not parse diagrams from the CSV."
#             )

#         diagrams = []

#         for match in matches:
#             tokens = re.findall(
#                 r"[-+]?(?:\d+\.?\d*|\.\d+)"
#                 r"(?:[eE][-+]?\d+)?|[-+]?(?:inf|nan)\b",
#                 match,
#                 flags=re.IGNORECASE,
#             )

#             numbers = np.asarray(
#                 [float(token) for token in tokens],
#                 dtype=float,
#             )

#             if numbers.size % 2:
#                 raise ValueError(
#                     "Odd number of birth/death coordinates."
#                 )

#             diagrams.append(numbers.reshape(-1, 2))

#         return diagrams

#     # ----------------------------------------------------------
#     # Collect persistence lengths at every layer
#     # ----------------------------------------------------------

#     for layer in range(last_layer + 1):

#         correct_df, incorrect_df = topo.rand_sample(
#             model,
#             dataset,
#             rand=rand,
#             n=n,
#             layer=layer,
#             mode=mode
#         )

#         def extract_lifetimes(df):
#             layer_values = []

#             for value in df["diagrams"]:
#                 diagrams = parse_diagrams(value)

#                 if dim >= len(diagrams):
#                     persistence = np.array([], dtype=float)
#                 else:
#                     # Use the existing persistence extraction function.
#                     persistence = cont.get_persistence(
#                         diagrams[dim]
#                     )

#                 persistence = np.asarray(
#                     persistence, dtype=float
#                 )

#                 persistence = persistence[
#                     np.isfinite(persistence)
#                     & (persistence > 0)
#                 ]

#                 layer_values.extend(persistence.tolist())

#             return np.asarray(layer_values, dtype=float)

#         correct_values = extract_lifetimes(correct_df)
#         incorrect_values = extract_lifetimes(incorrect_df)

#         correct_by_layer.append(correct_values)
#         incorrect_by_layer.append(incorrect_values)

#         if len(correct_values):
#             all_values.extend(correct_values.tolist())

#         if len(incorrect_values):
#             all_values.extend(incorrect_values.tolist())

#     if len(all_values) == 0:
#         raise ValueError(
#             f"No positive persistence values found for H{dim}."
#         )

#     # ----------------------------------------------------------
#     # Shared persistence-length bins for all layers
#     # ----------------------------------------------------------

#     if max_persistence is None:
#         max_persistence = max(all_values)

#     if max_persistence <= 0:
#         max_persistence = 1.0

#     bins = np.linspace(
#         0,
#         max_persistence,
#         num_steps + 1,
#     )

#     bin_centers = (bins[:-1] + bins[1:]) / 2

#     # ----------------------------------------------------------
#     # Build layer x persistence-length heatmap
#     # ----------------------------------------------------------

#     def make_histogram_matrix(values_by_layer):
#         matrix = np.zeros(
#             (last_layer + 1, num_steps),
#             dtype=float,
#         )

#         for layer, persistence in enumerate(values_by_layer):
#             persistence = persistence[
#                 persistence <= max_persistence
#             ]

#             hist, _ = np.histogram(
#                 persistence,
#                 bins=bins,
#             )

#             if normalize and hist.sum() > 0:
#                 hist = hist / hist.sum()

#             matrix[layer] = hist

#         return matrix

#     correct_matrix = make_histogram_matrix(correct_by_layer)
#     incorrect_matrix = make_histogram_matrix(incorrect_by_layer)

#     # ----------------------------------------------------------
#     # Plot
#     # ----------------------------------------------------------

#     fig, axes = plt.subplots(
#         1, 2,
#         figsize=figsize,
#         sharey=True,
#     )

#     extent = [
#         bins[0], bins[-1],
#         -0.5, last_layer + 0.5,
#     ]

#     color_label = (
#         "Proportion of persistence intervals"
#         if normalize
#         else "Number of persistence intervals"
#     )

#     im1 = axes[0].imshow(
#         correct_matrix,
#         aspect="auto",
#         origin="lower",
#         extent=extent,
#         cmap="Blues",
#         interpolation="nearest",
#     )

#     axes[0].set_title("Correct examples")
#     axes[0].set_xlabel("Persistence length (death − birth)")
#     axes[0].set_ylabel("Network layer")

#     fig.colorbar(
#         im1,
#         ax=axes[0],
#         label=color_label,
#     )

#     im2 = axes[1].imshow(
#         incorrect_matrix,
#         aspect="auto",
#         origin="lower",
#         extent=extent,
#         cmap="Reds",
#         interpolation="nearest",
#     )

#     axes[1].set_title("Incorrect examples")
#     axes[1].set_xlabel("Persistence length (death − birth)")

#     fig.colorbar(
#         im2,
#         ax=axes[1],
#         label=color_label,
#     )

#     for ax in axes:
#         ax.set_yticks(range(last_layer + 1))

#     fig.suptitle(
#         f"Persistence-Length Concentration Across Layers — H{dim}",
#         fontsize=14,
#     )

#     plt.tight_layout()
#     plt.show()

#     return {
#         "bins": bins,
#         "bin_centers": bin_centers,
#         "correct_matrix": correct_matrix,
#         "incorrect_matrix": incorrect_matrix,
#         "correct_persistence": correct_by_layer,
#         "incorrect_persistence": incorrect_by_layer,
#     }

def persistence_landscape_across_layers(
    model,
    dataset,
    dim=0,
    n=100,
    rand=8,
    num_steps=50,
    max_persistence=None,
    figsize=(16, 5),  # Expanded width to accommodate 3 plots
    normalize=True,
    mode=""
):
    """
    Plot persistence-length concentration heatmaps across layers,
    including a difference heatmap (Correct - Incorrect).

    X-axis = persistence length (death - birth)
    Y-axis = network layer
    Color  = number or proportion of persistence intervals,
             or their difference.

    Uses the existing get_persistence() function and the
    serialized 'diagrams' column in each layer's CSV.

    normalize=True:
        Each layer's histogram is normalized to proportions.

    normalize=False:
        Shows raw interval counts per bin.
    """

    last_layer = model[3]

    correct_by_layer = []
    incorrect_by_layer = []
    all_values = []

    # ----------------------------------------------------------
    # Collect persistence lengths at every layer
    # ----------------------------------------------------------

    for layer in range(last_layer + 1):

        correct_df, incorrect_df = topo.rand_sample(
            model,
            dataset,
            rand=rand,
            n=n,
            layer=layer,
            mode=mode
        )

        def extract_lifetimes(df):
            layer_values = []

            for value in df["diagrams"]:
                diagrams = parse_diagrams(value)

                if dim >= len(diagrams):
                    persistence = np.array([], dtype=float)
                else:
                    # Use the existing persistence extraction function.
                    persistence = cont.get_persistence(
                        diagrams[dim]
                    )

                persistence = np.asarray(
                    persistence, dtype=float
                )

                persistence = persistence[
                    np.isfinite(persistence)
                    & (persistence > 0)
                ]

                layer_values.extend(persistence.tolist())

            return np.asarray(layer_values, dtype=float)

        correct_values = extract_lifetimes(correct_df)
        incorrect_values = extract_lifetimes(incorrect_df)

        correct_by_layer.append(correct_values)
        incorrect_by_layer.append(incorrect_values)

        if len(correct_values):
            all_values.extend(correct_values.tolist())

        if len(incorrect_values):
            all_values.extend(incorrect_values.tolist())

    if len(all_values) == 0:
        raise ValueError(
            f"No positive persistence values found for H{dim}."
        )

    # ----------------------------------------------------------
    # Shared persistence-length bins for all layers
    # ----------------------------------------------------------

    if max_persistence is None:
        max_persistence = max(all_values)

    if max_persistence <= 0:
        max_persistence = 1.0

    bins = np.linspace(
        0,
        max_persistence,
        num_steps + 1,
    )

    bin_centers = (bins[:-1] + bins[1:]) / 2

    # ----------------------------------------------------------
    # Build layer x persistence-length heatmap matrices
    # ----------------------------------------------------------

    def make_histogram_matrix(values_by_layer):
        matrix = np.zeros(
            (last_layer + 1, num_steps),
            dtype=float,
        )

        for layer, persistence in enumerate(values_by_layer):
            persistence = persistence[
                persistence <= max_persistence
            ]

            hist, _ = np.histogram(
                persistence,
                bins=bins,
            )

            if normalize and hist.sum() > 0:
                hist = hist / hist.sum()

            matrix[layer] = hist

        return matrix

    correct_matrix = make_histogram_matrix(correct_by_layer)
    incorrect_matrix = make_histogram_matrix(incorrect_by_layer)
    
    # Compute difference matrix (Correct minus Incorrect)
    diff_matrix = correct_matrix - incorrect_matrix

    # ----------------------------------------------------------
    # Plot (1 row, 3 columns)
    # ----------------------------------------------------------

    fig, axes = plt.subplots(
        1, 3,
        figsize=figsize,
        sharey=True,
    )

    extent = [
        bins[0], bins[-1],
        -0.5, last_layer + 0.5,
    ]

    color_label = (
        "Proportion of persistence intervals"
        if normalize
        else "Number of persistence intervals"
    )

    # 1. Correct examples heatmap
    im1 = axes[0].imshow(
        correct_matrix,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="Blues",
        interpolation="nearest",
    )
    axes[0].set_title("Correct examples")
    axes[0].set_xlabel("Persistence length (death − birth)")
    axes[0].set_ylabel("Network layer")
    fig.colorbar(im1, ax=axes[0], label=color_label)

    # 2. Incorrect examples heatmap
    im2 = axes[1].imshow(
        incorrect_matrix,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="Reds",
        interpolation="nearest",
    )
    axes[1].set_title("Incorrect examples")
    axes[1].set_xlabel("Persistence length (death − birth)")
    fig.colorbar(im2, ax=axes[1], label=color_label)

    # 3. Difference heatmap (Correct - Incorrect)
    # Using a symmetric diverging colormap centered at 0
    vmax = max(abs(diff_matrix.min()), abs(diff_matrix.max()))
    vmax = vmax if vmax > 0 else 1.0  # Prevent 0 limits
    
    im3 = axes[2].imshow(
        diff_matrix,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="coolwarm",
        vmin=-vmax,
        vmax=vmax,
        interpolation="nearest",
    )
    axes[2].set_title("Difference (Correct − Incorrect)")
    axes[2].set_xlabel("Persistence length (death − birth)")
    fig.colorbar(im3, ax=axes[2], label="Difference in " + ("proportion" if normalize else "count"))

    for ax in axes:
        ax.set_yticks(range(last_layer + 1))

    fig.suptitle(
        f"Persistence-Length Concentration Across Layers — H{dim}",
        fontsize=14,
    )

    plt.tight_layout()
    plt.show()

    return {
        "bins": bins,
        "bin_centers": bin_centers,
        "correct_matrix": correct_matrix,
        "incorrect_matrix": incorrect_matrix,
        "diff_matrix": diff_matrix,
        "correct_persistence": correct_by_layer,
        "incorrect_persistence": incorrect_by_layer,
    }

def barcode_waterfall_across_layers(
    model,
    dataset,
    n=5,
    rand=8,
    max_filtration=None,
    max_intervals_per_dim=None,
    figsize=(14, 8),
    linewidth=1.5,
    alpha=0.75,
):
    """
    Plot persistence barcodes across network layers.

    X-axis: Filtration parameter (birth to death)
    Y-axis: Network layer
    Color:  Homology dimension (H0, H1, H2, ...)

    Uses the 'diagrams' column in the CSV files loaded by
    topo.rand_sample(). Existing functions remain unchanged.

    Parameters
    ----------
    model, dataset:
        Same inputs as the existing functions.
    n:
        Number of correct and incorrect examples sampled per layer.
    rand:
        Random seed passed to topo.rand_sample().
    max_filtration:
        Optional maximum x-axis value. Infinite deaths are
        clipped to this value.
    max_intervals_per_dim:
        Optional maximum number of intervals plotted per
        dimension, per sample. Keeps plots readable.
    """

    last_layer = model[3]

    # ----------------------------------------------------------
    # Parse serialized diagrams stored in the CSV
    # ----------------------------------------------------------

    def parse_diagrams(value):
        if isinstance(value, (list, tuple)):
            return [
                np.asarray(d, dtype=float).reshape(-1, 2)
                for d in value
            ]

        if not isinstance(value, str):
            raise ValueError(
                f"Unexpected diagrams type: {type(value)}"
            )

        matches = re.findall(
            r"array\(\s*(\[\[.*?\]\])\s*"
            r"(?:,\s*dtype\s*=\s*[^)]+)?\)",
            value,
            flags=re.DOTALL,
        )

        if not matches:
            raise ValueError(
                "Could not parse persistence diagrams "
                "from the 'diagrams' column."
            )

        diagrams = []

        for match in matches:
            tokens = re.findall(
                r"[-+]?(?:\d+\.?\d*|\.\d+)"
                r"(?:[eE][-+]?\d+)?|[-+]?(?:inf|nan)\b",
                match,
                flags=re.IGNORECASE,
            )

            values = np.asarray(
                [float(token) for token in tokens],
                dtype=float,
            )

            if values.size % 2:
                raise ValueError(
                    "Invalid number of birth/death coordinates."
                )

            diagrams.append(values.reshape(-1, 2))

        return diagrams

    # ----------------------------------------------------------
    # Collect sampled diagrams at every layer
    # ----------------------------------------------------------

    correct_by_layer = []
    incorrect_by_layer = []
    all_diagrams = []

    for layer in range(last_layer + 1):

        correct_df, incorrect_df = topo.rand_sample(
            model,
            dataset,
            rand=rand,
            n=n,
            layer=layer,
        )

        def collect(df):
            samples = []

            for value in df["diagrams"]:
                diagrams = parse_diagrams(value)
                samples.append(diagrams)
                all_diagrams.extend(diagrams)

            return samples

        correct_by_layer.append(collect(correct_df))
        incorrect_by_layer.append(collect(incorrect_df))

    # ----------------------------------------------------------
    # Determine filtration range
    # ----------------------------------------------------------

    finite_deaths = []

    for dgm in all_diagrams:
        if len(dgm) == 0:
            continue

        finite = dgm[
            np.isfinite(dgm).all(axis=1)
        ]

        if len(finite):
            finite_deaths.extend(finite[:, 1].tolist())

        births = dgm[:, 0]
        finite_births = births[np.isfinite(births)]

        if len(finite_births):
            finite_deaths.extend(finite_births.tolist())

    if max_filtration is None:
        if not finite_deaths:
            raise ValueError(
                "No finite filtration coordinates found."
            )
        max_filtration = max(finite_deaths)

    if max_filtration <= 0:
        raise ValueError("max_filtration must be positive.")

    # ----------------------------------------------------------
    # Plot intervals
    # ----------------------------------------------------------

    cmap = plt.get_cmap("tab10")

    def plot_group(ax, data_by_layer, title):
        plotted_dims = set()

        # Small vertical offsets distinguish sampled examples
        # within the same network layer.
        max_samples = max(
            (len(samples) for samples in data_by_layer),
            default=1,
        )
        band = 0.72
        sample_step = band / max(max_samples, 1)

        for layer, samples in enumerate(data_by_layer):

            for sample_idx, diagrams in enumerate(samples):

                y_center = (
                    layer
                    - band / 2
                    + (sample_idx + 0.5) * sample_step
                )

                for dim, dgm in enumerate(diagrams):

                    if len(dgm) == 0:
                        continue

                    # Keep valid birth/death intervals.
                    dgm = dgm[
                        np.isfinite(dgm[:, 0])
                        & ~np.isnan(dgm[:, 1])
                        & (dgm[:, 1] > dgm[:, 0])
                    ]

                    if len(dgm) == 0:
                        continue

                    # Optional limit: retain the longest intervals.
                    if max_intervals_per_dim is not None:
                        persistence = dgm[:, 1] - dgm[:, 0]

                        keep = np.argsort(persistence)[
                            -max_intervals_per_dim:
                        ]

                        dgm = dgm[keep]

                    color = cmap(dim % 10)
                    plotted_dims.add(dim)

                    for birth, death in dgm:

                        # Clip infinite or out-of-range deaths.
                        death = min(death, max_filtration)

                        if birth >= max_filtration:
                            continue

                        ax.hlines(
                            y=y_center,
                            xmin=birth,
                            xmax=death,
                            color=color,
                            linewidth=linewidth,
                            alpha=alpha,
                        )

        ax.set_xlim(0, max_filtration)
        ax.set_ylim(-0.5, last_layer + 0.5)
        ax.set_yticks(range(last_layer + 1))
        ax.set_xlabel("Filtration parameter")
        ax.set_ylabel("Network layer")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)

        handles = [
            Line2D(
                [0], [0],
                color=cmap(dim % 10),
                lw=2.5,
                label=f"H{dim}",
            )
            for dim in sorted(plotted_dims)
        ]

        if handles:
            ax.legend(
                handles=handles,
                title="Homology dimension",
                loc="upper right",
                fontsize=8,
            )

    fig, axes = plt.subplots(
        1, 2,
        figsize=figsize,
        sharey=True,
    )

    plot_group(
        axes[0],
        correct_by_layer,
        "Correct examples",
    )

    plot_group(
        axes[1],
        incorrect_by_layer,
        "Incorrect examples",
    )

    fig.suptitle(
        "Persistence Barcode Waterfall Across Network Layers",
        fontsize=15,
    )

    plt.tight_layout()
    plt.show()

    return {
        "correct_diagrams": correct_by_layer,
        "incorrect_diagrams": incorrect_by_layer,
        "max_filtration": max_filtration,
    }

# def betti_curves_across_layers(
#     model,
#     dataset,
#     dim=0,
#     n=100,
#     rand=8,
#     num_steps=100,
#     max_filtration=None,
#     figsize=(13, 6),
#     average=True,
#     mode=""
# ):
#     """
#     Calculate Betti curves across network layers and plot heatmaps.

#     X-axis: Filtration parameter epsilon
#     Y-axis: Network layer
#     Color: Mean Betti number across sampled examples

#     dim=0: H0 (connected components)
#     dim=1: H1 (loops)
#     dim=2: H2 (voids)

#     Reads birth/death diagrams from the CSV 'diagrams' column.
#     Existing functions are not modified.

#     average=True:
#         Average Betti curves across examples in each layer.

#     average=False:
#         Sum Betti curves across examples in each layer.
#     """

#     last_layer = model[3]

#     correct_by_layer = []
#     incorrect_by_layer = []
#     all_diagrams = []

#     # ----------------------------------------------------------
#     # Collect diagrams for every layer
#     # ----------------------------------------------------------

#     for layer in range(last_layer + 1):

#         correct_df, incorrect_df = topo.rand_sample(
#             model,
#             dataset,
#             rand=rand,
#             n=n,
#             layer=layer,
#             mode=mode
#         )

#         def collect(df):
#             samples = []

#             for value in df["diagrams"]:
#                 diagrams = parse_diagrams(value)
#                 samples.append(diagrams)
#                 all_diagrams.extend(diagrams)

#             return samples

#         correct_by_layer.append(collect(correct_df))
#         incorrect_by_layer.append(collect(incorrect_df))

#     # ----------------------------------------------------------
#     # Establish a shared filtration grid
#     # ----------------------------------------------------------

#     finite_coordinates = []

#     for diagrams in all_diagrams:
#         dgm = np.asarray(diagrams, dtype=float)

#         # Skip empty or malformed diagrams
#         if dgm.size == 0:
#             continue

#         # Ensure diagram has shape (N, 2)
#         if dgm.ndim != 2 or dgm.shape[1] != 2:
#             continue

#         births = dgm[:, 0]
#         deaths = dgm[:, 1]

#         finite_births = births[np.isfinite(births)]
#         finite_deaths = deaths[np.isfinite(deaths)]

#         finite_coordinates.extend(finite_births.tolist())
#         finite_coordinates.extend(finite_deaths.tolist())

#     if not finite_coordinates:
#         raise ValueError(
#             "No valid birth/death coordinates found in the diagrams."
#         )

#     if max_filtration is None:
#         max_filtration = max(finite_coordinates)

#     if max_filtration <= 0:
#         max_filtration = 1.0

#     epsilon = np.linspace(
#         0,
#         max_filtration,
#         num_steps,
#     )

#     # ----------------------------------------------------------
#     # Calculate Betti curves
#     # ----------------------------------------------------------

#     def betti_curve(diagrams):
#         """
#         diagrams is a list of dimension-specific diagrams,
#         one per sampled example.
#         """

#         curves = []

#         for sample_diagrams in diagrams:

#             # Missing requested dimension means Betti = 0.
#             if dim >= len(sample_diagrams):
#                 curves.append(
#                     np.zeros(num_steps, dtype=float)
#                 )
#                 continue

#             dgm = np.asarray(
#                 sample_diagrams[dim],
#                 dtype=float,
#             ).reshape(-1, 2)

#             # Remove invalid births, NaN deaths, and intervals
#             # that do not have positive lifetime.
#             valid = (
#                 np.isfinite(dgm[:, 0])
#                 & ~np.isnan(dgm[:, 1])
#                 & (dgm[:, 1] > dgm[:, 0])
#             )

#             dgm = dgm[valid]

#             if len(dgm) == 0:
#                 curves.append(
#                     np.zeros(num_steps, dtype=float)
#                 )
#                 continue

#             # Count intervals alive at each epsilon:
#             # birth <= epsilon < death.
#             alive = (
#                 (dgm[:, 0, None] <= epsilon[None, :])
#                 & (epsilon[None, :] < dgm[:, 1, None])
#             )

#             curve = alive.sum(axis=0).astype(float)
#             curves.append(curve)

#         return curves

#     # ----------------------------------------------------------
#     # Build layer x epsilon matrices
#     # ----------------------------------------------------------

#     def make_matrix(data_by_layer):
#         matrix = np.zeros(
#             (last_layer + 1, num_steps),
#             dtype=float,
#         )

#         for layer, samples in enumerate(data_by_layer):

#             curves = betti_curve(samples)

#             if curves:
#                 curves = np.asarray(curves)

#                 if average:
#                     matrix[layer] = curves.mean(axis=0)
#                 else:
#                     matrix[layer] = curves.sum(axis=0)

#         return matrix

#     correct_matrix = make_matrix(correct_by_layer)
#     incorrect_matrix = make_matrix(incorrect_by_layer)

#     # ----------------------------------------------------------
#     # Plot heatmaps
#     # ----------------------------------------------------------

#     fig, axes = plt.subplots(
#         1, 2,
#         figsize=figsize,
#         sharey=True,
#     )

#     extent = [
#         epsilon[0],
#         epsilon[-1],
#         -0.5,
#         last_layer + 0.5,
#     ]

#     color_label = (
#         "Mean Betti number"
#         if average
#         else "Total Betti number across samples"
#     )

#     im1 = axes[0].imshow(
#         correct_matrix,
#         aspect="auto",
#         origin="lower",
#         extent=extent,
#         cmap="Blues",
#         interpolation="nearest",
#     )

#     axes[0].set_title("Correct examples")
#     axes[0].set_xlabel("Filtration parameter ε")
#     axes[0].set_ylabel("Network layer")

#     fig.colorbar(
#         im1,
#         ax=axes[0],
#         label=color_label,
#     )

#     im2 = axes[1].imshow(
#         incorrect_matrix,
#         aspect="auto",
#         origin="lower",
#         extent=extent,
#         cmap="Reds",
#         interpolation="nearest",
#     )

#     axes[1].set_title("Incorrect examples")
#     axes[1].set_xlabel("Filtration parameter ε")

#     fig.colorbar(
#         im2,
#         ax=axes[1],
#         label=color_label,
#     )

#     for ax in axes:
#         ax.set_yticks(range(last_layer + 1))

#     fig.suptitle(
#         f"Betti Curves Across Layers — H{dim}",
#         fontsize=15,
#     )

#     plt.tight_layout()
#     plt.show()

#     return {
#         "epsilon": epsilon,
#         "correct_matrix": correct_matrix,
#         "incorrect_matrix": incorrect_matrix,
#         "correct_diagrams": correct_by_layer,
#         "incorrect_diagrams": incorrect_by_layer,
#     }

def betti_curves_across_layers(
    model,
    dataset,
    dim=0,
    n=100,
    rand=8,
    num_steps=100,
    max_filtration=None,
    figsize=(18, 6),  # Expanded width to comfortably fit 3 subplots
    average=True,
    mode=""
):
    """
    Calculate Betti curves across network layers and plot heatmaps for
    correct examples, incorrect examples, and their difference.

    X-axis: Filtration parameter epsilon
    Y-axis: Network layer
    Color: Mean Betti number across sampled examples (or difference)

    dim=0: H0 (connected components)
    dim=1: H1 (loops)
    dim=2: H2 (voids)

    Reads birth/death diagrams from the CSV 'diagrams' column.
    Existing functions are not modified.

    average=True:
        Average Betti curves across examples in each layer.

    average=False:
        Sum Betti curves across examples in each layer.
    """

    last_layer = model[3]

    correct_by_layer = []
    incorrect_by_layer = []
    all_diagrams = []

    # ----------------------------------------------------------
    # Collect diagrams for every layer
    # ----------------------------------------------------------

    for layer in range(last_layer + 1):

        correct_df, incorrect_df = topo.rand_sample(
            model,
            dataset,
            rand=rand,
            n=n,
            layer=layer,
            mode=mode
        )

        def collect(df):
            samples = []

            for value in df["diagrams"]:
                diagrams = parse_diagrams(value)
                samples.append(diagrams)
                all_diagrams.extend(diagrams)

            return samples

        correct_by_layer.append(collect(correct_df))
        incorrect_by_layer.append(collect(incorrect_df))

    # ----------------------------------------------------------
    # Establish a shared filtration grid
    # ----------------------------------------------------------

    finite_coordinates = []

    for diagrams in all_diagrams:
        dgm = np.asarray(diagrams, dtype=float)

        # Skip empty or malformed diagrams
        if dgm.size == 0:
            continue

        # Ensure diagram has shape (N, 2)
        if dgm.ndim != 2 or dgm.shape[1] != 2:
            continue

        births = dgm[:, 0]
        deaths = dgm[:, 1]

        finite_births = births[np.isfinite(births)]
        finite_deaths = deaths[np.isfinite(deaths)]

        finite_coordinates.extend(finite_births.tolist())
        finite_coordinates.extend(finite_deaths.tolist())

    if not finite_coordinates:
        raise ValueError(
            "No valid birth/death coordinates found in the diagrams."
        )

    if max_filtration is None:
        max_filtration = max(finite_coordinates)

    if max_filtration <= 0:
        max_filtration = 1.0

    epsilon = np.linspace(
        0,
        max_filtration,
        num_steps,
    )

    # ----------------------------------------------------------
    # Calculate Betti curves
    # ----------------------------------------------------------

    def betti_curve(diagrams):
        """
        diagrams is a list of dimension-specific diagrams,
        one per sampled example.
        """

        curves = []

        for sample_diagrams in diagrams:

            # Missing requested dimension means Betti = 0.
            if dim >= len(sample_diagrams):
                curves.append(
                    np.zeros(num_steps, dtype=float)
                )
                continue

            dgm = np.asarray(
                sample_diagrams[dim],
                dtype=float,
            ).reshape(-1, 2)

            # Remove invalid births, NaN deaths, and intervals
            # that do not have positive lifetime.
            valid = (
                np.isfinite(dgm[:, 0])
                & ~np.isnan(dgm[:, 1])
                & (dgm[:, 1] > dgm[:, 0])
            )

            dgm = dgm[valid]

            if len(dgm) == 0:
                curves.append(
                    np.zeros(num_steps, dtype=float)
                )
                continue

            # Count intervals alive at each epsilon:
            # birth <= epsilon < death.
            alive = (
                (dgm[:, 0, None] <= epsilon[None, :])
                & (epsilon[None, :] < dgm[:, 1, None])
            )

            curve = alive.sum(axis=0).astype(float)
            curves.append(curve)

        return curves

    # ----------------------------------------------------------
    # Build layer x epsilon matrices
    # ----------------------------------------------------------

    def make_matrix(data_by_layer):
        matrix = np.zeros(
            (last_layer + 1, num_steps),
            dtype=float,
        )

        for layer, samples in enumerate(data_by_layer):

            curves = betti_curve(samples)

            if curves:
                curves = np.asarray(curves)

                if average:
                    matrix[layer] = curves.mean(axis=0)
                else:
                    matrix[layer] = curves.sum(axis=0)

        return matrix

    correct_matrix = make_matrix(correct_by_layer)
    incorrect_matrix = make_matrix(incorrect_by_layer)
    
    # Calculate difference matrix (Correct minus Incorrect)
    difference_matrix = correct_matrix - incorrect_matrix

    # ----------------------------------------------------------
    # Plot heatmaps
    # ----------------------------------------------------------

    fig, axes = plt.subplots(
        1, 3,
        figsize=figsize,
        sharey=True,
    )

    extent = [
        epsilon[0],
        epsilon[-1],
        -0.5,
        last_layer + 0.5,
    ]

    color_label = (
        "Mean Betti number"
        if average
        else "Total Betti number across samples"
    )

    # 1. Correct examples heatmap
    im1 = axes[0].imshow(
        correct_matrix,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="Blues",
        interpolation="nearest",
    )
    axes[0].set_title("Correct examples")
    axes[0].set_xlabel("Filtration parameter ε")
    axes[0].set_ylabel("Network layer")
    fig.colorbar(im1, ax=axes[0], label=color_label)

    # 2. Incorrect examples heatmap
    im2 = axes[1].imshow(
        incorrect_matrix,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="Reds",
        interpolation="nearest",
    )
    axes[1].set_title("Incorrect examples")
    axes[1].set_xlabel("Filtration parameter ε")
    fig.colorbar(im2, ax=axes[1], label=color_label)

    # 3. Difference heatmap (Correct - Incorrect)
    # Using a symmetric diverging colormap centered at 0
    vmax = np.max(np.abs(difference_matrix)) or 1.0
    im3 = axes[2].imshow(
        difference_matrix,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="coolwarm",
        vmin=-vmax,
        vmax=vmax,
        interpolation="nearest",
    )
    axes[2].set_title("Difference (Correct - Incorrect)")
    axes[2].set_xlabel("Filtration parameter ε")
    fig.colorbar(im3, ax=axes[2], label="Difference in Betti number")

    for ax in axes:
        ax.set_yticks(range(last_layer + 1))

    fig.suptitle(
        f"Betti Curves Across Layers — H{dim}",
        fontsize=15,
    )

    plt.tight_layout()
    plt.show()

    return {
        "epsilon": epsilon,
        "correct_matrix": correct_matrix,
        "incorrect_matrix": incorrect_matrix,
        "difference_matrix": difference_matrix,
        "correct_diagrams": correct_by_layer,
        "incorrect_diagrams": incorrect_by_layer,
    }


def persistence_distance_across_layers(
    model,
    dataset,
    dim=0,
    n=100,
    n_compare=10,
    rand=8,
    figsize=(16, 7),
    max_filtration=None,
):
    """
    Plot separate pairwise Wasserstein distance heatmaps
    for correct and incorrect examples across network layers.
    """

    num_layers = model[3] + 1
    rng = np.random.default_rng(rand)

    # ----------------------------------------------------------
    # Parse serialized diagrams from CSV
    # ----------------------------------------------------------

    def parse_diagrams(value):
        if not isinstance(value, str):
            if isinstance(value, (list, tuple)):
                return [
                    np.asarray(d, dtype=float).reshape(-1, 2)
                    for d in value
                ]
            raise ValueError(
                f"Unexpected diagrams type: {type(value)}"
            )

        matches = re.findall(
            r"array\(\s*(\[\[.*?\]\])\s*"
            r"(?:,\s*dtype\s*=\s*[^)]+)?\)",
            value,
            flags=re.DOTALL,
        )

        diagrams = []

        for match in matches:
            tokens = re.findall(
                r"[-+]?(?:\d+\.?\d*|\.\d+)"
                r"(?:[eE][-+]?\d+)?|[-+]?(?:inf|nan)\b",
                match,
                flags=re.IGNORECASE,
            )

            values = np.asarray(
                [float(token) for token in tokens],
                dtype=float,
            )

            if values.size % 2 == 0:
                diagrams.append(values.reshape(-1, 2))

        return diagrams

    # ----------------------------------------------------------
    # Clean diagrams
    # ----------------------------------------------------------

    def clean_diagram(dgm):
        dgm = np.asarray(dgm, dtype=float)

        if dgm.size == 0 or dgm.ndim != 2 or dgm.shape[1] != 2:
            return np.empty((0, 2), dtype=float)

        valid = (
            np.isfinite(dgm).all(axis=1)
            & (dgm[:, 1] > dgm[:, 0])
        )

        dgm = dgm[valid]

        if max_filtration is not None:
            dgm = dgm[dgm[:, 0] < max_filtration].copy()
            dgm[:, 1] = np.minimum(dgm[:, 1], max_filtration)
            dgm = dgm[dgm[:, 1] > dgm[:, 0]]

        return dgm

    # ----------------------------------------------------------
    # Collect correct and incorrect diagrams at each layer
    # ----------------------------------------------------------

    correct_by_layer = []
    incorrect_by_layer = []

    for layer in range(num_layers):
        correct_df, incorrect_df = topo.rand_sample(
            model,
            dataset,
            rand=rand,
            n=n,
            layer=layer,
        )

        def collect(df):
            result = []

            for value in df["diagrams"]:
                parsed = parse_diagrams(value)

                if dim < len(parsed):
                    result.append(clean_diagram(parsed[dim]))
                else:
                    result.append(np.empty((0, 2)))

            return result

        correct_by_layer.append(collect(correct_df))
        incorrect_by_layer.append(collect(incorrect_df))

    # ----------------------------------------------------------
    # Calculate distance matrix for one group
    # ----------------------------------------------------------

    def calculate_matrix(diagrams_by_layer):
        matrix = np.zeros(
            (num_layers, num_layers),
            dtype=float,
        )

        sampled = []

        for diagrams in diagrams_by_layer:
            count = min(n_compare, len(diagrams))

            if count == 0:
                sampled.append([])
                continue

            indices = rng.choice(
                len(diagrams),
                size=count,
                replace=False,
            )

            sampled.append([diagrams[i] for i in indices])

        for i in range(num_layers):
            for j in range(i + 1, num_layers):
                distances = [
                    wasserstein(a, b)
                    for a in sampled[i]
                    for b in sampled[j]
                ]

                distance = np.mean(distances) if distances else np.nan

                matrix[i, j] = distance
                matrix[j, i] = distance

        return matrix

    correct_matrix = calculate_matrix(correct_by_layer)
    incorrect_matrix = calculate_matrix(incorrect_by_layer)

    # ----------------------------------------------------------
    # Plot side-by-side heatmaps
    # ----------------------------------------------------------

    fig, axes = plt.subplots(
        1, 2,
        figsize=figsize,
    )

    matrices = [
        (correct_matrix, "Correct examples", "Blues"),
        (incorrect_matrix, "Incorrect examples", "Reds"),
    ]

    for ax, (matrix, title, cmap) in zip(axes, matrices):
        im = ax.imshow(
            matrix,
            origin="lower",
            aspect="equal",
            cmap=cmap,
            interpolation="nearest",
        )

        ax.set_title(f"{title} — H{dim}")
        ax.set_xlabel("Layer j")
        ax.set_ylabel("Layer i")
        ax.set_xticks(range(num_layers))
        ax.set_yticks(range(num_layers))

        fig.colorbar(
            im,
            ax=ax,
            label="Mean Wasserstein distance",
        )

    fig.suptitle("Persistence Distance Across Layers")
    plt.tight_layout()
    plt.show()

    return {
        "correct_matrix": correct_matrix,
        "incorrect_matrix": incorrect_matrix,
        "correct_diagrams": correct_by_layer,
        "incorrect_diagrams": incorrect_by_layer,
    }

def accuracy_summary(model, datasets, title=None, layer=0, dim=0, mode=""):
    data = {}
    for dataset in datasets:
        df = pd.read_csv(f'/Users/kimlopez/TDA_RI/TDA_reason-interpret/{model[2]}/{model[2]}_{dataset[0]}_tda_{layer}{mode}.csv')
        accuracy = df['correctness'].value_counts(normalize=True)[True]
        mean = df[f"Num_{dim}dim"].mean()
        
        data[f"{dataset[0]}"] = (accuracy, mean)

    colors = {"hellaswag": "red", "mmlu_law": "green", "mmlu_math": "blue",
              "mmlu_misc": "orange", "mmlu_moral": "purple", "mmlu_psych": "pink",
              "mcqa": "yellow"}

    fig, ax = plt.subplots(figsize=(6, 4.5))

    # Extract x (h0 mean) and y (accuracy) values for LOBF & correlation
    x_vals = []
    y_vals = []

    for dataset, (accuracy, h0) in data.items():
        x_vals.append(h0)
        y_vals.append(accuracy)
        
        ax.scatter(h0, accuracy,
                   color=colors.get(dataset, "black"),
                   label=dataset, s=35)

        # Label each point
        ax.annotate(
            dataset,
            (h0, accuracy),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

    # Convert to numpy arrays
    x_arr = np.array(x_vals)
    y_arr = np.array(y_vals)

    # 1. Line of Best Fit (LOBF) using NumPy polyfit (degree 1)
    m, b = np.polyfit(x_arr, y_arr, 1)
    x_line = np.linspace(x_arr.min(), x_arr.max(), 100)
    y_line = m * x_line + b
    
    ax.plot(x_line, y_line, color="gray", linestyle="--", linewidth=1.5)
            # label=f"LOBF: y = {m:.3f}x + {b:.2f}")

    # 2. R value (Pearson correlation coefficient)
    r_val = np.corrcoef(x_arr, y_arr)[0, 1]

    # 3. Strength of correlation description
    abs_r = abs(r_val)
    if abs_r >= 0.7:
        strength = "Strong"
    elif abs_r >= 0.4:
        strength = "Moderate"
    elif abs_r >= 0.2:
        strength = "Weak"
    else:
        strength = "Very weak / None"

    ax.set_ylim(0, 1)
    ax.set_xlabel(f"Average h{dim} value")
    ax.set_ylabel("Accuracy")

    # Combine user title with correlation info
    title_text = title if title else "Accuracy vs. Average h0"
    ax.set_title(f"{title_text} r = {r_val:.3f})", fontsize=9)

    ax.legend(loc="upper right", fontsize=7)
    ax.grid(False)
    plt.tight_layout()
    plt.show()


def mean_across_layers(model, datasets, title=None, num_layers=32, dim=0, mode=""):
    layers=range(num_layers + 1)
    colors = {"hellaswag": "red", "mmlu_law": "green", "mmlu_math": "blue",
              "mmlu_misc": "orange", "mmlu_moral": "purple", "mmlu_psych": "pink",
              "mcqa": "yellow"}

    fig, ax = plt.subplots(figsize=(8, 5))

    for dataset in datasets:
        dataset_name = dataset[0]
        layer_vals = []
        mean_vals = []
        
        for layer in layers:
            try:
                file_path = f'/Users/kimlopez/TDA_RI/TDA_reason-interpret/{model[2]}/{model[2]}_{dataset_name}_tda_{layer}{mode}.csv'
                df = pd.read_csv(file_path)
                mean = df[f"Num_{dim}dim"].mean()
                
                layer_vals.append(layer)
                mean_vals.append(mean)
            except FileNotFoundError:
                # Skip layers that don't have a corresponding CSV file
                print(f"MISSING: Layer {layer} for {dataset_name}")
                continue

        # Plot a colored line with markers for each dataset across layers
        if layer_vals:
            ax.plot(
                layer_vals, 
                mean_vals, 
                color=colors.get(dataset_name, "black"),
                marker='o',
                linewidth=1.5,
                markersize=4,
                label=dataset_name
            )

    ax.set_xlabel("Layer")
    ax.set_ylabel(f"Average h{dim} value (Mean)")
    
    title_text = title if title else f"Average h{dim} Value Across Layers"
    ax.set_title(title_text, fontsize=10)

    ax.legend(loc="upper right", fontsize=7)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


def contour_overlay_across_layers(
    model,
    dataset,
    mode="",
    dim=1,
    n=100,
    rand=8,
    figsize=(20, 16),
    contour_levels=8,
    point_size=20,
    llm_layers=None,
    ncols=4
):
    """
    Persistence diagram contour overlay across LLM layers 
    by pooling random samples (n=100) per layer.

    IMPORTANT:
        Correct = BLUE
        Incorrect = RED

    x-axis = Birth
    y-axis = Death
    """

    if llm_layers is None:
        llm_layers = model[3]

    # ==========================================================================
    # 1. Collect and pool (birth, death) points across layers using topo.rand_sample
    # ==========================================================================
    layer_finite_correct = []
    layer_finite_incorrect = []
    all_finite_points = []

    for layer in range(llm_layers + 1):
        correct_df, incorrect_df = topo.rand_sample(
            model,
            dataset,
            rand=rand,
            n=n,
            layer=layer,
            mode=mode
        )

        def extract_birth_death(df):
            points = []
            for value in df["diagrams"]:
                diagrams = parse_diagrams(value)
                if dim < len(diagrams) and len(diagrams[dim]) > 0:
                    dgm = np.asarray(diagrams[dim], dtype=float)
                    finite_mask = np.isfinite(dgm).all(axis=1)
                    if finite_mask.any():
                        points.extend(dgm[finite_mask].tolist())
            return np.asarray(points, dtype=float) if points else np.empty((0, 2))

        finite_correct = extract_birth_death(correct_df)
        finite_incorrect = extract_birth_death(incorrect_df)

        layer_finite_correct.append(finite_correct)
        layer_finite_incorrect.append(finite_incorrect)

        if len(finite_correct) > 0:
            all_finite_points.append(finite_correct)
        if len(finite_incorrect) > 0:
            all_finite_points.append(finite_incorrect)

    # ==========================================================================
    # 2. Determine global axis limits for consistent scaling across layers
    # ==========================================================================
    if all_finite_points:
        all_points = np.vstack(all_finite_points)
        xmin, xmax = all_points[:, 0].min(), all_points[:, 0].max()
        ymin, ymax = all_points[:, 1].min(), all_points[:, 1].max()

        x_pad = max((xmax - xmin) * 0.10, 0.001)
        y_pad = max((ymax - ymin) * 0.10, 0.001)

        xlim = (xmin - x_pad, xmax + x_pad)
        ylim = (ymin - y_pad, ymax + y_pad)
    else:
        xlim = (0, 1)
        ylim = (0, 1)
        print(f"⚠ No finite points found across layers for h{dim}.")

    # ==========================================================================
    # 3. Figure Setup (Grid of subplots for layers)
    # ==========================================================================
    total_layers = llm_layers + 1
    nrows = (total_layers + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, sharex=True, sharey=True)
    axes = np.atleast_1d(axes).flatten()

    diag_min = min(xlim[0], ylim[0])
    diag_max = max(xlim[1], ylim[1])

    for layer in range(total_layers):
        
        # ##== DEBUG ==##
        # c = layer_finite_correct[layer]
        # ic = layer_finite_incorrect[layer]

        # print(f"\nLayer {layer}")

        # print("Correct:", len(c))
        # if len(c):
        #     print("  Birth range:", c[:, 0].min(), c[:, 0].max())
        #     print("  Death range:", c[:, 1].min(), c[:, 1].max())
        #     print("  Unique points:", len(np.unique(c, axis=0)))

        # print("Incorrect:", len(ic))
        # if len(ic):
        #     print("  Birth range:", ic[:, 0].min(), ic[:, 0].max())
        #     print("  Death range:", ic[:, 1].min(), ic[:, 1].max())
        #     print("  Unique points:", len(np.unique(ic, axis=0)))
        # ##== END ==##
        
        ax = axes[layer]
        finite_correct = layer_finite_correct[layer]
        finite_incorrect = layer_finite_incorrect[layer]

        # ------------------------------------------------------------------
        # CORRECT KDE & Points
        # ------------------------------------------------------------------
        if len(finite_correct) >= 3:
            X, Y, Z_correct = cont.compute_kde_2d(finite_correct, xlim, ylim)
            if Z_correct.max() > 0:
                ax.contourf(X, Y, Z_correct, levels=contour_levels, cmap="Blues", alpha=0.45)
                ax.contour(X, Y, Z_correct, levels=contour_levels, colors="blue", linewidths=1, alpha=0.8)

        if len(finite_correct) > 0:
            ax.scatter(
                finite_correct[:, 0],
                finite_correct[:, 1],
                c="darkblue",
                s=point_size,
                alpha=0.6,
                marker="^",
                edgecolors="white",
                linewidths=0.5,
                label="Correct" if layer == 0 else "",
                zorder=5
            )

        # ------------------------------------------------------------------
        # INCORRECT KDE & Points
        # ------------------------------------------------------------------
        if len(finite_incorrect) >= 3:
            X, Y, Z_incorrect = cont.compute_kde_2d(finite_incorrect, xlim, ylim)
            if Z_incorrect.max() > 0:
                ax.contourf(X, Y, Z_incorrect, levels=contour_levels, cmap="Reds", alpha=0.45)
                ax.contour(X, Y, Z_incorrect, levels=contour_levels, colors="red", linewidths=1, alpha=0.8)

        if len(finite_incorrect) > 0:
            ax.scatter(
                finite_incorrect[:, 0],
                finite_incorrect[:, 1],
                c="darkred",
                s=point_size,
                alpha=0.6,
                marker="o",
                edgecolors="white",
                linewidths=0.5,
                label="Incorrect" if layer == 0 else "",
                zorder=5
            )

        # ------------------------------------------------------------------
        # Diagonal Line (Birth = Death)
        # ------------------------------------------------------------------
        ax.plot(
            [diag_min, diag_max],
            [diag_min, diag_max],
            color="gray",
            linestyle="--",
            linewidth=1.2,
            alpha=0.6,
            label="Birth = Death" if layer == 0 else "",
            zorder=4
        )

        # ------------------------------------------------------------------
        # Subplot Formatting
        # ------------------------------------------------------------------
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(f"Layer {layer}", fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)

        if layer == 0:
            ax.legend(loc="lower right", fontsize=8)

    # Hide unused subplots
    for idx in range(total_layers, len(axes)):
        fig.delaxes(axes[idx])

    fig.supxlabel("Birth", fontsize=12)
    fig.supylabel("Death", fontsize=12)
    fig.suptitle(
        f"Persistence Diagram Contour Overlays Across Layers ({model[2]}, {dataset[0]}, h{dim})",
        fontsize=16,
        fontweight="bold",
        y=0.98
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


# def contour_overlay_across_layers(
#     model,
#     dataset,
#     mode="",
#     dim=1,
#     n=100,
#     rand=8,
#     figsize=(20, 16),
#     contour_levels=8,
#     point_size=20,
#     llm_layers=None,
#     ncols=4
# ):
#     """
#     Persistence diagram contour overlay across LLM layers.

#     Correct = BLUE
#     Incorrect = RED

#     KDE density scales are shared across ALL layers
#     and each class has a shared colorbar.
#     """

#     import numpy as np
#     import matplotlib.pyplot as plt
#     from matplotlib.colors import Normalize
#     from matplotlib.cm import ScalarMappable

#     if llm_layers is None:
#         llm_layers = model[3]

#     # ============================================================
#     # 1. Collect persistence points across layers
#     # ============================================================

#     layer_finite_correct = []
#     layer_finite_incorrect = []
#     all_finite_points = []

#     for layer in range(llm_layers + 1):

#         correct_df, incorrect_df = topo.rand_sample(
#             model,
#             dataset,
#             rand=rand,
#             n=n,
#             layer=layer,
#             mode=mode
#         )

#         def extract_birth_death(df):
#             points = []

#             for value in df["diagrams"]:
#                 diagrams = parse_diagrams(value)

#                 if dim < len(diagrams) and len(diagrams[dim]) > 0:

#                     dgm = np.asarray(diagrams[dim], dtype=float)

#                     finite_mask = np.isfinite(dgm).all(axis=1)

#                     if finite_mask.any():
#                         points.extend(dgm[finite_mask].tolist())

#             return (
#                 np.asarray(points, dtype=float)
#                 if points else np.empty((0, 2))
#             )

#         finite_correct = extract_birth_death(correct_df)
#         finite_incorrect = extract_birth_death(incorrect_df)

#         layer_finite_correct.append(finite_correct)
#         layer_finite_incorrect.append(finite_incorrect)

#         if len(finite_correct) > 0:
#             all_finite_points.append(finite_correct)

#         if len(finite_incorrect) > 0:
#             all_finite_points.append(finite_incorrect)

#     # ============================================================
#     # 2. Global axis limits
#     # ============================================================

#     if all_finite_points:

#         all_points = np.vstack(all_finite_points)

#         xmin, xmax = all_points[:, 0].min(), all_points[:, 0].max()
#         ymin, ymax = all_points[:, 1].min(), all_points[:, 1].max()

#         x_pad = max((xmax - xmin) * 0.10, 0.001)
#         y_pad = max((ymax - ymin) * 0.10, 0.001)

#         xlim = (xmin - x_pad, xmax + x_pad)
#         ylim = (ymin - y_pad, ymax + y_pad)

#     else:
#         print("No finite points found.")
#         return

#     # ============================================================
#     # 3. Calculate KDE for ALL layers first
#     # ============================================================

#     layer_kde_correct = []
#     layer_kde_incorrect = []

#     global_max_density = 0.0

#     for layer in range(llm_layers + 1):

#         finite_correct = layer_finite_correct[layer]
#         finite_incorrect = layer_finite_incorrect[layer]

#         kde_correct = None
#         kde_incorrect = None

#         if len(finite_correct) >= 3:

#             X, Y, Z_correct = cont.compute_kde_2d(
#                 finite_correct, xlim, ylim
#             )

#             if np.isfinite(Z_correct).any() and Z_correct.max() > 0:

#                 kde_correct = (X, Y, Z_correct)

#                 global_max_density = max(
#                     global_max_density,
#                     float(np.nanmax(Z_correct))
#                 )

#         if len(finite_incorrect) >= 3:

#             X, Y, Z_incorrect = cont.compute_kde_2d(
#                 finite_incorrect, xlim, ylim
#             )

#             if np.isfinite(Z_incorrect).any() and Z_incorrect.max() > 0:

#                 kde_incorrect = (X, Y, Z_incorrect)

#                 global_max_density = max(
#                     global_max_density,
#                     float(np.nanmax(Z_incorrect))
#                 )

#         layer_kde_correct.append(kde_correct)
#         layer_kde_incorrect.append(kde_incorrect)

#     if global_max_density <= 0:
#         print("No valid KDE densities found.")
#         return

#     # ============================================================
#     # 4. SHARED KDE DENSITY SCALE
#     # ============================================================

#     # Both classes use the SAME absolute density scale.
#     density_levels = np.linspace(
#         0,
#         global_max_density,
#         contour_levels + 1
#     )

#     # Avoid drawing the zero-density contour.
#     fill_levels = density_levels[1:]

#     norm = Normalize(
#         vmin=0,
#         vmax=global_max_density
#     )

#     blue_cmap = plt.cm.Blues
#     red_cmap = plt.cm.Reds

#     # ============================================================
#     # 5. Figure setup
#     # ============================================================

#     total_layers = llm_layers + 1

#     nrows = (total_layers + ncols - 1) // ncols

#     fig, axes = plt.subplots(
#         nrows=nrows,
#         ncols=ncols,
#         figsize=figsize,
#         sharex=True,
#         sharey=True
#     )

#     axes = np.atleast_1d(axes).flatten()

#     diag_min = min(xlim[0], ylim[0])
#     diag_max = max(xlim[1], ylim[1])

#     # ============================================================
#     # 6. Plot each layer
#     # ============================================================

#     for layer in range(total_layers):

#         ax = axes[layer]

#         finite_correct = layer_finite_correct[layer]
#         finite_incorrect = layer_finite_incorrect[layer]

#         kde_correct = layer_kde_correct[layer]
#         kde_incorrect = layer_kde_incorrect[layer]

#         # --------------------------------------------------------
#         # CORRECT KDE (BLUE)
#         # --------------------------------------------------------

#         if kde_correct is not None:

#             X, Y, Z_correct = kde_correct

#             if np.nanmax(Z_correct) > fill_levels[0]:

#                 ax.contourf(
#                     X, Y, Z_correct,
#                     levels=fill_levels,
#                     cmap=blue_cmap,
#                     norm=norm,
#                     alpha=0.45,
#                     extend="max"
#                 )

#                 ax.contour(
#                     X, Y, Z_correct,
#                     levels=fill_levels,
#                     colors="blue",
#                     linewidths=0.8,
#                     alpha=0.8
#                 )

#         if len(finite_correct) > 0:

#             ax.scatter(
#                 finite_correct[:, 0],
#                 finite_correct[:, 1],
#                 c="darkblue",
#                 s=point_size,
#                 alpha=0.6,
#                 marker="^",
#                 edgecolors="white",
#                 linewidths=0.5,
#                 label="Correct" if layer == 0 else "",
#                 zorder=5
#             )

#         # --------------------------------------------------------
#         # INCORRECT KDE (RED)
#         # --------------------------------------------------------

#         if kde_incorrect is not None:

#             X, Y, Z_incorrect = kde_incorrect

#             if np.nanmax(Z_incorrect) > fill_levels[0]:

#                 ax.contourf(
#                     X, Y, Z_incorrect,
#                     levels=fill_levels,
#                     cmap=red_cmap,
#                     norm=norm,
#                     alpha=0.45,
#                     extend="max"
#                 )

#                 ax.contour(
#                     X, Y, Z_incorrect,
#                     levels=fill_levels,
#                     colors="red",
#                     linewidths=0.8,
#                     alpha=0.8
#                 )

#         if len(finite_incorrect) > 0:

#             ax.scatter(
#                 finite_incorrect[:, 0],
#                 finite_incorrect[:, 1],
#                 c="darkred",
#                 s=point_size,
#                 alpha=0.6,
#                 marker="o",
#                 edgecolors="white",
#                 linewidths=0.5,
#                 label="Incorrect" if layer == 0 else "",
#                 zorder=5
#             )

#         # --------------------------------------------------------
#         # DIAGONAL
#         # --------------------------------------------------------

#         ax.plot(
#             [diag_min, diag_max],
#             [diag_min, diag_max],
#             color="gray",
#             linestyle="--",
#             linewidth=1.2,
#             alpha=0.6,
#             label="Birth = Death" if layer == 0 else "",
#             zorder=4
#         )

#         # --------------------------------------------------------
#         # FORMATTING
#         # --------------------------------------------------------

#         ax.set_xlim(xlim)
#         ax.set_ylim(ylim)

#         ax.set_title(
#             f"Layer {layer}",
#             fontsize=11,
#             fontweight="bold"
#         )

#         ax.grid(True, alpha=0.3)

#         if layer == 0:
#             ax.legend(loc="lower right", fontsize=8)

#     # ============================================================
#     # 7. Hide unused axes
#     # ============================================================

#     for idx in range(total_layers, len(axes)):
#         fig.delaxes(axes[idx])

#     # ============================================================
#     # 8. Shared colorbars
#     # ============================================================

#     blue_sm = ScalarMappable(
#         norm=norm,
#         cmap=blue_cmap
#     )
#     blue_sm.set_array([])

#     red_sm = ScalarMappable(
#         norm=norm,
#         cmap=red_cmap
#     )
#     red_sm.set_array([])

#     # Reserve space on right for colorbars
#     fig.tight_layout(rect=[0, 0.04, 0.88, 0.94])

#     cbar_ax_blue = fig.add_axes([0.90, 0.55, 0.015, 0.30])
#     cbar_ax_red = fig.add_axes([0.90, 0.15, 0.015, 0.30])

#     cbar_blue = fig.colorbar(
#         blue_sm,
#         cax=cbar_ax_blue
#     )
#     cbar_blue.set_label(
#         "Correct KDE Density",
#         fontsize=10
#     )

#     cbar_red = fig.colorbar(
#         red_sm,
#         cax=cbar_ax_red
#     )
#     cbar_red.set_label(
#         "Incorrect KDE Density",
#         fontsize=10
#     )

#     # ============================================================
#     # 9. Global labels
#     # ============================================================

#     fig.supxlabel("Birth", fontsize=12)
#     fig.supylabel("Death", fontsize=12)

#     fig.suptitle(
#         f"Persistence Diagram Contour Overlays Across Layers "
#         f"({model[2]}, {dataset[0]}, h{dim})",
#         fontsize=16,
#         fontweight="bold",
#         y=0.98
#     )

#     plt.show()
