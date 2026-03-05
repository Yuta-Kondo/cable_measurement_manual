"""
Interactive Cable Analysis Tool for Actin Filaments

Comprehensive measurements:
- Width distribution (N samples with equal arc-length spacing)
- Curvature profile along centerline
- Heterogeneity metrics (local roughness, edge roughness)

Usage:
    python cable_analyzer.py              # Opens launcher to select image
    python cable_analyzer.py image.tif    # Direct load (optional)

Workflow:
1. Run the script → Select image from launcher
2. Click to trace cable edge boundary (RED)
3. Right-click to switch mode
4. Click to trace centerline (GREEN)
5. Press 'c' → Calculate all measurements
6. Press 'e' → Choose folder, exports PNG + CSVs

Controls:
    Left click  : Add point (only when toolbar zoom/pan is OFF)
    Right click : Switch between edge/centerline mode
    Zoom tip    : Click the zoom icon in the toolbar to zoom in; click it
                  again to exit zoom mode and resume adding points
    'u'         : Undo last point in current mode
    'c'         : Calculate all measurements
    'e'         : Export all (PNG + CSVs)
    'r'         : Reset all points
    'q'         : Quit

Outputs:
- {image}_analysis.png   : Multi-panel visualization
- {image}_data.csv       : Per-point measurements
- {image}_summary.csv    : Summary statistics
"""

import sys
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # More stable than the default macOS backend on resize
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image
from datetime import datetime
from scipy.interpolate import splprep, splev
from scipy.ndimage import uniform_filter1d
import csv
import os
import tkinter as tk
from tkinter import filedialog


class CableAnalyzer:
    """
    Interactive tool for comprehensive cable/filament analysis.

    Measures:
    - Width: perpendicular distance from centerline to edges
    - Curvature: local bending of centerline (κ = |x'y'' - y'x''| / (x'² + y'²)^(3/2))
    - Tortuosity: arc_length / end-to-end_distance
    - Heterogeneity: local width variation, edge roughness
    """

    def __init__(self, image_path, num_samples=100):
        self.image_path = image_path
        self.image_name = os.path.splitext(os.path.basename(image_path))[0]
        self.image = np.array(Image.open(image_path))
        self.num_samples = num_samples

        # User-defined points
        self.edge_points = []
        self.centerline_points = []
        self.current_mode = 'edge'

        # Computed data (per-point)
        self.sample_positions = None      # (N, 2) array of (x, y) on centerline
        self.arc_lengths = None           # (N,) cumulative arc length
        self.widths = None                # (N,) width at each point
        self.curvatures = None            # (N,) curvature at each point
        self.local_roughness = None       # (N,) local width std in sliding window
        self.width_lines = []             # [(p1, p2), ...] for visualization

        # Computed summary statistics
        self.summary = {}

        # Visualization
        self.fig = None
        self.ax_main = None
        self.results_computed = False

    # =========================================================================
    # INTERACTIVE UI
    # =========================================================================

    def run(self):
        """Start the interactive analysis tool."""
        self._print_instructions()

        self.fig, self.ax_main = plt.subplots(figsize=(14, 11))
        self._update_main_display()

        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)

        plt.show(block=False)
        while plt.fignum_exists(self.fig.number):
            try:
                plt.pause(0.05)
            except Exception:
                pass

    def _print_instructions(self):
        """Print usage instructions to console."""
        print("\n" + "=" * 65)
        print("  CABLE ANALYZER - Interactive Filament Analysis Tool")
        print("=" * 65)
        print(f"\n  Image: {self.image_path}")
        print(f"  Samples: {self.num_samples}")
        print("\n  WORKFLOW:")
        print("  1. LEFT CLICK to trace cable edge boundary (RED)")
        print("  2. RIGHT CLICK to switch to centerline mode")
        print("  3. LEFT CLICK to trace centerline (GREEN)")
        print("  4. Press 'c' to CALCULATE all measurements")
        print("  5. Press 'e' to EXPORT (PNG + CSV files)")
        print("\n  ZOOM TIP:")
        print("  Click the zoom icon in the toolbar to zoom in precisely,")
        print("  then click it again to exit zoom and resume adding points.")
        print("\n  KEYBOARD:")
        print("    'u' = Undo last point")
        print("    'c' = Calculate    'e' = Export    'r' = Reset    'q' = Quit")
        print("=" * 65 + "\n")

    def _on_click(self, event):
        """Handle mouse clicks."""
        if event.inaxes != self.ax_main:
            return
        if event.xdata is None or event.ydata is None:
            return
        # Ignore clicks when toolbar zoom or pan mode is active so zoom works normally
        try:
            if self.fig.canvas.toolbar is not None and self.fig.canvas.toolbar.mode != '':
                return
        except AttributeError:
            return

        if event.button == 1:  # Left click - add point
            x, y = event.xdata, event.ydata
            if self.current_mode == 'edge':
                self.edge_points.append([x, y])
                print(f"  Edge point added: ({x:.1f}, {y:.1f}) | Total: {len(self.edge_points)}")
            else:
                self.centerline_points.append([x, y])
                print(f"  Centerline point added: ({x:.1f}, {y:.1f}) | Total: {len(self.centerline_points)}")
            self._update_main_display()

        elif event.button == 3:  # Right click - switch mode
            self.current_mode = 'centerline' if self.current_mode == 'edge' else 'edge'
            mode_str = "CENTERLINE (GREEN)" if self.current_mode == 'centerline' else "EDGE (RED)"
            print(f"\n  >> Switched to: {mode_str}\n")
            self._update_main_display()

    def _on_key(self, event):
        """Handle keyboard events."""
        if event.key == 'u':
            self._undo_last()
        elif event.key == 'c':
            self._calculate_all()
        elif event.key == 'e':
            self._export_all()
        elif event.key == 'r':
            self._reset()
        elif event.key == 'q':
            print("\n  Quitting...")
            plt.close(self.fig)

    def _undo_last(self):
        """Remove the last point added in the current mode."""
        if self.current_mode == 'edge' and self.edge_points:
            removed = self.edge_points.pop()
            print(f"  Undo: Removed last edge point ({removed[0]:.1f}, {removed[1]:.1f}) | Edge points remaining: {len(self.edge_points)}")
        elif self.current_mode == 'centerline' and self.centerline_points:
            removed = self.centerline_points.pop()
            print(f"  Undo: Removed last centerline point ({removed[0]:.1f}, {removed[1]:.1f}) | Centerline points remaining: {len(self.centerline_points)}")
        else:
            print(f"  Undo: No points to remove in current mode ({self.current_mode}).")
        self._update_main_display()

    def _reset(self):
        """Reset all data."""
        self.edge_points = []
        self.centerline_points = []
        self.current_mode = 'edge'
        self.sample_positions = None
        self.arc_lengths = None
        self.widths = None
        self.curvatures = None
        self.local_roughness = None
        self.width_lines = []
        self.summary = {}
        self.results_computed = False
        print("\n  >> RESET: All points cleared.\n")
        self._update_main_display()

    def _update_main_display(self):
        """Update the main image display with current annotations."""
        self.ax_main.clear()
        self.ax_main.imshow(self.image, cmap='gray')

        # Draw edge boundary (RED)
        if len(self.edge_points) > 0:
            edge = np.array(self.edge_points)
            self.ax_main.plot(edge[:, 0], edge[:, 1], 'r.-', markersize=4,
                             linewidth=1.5, alpha=0.8, label=f'Edge ({len(self.edge_points)} pts)')
            if len(self.edge_points) > 2:
                self.ax_main.plot([edge[-1, 0], edge[0, 0]], [edge[-1, 1], edge[0, 1]],
                                 'r-', linewidth=1.5, alpha=0.8)

        # Draw centerline (GREEN)
        if len(self.centerline_points) > 0:
            center = np.array(self.centerline_points)
            self.ax_main.plot(center[:, 0], center[:, 1], 'g.-', markersize=4,
                             linewidth=2, alpha=0.9, label=f'Centerline ({len(self.centerline_points)} pts)')

        # Draw width measurement lines (BLUE) if computed
        if self.results_computed and len(self.width_lines) > 0:
            for p1, p2 in self.width_lines:
                self.ax_main.plot([p1[0], p2[0]], [p1[1], p2[1]], 'b-', linewidth=0.8, alpha=0.4)

        # Title shows current mode
        mode_text = "EDGE (RED)" if self.current_mode == 'edge' else "CENTERLINE (GREEN)"
        mode_color = 'red' if self.current_mode == 'edge' else 'green'
        status = " | Results computed" if self.results_computed else ""
        self.ax_main.set_title(f'Cable Analyzer — Mode: {mode_text}{status}',
                              color=mode_color, fontsize=13, fontweight='bold')

        # Shortcuts overlay
        shortcuts = "LEFT CLICK: Add point (zoom off) | RIGHT CLICK: Switch mode\n'u': Undo last | 'c': Calculate | 'e': Export | 'r': Reset | 'q': Quit"
        self.ax_main.text(0.02, 0.98, shortcuts, transform=self.ax_main.transAxes,
                         verticalalignment='top', fontsize=9, family='monospace',
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.85))

        self.ax_main.legend(loc='upper right')
        self.ax_main.set_xlabel('X (pixels)')
        self.ax_main.set_ylabel('Y (pixels)')
        try:
            self.fig.canvas.draw()
        except Exception:
            pass

    # =========================================================================
    # CALCULATIONS
    # =========================================================================

    def _calculate_all(self):
        """Run all calculations: width, curvature, heterogeneity."""
        if len(self.edge_points) < 3:
            print("\n  ERROR: Need at least 3 edge points!")
            return
        if len(self.centerline_points) < 2:
            print("\n  ERROR: Need at least 2 centerline points!")
            return

        print("\n  Calculating...")

        # Step 1: Sample centerline with equal arc-length spacing
        self._sample_centerline()

        # Step 2: Calculate widths
        self._calculate_widths()

        # Step 3: Calculate curvature
        self._calculate_curvature()

        # Step 4: Calculate heterogeneity
        self._calculate_heterogeneity()

        # Step 5: Compile summary statistics
        self._compile_summary()

        self.results_computed = True
        self._update_main_display()

        # Show results
        self._show_results_figure()
        self._print_summary()

    def _sample_centerline(self):
        """Sample centerline with equal arc-length spacing."""
        centerline = np.array(self.centerline_points)

        if len(centerline) < 4:
            # Linear interpolation for few points
            dists = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(centerline, axis=0), axis=1))])
            total_len = dists[-1]
            target_dists = np.linspace(0, total_len, self.num_samples)
            x_samp = np.interp(target_dists, dists, centerline[:, 0])
            y_samp = np.interp(target_dists, dists, centerline[:, 1])
            self.sample_positions = np.column_stack([x_samp, y_samp])
            self.arc_lengths = target_dists
        else:
            # Spline interpolation
            k = min(3, len(centerline) - 1)
            tck, u = splprep([centerline[:, 0], centerline[:, 1]], s=0, k=k)

            # Fine sampling for arc length calculation
            u_fine = np.linspace(0, 1, 2000)
            x_fine, y_fine = splev(u_fine, tck)

            # Cumulative arc length
            dx = np.diff(x_fine)
            dy = np.diff(y_fine)
            seg_lens = np.sqrt(dx**2 + dy**2)
            arc_len = np.concatenate([[0], np.cumsum(seg_lens)])
            total_len = arc_len[-1]

            # Equal arc-length targets
            target_arc = np.linspace(0, total_len, self.num_samples)
            u_resamp = np.interp(target_arc, arc_len, u_fine)

            x_samp, y_samp = splev(u_resamp, tck)
            self.sample_positions = np.column_stack([x_samp, y_samp])
            self.arc_lengths = target_arc

            # Store spline for curvature calculation
            self._tck = tck
            self._u_resamp = u_resamp

    def _calculate_widths(self):
        """Calculate width at each sample point."""
        edge = np.array(self.edge_points)
        max_ext = max(self.image.shape) * 2

        self.widths = []
        self.width_lines = []

        for i in range(len(self.sample_positions)):
            # Tangent direction
            if i == 0:
                tangent = self.sample_positions[1] - self.sample_positions[0]
            elif i == len(self.sample_positions) - 1:
                tangent = self.sample_positions[-1] - self.sample_positions[-2]
            else:
                tangent = self.sample_positions[i + 1] - self.sample_positions[i - 1]

            norm = np.linalg.norm(tangent)
            if norm < 1e-8:
                self.widths.append(np.nan)
                continue
            tangent = tangent / norm

            # Perpendicular (normal)
            normal = np.array([-tangent[1], tangent[0]])

            # Extend line in both directions
            center = self.sample_positions[i]
            p1 = center - normal * max_ext
            p2 = center + normal * max_ext

            # Find intersections with edge polygon
            intersections = self._line_polygon_intersect(p1, p2, edge)

            if len(intersections) >= 2:
                intersections = sorted(intersections, key=lambda p: np.linalg.norm(p - p1))
                edge1, edge2 = intersections[0], intersections[-1]
                width = np.linalg.norm(edge2 - edge1)
                self.widths.append(width)
                self.width_lines.append((edge1, edge2))
            else:
                self.widths.append(np.nan)

        self.widths = np.array(self.widths)
        print(f"    Widths: {np.sum(~np.isnan(self.widths))}/{self.num_samples} valid measurements")

    def _line_polygon_intersect(self, p1, p2, polygon):
        """Find intersection points of line (p1, p2) with closed polygon."""
        intersections = []
        n = len(polygon)

        for i in range(n):
            p3 = polygon[i]
            p4 = polygon[(i + 1) % n]
            pt = self._line_segment_intersect(p1, p2, p3, p4)
            if pt is not None:
                intersections.append(pt)

        return intersections

    def _line_segment_intersect(self, p1, p2, p3, p4):
        """Find intersection of line segments (p1,p2) and (p3,p4)."""
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        x4, y4 = p4

        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denom) < 1e-10:
            return None

        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom

        if 0 <= t <= 1 and 0 <= u <= 1:
            return np.array([x1 + t * (x2 - x1), y1 + t * (y2 - y1)])
        return None

    def _calculate_curvature(self):
        """
        Calculate curvature at each sample point.
        κ = |x'y'' - y'x''| / (x'² + y'²)^(3/2)
        """
        if hasattr(self, '_tck') and self._tck is not None:
            # Use spline derivatives
            dx, dy = splev(self._u_resamp, self._tck, der=1)
            ddx, ddy = splev(self._u_resamp, self._tck, der=2)

            numerator = np.abs(dx * ddy - dy * ddx)
            denominator = (dx**2 + dy**2) ** 1.5

            with np.errstate(divide='ignore', invalid='ignore'):
                self.curvatures = np.where(denominator > 1e-10, numerator / denominator, 0)
        else:
            # Numerical differentiation for few points
            pos = self.sample_positions
            dx = np.gradient(pos[:, 0])
            dy = np.gradient(pos[:, 1])
            ddx = np.gradient(dx)
            ddy = np.gradient(dy)

            numerator = np.abs(dx * ddy - dy * ddx)
            denominator = (dx**2 + dy**2) ** 1.5

            with np.errstate(divide='ignore', invalid='ignore'):
                self.curvatures = np.where(denominator > 1e-10, numerator / denominator, 0)

        print(f"    Curvature: computed at {len(self.curvatures)} points")

    def _calculate_heterogeneity(self):
        """Calculate heterogeneity metrics."""
        # Local roughness: sliding window std of width
        valid_widths = self.widths.copy()
        valid_widths[np.isnan(valid_widths)] = np.nanmean(valid_widths)  # fill for filter

        window_size = max(5, self.num_samples // 10)  # ~10% window

        # Compute local std using uniform filter on squared deviations
        local_mean = uniform_filter1d(valid_widths, size=window_size, mode='nearest')
        local_sq_mean = uniform_filter1d(valid_widths**2, size=window_size, mode='nearest')
        self.local_roughness = np.sqrt(np.maximum(local_sq_mean - local_mean**2, 0))

        print(f"    Local roughness: computed (window={window_size})")

        # Edge roughness: RMS deviation of edge from smooth spline
        edge = np.array(self.edge_points)
        if len(edge) >= 4:
            try:
                k = min(3, len(edge) - 1)
                tck_edge, u_edge = splprep([edge[:, 0], edge[:, 1]], s=len(edge), k=k, per=True)
                x_smooth, y_smooth = splev(u_edge, tck_edge)
                deviations = np.sqrt((edge[:, 0] - x_smooth)**2 + (edge[:, 1] - y_smooth)**2)
                self.edge_roughness = np.sqrt(np.mean(deviations**2))
            except:
                self.edge_roughness = np.nan
        else:
            self.edge_roughness = np.nan

        print(f"    Edge roughness: {self.edge_roughness:.2f} pixels")

    def _compile_summary(self):
        """Compile all summary statistics."""
        valid_widths = self.widths[~np.isnan(self.widths)]
        valid_curv = self.curvatures[~np.isnan(self.curvatures)]
        valid_rough = self.local_roughness[~np.isnan(self.local_roughness)]

        # Arc length and tortuosity
        total_arc_length = self.arc_lengths[-1] if self.arc_lengths is not None else 0
        end_to_end = np.linalg.norm(self.sample_positions[-1] - self.sample_positions[0])
        tortuosity = total_arc_length / end_to_end if end_to_end > 0 else np.nan

        self.summary = {
            # Geometry
            'n_samples': self.num_samples,
            'n_valid_widths': len(valid_widths),
            'total_arc_length': total_arc_length,
            'end_to_end_distance': end_to_end,
            'tortuosity': tortuosity,

            # Width statistics
            'width_mean': np.mean(valid_widths) if len(valid_widths) > 0 else np.nan,
            'width_median': np.median(valid_widths) if len(valid_widths) > 0 else np.nan,
            'width_std': np.std(valid_widths) if len(valid_widths) > 0 else np.nan,
            'width_min': np.min(valid_widths) if len(valid_widths) > 0 else np.nan,
            'width_max': np.max(valid_widths) if len(valid_widths) > 0 else np.nan,
            'width_cv': (np.std(valid_widths) / np.mean(valid_widths) * 100) if len(valid_widths) > 0 and np.mean(valid_widths) > 0 else np.nan,

            # Curvature statistics
            'curvature_mean': np.mean(valid_curv) if len(valid_curv) > 0 else np.nan,
            'curvature_max': np.max(valid_curv) if len(valid_curv) > 0 else np.nan,
            'curvature_std': np.std(valid_curv) if len(valid_curv) > 0 else np.nan,

            # Heterogeneity
            'local_roughness_mean': np.mean(valid_rough) if len(valid_rough) > 0 else np.nan,
            'local_roughness_max': np.max(valid_rough) if len(valid_rough) > 0 else np.nan,
            'edge_roughness': self.edge_roughness,
        }

    def _print_summary(self):
        """Print summary to console."""
        s = self.summary
        print("\n" + "=" * 65)
        print("  ANALYSIS RESULTS")
        print("=" * 65)
        print(f"\n  GEOMETRY")
        print(f"    Samples:           {s['n_samples']} ({s['n_valid_widths']} valid)")
        print(f"    Arc length:        {s['total_arc_length']:.1f} px")
        print(f"    End-to-end:        {s['end_to_end_distance']:.1f} px")
        print(f"    Tortuosity:        {s['tortuosity']:.4f}")
        print(f"\n  WIDTH (pixels)")
        print(f"    Mean ± Std:        {s['width_mean']:.2f} ± {s['width_std']:.2f}")
        print(f"    Median:            {s['width_median']:.2f}")
        print(f"    Range:             [{s['width_min']:.2f}, {s['width_max']:.2f}]")
        print(f"    CV:                {s['width_cv']:.1f}%")
        print(f"\n  CURVATURE (1/pixels)")
        print(f"    Mean:              {s['curvature_mean']:.6f}")
        print(f"    Max:               {s['curvature_max']:.6f}")
        print(f"    Std:               {s['curvature_std']:.6f}")
        print(f"\n  HETEROGENEITY")
        print(f"    Local roughness:   {s['local_roughness_mean']:.2f} px (mean)")
        print(f"    Edge roughness:    {s['edge_roughness']:.2f} px (RMS)")
        print("=" * 65 + "\n")

    # =========================================================================
    # VISUALIZATION
    # =========================================================================

    def _show_results_figure(self):
        """Display multi-panel results figure."""
        fig = plt.figure(figsize=(16, 10))
        gs = GridSpec(2, 3, figure=fig, height_ratios=[1.2, 1], hspace=0.3, wspace=0.3)

        # Panel 1: Image with measurements (large, top-left spanning 2 cols)
        ax_img = fig.add_subplot(gs[0, :2])
        ax_img.imshow(self.image, cmap='gray')

        # Draw edge
        if len(self.edge_points) > 0:
            edge = np.array(self.edge_points)
            ax_img.plot(edge[:, 0], edge[:, 1], 'r-', linewidth=1.5, alpha=0.7)
            ax_img.plot([edge[-1, 0], edge[0, 0]], [edge[-1, 1], edge[0, 1]], 'r-', linewidth=1.5, alpha=0.7)

        # Draw centerline
        if self.sample_positions is not None:
            ax_img.plot(self.sample_positions[:, 0], self.sample_positions[:, 1], 'g-', linewidth=2, alpha=0.9)

        # Draw width lines
        for p1, p2 in self.width_lines:
            ax_img.plot([p1[0], p2[0]], [p1[1], p2[1]], 'b-', linewidth=0.6, alpha=0.4)

        ax_img.set_title(f'{self.image_name} — Cable Analysis', fontsize=12, fontweight='bold')
        ax_img.set_xlabel('X (pixels)')
        ax_img.set_ylabel('Y (pixels)')

        # Panel 2: Summary statistics (top-right)
        ax_summary = fig.add_subplot(gs[0, 2])
        ax_summary.axis('off')
        s = self.summary
        summary_text = (
            f"SUMMARY STATISTICS\n"
            f"{'─' * 28}\n\n"
            f"GEOMETRY\n"
            f"  Samples:        {s['n_samples']}\n"
            f"  Arc length:     {s['total_arc_length']:.1f} px\n"
            f"  Tortuosity:     {s['tortuosity']:.4f}\n\n"
            f"WIDTH (pixels)\n"
            f"  Mean ± Std:     {s['width_mean']:.2f} ± {s['width_std']:.2f}\n"
            f"  Median:         {s['width_median']:.2f}\n"
            f"  Range:          [{s['width_min']:.1f}, {s['width_max']:.1f}]\n"
            f"  CV:             {s['width_cv']:.1f}%\n\n"
            f"CURVATURE (1/px)\n"
            f"  Mean:           {s['curvature_mean']:.6f}\n"
            f"  Max:            {s['curvature_max']:.6f}\n\n"
            f"HETEROGENEITY\n"
            f"  Local rough.:   {s['local_roughness_mean']:.2f} px\n"
            f"  Edge rough.:    {s['edge_roughness']:.2f} px"
        )
        ax_summary.text(0.05, 0.95, summary_text, transform=ax_summary.transAxes,
                       verticalalignment='top', fontsize=10, family='monospace',
                       bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

        # Panel 3: Width histogram (bottom-left)
        ax_hist = fig.add_subplot(gs[1, 0])
        valid_widths = self.widths[~np.isnan(self.widths)]
        ax_hist.hist(valid_widths, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
        ax_hist.axvline(np.mean(valid_widths), color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {np.mean(valid_widths):.1f}')
        ax_hist.axvline(np.median(valid_widths), color='orange', linestyle='--', linewidth=2,
                       label=f'Median: {np.median(valid_widths):.1f}')
        ax_hist.set_xlabel('Width (pixels)', fontsize=11)
        ax_hist.set_ylabel('Frequency', fontsize=11)
        ax_hist.set_title('Width Distribution', fontsize=11, fontweight='bold')
        ax_hist.legend(fontsize=9)
        ax_hist.grid(True, alpha=0.3)

        # Panel 4: Width profile along cable (bottom-middle)
        ax_width = fig.add_subplot(gs[1, 1])
        positions = np.arange(len(self.widths))
        ax_width.plot(positions, self.widths, 'b-', linewidth=1.5, alpha=0.8)
        ax_width.fill_between(positions,
                             np.nanmean(self.widths) - np.nanstd(self.widths),
                             np.nanmean(self.widths) + np.nanstd(self.widths),
                             alpha=0.2, color='blue', label='±1 std')
        ax_width.axhline(np.nanmean(self.widths), color='red', linestyle='--', linewidth=1.5)
        ax_width.set_xlabel('Position along cable', fontsize=11)
        ax_width.set_ylabel('Width (pixels)', fontsize=11)
        ax_width.set_title('Width Profile', fontsize=11, fontweight='bold')
        ax_width.grid(True, alpha=0.3)

        # Panel 5: Curvature profile (bottom-right)
        ax_curv = fig.add_subplot(gs[1, 2])
        ax_curv.plot(positions, self.curvatures, 'purple', linewidth=1.5, alpha=0.8)
        ax_curv.fill_between(positions, 0, self.curvatures, alpha=0.3, color='purple')
        ax_curv.set_xlabel('Position along cable', fontsize=11)
        ax_curv.set_ylabel('Curvature (1/pixels)', fontsize=11)
        ax_curv.set_title('Curvature Profile', fontsize=11, fontweight='bold')
        ax_curv.grid(True, alpha=0.3)

        plt.suptitle(f'Cable Analysis: {self.image_name}', fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.show()

    # =========================================================================
    # EXPORT
    # =========================================================================

    def _export_all(self):
        """Export visualization PNG and data CSVs."""
        if not self.results_computed:
            print("\n  ERROR: Calculate results first (press 'c')!")
            return

        # Prompt user to select export folder
        root = tk.Tk()
        root.withdraw()  # Hide the root window
        root.attributes('-topmost', True)  # Bring dialog to front

        export_dir = filedialog.askdirectory(
            title="Select Export Folder",
            initialdir=os.path.expanduser("~")
        )
        root.destroy()

        if not export_dir:
            print("\n  Export cancelled.")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{self.image_name}_{timestamp}"

        # Export 1: Multi-panel visualization PNG
        self._export_visualization(os.path.join(export_dir, f"{base_name}_analysis.png"))

        # Export 2: Per-point data CSV
        self._export_data_csv(os.path.join(export_dir, f"{base_name}_data.csv"))

        # Export 3: Summary statistics CSV
        self._export_summary_csv(os.path.join(export_dir, f"{base_name}_summary.csv"))

        print(f"\n  ✓ Exported 3 files to: {export_dir}")

    def _export_visualization(self, filename):
        """Export multi-panel visualization as PNG."""
        fig = plt.figure(figsize=(16, 10))
        gs = GridSpec(2, 3, figure=fig, height_ratios=[1.2, 1], hspace=0.3, wspace=0.3)

        # Panel 1: Image with measurements
        ax_img = fig.add_subplot(gs[0, :2])
        ax_img.imshow(self.image, cmap='gray')

        if len(self.edge_points) > 0:
            edge = np.array(self.edge_points)
            ax_img.plot(edge[:, 0], edge[:, 1], 'r-', linewidth=1.5, alpha=0.7)
            ax_img.plot([edge[-1, 0], edge[0, 0]], [edge[-1, 1], edge[0, 1]], 'r-', linewidth=1.5, alpha=0.7)

        if self.sample_positions is not None:
            ax_img.plot(self.sample_positions[:, 0], self.sample_positions[:, 1], 'g-', linewidth=2, alpha=0.9)

        for p1, p2 in self.width_lines:
            ax_img.plot([p1[0], p2[0]], [p1[1], p2[1]], 'b-', linewidth=0.6, alpha=0.4)

        ax_img.set_title(f'{self.image_name} — Cable Analysis', fontsize=12, fontweight='bold')
        ax_img.set_xlabel('X (pixels)')
        ax_img.set_ylabel('Y (pixels)')

        # Panel 2: Summary
        ax_summary = fig.add_subplot(gs[0, 2])
        ax_summary.axis('off')
        s = self.summary
        summary_text = (
            f"SUMMARY STATISTICS\n"
            f"{'─' * 28}\n\n"
            f"GEOMETRY\n"
            f"  Samples:        {s['n_samples']}\n"
            f"  Arc length:     {s['total_arc_length']:.1f} px\n"
            f"  Tortuosity:     {s['tortuosity']:.4f}\n\n"
            f"WIDTH (pixels)\n"
            f"  Mean ± Std:     {s['width_mean']:.2f} ± {s['width_std']:.2f}\n"
            f"  Median:         {s['width_median']:.2f}\n"
            f"  Range:          [{s['width_min']:.1f}, {s['width_max']:.1f}]\n"
            f"  CV:             {s['width_cv']:.1f}%\n\n"
            f"CURVATURE (1/px)\n"
            f"  Mean:           {s['curvature_mean']:.6f}\n"
            f"  Max:            {s['curvature_max']:.6f}\n\n"
            f"HETEROGENEITY\n"
            f"  Local rough.:   {s['local_roughness_mean']:.2f} px\n"
            f"  Edge rough.:    {s['edge_roughness']:.2f} px"
        )
        ax_summary.text(0.05, 0.95, summary_text, transform=ax_summary.transAxes,
                       verticalalignment='top', fontsize=10, family='monospace',
                       bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

        # Panel 3: Histogram
        ax_hist = fig.add_subplot(gs[1, 0])
        valid_widths = self.widths[~np.isnan(self.widths)]
        ax_hist.hist(valid_widths, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
        ax_hist.axvline(np.mean(valid_widths), color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {np.mean(valid_widths):.1f}')
        ax_hist.axvline(np.median(valid_widths), color='orange', linestyle='--', linewidth=2,
                       label=f'Median: {np.median(valid_widths):.1f}')
        ax_hist.set_xlabel('Width (pixels)')
        ax_hist.set_ylabel('Frequency')
        ax_hist.set_title('Width Distribution', fontweight='bold')
        ax_hist.legend(fontsize=9)
        ax_hist.grid(True, alpha=0.3)

        # Panel 4: Width profile
        ax_width = fig.add_subplot(gs[1, 1])
        positions = np.arange(len(self.widths))
        ax_width.plot(positions, self.widths, 'b-', linewidth=1.5, alpha=0.8)
        ax_width.fill_between(positions,
                             np.nanmean(self.widths) - np.nanstd(self.widths),
                             np.nanmean(self.widths) + np.nanstd(self.widths),
                             alpha=0.2, color='blue')
        ax_width.axhline(np.nanmean(self.widths), color='red', linestyle='--', linewidth=1.5)
        ax_width.set_xlabel('Position along cable')
        ax_width.set_ylabel('Width (pixels)')
        ax_width.set_title('Width Profile', fontweight='bold')
        ax_width.grid(True, alpha=0.3)

        # Panel 5: Curvature profile
        ax_curv = fig.add_subplot(gs[1, 2])
        ax_curv.plot(positions, self.curvatures, 'purple', linewidth=1.5, alpha=0.8)
        ax_curv.fill_between(positions, 0, self.curvatures, alpha=0.3, color='purple')
        ax_curv.set_xlabel('Position along cable')
        ax_curv.set_ylabel('Curvature (1/pixels)')
        ax_curv.set_title('Curvature Profile', fontweight='bold')
        ax_curv.grid(True, alpha=0.3)

        plt.suptitle(f'Cable Analysis: {self.image_name}', fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        fig.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"    Saved: {filename}")

    def _export_data_csv(self, filename):
        """Export per-point measurements as CSV."""
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)

            # Header comments
            f.write(f"# Cable Analysis - Per-Point Data\n")
            f.write(f"# Image: {self.image_path}\n")
            f.write(f"# Timestamp: {datetime.now().isoformat()}\n")
            f.write(f"# Samples: {self.num_samples}\n")
            f.write(f"#\n")

            # Column headers
            writer.writerow(['position', 'arc_length', 'x', 'y', 'width', 'curvature', 'local_roughness'])

            # Data rows
            for i in range(len(self.sample_positions)):
                writer.writerow([
                    i,
                    f"{self.arc_lengths[i]:.4f}",
                    f"{self.sample_positions[i, 0]:.4f}",
                    f"{self.sample_positions[i, 1]:.4f}",
                    f"{self.widths[i]:.4f}" if not np.isnan(self.widths[i]) else "",
                    f"{self.curvatures[i]:.8f}" if not np.isnan(self.curvatures[i]) else "",
                    f"{self.local_roughness[i]:.4f}" if not np.isnan(self.local_roughness[i]) else "",
                ])

        print(f"    Saved: {filename}")

    def _export_summary_csv(self, filename):
        """Export summary statistics as CSV."""
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)

            # Header
            f.write(f"# Cable Analysis - Summary Statistics\n")
            f.write(f"# Image: {self.image_path}\n")
            f.write(f"# Timestamp: {datetime.now().isoformat()}\n")
            f.write(f"#\n")

            writer.writerow(['metric', 'value', 'unit'])

            # Geometry
            writer.writerow(['n_samples', self.summary['n_samples'], 'count'])
            writer.writerow(['n_valid_widths', self.summary['n_valid_widths'], 'count'])
            writer.writerow(['total_arc_length', f"{self.summary['total_arc_length']:.4f}", 'pixels'])
            writer.writerow(['end_to_end_distance', f"{self.summary['end_to_end_distance']:.4f}", 'pixels'])
            writer.writerow(['tortuosity', f"{self.summary['tortuosity']:.6f}", 'ratio'])

            # Width
            writer.writerow(['width_mean', f"{self.summary['width_mean']:.4f}", 'pixels'])
            writer.writerow(['width_median', f"{self.summary['width_median']:.4f}", 'pixels'])
            writer.writerow(['width_std', f"{self.summary['width_std']:.4f}", 'pixels'])
            writer.writerow(['width_min', f"{self.summary['width_min']:.4f}", 'pixels'])
            writer.writerow(['width_max', f"{self.summary['width_max']:.4f}", 'pixels'])
            writer.writerow(['width_cv', f"{self.summary['width_cv']:.4f}", 'percent'])

            # Curvature
            writer.writerow(['curvature_mean', f"{self.summary['curvature_mean']:.8f}", '1/pixels'])
            writer.writerow(['curvature_max', f"{self.summary['curvature_max']:.8f}", '1/pixels'])
            writer.writerow(['curvature_std', f"{self.summary['curvature_std']:.8f}", '1/pixels'])

            # Heterogeneity
            writer.writerow(['local_roughness_mean', f"{self.summary['local_roughness_mean']:.4f}", 'pixels'])
            writer.writerow(['local_roughness_max', f"{self.summary['local_roughness_max']:.4f}", 'pixels'])
            writer.writerow(['edge_roughness', f"{self.summary['edge_roughness']:.4f}", 'pixels'])

        print(f"    Saved: {filename}")


class LauncherWindow:
    """
    Initial launcher window for selecting an image to analyze.
    """

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Cable Analyzer")
        self.root.geometry("400x200")
        self.root.resizable(False, False)

        self.image_path = None
        self.num_samples = 100

        self._create_widgets()

    def _create_widgets(self):
        """Create the launcher UI."""
        # Title
        title_label = tk.Label(
            self.root,
            text="Cable Analyzer",
            font=("Helvetica", 18, "bold")
        )
        title_label.pack(pady=(20, 5))

        subtitle_label = tk.Label(
            self.root,
            text="Interactive Actin Filament Analysis Tool",
            font=("Helvetica", 10)
        )
        subtitle_label.pack(pady=(0, 20))

        # Samples input frame
        samples_frame = tk.Frame(self.root)
        samples_frame.pack(pady=5)

        samples_label = tk.Label(samples_frame, text="Number of samples:", font=("Helvetica", 10))
        samples_label.pack(side=tk.LEFT, padx=5)

        self.samples_entry = tk.Entry(samples_frame, width=8, font=("Helvetica", 10))
        self.samples_entry.insert(0, "100")
        self.samples_entry.pack(side=tk.LEFT, padx=5)

        # Select image button
        select_btn = tk.Button(
            self.root,
            text="Select Image to Analyze",
            font=("Helvetica", 12),
            command=self._select_image,
            padx=20,
            pady=10
        )
        select_btn.pack(pady=20)

    def _select_image(self):
        """Open file dialog to select an image."""
        # Get number of samples
        try:
            self.num_samples = int(self.samples_entry.get())
            if self.num_samples < 10:
                self.num_samples = 10
            elif self.num_samples > 1000:
                self.num_samples = 1000
        except ValueError:
            self.num_samples = 100

        # Open file dialog
        filetypes = [
            ("Image files", "*.tif *.tiff *.png *.jpg *.jpeg *.bmp"),
            ("TIFF files", "*.tif *.tiff"),
            ("PNG files", "*.png"),
            ("JPEG files", "*.jpg *.jpeg"),
            ("All files", "*.*")
        ]

        self.image_path = filedialog.askopenfilename(
            title="Select Image to Analyze",
            filetypes=filetypes,
            initialdir=os.path.expanduser("~")
        )

        if self.image_path:
            self.root.destroy()

    def run(self):
        """Run the launcher and return selected image path and samples."""
        self.root.mainloop()
        return self.image_path, self.num_samples


def main():
    # Check if image path provided as argument (for backwards compatibility)
    if len(sys.argv) >= 2:
        image_path = sys.argv[1]
        num_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    else:
        # Launch GUI to select image
        launcher = LauncherWindow()
        image_path, num_samples = launcher.run()

        if not image_path:
            print("No image selected. Exiting.")
            sys.exit(0)

    print(f"\n  Loading: {image_path}")
    print(f"  Samples: {num_samples}\n")

    analyzer = CableAnalyzer(image_path, num_samples=num_samples)
    analyzer.run()


if __name__ == "__main__":
    main()
