# Cable Analyzer

Interactive tool for comprehensive analysis of actin cables/filaments.

## Measurements

| Metric | Description |
|--------|-------------|
| **Width** | Perpendicular distance from centerline to edges (N samples) |
| **Curvature** | Local bending: κ = \|x'y'' - y'x''\| / (x'² + y'²)^(3/2) |
| **Tortuosity** | Arc length / end-to-end distance (1.0 = straight) |
| **Local Roughness** | Sliding-window std of width (heterogeneity) |
| **Edge Roughness** | RMS deviation of edge from smooth spline |

## Measurement Methods

### Centerline Sampling

The user-traced centerline is fit with a cubic spline $\mathbf{C}(u) = (x(u),\, y(u))$, $u \in [0,1]$.
Arc length along the spline is computed numerically over a fine grid of 2000 points:

$$L(u) = \int_0^u \sqrt{\left(\frac{dx}{du'}\right)^2 + \left(\frac{dy}{du'}\right)^2}\, du' \;\approx\; \sum_{j} \sqrt{(\Delta x_j)^2 + (\Delta y_j)^2}$$

$N$ sample positions are then placed at **equal arc-length intervals**:

$$s_i = \frac{i-1}{N-1} \cdot L_{\text{total}}, \quad i = 1, \ldots, N$$

and their spline parameter values $u_i = L^{-1}(s_i)$ are found by linear interpolation.

---

### Width

At each sample point $\mathbf{p}_i = \mathbf{C}(u_i)$, the **unit tangent** is:

$$\hat{t}_i = \frac{\mathbf{p}_{i+1} - \mathbf{p}_{i-1}}{|\mathbf{p}_{i+1} - \mathbf{p}_{i-1}|}$$

(forward/backward difference at the endpoints).
The **unit normal** (perpendicular) is:

$$\hat{n}_i = \begin{pmatrix} -\hat{t}_{i,y} \\ \hat{t}_{i,x} \end{pmatrix}$$

A line through $\mathbf{p}_i$ along $\hat{n}_i$ is intersected with the closed edge polygon. If two intersection points $\mathbf{e}_1,\, \mathbf{e}_2$ are found, the width is:

$$w_i = |\mathbf{e}_2 - \mathbf{e}_1|$$

**Summary statistics** over all valid widths $\{w_i\}$:

$$\bar{w} = \frac{1}{N}\sum_i w_i, \qquad \sigma_w = \sqrt{\frac{1}{N}\sum_i (w_i - \bar{w})^2}$$

$$\text{CV} = \frac{\sigma_w}{\bar{w}} \times 100\%$$

---

### Curvature

Signed curvature of a parametric curve uses the spline's first and second derivatives $(x', y', x'', y'')$ evaluated at each $u_i$:

$$\kappa_i = \frac{|x'_i\, y''_i - y'_i\, x''_i|}{\left(x_i'^{\,2} + y_i'^{\,2}\right)^{3/2}}$$

Units: $\text{pixels}^{-1}$ (larger $\kappa$ = tighter bend). For short centerlines with fewer than 4 points, numerical gradients (`np.gradient`) replace the spline derivatives.

---

### Tortuosity

$$\tau = \frac{L_{\text{total}}}{|\mathbf{p}_N - \mathbf{p}_1|}$$

where $L_{\text{total}}$ is the total arc length and $|\mathbf{p}_N - \mathbf{p}_1|$ is the straight-line (end-to-end) distance. A perfectly straight cable gives $\tau = 1$; a winding cable gives $\tau > 1$.

---

### Local Roughness

Width heterogeneity is quantified using a **sliding-window standard deviation** of width, computed efficiently via uniform averaging:

$$\sigma_{\text{local}}(i) = \sqrt{\langle w^2 \rangle_W(i) - \langle w \rangle_W(i)^2}$$

where $\langle \cdot \rangle_W$ denotes a uniform (box) average over a window of $W$ consecutive points centered at $i$. The window size is:

$$W = \max\!\left(5,\; \left\lfloor N/10 \right\rfloor\right)$$

---

### Edge Roughness

A **smoothing spline** (closed, $k=3$, smoothing factor $s = N_e$) is fit to the $N_e$ user-traced edge points $\{(x_i, y_i)\}$, yielding smoothed coordinates $\{(\tilde{x}_i, \tilde{y}_i)\}$.
Edge roughness is the **RMS deviation** from this smooth reference:

$$R_{\text{edge}} = \sqrt{\frac{1}{N_e} \sum_{i=1}^{N_e} \left[(x_i - \tilde{x}_i)^2 + (y_i - \tilde{y}_i)^2\right]}$$

Units: pixels. Larger values indicate a rougher, more irregular boundary.

## Installation

```bash
pip install numpy matplotlib scipy Pillow
```

## Usage

```bash
python cable_analyzer.py                # Opens launcher GUI
python cable_analyzer.py image.tif      # Direct load
```

Bring your own microscopy image (TIFF, PNG, or JPEG).

## Workflow

1. **Run the script** — Launcher window opens
2. **Set number of samples** (default: 100)
3. **Click "Select Image"** — Choose your image file
4. **Trace edge boundary** (RED) — Left-click around the cable perimeter
5. **Right-click** — Switch to centerline mode
6. **Trace centerline** (GREEN) — Left-click through the cable center
7. Press **`c`** — Calculate all measurements
8. Press **`e`** — Choose export folder, saves PNG + CSVs

### Zoom tip

Click the magnifying-glass icon in the matplotlib toolbar to zoom in for
precise point placement. Click it again to exit zoom mode and resume adding
points. Zoom/pan mode and tracing mode are mutually exclusive — clicks do not
add points while the toolbar tool is active.

## Controls

| Input | Action |
|-------|--------|
| Left click | Add point to current mode (only when toolbar zoom/pan is OFF) |
| Right click | Switch between edge / centerline mode |
| `u` | Undo last point in current mode |
| `c` | Calculate all measurements |
| `e` | Export (PNG + CSV files) |
| `r` | Reset all points |
| `q` | Quit |

## Output Files

When you press 'e', three files are exported:

```
{image_name}_{timestamp}_analysis.png   — Multi-panel visualization
{image_name}_{timestamp}_data.csv       — Per-point measurements
{image_name}_{timestamp}_summary.csv    — Summary statistics
```

### Visualization PNG

Multi-panel figure containing:
- Annotated image with edge (red), centerline (green), width lines (blue)
- Width histogram with mean/median markers
- Width profile along cable
- Curvature profile along cable
- Summary statistics box

### Data CSV (per-point)

```csv
position,arc_length,x,y,width,curvature,local_roughness
0,0.0000,123.4,456.7,45.2,0.00123,2.31
1,12.5,135.9,458.1,46.1,0.00145,2.10
...
```

### Summary CSV

```csv
metric,value,unit
n_samples,100,count
tortuosity,1.0234,ratio
width_mean,45.80,pixels
width_cv,6.99,percent
curvature_mean,0.00180,1/pixels
local_roughness_mean,2.50,pixels
edge_roughness,1.80,pixels
...
```

