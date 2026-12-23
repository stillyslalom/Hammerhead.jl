// The window's Help: one entry for each topic, grouped by page. An ⓘ beside a heading or a
// control shows its topic's `tip` on hover, and opens the Help panel at the topic on a click.
//
// In an entry, `tip` is one short line. `text` is Markdown for a user who needs the
// explanation: short sentences with one idea each, lists for steps and choices, and the
// control's name in bold where it helps to find the control. The settings pages contain no
// explanations, so a text that explains a control goes here.

export interface HelpItem {
  key: string;
  title: string;
  /** One line for a hover. */
  tip: string;
  /** The explanation, as Markdown. */
  text: string;
}

export interface HelpPage {
  key: string;
  title: string;
  items: HelpItem[];
}

export const pages: HelpPage[] = [
  {
    key: "start",
    title: "Getting around",
    items: [
      {
        key: "start.steps",
        title: "The window",
        tip: "Outline, viewers, settings, and outputs",
        text: `
- **Session** (left): the steps of an analysis with their state. A click opens a step's settings.
- **Image** and **Results** (center): the two viewers. Both can be visible side by side.
- **Settings** (right): the settings of the selected step.
- **Pair test**, **Run**, **Reading**, and **Messages** (bottom): the outputs.

Set the steps from top to bottom the first time. Later, change any setting, then test or run again. A result that no longer matches the settings is marked out of date.

Drag a tab to rearrange the panes. **View ▸ Reset layout** restores the default arrangement and leaves the session unchanged.`,
      },
      {
        key: "start.keys",
        title: "Keyboard and mouse",
        tip: "Navigation and shortcuts",
        text: `
**Viewers**

- Wheel: zoom at the pointer.
- Drag: move the view.
- Shift + drag: zoom to a box.
- F: show the whole picture.
- Right-click, or Enter: finish or remove what the current tool draws.
- Backspace: undo the last point.
- Escape: cancel the drawing.
- Delete: remove the selected polygon or point.

**Recording**

- Left and right arrow: previous and next pair or result.
- A and B: frame A and frame B.

**Window**

- Ctrl + Enter: test the settings on the pair.
- Ctrl + O, Ctrl + S: open and save settings.
- Ctrl + B, Ctrl + I, Ctrl + J: collapse or expand the left, right, and bottom pane.
- F1: open Help.`,
      },
      {
        key: "start.test",
        title: "Testing and running",
        tip: "Test one pair before processing the recording",
        text: `
**Test** runs the current settings on the representative pair, exactly as the run will. The image viewer shows the vectors, and **Pair test** shows the numbers beside the change from the previous test.

- An ensemble test uses the first pairs of the recording.
- A tracking test follows the particles through up to ten frames from the representative pair.

**Run** processes the whole recording.`,
      },
    ],
  },
  {
    key: "images",
    title: "Images",
    items: [
      {
        key: "images.frames",
        title: "Frames",
        tip: "The recording's images, in acquisition order",
        text: `
Add the frames in acquisition order. Between frames A and B of a pair, the particles should shift by a few pixels.

- **Add frames…** chooses the files.
- **Folder** and **Pattern** find the files by name. In a pattern, \`*\` matches any run of characters and \`?\` matches one character.
- **From two files…** derives the folder and pattern from two file names, such as those of the first pair.

For a stereo recording, frame i of camera 1 and frame i of camera 2 must show the same instant.`,
      },
      {
        key: "images.pairs",
        title: "Pairing",
        tip: "How the frames form pairs",
        text: `
- **Paired** (1–2, 3–4): a double-frame recording, with two exposures per measurement.
- **Chained** (1–2, 2–3): a time-resolved recording, in which every frame is compared with the next.`,
      },
      {
        key: "images.reuse",
        title: "Reusing settings",
        tip: "Settings from a saved file or from earlier results",
        text: `
**Reuse settings…** opens a settings file, or a results file, which contains the settings that produced it. The preprocessing, mask, region, passes, and scale are replaced. The frames remain.`,
      },
    ],
  },
  {
    key: "calibration",
    title: "Calibration",
    items: [
      {
        key: "calibration.plates",
        title: "Plate images",
        tip: "One image of the dot plate for each z position",
        text: `
1. Add the plate images of camera 1, then those of camera 2.
2. Enter the z position of each plate. A new plate starts at z = 0.
3. Set the dot spacing on **Detection**.
4. Choose **Fit cameras**.

A pinhole model needs plates at two or more z positions, and a Soloff model needs three or more. A two-level plate counts as two positions.`,
      },
      {
        key: "calibration.detection",
        title: "Dot grid and camera model",
        tip: "The plate's geometry and the model to fit",
        text: `
- **Origin offset** is the world position of the dot at the square marker, measured from the origin dot.
- **Orientation** is the image's upright direction by default. **From the fiducial markers** also works for a rotated camera, and needs a visible square and triangle.
- **Soloff polynomial** can model distortion, such as refraction at a window.
- **Pinhole** has fewer parameters and suits a camera with little distortion.`,
      },
      {
        key: "calibration.fit",
        title: "Reading the fit",
        tip: "Dot colors and arrows show the reprojection error",
        text: `
A dot's color is its reprojection error, which is the distance from the detected dot to the position given by the camera model. The arrow points from the detected dot to the modeled position, magnified by the factor in the viewer's title.

All plates of a camera share the color scale and the magnification, so plates can be compared.

- One poor dot is usually a detection error or damage to the plate.
- One poor plate usually has a wrong z position.
- An error that grows toward the image edges on every plate is a distortion that the camera model does not contain.`,
      },
      {
        key: "calibration.grid",
        title: "Dewarp grid",
        tip: "The common world grid of both cameras",
        text: `
Both cameras' frames are resampled onto one grid in world coordinates before the correlation.

- **Coverage** limits the grid to the area seen by both cameras, or includes the area seen by either camera.
- **Node spacing** \`auto\` matches the pixel size of the cameras.
- **Plane z** is the position of the light sheet between the plates.`,
      },
      {
        key: "calibration.selfcal",
        title: "Self-calibration",
        tip: "Moves the world plane onto the light sheet",
        text: `
The light sheet is rarely exactly where the plate was. Self-calibration correlates the dewarped images that the two cameras took at the same instant, and fits the sheet plane to their disparity (Wieneke 2005). It needs the dewarp grid and the particle frames of both cameras.

1. Choose **Self-calibrate**.
2. Check that the disparity decreases from pass to pass.
3. Choose **Apply correction**.

In the disparity map, the arrows point from camera 1 to camera 2. All passes share one arrow scale, so a smaller disparity has shorter arrows. **Keep disparity maps** stores the map of each pass.

The report lists each pass's disparity and fitted sheet plane z = a + b X + c Y, then the total correction in world units.

- **Not converged**: look for broad patterns in the last map. The disparity can also stay high because the two views differ too much to correlate well.
- **Large triangulation error**: the disparity is inconsistent with the camera geometry. Check the plate detections and the maps.`,
      },
      {
        key: "calibration.files",
        title: "Calibration files",
        tip: "Saved separately from the settings",
        text: `
A calibration file contains both cameras, with an applied self-calibration, and the dewarp grid. **Open calibration…** also reads the calibration stored in a stereo results file.`,
      },
    ],
  },
  {
    key: "prepare",
    title: "Prepare",
    items: [
      {
        key: "prepare.steps",
        title: "Preprocessing",
        tip: "Image filters, applied in order to every frame",
        text: `
The steps are applied to every frame in the listed order, before the correlation. **Show raw** and **Show processed** compare the result with the original frame.

For a stereo recording, both cameras use one list. **Separate steps per camera** gives each camera a list. Turning it off again keeps the steps of camera 1, without its background.`,
      },
      {
        key: "prepare.background",
        title: "Background",
        tip: "Removes what is the same in every frame",
        text: `
The background is the smallest value of each pixel over the first frames. It is subtracted as the first step, and removes static reflections and uneven light. Use enough frames for particles to have left every pixel at least once.`,
      },
      {
        key: "prepare.probe",
        title: "Correlation probe",
        tip: "Correlates one window at a click",
        text: `
1. Choose **Probe on the image**.
2. Click the image. The window at that position is correlated for the processed pair.
3. Read the peak ratio, which is the highest peak divided by the second highest.

The preprocessing suits the images when several positions show one clear peak, with a ratio well above 1.5. A right-click removes the probe.`,
      },
      {
        key: "prepare.mask",
        title: "Mask",
        tip: "Areas without valid particles",
        text: `
Mask walls, reflections, and shadows, so that they do not produce vectors.

1. Choose **Draw on the image**.
2. Click the vertices of a polygon.
3. Right-click to close it.

Backspace removes the last vertex, and Escape cancels the polygon. Click inside a polygon to select it, and press Delete to remove it.

- **New hole** restores an area inside a masked region with the next polygon.
- **Grow** and **Shrink** move the mask's edge by the margin. They convert the polygons to a pixel mask, whose vertices can no longer be edited.`,
      },
      {
        key: "prepare.frame_masks",
        title: "Per-frame mask images",
        tip: "For a boundary that moves during the recording",
        text: `
Add one mask image per frame, in frame order. White areas are excluded. A pair is analyzed with the mask images of both its frames, combined with the drawn mask.

Mask images are input data, like the frames, so the settings file does not contain them.`,
      },
      {
        key: "prepare.region",
        title: "Region of interest",
        tip: "Analyzes one rectangle of each frame",
        text: `
Choose **Set on the image** and click two opposite corners, or enter the first and last row and column. Both bounds are included. The vectors keep the coordinates of the whole image.

Ensemble and particle analyses use whole frames. Use a mask for them instead.`,
      },
      {
        key: "prepare.scale",
        title: "Physical scale",
        tip: "Shows results in physical units",
        text: `
With a pixel size and a time between frames, the results viewer shows positions and velocities in physical units. Without a scale, it shows pixels and displacements per frame pair. The scale does not change the measurement.

Stereo vectors already have the calibration's world units, so only the time between exposures is needed.`,
      },
      {
        key: "prepare.measure",
        title: "Measuring the pixel size",
        tip: "From two points at a known distance",
        text: `
1. Choose **Measure on the image**.
2. Click two points of a ruler or a calibration target.
3. Enter their **Distance**.

**Load a ruler image…** measures on a separate photograph. It must have the magnification of the frames.`,
      },
    ],
  },
  {
    key: "passes",
    title: "Passes",
    items: [
      {
        key: "passes.analysis",
        title: "Analysis",
        tip: "What is measured from the recording",
        text: `
- **PIV, per pair**: one vector field for each pair.
- **PIV ensemble**: adds each window's correlation over all pairs and finds one peak. It suits steady flow with too few particles or too much noise in a single pair. Each pass runs once.
- **PTV**: matches individual particles between the frames of each pair.
- **Particle tracking**: follows particles through every frame in the listed order. It needs a time-resolved recording. The pairing selects only the representative pair.`,
      },
      {
        key: "passes.schedule",
        title: "Pass schedule",
        tip: "Window sizes from coarse to fine",
        text: `
Choose a preset, then adjust it. Each pass refines the vectors of the previous one.

- **Window**: the first window should be at least four times the largest displacement. The last window sets the spatial resolution.
- **Search**: a larger search area in frame B allows larger displacements. It starts equal to the window.
- **Overlap**: a higher overlap places the vectors closer together, without adding independent information.
- **Repeats**: repeats a pass from the vectors that it produced, until they stop changing or the number is reached. An ensemble runs each pass once, so add a pass of the same size instead.`,
      },
      {
        key: "passes.correlation",
        title: "Correlation",
        tip: "Accuracy and speed of the correlation",
        text: `
- **Zero padding** removes the bias toward zero displacement of a circular correlation, and is slower.
- **Gaussian weighting** reduces the influence of the window edges. Together with zero padding, it is the most accurate setting, with an error of about 0.03 px RMS on synthetic images.
- **Image interpolation** resamples the images when a pass deforms them. Bilinear is faster, but it smooths the particle images and adds a subpixel bias.
- **Predictor interpolation** places the previous pass's vectors on the pixels. Cubic models a strongly curved flow more closely.
- **Uncertainty on final pass** estimates the random error of each vector (Wieneke 2015). It needs a converged final pass, so repeat that pass.`,
      },
      {
        key: "passes.validation",
        title: "Validation",
        tip: "Which vectors are flagged as outliers",
        text: `
- **Normalized median test** compares a vector with the median of its neighbors. The difference is divided by the neighbors' median residual, and a value above the threshold flags the vector. A threshold of 2 is typical.
- **Neighborhood** 5 × 5 avoids flagging smooth gradients at the edges of the field.
- **Minimum peak ratio** flags a vector whose highest correlation peak is not this many times the second highest.
- **Replace flagged vectors** fills a flagged vector from its valid neighbors. The vector remains flagged. Intermediate passes always replace flagged vectors.`,
      },
      {
        key: "passes.probe",
        title: "Final-pass probe",
        tip: "Correlates one final-pass window at a click",
        text: `
Choose **Probe on the image** and click a position. The window of the final pass is correlated there for the processed pair. A right-click removes the probe.`,
      },
      {
        key: "passes.computation",
        title: "Computation",
        tip: "Number format and graphics processor",
        text: `
**Float32** needs less memory than **Float64**.

**Run on GPU** needs the CUDA package for an NVIDIA card, or the AMDGPU package for an AMD card, in the Julia environment. The package takes a while to load the first time. Particle analyses always run on the CPU, and so do a few settings, which the check box's tooltip names.`,
      },
    ],
  },
  {
    key: "particles",
    title: "Particles",
    items: [
      {
        key: "particles.detection",
        title: "Detection",
        tip: "Which bright spots count as particles",
        text: `
**Particles** above the image viewer circles the detected particles of the shown frame.

- **Threshold** is an intensity. \`auto\` uses the frame's median plus k times its noise.
- **Minimum separation** merges detections that are closer together.
- **Diameter** excludes spots that are too small or too large.`,
      },
      {
        key: "particles.matching",
        title: "Matching",
        tip: "Finds each particle of frame A in frame B",
        text: `
**PIV predictor** first measures the displacement field by PIV, then searches around each particle's predicted position. Without it, the search is centered on the particle's position in frame A, which suits small displacements only.

- **Search radius** limits the distance from the predicted position.
- **Intensity weight** and **Diameter weight** prefer candidates that look like the particle. At 0, only the distance counts.`,
      },
      {
        key: "particles.validation",
        title: "Validation",
        tip: "Flags matches that differ from their neighbors",
        text: `
Each match is compared with the median of its neighbors. A flagged match is never replaced, because it is a measurement of one particle.`,
      },
      {
        key: "particles.tracks",
        title: "Tracks",
        tip: "Length and gaps of the particle tracks",
        text: `
- **Shortest track kept** removes tracks with fewer observations.
- **Bridge gaps of up to** continues a track when its particle is not detected in that many successive frames.`,
      },
    ],
  },
  {
    key: "run",
    title: "Run",
    items: [
      {
        key: "run.run",
        title: "Processing the recording",
        tip: "What a run writes, and what canceling keeps",
        text: `
- **PIV and PTV, per pair**: each result is written as soon as it is complete, and the results viewer shows the latest one. Canceling keeps the completed pairs.
- **Ensemble**: all pairs give one result. Canceling keeps no result.
- **Tracking**: all frames give one set of tracks. Canceling keeps no result.`,
      },
      {
        key: "run.output",
        title: "Output file",
        tip: "Results with the settings that produced them",
        text: `
The results file also contains the settings, so **Reuse settings…** can open it later. Without a file, the results remain in memory until the window closes. **Save results…** then writes them without another run.`,
      },
    ],
  },
  {
    key: "results",
    title: "Results",
    items: [
      {
        key: "results.display",
        title: "Display",
        tip: "Colors, units, and flagged vectors",
        text: `
- **Percentile limits** ignore a few extreme values. **Absolute limits** make several results comparable.
- **Physical units** needs a physical scale. Without it, positions are in pixels and displacements are per frame pair.
- **Flagged vectors** selects whether derived fields, profiles, and circulation use them. A flagged vector contains a replacement value when the run replaced it.`,
      },
      {
        key: "results.tools",
        title: "Inspect, Profile, and Circulation",
        tip: "Reads values from the results viewer",
        text: `
- **Inspect**: click a vector.
- **Profile**: click two points to sample the shown field along a line. Drag a point to move it. A click away from the points starts a new line.
- **Circulation**: click the vertices of a contour, then right-click to close it. Drag a vertex to move it, or click it and press Delete to remove it.

**Reading** shows the values. Profile and circulation need a planar PIV result.`,
      },
      {
        key: "results.validation",
        title: "Validating again",
        tip: "Tries other thresholds without a new run",
        text: `
**Revalidate results** replaces the run's flags with the flags of these settings, for the display only. The results file does not change. Copy the useful thresholds to the pass settings and run again to store them.`,
      },
    ],
  },
];
