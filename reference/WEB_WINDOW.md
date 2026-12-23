# Replacing the Qt window with a web view

Plan for moving HammerheadGUI from Qt Quick and Makie to a browser page served by
a Julia process, shown in a Tauri desktop window or in the browser. It reverses
the Qt decision of 2026-10-03 (ROADMAP.md, section 2). Status is tracked in the
phase lists below.

## Why

Qt and GLMakie account for most of what is fragile in HammerheadGUI: the rule
that a canvas may never be destroyed or gain a plot, the crash when a GLFW
context and a Qt window share a process, the environment-variable workaround for
the style library on Windows, the 700 traced precompile statements, and the
blocked Julia session while a window is open. The window needs about 16.5 s to
appear on a warm start. None of these are faults in the workflow, and none
of them can be fixed from this repository.

[BriareusGUI](https://github.com/stillyslalom/Briareus.jl) made the same move and
has the parts working: a toolkit-free presenter, a session server (HTTP and one
WebSocket), a TypeScript protocol generated from Julia, a React and Three.js page,
a Tauri window, and installers built by its release workflow.

What was measured for Hammerhead, in a 4-core Linux container without a GPU:

| Check | Result |
|---|---|
| Controller tests with no graphics package loaded | 713 of 713 pass after phase 1 |
| Load controllers, HTTP, and JSON; build a `PlanarWorkflow` | 3.4 s process start to finish, with a precompile workload |
| 29-megapixel frame, disk to browser texture | about 0.3 s (software rendering) |

The frame rate on a real GPU is not measured. That is the gate after phase 2.

## Design

**Process.** `hammerhead serve` starts a Julia process that owns the controllers
and the presenter, listens on the loopback address, and requires a token. The
Tauri window starts it and shows the page. `hammerhead()` in a Julia session
starts the same server in that session, opens the page, and returns immediately,
so the REPL stays usable. `result_explorer(r)` becomes a page on that server.

**Data.** Text and values go over the WebSocket as presenter changes. Frames,
fields, and vectors go over HTTP as binary arrays under a revision number. The
page asks for a max-pooled overview when it is zoomed out and for full-resolution
tiles when it is zoomed in, so single bright particles stay visible. Number
formatting and labels stay in Julia.

**Files.** A page cannot see the server's paths, so opening and saving use a folder
browser served by Julia. Inside the Tauri window the native dialogs are used.

**Page delivery.** A registered package must contain the built page, or a user who
installs from the General registry gets no window. The page is built in CI and
attached to the release, and the package downloads it as an artifact. Phase 5
decides between this and committing the built page, which needs no download and
adds about 3 MB per release to the repository.

### Layout

The window changes from a wizard to panes, with the steps kept as an outline.

- **Left:** session outline. The present steps (Images, Calibration, Prepare,
  Passes, Run, Results) with their status dots and one-line summaries. Selecting
  one opens its settings; it does not change what the viewers show.
- **Center:** dockable viewers. An image viewer, a results viewer, and in stereo a
  disparity viewer, with axes in physical units when a scale is set. Each has
  layer toggles (mask, region, window outlines, test vectors, run vectors,
  detected particles) and an explicit tool palette (probe, mask, region, scale;
  profile and circulation on results).
- **Right:** inspector with the settings of the selected outline entry.
- **Bottom:** plots, pair-test summary, and run log, above a pair, frame, and
  camera scrubber that is always visible.
- **Everywhere:** Test and Run buttons with the current problem, if any.

The wizard ties three choices to the open step: what the image shows, what a click
does, and which settings are visible. Panes need them separate, and that change is
in the controllers. It is phase 1.

## Phases

**1. Separate the presenter, with the Qt window still working**

- [x] `wf.viewer` holds the picture, the tool, and the overlays; `step_viewer` is
  the only place where the step decides them. `viewer_image`, `viewer_arrows`,
  and `viewer_windows` return what to draw as plain data.
- [x] `HammerheadGUI.Presenters` holds the properties, rows, and commands. The Qt
  shell is one consumer of it.
- [ ] A lab user exercises the present window, so that the new inspector pages
  answer observed problems (ROADMAP.md, section 2).

**2. Server, image viewer, and shell**

- [x] Session server and generated protocol, copied from BriareusGUI and adapted.
  A shared package is extracted only after both applications work.
- [x] Image viewer: frames with overview and tiles, contrast, mask and region
  layers, vectors, and tools through `canvas_click!`.
- [x] Docked layout, session outline, and scrubber.
- [x] Tauri window: the shell of BriareusGUI with one file-dialog command. It has
  run on Linux (WebKitGTK), not yet on Windows.
- [ ] **Gate.** In the Tauri window on the Windows development machine: at least
  60 frames per second when panning a 2048² image with 16,000 vectors, and a
  29-megapixel pair that opens and pans without stalls. Otherwise stop here:
  phase 1 stands by itself and the Qt window stays. The steps are below.

To check the gate, in `HammerheadGUI/frontend` with Node 22, Rust, and Julia:

```bash
npm ci
npm run bench -- bench-frames     # writes a 2048² pair and a 29-megapixel pair
npm run build
npm run window                    # the Tauri window; `npm run window:build` for a release build
```

Add the 2048² pair, set the passes to the medium preset, which gives about 16,000
vectors, and choose *Test pair 1*. Then choose *View*, *Measure the frame rate*. The
dialog reports the rate, the slowest frames, and the graphics device, which must
not be a software renderer. Repeat with the 29-megapixel pair. In a Linux
container with software rendering and Chromium, the 29-megapixel pair appeared in
1.2 s and panned at 30 frames per second.

First use, measured in the same container with the compiled package: the server listens
0.2 s after the package has loaded (12 to 16 s, mostly Qt and GLMakie), and the first
picture appears 0.4 s after its files are chosen. The first pair test compiles for 2 to
3 s, and the page shows *testing…* only after about 2 s of that. Later tests answer
within 0.1 s. The window's precompile workload cannot remove this: Julia
saves a dependency's compiled method only if it is reachable from the package that
precompiles, and `run_piv` reaches `piv_pass` by dynamic dispatch. A precompile
workload in Hammerhead itself would remove it (ROADMAP.md, section 3).

**3. Settings and results**

- [x] Inspector pages: images, preprocessing, mask, region, scale, passes, compute,
  and run.
- [x] Results viewer, the inspect, profile, and circulation tools, and plots.
- [x] Particle analysis and tracking overlays.

**4. Stereo**

- [x] Calibration plates, residuals, grid, and self-calibration with the disparity
  viewer. The disparity map is drawn in the image viewer.
- [ ] Calibration and self-calibration review pages for script use.

**5. Cut over**

- [ ] Remove the Qt shell, the QML pages, the Makie canvases, and the GLMakie views
  in one release, with no period of two supported windows.
- [ ] Remove `step_viewer` and `_follow_steps!`.
- [ ] Rewrite the GUI how-to pages, the tour's screenshots, and the CI jobs.
- [ ] Page delivery for registry installs.

**6. Installers**

- [ ] PackageCompiler application and Tauri bundle for Windows and macOS, and an
  archive for Linux, from a release workflow.
- [ ] The GPU package manager described below.

## GPU packages in an installed application

The CUDA and AMDGPU packages cannot be compiled into one installer for everyone:
each adds a device stack that most users do not need, and CUDA downloads the runtime
that matches the installed driver. The installed application adds the
chosen package on request instead, with the Julia executable that PackageCompiler
already bundles.

A trial build tested this route. It compiled the core and the controllers with
`create_app` (Julia 1.12.4, PackageCompiler 2.4.7, Linux). The application's
`bin/julia` then installed each GPU package into an empty user folder, with the
build machine's Julia and package folders hidden:

| Step | AMDGPU 2.13.1 | CUDA 6.6.0, after AMDGPU |
|---|---|---|
| Add the package, with a registry already present | 21 s | 27 s |
| Precompile against the application's system image | 108 s | 114 s |
| First `use_gpu!` | 21.9 s | 17.2 s |
| `HammerheadAMDGPUExt` or `HammerheadCUDAExt` active | yes | yes |

In an earlier run, cloning the registry from GitHub added about 90 s, and a later
start loaded AMDGPU in 2.1 s. The two packages and their downloads took about 0.9 GB
on disk, and the registry clone took another 1 GB. The application still started and
loaded either package after its folder was moved.

`use_gpu!` needed no change. The container has no GPU, so it reported that the package
found no working GPU, which is the correct answer there. A computation on a device
from an installed application has not been tried.

The trial also showed what the build must provide:

- **Relocated package paths.** The system image records where each package's source
  was on the build machine, and `pkgversion` reads the `Project.toml` there. In the
  first trial that file was missing, `pkgversion` returned `nothing`, and AMDGPU did
  not compile. The remedy is a script that `create_app` runs while it writes the
  image (its `script` keyword). It records every path under the standard library
  prefix, which Julia replaces at run time, and collects the `Project.toml` files to
  ship with the application:

  ```julia
  let build = normpath(Sys.BUILD_STDLIB_PATH), std = normpath(Sys.STDLIB)
      for o in values(Base.pkgorigins)
          o.path === nothing && continue
          path = normpath(Base.fixup_stdlib_path(o.path))
          root = dirname(path)
          while !isfile(joinpath(root, "Project.toml")) && dirname(root) != root
              root = dirname(root)
          end
          isfile(joinpath(root, "Project.toml")) || continue
          if startswith(path, std)
              o.path = joinpath(build, relpath(path, std))
          else
              key = joinpath(".packages", basename(dirname(root)) * "-" * basename(root))
              mkpath(joinpath(ENV["HH_STAGE"], key))
              cp(joinpath(root, "Project.toml"),
                 joinpath(ENV["HH_STAGE"], key, "Project.toml"); force = true)
              o.path = joinpath(build, key, relpath(path, root))
          end
      end
  end
  ```

  The build then copies the collected `.packages` folder into the application's
  `share/julia/stdlib/v1.12`. `Base.pkgorigins` and `Base.fixup_stdlib_path` are
  internal to Julia, so each new Julia version needs the check in the first work item.
- **Versions resolved together.** An application resolved without the GPU packages
  selected KernelInterface 0.5.0, which both AMDGPU and CUDA reject, so neither could be
  added. Resolving Hammerhead, CUDA, and AMDGPU together moves two packages
  (KernelInterface to 0.4.7, KernelAbstractions to 0.10.9). The release build must
  resolve this joint set, build from it without the GPU packages, and ship its
  manifest. The application then adds a package with `PRESERVE_ALL`, which moved no
  pinned version.
- **Standard library sources.** PackageCompiler leaves them out, and Pkg cannot be
  loaded without them. Copying `share/julia/stdlib` adds 16 MB.
- **A registered Hammerhead.** The extension's source file is found through the
  user environment's manifest, so the environment must contain Hammerhead at the
  version in the system image. The trial used a local copy. A release build uses the
  registered version, which Pkg downloads.
- **MKL.** The application downloaded MKL and its OpenMP runtime (about 725 MB)
  on first launch, into its folder or the user's package folder, although FFTW does
  not use it by default. The build must prevent this download.
- **Memory.** The process that compiles the system image reached at least 8.3 GB at `-O1` with one image thread,
  and ran out of memory on a 16 GB machine at the default optimization level with
  other work running. The application was 1.6 GB before any GPU package. Of that,
  the POCL library of KernelAbstractions 0.10 takes 310 MB.

The work items follow from this:

- [ ] Joint resolution, relocated paths, and the shipped manifest in the release build,
  with a check that both GPU packages can still be added and loaded. The check must
  hide the build machine's Julia and package folders, since the first trial passed
  only because they were present.
- [ ] `install_gpu_support(package)` in the controllers: runs the bundled Julia as a
  separate process, reports progress, can be canceled, and leaves the previous
  environment in place until the new one loads.
- [ ] A user folder per application version for the environment and compiled files.
  After an update, the application repeats the installation, because
  compiled files are valid for one system image only.
- [ ] A Compute page: detected device vendor, install and remove, download
  size, and the reason when no device works (for example, a missing driver).
- [ ] Removal deletes the user folder. Uninstalling the application offers it as well.
- [ ] A device run from the installed application on NVIDIA and AMD hardware under
  Windows.

The driver stays the user's responsibility: the NVIDIA driver, or ROCm for AMD. A
computer without internet access keeps the CPU path, or a Julia installation with the
packages.

If the compile step proves unreliable on users' machines, the alternative is a
separate installer per vendor with the GPU package in the system image. It needs no
compilation after installation, but it multiplies the release builds and their
size, so it is the second choice.

## Not yet verified

- Frame rate and memory with a real GPU, WebView2 on Windows, and WKWebView on
  macOS.
- GPU package installation on Windows, where path lengths, antivirus scans, and
  locked libraries behave differently, and with Pkg's package server instead of a
  cloned registry.
- Loading a newly installed GPU package into the running application without a
  restart. The trial started a new process.
- Whether a site's security software permits an installed application to download
  and compile packages into the user's folder.
