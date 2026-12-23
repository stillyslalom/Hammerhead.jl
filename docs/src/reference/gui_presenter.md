```@meta
CurrentModule = HammerheadGUI
```

# GUI presenter and viewer state

These layers lie between the workflow controllers ([GUI reference](gui.md)) and
the window. Neither needs a window toolkit.

```@index
Pages = ["gui_presenter.md"]
```

## Presenter

A [`Presenter`](@ref Presenters.Presenter) holds the text and values a window
shows for a workflow and runs the window's commands, without a window toolkit.
The Qt window is one consumer of it: it shows the presenter's properties and
rows, applies each reported [`Change`](@ref Presenters.Change), and calls
[`tick!`](@ref Presenters.tick!) between frames.

```@autodocs
Modules = [HammerheadGUI.Presenters]
```

## Viewer state

`wf.viewer` holds a [`ViewerState`](@ref Controllers.ViewerState): the picture
shown, the tool that clicks go to, and the overlays. The window derives it from
the open step ([`step_viewer`](@ref Controllers.step_viewer)), and
[`set_viewer!`](@ref Controllers.set_viewer!) changes it directly.
[`viewer_image`](@ref Controllers.viewer_image),
[`viewer_arrows`](@ref Controllers.viewer_arrows), and
[`viewer_windows`](@ref Controllers.viewer_windows) return what to draw.

```@autodocs
Modules = [HammerheadGUI.Controllers]
Order = [:module, :type, :function, :constant, :macro]
Pages = ["controllers/viewer.jl", "controllers/viewer_content.jl"]
```
