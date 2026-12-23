```@meta
CurrentModule = HammerheadGUI
```

# GUI session server

The web window is under development beside the Qt window. Julia holds the
session and serves it on 127.0.0.1, and the page in the browser draws it.
[`browser_window`](@ref) starts both from the REPL, and the `hammerhead`
command does so from a terminal. [`browser_review`](@ref) opens a calibration fit, a
self-calibration report, or results from a script. [`serve_session`](@ref) documents the
endpoints and messages for other clients.

```@index
Pages = ["gui_server.md"]
```

## Server

```@autodocs
Modules = [HammerheadGUI.Sessions]
```

## Viewer layers

The viewers' content travels as layers of plain data with a revision number
each, so a client requests only what changed. Pictures are cut into tiles of a
pyramid of reduced sizes.

```@autodocs
Modules = [HammerheadGUI.Controllers]
Pages = ["controllers/viewer_layers.jl"]
```
