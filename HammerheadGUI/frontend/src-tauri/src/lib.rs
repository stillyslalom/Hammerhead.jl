//! The Hammerhead desktop window.
//!
//! The window is a webview that shows the frontend. This shell starts a Hammerhead session
//! server (`hammerhead serve`) as a child process, reads the line that reports the server's
//! port and token, and passes both to the page. It also stores the pane layout in the
//! application's configuration directory and saves pictures through a native dialog.
//! The state of a session stays in the session server.

use std::ffi::OsString;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};

use serde::Serialize;
use tauri::{AppHandle, Manager, RunEvent, State};
use tauri_plugin_dialog::DialogExt;

/// Where the page connects: the session server's port on 127.0.0.1 and its token.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Endpoint {
    pub port: u16,
    pub token: String,
}

/// Parse the line of JSON that `hammerhead serve` prints once it listens.
pub fn parse_ready_line(line: &str) -> Result<Endpoint, String> {
    let unexpected = || format!("The session server printed an unexpected line: {line}");
    let value: serde_json::Value = serde_json::from_str(line).map_err(|_| unexpected())?;
    if value.get("hammerhead").and_then(|v| v.as_str()) != Some("serve") {
        return Err(unexpected());
    }
    let port = value.get("port").and_then(|v| v.as_u64()).and_then(|p| u16::try_from(p).ok());
    let token = value.get("token").and_then(|v| v.as_str());
    match (port, token) {
        (Some(port), Some(token)) if port > 0 && !token.is_empty() => Ok(Endpoint { port, token: token.to_string() }),
        _ => Err(unexpected()),
    }
}

/// The `hammerhead` executable that an installer places among the application's resources,
/// in the folder `backend` (`tauri.bundle.conf.json`), if it is there.
pub fn bundled_server(resources: Option<PathBuf>) -> Option<String> {
    let name = if cfg!(windows) { "hammerhead.exe" } else { "hammerhead" };
    let exe = resources?.join("backend").join("bin").join(name);
    exe.is_file().then(|| exe.to_string_lossy().into_owned())
}

/// The program and the arguments that start the session server.
///
/// With `serve`, a built `hammerhead` executable runs. `serve` comes from the environment
/// variable `HAMMERHEAD_SERVE`, or from the installer's bundled executable otherwise. Without
/// `serve`, `julia` runs the package in the directory `project`, which takes longer to
/// start. `session` holds the session's arguments ([`session_arguments`]). The arguments set no thread count, so the
/// server reads its thread count from `JULIA_NUM_THREADS` ([`server_threads`]).
pub fn server_invocation(serve: Option<&str>, julia: &str, project: &str, session: &[String]) -> (String, Vec<String>) {
    let (program, mut args) = match serve {
        Some(executable) => (executable.to_string(), Vec::new()),
        None => (
            julia.to_string(),
            vec![
                format!("--project={project}"),
                "-e".to_string(),
                "using HammerheadGUI; exit(HammerheadGUI.Sessions._main(ARGS))".to_string(),
            ],
        ),
    };
    args.push("serve".to_string());
    // The server stops when this process ends, because the server's input then closes.
    args.push("--exit-on-eof".to_string());
    args.extend_from_slice(session);
    (program, args)
}

/// The value of `JULIA_NUM_THREADS` for the session server, given its value in the
/// window's environment and the number of performance cores ([`performance_cores`]). A
/// built `hammerhead` executable reads its thread count only from this variable and
/// otherwise runs on one thread. A value set by the user passes through unchanged. When
/// the variable is unset or empty, the server runs one thread per performance core, or
/// `auto` (one thread per CPU thread) when the core count is unknown.
pub fn server_threads(current: Option<OsString>, cores: Option<usize>) -> OsString {
    match (current.filter(|value| !value.is_empty()), cores.filter(|&n| n > 0)) {
        (Some(value), _) => value,
        (None, Some(n)) => OsString::from(n.to_string()),
        (None, None) => OsString::from("auto"),
    }
}

/// The number of physical performance cores that this process may use. On a hybrid CPU,
/// such as an Intel Core i9-12900K with 8 performance and 8 efficiency cores, the count
/// excludes the efficiency cores and the second hardware thread of each core. Julia
/// threads that run BLAS or long loops gain little from either. Each thread also commits
/// its stack and an OpenBLAS buffer on Windows. The count is at most the number of CPU
/// threads available to the process, and it is `None` when detection fails.
fn performance_cores() -> Option<usize> {
    let cores = gdt_cpus::num_performance_cores().ok()?;
    let available = std::thread::available_parallelism().map_or(cores, |n| n.get());
    Some(cores.min(available))
}

/// The arguments of the application's command line that the session server also takes: a
/// settings file to open, and `--stereo` for a two-camera session.
pub fn session_arguments<I: IntoIterator<Item = String>>(args: I) -> Vec<String> {
    let given: Vec<String> = args.into_iter().skip(1).collect();
    let file = given.iter().find(|arg| !arg.starts_with('-')).cloned();
    let stereo = given.iter().find(|arg| *arg == "--stereo").cloned();
    file.into_iter().chain(stereo).collect()
}

enum Start {
    Pending,
    Ready(Endpoint),
    Failed(String),
}

struct ServerState {
    start: Start,
    child: Option<Child>,
    stopped: bool,
}

/// The session server of this window: how its start went, and the child process.
struct Server {
    state: Mutex<ServerState>,
    changed: Condvar,
}

impl Server {
    fn new() -> Self {
        Server { state: Mutex::new(ServerState { start: Start::Pending, child: None, stopped: false }), changed: Condvar::new() }
    }

    fn finish(&self, start: Start) {
        self.state.lock().unwrap().start = start;
        self.changed.notify_all();
    }

    /// Wait until the server listens or has failed to start.
    fn endpoint(&self) -> Result<Endpoint, String> {
        let mut state = self.state.lock().unwrap();
        loop {
            match &state.start {
                Start::Ready(endpoint) => return Ok(endpoint.clone()),
                Start::Failed(reason) => return Err(reason.clone()),
                Start::Pending => state = self.changed.wait(state).unwrap(),
            }
        }
    }

    /// Stop the server when the application exits. Closing the server's input ends a
    /// server that listens. A server that is still starting is stopped as a process.
    fn stop(&self) {
        let mut state = self.state.lock().unwrap();
        state.stopped = true;
        if let Some(mut child) = state.child.take() {
            drop(child.stdin.take());
            let listening = matches!(state.start, Start::Ready(_));
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
            while listening && std::time::Instant::now() < deadline {
                if let Ok(Some(_)) = child.try_wait() {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            kill_tree(&mut child);
        }
    }
}

// The `julia` command of juliaup is a launcher that runs Julia as its child, so on Windows
// the whole process tree is stopped.
fn kill_tree(child: &mut Child) {
    #[cfg(windows)]
    {
        let mut kill = Command::new("taskkill");
        kill.args(["/PID", &child.id().to_string(), "/T", "/F"]).stdout(Stdio::null()).stderr(Stdio::null());
        hide_console(&mut kill);
        let _ = kill.status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

// A child process of a windowed application otherwise opens a console window on Windows.
fn hide_console(command: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = command;
}

// The Julia project of a development build: the HammerheadGUI package of this checkout.
fn default_project() -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").to_string_lossy().into_owned()
}

/// Start the session server on a thread that reads its output. The first line of the
/// output reports the port and the token. The last lines of the error output explain a
/// server that stops before it listens.
fn start_server(server: Arc<Server>, session: Vec<String>, bundled: Option<String>) {
    std::thread::spawn(move || {
        let serve = std::env::var("HAMMERHEAD_SERVE").ok().or(bundled);
        let julia = std::env::var("JULIA").unwrap_or_else(|_| "julia".to_string());
        let project = std::env::var("HAMMERHEAD_PROJECT").unwrap_or_else(|_| default_project());
        let (program, args) = server_invocation(serve.as_deref(), &julia, &project, &session);
        let mut command = Command::new(&program);
        command.args(&args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        command.env("JULIA_NUM_THREADS", server_threads(std::env::var_os("JULIA_NUM_THREADS"), performance_cores()));
        hide_console(&mut command);
        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(error) => return server.finish(Start::Failed(format!("The program `{program}` did not run: {error}"))),
        };
        let stdout = child.stdout.take().expect("the output is piped");
        let stderr = child.stderr.take().expect("the error output is piped");
        {
            let mut state = server.state.lock().unwrap();
            if state.stopped {
                drop(state);
                kill_tree(&mut child);
                return;
            }
            state.child = Some(child);
        }
        let errors = Arc::new(Mutex::new(Vec::<String>::new()));
        let kept = errors.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                eprintln!("{line}");
                let mut lines = kept.lock().unwrap();
                lines.push(line);
                if lines.len() > 12 {
                    lines.remove(0);
                }
            }
        });
        let mut lines = BufReader::new(stdout).lines();
        match lines.next() {
            Some(Ok(line)) => server.finish(match parse_ready_line(&line) {
                Ok(endpoint) => Start::Ready(endpoint),
                Err(reason) => Start::Failed(reason),
            }),
            _ => {
                // The error output is read on another thread, which may still hold its last lines.
                std::thread::sleep(std::time::Duration::from_millis(200));
                let tail = errors.lock().unwrap().join("\n");
                let detail = if tail.is_empty() { String::new() } else { format!(":\n{tail}") };
                server.finish(Start::Failed(format!("The session server stopped before it listened{detail}")));
            }
        }
        // Read the rest of the output, so that the server never waits on a full pipe.
        for _ in lines {}
    });
}

/// The session server's port and token, once the server listens.
#[tauri::command]
async fn session_endpoint(server: State<'_, Arc<Server>>) -> Result<Endpoint, String> {
    let server = server.inner().clone();
    tauri::async_runtime::spawn_blocking(move || server.endpoint()).await.map_err(|error| error.to_string())?
}

fn layout_file(app: &AppHandle) -> Result<PathBuf, String> {
    Ok(app.path().app_config_dir().map_err(|error| error.to_string())?.join("layout.json"))
}

/// The saved pane layout, or nothing before the first save.
#[tauri::command]
fn load_layout(app: AppHandle) -> Option<String> {
    std::fs::read_to_string(layout_file(&app).ok()?).ok()
}

/// Keep the pane layout in the application's configuration directory.
#[tauri::command]
fn save_layout(app: AppHandle, text: String) -> Result<(), String> {
    let file = layout_file(&app)?;
    if let Some(folder) = file.parent() {
        std::fs::create_dir_all(folder).map_err(|error| error.to_string())?;
    }
    std::fs::write(file, text).map_err(|error| error.to_string())
}

/// Returns the suggested file name for an image save dialog, with the file type's display
/// name and extension. The page sends `name`. The function accepts a name that contains
/// only letters, digits, `.`, `-`, and `_` and ends in `.png` or `.svg`. Any other name
/// falls back to a default name.
pub fn picture_file(name: Option<&str>) -> (String, &'static str, &'static str) {
    let plain = |name: &&str| !name.starts_with('.') && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'));
    match name.filter(plain) {
        Some(name) if name.ends_with(".png") => (name.to_string(), "PNG image", "png"),
        Some(name) if name.ends_with(".svg") => (name.to_string(), "SVG drawing", "svg"),
        _ => ("hammerhead-view.png".to_string(), "PNG image", "png"),
    }
}

/// Opens a save dialog for an image and writes the image to the selected path. The request
/// body contains the image bytes, and the `file-name` header gives the suggested name. Returns
/// `true` if a file was written.
#[tauri::command]
async fn save_picture(app: AppHandle, request: tauri::ipc::Request<'_>) -> Result<bool, String> {
    let tauri::ipc::InvokeBody::Raw(bytes) = request.body() else {
        return Err("The picture must arrive as bytes.".to_string());
    };
    let bytes = bytes.clone();
    let (name, kind, extension) = picture_file(request.headers().get("file-name").and_then(|value| value.to_str().ok()));
    let choice = app.dialog().file().add_filter(kind, &[extension]).set_file_name(name).blocking_save_file();
    let Some(path) = choice.and_then(|file| file.into_path().ok()) else {
        return Ok(false);
    };
    std::fs::write(path, bytes).map_err(|error| error.to_string())?;
    Ok(true)
}

/// One line of a file dialog's type list: a name and the file extensions that it shows.
#[derive(serde::Deserialize)]
struct FileFilter {
    name: String,
    extensions: Vec<String>,
}

/// The kinds of file dialog that the page asks for.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Choice {
    Open,
    OpenMany,
    Folder,
    Save,
}

/// Opens a file dialog and returns the selected paths: one path, several for `OpenMany`,
/// and none when the user cancels. `name` is the suggested name of a file to write, which
/// the session server writes.
#[tauri::command]
async fn choose_file(app: AppHandle, kind: Choice, title: String, filters: Vec<FileFilter>, name: String) -> Vec<String> {
    let mut dialog = app.dialog().file().set_title(title);
    for filter in filters.iter().filter(|_| kind != Choice::Folder) {
        let every = ["*"];
        let named: Vec<&str> = filter.extensions.iter().map(String::as_str).collect();
        dialog = dialog.add_filter(&filter.name, if named.is_empty() { &every } else { &named });
    }
    let chosen = match kind {
        Choice::Open => dialog.blocking_pick_file().into_iter().collect(),
        Choice::OpenMany => dialog.blocking_pick_files().unwrap_or_default(),
        Choice::Folder => dialog.blocking_pick_folder().into_iter().collect(),
        Choice::Save => dialog.set_file_name(name).blocking_save_file().into_iter().collect::<Vec<_>>(),
    };
    chosen.into_iter().filter_map(|file| file.into_path().ok()).map(|path| path.to_string_lossy().into_owned()).collect()
}

/// A rectangle in physical screen pixels: the top-left corner and the size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// The title-bar height, in pixels, that must lie on a screen.
const TITLE_BAR: i32 = 32;
/// The minimum title-bar width, in pixels, that must lie on one screen.
const TITLE_GRIP: i32 = 120;

/// Returns `true` when the window's title bar lies on one of the monitor work areas, so
/// that the user can move the window. The window's top strip must lie on one work area
/// over a width of `TITLE_GRIP` pixels, or over the full window width for a narrower
/// window. The window-state plugin restores a saved position when any window corner lies
/// on a monitor, so the plugin can restore a window whose title bar lies above or beside
/// every screen.
pub fn title_bar_on_screen(window: ScreenRect, work_areas: &[ScreenRect]) -> bool {
    let grip = TITLE_GRIP.min(window.width as i32);
    work_areas.iter().any(|area| {
        let overlap = (window.x + window.width as i32).min(area.x + area.width as i32) - window.x.max(area.x);
        let top = window.y >= area.y && window.y + TITLE_BAR <= area.y + area.height as i32;
        top && overlap >= grip
    })
}

/// Returns the bounds that center a window on the work area `primary`. A window larger
/// than the work area shrinks to fit it.
pub fn centered_on(window: ScreenRect, primary: ScreenRect) -> ScreenRect {
    let width = window.width.min(primary.width);
    let height = window.height.min(primary.height);
    ScreenRect {
        x: primary.x + ((primary.width - width) / 2) as i32,
        y: primary.y + ((primary.height - height) / 2) as i32,
        width,
        height,
    }
}

fn work_area(monitor: &tauri::Monitor) -> ScreenRect {
    let area = monitor.work_area();
    ScreenRect { x: area.position.x, y: area.position.y, width: area.size.width, height: area.size.height }
}

/// Moves a window to the center of the primary monitor when its title bar lies on no
/// monitor, for example after the window-state plugin restores a position on a detached
/// monitor. A maximized window is left in place.
fn keep_on_screen(window: &tauri::WebviewWindow) -> Result<(), String> {
    let error = |error: tauri::Error| error.to_string();
    if window.is_maximized().map_err(error)? {
        return Ok(());
    }
    let position = window.outer_position().map_err(error)?;
    let size = window.outer_size().map_err(error)?;
    let bounds = ScreenRect { x: position.x, y: position.y, width: size.width, height: size.height };
    let monitors = window.available_monitors().map_err(error)?;
    let areas: Vec<ScreenRect> = monitors.iter().map(work_area).collect();
    if title_bar_on_screen(bounds, &areas) {
        return Ok(());
    }
    let Some(primary) = window.primary_monitor().map_err(error)?.or_else(|| monitors.into_iter().next()) else {
        return Ok(());
    };
    let target = centered_on(bounds, work_area(&primary));
    if target.width != bounds.width || target.height != bounds.height {
        window.set_size(tauri::PhysicalSize::new(target.width, target.height)).map_err(error)?;
    }
    window.set_position(tauri::PhysicalPosition::new(target.x, target.y)).map_err(error)
}

pub fn run() {
    let server = Arc::new(Server::new());
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_window_state::Builder::default().build())
        .manage(server.clone())
        .invoke_handler(tauri::generate_handler![
            session_endpoint,
            load_layout,
            save_layout,
            save_picture,
            choose_file
        ])
        .setup(move |app| {
            let bundled = bundled_server(app.path().resource_dir().ok());
            start_server(server.clone(), session_arguments(std::env::args()), bundled);
            if let Some(main) = app.get_webview_window("main") {
                let _ = keep_on_screen(&main);
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("the Hammerhead window did not start");
    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            handle.state::<Arc<Server>>().stop();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_ready_line() {
        let line = r#"{"hammerhead":"serve","protocol":3,"port":51234,"token":"abc123"}"#;
        assert_eq!(parse_ready_line(line), Ok(Endpoint { port: 51234, token: "abc123".to_string() }));
        // another program's line, a line that is no JSON, and a line without a usable port or token
        assert!(parse_ready_line(r#"{"hammerhead":"other","port":1,"token":"t"}"#).is_err());
        assert!(parse_ready_line("Precompiling HammerheadGUI...").is_err());
        assert!(parse_ready_line(r#"{"hammerhead":"serve","port":0,"token":"t"}"#).is_err());
        assert!(parse_ready_line(r#"{"hammerhead":"serve","port":70000,"token":"t"}"#).is_err());
        assert!(parse_ready_line(r#"{"hammerhead":"serve","port":8000,"token":""}"#).is_err());
    }

    #[test]
    fn builds_the_server_command() {
        let (program, args) = server_invocation(Some("C:/apps/hammerhead.exe"), "julia", "unused", &["run.toml".to_string()]);
        assert_eq!(program, "C:/apps/hammerhead.exe");
        assert_eq!(args, ["serve", "--exit-on-eof", "run.toml"]);
        let (program, args) = server_invocation(None, "julia", "/checkout/HammerheadGUI", &[]);
        assert_eq!(program, "julia");
        assert_eq!(args[0], "--project=/checkout/HammerheadGUI");
        assert_eq!(args[args.len() - 2..], ["serve", "--exit-on-eof"]);
        assert!(args.contains(&"-e".to_string()));
        assert!(!args.iter().any(|arg| arg.starts_with("--threads") || arg.starts_with("-t")));
    }

    #[test]
    fn sets_the_server_threads() {
        // one thread per performance core, unless the user sets the variable
        assert_eq!(server_threads(None, Some(8)), OsString::from("8"));
        assert_eq!(server_threads(Some(OsString::new()), Some(8)), OsString::from("8"));
        assert_eq!(server_threads(Some(OsString::from("3")), Some(8)), OsString::from("3"));
        assert_eq!(server_threads(Some(OsString::from("4,1")), None), OsString::from("4,1"));
        // `auto` when the core count is unknown
        assert_eq!(server_threads(None, None), OsString::from("auto"));
        assert_eq!(server_threads(None, Some(0)), OsString::from("auto"));
        // this machine's count is positive and at most its CPU threads
        let cores = performance_cores().expect("the performance cores are detected");
        assert!(cores >= 1 && cores <= std::thread::available_parallelism().unwrap().get());
    }

    #[test]
    fn finds_the_bundled_server() {
        let dir = std::env::temp_dir().join(format!("hammerhead-bundle-{}", std::process::id()));
        let bin = dir.join("backend").join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        assert_eq!(bundled_server(Some(dir.clone())), None);
        assert_eq!(bundled_server(None), None);
        let exe = bin.join(if cfg!(windows) { "hammerhead.exe" } else { "hammerhead" });
        std::fs::write(&exe, b"").unwrap();
        assert_eq!(bundled_server(Some(dir.clone())), Some(exe.to_string_lossy().into_owned()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn names_a_saved_picture() {
        assert_eq!(picture_file(Some("hammerhead-results.svg")), ("hammerhead-results.svg".to_string(), "SVG drawing", "svg"));
        assert_eq!(picture_file(Some("hammerhead-image.png")), ("hammerhead-image.png".to_string(), "PNG image", "png"));
        // Missing names, unsupported file types, and paths fall back to the default name.
        let fallback = ("hammerhead-view.png".to_string(), "PNG image", "png");
        assert_eq!(picture_file(None), fallback);
        assert_eq!(picture_file(Some("view.exe")), fallback);
        assert_eq!(picture_file(Some("../view.png")), fallback);
        assert_eq!(picture_file(Some(".png")), fallback);
    }

    #[test]
    fn checks_that_a_title_bar_lies_on_a_screen() {
        let rect = |x, y, width, height| ScreenRect { x, y, width, height };
        // The primary screen lies at the origin, and a second screen lies to its right.
        let screens = [rect(0, 0, 1920, 1040), rect(1920, 0, 2560, 1400)];
        assert!(title_bar_on_screen(rect(100, 100, 760, 560), &screens));
        assert!(title_bar_on_screen(rect(3000, 200, 760, 560), &screens));
        // A window that spans both screens passes with 200 pixels of its title bar on the first.
        assert!(title_bar_on_screen(rect(1720, 50, 760, 560), &screens));
        // With the second screen detached, the plugin restores this window because its
        // bottom-left corner lies on the primary screen, but its title bar lies above that screen.
        assert!(!title_bar_on_screen(rect(400, -540, 760, 560), &screens[..1]));
        // Neither a window on the detached screen nor a window with 60 pixels of title bar
        // on the primary screen passes.
        assert!(!title_bar_on_screen(rect(3000, 200, 760, 560), &screens[..1]));
        assert!(!title_bar_on_screen(rect(1860, 100, 760, 560), &screens[..1]));
        // A narrow window passes only with its full width on a screen.
        assert!(title_bar_on_screen(rect(0, 0, 80, 300), &screens));
        assert!(!title_bar_on_screen(rect(1900, 0, 80, 300), &screens[..1]));
        assert!(!title_bar_on_screen(rect(100, 100, 760, 560), &[]));
    }

    #[test]
    fn centers_a_window_on_the_primary_screen() {
        let rect = |x, y, width, height| ScreenRect { x, y, width, height };
        let primary = rect(0, 0, 1920, 1040);
        assert_eq!(centered_on(rect(3000, 200, 760, 560), primary), rect(580, 240, 760, 560));
        // A window larger than the screen shrinks to the screen size.
        assert_eq!(centered_on(rect(-3000, 0, 2560, 1400), primary), primary);
        // This primary screen's work area starts below a taskbar at the top of the screen.
        assert_eq!(centered_on(rect(0, 0, 760, 560), rect(0, 40, 1920, 1040)), rect(580, 280, 760, 560));
    }

    #[test]
    fn finds_the_session_arguments() {
        let args = |list: &[&str]| session_arguments(list.iter().map(|s| s.to_string()));
        assert_eq!(args(&["hammerhead", "run.toml"]), ["run.toml"]);
        assert_eq!(args(&["hammerhead", "--stereo", "a.jld2", "b.jld2", "--flag"]), ["a.jld2", "--stereo"]);
        assert!(args(&["hammerhead"]).is_empty());
    }

    #[test]
    fn reads_the_kinds_of_file_dialog() {
        let kinds: Vec<Choice> = serde_json::from_str(r#"["open", "openMany", "folder", "save"]"#).unwrap();
        assert_eq!(kinds, [Choice::Open, Choice::OpenMany, Choice::Folder, Choice::Save]);
    }

    #[test]
    fn reports_a_start_to_every_waiter() {
        let server = Arc::new(Server::new());
        let waiter = {
            let server = server.clone();
            std::thread::spawn(move || server.endpoint())
        };
        server.finish(Start::Ready(Endpoint { port: 9, token: "t".to_string() }));
        assert_eq!(waiter.join().unwrap(), Ok(Endpoint { port: 9, token: "t".to_string() }));
        assert_eq!(server.endpoint().unwrap().port, 9);
        let failed = Server::new();
        failed.finish(Start::Failed("no julia".to_string()));
        assert_eq!(failed.endpoint(), Err("no julia".to_string()));
    }
}
