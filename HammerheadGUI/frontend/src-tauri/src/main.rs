// A release build on Windows opens no console window beside the application window.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    hammerhead_shell::run()
}
