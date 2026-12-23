// Starts a Hammerhead session server as a child process and reads the line that reports its
// port and token. The development script and the server tests share this file.

import { spawn } from "node:child_process";
import { dirname, resolve } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";

const packageDir = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");

/**
 * Start `hammerhead serve` and resolve once the server listens.
 *
 * With the environment variable `HAMMERHEAD_SERVE` set to a built `hammerhead` executable,
 * that executable runs. Otherwise Julia runs the package from this checkout, which
 * takes longer to start.
 *
 * @param {{ settings?: string, stereo?: boolean, port?: number }} [options] a settings file to open, a stereo session, and a fixed port
 * @returns {Promise<{ port: number, token: string, process: import("node:child_process").ChildProcess, stop: () => void }>}
 */
export function startServer(options = {}) {
  // The server stops when its standard input ends. This process holds the other end of
  // that pipe, so the server also stops when this process ends for any reason. Killing
  // the child is not enough: `julia` is often a launcher, and the server that the
  // launcher started keeps running after the launcher is killed.
  const args = ["serve", "--exit-on-eof"];
  if (options.settings !== undefined) args.push(options.settings);
  if (options.stereo === true) args.push("--stereo");
  if (options.port !== undefined) args.push("--port", String(options.port));
  const executable = process.env.HAMMERHEAD_SERVE;
  const stdio = ["pipe", "pipe", "inherit"];
  // The package still loads Qt, which needs a platform on a machine without a display.
  const headless = process.platform === "linux" && !process.env.DISPLAY && !process.env.WAYLAND_DISPLAY;
  const env = headless ? { QT_QPA_PLATFORM: "offscreen", ...process.env } : process.env;
  const child = executable
    ? spawn(executable, args, { stdio, env })
    : spawn(process.env.JULIA ?? "julia", [`--project=${packageDir}`, "--threads=auto", "-e", "using HammerheadGUI; exit(HammerheadGUI.Sessions._main(ARGS))", ...args], { stdio, env });
  const stop = () => child.stdin.end();
  return new Promise((resolvePromise, reject) => {
    const lines = createInterface({ input: child.stdout });
    lines.once("line", (line) => {
      try {
        const info = JSON.parse(line);
        resolvePromise({ port: info.port, token: info.token, process: child, stop });
      } catch {
        reject(new Error(`the session server printed an unexpected line: ${line}`));
      }
    });
    child.once("error", reject);
    child.once("exit", (code) => reject(new Error(`the session server stopped with code ${code} before it listened`)));
  });
}
