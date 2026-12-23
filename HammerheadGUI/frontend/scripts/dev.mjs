// Starts a session server and the Vite development server, and prints the page address
// with the server's port and token:
//
//     npm run dev -- [settings.toml] [--stereo]

import { createServer } from "vite";
import { startServer } from "./serve.mjs";

const args = process.argv.slice(2);
const stereo = args.includes("--stereo");
const settings = args.find((arg) => !arg.startsWith("--"));
console.log("Starting the session server…");
const server = await startServer({ settings, stereo });
const vite = await createServer();
await vite.listen();
const address = vite.resolvedUrls?.local[0] ?? "http://127.0.0.1:5173/";
console.log(`\nOpen ${address}?port=${server.port}&token=${server.token}\n`);

const stop = async () => {
  server.stop();
  await vite.close();
  process.exit(0);
};
process.on("SIGINT", stop);
process.on("SIGTERM", stop);
server.process.once("exit", () => {
  console.log("The session server stopped.");
  void stop();
});
