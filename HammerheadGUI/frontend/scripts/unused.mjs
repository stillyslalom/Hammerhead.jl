// Lists the presenter's `hh_*` commands, property keys, and row models that no frontend
// source uses. Wire each listed name into the frontend, or delete it from
// the presenter. Names that only the Qt window uses are listed in `QT_ONLY` until that
// window is removed.
//
//   node scripts/unused.mjs           grouped lists and counts
//   node scripts/unused.mjs --json    the same lists as JSON
//
// The generated `src/protocol.ts` names every command, property, and row model. A name
// counts as used when it appears in a string literal or after `properties.` or `app.` in a
// source file under `src/` other than `protocol.ts` and the tests. A template literal such as
// `` `pattern${camera}` `` counts as a use of every property whose key starts with its fixed
// prefix. Comments do not count. The check is textual, so a name that appears in a string
// for another purpose also counts as used.
//
// The exit status is 1 when any name is unused.

import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const source = resolve(dirname(fileURLToPath(import.meta.url)), "..", "src");

/** Returns the member names of the interface `name` in the protocol file. */
function members(protocol, name) {
  const start = protocol.indexOf(`export interface ${name} {`);
  if (start < 0) throw new Error(`protocol.ts has no interface ${name}`);
  const body = protocol.slice(start, protocol.indexOf("\n}", start));
  return [...body.matchAll(/^ {2}(\w+)\??:/gm)].map((match) => match[1]);
}

function sourceFiles(folder) {
  return readdirSync(folder, { withFileTypes: true }).flatMap((entry) => {
    const path = join(folder, entry.name);
    if (entry.isDirectory()) return sourceFiles(path);
    const code = /\.(ts|tsx)$/.test(entry.name) && !/\.test\.tsx?$/.test(entry.name) && entry.name !== "protocol.ts";
    return code ? [path] : [];
  });
}

/** Returns the code without block comments and without line comments. */
function stripComments(text) {
  return text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/(^|[\s;{}(),])\/\/.*$/gm, "$1");
}

const protocol = readFileSync(join(source, "protocol.ts"), "utf8");
const names = {
  commands: members(protocol, "Commands"),
  properties: members(protocol, "Properties"),
  rows: members(protocol, "RowModels"),
};

const literals = new Set();
const prefixes = new Set();
for (const file of sourceFiles(source)) {
  const code = stripComments(readFileSync(file, "utf8"));
  for (const [, double, single] of code.matchAll(/"((?:[^"\\\n]|\\.)*)"|'((?:[^'\\\n]|\\.)*)'/g)) {
    literals.add(double ?? single);
  }
  for (const [, text] of code.matchAll(/`([^`]*)`/g)) {
    const prefix = text.split("${")[0];
    if (text.includes("${") && /^\w{3,}$/.test(prefix)) prefixes.add(prefix);
    else literals.add(text);
  }
  for (const [, key] of code.matchAll(/\b(?:properties|app)\.(\w+)/g)) literals.add(key);
  for (const [, keys] of code.matchAll(/const \{([^}]*)\} = (?:app|useApp\(\));/g)) {
    for (const [key] of keys.matchAll(/\w+/g)) literals.add(key);
  }
}

// Only the Qt window uses these. They go when that window is removed.
const QT_ONLY = ["hh_set_view_mode", "viewMode", "hh_toggle_popout", "hh_test_vectors", "testShowVectors", "hh_show_processed", "showProcessed", "probeOnPasses"];
const used = (name) => literals.has(name) || QT_ONLY.includes(name);
const usedProperty = (key) => used(key) || [...prefixes].some((prefix) => key.startsWith(prefix));
const unused = {
  commands: names.commands.filter((name) => !used(name)),
  properties: names.properties.filter((key) => !usedProperty(key)),
  rows: names.rows.filter((name) => !used(name)),
};

/** Returns the group of a name: the word after `hh_` for a command, the leading lowercase word otherwise. */
function group(name) {
  return name.startsWith("hh_") ? name.slice(3).split("_")[0] : (name.match(/^[a-z0-9]+/)?.[0] ?? name);
}

if (process.argv.includes("--json")) {
  console.log(JSON.stringify(unused, null, 2));
} else {
  for (const [kind, list] of Object.entries(unused)) {
    console.log(`${kind}: ${list.length} of ${names[kind].length} unused`);
    const groups = new Map();
    for (const name of list) groups.set(group(name), [...(groups.get(group(name)) ?? []), name]);
    for (const [key, members] of [...groups].sort(([a], [b]) => a.localeCompare(b))) {
      console.log(`  ${key} (${members.length}): ${members.join(", ")}`);
    }
  }
}
process.exitCode = Object.values(unused).some((list) => list.length > 0) ? 1 : 0;
