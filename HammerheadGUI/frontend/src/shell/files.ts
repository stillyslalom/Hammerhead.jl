// The paths of files and folders that the session server reads or writes. The desktop
// window opens a native dialog. A browser gives a page no file paths, so the page lists
// the folders of the server's machine, which is the user's own.

import { useCallback } from "react";
import { useHost } from "../host";
import type { FolderEntry } from "../protocol";
import { useOverlays } from "./overlays";

export interface FileFilter {
  name: string;
  /** The extensions without a dot. An empty list matches every file. */
  extensions: readonly string[];
}

/** What a file dialog asks for: a file, several files, a folder, or the name of a file to write. */
export interface FileRequest {
  kind: "open" | "openMany" | "folder" | "save";
  title: string;
  filters: readonly FileFilter[];
  /** The suggested name of a file to write. */
  name?: string;
}

const ALL_FILES: FileFilter = { name: "All files", extensions: [] };
const FRAMES: readonly FileFilter[] = [{ name: "Images", extensions: ["tif", "tiff", "png", "bmp", "jpg", "jpeg"] }, ALL_FILES];
const MASKS: readonly FileFilter[] = [{ name: "Images", extensions: ["png", "tif", "tiff", "bmp"] }, ALL_FILES];
const RESULTS: FileFilter = { name: "Results", extensions: ["jld2"] };

export const openFrames = (title: string): FileRequest => ({ kind: "openMany", title, filters: FRAMES });
export const openMasks = (title: string): FileRequest => ({ kind: "openMany", title, filters: MASKS });
export const openFolder = (title: string): FileRequest => ({ kind: "folder", title, filters: [] });
export const OPEN_MASK: FileRequest = { kind: "open", title: "Open mask image (white = excluded)", filters: MASKS };
export const SAVE_MASK: FileRequest = { kind: "save", title: "Save mask image", filters: [{ name: "PNG image", extensions: ["png"] }], name: "mask.png" };
export const OPEN_RULER: FileRequest = { kind: "open", title: "Ruler image", filters: FRAMES };
export const OPEN_SETTINGS: FileRequest = { kind: "open", title: "Open settings", filters: [{ name: "Settings or results", extensions: ["toml", "jld2"] }, ALL_FILES] };
export const SAVE_SETTINGS: FileRequest = { kind: "save", title: "Save settings", filters: [{ name: "Settings", extensions: ["toml"] }, { name: "Settings in a JLD2 file", extensions: ["jld2"] }], name: "settings.toml" };
export const OPEN_RESULTS: FileRequest = { kind: "open", title: "Open results", filters: [RESULTS, ALL_FILES] };
export const SAVE_RESULTS: FileRequest = { kind: "save", title: "Save results", filters: [RESULTS], name: "results.jld2" };
export const OPEN_CALIBRATION: FileRequest = { kind: "open", title: "Open calibration", filters: [{ name: "Calibration or stereo results", extensions: ["jld2"] }, ALL_FILES] };
export const SAVE_CALIBRATION: FileRequest = { kind: "save", title: "Save calibration", filters: [{ name: "Calibration", extensions: ["jld2"] }], name: "calibration.jld2" };

export const extensionOf = (name: string): string => /\.([^.\\/]+)$/.exec(name)?.[1].toLowerCase() ?? "";

export function matches(entry: FolderEntry, filter: FileFilter | undefined): boolean {
  return entry.folder || filter === undefined || filter.extensions.length === 0 || filter.extensions.includes(extensionOf(entry.name));
}

/** The name of a file to write, with the filter's first extension when it has none of the filter's. */
export function withExtension(name: string, filter: FileFilter | undefined): string {
  if (filter === undefined || filter.extensions.length === 0 || filter.extensions.includes(extensionOf(name))) return name;
  return `${name}.${filter.extensions[0]}`;
}

/** Join a folder and a name with the separator that the folder's path uses. */
export function joinPath(folder: string, name: string): string {
  const separator = folder.includes("\\") || /^[A-Za-z]:/.test(folder) ? "\\" : "/";
  return /[\\/]$/.test(folder) ? folder + name : folder + separator + name;
}

/** The size of a file for the list, such as `1.2 MB`. */
export function sizeText(size: number): string {
  if (size < 1000) return `${size} B`;
  const units = ["kB", "MB", "GB", "TB"];
  let value = size;
  let k = -1;
  while (value >= 999.5 && k < units.length - 1) {
    value /= 1000;
    k += 1;
  }
  return `${value.toFixed(value < 9.95 ? 1 : 0)} ${units[k]}`;
}

/** Ask for one or more paths. A canceled dialog runs nothing. */
export type ChooseFile = (request: FileRequest, accept: (paths: string[]) => void) => void;

export function useChooseFile(): ChooseFile {
  const host = useHost();
  const overlays = useOverlays();
  return useCallback<ChooseFile>(
    (request, accept) => {
      if (host.chooseFile === undefined) return overlays.chooseFile({ request, accept });
      void host.chooseFile(request).then((paths) => {
        if (paths.length > 0) accept(paths);
      });
    },
    [host, overlays],
  );
}
