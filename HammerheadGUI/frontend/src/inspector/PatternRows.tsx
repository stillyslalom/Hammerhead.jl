import { useApp, useCall } from "../session/session";
import { openFolder, openFrames, useChooseFile } from "../shell/files";
import { Button, Buttons, Note, TextRow } from "./controls";

/**
 * Frames by folder and file-name pattern, for one frame list. Camera 0 is the planar
 * recording, 1 and 2 are the stereo cameras, and 3 is the list of per-frame mask images.
 */
export function PatternRows({ camera, noun }: { camera: 0 | 1 | 2 | 3; noun: string }) {
  const app = useApp();
  const call = useCall();
  const choose = useChooseFile();
  const folder = app[`patternDir${camera}`];
  const pattern = app[`pattern${camera}`];
  const count = app[`patternCount${camera}`];
  return (
    <>
      <TextRow label="Folder" value={folder} placeholder={`a folder of ${noun}`} onCommit={(text) => call("hh_set_frame_pattern", camera, text, pattern)} />
      <TextRow label="Pattern" tip="* matches any run of characters, ? one character" value={pattern} onCommit={(text) => call("hh_set_frame_pattern", camera, folder, text)} />
      <Buttons>
        <Button text="Browse…" tip="Choose the folder" onClick={() => choose(openFolder(`Folder of ${noun}`), ([path]) => call("hh_set_frame_pattern", camera, path, pattern))} />
        <Button text="From two files…" tip={`Choose two ${noun}, such as the first pair's. The folder and pattern follow from their names`} onClick={() => choose(openFrames(`Choose two ${noun}`), (paths) => call("hh_pattern_from_frames", camera, paths.join("\n")))} />
        <Button text="Add matching files" primary={count > 0} disabled={count === 0} onClick={() => call("hh_add_matching", camera)} />
      </Buttons>
      <Note text={app[`patternInfo${camera}`]} />
    </>
  );
}
