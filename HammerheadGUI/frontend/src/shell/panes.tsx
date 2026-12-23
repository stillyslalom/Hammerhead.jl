// Lets any component open a pane of the window. The dock supplies the functions, and a
// component without a dock around it gets functions that do nothing.

import { createContext, useContext } from "react";

export interface PanePicker {
  /** Bring a panel to the front, and open its side of the window when it is collapsed. */
  showPanel(id: string): void;
  showInspector(): void;
}

export const PaneContext = createContext<PanePicker>({ showPanel: () => undefined, showInspector: () => undefined });

export function usePickPanes(): PanePicker {
  return useContext(PaneContext);
}
