import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { useSession } from "../session/session";
import { addMessage, messageTime, type StatusMessage } from "../shell/messages";

const MessagesContext = createContext<readonly StatusMessage[]>([]);

/** Collects the session's status lines from the presenter's `status` property. */
export function MessageProvider({ children }: { children: ReactNode }) {
  const session = useSession();
  const [messages, setMessages] = useState<readonly StatusMessage[]>([]);
  useEffect(() => {
    const add = (text: string | undefined) => {
      if (text !== undefined) setMessages((list) => addMessage(list, text, Date.now()));
    };
    add(session.store.getState().properties.status);
    return session.store.subscribe((state, previous) => {
      if (state.properties.status !== previous.properties.status) add(state.properties.status);
    });
  }, [session]);
  return <MessagesContext.Provider value={messages}>{children}</MessagesContext.Provider>;
}

/** The recent status lines in full, newest first. */
export function MessagesPanel() {
  const messages = useContext(MessagesContext);
  if (messages.length === 0) return <p className="note muted">No messages in this session</p>;
  return (
    <ol className="messages" role="log" aria-label="Messages">
      {messages.map((message, index) => (
        <li key={index} className={message.error ? "error" : undefined}>
          <span className="message-time">{messageTime(message.time)}</span>
          {message.error && <span className="message-mark">Error</span>}
          <span className="message-text">{message.text}</span>
        </li>
      ))}
    </ol>
  );
}
